//! Consistency check of a whole file, in bounded memory.
//!
//! Everything the format stores more than once is compared with its source:
//! the coordinates in ways with the node records, the member geometry in
//! relations with the ways and nodes, the ring recipes with a fresh
//! assembly, the ID maps and the reference tree with the blocks, the
//! placement of every element with the directory, the relation boxes with
//! the member coordinates, and the free space with the extents in use.
//! Every extent is read: blocks are decoded, tree nodes are loaded and
//! checked against their parents, the free-space journal was replayed when
//! the file was opened.
//!
//! A first pass checks each block on its own and counts IDs per range. The
//! comparisons that need one element's record while reading another's (a
//! way's vertex and its node) then run over ranges of IDs sized to a memory
//! budget: for each range of node IDs, one scan collects those nodes and a
//! second checks every reference into the range; the same for ways and the
//! relations that have them as members. The cost is a scan of the blocks
//! per range, the memory the budget.

use crate::batch::{Batch, MEMBER_NODE, MEMBER_REL, MEMBER_WAY};
use crate::block::{Decoder, M_ALL, M_GEOM, M_NT, M_NU, M_R, M_REFS, M_W};
use crate::rings;
use crate::store::{ref_key, ref_parts, Extent, Store, NODE, REL, UNIT, WAY};
use crate::tile::{Tile, NO_COORD};
use anyhow::Result;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Mutex;

/// Memory for the records of one range of IDs, unless told otherwise.
pub const DEFAULT_BUDGET: u64 = 4 << 30;

/// IDs are counted per 2^20.
const BUCKET_BITS: u32 = 20;

// Heap bytes a range pass holds per element, measured on the United States
// (collections that grow by doubling, and the copies rayon makes as it
// merges what each thread collected): a node, a way, and for a way that is
// a relation member its coordinates, per vertex and per way.
const NODE_BYTES: u64 = 48;
const WAY_BYTES: u64 = 32;
const VERTEX_BYTES: u64 = 16;
const MEMBER_WAY_BYTES: u64 = 128;

#[derive(Default, Debug)]
pub struct VerifyReport {
    pub counts: [u64; 3],
    pub way_vertices: u64,
    pub way_vertices_missing: u64,
    pub member_vertices: u64,
    pub members_without_geometry: u64,
    pub ring_relations: u64,
    /// Tiles with more than one block, and the most blocks one tile has.
    pub split_tiles: u64,
    pub most_parts: u64,
    /// Weight of the heaviest block, and whether it is a single element.
    pub heaviest: u64,
    pub heaviest_elements: u64,
    /// Entries of the reference tree.
    pub refs: u64,
    /// Ranges of node IDs and of way IDs the comparisons ran over.
    pub node_ranges: u64,
    pub way_ranges: u64,
    pub live_extents: u64,
    pub live_bytes: u64,
    pub free_bytes: u64,
    pub slack_bytes: u64,
    pub errors: u64,
    pub messages: Vec<String>,
}

struct Errors {
    count: u64,
    first: Vec<String>,
}

impl Errors {
    fn add(&mut self, msg: impl FnOnce() -> String) {
        self.count += 1;
        if self.first.len() < 40 {
            self.first.push(msg());
        }
    }
}

type Err<'a> = &'a (dyn Fn(&dyn Fn() -> String) + Sync);

/// Decode every block with `mask` on the thread pool, folding into one `T`
/// per thread, then merging those.
fn scan<T, F, M>(
    store: &Store,
    blocks: &[(Tile, Extent)],
    mask: u32,
    init: fn() -> T,
    f: F,
    merge: M,
) -> Result<T>
where
    T: Send,
    F: Fn(&mut T, u32, Tile, &[u8], &Batch, &mut Decoder) -> Result<()> + Sync,
    M: Fn(T, T) -> T + Sync,
{
    blocks
        .par_iter()
        .enumerate()
        .try_fold(
            || (None::<Decoder>, Batch::new(), init()),
            |(mut dec, mut b, mut acc), (bi, (addr, ext))| -> Result<_> {
                if dec.is_none() {
                    dec = Some(Decoder::new()?);
                }
                let d = dec.as_mut().unwrap();
                b.clear();
                let bytes = store.block(*addr, *ext)?;
                d.decode(&bytes, mask, &mut b)?;
                f(&mut acc, bi as u32, *addr, &bytes, &b, d)?;
                Ok((dec, b, acc))
            },
        )
        .map(|r| r.map(|t| t.2))
        .try_reduce(init, |a, b| Ok(merge(a, b)))
}

fn merge_hist(mut a: HashMap<u64, u64>, b: HashMap<u64, u64>) -> HashMap<u64, u64> {
    if a.len() < b.len() {
        return merge_hist(b, a);
    }
    for (k, v) in b {
        *a.entry(k).or_insert(0) += v;
    }
    a
}

fn bucket(id: i64) -> u64 {
    id as u64 >> BUCKET_BITS
}

/// Cut the ID space into ranges whose records take at most `budget` bytes
/// by the histogram (a single bucket may take more). The ranges cover every
/// ID, so that a reference to an ID that is not in the file is checked too.
fn ranges(hist: &HashMap<u64, u64>, budget: u64) -> Vec<(i64, i64)> {
    let mut keys: Vec<(&u64, &u64)> = hist.iter().collect();
    keys.sort_unstable();
    let mut cuts = vec![0i64];
    let mut acc = 0u64;
    for (&b, &bytes) in keys {
        if acc > 0 && acc + bytes > budget {
            cuts.push((b << BUCKET_BITS) as i64);
            acc = 0;
        }
        acc += bytes;
    }
    cuts.push(i64::MAX);
    cuts.windows(2).map(|w| (w[0], w[1])).collect()
}

#[derive(Default)]
struct Structure {
    counts: [u64; 3],
    heaviest: u64,
    heaviest_elements: u64,
    /// Node bucket: bytes of node records.
    node_hist: HashMap<u64, u64>,
    /// Way bucket: bytes of way records and of member way geometry.
    way_hist: HashMap<u64, u64>,
    rels: Vec<(i64, u32)>,
    /// Reference keys of all relation members.
    refs: Vec<u128>,
    member_ways: Vec<i64>,
    member_vertices: u64,
    bare: u64,
    rings: u64,
}

fn merge_structure(mut a: Structure, b: Structure) -> Structure {
    for t in 0..3 {
        a.counts[t] += b.counts[t];
    }
    if b.heaviest > a.heaviest {
        a.heaviest = b.heaviest;
        a.heaviest_elements = b.heaviest_elements;
    }
    a.node_hist = merge_hist(a.node_hist, b.node_hist);
    a.way_hist = merge_hist(a.way_hist, b.way_hist);
    a.rels.extend(b.rels);
    a.refs.extend(b.refs);
    a.member_ways.extend(b.member_ways);
    a.member_vertices += b.member_vertices;
    a.bare += b.bare;
    a.rings += b.rings;
    a
}

/// Check that the ID map of `ty` sends every ID of `list` (sorted, with
/// the index of its block) to its block.
/// `list` holds the elements of a type in an ID range, sorted by ID;
/// `item` gives an element's ID and the index of its block.
fn check_idmap<T: Sync>(
    store: &Store,
    blocks: &[(Tile, Extent)],
    ty: usize,
    list: &[T],
    item: impl Fn(&T) -> (i64, u32) + Sync,
    err: Err,
) -> Result<()> {
    let name = ["node", "way", "relation"][ty];
    let tree = &store.idmaps[ty];
    for w in list.windows(2) {
        if item(&w[0]).0 == item(&w[1]).0 {
            err(&|| format!("{name} {} is stored twice", item(&w[0]).0));
        }
    }
    list.par_chunks(1 << 16)
        .try_for_each(|chunk| -> Result<()> {
            // The run holding the first ID, then every run that starts inside
            // the chunk.
            let (first, last) = (
                item(&chunk[0]).0 as u128,
                item(&chunk[chunk.len() - 1]).0 as u128,
            );
            let mut runs: Vec<(u128, Tile)> = tree.floor(first)?.into_iter().collect();
            runs.extend(tree.range(first + 1, last + 1)?);
            let mut r = 0;
            for x in chunk {
                let (id, bi) = item(x);
                while r + 1 < runs.len() && runs[r + 1].0 <= id as u128 {
                    r += 1;
                }
                let want = blocks[bi as usize].0;
                let got = match runs.get(r) {
                    Some(&(k, t)) if k <= id as u128 => t,
                    _ => Tile::ABSENT,
                };
                if got != want {
                    err(&|| format!("ID map: {name} {id} is in {want:?}, the map says {got:?}"));
                }
            }
            Ok(())
        })
}

pub fn verify_with(store: &Store, budget: u64) -> Result<VerifyReport> {
    let mut rep = VerifyReport::default();
    let errs = Mutex::new(Errors {
        count: 0,
        first: Vec::new(),
    });
    let err = |msg: &dyn Fn() -> String| {
        if let Ok(mut e) = errs.lock() {
            e.add(msg);
        }
    };
    let err: Err = &err;
    let blocks: Vec<(Tile, Extent)> = store.dir.iter()?;
    let roots = crate::store::Roots::of(blocks.iter().map(|b| &b.0));
    let target = store.sb.target_weight as u64;

    // Pass 1: each block on its own.
    let st = scan(
        store,
        &blocks,
        M_ALL,
        Structure::default,
        |out, bi, root, bytes, b, dec| {
            let n = (b.n_id.len() + b.w_id.len() + b.r_id.len()) as u64;
            if n == 0 {
                err(&|| format!("block {root:?} is empty"));
            }
            out.counts[NODE] += b.n_id.len() as u64;
            out.counts[WAY] += b.w_id.len() as u64;
            out.counts[REL] += b.r_id.len() as u64;
            // An element is in a block of the deepest root at or above its
            // home, and a tile with several blocks holds only what is homed
            // at the tile itself.
            let tile = root.tile();
            let several = roots.part_count(tile) > 1;
            let misplaced = |home: Tile| roots.root_of(home) != tile || (several && home != tile);
            let mut weight = 0u64;
            for r in 0..b.n_id.len() {
                let id = b.n_id[r];
                weight += b.node_weight(r as u32) as u64;
                *out.node_hist.entry(bucket(id)).or_insert(0) += NODE_BYTES;
                let home = b.node_home(r as u32);
                if misplaced(home) {
                    err(&|| format!("node {id} is in block {root:?}, its home is {home:?}"));
                }
            }
            for r in 0..b.w_id.len() {
                let id = b.w_id[r];
                weight += b.way_weight(r as u32) as u64;
                *out.way_hist.entry(bucket(id)).or_insert(0) += WAY_BYTES;
                let home = b.way_home(r as u32);
                if misplaced(home) {
                    err(&|| format!("way {id} is in block {root:?}, its home is {home:?}"));
                }
                if r > 0 && b.w_id[r - 1] >= id {
                    err(&|| format!("ways out of order in block {root:?}"));
                }
            }
            let mut boxes = Vec::new();
            dec.rel_boxes(bytes, &mut boxes)?;
            if boxes.len() != b.r_id.len() {
                err(&|| {
                    format!(
                        "block {root:?}: {} relation boxes for {} relations",
                        boxes.len(),
                        b.r_id.len()
                    )
                });
            }
            for r in 0..b.r_id.len() {
                let id = b.r_id[r];
                out.rels.push((id, bi));
                weight += b.rel_weight(r as u32) as u64;
                if boxes.get(r) != Some(&b.rel_bbox(r as u32)) {
                    err(&|| format!("relation {id}: stored box differs from its coordinates"));
                }
                let home = b.rel_home(r as u32);
                if misplaced(home) {
                    err(&|| format!("relation {id} is in block {root:?}, its home is {home:?}"));
                }
                if r > 0 && b.r_id[r - 1] >= id {
                    err(&|| format!("relations out of order in block {root:?}"));
                }
                for m in b.r_mem[r].range() {
                    let (ty, mid) = (b.m_type[m], b.m_ref[m]);
                    let held = b.m_geom[m].range().len() as u64;
                    out.member_vertices += held;
                    if ty != MEMBER_REL && !b.member_has_geom(m) {
                        out.bare += 1;
                    }
                    if ty == MEMBER_REL && held > 0 {
                        err(&|| format!("relation {id}: relation member {mid} holds geometry"));
                    }
                    if ty == MEMBER_WAY {
                        out.member_ways.push(mid);
                        // The member's coordinates, and a map entry.
                        *out.way_hist.entry(bucket(mid)).or_insert(0) +=
                            VERTEX_BYTES * held + MEMBER_WAY_BYTES;
                    }
                    out.refs.push(ref_key(ty as usize, mid, REL, id)?);
                }
                let want = if rings::is_area_relation(b, r as u32) {
                    out.rings += 1;
                    rings::assemble(b, r as u32)
                } else {
                    Vec::new()
                };
                if b.rel_rings(r as u32) != want.as_slice() {
                    err(&|| format!("relation {id}: stored rings differ from a fresh assembly"));
                }
            }
            if weight > out.heaviest {
                out.heaviest = weight;
                out.heaviest_elements = n;
            }
            // A block is over twice the bound only if it is a single element.
            if weight > 2 * target && n > 1 {
                err(&|| format!("a block of {n} elements weighs {weight}, over twice the bound"));
            }
            Ok(())
        },
        merge_structure,
    )?;
    rep.counts = st.counts;
    rep.heaviest = st.heaviest;
    rep.heaviest_elements = st.heaviest_elements;
    rep.member_vertices = st.member_vertices;
    rep.members_without_geometry = st.bare;
    rep.ring_relations = st.rings;
    if rep.counts != store.sb.counts {
        err(&|| {
            format!(
                "superblock counts {:?}, blocks hold {:?}",
                store.sb.counts, rep.counts
            )
        });
    }
    {
        let mut tiles: HashMap<Tile, u64> = HashMap::new();
        for (addr, _) in &blocks {
            *tiles.entry(addr.tile()).or_insert(0) += 1;
        }
        rep.split_tiles = tiles.values().filter(|&&n| n > 1).count() as u64;
        rep.most_parts = tiles.values().copied().max().unwrap_or(0);
    }
    let Structure {
        node_hist,
        way_hist,
        mut rels,
        mut refs,
        mut member_ways,
        ..
    } = st;
    rels.par_sort_unstable();
    check_idmap(store, &blocks, REL, &rels, |&x| x, err)?;
    drop(rels);
    member_ways.par_sort_unstable();
    member_ways.dedup();
    member_ways.shrink_to_fit();

    // Nodes, a range of IDs at a time: collect them, then check every way
    // vertex and node member that refers into the range.
    // What stays in memory across the range passes is not theirs to use.
    let held = (refs.capacity() * 16 + member_ways.capacity() * 8) as u64;
    let budget = budget.saturating_sub(held).max(budget / 4);
    let node_ranges = ranges(&node_hist, budget);
    rep.node_ranges = node_ranges.len() as u64;
    for &(lo, hi) in &node_ranges {
        let in_range = |id: i64| id >= lo && id < hi;
        let mut nodes: Vec<(i64, i32, i32, u32)> = scan(
            store,
            &blocks,
            M_NT | M_NU,
            Vec::new,
            |out, bi, _, _, b, _| {
                for r in 0..b.n_id.len() {
                    if in_range(b.n_id[r]) {
                        out.push((b.n_id[r], b.n_lon[r], b.n_lat[r], bi));
                    }
                }
                Ok(())
            },
            |mut a, mut b| {
                if a.len() < b.len() {
                    std::mem::swap(&mut a, &mut b);
                }
                a.extend(b);
                a
            },
        )?;
        nodes.par_sort_unstable_by_key(|n| n.0);
        check_idmap(store, &blocks, NODE, &nodes, |n| (n.0, n.3), err)?;
        let lookup = |id: i64| {
            nodes
                .binary_search_by_key(&id, |n| n.0)
                .ok()
                .map(|i| (nodes[i].1, nodes[i].2))
        };
        #[derive(Default)]
        struct Refs {
            vertices: u64,
            missing: u64,
            dangling: Vec<u128>,
        }
        let r = scan(
            store,
            &blocks,
            M_W | M_REFS | M_GEOM | M_R,
            Refs::default,
            |out, _, _, _, b, _| {
                for w in 0..b.w_id.len() as u32 {
                    let id = b.w_id[w as usize];
                    let (refs, lons, lats) = (b.way_refs(w), b.way_lons(w), b.way_lats(w));
                    for i in 0..refs.len() {
                        if !in_range(refs[i]) {
                            continue;
                        }
                        out.vertices += 1;
                        let have = (lons[i] != NO_COORD).then_some((lons[i], lats[i]));
                        let want = lookup(refs[i]);
                        if have != want {
                            err(&|| {
                                format!(
                                    "way {id}: node {} is at {want:?}, the way holds {have:?}",
                                    refs[i]
                                )
                            });
                        }
                        if have.is_none() {
                            out.missing += 1;
                            out.dangling.push(ref_key(NODE, refs[i], WAY, id)?);
                        }
                    }
                }
                for r in 0..b.r_id.len() {
                    for m in b.r_mem[r].range() {
                        let mid = b.m_ref[m];
                        if b.m_type[m] != MEMBER_NODE || !in_range(mid) {
                            continue;
                        }
                        let g = b.m_geom[m].range();
                        let (lons, lats) = (&b.g_lon[g.clone()], &b.g_lat[g]);
                        let ok = match lookup(mid) {
                            Some((x, y)) => lons == [x] && lats == [y],
                            None => lons.is_empty(),
                        };
                        if !ok {
                            err(&|| {
                                format!("relation {}: geometry of member node {mid} differs from the node", b.r_id[r])
                            });
                        }
                    }
                }
                Ok(())
            },
            |mut a, b| {
                a.vertices += b.vertices;
                a.missing += b.missing;
                a.dangling.extend(b.dangling);
                a
            },
        )?;
        rep.way_vertices += r.vertices;
        rep.way_vertices_missing += r.missing;
        refs.extend(r.dangling);
    }

    // Ways, a range of IDs at a time: collect them, with the coordinates of
    // those that are relation members, then check the relations' copies.
    let way_ranges = ranges(&way_hist, budget);
    rep.way_ranges = way_ranges.len() as u64;
    for &(lo, hi) in &way_ranges {
        let in_range = |id: i64| id >= lo && id < hi;
        let is_member = |id: i64| member_ways.binary_search(&id).is_ok();
        type Geoms = HashMap<i64, (Vec<i32>, Vec<i32>)>;
        let (mut ways, geoms): (Vec<(i64, u32)>, Geoms) = scan(
            store,
            &blocks,
            M_W | M_REFS | M_GEOM,
            || (Vec::new(), HashMap::new()),
            |out, bi, _, _, b, _| {
                for w in 0..b.w_id.len() {
                    let id = b.w_id[w];
                    if in_range(id) {
                        out.0.push((id, bi));
                        if is_member(id) {
                            out.1.insert(
                                id,
                                (b.way_lons(w as u32).to_vec(), b.way_lats(w as u32).to_vec()),
                            );
                        }
                    }
                }
                Ok(())
            },
            |mut a, b| {
                a.0.extend(b.0);
                a.1.extend(b.1);
                a
            },
        )?;
        ways.par_sort_unstable();
        check_idmap(store, &blocks, WAY, &ways, |&x| x, err)?;
        drop(ways);
        scan(
            store,
            &blocks,
            M_R | M_GEOM,
            || (),
            |_, _, _, _, b, _| {
                for r in 0..b.r_id.len() {
                    for m in b.r_mem[r].range() {
                        let mid = b.m_ref[m];
                        if b.m_type[m] != MEMBER_WAY || !in_range(mid) {
                            continue;
                        }
                        let g = b.m_geom[m].range();
                        let (lons, lats) = (&b.g_lon[g.clone()], &b.g_lat[g]);
                        let ok = match geoms.get(&mid) {
                            Some((wl, wa)) => lons == wl.as_slice() && lats == wa.as_slice(),
                            None => lons.is_empty(),
                        };
                        if !ok {
                            err(&|| {
                                format!(
                                    "relation {}: geometry of member way {mid} differs from the way ({} vertices held)",
                                    b.r_id[r],
                                    lons.len()
                                )
                            });
                        }
                    }
                }
                Ok(())
            },
            |_, _| (),
        )?;
    }
    drop(member_ways);

    // The reference tree against the relations and the ways, read from the
    // tree a chunk at a time.
    refs.par_sort_unstable();
    refs.dedup();
    rep.refs = refs.len() as u64;
    {
        let (mut missing, mut stale, mut ex) = (0u64, 0u64, Vec::new());
        let mut i = 0;
        let mut lo = 0u128;
        loop {
            let chunk = store.refs.range_limit(lo, u128::MAX, 1 << 20)?;
            let done = chunk.len() < 1 << 20;
            for (k, ()) in &chunk {
                while i < refs.len() && refs[i] < *k {
                    missing += 1;
                    if ex.len() < 5 {
                        ex.push(("missing", ref_parts(refs[i])));
                    }
                    i += 1;
                }
                if i < refs.len() && refs[i] == *k {
                    i += 1;
                } else {
                    stale += 1;
                    if ex.len() < 5 {
                        ex.push(("stale", ref_parts(*k)));
                    }
                }
            }
            match chunk.last() {
                Some(&(k, ())) if !done && k < u128::MAX => lo = k + 1,
                _ => break,
            }
        }
        missing += (refs.len() - i) as u64;
        if let Some(&k) = refs.get(i) {
            if ex.len() < 5 {
                ex.push(("missing", ref_parts(k)));
            }
        }
        if missing + stale > 0 {
            err(&|| format!("reference tree: {missing} missing, {stale} stale; e.g. {ex:?}"));
        }
    }
    drop(refs);

    // Space: extents in use and free extents tile the file without overlap.
    // What neither covers is slack inside the last unit of each extent,
    // which the allocation unit accounts for, so the comparison is made in
    // units. Listing the extents in use loads every tree node.
    let live = store.live_extents()?;
    let mut spans: Vec<(u64, u64, &'static str)> = live
        .iter()
        .map(|&(e, what)| (e.off / UNIT, e.units(), what))
        .collect();
    rep.live_extents = spans.len() as u64;
    rep.live_bytes = live.iter().map(|e| e.0.len as u64).sum();
    let free = store.alloc.free_list();
    rep.free_bytes = free.iter().map(|f| f.1).sum::<u64>() * UNIT;
    spans.extend(free.iter().map(|&(o, l)| (o, l, "free")));
    spans.sort_unstable();
    let mut at = crate::store::DATA_START / UNIT;
    let mut leaked = 0u64;
    for &(off, len, what) in &spans {
        if off < at {
            err(&|| format!("{what} extent at unit {off} overlaps the extent before it"));
        } else {
            leaked += off - at;
        }
        at = at.max(off + len);
    }
    let end = store.sb.file_end / UNIT;
    if at > end {
        err(&|| format!("an extent ends at unit {at}, past the end of the file at {end}"));
    } else {
        leaked += end - at;
    }
    if leaked > 0 {
        err(&|| {
            format!(
                "{leaked} units ({} bytes) are neither in use nor free",
                leaked * UNIT
            )
        });
    }
    rep.slack_bytes = ((end - crate::store::DATA_START / UNIT) * UNIT)
        .saturating_sub(rep.live_bytes)
        .saturating_sub(rep.free_bytes);

    let e = errs
        .into_inner()
        .map_err(|_| anyhow::anyhow!("error list poisoned"))?;
    rep.errors = e.count;
    rep.messages = e.first;
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_cover_every_id_within_the_budget() {
        let hist: HashMap<u64, u64> = [(0, 100), (1, 100), (5, 250), (9, 10), (1 << 40, 50)]
            .into_iter()
            .collect();
        let r = ranges(&hist, 220);
        assert_eq!(r.first().unwrap().0, 0);
        assert_eq!(r.last().unwrap().1, i64::MAX);
        assert!(r.windows(2).all(|w| w[0].1 == w[1].0));
        // 100+100 | 250 (a bucket over the budget alone) | 10+50
        assert_eq!(r.len(), 3);
        assert_eq!(r[1], (5 << BUCKET_BITS, 9 << BUCKET_BITS));
        assert_eq!(ranges(&HashMap::new(), 220), vec![(0, i64::MAX)]);
    }
}
