//! PBF to Mosaic.
//!
//! Three parallel passes over the sorted input (nodes, ways, relations)
//! write every element, with its geometry resolved, into a spill file
//! partitioned by coarse tile. A fourth pass loads one partition at a time,
//! splits it into blocks by the quadtree rule and appends the blocks to the
//! output. Memory is bounded by the largest partition, not by the input.
//! The ID maps are built on the way, because the input is in ID order.

use crate::batch::{Batch, Meta, MEMBER_NODE, MEMBER_REL, MEMBER_WAY};
use crate::block::{Encoder, NFRAMES};
use crate::envelope::{K_IDMAP_NODE, K_REFS_NODE};
use crate::nodeidx::{IdSet, NodeIndex, NodeIndexWriter, WayGeoms};
use crate::pbf::{id_problem, tags, Block, DenseMeta, Info, Order, PbfIndex, Span};
use crate::rings;
use crate::spill::{Spill, Worker, Workers};
use crate::store::{ref_key, IdMapBuilder, Page, Store, NODE, PAGE_BITS, REL, WAY};
use crate::tile::{BBox, Tile, NO_COORD, ZMAX};
use crate::tree::BulkLoader;
use crate::util::{mib, peak_rss_mib, Phases};
use anyhow::{bail, Context, Result};
use osmpbf::RelMemberType;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

pub struct BuildOpts {
    /// Zoom of the build partitions.
    pub part_zoom: u8,
    /// Block size bound, in estimated stored bytes.
    pub target_weight: u32,
    /// zstd level of the final blocks.
    pub level: i32,
    /// Heap size at which a worker's partition buffer is spilled.
    pub spill_batch: usize,
    /// Bound on the heap of all partition buffers together.
    pub buffer: usize,
    pub tmp: PathBuf,
    pub sync: bool,
}

#[derive(Debug, Default)]
pub struct BuildReport {
    /// Elements of tiles that have more than one block.
    pub placed: u64,
    pub counts: [u64; 3],
    pub tagged_nodes: u64,
    pub way_refs: u64,
    pub missing_way_nodes: u64,
    /// Entries of the reference tree: relation members, and way nodes that
    /// are not in the file.
    pub refs: u64,
    pub rel_members: u64,
    pub rel_vertices: u64,
    pub member_ways: u64,
    pub spill_bytes: u64,
    /// Node index: bytes of the ID set in memory, bytes of the mapped
    /// coordinate file.
    pub node_index: (u64, u64),
    /// Scratch partitions: how many, and the bytes of the largest.
    pub partitions: (u64, u64),
    pub blocks: u64,
    pub block_bytes: u64,
    pub frame_bytes: [u64; NFRAMES],
    pub frame_raw: [u64; NFRAMES],
    pub idmap_runs: [u64; 3],
    pub idmap_home_runs: [u64; 3],
    pub idmap_bytes: [u64; 3],
    pub file_bytes: u64,
    pub phases: Vec<(String, f64, f64)>,
    pub peak_rss_mib: f64,
}

fn partition_of(home: Tile, zp: u8) -> u64 {
    if !home.is_spatial() {
        Tile::NONE.0
    } else if home.z() >= zp {
        home.ancestor(zp).0
    } else {
        // Features too large for a partition tile share one partition.
        Tile::ROOT.0
    }
}

/// Check coordinates in nanodegrees, as the PBF reader computes them from
/// a block's offsets and granularity. They are checked in 10⁻⁷ degrees,
/// as stored, but before they are narrowed to 32 bits: narrowed, a value
/// far out of range can wrap into it.
fn check_coord(id: i64, lon: i64, lat: i64) -> Result<()> {
    if !(-1_800_000_000..=1_800_000_000).contains(&(lon / 100))
        || !(-900_000_000..=900_000_000).contains(&(lat / 100))
    {
        bail!(
            "node {id}: coordinates out of range: lon {}, lat {}",
            lon as f64 / 1e9,
            lat as f64 / 1e9
        );
    }
    Ok(())
}

/// The metadata of an element as a batch stores it. An element marked
/// deleted belongs to a history file.
fn meta_of(w: &mut Worker, i: usize, ty: u8, id: i64, info: &Info) -> Result<Meta> {
    if !info.visible {
        bail!(
            "{} {id} is marked deleted: a history file? Mosaic holds one version of each element",
            crate::pbf::type_name(ty)
        );
    }
    // Timestamps and changesets are stored as 32-bit unsigned numbers.
    if info.milli < 0 || info.milli / 1000 > u32::MAX as i64 {
        bail!(
            "{} {id}: timestamp {} s is not between 1970 and 2106",
            crate::pbf::type_name(ty),
            info.milli / 1000
        );
    }
    if !(0..=u32::MAX as i64).contains(&info.changeset) {
        bail!(
            "{} {id}: changeset {} is not between 0 and 2^32 - 1",
            crate::pbf::type_name(ty),
            info.changeset
        );
    }
    Ok(Meta {
        version: info.version as u32,
        ts: (info.milli / 1000) as u32,
        cs: info.changeset as u32,
        uid: info.uid as u32,
        user: w.user(i, info.user),
    })
}

struct NodeOut {
    span: Span,
    ids: Vec<i64>,
    xy: Vec<[i32; 2]>,
    runs: Vec<(i64, Tile)>,
    tagged: u64,
    /// Nodes that carry metadata.
    with_meta: u64,
    bbox: BBox,
}

fn node_block(block: &Block, w: &mut Worker, opts: &BuildOpts, spill: &Spill) -> Result<NodeOut> {
    let mut out = NodeOut {
        span: Span::default(),
        ids: Vec::with_capacity(8000),
        xy: Vec::with_capacity(8000),
        runs: Vec::new(),
        tagged: 0,
        with_meta: 0,
        bbox: BBox::EMPTY,
    };
    let mut last = (Tile::ABSENT, u64::MAX);
    let mut note = |out: &mut NodeOut, id: i64, lon: i32, lat: i32, home: Tile| {
        out.ids.push(id);
        out.xy.push([lon, lat]);
        out.bbox.add(lon, lat);
        let page = id as u64 >> PAGE_BITS;
        if home != last.0 || page != last.1 {
            out.runs.push((id, home));
            last = (home, page);
        }
    };
    for (gi, g) in block.groups().enumerate() {
        let mut dense = DenseMeta::new(block, gi);
        for (k, n) in g.dense_nodes().enumerate() {
            let (id, lon, lat) = (n.id(), n.decimicro_lon(), n.decimicro_lat());
            out.span.see(0, id)?;
            check_coord(id, n.nano_lon(), n.nano_lat())?;
            let home = Tile::of_point(lon, lat, ZMAX);
            let i = w.slot(home.ancestor(opts.part_zoom).0);
            let info = dense.get(k, n.info())?;
            let meta = meta_of(w, i, 0, id, &info)?;
            let b = &mut w.batches[i];
            out.with_meta += info.any() as u64;
            b.push_node(id, lon, lat, meta);
            let mut any = false;
            for t in tags(block.raw_stringtable(), n.raw_tags()) {
                let (k, v) = t.with_context(|| format!("node {id}: tags"))?;
                let k = b.strings.intern(k.as_bytes());
                let v = b.strings.intern(v.as_bytes());
                b.push_node_tag(k, v);
                any = true;
            }
            out.tagged += any as u64;
            note(&mut out, id, lon, lat, home);
        }
        for n in g.nodes() {
            let (id, lon, lat) = (n.id(), n.decimicro_lon(), n.decimicro_lat());
            out.span.see(0, id)?;
            check_coord(id, n.nano_lon(), n.nano_lat())?;
            let home = Tile::of_point(lon, lat, ZMAX);
            let i = w.slot(home.ancestor(opts.part_zoom).0);
            let info = Info::of(&n.info())?;
            let meta = meta_of(w, i, 0, id, &info)?;
            let b = &mut w.batches[i];
            out.with_meta += info.any() as u64;
            b.push_node(id, lon, lat, meta);
            let mut any = false;
            for t in tags(block.raw_stringtable(), n.raw_tags()) {
                let (k, v) = t.with_context(|| format!("node {id}: tags"))?;
                let k = b.strings.intern(k.as_bytes());
                let v = b.strings.intern(v.as_bytes());
                b.push_node_tag(k, v);
                any = true;
            }
            out.tagged += any as u64;
            note(&mut out, id, lon, lat, home);
        }
        out.span.see_others(&g, 0)?;
    }
    w.after_block(opts.spill_batch, spill)?;
    Ok(out)
}

#[derive(Default)]
struct WayOut {
    span: Span,
    runs: Vec<(i64, Tile)>,
    count: u64,
    with_meta: u64,
    refs: u64,
    missing: u64,
    /// (missing node, way).
    dangling: Vec<(i64, i64)>,
    /// Geometry of relation member ways: id, vertex count; then coordinates.
    geoms: Vec<(i64, u32)>,
    glon: Vec<i32>,
    glat: Vec<i32>,
}

fn way_block(
    block: &Block,
    w: &mut Worker,
    opts: &BuildOpts,
    spill: &Spill,
    nodes: &NodeIndex,
    members: &IdSet,
) -> Result<WayOut> {
    let mut out = WayOut::default();
    let mut last = (Tile::ABSENT, u64::MAX);
    for g in block.groups() {
        out.span.see_others(&g, 1)?;
        for way in g.ways() {
            let id = way.id();
            out.span.see(1, id)?;
            let mut refs = std::mem::take(&mut w.refs);
            let mut lons = std::mem::take(&mut w.lons);
            let mut lats = std::mem::take(&mut w.lats);
            refs.clear();
            lons.clear();
            lats.clear();
            let mut bbox = BBox::EMPTY;
            for r in way.refs() {
                refs.push(r);
                match nodes.lookup(r) {
                    Some((lon, lat)) => {
                        bbox.add(lon, lat);
                        lons.push(lon);
                        lats.push(lat);
                    }
                    None => {
                        if let Some(why) = id_problem(r) {
                            bail!("way {id} refers to node {r}: {why}");
                        }
                        out.missing += 1;
                        out.dangling.push((r, id));
                        lons.push(NO_COORD);
                        lats.push(NO_COORD);
                    }
                }
            }
            let home = Tile::home_of(&bbox, id);
            let i = w.slot(partition_of(home, opts.part_zoom));
            let info = Info::of(&way.info())?;
            let meta = meta_of(w, i, 1, id, &info)?;
            let b = &mut w.batches[i];
            out.with_meta += info.any() as u64;
            b.push_way(id, meta);
            for t in tags(block.raw_stringtable(), way.raw_tags()) {
                let (k, v) = t.with_context(|| format!("way {id}: tags"))?;
                let k = b.strings.intern(k.as_bytes());
                let v = b.strings.intern(v.as_bytes());
                b.push_way_tag(k, v);
            }
            b.wr_id.extend_from_slice(&refs);
            b.wr_lon.extend_from_slice(&lons);
            b.wr_lat.extend_from_slice(&lats);
            if let Some(s) = b.w_ref.last_mut() {
                s.len = refs.len() as u32;
            }
            if members.contains(id) {
                out.geoms.push((id, lons.len() as u32));
                out.glon.extend_from_slice(&lons);
                out.glat.extend_from_slice(&lats);
            }
            out.count += 1;
            out.refs += refs.len() as u64;
            let page = id as u64 >> PAGE_BITS;
            if home != last.0 || page != last.1 {
                out.runs.push((id, home));
                last = (home, page);
            }
            w.refs = refs;
            w.lons = lons;
            w.lats = lats;
        }
    }
    w.after_block(opts.spill_batch, spill)?;
    Ok(out)
}

#[derive(Default)]
struct RelOut {
    span: Span,
    runs: Vec<(i64, Tile)>,
    count: u64,
    with_meta: u64,
    members: u64,
    vertices: u64,
    /// Reference keys of every member.
    refs: Vec<u128>,
}

fn rel_block(
    block: &Block,
    w: &mut Worker,
    opts: &BuildOpts,
    spill: &Spill,
    nodes: &NodeIndex,
    ways: &WayGeoms,
) -> Result<RelOut> {
    let mut out = RelOut::default();
    let mut last = (Tile::ABSENT, u64::MAX);
    // Geometry is resolved into scratch first: the partition depends on it.
    let mut mem: Vec<(u8, i64, &str, u32)> = Vec::new();
    let mut lons: Vec<i32> = Vec::new();
    let mut lats: Vec<i32> = Vec::new();
    for g in block.groups() {
        out.span.see_others(&g, 2)?;
        for rel in g.relations() {
            let id = rel.id();
            out.span.see(2, id)?;
            mem.clear();
            lons.clear();
            lats.clear();
            let mut bbox = BBox::EMPTY;
            for m in rel.members() {
                let role = m.role().context("member role")?;
                let before = lons.len();
                let ty = match m.member_type {
                    RelMemberType::Node => {
                        if let Some((lon, lat)) = nodes.lookup(m.member_id) {
                            lons.push(lon);
                            lats.push(lat);
                        }
                        MEMBER_NODE
                    }
                    RelMemberType::Way => {
                        if let Some((wl, wa)) = ways.get(m.member_id) {
                            lons.extend_from_slice(wl);
                            lats.extend_from_slice(wa);
                        }
                        MEMBER_WAY
                    }
                    RelMemberType::Relation => MEMBER_REL,
                };
                for k in before..lons.len() {
                    bbox.add(lons[k], lats[k]);
                }
                if let Some(why) = id_problem(m.member_id) {
                    bail!(
                        "relation {id} has member {} {}: {why}",
                        crate::pbf::type_name(ty),
                        m.member_id
                    );
                }
                out.refs.push(ref_key(ty as usize, m.member_id, REL, id)?);
                mem.push((ty, m.member_id, role, (lons.len() - before) as u32));
            }
            let home = Tile::home_of(&bbox, id);
            let i = w.slot(partition_of(home, opts.part_zoom));
            let info = Info::of(&rel.info())?;
            let meta = meta_of(w, i, 2, id, &info)?;
            let b = &mut w.batches[i];
            out.with_meta += info.any() as u64;
            let row = b.push_rel(id, meta);
            for t in tags(block.raw_stringtable(), rel.raw_tags()) {
                let (k, v) = t.with_context(|| format!("relation {id}: tags"))?;
                let k = b.strings.intern(k.as_bytes());
                let v = b.strings.intern(v.as_bytes());
                b.push_rel_tag(k, v);
            }
            let mut at = 0usize;
            for &(ty, mid, role, n) in &mem {
                let role = b.strings.intern(role.as_bytes());
                b.push_member(ty, mid, role);
                let n = n as usize;
                b.g_lon.extend_from_slice(&lons[at..at + n]);
                b.g_lat.extend_from_slice(&lats[at..at + n]);
                if let Some(s) = b.m_geom.last_mut() {
                    s.len = n as u32;
                }
                at += n;
            }
            if rings::is_area_relation(b, row) {
                let words = rings::assemble(b, row);
                b.set_rings(&words);
            }
            out.count += 1;
            out.members += mem.len() as u64;
            out.vertices += lons.len() as u64;
            let page = id as u64 >> PAGE_BITS;
            if home != last.0 || page != last.1 {
                out.runs.push((id, home));
                last = (home, page);
            }
        }
    }
    w.after_block(opts.spill_batch, spill)?;
    Ok(out)
}

/// An element placed in the quadtree.
#[derive(Clone, Copy)]
pub struct Item {
    pub key: u64,
    pub z: u8,
    pub kind: u8,
    pub row: u32,
    pub w: u32,
}

/// Every row of `b` as an item at its home tile, sorted in path order.
pub fn items_of(b: &Batch) -> Vec<Item> {
    let n: Vec<u32> = (0..b.n_id.len() as u32).collect();
    let w: Vec<u32> = (0..b.w_id.len() as u32).collect();
    let r: Vec<u32> = (0..b.r_id.len() as u32).collect();
    items_of_rows(b, &n, &w, &r)
}

/// The given rows of `b` as items at their home tiles, sorted in path order.
pub fn items_of_rows(b: &Batch, nodes: &[u32], ways: &[u32], rels: &[u32]) -> Vec<Item> {
    let mut items = Vec::with_capacity(nodes.len() + ways.len() + rels.len());
    for &row in nodes {
        let (key, z) = b.node_home(row).path_key();
        items.push(Item {
            key,
            z,
            kind: 0,
            row,
            w: b.node_weight(row),
        });
    }
    for &row in ways {
        let (key, z) = b.way_home(row).path_key();
        items.push(Item {
            key,
            z,
            kind: 1,
            row,
            w: b.way_weight(row),
        });
    }
    for &row in rels {
        let (key, z) = b.rel_home(row).path_key();
        items.push(Item {
            key,
            z,
            kind: 2,
            row,
            w: b.rel_weight(row),
        });
    }
    items.sort_unstable_by_key(|i| (i.key, i.z));
    items
}

/// Cut features that all go to tile `t` into pieces of at most `bound`
/// each, by type and ID. `f` gets the tile, the piece number and the piece.
/// A feature heavier than the bound is a piece of its own.
pub fn cut_pieces(
    t: Tile,
    b: &Batch,
    items: &mut [Item],
    bound: u64,
    f: &mut impl FnMut(Tile, u32, &mut [Item]) -> Result<()>,
) -> Result<()> {
    let total: u64 = items.iter().map(|i| i.w as u64).sum();
    if total <= bound {
        return f(t, 0, items);
    }
    sort_for_block(b, items);
    // Pieces of equal weight, as few as the bound allows.
    let pieces = total.div_ceil(bound);
    let target = total.div_ceil(pieces);
    let mut rest = items;
    let mut piece = 0u32;
    while !rest.is_empty() {
        let mut w = 0u64;
        let mut n = 0usize;
        while n < rest.len() && (n == 0 || w + rest[n].w as u64 <= target) {
            w += rest[n].w as u64;
            n += 1;
        }
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(n);
        f(t, piece, head)?;
        piece += 1;
        rest = tail;
    }
    Ok(())
}

/// Split the items of tile `t`'s subtree into blocks. A subtree that fits
/// the bound is one block. Otherwise the features homed exactly at `t` form
/// its block, or several if they exceed the bound themselves, and each
/// child subtree is split in turn. `f` gets the tile, the number of the
/// piece among the tile's blocks, and the piece.
pub fn split_tree(
    t: Tile,
    b: &Batch,
    items: &mut [Item],
    bound: u64,
    f: &mut impl FnMut(Tile, u32, &mut [Item]) -> Result<()>,
) -> Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    if !t.is_spatial() {
        // Features without geometry: by ID group.
        let mut rest = items;
        while !rest.is_empty() {
            let (k, z) = (rest[0].key, rest[0].z);
            let n = rest.partition_point(|it| it.key == k);
            let (group, r) = std::mem::take(&mut rest).split_at_mut(n);
            cut_pieces(Tile::non_spatial(z, k), b, group, bound, f)?;
            rest = r;
        }
        return Ok(());
    }
    let total: u64 = items.iter().map(|i| i.w as u64).sum();
    let (tk, tz) = t.path_key();
    if total <= bound {
        return f(t, 0, items);
    }
    let own = items.partition_point(|it| it.key == tk && it.z == tz);
    if tz >= ZMAX || own == items.len() {
        return cut_pieces(t, b, items, bound, f);
    }
    let (mine, mut rest) = items.split_at_mut(own);
    if !mine.is_empty() {
        cut_pieces(t, b, mine, bound, f)?;
    }
    for dx in 0..2 {
        for dy in 0..2 {
            let c = Tile::new(tz + 1, t.x() * 2 + dx, t.y() * 2 + dy);
            let end = c.path_end();
            let n = rest.partition_point(|it| it.key < end);
            let (sub, r) = std::mem::take(&mut rest).split_at_mut(n);
            split_tree(c, b, sub, bound, f)?;
            rest = r;
        }
    }
    Ok(())
}

/// Type and ID of an item.
pub fn item_id(b: &Batch, it: &Item) -> (usize, i64) {
    match it.kind {
        0 => (0, b.n_id[it.row as usize]),
        1 => (1, b.w_id[it.row as usize]),
        _ => (2, b.r_id[it.row as usize]),
    }
}

/// Order items as a block stores them: by type, then ID.
fn sort_for_block(b: &Batch, items: &mut [Item]) {
    items.sort_unstable_by_key(|it| item_id(b, it));
}

/// Encode the given items of `b` as one block.
pub fn encode_items(
    b: &Batch,
    items: &mut [Item],
    enc: &mut Encoder,
    out: &mut Vec<u8>,
) -> Result<()> {
    sort_for_block(b, items);
    let n0 = items.partition_point(|it| it.kind < 1);
    let n1 = items.partition_point(|it| it.kind < 2);
    let rows = |s: &[Item]| s.iter().map(|it| it.row).collect::<Vec<u32>>();
    enc.encode(
        b,
        &rows(&items[..n0]),
        &rows(&items[n0..n1]),
        &rows(&items[n1..]),
        out,
    )
}

thread_local! {
    /// The block encoder of a pool thread, kept between partitions.
    static ENCODER: std::cell::RefCell<Option<(i32, Result<Encoder>)>> = const { std::cell::RefCell::new(None) };
}

struct PartOut {
    blocks: Vec<(Tile, Vec<u8>)>,
    /// For each block of a tile that has several, and each element type in
    /// it: the type, the smallest ID and the block. The blocks of a tile
    /// are cut in (type, ID) order, so these are the boundaries between
    /// them.
    bounds: Vec<(usize, i64, Tile)>,
    /// Elements in tiles that have more than one block.
    placed: u64,
    frame_bytes: [u64; NFRAMES],
    frame_raw: [u64; NFRAMES],
}

/// Scratch bytes from which a partition's blocks are encoded by the pool
/// instead of by the thread that read it. A thread that waits for the pool
/// takes other tasks meanwhile, whole partitions among them, and its own
/// result is late by as long as those take; so only the few partitions
/// that would otherwise hold one thread for seconds are worth it.
const PARALLEL_PARTITION: u64 = 16 << 20;

fn build_partition(
    part: Tile,
    chunks: &[(u64, u32)],
    spill: &Spill,
    opts: &BuildOpts,
    meta: bool,
) -> Result<PartOut> {
    let mut pb = Batch::new();
    spill.load(chunks, &mut pb)?;
    let mut items = items_of(&pb);
    let large = chunks.iter().map(|c| c.1 as u64).sum::<u64>() >= PARALLEL_PARTITION;
    // Decide the blocks first, then encode them.
    let base = items.as_ptr() as usize;
    let mut ranges: Vec<(Tile, usize, usize)> = Vec::new();
    split_tree(
        part,
        &pb,
        &mut items,
        opts.target_weight as u64,
        &mut |t, piece, its| {
            if piece > u16::MAX as u32 {
                bail!("tile {t:?} needs more than {} blocks", u16::MAX);
            }
            let start = (its.as_ptr() as usize - base) / std::mem::size_of::<Item>();
            ranges.push((t.with_part(piece as u16), start, its.len()));
            Ok(())
        },
    )?;
    let several: HashSet<Tile> = ranges
        .iter()
        .filter(|r| r.0.part() != 0)
        .map(|r| r.0.tile())
        .collect();
    let mut bounds: Vec<(usize, i64, Tile)> = Vec::new();
    let mut placed = 0u64;
    for &(t, start, len) in ranges.iter().filter(|r| several.contains(&r.0.tile())) {
        let mut first = [i64::MAX; 3];
        for it in &items[start..start + len] {
            let (ty, id) = item_id(&pb, it);
            first[ty] = first[ty].min(id);
        }
        placed += len as u64;
        bounds.extend(
            (0..3)
                .filter(|&ty| first[ty] != i64::MAX)
                .map(|ty| (ty, first[ty], t)),
        );
    }
    type Encoded = (Tile, Vec<u8>, [u64; NFRAMES], [u64; NFRAMES]);
    let encode =
        |enc: &mut Result<Encoder>, &(t, start, len): &(Tile, usize, usize)| -> Result<Encoded> {
            let enc = enc.as_mut().map_err(|e| anyhow::anyhow!("{e}"))?;
            enc.meta = meta;
            let mut its = items[start..start + len].to_vec();
            let mut out = Vec::new();
            encode_items(&pb, &mut its, enc, &mut out)?;
            let stats = (enc.frame_bytes, enc.frame_raw);
            enc.frame_bytes = [0; NFRAMES];
            enc.frame_raw = [0; NFRAMES];
            Ok((t, out, stats.0, stats.1))
        };
    let encoded: Vec<Result<Encoded>> = if large {
        ranges
            .par_iter()
            .map_init(|| Encoder::new(opts.level), encode)
            .collect()
    } else {
        ENCODER.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.as_ref().is_none_or(|(level, _)| *level != opts.level) {
                *slot = Some((opts.level, Encoder::new(opts.level)));
            }
            let Some((_, enc)) = slot.as_mut() else {
                return Vec::new();
            };
            ranges.iter().map(|r| encode(enc, r)).collect()
        })
    };
    let mut po = PartOut {
        blocks: Vec::with_capacity(encoded.len()),
        bounds,
        placed,
        frame_bytes: [0; NFRAMES],
        frame_raw: [0; NFRAMES],
    };
    for e in encoded {
        let (t, mut out, fb, fr) = e?;
        crate::block::stamp_address(&mut out, t.0)?;
        po.blocks.push((t, out));
        for f in 0..NFRAMES {
            po.frame_bytes[f] += fb[f];
            po.frame_raw[f] += fr[f];
        }
    }
    Ok(po)
}

/// Refuse an output that cannot or should not be replaced, before any work
/// is done: one in a directory that does not exist or cannot be written,
/// the input itself, a file that cannot be written, a file that is not a
/// Mosaic file (nor what an interrupted build leaves), or a file that is
/// being read or written. `Store::create` checks readers and writers again
/// when it replaces it.
fn check_output(input: &Path, output: &Path) -> Result<()> {
    use crate::store::{MAGIC, SB_SIZE};
    use std::os::unix::fs::{FileExt, MetadataExt};
    let Ok(out) = std::fs::metadata(output) else {
        let dir = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        if !dir.is_dir() {
            bail!(
                "{}: the directory {} does not exist",
                output.display(),
                dir.display()
            );
        }
        if !writable_dir(dir) {
            bail!(
                "{}: the directory {} cannot be written",
                output.display(),
                dir.display()
            );
        }
        return Ok(());
    };
    let inp = std::fs::metadata(input).with_context(|| format!("open {}", input.display()))?;
    if out.dev() == inp.dev() && out.ino() == inp.ino() {
        bail!(
            "the output {} is the input; not replacing it",
            output.display()
        );
    }
    if !out.is_file() {
        bail!("{} exists and is not a regular file", output.display());
    }
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(output)
        .with_context(|| format!("{} exists and cannot be written", output.display()))?;
    // A Mosaic file has a superblock in slot 0 or slot 1; a file of the
    // prototype starts with its magic. A build starts from an empty file
    // and writes the superblock last, so an interrupted one leaves zeros
    // where the superblocks go, and the lock file it made names the file.
    let mut head = vec![0u8; 2 * SB_SIZE as usize];
    let n = f
        .read_at(&mut head, 0)
        .with_context(|| format!("read {}", output.display()))?;
    let head = &head[..n];
    let at = |off: usize| head.get(off..off + MAGIC.len());
    let mosaic = at(0) == Some(&MAGIC[..])
        || at(SB_SIZE as usize) == Some(&MAGIC[..])
        || head.starts_with(b"MOSAIC");
    let interrupted = head.iter().all(|&b| b == 0) && (n == 0 || crate::lock::names(output, &f));
    if !mosaic && !interrupted {
        bail!(
            "{} exists and is not a Mosaic file; not replacing it (remove it first)",
            output.display()
        );
    }
    let w = crate::lock::Writer::acquire(output, &f)?;
    if let Some(g) = w.oldest_reader()? {
        bail!(
            "{} is being read (generation {g}); not replacing it",
            output.display()
        );
    }
    Ok(())
}

/// Whether files can be made in the directory `dir`.
fn writable_dir(dir: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let Ok(c) = std::ffi::CString::new(dir.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: access reads a NUL-terminated path and changes nothing.
    unsafe { libc::access(c.as_ptr(), libc::W_OK | libc::X_OK) == 0 }
}

pub fn build(input: &Path, output: &Path, opts: &BuildOpts) -> Result<BuildReport> {
    let mut rep = BuildReport::default();
    let mut ph = Phases::default();
    check_output(input, output)?;
    let idx = PbfIndex::open(input)?;
    ph.mark("index blobs");

    let spill = Spill::create(&opts.tmp, "spill")?;
    let workers = Workers::new(opts.buffer)?;

    // Which ways do relations refer to? IDs that cannot be stored are
    // reported by the relation pass.
    let member_ids: Vec<Vec<i64>> = idx.unordered(idx.rel_range(), |block| {
        let mut ids = Vec::new();
        for g in block.groups() {
            for rel in g.relations() {
                for m in rel.members() {
                    if m.member_type == RelMemberType::Way && id_problem(m.member_id).is_none() {
                        ids.push(m.member_id);
                    }
                }
            }
        }
        Ok(ids)
    })?;
    let mut member_ids: Vec<i64> = member_ids.into_iter().flatten().collect();
    member_ids.par_sort_unstable();
    member_ids.dedup();
    let members = IdSet::from_sorted(&member_ids);
    drop(member_ids);
    ph.mark("scan relation members");

    // Elements that carry metadata, and the extent of the data.
    let mut with_meta = 0u64;
    let mut data_bbox = BBox::EMPTY;

    // Nodes.
    let mut node_writer = NodeIndexWriter::create(&opts.tmp)?;
    let mut idmaps: [IdMapBuilder; 3] = Default::default();
    let mut order = Order::default();
    idx.ordered(
        idx.node_range(),
        |block| node_block(block, &mut *workers.get()?, opts, &spill),
        |out: NodeOut| {
            order.next(&out.span)?;
            node_writer.append(&out.ids, &out.xy)?;
            rep.tagged_nodes += out.tagged;
            with_meta += out.with_meta;
            let (a, b) = (out.bbox, &mut data_bbox);
            if !a.is_empty() {
                b.add(a.min_lon, a.min_lat);
                b.add(a.max_lon, a.max_lat);
            }
            for (id, t) in out.runs {
                idmaps[NODE].push(id, t)?;
            }
            Ok(())
        },
    )?;
    if !node_writer.sorted {
        bail!("node IDs in the input are not sorted; sort it first (osmium sort)");
    }
    rep.counts[NODE] = node_writer.count;
    let nodes = node_writer.finish()?;
    rep.node_index = (nodes.set_bytes(), rep.counts[NODE] * 8);
    workers.flush_all(&spill)?;
    ph.mark("nodes");

    // Ways.
    let mut refs: Vec<u128> = Vec::new();
    let mut way_geoms = WayGeoms::default();
    let mut order = Order::default();
    idx.ordered(
        idx.way_range(),
        |block| way_block(block, &mut *workers.get()?, opts, &spill, &nodes, &members),
        |out: WayOut| {
            order.next(&out.span)?;
            rep.counts[WAY] += out.count;
            with_meta += out.with_meta;
            rep.way_refs += out.refs;
            rep.missing_way_nodes += out.missing;
            for (n, w) in out.dangling {
                refs.push(ref_key(NODE, n, WAY, w)?);
            }
            let mut at = 0usize;
            for (id, n) in out.geoms {
                let n = n as usize;
                way_geoms.push(id, &out.glon[at..at + n], &out.glat[at..at + n]);
                at += n;
            }
            for (id, t) in out.runs {
                idmaps[WAY].push(id, t)?;
            }
            Ok(())
        },
    )?;
    workers.flush_all(&spill)?;
    rep.member_ways = way_geoms.len() as u64;
    ph.mark("ways");

    // Relations.
    let mut order = Order::default();
    idx.ordered(
        idx.rel_range(),
        |block| {
            rel_block(
                block,
                &mut *workers.get()?,
                opts,
                &spill,
                &nodes,
                &way_geoms,
            )
        },
        |out: RelOut| {
            order.next(&out.span)?;
            rep.counts[REL] += out.count;
            with_meta += out.with_meta;
            rep.rel_members += out.members;
            rep.rel_vertices += out.vertices;
            refs.extend(out.refs);
            for (id, t) in out.runs {
                idmaps[REL].push(id, t)?;
            }
            Ok(())
        },
    )?;
    workers.flush_all(&spill)?;
    drop(workers);
    drop(way_geoms);
    drop(nodes);
    ph.mark("relations");

    // A file in which no element carries metadata is marked as such, and
    // its blocks have no metadata frames. A file in which some do keeps
    // zeros for the others, as the PBF reader reports them.
    let has_meta = with_meta > 0;

    // Partitions to blocks.
    let (spill_bytes, parts) = spill.take_index()?;
    let mut parts: Vec<(Tile, Vec<(u64, u32)>)> =
        parts.into_iter().map(|(k, c)| (Tile(k), c)).collect();
    rep.spill_bytes = spill_bytes;
    parts.sort_unstable_by_key(|p| p.0.path_key());
    let mut store = Store::create(output, opts.target_weight)?;
    store.sync = opts.sync;
    // Per element type and tile with several blocks: (first ID, block).
    let mut bounds: [HashMap<Tile, Vec<(i64, Tile)>>; 3] = Default::default();
    // Every block address, for the roots of the ID map pass.
    let mut addrs: Vec<Tile> = Vec::new();
    // Partitions differ in size by orders of magnitude and each is read
    // back by one thread, so they are started by weight, not by count. In
    // memory a partition is about ten times its scratch bytes while it is
    // worked on and about once its scratch bytes as finished blocks. The
    // partitions behind a large one are worked on while it is read; their
    // blocks wait for it. Both bounds are shares of the buffer budget: they
    // are about memory, not about any machine's speed.
    let window = crate::util::Window {
        active: (opts.buffer as u64 / 8).max(1),
        waiting: (opts.buffer as u64 / 2).max(1),
    };
    rep.partitions = (
        parts.len() as u64,
        parts
            .iter()
            .map(|p| p.1.iter().map(|c| c.1 as u64).sum::<u64>())
            .max()
            .unwrap_or(0),
    );
    crate::util::in_order(
        &parts,
        window,
        |(_, chunks)| chunks.iter().map(|c| c.1 as u64).sum(),
        |(part, chunks)| build_partition(*part, chunks, &spill, opts, has_meta),
        |out| {
            let out = out?;
            rep.placed += out.placed;
            for (ty, id, addr) in out.bounds {
                bounds[ty].entry(addr.tile()).or_default().push((id, addr));
            }
            let (tiles, bytes): (Vec<Tile>, Vec<Vec<u8>>) = out.blocks.into_iter().unzip();
            let exts = store.append_all(&bytes)?;
            for (t, e) in tiles.into_iter().zip(exts) {
                addrs.push(t);
                if store.dir.set(t, e)?.is_some() {
                    bail!("two blocks for tile {t:?}");
                }
                rep.blocks += 1;
                rep.block_bytes += e.len as u64;
            }
            for f in 0..NFRAMES {
                rep.frame_bytes[f] += out.frame_bytes[f];
                rep.frame_raw[f] += out.frame_raw[f];
            }
            Ok(())
        },
    )?;
    drop(spill);
    ph.mark("blocks");

    // The ID maps were collected as element ID to home tile. Now that the
    // block roots are known, store the root instead: neighbouring elements
    // share a block far more often than a home tile, so runs get longer.
    // A root with several blocks holds only elements homed at it, each
    // block a range of IDs: a run homed there is cut where the next block
    // begins.
    for list in bounds.iter_mut().flat_map(|m| m.values_mut()) {
        list.sort_unstable_by_key(|e| e.0);
    }
    let roots = crate::store::Roots::of(&addrs);
    drop(addrs);
    let gen = store.sb.generation + 1;
    for (ty, b) in idmaps.iter_mut().enumerate() {
        b.finish();
        rep.idmap_home_runs[ty] = b.runs;
        let roots = &roots;
        let bounds = &bounds[ty];
        let done = std::mem::take(&mut b.done);
        let before = store.written[1];
        let mut w = store.node_writer(1);
        let mut tree = BulkLoader::<Tile>::new(K_IDMAP_NODE, gen);
        let mut last: Option<Tile> = None;
        let mut runs = 0u64;
        // A chunk of pages at a time, so that the runs are never all in
        // memory.
        for chunk in done.chunks(256) {
            let remapped: Vec<Vec<(i64, Tile)>> = chunk
                .par_iter()
                .map(|(pn, bytes)| -> Result<Vec<(i64, Tile)>> {
                    let base = (*pn as i64) << PAGE_BITS;
                    let page = Page::decode(bytes)?.remap_runs(|start, end, t, emit| {
                        if t == Tile::ABSENT {
                            return emit(start, t);
                        }
                        let root = roots.root_of(t);
                        let Some(list) = bounds.get(&root) else {
                            return emit(start, root);
                        };
                        // The block of the first ID of the run, then every
                        // block that begins inside the run.
                        let (lo, hi) = (base + start as i64, base + end as i64);
                        let i = list.partition_point(|b| b.0 <= lo);
                        emit(start, list[i.saturating_sub(1)].1);
                        for b in list[i..].iter().take_while(|b| b.0 < hi) {
                            emit((b.0 - base) as u32, b.1);
                        }
                    });
                    Ok(page.run_list().map(|(s, t)| (base + s as i64, t)).collect())
                })
                .collect::<Result<_>>()?;
            for (id, t) in remapped.into_iter().flatten() {
                if last != Some(t) {
                    tree.push(id as u128, t, &mut w)?;
                    last = Some(t);
                    runs += 1;
                }
            }
        }
        drop(done);
        let (root, height) = tree.finish(&mut w)?;
        w.finish()?;
        drop(w);
        store.idmaps[ty].install(root, height)?;
        rep.idmap_runs[ty] = runs;
        rep.idmap_bytes[ty] = store.written[1] - before;
    }
    // The reference tree.
    refs.par_sort_unstable();
    refs.dedup();
    rep.refs = refs.len() as u64;
    {
        let mut w = store.node_writer(2);
        let mut tree = BulkLoader::<()>::new(K_REFS_NODE, gen);
        for k in refs {
            tree.push(k, (), &mut w)?;
        }
        let (root, height) = tree.finish(&mut w)?;
        w.finish()?;
        drop(w);
        store.refs.install(root, height)?;
    }
    store.sb.counts = rep.counts;
    store.sb.repl_seq = idx.repl_seq;
    store.sb.repl_ts = idx.repl_ts;
    store.sb.repl_url = idx.repl_url.clone();
    store.sb.bbox = data_bbox;
    if !has_meta {
        store.sb.incompat |= crate::store::INCOMPAT_NO_METADATA;
    }
    store.commit()?;
    rep.file_bytes = store.file_len();
    ph.mark("ID maps and commit");

    rep.phases = ph.rows;
    rep.peak_rss_mib = peak_rss_mib();
    Ok(rep)
}

impl BuildReport {
    pub fn print(&self, input_bytes: u64) {
        let total: u64 = self.frame_bytes.iter().sum();
        println!("elements: {} nodes ({} tagged), {} ways ({} refs, {} missing nodes), {} relations ({} members, {} inline vertices, {} distinct member ways); {} entries in the reference tree",
            self.counts[0], self.tagged_nodes, self.counts[1], self.way_refs, self.missing_way_nodes,
            self.counts[2], self.rel_members, self.rel_vertices, self.member_ways, self.refs);
        println!("blocks: {} holding {:.1} MiB (mean {:.1} KiB); {} elements are in tiles with more than one block",
            self.blocks, mib(self.block_bytes),
            self.block_bytes as f64 / 1024.0 / self.blocks.max(1) as f64, self.placed);
        println!("frames (stored MiB, share, raw MiB):");
        for f in 0..NFRAMES {
            println!(
                "  {:<20} {:>10.1} {:>6.1}% {:>10.1}",
                crate::block::FRAME_NAMES[f],
                mib(self.frame_bytes[f]),
                100.0 * self.frame_bytes[f] as f64 / total.max(1) as f64,
                mib(self.frame_raw[f])
            );
        }
        for (ty, name) in ["node", "way", "relation"].iter().enumerate() {
            println!(
                "{name} ID map: {} runs ({} by home tile), {:.1} MiB ({:.3} bytes per element)",
                self.idmap_runs[ty],
                self.idmap_home_runs[ty],
                mib(self.idmap_bytes[ty]),
                self.idmap_bytes[ty] as f64 / self.counts[ty].max(1) as f64
            );
        }
        println!(
            "temporary: node coordinates {:.1} MiB mapped and node IDs {:.1} MiB in memory, spill {:.1} MiB in {} partitions, the largest {:.1} MiB",
            mib(self.node_index.1),
            mib(self.node_index.0),
            mib(self.spill_bytes),
            self.partitions.0,
            mib(self.partitions.1)
        );
        println!(
            "file: {:.1} MiB, {:.3}x the input ({:.1} MiB)",
            mib(self.file_bytes),
            self.file_bytes as f64 / input_bytes.max(1) as f64,
            mib(input_bytes)
        );
        let (wall, cpu) = self
            .phases
            .iter()
            .fold((0.0, 0.0), |a, r| (a.0 + r.1, a.1 + r.2));
        println!(
            "time: {wall:.1} s wall, {cpu:.1} s cpu, peak RSS {:.0} MiB",
            self.peak_rss_mib
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pbf::testpbf::*;
    use crate::scan::{digest_mosaic, digest_pbf};

    fn scratch(name: &str) -> crate::util::TestDir {
        let d = crate::util::TestDir::new(format!("mosaic-build-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn opts(dir: &Path) -> BuildOpts {
        BuildOpts {
            part_zoom: 11,
            target_weight: 8192,
            level: 3,
            spill_batch: 1 << 20,
            buffer: 64 << 20,
            tmp: dir.to_path_buf(),
            sync: false,
        }
    }

    /// Build the PBF of `blocks`; the output path and the result.
    fn try_build(dir: &Path, name: &str, blocks: &[Vec<u8>]) -> (PathBuf, Result<BuildReport>) {
        let input = write(dir, &format!("{name}.osm.pbf"), &plain(blocks));
        let output = dir.join(format!("{name}.mosaic"));
        std::fs::remove_file(&output).ok();
        let r = build(&input, &output, &opts(dir));
        (output, r)
    }

    /// The file reads back to its source and is consistent.
    fn check_file(output: &Path, input: &Path) -> Store {
        let s = Store::open(output, false).unwrap();
        let rep = crate::verify::verify_with(&s, 1 << 20).unwrap();
        assert_eq!(rep.errors, 0, "{:#?}", rep.messages);
        let (dm, _) = digest_mosaic(&s, false).unwrap();
        let (dp, _) = digest_pbf(input, false).unwrap();
        assert_eq!(
            (dm.count, dm.sum, dm.xor),
            (dp.count, dp.sum, dp.xor),
            "the file does not read back to its source"
        );
        s
    }

    fn nodes(ids: &[i64]) -> Vec<u8> {
        let n: Vec<(i64, i32, i32)> = ids
            .iter()
            .map(|&i| (i, 10 + (i & 0xffff) as i32, 20))
            .collect();
        dense(&n, &[(1, vec![1; ids.len()])])
    }

    /// Inputs that are not sorted, hold an element twice, or hold what the
    /// format cannot store are refused with a message that says why, and no
    /// output is written. Before, ways and relations out of order or twice
    /// were built into a file that held them twice or not at all, and an ID
    /// near 2^62 ran the build out of memory.
    #[test]
    fn refuses_what_cannot_be_stored() {
        let dir = scratch("refuse");
        let big = 1i64 << 62;
        let cases: Vec<(&str, Vec<Vec<u8>>, &str)> = vec![
            ("dup-node", vec![nodes(&[1, 2, 2])], "node 2 twice"),
            (
                "dup-node-blocks",
                vec![nodes(&[1, 2]), nodes(&[2, 3])],
                "node 2 twice",
            ),
            ("unsorted-nodes", vec![nodes(&[1, 3, 2])], "not sorted"),
            (
                "unsorted-node-blocks",
                vec![nodes(&[5, 6]), nodes(&[1, 2])],
                "not sorted",
            ),
            (
                "dup-way",
                vec![nodes(&[1]), ways(&[(3, vec![1]), (3, vec![1])])],
                "way 3 twice",
            ),
            (
                "dup-way-blocks",
                vec![nodes(&[1]), ways(&[(3, vec![1])]), ways(&[(3, vec![1])])],
                "way 3 twice",
            ),
            (
                "unsorted-ways",
                vec![nodes(&[1]), ways(&[(5, vec![1]), (3, vec![1])])],
                "not sorted",
            ),
            (
                "unsorted-way-blocks",
                vec![nodes(&[1]), ways(&[(5, vec![1])]), ways(&[(3, vec![1])])],
                "not sorted",
            ),
            (
                "dup-rel",
                vec![relations(&[(3, vec![(0, 1)]), (3, vec![(0, 1)])])],
                "relation 3 twice",
            ),
            (
                "unsorted-rel-blocks",
                vec![
                    relations(&[(5, vec![(0, 1)])]),
                    relations(&[(3, vec![(0, 1)])]),
                ],
                "not sorted",
            ),
            (
                "ways-first",
                vec![ways(&[(3, vec![1])]), nodes(&[1])],
                "not sorted",
            ),
            (
                "rels-first",
                vec![
                    relations(&[(3, vec![(0, 1)])]),
                    nodes(&[1]),
                    ways(&[(3, vec![1])]),
                ],
                "not sorted",
            ),
            (
                "rel-between",
                vec![
                    nodes(&[1]),
                    relations(&[(3, vec![(0, 1)])]),
                    ways(&[(3, vec![1])]),
                ],
                "not sorted",
            ),
            ("negative-node", vec![nodes(&[-1, 1])], "negative IDs"),
            (
                "negative-way",
                vec![nodes(&[1]), ways(&[(-3, vec![1])])],
                "negative IDs",
            ),
            (
                "negative-ref",
                vec![nodes(&[1]), ways(&[(3, vec![1, -2])])],
                "negative IDs",
            ),
            (
                "negative-member",
                vec![relations(&[(3, vec![(1, -1)])])],
                "negative IDs",
            ),
            ("big-node", vec![nodes(&[1, big])], "2^62"),
            (
                "big-way",
                vec![nodes(&[1]), ways(&[(big, vec![1])])],
                "2^62",
            ),
            (
                "big-ref",
                vec![nodes(&[1]), ways(&[(3, vec![big])])],
                "2^62",
            ),
            (
                "big-member",
                vec![relations(&[(3, vec![(1, big + 1)])])],
                "2^62",
            ),
            ("big-rel", vec![relations(&[(big, vec![(0, 1)])])], "2^62"),
            (
                "lat",
                vec![dense(&[(1, 0, 900_000_001)], &[])],
                "out of range",
            ),
            (
                "lon",
                vec![dense(&[(1, -1_800_000_001, 0)], &[])],
                "out of range",
            ),
            (
                "deleted",
                vec![dense(
                    &[(1, 0, 0), (2, 0, 0)],
                    &[(1, vec![1, 2]), (6, vec![1, 0])],
                )],
                "marked deleted",
            ),
            (
                "old-time",
                vec![dense(&[(1, 0, 0)], &[(1, vec![1]), (2, vec![-1000])])],
                "timestamp -1000 s",
            ),
            (
                "late-time",
                vec![dense(&[(1, 0, 0)], &[(1, vec![1]), (2, vec![1 << 32])])],
                "2106",
            ),
            (
                "changeset",
                vec![dense(&[(1, 0, 0)], &[(1, vec![1]), (3, vec![1 << 32])])],
                "changeset 4294967296",
            ),
            // A latitude of 429 degrees through the block's lat_offset,
            // which wraps to 0 when narrowed to 32 bits.
            (
                "lat-offset",
                vec![[dense(&[(1, 0, 20)], &[]), int(19, (1 << 32) * 100)].concat()],
                "out of range",
            ),
            (
                "lon-offset",
                vec![[dense(&[(1, 0, 20)], &[]), int(20, (1 << 32) * 100)].concat()],
                "out of range",
            ),
            (
                "member-type",
                vec![relations(&[(1, vec![(7, 1)])])],
                "damaged: the PBF reader failed",
            ),
        ];
        for (name, blocks, want) in cases {
            let (out, r) = try_build(&dir, name, &blocks);
            let e = format!("{:#}", r.err().unwrap_or_else(|| panic!("{name}: built")));
            assert!(e.contains(want), "{name}: {e}");
            assert!(!out.exists(), "{name}: an output was written");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// IDs up to 2^62 - 1, coordinates at the edges of the world, missing
    /// nodes and members, relations of relations. Before, an ID at or above
    /// 2^48 gave a wrong ID map, and a relation member way near 2^62 ran
    /// the build out of memory.
    #[test]
    fn builds_extreme_ids_and_coordinates() {
        let dir = scratch("extreme");
        let (hi, max) = ((1i64 << 48) + 5, (1i64 << 62) - 1);
        let n = dense(
            &[
                (0, -1_800_000_000, -900_000_000),
                (3, 1_800_000_000, 900_000_000),
                (4, 1_800_000_000, -900_000_000),
                (hi, 123_456_789, 45_678_901),
                (hi + 1, -123_456_789, -45_678_901),
                (max, 0, 0),
            ],
            &[(1, vec![1, 2, 3, 4, 5, 6])],
        );
        let w = ways(&[
            (0, vec![0, 3, 4, 0]),
            (5, vec![]),
            (hi, vec![3, hi, 99, hi + 1]),
            (hi + 1, vec![98, 97]),
            (max, vec![max]),
        ]);
        let r = relations(&[
            (0, vec![(2, max), (2, 0)]),
            (5, vec![(1, max), (1, hi), (0, 77), (1, 66), (2, 55)]),
            (hi, vec![(1, hi + 1)]),
            (max, vec![(2, 0), (1, 0), (0, hi + 1)]),
        ]);
        let (out, res) = try_build(&dir, "extreme", &[n, w, r]);
        let rep = res.unwrap();
        assert_eq!(rep.counts, [6, 5, 4]);
        let s = check_file(&out, &dir.join("extreme.osm.pbf"));
        for (ty, id) in [
            (NODE, max),
            (NODE, hi + 1),
            (WAY, hi),
            (WAY, max),
            (REL, hi),
            (REL, max),
        ] {
            assert!(s.idmap_get(ty, id).unwrap() != Tile::ABSENT, "{ty} {id}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Tags whose string table index is outside the table or whose string
    /// is not UTF-8 are refused by the build and by the digest that `check`
    /// compares. Before, the PBF reader ended an element's tags at such a
    /// tag without an error: the build dropped it and every tag after it,
    /// and `check` saw the same and called the file identical.
    #[test]
    fn refuses_damaged_strings() {
        let dir = scratch("strings");
        let st: &[&[u8]] = &[b"", b"a", b"b", b"c", b"\xff\xfe"];
        let n = nodes(&[1]);
        let cases: Vec<(&str, Vec<u8>, &str)> = vec![
            (
                "way-utf8",
                block_of(st, tagged_way(1, &[1, 4, 2], &[3, 3, 3])),
                "not UTF-8",
            ),
            (
                "way-key",
                block_of(st, tagged_way(1, &[1, 99, 2], &[3, 3, 3])),
                "outside the string table",
            ),
            (
                "way-value",
                block_of(st, tagged_way(1, &[1, 2], &[3, 99])),
                "outside the string table",
            ),
            (
                "way-keys",
                block_of(st, tagged_way(1, &[1, 2], &[3])),
                "more tag keys than values",
            ),
            (
                "rel-utf8",
                block_of(st, tagged_relation(1, &[1, 2], &[4, 3])),
                "not UTF-8",
            ),
            (
                "rel-key",
                block_of(st, tagged_relation(1, &[99], &[3])),
                "outside the string table",
            ),
            (
                "dense-key",
                block_of(st, tagged_dense(&[1, 3, 99, 3, 0])),
                "outside the string table",
            ),
            (
                "dense-negative",
                block_of(st, tagged_dense(&[-1, 3, 0])),
                "outside the string table",
            ),
            (
                "dense-utf8",
                block_of(st, tagged_dense(&[1, 4, 0])),
                "not UTF-8",
            ),
        ];
        for (name, block, want) in cases {
            let blocks = if name.starts_with("dense") {
                vec![block]
            } else {
                vec![n.clone(), block]
            };
            let (out, r) = try_build(&dir, name, &blocks);
            let e = format!("{:#}", r.err().unwrap_or_else(|| panic!("{name}: built")));
            assert!(e.contains(want), "{name}: {e}");
            assert!(!out.exists(), "{name}: an output was written");
            let e = format!(
                "{:#}",
                digest_pbf(&dir.join(format!("{name}.osm.pbf")), false).unwrap_err()
            );
            assert!(e.contains(want), "{name}: digest: {e}");
        }
        // The same tags with good strings build, and every tag is kept.
        let (out, r) = try_build(
            &dir,
            "good",
            &[n, block_of(st, tagged_way(1, &[1, 3, 2], &[3, 3, 3]))],
        );
        r.unwrap();
        let s = check_file(&out, &dir.join("good.osm.pbf"));
        let (d, _) = digest_mosaic(&s, false).unwrap();
        assert_eq!(d.count, [1, 1, 0]);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Blocks without elements (no groups, or a changeset only) between
    /// blocks of elements. Before, such a block made the index of the
    /// input put the start of the ways or relations too late, and the
    /// ways or relations before it were left out of the file without an
    /// error.
    #[test]
    fn builds_around_empty_blocks() {
        let dir = scratch("empty");
        let (e, c) = (empty_block(), changeset_block());
        let n = || nodes(&[1, 2, 3]);
        let w = |id: i64| ways(&[(id, vec![1, 2])]);
        let r = || relations(&[(1, vec![(1, 1)])]);
        let cases: Vec<(&str, Vec<Vec<u8>>, [u64; 3])> = vec![
            (
                "between-ways",
                vec![n(), w(1), w(2), e.clone(), w(3), r()],
                [3, 3, 1],
            ),
            (
                "trailing",
                vec![nodes(&[1]), nodes(&[2]), nodes(&[3]), w(1), e.clone()],
                [3, 1, 0],
            ),
            (
                "before-rels",
                vec![n(), w(1), e.clone(), w(2), r()],
                [3, 2, 1],
            ),
            (
                "changesets",
                vec![
                    c.clone(),
                    n(),
                    c.clone(),
                    w(1),
                    c.clone(),
                    c.clone(),
                    w(2),
                    c.clone(),
                    r(),
                    c.clone(),
                ],
                [3, 2, 1],
            ),
            (
                "many",
                vec![
                    n(),
                    e.clone(),
                    e.clone(),
                    e.clone(),
                    w(1),
                    e.clone(),
                    e.clone(),
                    w(2),
                    e.clone(),
                    w(3),
                    e.clone(),
                ],
                [3, 3, 0],
            ),
            (
                "nodes-only",
                vec![nodes(&[1]), e.clone(), e.clone(), nodes(&[2])],
                [2, 0, 0],
            ),
            ("no-elements", vec![e.clone(), c.clone()], [0, 0, 0]),
        ];
        for (name, blocks, want) in cases {
            let (out, res) = try_build(&dir, name, &blocks);
            let rep = res.unwrap_or_else(|err| panic!("{name}: {err:#}"));
            assert_eq!(rep.counts, want, "{name}");
            check_file(&out, &dir.join(format!("{name}.osm.pbf")));
        }
        // Out of order across empty blocks is still refused.
        for (name, blocks) in [
            (
                "unsorted-nodes",
                vec![nodes(&[5]), e.clone(), [nodes(&[3]), w(1)].concat()],
            ),
            (
                "unsorted-ways",
                vec![n(), w(5), e.clone(), e.clone(), w(4), r()],
            ),
            (
                "unsorted-types",
                vec![n(), w(5), e.clone(), nodes(&[9]), r()],
            ),
        ] {
            let err = format!("{:#}", try_build(&dir, name, &blocks).1.unwrap_err());
            assert!(err.contains("not sorted"), "{name}: {err}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Blocks that hold several element types, in groups of their own, as
    /// some writers make them: each pass reads its type from them.
    #[test]
    fn builds_blocks_of_mixed_types() {
        let dir = scratch("mixed");
        // Every block has the same string table, so that two blocks put
        // together are one block of two groups.
        let n1 = nodes(&[1, 2, 3]);
        let n2 = nodes(&[4, 5]);
        let w1 = ways(&[(1, vec![1, 2, 3]), (2, vec![3, 4])]);
        let w2 = ways(&[(3, vec![4, 5, 99])]);
        let r1 = relations(&[(1, vec![(1, 1), (1, 3), (0, 5)]), (2, vec![(2, 1)])]);
        let cases: Vec<(&str, Vec<Vec<u8>>)> = vec![
            (
                "one-block",
                vec![[n1.clone(), n2.clone(), w1.clone(), w2.clone(), r1.clone()].concat()],
            ),
            (
                "node-way",
                vec![
                    n1.clone(),
                    [n2.clone(), w1.clone()].concat(),
                    [w2.clone(), r1.clone()].concat(),
                ],
            ),
            (
                "node-rel",
                vec![
                    [n1.clone(), n2.clone()].concat(),
                    [w1.clone(), w2.clone()].concat(),
                    r1.clone(),
                ],
            ),
            (
                "no-ways",
                vec![n1.clone(), [n2.clone(), r1.clone()].concat()],
            ),
        ];
        for (name, blocks) in cases {
            let (out, r) = try_build(&dir, name, &blocks);
            let rep = r.unwrap_or_else(|e| panic!("{name}: {e:#}"));
            let want = if name == "no-ways" {
                [5, 0, 2]
            } else {
                [5, 3, 2]
            };
            assert_eq!(rep.counts, want, "{name}");
            check_file(&out, &dir.join(format!("{name}.osm.pbf")));
        }
        let e = format!(
            "{:#}",
            try_build(&dir, "mixed-unsorted", &[[w1, n1].concat()])
                .1
                .unwrap_err()
        );
        assert!(e.contains("not sorted"), "{e}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A file whose elements carry some metadata keeps it; only a file
    /// without any is marked `NO_METADATA`. Before, dense nodes lost their
    /// versions when the file lacked other metadata columns, and a file
    /// with timestamps but no versions lost its timestamps.
    #[test]
    fn keeps_partial_metadata() {
        let dir = scratch("meta");
        let pts = [(1, 10, 20), (2, 11, 21), (3, 12, 22)];
        let cases: Vec<(&str, Vec<(u64, Vec<i64>)>, bool)> = vec![
            ("version", vec![(1, vec![4, 5, 6])], true),
            ("timestamp", vec![(2, vec![1000, 2000, 3000])], true),
            ("user", vec![(4, vec![7, 7, 7]), (5, vec![1, 1, 1])], true),
            ("none", vec![], false),
        ];
        for (name, info, meta) in cases {
            let (out, r) = try_build(
                &dir,
                name,
                &[dense(&pts, &info), ways(&[(1, vec![1, 2, 3])])],
            );
            r.unwrap();
            let s = check_file(&out, &dir.join(format!("{name}.osm.pbf")));
            assert_eq!(s.sb.has_metadata(), meta, "{name}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The output is checked before any work: not the input, not a file of
    /// another kind, not a file being read. An earlier build, or what an
    /// interrupted one leaves, is replaced.
    #[test]
    fn output_checks() {
        let dir = scratch("output");
        let input = write(
            &dir,
            "in.osm.pbf",
            &plain(&[nodes(&[1, 2]), ways(&[(1, vec![1, 2])])]),
        );
        let pbf = std::fs::read(&input).unwrap();
        let o = opts(&dir);
        let e = format!("{:#}", build(&input, &input, &o).unwrap_err());
        assert!(e.contains("is the input"), "{e}");
        assert_eq!(std::fs::read(&input).unwrap(), pbf);

        let other = write(&dir, "notes.txt", b"some notes\n");
        let e = format!("{:#}", build(&input, &other, &o).unwrap_err());
        assert!(e.contains("not a Mosaic file"), "{e}");
        assert_eq!(std::fs::read(&other).unwrap(), b"some notes\n");

        // Zeros at the start are not enough: the slots of a fresh build
        // are found by their magic, and zeros only count as what an
        // interrupted build left when its lock file names the file. Before,
        // any file that began with eight zero bytes was replaced.
        let zeros = [&[0u8; 8][..], b"important data, not a Mosaic file\n"].concat();
        for (name, bytes) in [("zeros.dat", zeros), ("hundred-zeros.dat", vec![0u8; 100])] {
            let f = write(&dir, name, &bytes);
            let e = format!("{:#}", build(&input, &f, &o).unwrap_err());
            assert!(e.contains("not a Mosaic file"), "{name}: {e}");
            assert_eq!(std::fs::read(&f).unwrap(), bytes, "{name}");
        }

        // An empty file, and what an interrupted build leaves when it
        // writes in place, because it cannot write a temporary file next
        // to the output: an empty or sparse file and a lock file that
        // names it. Store::create takes the lock for the file at the path.
        let out = dir.join("out.mosaic");
        std::fs::write(&out, b"").unwrap();
        build(&input, &out, &o).unwrap();
        for len in [100u64, 1 << 20] {
            std::fs::write(&out, b"").unwrap();
            drop(Store::create(&out, 8192).unwrap());
            let f = std::fs::OpenOptions::new().write(true).open(&out).unwrap();
            f.set_len(len).unwrap();
            build(&input, &out, &o).unwrap_or_else(|e| panic!("{len}: {e:#}"));
        }
        // A built file has its superblock in slot 1 and zeros in slot 0; it
        // is replaced for its magic, also without a lock file.
        let head = std::fs::read(&out).unwrap();
        assert!(head[..8].iter().all(|&b| b == 0) && &head[4096..4104] == crate::store::MAGIC);
        std::fs::remove_file(dir.join("out.mosaic.lock")).unwrap();
        build(&input, &out, &o).unwrap();
        let reader = Store::open(&out, false).unwrap();
        let before = std::fs::read(&out).unwrap();
        let e = format!("{:#}", build(&input, &out, &o).unwrap_err());
        assert!(e.contains("being read"), "{e}");
        assert_eq!(std::fs::read(&out).unwrap(), before);
        drop(reader);
        let writer = Store::open(&out, true).unwrap();
        let e = format!("{:#}", build(&input, &out, &o).unwrap_err());
        assert!(e.contains("being written"), "{e}");
        assert_eq!(std::fs::read(&out).unwrap(), before);
        drop(writer);
        build(&input, &out, &o).unwrap();
        check_file(&out, &input);

        let e = format!(
            "{:#}",
            build(&input, &dir.join("no/such/dir/out.mosaic"), &o).unwrap_err()
        );
        assert!(e.contains("does not exist"), "{e}");

        // An output that cannot be written is refused before any work.
        // Before, the build ran every pass and failed only at the end.
        // Permissions do not hold back root.
        // SAFETY: geteuid has no preconditions.
        if unsafe { libc::geteuid() } != 0 {
            use std::os::unix::fs::PermissionsExt;
            let set = |p: &Path, mode: u32| {
                std::fs::set_permissions(p, std::fs::Permissions::from_mode(mode)).unwrap()
            };
            set(&out, 0o444);
            let e = format!("{:#}", build(&input, &out, &o).unwrap_err());
            assert!(e.contains("cannot be written"), "{e}");
            assert!(!e.contains("create"), "{e}");
            set(&out, 0o644);
            let ro = dir.join("read-only");
            std::fs::create_dir_all(&ro).unwrap();
            set(&ro, 0o555);
            let e = format!(
                "{:#}",
                build(&input, &ro.join("out.mosaic"), &o).unwrap_err()
            );
            set(&ro, 0o755);
            assert!(e.contains("cannot be written"), "{e}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A damaged input fails the build or, if every element still reads,
    /// builds a consistent file that holds those elements; it never
    /// panics. The digest reads the input as strictly as the build, so a
    /// tag the build dropped would show. Only a few mutations build: most
    /// break a blob, and many of the rest a string table index.
    #[test]
    fn damaged_input_does_not_panic() {
        use crate::util::fuzz::{mutate, no_panic, Rng};
        let dir = scratch("fuzz");
        let good = plain(&[
            nodes(&[1, 2, 3, 70_000]),
            ways(&[(1, vec![1, 2, 3, 1]), (2, vec![3, 70_000, 9])]),
            relations(&[(1, vec![(1, 1), (1, 2), (0, 3)]), (2, vec![(2, 1)])]),
        ]);
        let header = file(&[("OSMHeader", raw(&header()))]).len();
        let mut rng = Rng(0xb01d);
        let (mut built, mut refused) = (0, 0);
        for i in 0..300 {
            let bad = mutate(&mut rng, &good, header);
            no_panic(&format!("case {i}"), || {
                let input = write(&dir, "fuzz.osm.pbf", &bad);
                let out = dir.join("fuzz.mosaic");
                std::fs::remove_file(&out).ok();
                match build(&input, &out, &opts(&dir)) {
                    Ok(_) => {
                        check_file(&out, &input);
                        built += 1;
                    }
                    Err(_) => refused += 1,
                }
            });
        }
        assert!(
            built > 5 && refused > 10,
            "{built} built, {refused} refused"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
