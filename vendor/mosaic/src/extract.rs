//! Extracts of an area, and full export.
//!
//! An extract reads the blocks whose tiles can hold a feature that reaches
//! into the area, and nothing else. Selection uses only what is in those
//! blocks, because ways and relations carry their coordinates. The area is
//! a box or a polygon (`polygon.rs`). For a polygon, the tiles come from
//! its envelope, and a tile is dropped if its area, extended one tile
//! width east and north, does not meet the polygon. A tile that lies wholly
//! inside the polygon needs no test per point.
//!
//! The blocks of large tiles hold large relations, and every area lies
//! under some of them. Of those blocks an extract reads the relation boxes,
//! a few bytes per relation, and inflates the rest only when a box meets
//! the area.
//!
//! The PBF extract follows the strategies of `osmium extract`, so the two
//! can be compared element by element:
//!
//! - `simple`: nodes in the area, ways with a node in the area, relations
//!   whose first node or way member is such a node or way. osmium looks at
//!   that one member only, and so does this.
//! - `complete_ways`: as `simple`, and every node of those ways, and the
//!   parent relations of the selected relations, recursively. With
//!   `-S relations=false`, no relations.
//! - `smart`: as `complete_ways`, and for each relation selected by a
//!   member of the area that has a wanted type (`multipolygon` unless
//!   options say otherwise) and at least one tag, its node and way members
//!   and every node of those ways.
//!
//! A way member that a relation lists without coordinates is not in the
//! file, or has no nodes; `smart` does not look for it.

use crate::batch::{Batch, MEMBER_NODE, MEMBER_WAY};
use crate::block::{Decoder, M_ALL, M_GEOM, M_META, M_NT, M_NU, M_R, M_REFS, M_TAGS, M_W};
use crate::pbfwrite::PbfSink;
use crate::polygon::{Area, Cover, Rect};
use crate::store::{Directory, Extent, Store, REL, WAY};
use crate::tile::{BBox, Tile, NO_COORD, ZMAX};
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};

/// How an extract completes what it finds in the area; osmium's
/// strategies of the same names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Strategy {
    Simple,
    /// With `relations` false, osmium's `-S relations=false`: no relations.
    CompleteWays {
        relations: bool,
    },
    Smart(Smart),
}

/// Options of the `smart` strategy, osmium's `-S` options.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Smart {
    /// Relation types whose members are completed; empty for any type.
    pub types: Vec<Vec<u8>>,
    /// Members of other relations are completed when at least this
    /// percentage of their members is in the area; 100 for none.
    pub percent: u64,
    /// Tags of which a relation needs one to be completed, as keys or
    /// key-value pairs. Without the option any tag will do.
    pub tags: Option<Vec<(Vec<u8>, Option<Vec<u8>>)>>,
}

impl Default for Smart {
    fn default() -> Smart {
        Smart {
            types: vec![b"multipolygon".to_vec()],
            percent: 100,
            tags: None,
        }
    }
}

impl Strategy {
    /// A strategy by osmium's name, with osmium's `-S` options as
    /// `key=value` strings. A key without a value has the value `true`.
    /// As in osmium, the last value of a key counts, and unknown keys are
    /// ignored with a warning.
    pub fn parse(name: &str, options: &[String]) -> Result<Strategy> {
        let mut opts: BTreeMap<&str, &str> = BTreeMap::new();
        for o in options {
            let (k, v) = o.split_once('=').unwrap_or((o, "true"));
            opts.insert(k, v);
        }
        let known: &[&str] = match name {
            "simple" => &[],
            "complete_ways" => &["relations"],
            "smart" => &["types", "complete-partial-relations", "tags"],
            _ => bail!("unknown strategy {name:?}: simple, complete_ways or smart"),
        };
        for k in opts.keys().filter(|k| !known.contains(k)) {
            eprintln!("warning: ignoring unknown option {k:?} for strategy {name}");
        }
        let mut sm = Smart::default();
        match name {
            "simple" => return Ok(Strategy::Simple),
            "complete_ways" => {
                // osmium's `is_false`.
                let relations = !matches!(opts.get("relations"), Some(&"false" | &"no"));
                return Ok(Strategy::CompleteWays { relations });
            }
            _ => {}
        }
        for (&k, &v) in &opts {
            match k {
                "types" => {
                    sm.types = if v.is_empty() || v == "any" || v == "true" {
                        Vec::new()
                    } else {
                        split_list(v)
                    };
                }
                "complete-partial-relations" if !v.is_empty() => {
                    let p = str_to_int(v);
                    sm.percent = if p == 0 || p > 100 { 100 } else { p };
                }
                "tags" => {
                    sm.tags = Some(
                        split_list(v)
                            .into_iter()
                            .map(|t| match t.iter().position(|&c| c == b'=') {
                                Some(i) => (t[..i].to_vec(), Some(t[i + 1..].to_vec())),
                                None => (t, None),
                            })
                            .collect(),
                    );
                }
                _ => {}
            }
        }
        Ok(Strategy::Smart(sm))
    }

    pub fn name(&self) -> &'static str {
        match self {
            Strategy::Simple => "simple",
            Strategy::CompleteWays { .. } => "complete_ways",
            Strategy::Smart(_) => "smart",
        }
    }
}

/// osmium's `str_to_int`: digits after optional white space and a sign,
/// to the end of the text. Anything else, a negative number or one too
/// large for a signed 64-bit integer, is 0.
fn str_to_int(v: &str) -> u64 {
    let t = v.trim_start_matches([' ', '\t', '\n', '\x0b', '\x0c', '\r']);
    let d = t.strip_prefix('+').unwrap_or(t);
    if d.is_empty() || !d.bytes().all(|c| c.is_ascii_digit()) {
        return 0;
    }
    match d.parse::<u64>() {
        Ok(n) if n < i64::MAX as u64 => n,
        _ => 0,
    }
}

/// Comma-separated values, empty ones skipped.
fn split_list(v: &str) -> Vec<Vec<u8>> {
    v.split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.as_bytes().to_vec())
        .collect()
}

impl Smart {
    /// osmium's `check_type`: the relation's `type` tag is one of the
    /// types, or any type is wanted.
    fn type_ok(&self, b: &Batch, row: usize) -> bool {
        if self.types.is_empty() {
            return true;
        }
        let t = b.r_tag[row]
            .range()
            .find(|&i| b.strings.get(b.rt_key[i]) == b"type");
        t.is_some_and(|i| {
            let v = b.strings.get(b.rt_val[i]);
            self.types.iter().any(|w| w == v)
        })
    }

    /// osmium's `check_tags`: one of the relation's tags matches.
    fn tags_ok(&self, b: &Batch, row: usize) -> bool {
        let mut tags = b.r_tag[row]
            .range()
            .map(|i| (b.strings.get(b.rt_key[i]), b.strings.get(b.rt_val[i])));
        match &self.tags {
            None => tags.next().is_some(),
            Some(rules) => tags.any(|(k, v)| {
                rules
                    .iter()
                    .any(|(rk, rv)| rk == k && rv.as_ref().is_none_or(|rv| rv == v))
            }),
        }
    }
}

#[derive(Default, Debug, Clone)]
pub struct ExtractStats {
    /// Blocks whose tiles can hold a feature that reaches into the area.
    pub blocks_read: usize,
    /// Of those, blocks whose tiles lie wholly inside the area.
    pub blocks_inside: usize,
    /// Size of those blocks.
    pub bytes_candidates: u64,
    /// Bytes of them that were read: headers and inflated frames.
    pub bytes_read: u64,
    pub nodes_in_area: u64,
    pub ways: u64,
    pub relations: u64,
    /// Relations whose members are completed (`smart`).
    pub relations_completed: u64,
    /// Ways added as members of those relations.
    pub member_ways: u64,
    pub member_way_blocks_read: usize,
    pub member_way_bytes_read: u64,
    /// Nodes outside the area: of selected ways, and members of completed
    /// relations.
    pub nodes_outside: u64,
    pub node_blocks_read: usize,
    pub node_bytes_read: u64,
    pub parent_relations: u64,
    pub parent_bytes_read: u64,
}

impl ExtractStats {
    /// Every byte of the file that was read for blocks.
    pub fn bytes_total(&self) -> u64 {
        self.bytes_read + self.member_way_bytes_read + self.node_bytes_read + self.parent_bytes_read
    }
}

/// A block whose tile can hold a feature that reaches into the area.
pub struct Candidate {
    pub addr: Tile,
    pub ext: Extent,
    /// How the tile, extended one tile width east and north, lies.
    pub cover: Cover,
    /// For a polygon and a tile it covers in part: the segments that meet
    /// the tile.
    pub segs: Vec<u32>,
}

/// The rectangle a feature homed in the tile's subtree can cover.
fn loose_rect(t: Tile) -> Rect {
    let (x0, y0, x1, y1) = t.loose_bounds();
    Rect {
        x0: x0 as i64 - 1_800_000_000,
        y0: y0 as i64 - 900_000_000,
        x1: x1 as i64 - 1_800_000_000,
        y1: y1 as i64 - 900_000_000,
    }
}

/// Blocks whose tiles can hold a feature that meets the area, in path
/// order. The rectangle of a child tile lies within its parent's, so only
/// the segments that meet the parent are tested for the child.
pub fn candidates(dir: &Directory, area: &Area) -> Result<Vec<Candidate>> {
    fn walk(
        dir: &Directory,
        area: &Area,
        t: Tile,
        parent: Option<(Cover, &[u32])>,
        out: &mut Vec<Candidate>,
    ) -> Result<()> {
        let mut segs = Vec::new();
        let cover = match parent {
            Some((Cover::Inside, _)) => Cover::Inside,
            Some((_, from)) => area.cover(&loose_rect(t), Some(from), &mut segs),
            None => area.cover(&loose_rect(t), None, &mut segs),
        };
        if cover == Cover::Outside {
            return Ok(());
        }
        for (addr, ext) in dir.parts(t)? {
            out.push(Candidate {
                addr,
                ext,
                cover,
                segs: segs.clone(),
            });
        }
        if t.z() < ZMAX && dir.has_roots_below(t)? {
            for dx in 0..2 {
                for dy in 0..2 {
                    let c = Tile::new(t.z() + 1, t.x() * 2 + dx, t.y() * 2 + dy);
                    walk(dir, area, c, Some((cover, &segs)), out)?;
                }
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    walk(dir, area, Tile::ROOT, None, &mut out)?;
    Ok(out)
}

/// Length of a block's header, which both a peek and a decode read.
fn header_len(data: &[u8]) -> u64 {
    crate::block::header_len(data).unwrap_or(0) as u64
}

struct BlockOut {
    bytes: u64,
    nodes: u64,
    ways: u64,
    rels: Vec<i64>,
    completed: u64,
    /// Nodes outside the area to add: vertices of selected ways, and node
    /// members of completed relations.
    outside: Vec<(i64, i32, i32)>,
    /// Way members of completed relations that are not selected.
    member_ways: Vec<i64>,
}

pub fn extract(
    store: &mut Store,
    area: &Area,
    strategy: &Strategy,
    sink: &PbfSink,
) -> Result<ExtractStats> {
    let mut st = ExtractStats::default();
    let cands = candidates(&store.dir, area)?;
    st.blocks_read = cands.len();
    st.blocks_inside = cands.iter().filter(|c| c.cover == Cover::Inside).count();
    st.bytes_candidates = cands.iter().map(|c| c.ext.len as u64).sum();
    let simple = *strategy == Strategy::Simple;
    let relations = *strategy != Strategy::CompleteWays { relations: false };
    let complete = !simple;
    let smart = match strategy {
        Strategy::Smart(s) => Some(s),
        _ => None,
    };

    let outs: Vec<Result<BlockOut>> = {
        let store = &*store;
        cands
            .par_iter()
            .map_init(
                || (Decoder::new(), Batch::new(), Vec::new(), Vec::new()),
                |(dec, b, boxes, tmp), c| {
                    let dec = dec.as_mut().map_err(|e| anyhow::anyhow!("{e}"))?;
                    b.clear();
                    let data = store.block(c.addr, c.ext)?;
                    let inside = c.cover == Cover::Inside;
                    // Every feature of a block wholly inside the area is in
                    // it, where it has coordinates.
                    let has = |x: i32, y: i32| x != NO_COORD && (inside || area.contains(x, y));
                    let any = |lons: &[i32], lats: &[i32]| {
                        lons.iter().zip(lats).any(|(&x, &y)| has(x, y))
                    };
                    // Relations are inflated only if one of them can reach
                    // into the area.
                    let peek = if relations {
                        dec.rel_boxes(&data, boxes)?
                    } else {
                        boxes.clear();
                        header_len(&data)
                    };
                    let rels_meet = boxes.iter().any(|x: &BBox| {
                        !x.is_empty()
                            && (inside
                                || match area {
                                    Area::Box(q) => q.intersects(x),
                                    Area::Polygon(_) => {
                                        area.cover(&Rect::of_bbox(x), Some(&c.segs), tmp)
                                            != Cover::Outside
                                    }
                                })
                    });
                    let mask = if rels_meet { M_ALL } else { M_ALL & !M_R };
                    let d = dec.decode(&data, mask, b)?;
                    // The header is in both counts.
                    let bytes = d.bytes + peek - header_len(&data);
                    let nodes: Vec<u32> = (0..b.n_id.len() as u32)
                        .filter(|&r| has(b.n_lon[r as usize], b.n_lat[r as usize]))
                        .collect();
                    let ways: Vec<u32> = (0..b.w_id.len() as u32)
                        .filter(|&r| any(b.way_lons(r), b.way_lats(r)))
                        .collect();
                    let mut outside = Vec::new();
                    let mut member_ways = Vec::new();
                    let mut rels = Vec::new();
                    let mut completed = 0;
                    for r in 0..b.r_id.len() {
                        // osmium counts the members in the area; the first
                        // selects the relation, and decides on completing
                        // it by type and tags.
                        let mut wanted = 0u64;
                        let mut fill = false;
                        for m in b.r_mem[r].range() {
                            if b.m_type[m] != MEMBER_NODE && b.m_type[m] != MEMBER_WAY {
                                continue;
                            }
                            let g = b.m_geom[m].range();
                            if !any(&b.g_lon[g.clone()], &b.g_lat[g]) {
                                if simple {
                                    // osmium's `simple` looks at the first
                                    // node or way member only.
                                    break;
                                }
                                continue;
                            }
                            if wanted == 0 {
                                let Some(s) = smart else {
                                    wanted = 1;
                                    break;
                                };
                                if s.type_ok(b, r) && s.tags_ok(b, r) {
                                    fill = true;
                                    wanted = 1;
                                    break;
                                }
                            }
                            wanted += 1;
                        }
                        if wanted == 0 {
                            continue;
                        }
                        rels.push(r as u32);
                        if let Some(s) = smart {
                            let size = b.r_mem[r].len as u64;
                            fill = fill || (wanted * 100 >= size * s.percent && s.tags_ok(b, r));
                        }
                        if !fill {
                            continue;
                        }
                        completed += 1;
                        for m in b.r_mem[r].range() {
                            let g = b.m_geom[m].range();
                            let (lons, lats) = (&b.g_lon[g.clone()], &b.g_lat[g]);
                            match b.m_type[m] {
                                MEMBER_NODE => {
                                    for (&x, &y) in lons.iter().zip(lats) {
                                        if x != NO_COORD && !has(x, y) {
                                            outside.push((b.m_ref[m], x, y));
                                        }
                                    }
                                }
                                MEMBER_WAY if !lons.is_empty() && !any(lons, lats) => {
                                    member_ways.push(b.m_ref[m]);
                                }
                                _ => {}
                            }
                        }
                    }
                    if complete {
                        for &r in &ways {
                            let (ids, lons, lats) = (b.way_refs(r), b.way_lons(r), b.way_lats(r));
                            for i in 0..ids.len() {
                                if lons[i] != NO_COORD && !has(lons[i], lats[i]) {
                                    outside.push((ids[i], lons[i], lats[i]));
                                }
                            }
                        }
                    }
                    sink.add(b, &nodes, &ways, &rels)?;
                    Ok(BlockOut {
                        bytes,
                        nodes: nodes.len() as u64,
                        ways: ways.len() as u64,
                        rels: rels.iter().map(|&r| b.r_id[r as usize]).collect(),
                        completed,
                        outside,
                        member_ways,
                    })
                },
            )
            .collect()
    };
    let mut selected_rels: HashSet<i64> = HashSet::new();
    let mut outside: Vec<(i64, i32, i32)> = Vec::new();
    let mut member_ways: Vec<i64> = Vec::new();
    for o in outs {
        let o = o?;
        st.bytes_read += o.bytes;
        st.nodes_in_area += o.nodes;
        st.ways += o.ways;
        st.relations_completed += o.completed;
        selected_rels.extend(o.rels);
        outside.extend(o.outside);
        member_ways.extend(o.member_ways);
    }
    st.relations = selected_rels.len() as u64;
    if !complete {
        return Ok(st);
    }

    // Way members of completed relations, found by the ID map. Their nodes
    // outside the area join the others.
    member_ways.par_sort_unstable();
    member_ways.dedup();
    if !member_ways.is_empty() {
        let store = &*store;
        let addrs: Vec<Tile> = member_ways
            .par_iter()
            .map(|&id| store.idmap_get(WAY, id))
            .collect::<Result<_>>()?;
        let mut by_block: HashMap<Tile, Vec<i64>> = HashMap::new();
        for (&id, &a) in member_ways.iter().zip(&addrs) {
            if a.is_spatial() || a.z() == Tile::NONE.z() {
                by_block.entry(a).or_default().push(id);
            }
        }
        let by_block: Vec<(Tile, Vec<i64>)> = by_block.into_iter().collect();
        st.member_way_blocks_read = by_block.len();
        let outs = by_block
            .par_iter()
            .map_init(
                || (Decoder::new(), Batch::new()),
                |(dec, b), (addr, ids)| -> Result<(u64, u64, Vec<(i64, i32, i32)>)> {
                    let Some(ext) = store.dir.get(*addr)? else {
                        return Ok((0, 0, Vec::new()));
                    };
                    let dec = dec.as_mut().map_err(|e| anyhow::anyhow!("{e}"))?;
                    b.clear();
                    let mask = M_W | M_TAGS | M_META | M_GEOM | M_REFS;
                    let d = dec.decode(&store.block(*addr, ext)?, mask, b)?;
                    let rows: Vec<u32> = (0..b.w_id.len() as u32)
                        .filter(|&r| ids.binary_search(&b.w_id[r as usize]).is_ok())
                        .collect();
                    let mut out = Vec::new();
                    for &r in &rows {
                        let (refs, lons, lats) = (b.way_refs(r), b.way_lons(r), b.way_lats(r));
                        for i in 0..refs.len() {
                            if lons[i] != NO_COORD && !area.contains(lons[i], lats[i]) {
                                out.push((refs[i], lons[i], lats[i]));
                            }
                        }
                    }
                    sink.add(b, &[], &rows, &[])?;
                    Ok((d.bytes, rows.len() as u64, out))
                },
            )
            .collect::<Result<Vec<_>>>()?;
        for (bytes, n, o) in outs {
            st.member_way_bytes_read += bytes;
            st.member_ways += n;
            outside.extend(o);
        }
    }

    // Nodes outside the area: their position is known from the way or the
    // relation, so their block is found without the ID map.
    outside.par_sort_unstable();
    outside.dedup_by_key(|v| v.0);
    st.nodes_outside = outside.len() as u64;
    let mut by_tile: HashMap<Tile, Vec<i64>> = HashMap::new();
    for &(id, lon, lat) in &outside {
        by_tile
            .entry(store.dir.root_of(Tile::of_point(lon, lat, ZMAX))?)
            .or_default()
            .push(id);
    }
    // A node is in one of its root's blocks; which one, only the ID map
    // knows, and reading them all is cheaper than asking it per node.
    let mut by_block: Vec<(Tile, &Vec<i64>)> = Vec::new();
    for (t, ids) in &by_tile {
        by_block.extend(store.dir.parts(*t)?.into_iter().map(|p| (p.0, ids)));
    }
    st.node_blocks_read = by_block.len();
    {
        let store = &*store;
        st.node_bytes_read = by_block
            .par_iter()
            .map_init(
                || (Decoder::new(), Batch::new()),
                |(dec, b), (t, ids)| -> Result<u64> {
                    let Some(ext) = store.dir.get(*t)? else {
                        return Ok(0);
                    };
                    let dec = dec.as_mut().map_err(|e| anyhow::anyhow!("{e}"))?;
                    b.clear();
                    let d = dec.decode(&store.block(*t, ext)?, M_NT | M_NU | M_TAGS | M_META, b)?;
                    let rows: Vec<u32> = (0..b.n_id.len() as u32)
                        .filter(|&r| ids.binary_search(&b.n_id[r as usize]).is_ok())
                        .collect();
                    sink.add(b, &rows, &[], &[])?;
                    Ok(d.bytes)
                },
            )
            .collect::<Result<Vec<u64>>>()?
            .into_iter()
            .sum();
    }

    // Parent relations, recursively. The spatial index cannot find a
    // relation by one of its member relations; the relation table can.
    let mut queue: Vec<i64> = selected_rels.iter().copied().collect();
    let mut dec = Decoder::new()?;
    let mut b = Batch::new();
    while let Some(child) = queue.pop() {
        let parents: Vec<i64> = store.parents_of(child)?;
        for p in parents {
            if !selected_rels.insert(p) {
                continue;
            }
            let root = store.idmap_get(REL, p)?;
            let Some(ext) = store.dir.get(root)? else {
                continue;
            };
            b.clear();
            st.parent_bytes_read += dec.decode(&store.block(root, ext)?, M_ALL, &mut b)?.bytes;
            if let Some(row) = (0..b.r_id.len() as u32).find(|&r| b.r_id[r as usize] == p) {
                sink.add(&b, &[], &[], &[row])?;
                st.parent_relations += 1;
                queue.push(p);
            }
        }
    }
    Ok(st)
}

/// Every element of the file. Coordinates of way nodes and relation members
/// are not inflated: a PBF does not hold them.
pub fn export(store: &Store, sink: &PbfSink) -> Result<()> {
    let blocks = store.dir.iter()?;
    blocks
        .par_iter()
        .map_init(
            || (Decoder::new(), Batch::new()),
            |(dec, b), (addr, ext)| -> Result<()> {
                let dec = dec.as_mut().map_err(|e| anyhow::anyhow!("{e}"))?;
                b.clear();
                dec.decode(&store.block(*addr, *ext)?, M_ALL & !M_GEOM, b)?;
                let n: Vec<u32> = (0..b.n_id.len() as u32).collect();
                let w: Vec<u32> = (0..b.w_id.len() as u32).collect();
                let r: Vec<u32> = (0..b.r_id.len() as u32).collect();
                sink.add(b, &n, &w, &r)
            },
        )
        .collect::<Result<Vec<()>>>()?;
    Ok(())
}
