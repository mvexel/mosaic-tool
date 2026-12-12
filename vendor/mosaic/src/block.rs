//! Block codec.
//!
//! A block holds the elements of one tile subtree. It is a short header and
//! up to sixteen independently compressed frames, one per column group, so
//! a reader inflates only what it needs: a geometry consumer skips the
//! untagged nodes and all metadata, the update path scans way refs and
//! relation members without touching coordinates or tags.
//!
//! Inside a frame every column is a run of LEB128 varints, delta coded where
//! values are correlated, and the frame is zstd compressed.

use crate::batch::{Batch, Meta, Span, MEMBER_NODE, MEMBER_REL, MEMBER_WAY};
use crate::tile::BBox;
use crate::varint::{put_i, put_u, Rd};
use anyhow::{bail, Context, Result};
use xxhash_rust::xxh3::xxh3_64;

pub const F_STR: usize = 0;
pub const F_NT: usize = 1;
pub const F_NT_TAGS: usize = 2;
pub const F_NT_META: usize = 3;
pub const F_NU: usize = 4;
pub const F_NU_META: usize = 5;
pub const F_W: usize = 6;
pub const F_W_REFS: usize = 7;
pub const F_W_GEOM: usize = 8;
pub const F_W_TAGS: usize = 9;
pub const F_W_META: usize = 10;
pub const F_R: usize = 11;
pub const F_R_GEOM: usize = 12;
pub const F_R_TAGS: usize = 13;
pub const F_R_META: usize = 14;
/// Bounding box of every relation. Stored first in the block, so a reader
/// looking for relations in an area decides from the block's first bytes
/// whether to inflate anything else.
pub const F_R_BOX: usize = 15;
pub const NFRAMES: usize = 16;

pub const FRAME_NAMES: [&str; NFRAMES] = [
    "strings",
    "tagged nodes",
    "tagged node tags",
    "tagged node meta",
    "untagged nodes",
    "untagged node meta",
    "way ids",
    "way node refs",
    "way coords",
    "way tags",
    "way meta",
    "relation members",
    "relation geometry",
    "relation tags",
    "relation meta",
    "relation boxes",
];

/// What to decode.
pub const M_NT: u32 = 1;
pub const M_NU: u32 = 2;
pub const M_W: u32 = 4;
pub const M_R: u32 = 8;
pub const M_TAGS: u32 = 16;
pub const M_META: u32 = 32;
pub const M_GEOM: u32 = 64;
/// Node IDs of way vertices. Without it they decode as zero.
pub const M_REFS: u32 = 128;
pub const M_ALL: u32 = 255;

/// Block layout:
///
/// ```text
/// block  = version:u8 (2)  address:u64  nframes:varint  frame*  header_sum:u32  frame-data*
/// frame  = id:u8  raw_len:varint  comp_len:varint  sum:u32
/// ```
///
/// `address` is the block's tile and part number, so a block read through a
/// wrong pointer is caught. `sum` is the low half of XXH3-64 of the frame's
/// stored bytes, checked when the frame is inflated, so a reader that
/// inflates two frames of a block reads and checks only those two.
/// `header_sum` is the same over every header byte before it.
const BLOCK_VERSION: u8 = 2;
/// Byte offset of the address in a block.
const ADDR_AT: usize = 1;

const LON_MAX: i64 = 1_800_000_000;
const LAT_MAX: i64 = 900_000_000;

/// A coordinate that is neither within `±max` nor the mark of a vertex
/// whose node is not in the file. Code after the decoder relies on the
/// range (tile arithmetic, element weights), so a block that breaks it is
/// an error.
#[inline]
fn bad_coord(v: i64, max: i64) -> bool {
    v.unsigned_abs() > max as u64 && v != crate::tile::NO_COORD as i64
}

/// An element ID or reference outside 0..2^62. Found by fuzzing: such IDs
/// made the differences the encoder writes overflow.
#[inline]
fn bad_id(v: i64) -> bool {
    v as u64 > crate::store::MAX_ID as u64
}

/// Whether a vertex has the mark of a missing node in one column but not
/// in the other. Found by fuzzing: such a vertex made the tile of a way
/// overflow.
fn unpaired(lons: &[i32], lats: &[i32]) -> bool {
    use crate::tile::NO_COORD;
    lons.iter()
        .zip(lats)
        .any(|(&x, &y)| (x == NO_COORD) != (y == NO_COORD))
}

fn sum32(b: &[u8]) -> u32 {
    xxh3_64(b) as u32
}

/// The address a block names in its header. The header checksum is not
/// checked here; the decoder checks it.
pub fn block_address(data: &[u8]) -> Result<u64> {
    if data.first() != Some(&BLOCK_VERSION) {
        bail!("not a block, or a block of an unknown version");
    }
    let a = data
        .get(ADDR_AT..ADDR_AT + 8)
        .context("block header truncated")?;
    Ok(u64::from_le_bytes(a.try_into()?))
}

/// Write `addr` into an encoded block and seal its header again. A block is
/// encoded before an update knows which address it will take.
pub fn stamp_address(data: &mut [u8], addr: u64) -> Result<()> {
    block_address(data)?;
    data[ADDR_AT..ADDR_AT + 8].copy_from_slice(&addr.to_le_bytes());
    let end = header_end(data)?;
    let h = sum32(&data[..end]);
    data[end..end + 4].copy_from_slice(&h.to_le_bytes());
    Ok(())
}

/// Length of a block's header, its checksum included.
pub fn header_len(data: &[u8]) -> Result<usize> {
    Ok(header_end(data)? + 4)
}

/// Offset of the header checksum: after the frame table.
fn header_end(data: &[u8]) -> Result<usize> {
    let mut rd = Rd::new(data.get(ADDR_AT + 8..).context("block header truncated")?);
    let n = rd.get_u() as usize;
    if n > NFRAMES {
        bail!("block header: {n} frames");
    }
    for _ in 0..n {
        rd.get_u8();
        rd.get_u();
        rd.get_u();
        for _ in 0..4 {
            rd.get_u8();
        }
    }
    let end = ADDR_AT + 8 + rd.pos();
    if rd.err || end + 4 > data.len() {
        bail!("block header truncated");
    }
    Ok(end)
}

pub struct Encoder {
    cctx: zstd::bulk::Compressor<'static>,
    local: Vec<u32>,
    count: Vec<u32>,
    used: Vec<u32>,
    raw: Vec<u8>,
    payload: Vec<u8>,
    table: Vec<(u8, u32, u32, u32)>,
    nt: Vec<u32>,
    nu: Vec<u32>,
    /// Stored bytes per frame kind, accumulated over every block encoded.
    pub frame_bytes: [u64; NFRAMES],
    pub frame_raw: [u64; NFRAMES],
    /// Store every frame as it is, for tests that damage frame contents.
    #[cfg(any(test, fuzzing))]
    pub stored_frames: bool,
    /// Write the metadata frames. Off for a file without metadata
    /// (`INCOMPAT_NO_METADATA`): the frames are absent and user names are
    /// not in the string table.
    pub meta: bool,
}

impl Encoder {
    pub fn new(level: i32) -> Result<Self> {
        Ok(Encoder {
            cctx: zstd::bulk::Compressor::new(level).context("zstd compressor")?,
            local: Vec::new(),
            count: Vec::new(),
            used: Vec::new(),
            raw: Vec::new(),
            payload: Vec::new(),
            table: Vec::new(),
            nt: Vec::new(),
            nu: Vec::new(),
            frame_bytes: [0; NFRAMES],
            frame_raw: [0; NFRAMES],
            #[cfg(any(test, fuzzing))]
            stored_frames: false,
            meta: true,
        })
    }

    fn finish_frame(&mut self, id: usize) -> Result<()> {
        if self.raw.is_empty() {
            return Ok(());
        }
        let raw_len = self.raw.len();
        let start = self.payload.len();
        let mut stored = true;
        #[cfg(any(test, fuzzing))]
        let compress = raw_len >= 64 && !self.stored_frames;
        #[cfg(not(any(test, fuzzing)))]
        let compress = raw_len >= 64;
        if compress {
            let bound = zstd::zstd_safe::compress_bound(raw_len);
            self.payload.resize(start + bound, 0);
            let n = self
                .cctx
                .compress_to_buffer(&self.raw, &mut self.payload[start..])
                .context("zstd compress")?;
            if n < raw_len {
                self.payload.truncate(start + n);
                stored = false;
            } else {
                self.payload.truncate(start);
            }
        }
        if stored {
            self.payload.extend_from_slice(&self.raw);
        }
        let comp_len = if stored {
            0
        } else {
            (self.payload.len() - start) as u32
        };
        let sum = sum32(&self.payload[start..]);
        self.table.push((id as u8, raw_len as u32, comp_len, sum));
        self.frame_bytes[id] += (self.payload.len() - start) as u64;
        self.frame_raw[id] += raw_len as u64;
        self.raw.clear();
        Ok(())
    }

    #[inline]
    fn bump(&mut self, sid: u32) {
        if sid != 0 {
            let c = &mut self.count[sid as usize];
            if *c == 0 {
                self.used.push(sid);
            }
            *c += 1;
        }
    }

    fn put_meta<'a>(&mut self, metas: impl Iterator<Item = &'a Meta> + Clone) {
        for m in metas.clone() {
            put_u(&mut self.raw, m.version as u64);
        }
        let mut p = 0i64;
        for m in metas.clone() {
            put_i(&mut self.raw, m.ts as i64 - p);
            p = m.ts as i64;
        }
        p = 0;
        for m in metas.clone() {
            put_i(&mut self.raw, m.cs as i64 - p);
            p = m.cs as i64;
        }
        p = 0;
        for m in metas.clone() {
            put_i(&mut self.raw, m.uid as i64 - p);
            p = m.uid as i64;
        }
        p = 0;
        for m in metas {
            let l = self.local[m.user as usize] as i64;
            put_i(&mut self.raw, l - p);
            p = l;
        }
    }

    fn put_tags<'a>(
        &mut self,
        spans: impl Iterator<Item = &'a Span> + Clone,
        keys: &[u32],
        vals: &[u32],
    ) {
        for s in spans.clone() {
            put_u(&mut self.raw, s.len as u64);
        }
        for s in spans.clone() {
            for &k in &keys[s.range()] {
                put_u(&mut self.raw, self.local[k as usize] as u64);
            }
        }
        for s in spans {
            for &v in &vals[s.range()] {
                put_u(&mut self.raw, self.local[v as usize] as u64);
            }
        }
    }

    /// Encode the given rows of `b` as one block appended to `out`. Each row
    /// list must be sorted by element id.
    pub fn encode(
        &mut self,
        b: &Batch,
        nodes: &[u32],
        ways: &[u32],
        rels: &[u32],
        out: &mut Vec<u8>,
    ) -> Result<()> {
        self.payload.clear();
        self.table.clear();
        self.raw.clear();
        self.nt.clear();
        self.nu.clear();
        for &r in nodes {
            if b.n_tag[r as usize].len > 0 {
                self.nt.push(r);
            } else {
                self.nu.push(r);
            }
        }

        // String usage; the most used strings get the smallest ids.
        if self.count.len() < b.strings.len() {
            self.count.resize(b.strings.len(), 0);
            self.local.resize(b.strings.len(), 0);
        }
        self.used.clear();
        for &r in nodes {
            let r = r as usize;
            if self.meta {
                self.bump(b.n_meta[r].user);
            }
            for i in b.n_tag[r].range() {
                self.bump(b.nt_key[i]);
                self.bump(b.nt_val[i]);
            }
        }
        for &r in ways {
            let r = r as usize;
            if self.meta {
                self.bump(b.w_meta[r].user);
            }
            for i in b.w_tag[r].range() {
                self.bump(b.wt_key[i]);
                self.bump(b.wt_val[i]);
            }
        }
        for &r in rels {
            let r = r as usize;
            if self.meta {
                self.bump(b.r_meta[r].user);
            }
            for i in b.r_tag[r].range() {
                self.bump(b.rt_key[i]);
                self.bump(b.rt_val[i]);
            }
            for m in b.r_mem[r].range() {
                self.bump(b.m_role[m]);
            }
        }
        // Ties are broken by the strings themselves, not by their numbers in
        // the batch: those depend on the order in which rows arrived, which
        // a parallel build does not fix. This keeps builds reproducible.
        let mut used = std::mem::take(&mut self.used);
        used.sort_unstable_by(|&a, &c| {
            self.count[c as usize]
                .cmp(&self.count[a as usize])
                .then_with(|| b.strings.get(a).cmp(b.strings.get(c)))
        });
        self.local[0] = 0;
        for (i, &sid) in used.iter().enumerate() {
            self.local[sid as usize] = i as u32 + 1;
        }

        // Relation boxes: count; per relation its width plus one, or zero
        // for a relation without coordinates; then height, west and south
        // of the others, west and south as deltas.
        if !rels.is_empty() {
            let boxes: Vec<BBox> = rels.iter().map(|&r| b.rel_bbox(r)).collect();
            put_u(&mut self.raw, boxes.len() as u64);
            for x in &boxes {
                let w = if x.is_empty() {
                    0
                } else {
                    (x.max_lon as i64 - x.min_lon as i64) as u64 + 1
                };
                put_u(&mut self.raw, w);
            }
            for x in boxes.iter().filter(|x| !x.is_empty()) {
                put_u(&mut self.raw, (x.max_lat as i64 - x.min_lat as i64) as u64);
            }
            let mut p = 0i64;
            for x in boxes.iter().filter(|x| !x.is_empty()) {
                put_i(&mut self.raw, x.min_lon as i64 - p);
                p = x.min_lon as i64;
            }
            p = 0;
            for x in boxes.iter().filter(|x| !x.is_empty()) {
                put_i(&mut self.raw, x.min_lat as i64 - p);
                p = x.min_lat as i64;
            }
            self.finish_frame(F_R_BOX)?;
        }
        if !used.is_empty() {
            put_u(&mut self.raw, used.len() as u64);
            for &sid in &used {
                put_u(&mut self.raw, b.strings.get(sid).len() as u64);
            }
            for &sid in &used {
                self.raw.extend_from_slice(b.strings.get(sid));
            }
            self.finish_frame(F_STR)?;
        }

        // Nodes, tagged and untagged apart.
        let nt = std::mem::take(&mut self.nt);
        let nu = std::mem::take(&mut self.nu);
        for (rows, f_core, f_meta) in [(&nt, F_NT, F_NT_META), (&nu, F_NU, F_NU_META)] {
            if rows.is_empty() {
                continue;
            }
            put_u(&mut self.raw, rows.len() as u64);
            let mut p = 0i64;
            for &r in rows.iter() {
                put_i(&mut self.raw, b.n_id[r as usize] - p);
                p = b.n_id[r as usize];
            }
            p = 0;
            for &r in rows.iter() {
                put_i(&mut self.raw, b.n_lon[r as usize] as i64 - p);
                p = b.n_lon[r as usize] as i64;
            }
            p = 0;
            for &r in rows.iter() {
                put_i(&mut self.raw, b.n_lat[r as usize] as i64 - p);
                p = b.n_lat[r as usize] as i64;
            }
            self.finish_frame(f_core)?;
            if f_core == F_NT {
                self.put_tags(
                    rows.iter().map(|&r| &b.n_tag[r as usize]),
                    &b.nt_key,
                    &b.nt_val,
                );
                self.finish_frame(F_NT_TAGS)?;
            }
            if self.meta {
                self.put_meta(rows.iter().map(|&r| &b.n_meta[r as usize]));
                self.finish_frame(f_meta)?;
            }
        }
        self.nt = nt;
        self.nu = nu;

        if !ways.is_empty() {
            put_u(&mut self.raw, ways.len() as u64);
            let mut p = 0i64;
            for &r in ways {
                put_i(&mut self.raw, b.w_id[r as usize] - p);
                p = b.w_id[r as usize];
            }
            // A closed way stores its repeated last node once.
            for &r in ways {
                let refs = b.way_refs(r);
                let closed = refs.len() >= 2 && refs[0] == refs[refs.len() - 1];
                put_u(&mut self.raw, ((refs.len() as u64) << 1) | closed as u64);
            }
            self.finish_frame(F_W)?;
            p = 0;
            for &r in ways {
                let refs = b.way_refs(r);
                let closed = refs.len() >= 2 && refs[0] == refs[refs.len() - 1];
                let n = refs.len() - closed as usize;
                for &id in &refs[..n] {
                    put_i(&mut self.raw, id - p);
                    p = id;
                }
            }
            self.finish_frame(F_W_REFS)?;

            for col in 0..2 {
                let mut p = 0i64;
                for &r in ways {
                    let refs = b.way_refs(r);
                    let closed = refs.len() >= 2 && refs[0] == refs[refs.len() - 1];
                    let n = refs.len() - closed as usize;
                    let c = if col == 0 {
                        b.way_lons(r)
                    } else {
                        b.way_lats(r)
                    };
                    for &v in &c[..n] {
                        put_i(&mut self.raw, v as i64 - p);
                        p = v as i64;
                    }
                }
            }
            self.finish_frame(F_W_GEOM)?;
            self.put_tags(
                ways.iter().map(|&r| &b.w_tag[r as usize]),
                &b.wt_key,
                &b.wt_val,
            );
            self.finish_frame(F_W_TAGS)?;
            if self.meta {
                self.put_meta(ways.iter().map(|&r| &b.w_meta[r as usize]));
                self.finish_frame(F_W_META)?;
            }
        }

        if !rels.is_empty() {
            put_u(&mut self.raw, rels.len() as u64);
            let mut p = 0i64;
            for &r in rels {
                put_i(&mut self.raw, b.r_id[r as usize] - p);
                p = b.r_id[r as usize];
            }
            for &r in rels {
                put_u(&mut self.raw, b.r_mem[r as usize].len as u64);
            }
            for &r in rels {
                self.raw
                    .extend_from_slice(&b.m_type[b.r_mem[r as usize].range()]);
            }
            p = 0;
            for &r in rels {
                for &id in &b.m_ref[b.r_mem[r as usize].range()] {
                    put_i(&mut self.raw, id - p);
                    p = id;
                }
            }
            for &r in rels {
                for &role in &b.m_role[b.r_mem[r as usize].range()] {
                    put_u(&mut self.raw, self.local[role as usize] as u64);
                }
            }
            self.finish_frame(F_R)?;

            for &r in rels {
                for m in b.r_mem[r as usize].range() {
                    put_u(&mut self.raw, b.m_geom[m].len as u64);
                }
            }
            for col in 0..2 {
                let mut p = 0i64;
                for &r in rels {
                    for m in b.r_mem[r as usize].range() {
                        let g = b.m_geom[m].range();
                        let c = if col == 0 { &b.g_lon[g] } else { &b.g_lat[g] };
                        for &v in c {
                            put_i(&mut self.raw, v as i64 - p);
                            p = v as i64;
                        }
                    }
                }
            }
            for &r in rels {
                let s = b.r_ring[r as usize];
                put_u(&mut self.raw, s.len as u64);
                for &w in &b.ring[s.range()] {
                    put_u(&mut self.raw, w as u64);
                }
            }
            self.finish_frame(F_R_GEOM)?;
            self.put_tags(
                rels.iter().map(|&r| &b.r_tag[r as usize]),
                &b.rt_key,
                &b.rt_val,
            );
            self.finish_frame(F_R_TAGS)?;
            if self.meta {
                self.put_meta(rels.iter().map(|&r| &b.r_meta[r as usize]));
                self.finish_frame(F_R_META)?;
            }
        }

        for &sid in &used {
            self.count[sid as usize] = 0;
        }
        used.clear();
        self.used = used;

        // The address is zero until the caller stamps it (`stamp_address`).
        let start = out.len();
        out.push(BLOCK_VERSION);
        out.extend_from_slice(&0u64.to_le_bytes());
        put_u(out, self.table.len() as u64);
        for &(id, raw_len, comp_len, sum) in &self.table {
            out.push(id);
            put_u(out, raw_len as u64);
            put_u(out, comp_len as u64);
            out.extend_from_slice(&sum.to_le_bytes());
        }
        let h = sum32(&out[start..]);
        out.extend_from_slice(&h.to_le_bytes());
        out.extend_from_slice(&self.payload);
        Ok(())
    }
}

/// Row counts appended by one `decode`.
#[derive(Default, Clone, Copy, Debug)]
pub struct Decoded {
    pub nodes: u32,
    pub ways: u32,
    pub rels: u32,
    /// Bytes of the block that were read: the header and the frames that
    /// were inflated.
    pub bytes: u64,
}

pub struct Decoder {
    dctx: zstd::bulk::Decompressor<'static>,
    bufs: Vec<Vec<u8>>,
    local: Vec<u32>,
    lens: Vec<u32>,
    /// Stored bytes of the frames inflated since the last header.
    inflated: u64,
    /// Accept bad checksums, for tests that damage frame contents.
    #[cfg(any(test, fuzzing))]
    pub skip_sums: bool,
}

#[derive(Clone, Copy, Default)]
struct FrameRef {
    off: usize,
    raw_len: usize,
    comp_len: usize,
    sum: u32,
    present: bool,
}

impl Decoder {
    pub fn new() -> Result<Self> {
        Ok(Decoder {
            dctx: zstd::bulk::Decompressor::new().context("zstd decompressor")?,
            bufs: (0..NFRAMES).map(|_| Vec::new()).collect(),
            local: Vec::new(),
            lens: Vec::new(),
            inflated: 0,
            #[cfg(any(test, fuzzing))]
            skip_sums: crate::util::skip_sums(),
        })
    }

    /// Parse a block header: where each frame is.
    fn header(&mut self, data: &[u8]) -> Result<([FrameRef; NFRAMES], usize)> {
        let mut rd = Rd::new(data);
        if rd.get_u8() != BLOCK_VERSION {
            bail!("unknown block version");
        }
        for _ in 0..8 {
            rd.get_u8();
        }
        let nframes = rd.get_u() as usize;
        if nframes > NFRAMES {
            bail!("block header: {nframes} frames");
        }
        let mut frames = [FrameRef::default(); NFRAMES];
        let mut order = [0usize; NFRAMES];
        for slot in order.iter_mut().take(nframes) {
            let id = rd.get_u8() as usize;
            let raw_len = rd.get_u() as usize;
            let comp_len = rd.get_u() as usize;
            let mut sum = [0u8; 4];
            for x in sum.iter_mut() {
                *x = rd.get_u8();
            }
            if id >= NFRAMES || raw_len > (1 << 31) || frames[id].present {
                bail!("block header: bad frame");
            }
            // No zstd frame inflates to more than this; a larger length
            // would only make a reader allocate for nothing.
            if comp_len != 0 && raw_len > comp_len.saturating_mul(crate::envelope::ZSTD_MAX_RATIO) {
                bail!("block header: frame {id} of {comp_len} bytes declares {raw_len} inflated");
            }
            frames[id] = FrameRef {
                off: 0,
                raw_len,
                comp_len,
                sum: u32::from_le_bytes(sum),
                present: true,
            };
            *slot = id;
        }
        let end = rd.pos();
        let mut sum = [0u8; 4];
        for x in sum.iter_mut() {
            *x = rd.get_u8();
        }
        if rd.err {
            bail!("block header truncated");
        }
        #[cfg(any(test, fuzzing))]
        let skip = self.skip_sums;
        #[cfg(not(any(test, fuzzing)))]
        let skip = false;
        if !skip && u32::from_le_bytes(sum) != sum32(&data[..end]) {
            bail!("block header checksum mismatch");
        }
        let mut off = rd.pos();
        for &id in order.iter().take(nframes) {
            frames[id].off = off;
            let len = if frames[id].comp_len == 0 {
                frames[id].raw_len
            } else {
                frames[id].comp_len
            };
            off = off
                .checked_add(len)
                .filter(|&e| e <= data.len())
                .context("block frame out of bounds")?;
        }
        self.inflated = 0;
        Ok((frames, rd.pos()))
    }

    /// The bounding boxes of a block's relations, in relation order, and
    /// the bytes of the block that were read for them. Nothing else of the
    /// block is inflated.
    pub fn rel_boxes(&mut self, data: &[u8], out: &mut Vec<BBox>) -> Result<u64> {
        out.clear();
        let (frames, head) = self.header(data)?;
        if !frames[F_R_BOX].present {
            if frames[F_R].present {
                bail!("block has relations but no relation boxes");
            }
            return Ok(head as u64);
        }
        self.inflate(data, frames[F_R_BOX], F_R_BOX)?;
        let buf = &self.bufs[F_R_BOX];
        let mut rd = Rd::new(buf);
        let n = rd.get_u() as usize;
        if n > buf.len() {
            bail!("relation boxes: bad count");
        }
        let widths: Vec<u64> = (0..n).map(|_| rd.get_u()).collect();
        out.resize(n, BBox::EMPTY);
        let full = |w: u64| w != 0;
        for (x, &w) in out.iter_mut().zip(&widths) {
            if full(w) {
                x.max_lat = rd.get_u().min(u32::MAX as u64) as i64 as i32;
            }
        }
        let mut p = 0i64;
        for (x, &w) in out.iter_mut().zip(&widths) {
            if full(w) {
                p = p.wrapping_add(rd.get_i());
                x.min_lon = p as i32;
                x.max_lon = p.wrapping_add((w - 1).min(u32::MAX as u64) as i64) as i32;
            }
        }
        p = 0;
        for (x, &w) in out.iter_mut().zip(&widths) {
            if full(w) {
                p = p.wrapping_add(rd.get_i());
                x.min_lat = p as i32;
                // max_lat holds the height until here.
                x.max_lat = p.wrapping_add(x.max_lat as u32 as i64) as i32;
            }
        }
        if rd.err {
            bail!("relation boxes truncated");
        }
        Ok(head as u64 + self.inflated)
    }

    fn inflate(&mut self, data: &[u8], f: FrameRef, id: usize) -> Result<()> {
        let buf = &mut self.bufs[id];
        buf.clear();
        if !f.present {
            return Ok(());
        }
        let stored_len = if f.comp_len == 0 {
            f.raw_len
        } else {
            f.comp_len
        };
        self.inflated += stored_len as u64;
        let end = f
            .off
            .checked_add(stored_len)
            .context("block frame out of bounds")?;
        let src = data.get(f.off..end).context("block frame out of bounds")?;
        #[cfg(any(test, fuzzing))]
        let skip = self.skip_sums;
        #[cfg(not(any(test, fuzzing)))]
        let skip = false;
        if !skip && sum32(src) != f.sum {
            bail!(
                "block frame {} ({}): checksum mismatch",
                id,
                FRAME_NAMES[id]
            );
        }
        if f.comp_len == 0 {
            buf.extend_from_slice(src);
        } else {
            crate::envelope::inflate_to(&mut self.dctx, src, f.raw_len, buf)
                .with_context(|| format!("block frame {id} ({})", FRAME_NAMES[id]))?;
        }
        Ok(())
    }

    /// Decode the parts of a block selected by `mask`, appending to `dst`.
    pub fn decode(&mut self, data: &[u8], mask: u32, dst: &mut Batch) -> Result<Decoded> {
        let (frames, head) = self.header(data)?;

        let want_nt = mask & M_NT != 0 && frames[F_NT].present;
        let want_nu = mask & M_NU != 0 && frames[F_NU].present;
        let want_w = mask & M_W != 0 && frames[F_W].present;
        let want_r = mask & M_R != 0 && frames[F_R].present;
        let tags = mask & M_TAGS != 0;
        let meta = mask & M_META != 0;
        let geom = mask & M_GEOM != 0;

        // Strings are needed for tags, user names and member roles.
        let need_str = ((tags || meta) && (want_nt || want_nu || want_w)) || want_r;
        let identity = dst.strings.len() == 1;
        if need_str && frames[F_STR].present {
            self.inflate(data, frames[F_STR], F_STR)?;
            let buf = std::mem::take(&mut self.bufs[F_STR]);
            let mut rd = Rd::new(&buf);
            let n = rd.get_u() as usize;
            if n > buf.len() {
                bail!("string table: bad count");
            }
            self.lens.clear();
            for _ in 0..n {
                self.lens.push(rd.get_u() as u32);
            }
            self.local.clear();
            self.local.push(0);
            for i in 0..n {
                let s = rd.take(self.lens[i] as usize);
                let id = if identity {
                    dst.strings.push_raw(s)
                } else {
                    dst.strings.intern(s)
                };
                self.local.push(id);
            }
            if rd.err {
                bail!("string table truncated");
            }
            self.bufs[F_STR] = buf;
        } else {
            self.local.clear();
            self.local.push(0);
        }
        let nlocal = self.local.len() as u64;

        let mut out = Decoded::default();

        for (want, f_core, f_tags, f_meta) in [
            (want_nt, F_NT, Some(F_NT_TAGS), F_NT_META),
            (want_nu, F_NU, None, F_NU_META),
        ] {
            if !want {
                continue;
            }
            self.inflate(data, frames[f_core], f_core)?;
            let buf = std::mem::take(&mut self.bufs[f_core]);
            let mut rd = Rd::new(&buf);
            let n = rd.get_u() as usize;
            if n > buf.len() {
                bail!("node frame: bad count");
            }
            let base = dst.n_id.len();
            dst.n_id.reserve(n);
            let mut p = 0i64;
            let mut bad = false;
            for _ in 0..n {
                p = p.wrapping_add(rd.get_i());
                bad |= bad_id(p);
                dst.n_id.push(p);
            }
            if bad {
                bail!("node frame: ID out of range");
            }
            dst.n_lon.reserve(n);
            p = 0;
            for _ in 0..n {
                p = p.wrapping_add(rd.get_i());
                bad |= bad_coord(p, LON_MAX);
                dst.n_lon.push(p as i32);
            }
            dst.n_lat.reserve(n);
            p = 0;
            for _ in 0..n {
                p = p.wrapping_add(rd.get_i());
                bad |= bad_coord(p, LAT_MAX);
                dst.n_lat.push(p as i32);
            }
            if rd.err {
                bail!("node frame truncated");
            }
            if bad || unpaired(&dst.n_lon[base..], &dst.n_lat[base..]) {
                bail!("node frame: coordinate out of range");
            }
            self.bufs[f_core] = buf;
            dst.n_meta.resize(base + n, Meta::default());
            let tstart = dst.nt_key.len() as u32;
            dst.n_tag.resize(
                base + n,
                Span {
                    start: tstart,
                    len: 0,
                },
            );
            if let (true, Some(ft)) = (tags, f_tags) {
                self.inflate(data, frames[ft], ft)?;
                let buf = std::mem::take(&mut self.bufs[ft]);
                decode_tags(
                    &buf,
                    &mut dst.n_tag[base..],
                    &mut dst.nt_key,
                    &mut dst.nt_val,
                    &self.local,
                )?;
                self.bufs[ft] = buf;
            }
            if meta && frames[f_meta].present {
                self.inflate(data, frames[f_meta], f_meta)?;
                decode_meta(&self.bufs[f_meta], &mut dst.n_meta[base..], &self.local)?;
            }
            out.nodes += n as u32;
        }

        if want_w {
            self.inflate(data, frames[F_W], F_W)?;
            let buf = std::mem::take(&mut self.bufs[F_W]);
            let mut rd = Rd::new(&buf);
            let n = rd.get_u() as usize;
            if n > buf.len() {
                bail!("way frame: bad count");
            }
            let base = dst.w_id.len();
            dst.w_id.reserve(n);
            let mut p = 0i64;
            let mut bad = false;
            for _ in 0..n {
                p = p.wrapping_add(rd.get_i());
                bad |= bad_id(p);
                dst.w_id.push(p);
            }
            if bad {
                bail!("way frame: ID out of range");
            }
            dst.w_ref.reserve(n);
            let ref_base = dst.wr_id.len();
            let mut total = ref_base as u64;
            for _ in 0..n {
                let v = rd.get_u();
                let len = v >> 1;
                if len >> 31 != 0 {
                    bail!("way frame: bad ref counts");
                }
                // The closed flag is kept in the top bit until refs are read.
                dst.w_ref.push(Span {
                    start: total as u32,
                    len: (len as u32) | (((v & 1) as u32) << 31),
                });
                total = total.saturating_add(len);
            }
            if rd.err {
                bail!("way frame truncated");
            }
            // Every stored ref is at least one byte of the inflated refs
            // frame, and a closed way leaves its last ref out. The size of
            // the block itself says nothing: a straight way with nodes in
            // ID order and even steps deflates to a few bytes.
            let nrefs = (total as usize).wrapping_sub(ref_base);
            if total > u32::MAX as u64 || nrefs > frames[F_W_REFS].raw_len + n {
                bail!("way frame: bad ref counts");
            }
            self.bufs[F_W] = buf;
            // Refs that are not read come out as zeros, as many as the
            // header says the refs frame holds. When that is far more than
            // its stored bytes, the frame is inflated to prove it, so that
            // a damaged header does not make the zeros cost gigabytes.
            let f = frames[F_W_REFS];
            if mask & M_REFS == 0
                && f.comp_len != 0
                && nrefs > f.comp_len.saturating_mul(64) + (1 << 16)
            {
                self.inflate(data, f, F_W_REFS)?;
            }
            if mask & M_REFS != 0 {
                self.inflate(data, frames[F_W_REFS], F_W_REFS)?;
                let buf = std::mem::take(&mut self.bufs[F_W_REFS]);
                let mut rd = Rd::new(&buf);
                dst.wr_id.reserve(nrefs);
                let mut p = 0i64;
                let mut bad = false;
                for i in base..base + n {
                    let s = dst.w_ref[i];
                    let closed = s.len >> 31 != 0;
                    let len = (s.len & 0x7fff_ffff) as usize;
                    let stored = len - (closed && len > 0) as usize;
                    let first = dst.wr_id.len();
                    for _ in 0..stored {
                        p = p.wrapping_add(rd.get_i());
                        bad |= bad_id(p);
                        dst.wr_id.push(p);
                    }
                    if closed && len > 0 {
                        let f = dst.wr_id.get(first).copied().unwrap_or(0);
                        dst.wr_id.push(f);
                    }
                }
                if rd.err {
                    bail!("way refs truncated");
                }
                if bad {
                    bail!("way refs: ID out of range");
                }
                self.bufs[F_W_REFS] = buf;
            } else {
                dst.wr_id.resize(ref_base + nrefs, 0);
            }

            if geom {
                self.inflate(data, frames[F_W_GEOM], F_W_GEOM)?;
                let buf = std::mem::take(&mut self.bufs[F_W_GEOM]);
                let mut rd = Rd::new(&buf);
                let mut bad = false;
                for col in 0..2 {
                    let (dstc, max) = if col == 0 {
                        (&mut dst.wr_lon, LON_MAX)
                    } else {
                        (&mut dst.wr_lat, LAT_MAX)
                    };
                    dstc.reserve(nrefs);
                    let mut p = 0i64;
                    for &s in &dst.w_ref[base..base + n] {
                        let closed = s.len >> 31 != 0;
                        let len = (s.len & 0x7fff_ffff) as usize;
                        let stored = len - (closed && len > 0) as usize;
                        let first = dstc.len();
                        for _ in 0..stored {
                            p = p.wrapping_add(rd.get_i());
                            bad |= bad_coord(p, max);
                            dstc.push(p as i32);
                        }
                        if closed && len > 0 {
                            let f = dstc.get(first).copied().unwrap_or(0);
                            dstc.push(f);
                        }
                    }
                }
                if bad || unpaired(&dst.wr_lon[ref_base..], &dst.wr_lat[ref_base..]) {
                    bail!("way coords: coordinate out of range");
                }
                if rd.err {
                    bail!("way coords truncated");
                }
                self.bufs[F_W_GEOM] = buf;
            } else {
                dst.wr_lon.resize(ref_base + nrefs, 0);
                dst.wr_lat.resize(ref_base + nrefs, 0);
            }
            for s in &mut dst.w_ref[base..] {
                s.len &= 0x7fff_ffff;
            }
            dst.w_meta.resize(base + n, Meta::default());
            let tstart = dst.wt_key.len() as u32;
            dst.w_tag.resize(
                base + n,
                Span {
                    start: tstart,
                    len: 0,
                },
            );
            if tags {
                self.inflate(data, frames[F_W_TAGS], F_W_TAGS)?;
                let buf = std::mem::take(&mut self.bufs[F_W_TAGS]);
                decode_tags(
                    &buf,
                    &mut dst.w_tag[base..],
                    &mut dst.wt_key,
                    &mut dst.wt_val,
                    &self.local,
                )?;
                self.bufs[F_W_TAGS] = buf;
            }
            if meta && frames[F_W_META].present {
                self.inflate(data, frames[F_W_META], F_W_META)?;
                decode_meta(&self.bufs[F_W_META], &mut dst.w_meta[base..], &self.local)?;
            }
            out.ways = n as u32;
        }

        if want_r {
            self.inflate(data, frames[F_R], F_R)?;
            let buf = std::mem::take(&mut self.bufs[F_R]);
            let mut rd = Rd::new(&buf);
            let n = rd.get_u() as usize;
            if n > buf.len() {
                bail!("relation frame: bad count");
            }
            let base = dst.r_id.len();
            let mut p = 0i64;
            let mut bad = false;
            for _ in 0..n {
                p = p.wrapping_add(rd.get_i());
                bad |= bad_id(p);
                dst.r_id.push(p);
            }
            if bad {
                bail!("relation frame: ID out of range");
            }
            let mem_base = dst.m_ref.len();
            let mut total = mem_base as u64;
            for _ in 0..n {
                let len = rd.get_u();
                dst.r_mem.push(Span {
                    start: total as u32,
                    len: len as u32,
                });
                total = total.saturating_add(len);
            }
            let nmem = (total as usize).wrapping_sub(mem_base);
            if rd.err || nmem > buf.len() || total > u32::MAX as u64 {
                bail!("relation frame: bad member counts");
            }
            let types = rd.take(nmem);
            for &t in types {
                if t != MEMBER_NODE && t != MEMBER_WAY && t != MEMBER_REL {
                    bail!("relation frame: bad member type");
                }
            }
            dst.m_type.extend_from_slice(types);
            p = 0;
            let mut bad = false;
            for _ in 0..nmem {
                p = p.wrapping_add(rd.get_i());
                bad |= bad_id(p);
                dst.m_ref.push(p);
            }
            if bad {
                bail!("relation frame: member ID out of range");
            }
            for _ in 0..nmem {
                let l = rd.get_u();
                if l >= nlocal {
                    bail!("relation frame: bad role id");
                }
                dst.m_role.push(self.local[l as usize]);
            }
            if rd.err {
                bail!("relation frame truncated");
            }
            self.bufs[F_R] = buf;

            let gstart = dst.g_lon.len() as u32;
            dst.m_geom.resize(
                mem_base + nmem,
                Span {
                    start: gstart,
                    len: 0,
                },
            );
            let rstart = dst.ring.len() as u32;
            dst.r_ring.resize(
                base + n,
                Span {
                    start: rstart,
                    len: 0,
                },
            );
            if geom && frames[F_R_GEOM].present {
                self.inflate(data, frames[F_R_GEOM], F_R_GEOM)?;
                let buf = std::mem::take(&mut self.bufs[F_R_GEOM]);
                let mut rd = Rd::new(&buf);
                let mut total = gstart as u64;
                for s in &mut dst.m_geom[mem_base..] {
                    let len = rd.get_u();
                    *s = Span {
                        start: total as u32,
                        len: len as u32,
                    };
                    total = total.saturating_add(len);
                }
                let nv = (total - gstart as u64) as usize;
                if rd.err || nv > buf.len() || total > u32::MAX as u64 {
                    bail!("relation geometry: bad vertex counts");
                }
                let mut bad = false;
                dst.g_lon.reserve(nv);
                let mut p = 0i64;
                for _ in 0..nv {
                    p = p.wrapping_add(rd.get_i());
                    bad |= bad_coord(p, LON_MAX);
                    dst.g_lon.push(p as i32);
                }
                dst.g_lat.reserve(nv);
                p = 0;
                for _ in 0..nv {
                    p = p.wrapping_add(rd.get_i());
                    bad |= bad_coord(p, LAT_MAX);
                    dst.g_lat.push(p as i32);
                }
                if bad || unpaired(&dst.g_lon[gstart as usize..], &dst.g_lat[gstart as usize..]) {
                    bail!("relation geometry: coordinate out of range");
                }
                for s in &mut dst.r_ring[base..] {
                    // Each word is at least a byte: a length past what is
                    // left of the frame is damage, and is not read out as
                    // zeros, which for every relation would cost the square
                    // of the frame's size.
                    let len = rd.get_u() as usize;
                    if len > rd.remaining() {
                        bail!("relation geometry: bad ring length");
                    }
                    *s = Span {
                        start: dst.ring.len() as u32,
                        len: len as u32,
                    };
                    for _ in 0..len {
                        dst.ring.push(rd.get_u() as u32);
                    }
                }
                if rd.err {
                    bail!("relation geometry truncated");
                }
                self.bufs[F_R_GEOM] = buf;
            }
            dst.r_meta.resize(base + n, Meta::default());
            let tstart = dst.rt_key.len() as u32;
            dst.r_tag.resize(
                base + n,
                Span {
                    start: tstart,
                    len: 0,
                },
            );
            if tags {
                self.inflate(data, frames[F_R_TAGS], F_R_TAGS)?;
                let buf = std::mem::take(&mut self.bufs[F_R_TAGS]);
                decode_tags(
                    &buf,
                    &mut dst.r_tag[base..],
                    &mut dst.rt_key,
                    &mut dst.rt_val,
                    &self.local,
                )?;
                self.bufs[F_R_TAGS] = buf;
            }
            if meta && frames[F_R_META].present {
                self.inflate(data, frames[F_R_META], F_R_META)?;
                decode_meta(&self.bufs[F_R_META], &mut dst.r_meta[base..], &self.local)?;
            }
            out.rels = n as u32;
        }
        out.bytes = head as u64 + self.inflated;
        Ok(out)
    }
}

fn decode_tags(
    buf: &[u8],
    spans: &mut [Span],
    keys: &mut Vec<u32>,
    vals: &mut Vec<u32>,
    local: &[u32],
) -> Result<()> {
    let mut rd = Rd::new(buf);
    let start = keys.len() as u64;
    let mut total = start;
    for s in spans.iter_mut() {
        let len = rd.get_u();
        *s = Span {
            start: total as u32,
            len: len as u32,
        };
        total = total.saturating_add(len);
    }
    let n = (total - start) as usize;
    if rd.err || n > buf.len() || total > u32::MAX as u64 {
        bail!("tag frame: bad counts");
    }
    let nlocal = local.len() as u64;
    keys.reserve(n);
    for _ in 0..n {
        let l = rd.get_u();
        if l >= nlocal {
            bail!("tag frame: bad string id");
        }
        keys.push(local[l as usize]);
    }
    vals.reserve(n);
    for _ in 0..n {
        let l = rd.get_u();
        if l >= nlocal {
            bail!("tag frame: bad string id");
        }
        vals.push(local[l as usize]);
    }
    if rd.err {
        bail!("tag frame truncated");
    }
    Ok(())
}

fn decode_meta(buf: &[u8], metas: &mut [Meta], local: &[u32]) -> Result<()> {
    let mut rd = Rd::new(buf);
    for m in metas.iter_mut() {
        m.version = rd.get_u() as u32;
    }
    let mut p = 0i64;
    for m in metas.iter_mut() {
        p = p.wrapping_add(rd.get_i());
        m.ts = p as u32;
    }
    p = 0;
    for m in metas.iter_mut() {
        p = p.wrapping_add(rd.get_i());
        m.cs = p as u32;
    }
    p = 0;
    for m in metas.iter_mut() {
        p = p.wrapping_add(rd.get_i());
        m.uid = p as u32;
    }
    p = 0;
    let nlocal = local.len() as i64;
    for m in metas.iter_mut() {
        p = p.wrapping_add(rd.get_i());
        if p < 0 || p >= nlocal {
            bail!("meta frame: bad user id");
        }
        m.user = local[p as usize];
    }
    if rd.err {
        bail!("meta frame truncated");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    /// Damaged blocks give errors, never panics. Frames are stored
    /// uncompressed and checksums are ignored, so that the damage reaches
    /// the frame decoders.
    #[test]
    fn damaged_blocks_are_errors() {
        use crate::util::fuzz::{mutate, no_panic, Rng};
        let dir = crate::util::TestDir::new(format!("mosaic-fuzz-block-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("f.mosaic");
        std::fs::copy(
            concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/fixture.mosaic"),
            &p,
        )
        .unwrap();
        let store = crate::store::Store::open(&p, false).unwrap();
        let mut dec = Decoder::new().unwrap();
        let mut enc = Encoder::new(3).unwrap();
        enc.stored_frames = true;
        let mut good = Vec::new();
        for (addr, ext) in store.dir.iter().unwrap() {
            let mut b = Batch::new();
            dec.decode(&store.block(addr, ext).unwrap(), M_ALL, &mut b)
                .unwrap();
            let rows = |n: usize| (0..n as u32).collect::<Vec<u32>>();
            let mut out = Vec::new();
            enc.encode(
                &b,
                &rows(b.n_id.len()),
                &rows(b.w_id.len()),
                &rows(b.r_id.len()),
                &mut out,
            )
            .unwrap();
            good.push(out);
        }
        drop(store);
        dec.skip_sums = true;
        let mut rng = Rng(0x5eed);
        let mut b = Batch::new();
        let mut boxes = Vec::new();
        for g in &good {
            b.clear();
            dec.decode(g, M_ALL, &mut b).unwrap();
        }
        // Decoded, failed in the header, failed in a frame.
        let mut seen = [0u32; 3];
        for round in 0..6000 {
            let g = &good[rng.below(good.len())];
            // Mostly frame contents; sometimes the header too.
            let from = if round % 4 == 0 {
                0
            } else {
                header_len(g).unwrap_or(0)
            };
            let bad = mutate(&mut rng, g, from);
            let mask = [M_ALL, M_NT | M_NU, M_W | M_REFS | M_GEOM, M_R | M_GEOM, M_W][round % 5];
            no_panic(&format!("block round {round}"), || {
                b.clear();
                match dec.decode(&bad, mask, &mut b) {
                    Ok(_) => seen[0] += 1,
                    Err(e) if format!("{e:#}").contains("header") => seen[1] += 1,
                    Err(_) => seen[2] += 1,
                }
                let _ = dec.rel_boxes(&bad, &mut boxes);
                let _ = block_address(&bad);
            });
        }
        assert!(
            seen[0] > 500 && seen[1] > 10 && seen[2] > 500,
            "decoded, header errors, frame errors: {seen:?}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    use super::*;

    fn sample() -> Batch {
        let mut b = Batch::new();
        let hw = b.strings.intern(b"highway");
        let res = b.strings.intern(b"residential");
        let user = b.strings.intern(b"mapper");
        let outer = b.strings.intern(b"outer");
        let meta = Meta {
            version: 3,
            ts: 1_700_000_000,
            cs: 123_456,
            uid: 42,
            user,
        };
        b.push_node(10, -1_222_000_000, 377_000_000, meta);
        b.push_node(11, -1_222_000_100, 377_000_050, meta);
        b.push_node_tag(hw, res);
        b.push_node(15, -1_222_000_200, 377_000_090, Meta::default());
        b.push_way(100, meta);
        b.push_way_tag(hw, res);
        for (id, lon, lat) in [(10, 1, 2), (11, 3, 4), (15, 5, 6), (10, 1, 2)] {
            b.push_way_ref(id, lon, lat);
        }
        b.push_way(101, meta);
        b.push_way_ref(11, 3, 4);
        b.push_way_ref(15, 5, 6);
        b.push_rel(7, meta);
        b.push_rel_tag(hw, res);
        b.push_member(MEMBER_WAY, 100, outer);
        for (lon, lat) in [(1, 2), (3, 4), (5, 6), (1, 2)] {
            b.push_member_coord(lon, lat);
        }
        b.push_member(MEMBER_NODE, 10, 0);
        b.push_member_coord(1, 2);
        b.push_member(MEMBER_REL, 9, 0);
        b.set_rings(&[1, 2, 0]);
        b
    }

    #[test]
    fn roundtrip_all() {
        let b = sample();
        let mut enc = Encoder::new(3).unwrap();
        let mut out = Vec::new();
        enc.encode(&b, &[0, 1, 2], &[0, 1], &[0], &mut out).unwrap();
        let mut dec = Decoder::new().unwrap();
        let mut d = Batch::new();
        let c = dec.decode(&out, M_ALL, &mut d).unwrap();
        assert_eq!((c.nodes, c.ways, c.rels), (3, 2, 1));
        // Tagged nodes come first.
        assert_eq!(d.n_id, vec![11, 10, 15]);
        assert_eq!(d.n_lon[1], -1_222_000_000);
        assert_eq!(d.n_meta[1].cs, 123_456);
        assert_eq!(d.strings.get(d.n_meta[1].user), b"mapper");
        assert_eq!(
            d.strings.get(d.nt_key[d.n_tag[0].start as usize]),
            b"highway"
        );
        assert_eq!(d.way_refs(0), &[10, 11, 15, 10]);
        assert_eq!(d.way_lons(0), &[1, 3, 5, 1]);
        assert_eq!(d.way_lats(1), &[4, 6]);
        assert_eq!(d.m_type, vec![MEMBER_WAY, MEMBER_NODE, MEMBER_REL]);
        assert_eq!(d.m_geom[0].len, 4);
        assert_eq!(d.g_lat[..4], [2, 4, 6, 2]);
        assert_eq!(d.strings.get(d.m_role[0]), b"outer");
        assert_eq!(d.ring[d.r_ring[0].range()], [1, 2, 0]);
        // A full decode reads everything but the box frame.
        let mut boxes = Vec::new();
        let n = dec.rel_boxes(&out, &mut boxes).unwrap();
        assert_eq!(boxes, vec![b.rel_bbox(0)]);
        assert!(c.bytes < out.len() as u64 && n < c.bytes);

        // A second decode into the same batch goes through interning.
        let c2 = dec.decode(&out, M_ALL, &mut d).unwrap();
        assert_eq!(c2.ways, 2);
        assert_eq!(d.way_refs(2), &[10, 11, 15, 10]);
        assert_eq!(
            d.wt_key[d.w_tag[2].start as usize],
            d.wt_key[d.w_tag[0].start as usize]
        );
    }

    #[test]
    fn partial_and_corrupt() {
        let b = sample();
        let mut enc = Encoder::new(3).unwrap();
        let mut out = Vec::new();
        enc.encode(&b, &[0, 1, 2], &[0, 1], &[0], &mut out).unwrap();
        let mut dec = Decoder::new().unwrap();
        let mut d = Batch::new();
        dec.decode(&out, M_W | M_REFS, &mut d).unwrap();
        assert!(d.n_id.is_empty() && d.r_id.is_empty());
        assert_eq!(d.way_refs(0), &[10, 11, 15, 10]);
        let mut g = Batch::new();
        dec.decode(&out, M_W | M_GEOM, &mut g).unwrap();
        assert_eq!(g.way_refs(0), &[0, 0, 0, 0]);
        assert_eq!(g.way_lons(0), &[1, 3, 5, 1]);
        assert_eq!(d.w_tag[0].len, 0);
        // Truncations and bit flips must fail or decode, never panic.
        for cut in 0..out.len() {
            let mut d = Batch::new();
            let _ = dec.decode(&out[..cut], M_ALL, &mut d);
        }
        for i in 0..out.len() {
            let mut bad = out.clone();
            bad[i] ^= 0x55;
            let mut d = Batch::new();
            let _ = dec.decode(&bad, M_ALL, &mut d);
            let mut boxes = Vec::new();
            let _ = dec.rel_boxes(&bad, &mut boxes);
            let _ = dec.rel_boxes(&out[..i], &mut boxes);
        }
    }

    /// Every byte of a block is covered by a checksum: the header by its
    /// own, each frame by the one in the header. A damaged byte anywhere is
    /// an error, never different elements.
    #[test]
    fn every_damaged_byte_is_caught() {
        let b = sample();
        let mut enc = Encoder::new(3).unwrap();
        let mut out = Vec::new();
        enc.encode(&b, &[0, 1, 2], &[0, 1], &[0], &mut out).unwrap();
        stamp_address(&mut out, 0x0003_0000_0005_0006).unwrap();
        let mut dec = Decoder::new().unwrap();
        let mut d = Batch::new();
        dec.decode(&out, M_ALL, &mut d).unwrap();
        for i in 0..out.len() {
            for bit in [0x01u8, 0x80] {
                let mut bad = out.clone();
                bad[i] ^= bit;
                // `decode` reads every frame but the relation boxes, which
                // `rel_boxes` reads.
                let mut d = Batch::new();
                let mut boxes = Vec::new();
                assert!(
                    dec.decode(&bad, M_ALL, &mut d).is_err()
                        || dec.rel_boxes(&bad, &mut boxes).is_err(),
                    "byte {i} of {} flipped went unnoticed",
                    out.len()
                );
            }
        }
    }

    #[test]
    fn stamped_address() {
        let b = sample();
        let mut enc = Encoder::new(3).unwrap();
        let mut out = Vec::new();
        enc.encode(&b, &[0, 1, 2], &[0, 1], &[0], &mut out).unwrap();
        assert_eq!(block_address(&out).unwrap(), 0);
        let addr = crate::tile::Tile::new(12, 1000, 2000).with_part(3).0;
        stamp_address(&mut out, addr).unwrap();
        assert_eq!(block_address(&out).unwrap(), addr);
        let mut dec = Decoder::new().unwrap();
        let mut d = Batch::new();
        assert_eq!(dec.decode(&out, M_ALL, &mut d).unwrap().rels, 1);
        // A block of another version is not mistaken for one.
        let mut old = out.clone();
        old[0] = 1;
        assert!(block_address(&old).is_err());
        assert!(dec.decode(&old, M_ALL, &mut d).is_err());
    }

    /// Without metadata the metadata frames and the user names are absent,
    /// and the elements decode with empty metadata.
    #[test]
    fn no_metadata_blocks() {
        let b = sample();
        let mut enc = Encoder::new(3).unwrap();
        let mut with = Vec::new();
        enc.encode(&b, &[0, 1, 2], &[0, 1], &[0], &mut with)
            .unwrap();
        enc.meta = false;
        let mut without = Vec::new();
        enc.encode(&b, &[0, 1, 2], &[0, 1], &[0], &mut without)
            .unwrap();
        assert!(without.len() < with.len());
        let mut dec = Decoder::new().unwrap();
        let (frames, _) = dec.header(&without).unwrap();
        for f in [F_NT_META, F_NU_META, F_W_META, F_R_META] {
            assert!(!frames[f].present, "{}", FRAME_NAMES[f]);
        }
        let mut d = Batch::new();
        dec.decode(&without, M_ALL, &mut d).unwrap();
        assert_eq!(d.n_id, vec![11, 10, 15]);
        assert!(d
            .n_meta
            .iter()
            .chain(&d.w_meta)
            .chain(&d.r_meta)
            .all(|m| m.version == 0 && m.user == 0));
        assert!(d.strings.len() < b.strings.len(), "user name stored");
    }

    /// A block depends on its elements, not on the order in which their
    /// strings were interned: a parallel build interns in whatever order
    /// rows arrive, and builds must still be byte-identical.
    #[test]
    fn encoding_ignores_intern_order() {
        fn batch(order: &[&[u8]]) -> Batch {
            let mut b = Batch::new();
            for s in order {
                b.strings.intern(s);
            }
            let k = b.strings.intern(b"amenity");
            let (x, y) = (b.strings.intern(b"cafe"), b.strings.intern(b"bench"));
            b.push_node(1, 10, 20, Meta::default());
            b.push_node_tag(k, x);
            b.push_node(2, 30, 40, Meta::default());
            b.push_node_tag(k, y);
            b
        }
        let mut enc = Encoder::new(3).unwrap();
        let (mut one, mut two) = (Vec::new(), Vec::new());
        let a = batch(&[b"cafe", b"bench"]);
        let c = batch(&[b"bench", b"cafe"]);
        enc.encode(&a, &[0, 1], &[], &[], &mut one).unwrap();
        enc.encode(&c, &[0, 1], &[], &[], &mut two).unwrap();
        assert_eq!(one, two);
    }

    /// Found on the United States: a block whose ways deflate to far less
    /// than a byte per vertex is a valid block.
    #[test]
    fn regular_ways_decode() {
        let mut b = Batch::new();
        for w in 0..4i64 {
            b.push_way(w + 1, Meta::default());
            for i in 0..2000i64 {
                b.push_way_ref(1_000_000 + i, -1_000_000_000, 400_000_000 + 1000 * i as i32);
            }
        }
        let mut enc = Encoder::new(3).unwrap();
        let mut out = Vec::new();
        enc.encode(&b, &[], &[0, 1, 2, 3], &[], &mut out).unwrap();
        assert!(out.len() < 2000, "{} bytes", out.len());
        let mut dec = Decoder::new().unwrap();
        for mask in [M_ALL, M_W, M_W | M_REFS, M_W | M_GEOM] {
            let mut d = Batch::new();
            dec.decode(&out, mask, &mut d).unwrap();
            assert_eq!(d.w_id, [1, 2, 3, 4]);
            assert_eq!(d.way_refs(3).len(), 2000);
        }
        let mut d = Batch::new();
        dec.decode(&out, M_ALL, &mut d).unwrap();
        assert_eq!(d.way_refs(2)[1999], 1_001_999);
        assert_eq!(d.way_lats(1)[1999], 400_000_000 + 1000 * 1999);
    }

    /// Inputs the fuzz target `block` failed on (fuzz/regressions/block).
    /// Each decodes to rows that the code after the decoder can use, or is
    /// an error.
    #[test]
    fn fuzz_regressions() {
        use crate::tile::NO_COORD;
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/fuzz/regressions/block");
        let mut dec = Decoder::new().unwrap();
        dec.skip_sums = true;
        let ok = |x: i32, y: i32| {
            (x == NO_COORD && y == NO_COORD)
                || (x.unsigned_abs() <= 1_800_000_000 && y.unsigned_abs() <= 900_000_000)
        };
        for f in std::fs::read_dir(dir).unwrap() {
            let p = f.unwrap().path();
            let data = std::fs::read(&p).unwrap();
            for mask in [
                M_ALL,
                M_NT | M_NU | M_TAGS,
                M_W | M_GEOM,
                M_W,
                M_W | M_REFS,
                M_R | M_GEOM | M_TAGS,
            ] {
                let mut b = Batch::new();
                if dec.decode(&data, mask, &mut b).is_err() {
                    continue;
                }
                let all = |l: &[i32], a: &[i32]| l.iter().zip(a).all(|(&x, &y)| ok(x, y));
                assert!(
                    all(&b.n_lon, &b.n_lat) && all(&b.wr_lon, &b.wr_lat) && all(&b.g_lon, &b.g_lat),
                    "{p:?}"
                );
                let mut ids = b
                    .n_id
                    .iter()
                    .chain(&b.w_id)
                    .chain(&b.r_id)
                    .chain(&b.wr_id)
                    .chain(&b.m_ref);
                assert!(
                    ids.all(|&i| (0..=crate::store::MAX_ID).contains(&i)),
                    "{p:?}"
                );
                for r in 0..b.w_id.len() as u32 {
                    b.way_home(r);
                }
                for r in 0..b.r_id.len() as u32 {
                    b.rel_home(r);
                }
                // Encoded again, as an update does, the rows decode.
                let rows = |n: usize| (0..n as u32).collect::<Vec<u32>>();
                let mut out = Vec::new();
                Encoder::new(1)
                    .unwrap()
                    .encode(
                        &b,
                        &rows(b.n_id.len()),
                        &rows(b.w_id.len()),
                        &rows(b.r_id.len()),
                        &mut out,
                    )
                    .unwrap();
                dec.decode(&out, M_ALL, &mut Batch::new()).unwrap();
            }
        }
    }

    /// A block of the given frames with good checksums: (frame, stored
    /// bytes, raw_len, compressed).
    fn raw_block(frames: &[(usize, Vec<u8>, usize, bool)]) -> Vec<u8> {
        let mut out = vec![BLOCK_VERSION];
        out.extend_from_slice(&0u64.to_le_bytes());
        put_u(&mut out, frames.len() as u64);
        for (id, b, raw_len, packed) in frames {
            out.push(*id as u8);
            put_u(&mut out, *raw_len as u64);
            put_u(&mut out, if *packed { b.len() as u64 } else { 0 });
            out.extend_from_slice(&sum32(b).to_le_bytes());
        }
        let h = sum32(&out);
        out.extend_from_slice(&h.to_le_bytes());
        for (_, b, _, _) in frames {
            out.extend_from_slice(b);
        }
        out
    }

    fn stored(id: usize, vals: &[i64]) -> (usize, Vec<u8>, usize, bool) {
        let mut b = Vec::new();
        for &v in vals {
            put_u(&mut b, v as u64);
        }
        let n = b.len();
        (id, b, n, false)
    }

    /// Found by review: a ring length was checked against the size of the
    /// whole frame, not what was left of it, and the words past the end
    /// were read as zeros, for every relation: the square of the frame's
    /// size. Now such a length is an error.
    #[test]
    fn ring_lengths_past_the_frame_are_errors() {
        let n = 3000;
        // Relations 1..=n without members; ids as deltas of one.
        let mut rel = vec![n];
        rel.extend(std::iter::repeat_n(2, n as usize)); // zigzag(1)
        rel.extend(std::iter::repeat_n(0, n as usize));
        let geom: Vec<i64> = std::iter::repeat_n(n * 2, n as usize).collect();
        let b = raw_block(&[stored(F_R, &rel), stored(F_R_GEOM, &geom)]);
        let mut dec = Decoder::new().unwrap();
        let mut d = Batch::new();
        let t0 = std::time::Instant::now();
        let err = dec
            .decode(&b, M_R | M_GEOM, &mut d)
            .unwrap_err()
            .to_string();
        assert!(err.contains("ring length"), "{err}");
        assert!(d.ring.len() < 10 * n as usize && t0.elapsed().as_secs() < 2);
    }

    /// Coordinates outside ±180° and ±90° are errors, except the mark of
    /// a vertex whose node is not in the file: the code after the decoder
    /// computes tiles and weights from them.
    #[test]
    fn coordinates_out_of_range_are_errors() {
        let mut dec = Decoder::new().unwrap();
        let z = |v: i64| crate::varint::zigzag(v) as i64;
        for (lon, lat, ok) in [
            (1_800_000_000, -900_000_000, true),
            (1_800_000_001, 0, false),
            (0, 900_000_001, false),
            (i32::MIN as i64, i32::MIN as i64, true),
            (i32::MAX as i64, 0, false),
        ] {
            let b = raw_block(&[stored(F_NU, &[1, z(7), z(lon), z(lat)])]);
            let mut d = Batch::new();
            assert_eq!(
                dec.decode(&b, M_ALL, &mut d).is_ok(),
                ok,
                "node at {lon} {lat}"
            );
            let w = raw_block(&[
                stored(F_W, &[1, z(9), 2 << 1]),
                stored(F_W_REFS, &[z(7), z(1)]),
                stored(F_W_GEOM, &[0, z(lon), 0, z(lat)]),
                stored(F_W_TAGS, &[0]),
            ]);
            let mut d = Batch::new();
            assert_eq!(
                dec.decode(&w, M_ALL, &mut d).is_ok(),
                ok,
                "way at {lon} {lat}"
            );
        }
    }

    /// Found by review: a header could say a frame of a few bytes inflates
    /// to 2 GiB, and a reader allocated that before inflating. A length
    /// past what zstd can reach is an error; one below it is believed only
    /// as far as the frame really inflates.
    #[test]
    fn inflated_lengths_are_not_trusted() {
        let mut dec = Decoder::new().unwrap();
        let packed = zstd::bulk::compress(&[7u8; 100], 3).unwrap();
        let b = raw_block(&[(
            F_STR,
            packed.clone(),
            packed.len() * crate::envelope::ZSTD_MAX_RATIO + 1,
            true,
        )]);
        let mut boxes = Vec::new();
        let err = format!("{:#}", dec.rel_boxes(&b, &mut boxes).unwrap_err());
        assert!(err.contains("declares"), "{err}");
        // Way refs that are not read come out as zeros, as many as the
        // refs frame says it holds: here a billion, from 40 KiB.
        let mut rng = crate::util::fuzz::Rng(0x5eed);
        let noise: Vec<u8> = (0..40_000).map(|_| rng.next() as u8).collect();
        let mut c = zstd::bulk::Compressor::new(1).unwrap();
        c.set_parameter(zstd::stream::raw::CParameter::ContentSizeFlag(false))
            .unwrap();
        let refs = c.compress(&noise).unwrap();
        let b = raw_block(&[
            stored(F_W, &[1, 2, 1 << 31]),
            (F_W_REFS, refs, 1 << 30, true),
        ]);
        let mut d = Batch::new();
        let t0 = std::time::Instant::now();
        let err = format!("{:#}", dec.decode(&b, M_W, &mut d).unwrap_err());
        assert!(err.contains("inflated to"), "{err}");
        assert!(d.wr_id.capacity() < 1 << 20 && t0.elapsed().as_secs() < 2);
    }

    #[test]
    fn relation_boxes() {
        let mut b = Batch::new();
        // No coordinates at all, a single point, a box, the whole world.
        b.push_rel(1, Meta::default());
        b.push_member(MEMBER_REL, 5, 0);
        b.push_rel(2, Meta::default());
        b.push_member(MEMBER_NODE, 6, 0);
        b.push_member_coord(-1_800_000_000, 900_000_000);
        b.push_rel(3, Meta::default());
        b.push_member(MEMBER_WAY, 7, 0);
        for (x, y) in [
            (10, -20),
            (-30, 40),
            (crate::tile::NO_COORD, crate::tile::NO_COORD),
        ] {
            b.push_member_coord(x, y);
        }
        b.push_rel(4, Meta::default());
        b.push_member(MEMBER_WAY, 8, 0);
        b.push_member_coord(-1_800_000_000, -900_000_000);
        b.push_member_coord(1_800_000_000, 900_000_000);
        let mut enc = Encoder::new(3).unwrap();
        let mut out = Vec::new();
        enc.encode(&b, &[], &[], &[0, 1, 2, 3], &mut out).unwrap();
        let mut dec = Decoder::new().unwrap();
        let mut boxes = Vec::new();
        let read = dec.rel_boxes(&out, &mut boxes).unwrap();
        assert!(read < out.len() as u64);
        let want: Vec<BBox> = (0..4).map(|r| b.rel_bbox(r)).collect();
        assert_eq!(boxes, want);
        assert!(boxes[0].is_empty());
        assert_eq!(boxes[2].min_lon, -30);
        assert_eq!(boxes[2].max_lat, 40);
        // A block without relations has no boxes.
        let mut out = Vec::new();
        let mut n = Batch::new();
        n.push_node(1, 2, 3, Meta::default());
        enc.encode(&n, &[0], &[], &[], &mut out).unwrap();
        dec.rel_boxes(&out, &mut boxes).unwrap();
        assert!(boxes.is_empty());
    }
}
