//! Writing PBF: a minimal encoder, and a sink that takes elements in any
//! order from any thread and writes a PBF sorted by type and ID.
//!
//! The sink buckets elements by type and ID range into scratch storage, then
//! writes the buckets in order, so memory is bounded by a few buckets per
//! thread whatever the output size. The output depends only on the elements
//! added, not on the number of threads or the order of the calls.

use crate::batch::{Batch, Intern, StrMap};
use crate::spill::{Spill, Workers};
use crate::store::Super;
use crate::tile::BBox;
use crate::util::{in_order, Window};
use anyhow::{Context, Result};
use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::collections::HashMap;
use std::ffi::{c_char, CString};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Mutex, Once};

fn pv(buf: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        buf.push((v as u8) | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}

fn zz(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

fn key(buf: &mut Vec<u8>, field: u32, wire: u32) {
    pv(buf, ((field << 3) | wire) as u64);
}

fn field_bytes(buf: &mut Vec<u8>, field: u32, b: &[u8]) {
    key(buf, field, 2);
    pv(buf, b.len() as u64);
    buf.extend_from_slice(b);
}

fn field_varint(buf: &mut Vec<u8>, field: u32, v: u64) {
    key(buf, field, 0);
    pv(buf, v);
}

/// Block-local string table; index 0 is the empty string. Strings are
/// numbered in the order of first use. `slots` maps a string id of the
/// batch to its index, zero where it has none; it is all zero again when
/// the table is dropped, so one vector serves every block of a batch.
struct Table<'a> {
    slots: &'a mut Vec<u32>,
    order: Vec<u32>,
    /// Index of the empty string as a key of a dense node; zero until
    /// one is used.
    empty_key: u32,
}

impl<'a> Table<'a> {
    fn new(slots: &'a mut Vec<u32>, b: &Batch) -> Self {
        if slots.len() < b.strings.len() {
            slots.resize(b.strings.len(), 0);
        }
        Table {
            slots,
            order: vec![0],
            empty_key: 0,
        }
    }
    /// The index of a key of a dense node. Index 0 ends the tags of a
    /// node there, so an empty key gets an index of its own.
    #[inline]
    fn dense_key(&mut self, sid: u32) -> u32 {
        if sid != 0 {
            return self.get(sid);
        }
        if self.empty_key == 0 {
            self.empty_key = self.order.len() as u32;
            self.order.push(0);
        }
        self.empty_key
    }
    #[inline]
    fn get(&mut self, sid: u32) -> u32 {
        if sid == 0 {
            return 0;
        }
        let e = &mut self.slots[sid as usize];
        if *e == 0 {
            *e = self.order.len() as u32;
            self.order.push(sid);
        }
        *e
    }
    fn encode(&self, b: &Batch) -> Vec<u8> {
        let mut out = Vec::new();
        for &sid in &self.order {
            field_bytes(&mut out, 1, b.strings.get(sid));
        }
        out
    }
}

impl Drop for Table<'_> {
    fn drop(&mut self) {
        for &sid in &self.order {
            self.slots[sid as usize] = 0;
        }
    }
}

fn info(buf: &mut Vec<u8>, m: &crate::batch::Meta, user: u32) {
    let mut i = Vec::with_capacity(24);
    field_varint(&mut i, 1, m.version as i32 as i64 as u64);
    field_varint(&mut i, 2, m.ts as u64);
    field_varint(&mut i, 3, m.cs as u64);
    field_varint(&mut i, 4, m.uid as i32 as i64 as u64);
    field_varint(&mut i, 5, user as u64);
    field_bytes(buf, 4, &i);
}

/// What the OSMHeader of an output says, and whether elements carry
/// metadata.
#[derive(Clone, Debug)]
pub struct PbfHeader {
    /// Write `Info`/`DenseInfo`. Off for a file without metadata.
    pub meta: bool,
    pub bbox: Option<BBox>,
    pub repl_seq: i64,
    pub repl_ts: i64,
    pub repl_url: String,
}

impl PbfHeader {
    /// The header of a PBF written from a whole Mosaic file.
    ///
    /// The replication fields are those of the file. A diff applied
    /// without its replication state leaves the sequence number unknown
    /// (0), and the header then leaves it out; the timestamp and the base
    /// URL stay, and a replication client finds the sequence number from
    /// them.
    pub fn of(sb: &Super) -> PbfHeader {
        PbfHeader {
            meta: sb.has_metadata(),
            bbox: (!sb.bbox.is_empty()).then_some(sb.bbox),
            repl_seq: sb.repl_seq,
            repl_ts: sb.repl_ts,
            repl_url: sb.repl_url.clone(),
        }
    }
}

/// One PrimitiveBlock holding the given rows of one element type. `slots`
/// is scratch space for the string table.
fn primitive_block(b: &Batch, kind: u8, rows: &[u32], meta: bool, slots: &mut Vec<u32>) -> Vec<u8> {
    let mut st = Table::new(slots, b);
    let mut group = Vec::new();
    match kind {
        0 => {
            let (mut ids, mut lats, mut lons, mut kv) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut ver, mut ts, mut cs, mut uid, mut usr) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut pid, mut plat, mut plon, mut pts, mut pcs, mut puid, mut pusr) =
                (0i64, 0i64, 0i64, 0i64, 0i64, 0i64, 0i64);
            let mut any_tags = false;
            for &r in rows {
                let r = r as usize;
                pv(&mut ids, zz(b.n_id[r] - pid));
                pid = b.n_id[r];
                pv(&mut lats, zz(b.n_lat[r] as i64 - plat));
                plat = b.n_lat[r] as i64;
                pv(&mut lons, zz(b.n_lon[r] as i64 - plon));
                plon = b.n_lon[r] as i64;
                for i in b.n_tag[r].range() {
                    pv(&mut kv, st.dense_key(b.nt_key[i]) as u64);
                    pv(&mut kv, st.get(b.nt_val[i]) as u64);
                    any_tags = true;
                }
                pv(&mut kv, 0);
                if !meta {
                    continue;
                }
                let m = &b.n_meta[r];
                pv(&mut ver, m.version as i32 as i64 as u64);
                pv(&mut ts, zz(m.ts as i64 - pts));
                pts = m.ts as i64;
                pv(&mut cs, zz(m.cs as i64 - pcs));
                pcs = m.cs as i64;
                pv(&mut uid, zz(m.uid as i32 as i64 - puid));
                puid = m.uid as i32 as i64;
                let u = st.get(m.user) as i64;
                pv(&mut usr, zz(u - pusr));
                pusr = u;
            }
            let mut di = Vec::new();
            field_bytes(&mut di, 1, &ver);
            field_bytes(&mut di, 2, &ts);
            field_bytes(&mut di, 3, &cs);
            field_bytes(&mut di, 4, &uid);
            field_bytes(&mut di, 5, &usr);
            let mut dense = Vec::new();
            field_bytes(&mut dense, 1, &ids);
            if meta {
                field_bytes(&mut dense, 5, &di);
            }
            field_bytes(&mut dense, 8, &lats);
            field_bytes(&mut dense, 9, &lons);
            if any_tags {
                field_bytes(&mut dense, 10, &kv);
            }
            field_bytes(&mut group, 2, &dense);
        }
        1 => {
            for &r in rows {
                let ru = r as usize;
                let mut w = Vec::new();
                field_varint(&mut w, 1, b.w_id[ru] as u64);
                let (mut ks, mut vs) = (Vec::new(), Vec::new());
                for i in b.w_tag[ru].range() {
                    pv(&mut ks, st.get(b.wt_key[i]) as u64);
                    pv(&mut vs, st.get(b.wt_val[i]) as u64);
                }
                if !ks.is_empty() {
                    field_bytes(&mut w, 2, &ks);
                    field_bytes(&mut w, 3, &vs);
                }
                if meta {
                    let user = st.get(b.w_meta[ru].user);
                    info(&mut w, &b.w_meta[ru], user);
                }
                let mut refs = Vec::new();
                let mut p = 0i64;
                for &id in b.way_refs(r) {
                    pv(&mut refs, zz(id - p));
                    p = id;
                }
                if !refs.is_empty() {
                    field_bytes(&mut w, 8, &refs);
                }
                field_bytes(&mut group, 3, &w);
            }
        }
        _ => {
            for &r in rows {
                let ru = r as usize;
                let mut m = Vec::new();
                field_varint(&mut m, 1, b.r_id[ru] as u64);
                let (mut ks, mut vs) = (Vec::new(), Vec::new());
                for i in b.r_tag[ru].range() {
                    pv(&mut ks, st.get(b.rt_key[i]) as u64);
                    pv(&mut vs, st.get(b.rt_val[i]) as u64);
                }
                if !ks.is_empty() {
                    field_bytes(&mut m, 2, &ks);
                    field_bytes(&mut m, 3, &vs);
                }
                if meta {
                    let user = st.get(b.r_meta[ru].user);
                    info(&mut m, &b.r_meta[ru], user);
                }
                let (mut roles, mut ids, mut types) = (Vec::new(), Vec::new(), Vec::new());
                let mut p = 0i64;
                for i in b.r_mem[ru].range() {
                    pv(&mut roles, st.get(b.m_role[i]) as u64);
                    pv(&mut ids, zz(b.m_ref[i] - p));
                    p = b.m_ref[i];
                    pv(&mut types, b.m_type[i] as u64);
                }
                if !ids.is_empty() {
                    field_bytes(&mut m, 8, &roles);
                    field_bytes(&mut m, 9, &ids);
                    field_bytes(&mut m, 10, &types);
                }
                field_bytes(&mut group, 4, &m);
            }
        }
    }
    let mut block = Vec::with_capacity(group.len() + 1024);
    field_bytes(&mut block, 1, &st.encode(b));
    field_bytes(&mut block, 2, &group);
    block
}

/// A framed blob: length, BlobHeader, Blob with the data deflated at the
/// given zlib level, or stored as it is without one.
fn blob(ty: &str, raw: &[u8], zlib: Option<u32>) -> Result<Vec<u8>> {
    let mut body;
    match zlib {
        Some(level) => {
            let mut z = ZlibEncoder::new(
                Vec::with_capacity(raw.len() / 3 + 64),
                Compression::new(level),
            );
            z.write_all(raw).context("zlib")?;
            let zdata = z.finish().context("zlib")?;
            body = Vec::with_capacity(zdata.len() + 16);
            field_varint(&mut body, 2, raw.len() as u64);
            field_bytes(&mut body, 3, &zdata);
        }
        None => {
            body = Vec::with_capacity(raw.len() + 16);
            field_bytes(&mut body, 1, raw);
        }
    }
    let mut head = Vec::new();
    field_bytes(&mut head, 1, ty.as_bytes());
    field_varint(&mut head, 3, body.len() as u64);
    let mut out = Vec::with_capacity(body.len() + head.len() + 4);
    out.extend_from_slice(&(head.len() as u32).to_be_bytes());
    out.extend_from_slice(&head);
    out.extend_from_slice(&body);
    Ok(out)
}

fn header_blob(hd: &PbfHeader, zlib: Option<u32>) -> Result<Vec<u8>> {
    let mut h = Vec::new();
    if let Some(bb) = hd.bbox {
        // HeaderBBox: left, right, top, bottom in nanodegrees.
        let mut b = Vec::new();
        field_varint(&mut b, 1, zz(bb.min_lon as i64 * 100));
        field_varint(&mut b, 2, zz(bb.max_lon as i64 * 100));
        field_varint(&mut b, 3, zz(bb.max_lat as i64 * 100));
        field_varint(&mut b, 4, zz(bb.min_lat as i64 * 100));
        field_bytes(&mut h, 1, &b);
    }
    field_bytes(&mut h, 4, b"OsmSchema-V0.6");
    field_bytes(&mut h, 4, b"DenseNodes");
    field_bytes(&mut h, 5, b"Sort.Type_then_ID");
    field_bytes(&mut h, 16, crate::store::creator().as_bytes());
    if hd.repl_ts != 0 {
        field_varint(&mut h, 32, hd.repl_ts as u64);
    }
    if hd.repl_seq != 0 {
        field_varint(&mut h, 33, hd.repl_seq as u64);
    }
    if !hd.repl_url.is_empty() {
        field_bytes(&mut h, 34, hd.repl_url.as_bytes());
    }
    blob("OSMHeader", &h, zlib)
}

/// IDs per bucket, as a power of two, by element type: 2^24 nodes, 2^21
/// ways, 2^18 relations. A bucket is the most the final pass holds of one
/// range of IDs, so a range that the file holds whole stays below about
/// 1 GiB in memory.
const BUCKET_SHIFT: [u32; 3] = [24, 21, 18];
/// Consecutive buckets are encoded together until they hold this many
/// elements, so that a sparse output is not cut into small blocks.
const GROUP_ROWS: u64 = 64_000;
const ENTITIES_PER_BLOCK: usize = 8000;
/// Bound on the estimated size of a PrimitiveBlock before compression. The
/// PBF format allows 32 MiB; readers such as osmium refuse more.
const BLOCK_BYTES: usize = 16 << 20;

/// Bytes an element can take in a PrimitiveBlock at most, its strings
/// counted as if no other element shared them.
fn max_bytes(b: &Batch, kind: u8, row: u32) -> usize {
    let r = row as usize;
    let s = |sid: u32| b.strings.get(sid).len() + 16;
    let (meta, tags, keys, vals) = match kind {
        0 => (&b.n_meta[r], b.n_tag[r], &b.nt_key, &b.nt_val),
        1 => (&b.w_meta[r], b.w_tag[r], &b.wt_key, &b.wt_val),
        _ => (&b.r_meta[r], b.r_tag[r], &b.rt_key, &b.rt_val),
    };
    let mut n = 128 + s(meta.user);
    for i in tags.range() {
        n += s(keys[i]) + s(vals[i]);
    }
    match kind {
        1 => n += 10 * b.w_ref[r].len as usize,
        2 => {
            for m in b.r_mem[r].range() {
                n += 11 + s(b.m_role[m]);
            }
        }
        _ => {}
    }
    n
}

/// Cut rows into blocks of at most `ENTITIES_PER_BLOCK` elements and
/// `BLOCK_BYTES` estimated bytes.
fn block_rows<'a>(b: &Batch, kind: u8, rows: &'a [u32]) -> Vec<&'a [u32]> {
    let mut out = Vec::new();
    let (mut start, mut bytes) = (0, 0);
    for (i, &r) in rows.iter().enumerate() {
        let n = max_bytes(b, kind, r);
        if i > start && (i - start == ENTITIES_PER_BLOCK || bytes + n > BLOCK_BYTES) {
            out.push(&rows[start..i]);
            (start, bytes) = (i, 0);
        }
        bytes += n;
    }
    if start < rows.len() {
        out.push(&rows[start..]);
    }
    out
}

/// Consecutive buckets of one element type, encoded: element type, count,
/// framed blobs.
struct Encoded {
    kind: usize,
    count: u64,
    bytes: Vec<u8>,
}

/// Consecutive buckets of one element type: the type, and the scratch
/// chunks of each bucket.
struct Group<'a> {
    kind: u8,
    chunks: Vec<&'a [(u64, u32)]>,
}

fn encode_group(spill: &Spill, g: &Group, meta: bool, zlib: Option<u32>) -> Result<Encoded> {
    let kind = g.kind;
    let mut b = Batch::new();
    for c in &g.chunks {
        spill.load(c, &mut b)?;
    }
    let ids: &[i64] = match kind {
        0 => &b.n_id,
        1 => &b.w_id,
        _ => &b.r_id,
    };
    let mut keyed: Vec<(i64, u32)> = ids.iter().zip(0..).map(|(&id, r)| (id, r)).collect();
    keyed.sort_unstable();
    keyed.dedup_by_key(|k| k.0);
    let rows: Vec<u32> = keyed.into_iter().map(|k| k.1).collect();
    // One thread encodes the whole group. A thread that waited inside a
    // group for work it shares with others would take up other groups
    // meanwhile, and the group it waits on would hold up the writer.
    let mut bytes = Vec::new();
    let mut slots = Vec::new();
    for c in block_rows(&b, kind, &rows) {
        let raw = primitive_block(&b, kind, c, meta, &mut slots);
        bytes.extend_from_slice(&blob("OSMData", &raw, zlib)?);
    }
    Ok(Encoded {
        kind: kind as usize,
        count: rows.len() as u64,
        bytes,
    })
}

/// Key of the bucket of an element: type in the top bits, then the range of
/// IDs. Keys sort as the output does.
#[inline]
fn bucket(kind: u8, id: i64) -> u64 {
    ((kind as u64) << 48) | (id as u64 >> BUCKET_SHIFT[kind as usize])
}

pub struct PbfSink {
    header: PbfHeader,
    spill: Spill,
    workers: Workers,
    /// Elements added to each bucket. Which buckets are encoded together
    /// follows from these counts, not from the scratch chunks, whose sizes
    /// depend on the threads.
    rows: Mutex<HashMap<u64, u64>>,
    /// Deflate level of the blobs; none to store them as they are.
    zlib: Option<u32>,
    /// `GROUP_ROWS` and `WRITE_WINDOW`; tests lower them.
    group_rows: u64,
    window: u64,
}

/// Heap the buffers of all threads may hold before they are spilled.
const SPILL_BUDGET: usize = 256 << 20;
/// A buffer is spilled when it grows past this.
const SPILL_LIMIT: usize = 128 << 10;
/// Scratch bytes of the groups under way in the final pass.
const WRITE_WINDOW: u64 = 128 << 20;

impl PbfSink {
    pub fn new(tmp: &Path, header: PbfHeader) -> Result<PbfSink> {
        Ok(PbfSink {
            header,
            spill: Spill::create(tmp, "pbfsink")?,
            workers: Workers::new(SPILL_BUDGET)?,
            rows: Mutex::new(HashMap::new()),
            zlib: Some(6),
            group_rows: GROUP_ROWS,
            window: WRITE_WINDOW,
        })
    }

    /// Smaller groups and window, so that a small test has many groups in
    /// flight.
    #[cfg(test)]
    fn limits(mut self, group_rows: u64, window: u64) -> PbfSink {
        (self.group_rows, self.window) = (group_rows, window);
        self
    }

    /// Deflate the blobs at this zlib level (0 to 9), or store them
    /// uncompressed with `None`. The default is 6, as osmium writes.
    pub fn compression(mut self, zlib: Option<u32>) -> PbfSink {
        self.zlib = zlib;
        self
    }

    /// Add rows of `src`. Callable from any thread. The coordinates of way
    /// nodes and relation members are not kept: a PBF does not hold them.
    pub fn add(&self, src: &Batch, nodes: &[u32], ways: &[u32], rels: &[u32]) -> Result<()> {
        if nodes.is_empty() && ways.is_empty() && rels.is_empty() {
            return Ok(());
        }
        let mut counts: Vec<(u64, u64)> = Vec::new();
        let mut count = |key: u64| match counts.last_mut() {
            Some(c) if c.0 == key => c.1 += 1,
            _ => counts.push((key, 1)),
        };
        {
            let mut w = self.workers.get()?;
            let mut map = Intern::default();
            let mut last = usize::MAX;
            for &r in nodes {
                let key = bucket(0, src.n_id[r as usize]);
                count(key);
                let i = w.slot(key);
                if i != last {
                    map.reset();
                    last = i;
                }
                w.batches[i].copy_node(src, r, &mut map);
            }
            for &r in ways {
                let key = bucket(1, src.w_id[r as usize]);
                count(key);
                let i = w.slot(key);
                if i != last {
                    map.reset();
                    last = i;
                }
                copy_way(&mut w.batches[i], src, r, &mut map);
            }
            for &r in rels {
                let key = bucket(2, src.r_id[r as usize]);
                count(key);
                let i = w.slot(key);
                if i != last {
                    map.reset();
                    last = i;
                }
                copy_rel(&mut w.batches[i], src, r, &mut map);
            }
            w.after_block(SPILL_LIMIT, &self.spill)?;
        }
        let mut rows = self.rows.lock().map_err(|_| anyhow::anyhow!("sink lock"))?;
        for (key, n) in counts {
            *rows.entry(key).or_default() += n;
        }
        Ok(())
    }

    /// Write the PBF to `out`, or to standard output if `out` is `-`.
    /// Returns the element counts; an element added more than once is
    /// written once.
    ///
    /// A device or a pipe is written in place. A file is written under
    /// another name and renamed when it is complete, so a failed export
    /// leaves no file that looks like a PBF. The other name holds the
    /// process ID, so two exports to one output do not share it, and
    /// SIGINT, SIGTERM or SIGHUP remove it. A symbolic link is followed:
    /// the file it names is replaced, and the link stays.
    pub fn finish(self, out: &Path) -> Result<[u64; 3]> {
        if out == Path::new("-") {
            let stdout = std::io::stdout();
            return self.write(&mut BufWriter::with_capacity(1 << 20, stdout.lock()));
        }
        if std::fs::metadata(out).is_ok_and(|m| !m.is_file()) {
            let f = File::options()
                .write(true)
                .open(out)
                .with_context(|| format!("open {}", out.display()))?;
            return self.write(&mut BufWriter::with_capacity(1 << 20, f));
        }
        let out = &follow_links(out);
        let mut part = out.as_os_str().to_owned();
        part.push(format!(".{}.partial", std::process::id()));
        let part = PathBuf::from(part);
        let _guard = Partial::register(&part);
        let res = File::create(&part)
            .with_context(|| format!("create {}", part.display()))
            .and_then(|f| self.write(&mut BufWriter::with_capacity(1 << 20, f)));
        match res {
            Ok(counts) => {
                std::fs::rename(&part, out)
                    .with_context(|| format!("rename {} to {}", part.display(), out.display()))?;
                Ok(counts)
            }
            Err(e) => {
                std::fs::remove_file(&part).ok();
                Err(e)
            }
        }
    }

    /// Groups of buckets are sorted and encoded in parallel and written in
    /// order. Groups are started while those under way weigh less than a
    /// bound, and not too far ahead of the writer, so memory stays bounded
    /// when one group is large or slow.
    fn write(self, f: &mut impl Write) -> Result<[u64; 3]> {
        let PbfSink {
            header,
            spill,
            workers,
            rows,
            zlib,
            group_rows,
            window,
        } = self;
        workers.flush_all(&spill)?;
        // The buffers keep their capacity after a flush.
        drop(workers);
        let rows = rows
            .into_inner()
            .map_err(|_| anyhow::anyhow!("sink lock"))?;
        let (_, parts) = spill.take_index()?;
        let mut groups: Vec<Group> = Vec::new();
        let mut in_last = 0;
        for (key, chunks) in &parts {
            let kind = (key >> 48) as u8;
            match groups.last_mut() {
                Some(g) if g.kind == kind && in_last < group_rows => g.chunks.push(chunks),
                _ => {
                    groups.push(Group {
                        kind,
                        chunks: vec![chunks],
                    });
                    in_last = 0;
                }
            }
            in_last += rows.get(key).copied().unwrap_or(0);
        }
        f.write_all(&header_blob(&header, zlib)?)
            .context("write header")?;
        let mut counts = [0u64; 3];
        // A group weighs its scratch bytes. What it holds while it is
        // encoded is some 15 times that.
        in_order(
            &groups,
            Window {
                active: window,
                waiting: 2 * window,
            },
            |g| {
                g.chunks
                    .iter()
                    .flat_map(|c| c.iter())
                    .map(|c| c.1 as u64)
                    .sum()
            },
            |g| encode_group(&spill, g, header.meta, zlib),
            |e| {
                let e = e?;
                counts[e.kind] += e.count;
                f.write_all(&e.bytes).context("write blob")
            },
        )?;
        f.flush().context("flush")?;
        Ok(counts)
    }
}

/// The path a chain of symbolic links ends at; the path itself if it is
/// not a link. The end need not exist.
fn follow_links(path: &Path) -> PathBuf {
    let mut p = path.to_path_buf();
    // As many links as the kernel follows.
    for _ in 0..40 {
        let Ok(t) = std::fs::read_link(&p) else {
            break;
        };
        // A relative target is relative to the directory of the link.
        p = match p.parent() {
            Some(d) => d.join(t),
            None => t,
        };
    }
    p
}

/// The partial output that a signal removes; null when there is none.
static PARTIAL: AtomicPtr<c_char> = AtomicPtr::new(std::ptr::null_mut());

/// Remove the partial output, then end the process by the signal as it
/// would have ended without the handler. Only calls that are safe in a
/// signal handler.
extern "C" fn remove_partial(sig: libc::c_int) {
    let p = PARTIAL.swap(std::ptr::null_mut(), Ordering::SeqCst);
    // SAFETY: `p` is null or a leaked C string; unlink, signal and raise
    // are async-signal-safe.
    unsafe {
        if !p.is_null() {
            libc::unlink(p);
        }
        libc::signal(sig, libc::SIG_DFL);
        libc::raise(sig);
    }
}

/// While it lives, a signal that ends the process removes the partial
/// output first. One partial output at a time is registered; the others
/// are written without the guard.
struct Partial(*mut c_char);

impl Partial {
    fn register(path: &Path) -> Partial {
        static INSTALL: Once = Once::new();
        INSTALL.call_once(|| {
            for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
                // SAFETY: plain sigaction calls on a zeroed struct. A
                // signal that is ignored or has a handler is left alone.
                unsafe {
                    let mut old: libc::sigaction = std::mem::zeroed();
                    if libc::sigaction(sig, std::ptr::null(), &mut old) != 0
                        || old.sa_sigaction != libc::SIG_DFL
                    {
                        continue;
                    }
                    let mut new: libc::sigaction = std::mem::zeroed();
                    new.sa_sigaction = remove_partial as extern "C" fn(libc::c_int) as usize;
                    libc::sigemptyset(&mut new.sa_mask);
                    libc::sigaction(sig, &new, std::ptr::null_mut());
                }
            }
        });
        use std::os::unix::ffi::OsStrExt;
        let Ok(c) = CString::new(path.as_os_str().as_bytes()) else {
            return Partial(std::ptr::null_mut());
        };
        // Leaked: a handler may still hold it after the guard is gone.
        let p = c.into_raw();
        match PARTIAL.compare_exchange(std::ptr::null_mut(), p, Ordering::SeqCst, Ordering::SeqCst)
        {
            Ok(_) => Partial(p),
            Err(_) => {
                // SAFETY: `p` came from `into_raw` and nothing else has it.
                drop(unsafe { CString::from_raw(p) });
                Partial(std::ptr::null_mut())
            }
        }
    }
}

impl Drop for Partial {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = PARTIAL.compare_exchange(
                self.0,
                std::ptr::null_mut(),
                Ordering::SeqCst,
                Ordering::SeqCst,
            );
        }
    }
}

/// Refuse to write the output over the file that is read: the output would
/// replace it.
pub fn check_output(input: &Path, output: &Path) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    if let (Ok(a), Ok(b)) = (std::fs::metadata(input), std::fs::metadata(output)) {
        if a.dev() == b.dev() && a.ino() == b.ino() {
            anyhow::bail!(
                "{} is the file being read; give another output",
                output.display()
            );
        }
    }
    Ok(())
}

/// Copy a way without the coordinates of its nodes.
fn copy_way(dst: &mut Batch, src: &Batch, row: u32, map: &mut Intern) {
    let r = row as usize;
    let mut meta = src.w_meta[r];
    meta.user = map.map(src, dst, meta.user);
    dst.push_way(src.w_id[r], meta);
    for i in src.w_tag[r].range() {
        let k = map.map(src, dst, src.wt_key[i]);
        let v = map.map(src, dst, src.wt_val[i]);
        dst.push_way_tag(k, v);
    }
    for &id in src.way_refs(row) {
        dst.push_way_ref(id, 0, 0);
    }
}

/// Copy a relation without the geometry of its members and its rings.
fn copy_rel(dst: &mut Batch, src: &Batch, row: u32, map: &mut Intern) {
    let r = row as usize;
    let mut meta = src.r_meta[r];
    meta.user = map.map(src, dst, meta.user);
    dst.push_rel(src.r_id[r], meta);
    for i in src.r_tag[r].range() {
        let k = map.map(src, dst, src.rt_key[i]);
        let v = map.map(src, dst, src.rt_val[i]);
        dst.push_rel_tag(k, v);
    }
    for m in src.r_mem[r].range() {
        let role = map.map(src, dst, src.m_role[m]);
        dst.push_member(src.m_type[m], src.m_ref[m], role);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::{Meta, MEMBER_NODE};

    #[test]
    fn the_output_may_not_be_the_input() {
        let dir = crate::util::TestDir::new(format!("mosaic-pbfout-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.mosaic");
        std::fs::write(&a, b"x").unwrap();
        std::fs::hard_link(&a, dir.join("b.osm.pbf")).unwrap();
        assert!(check_output(&a, &a).is_err());
        assert!(check_output(&a, &dir.join("./a.mosaic")).is_err());
        assert!(check_output(&a, &dir.join("b.osm.pbf")).is_err());
        assert!(check_output(&a, &dir.join("c.osm.pbf")).is_ok());
        assert!(check_output(&a, Path::new("-")).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    fn no_header() -> PbfHeader {
        PbfHeader {
            meta: true,
            bbox: None,
            repl_seq: 0,
            repl_ts: 0,
            repl_url: String::new(),
        }
    }

    /// Nodes in 40 buckets of 5000, then 70,000 ways in one bucket: more
    /// than `GROUP_ROWS` of each type. Every fifth node has the empty key.
    fn many() -> Batch {
        let mut b = Batch::new();
        let (name, x) = (b.strings.intern(b"name"), b.strings.intern(b"x"));
        let user = b.strings.intern(b"u");
        for i in 0..200_000i64 {
            let id = ((i / 5000) << 24) + (i % 5000) * 3 + 1;
            let meta = Meta {
                version: 1,
                ts: 1_700_000_000 + i as u32,
                cs: i as u32,
                uid: 7,
                user,
            };
            b.push_node(id, i as i32, -(i as i32), meta);
            match i % 5 {
                0 => b.push_node_tag(0, x),
                1 => {
                    b.push_node_tag(0, 0);
                    b.push_node_tag(name, x);
                }
                2 => b.push_node_tag(name, 0),
                _ => {}
            }
        }
        for id in 1..=70_000i64 {
            b.push_way(id, Meta::default());
            if id & 1 == 0 {
                b.push_way_tag(0, x);
            }
            b.push_way_ref(id, 0, 0);
        }
        b
    }

    /// The elements of a PBF in file order: type, ID, tags.
    type Read = Vec<(u8, i64, Vec<(String, String)>)>;

    fn read(path: &Path) -> Read {
        let own = |t: osmpbf::TagIter| -> Vec<(String, String)> {
            t.map(|(k, v)| (k.to_string(), v.to_string())).collect()
        };
        let mut out = Vec::new();
        osmpbf::ElementReader::from_path(path)
            .unwrap()
            .for_each(|e| match e {
                osmpbf::Element::DenseNode(n) => out.push((
                    0,
                    n.id(),
                    n.tags()
                        .map(|(k, v)| (k.to_string(), v.to_string()))
                        .collect(),
                )),
                osmpbf::Element::Way(w) => out.push((1, w.id(), own(w.tags()))),
                _ => panic!("only nodes and ways were added"),
            })
            .unwrap();
        out
    }

    /// Many groups in flight, a window that holds few of them, rows added
    /// from many threads in any order: the bytes are those of one thread,
    /// and they read back sorted, with each node's own tags.
    #[test]
    fn many_groups_are_written_in_order_whatever_the_threads() {
        use rayon::prelude::*;
        let dir = crate::util::TestDir::new(format!("mosaic-groups-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let b = many();
        // Rows in a scrambled order.
        let mut nodes: Vec<u32> = (0..b.n_id.len() as u32).collect();
        let mut ways: Vec<u32> = (0..b.w_id.len() as u32).collect();
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for v in [&mut nodes, &mut ways] {
            for i in (1..v.len()).rev() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                v.swap(i, (x % (i as u64 + 1)) as usize);
            }
        }
        let mut want: Read = Vec::new();
        let s = |sid: u32| String::from_utf8(b.strings.get(sid).to_vec()).unwrap();
        for r in 0..b.n_id.len() {
            let t = b.n_tag[r]
                .range()
                .map(|i| (s(b.nt_key[i]), s(b.nt_val[i])))
                .collect();
            want.push((0, b.n_id[r], t));
        }
        for r in 0..b.w_id.len() {
            let t = b.w_tag[r]
                .range()
                .map(|i| (s(b.wt_key[i]), s(b.wt_val[i])))
                .collect();
            want.push((1, b.w_id[r], t));
        }
        want.sort();
        for (name, rows, window) in [
            ("real", GROUP_ROWS, WRITE_WINDOW),
            ("small", 3000, 512 << 10),
            ("oversize", 3000, 16 << 10),
        ] {
            let mut first: Option<Vec<u8>> = None;
            for threads in [1, 3, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let out = dir.join(format!("{name}{threads}.osm.pbf"));
                let counts = pool.install(|| {
                    let sink = PbfSink::new(&dir, no_header())
                        .unwrap()
                        .limits(rows, window);
                    nodes
                        .par_chunks(777)
                        .for_each(|c| sink.add(&b, c, &[], &[]).unwrap());
                    ways.par_chunks(555)
                        .for_each(|c| sink.add(&b, &[], c, &[]).unwrap());
                    sink.finish(&out).unwrap()
                });
                assert_eq!(counts, [200_000, 70_000, 0]);
                let bytes = std::fs::read(&out).unwrap();
                match &first {
                    None => {
                        assert!(read(&out) == want, "{name}: not the elements added");
                        first = Some(bytes);
                    }
                    Some(f) => assert!(*f == bytes, "{name}: {threads} threads differ from 1"),
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// An empty key on a node is a tag of that node, not the end of its
    /// tags.
    #[test]
    fn an_empty_key_stays_on_its_node() {
        let dir = crate::util::TestDir::new(format!("mosaic-emptykey-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut b = Batch::new();
        let (a, name, x) = (
            b.strings.intern(b"a"),
            b.strings.intern(b"name"),
            b.strings.intern(b"x"),
        );
        b.push_node(1, 10, 10, Meta::default());
        b.push_node_tag(0, a);
        b.push_node(2, 20, 20, Meta::default());
        b.push_node(3, 30, 30, Meta::default());
        b.push_node_tag(0, 0);
        b.push_node_tag(name, x);
        let sink = PbfSink::new(&dir, no_header()).unwrap();
        sink.add(&b, &[0, 1, 2], &[], &[]).unwrap();
        let out = dir.join("ek.osm.pbf");
        sink.finish(&out).unwrap();
        let t = |v: &[(&str, &str)]| -> Vec<(String, String)> {
            v.iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect()
        };
        assert_eq!(
            read(&out),
            vec![
                (0, 1, t(&[("", "a")])),
                (0, 2, t(&[])),
                (0, 3, t(&[("", ""), ("name", "x")])),
            ]
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// An output that is a symbolic link is written to the file the link
    /// names; the link stays. Nothing is left beside the output.
    #[test]
    fn a_link_as_output_is_followed() {
        let dir = crate::util::TestDir::new(format!("mosaic-pbflink-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("real")).unwrap();
        let target = dir.join("real/target.osm.pbf");
        std::fs::write(&target, b"").unwrap();
        let link = dir.join("link.osm.pbf");
        std::os::unix::fs::symlink("real/target.osm.pbf", &link).unwrap();
        // A link to a link to a file that is not there yet.
        let dangling = dir.join("dangling.osm.pbf");
        std::os::unix::fs::symlink("link2.osm.pbf", &dangling).unwrap();
        std::os::unix::fs::symlink("real/new.osm.pbf", dir.join("link2.osm.pbf")).unwrap();
        let mut b = Batch::new();
        b.push_node(1, 10, 10, Meta::default());
        for out in [&link, &dangling] {
            let sink = PbfSink::new(&dir, no_header()).unwrap();
            sink.add(&b, &[0], &[], &[]).unwrap();
            sink.finish(out).unwrap();
            assert!(std::fs::symlink_metadata(out).unwrap().is_symlink());
            assert_eq!(read(out).len(), 1);
        }
        assert!(std::fs::metadata(&target).unwrap().len() > 0);
        assert!(std::fs::metadata(dir.join("real/new.osm.pbf"))
            .unwrap()
            .is_file());
        let mut names: Vec<String> = std::fs::read_dir(dir.join("real"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["new.osm.pbf", "target.osm.pbf"]);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// 8000 relations of 500 members whose IDs jump far apart take more
    /// than the 32 MiB a PrimitiveBlock may hold. They must be cut into
    /// several blocks that a reader accepts.
    #[test]
    fn large_relations_are_cut_into_blocks_a_reader_accepts() {
        let dir = crate::util::TestDir::new(format!("mosaic-pbfsink-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut b = Batch::new();
        let role = b.strings.intern(b"outer");
        for id in 1..=8000i64 {
            b.push_rel(id, Meta::default());
            for m in 0..500i64 {
                let r = if m & 1 == 0 { m + 1 } else { (1 << 61) + m };
                b.push_member(MEMBER_NODE, r, role);
            }
        }
        let rows: Vec<u32> = (0..8000).collect();
        let blocks = block_rows(&b, 2, &rows);
        assert!(blocks.len() > 1);
        let mut slots = Vec::new();
        for c in &blocks {
            assert!(primitive_block(&b, 2, c, false, &mut slots).len() <= 32 << 20);
        }

        let header = PbfHeader {
            meta: false,
            ..no_header()
        };
        let sink = PbfSink::new(&dir, header).unwrap();
        sink.add(&b, &[], &[], &rows).unwrap();
        let out = dir.join("rels.osm.pbf");
        assert_eq!(sink.finish(&out).unwrap(), [0, 0, 8000]);
        let mut n = 0;
        osmpbf::ElementReader::from_path(&out)
            .unwrap()
            .for_each(|e| {
                if let osmpbf::Element::Relation(r) = e {
                    assert_eq!(r.members().count(), 500);
                    n += 1;
                }
            })
            .unwrap();
        assert_eq!(n, 8000);
        std::fs::remove_dir_all(&dir).ok();
    }
}
