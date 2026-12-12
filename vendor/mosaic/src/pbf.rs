//! Reading the source PBF.
//!
//! The blobs are found and decompressed here, and the `osmpbf` crate parses
//! the blocks. A blob may be stored raw or compressed with zlib, lz4 or
//! zstd. Whatever is wrong with the file (a truncated blob, damaged data,
//! a compression this reader lacks) is an error that names the blob.
//!
//! `osmpbf` drops all metadata of dense nodes when any of the metadata
//! columns is absent, as in files osmium writes with `add_metadata=version`.
//! Those columns are read here instead (`DenseMeta`).

use anyhow::{bail, Context, Result};
use osmpbf::{BlobReader, DenseNodeInfo, PrimitiveBlock};
use rayon::prelude::*;
use std::cell::{Cell, RefCell};
use std::fs::File;
use std::io::Cursor;
use std::ops::{Deref, Range};
use std::os::unix::fs::FileExt;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::Once;

/// Largest blob header and blob, as the PBF format sets them.
const MAX_HEADER: u64 = 64 << 10;
const MAX_BLOB: u64 = 32 << 20;

pub struct PbfIndex {
    pub path: PathBuf,
    file: File,
    len: u64,
    /// Offsets of the data blobs, in file order.
    pub blobs: Vec<u64>,
    /// First blob that holds ways or relations; first that holds relations.
    pub first_way: usize,
    pub first_rel: usize,
    /// Ends of the node and way ranges.
    node_end: usize,
    way_end: usize,
    pub repl_seq: i64,
    pub repl_ts: i64,
    /// Replication base URL from the header, empty if absent.
    pub repl_url: String,
}

/// A decoded data block, with its decompressed bytes for what `osmpbf`
/// does not read.
pub struct Block {
    block: PrimitiveBlock,
    buf: Vec<u8>,
    raw: Range<usize>,
}

impl Deref for Block {
    type Target = PrimitiveBlock;
    fn deref(&self) -> &PrimitiveBlock {
        &self.block
    }
}

// ---- protobuf --------------------------------------------------------------

/// A field of a protobuf message.
enum Val<'a> {
    Int(u64),
    Bytes(&'a [u8]),
    Fixed,
}

/// The fields of a protobuf message, in order.
struct Fields<'a> {
    rd: crate::varint::Rd<'a>,
}

impl<'a> Fields<'a> {
    fn new(b: &'a [u8]) -> Self {
        Fields {
            rd: crate::varint::Rd::new(b),
        }
    }

    fn next(&mut self) -> Result<Option<(u64, Val<'a>)>> {
        if self.rd.remaining() == 0 {
            return Ok(None);
        }
        let key = self.rd.get_u();
        let v = match key & 7 {
            0 => Val::Int(self.rd.get_u()),
            1 => {
                self.rd.take(8);
                Val::Fixed
            }
            2 => {
                let n = self.rd.get_u();
                if n > self.rd.remaining() as u64 {
                    bail!("a field runs past the end of its message");
                }
                Val::Bytes(self.rd.take(n as usize))
            }
            5 => {
                self.rd.take(4);
                Val::Fixed
            }
            w => bail!("field wire type {w} is not valid here"),
        };
        if self.rd.err {
            bail!("a message ends inside a field");
        }
        Ok(Some((key >> 3, v)))
    }
}

/// Append the values of a repeated integer field, packed or not.
fn ints(v: Val, out: &mut Vec<u64>) -> Result<()> {
    match v {
        Val::Int(x) => out.push(x),
        Val::Bytes(b) => {
            let mut rd = crate::varint::Rd::new(b);
            while rd.remaining() > 0 {
                out.push(rd.get_u());
            }
            if rd.err {
                bail!("a packed field ends inside a value");
            }
        }
        Val::Fixed => bail!("an integer field has a fixed-size wire type"),
    }
    Ok(())
}

fn put_varint(buf: &mut Vec<u8>, v: u64) {
    crate::varint::put_u(buf, v)
}

// ---- blobs -----------------------------------------------------------------

/// The type of a blob and where its body is.
struct BlobAt {
    kind: String,
    body: u64,
    len: u64,
}

/// Read the header of the blob at `off`. `end` is the length of the file.
fn blob_header(file: &File, off: u64, end: u64, first: bool) -> Result<BlobAt> {
    let mut b = [0u8; 4];
    if off + 4 > end {
        bail!(
            "truncated: {} bytes after the last blob, too few for a blob header",
            end - off
        );
    }
    file.read_exact_at(&mut b, off)
        .context("read blob header")?;
    let n = u32::from_be_bytes(b) as u64;
    if n == 0 || n > MAX_HEADER {
        if first {
            bail!("not a PBF file: it does not start with a blob header");
        }
        bail!("damaged: a blob header of {n} bytes");
    }
    if off + 4 + n > end {
        bail!(
            "truncated: the blob header needs {n} bytes, the file ends {} bytes later",
            end - off - 4
        );
    }
    let mut h = vec![0u8; n as usize];
    file.read_exact_at(&mut h, off + 4)
        .context("read blob header")?;
    let (mut kind, mut len) = (None, None);
    let mut f = Fields::new(&h);
    let parsed = (|| -> Result<()> {
        while let Some((no, v)) = f.next()? {
            match (no, v) {
                (1, Val::Bytes(s)) => kind = Some(String::from_utf8_lossy(s).into_owned()),
                (3, Val::Int(x)) => len = Some(x),
                _ => {}
            }
        }
        Ok(())
    })();
    let (Ok(()), Some(kind), Some(len)) = (parsed, kind, len) else {
        if first {
            bail!("not a PBF file: it does not start with a blob header");
        }
        bail!("damaged: the blob header does not parse");
    };
    if first && kind != "OSMHeader" {
        bail!("not a PBF file: the first blob is {kind:?}, not OSMHeader");
    }
    if len > MAX_BLOB {
        bail!("damaged: a blob of {len} bytes; the PBF format allows {MAX_BLOB}");
    }
    let body = off + 4 + n;
    if body + len > end {
        bail!(
            "truncated: the blob needs {len} bytes, the file ends {} bytes later",
            end - body
        );
    }
    Ok(BlobAt { kind, body, len })
}

/// Decompress the blob at `at` into a buffer that frames it as a raw blob
/// of type `kind`, so that `osmpbf` can parse it. Returns the buffer and
/// where the decompressed bytes are in it.
fn decompress(file: &File, at: &BlobAt) -> Result<(Vec<u8>, Range<usize>)> {
    let mut blob = vec![0u8; at.len as usize];
    file.read_exact_at(&mut blob, at.body)
        .context("read blob")?;
    let (mut data, mut size, mut method) = (None, None, "");
    let mut f = Fields::new(&blob);
    while let Some((no, v)) = f.next().context("damaged blob")? {
        match (no, v) {
            (1, Val::Bytes(b)) => (data, method) = (Some(b), "raw"),
            (2, Val::Int(x)) => size = Some(x),
            (3, Val::Bytes(b)) => (data, method) = (Some(b), "zlib"),
            (4, Val::Bytes(b)) => (data, method) = (Some(b), "lzma"),
            (5, Val::Bytes(b)) => (data, method) = (Some(b), "bzip2"),
            (6, Val::Bytes(b)) => (data, method) = (Some(b), "lz4"),
            (7, Val::Bytes(b)) => (data, method) = (Some(b), "zstd"),
            _ => {}
        }
    }
    let Some(data) = data else {
        bail!("damaged: the blob has no data");
    };
    let size = match (method, size) {
        ("raw", _) => data.len() as u64,
        (_, Some(s)) => s,
        _ => bail!("damaged: a {method} blob without its raw size"),
    };
    if size >= MAX_BLOB - 64 {
        bail!("damaged: a blob of {size} bytes; the PBF format allows {MAX_BLOB}");
    }
    // Blob header, then a blob of one field, the raw bytes.
    let mut blob_head = vec![0x0a];
    put_varint(&mut blob_head, size);
    let mut head = vec![0x0a];
    put_varint(&mut head, at.kind.len() as u64);
    head.extend_from_slice(at.kind.as_bytes());
    head.push(0x18);
    put_varint(&mut head, blob_head.len() as u64 + size);
    let mut buf = Vec::with_capacity(4 + head.len() + blob_head.len() + size as usize);
    buf.extend_from_slice(&(head.len() as u32).to_be_bytes());
    buf.extend_from_slice(&head);
    buf.extend_from_slice(&blob_head);
    let start = buf.len();
    buf.resize(start + size as usize, 0);
    let out = &mut buf[start..];
    let got = match method {
        "raw" => {
            out.copy_from_slice(data);
            out.len()
        }
        "zlib" => {
            let mut d = flate2::Decompress::new(true);
            match d.decompress(data, out, flate2::FlushDecompress::Finish) {
                Ok(flate2::Status::StreamEnd) => d.total_out() as usize,
                Ok(_) => bail!("damaged: the zlib data does not end where its raw size says"),
                Err(e) => bail!("damaged: zlib data: {e}"),
            }
        }
        "lz4" => lz4_flex::block::decompress_into(data, out)
            .map_err(|e| anyhow::anyhow!("damaged: lz4 data: {e}"))?,
        "zstd" => zstd::bulk::decompress_to_buffer(data, out)
            .map_err(|e| anyhow::anyhow!("damaged: zstd data: {e}"))?,
        _ => bail!(
            "the blob is compressed with {method}, which this reader does not support; \
                    recompress the file with osmium cat -f pbf,pbf_compression=zlib"
        ),
    };
    if got as u64 != size {
        bail!("damaged: the blob holds {got} bytes, its raw size says {size}");
    }
    Ok((buf, start..start + size as usize))
}

thread_local! {
    /// Guarded calls under way on this thread, and the message of the last
    /// panic one of them caught, with whether it was in the PBF reader.
    static GUARDS: Cell<u32> = const { Cell::new(0) };
    static CAUGHT: RefCell<(String, bool)> = const { RefCell::new((String::new(), false)) };
}

/// Whether a panic at `file` is in the PBF reader: in `osmpbf` or the
/// protobuf code it parses with.
fn in_reader(file: &str) -> bool {
    Path::new(file).components().any(|c| {
        let c = c.as_os_str().to_string_lossy();
        c.starts_with("osmpbf-") || c.starts_with("protobuf-")
    })
}

/// Run `f`, turning a panic into an error. `osmpbf` panics on some damaged
/// blocks (a member type out of range, for one); such a panic is kept off
/// the terminal and reported as damage. A panic elsewhere is a bug of this
/// program, not damage, and is reported as such.
fn guarded<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if GUARDS.with(|g| g.get()) > 0 {
                let reader = info.location().is_some_and(|l| in_reader(l.file()));
                CAUGHT.with(|c| *c.borrow_mut() = (info.to_string(), reader));
            } else {
                prev(info)
            }
        }));
    });
    GUARDS.with(|g| g.set(g.get() + 1));
    let r = std::panic::catch_unwind(AssertUnwindSafe(f));
    GUARDS.with(|g| g.set(g.get() - 1));
    match r {
        Ok(r) => r,
        Err(_) => {
            let (msg, reader) = CAUGHT.with(|c| std::mem::take(&mut *c.borrow_mut()));
            if reader {
                bail!("damaged: the PBF reader failed on this block ({msg})")
            }
            bail!("internal error, a bug in mosaic and not a fault of the input ({msg})")
        }
    }
}

/// A blob decompressed and handed to `osmpbf` as a raw blob.
fn parse(buf: &[u8]) -> Result<osmpbf::Blob> {
    let mut r = BlobReader::new(Cursor::new(buf));
    r.next().context("no blob")?.context("damaged")
}

impl PbfIndex {
    /// Walk the blob headers and find where ways and relations start. The
    /// input must be sorted by type, then ID; the passes over it check that
    /// it is (`Order`).
    pub fn open(path: &Path) -> Result<PbfIndex> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let end = file.metadata().context("file size")?.len();
        if end == 0 {
            bail!(
                "{} is empty: not a PBF file (no OSMHeader blob)",
                path.display()
            );
        }
        let mut blobs = Vec::new();
        let mut header = None;
        let mut off = 0u64;
        while off < end {
            let at = blob_header(&file, off, end, off == 0)
                .with_context(|| format!("{}: blob at byte {off}", path.display()))?;
            match at.kind.as_str() {
                "OSMData" => blobs.push(off),
                "OSMHeader" if header.is_none() => header = Some(off),
                _ => {}
            }
            off = at.body + at.len;
        }
        let mut idx = PbfIndex {
            path: path.to_path_buf(),
            file,
            len: end,
            blobs,
            first_way: 0,
            first_rel: 0,
            node_end: 0,
            way_end: 0,
            repl_seq: 0,
            repl_ts: 0,
            repl_url: String::new(),
        };
        if let Some(off) = header {
            let h = idx
                .header(off)
                .with_context(|| format!("{}: header blob at byte {off}", path.display()))?;
            for f in h.required_features() {
                match f.as_str() {
                    "OsmSchema-V0.6" | "DenseNodes" => {}
                    "HistoricalInformation" => bail!(
                        "{} is a history file (several versions per element); \
                         Mosaic holds one version of each element",
                        path.display()
                    ),
                    _ => bail!(
                        "{} requires the PBF feature {f:?}, which is not supported",
                        path.display()
                    ),
                }
            }
            idx.repl_seq = h.osmosis_replication_sequence_number().unwrap_or(0);
            idx.repl_ts = h.osmosis_replication_timestamp().unwrap_or(0);
            idx.repl_url = h.osmosis_replication_base_url().unwrap_or("").to_string();
        }
        // The highest element type of the first blob from a given one on
        // that holds elements never goes down in a sorted file. A blob
        // without elements (a block of no groups, or of changesets only)
        // has no type of its own and takes that of the blob after it.
        let mut tops = Tops(vec![UNKNOWN; idx.blobs.len()]);
        let search = |tops: &mut Tops, level: u8| -> Result<usize> {
            let (mut lo, mut hi) = (0usize, idx.blobs.len());
            while lo < hi {
                let mid = (lo + hi) / 2;
                if tops.next_full(&idx, mid)?.1 < level {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            Ok(lo)
        };
        let first_way = search(&mut tops, 1)?;
        // In a file that is not sorted the two searches may disagree; the
        // ranges must still cover every blob, so that the order check sees
        // every pair of neighbours.
        let first_rel = search(&mut tops, 2)?.max(first_way);
        // A range ends with the first blob after it that holds elements,
        // past any empty ones, so that the order check sees that blob
        // follow the range's last elements.
        let n = idx.blobs.len();
        idx.node_end = (tops.next_full(&idx, first_way)?.0 + 1).min(n);
        idx.way_end = (tops.next_full(&idx, first_rel)?.0 + 1).min(n);
        idx.first_way = first_way;
        idx.first_rel = first_rel;
        Ok(idx)
    }

    fn header(&self, off: u64) -> Result<osmpbf::HeaderBlock> {
        let at = blob_header(&self.file, off, self.len, false)?;
        let (buf, _) = decompress(&self.file, &at)?;
        parse(&buf)?
            .to_headerblock()
            .context("damaged header block")
    }

    /// The data block of the blob at `off`.
    pub fn block(&self, off: u64) -> Result<Block> {
        let at = (|| -> Result<Block> {
            let at = blob_header(&self.file, off, self.len, false)?;
            let (buf, raw) = decompress(&self.file, &at)?;
            let block =
                guarded(|| Ok(parse(&buf)?.to_primitiveblock()?)).context("damaged block")?;
            Ok(Block { block, buf, raw })
        })();
        at.with_context(|| format!("{}: blob at byte {off}", self.path.display()))
    }

    /// Blobs that can hold nodes, ways, relations. Neighbouring ranges
    /// overlap by one blob that holds elements, in case it mixes two types.
    pub fn node_range(&self) -> Range<usize> {
        0..self.node_end
    }
    pub fn way_range(&self) -> Range<usize> {
        self.first_way..self.way_end
    }
    pub fn rel_range(&self) -> Range<usize> {
        self.first_rel..self.blobs.len()
    }

    /// An index of the given data blobs, without a header and without the
    /// search for the type ranges: every range holds every blob. For tests
    /// that read the blocks of a file whose header is damaged.
    #[cfg(test)]
    pub fn of_blobs(path: &Path, blobs: Vec<u64>) -> Result<PbfIndex> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let len = file.metadata().context("file size")?.len();
        let n = blobs.len();
        Ok(PbfIndex {
            path: path.to_path_buf(),
            file,
            len,
            blobs,
            first_way: 0,
            first_rel: 0,
            node_end: n,
            way_end: n,
            repl_seq: 0,
            repl_ts: 0,
            repl_url: String::new(),
        })
    }

    /// Run `work` on every block of `range` in parallel and hand the results
    /// to `consume` in file order.
    pub fn ordered<T: Send>(
        &self,
        range: Range<usize>,
        work: impl Fn(&Block) -> Result<T> + Sync,
        mut consume: impl FnMut(T) -> Result<()>,
    ) -> Result<()> {
        // A block is a millisecond or two of work. Enough of them under way
        // that no thread runs dry, and enough results allowed to wait that
        // one slow block does not stop the rest.
        let threads = rayon::current_num_threads() as u64;
        let window = crate::util::Window {
            active: threads * 4,
            waiting: threads * 16,
        };
        crate::util::in_order(
            &self.blobs[range],
            window,
            |_| 1,
            |&off| self.work(off, &work),
            |r| consume(r?),
        )
    }

    /// Run `work` on every block of `range` in parallel, order not kept.
    pub fn unordered<T: Send>(
        &self,
        range: Range<usize>,
        work: impl Fn(&Block) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        self.blobs[range]
            .par_iter()
            .map(|&off| self.work(off, &work))
            .collect()
    }

    fn work<T>(&self, off: u64, work: &impl Fn(&Block) -> Result<T>) -> Result<T> {
        let b = self.block(off)?;
        guarded(|| work(&b)).with_context(|| format!("{}: blob at byte {off}", self.path.display()))
    }
}

/// A blob not read yet, and one without elements, in `Tops`.
const UNKNOWN: u8 = u8::MAX;
const EMPTY: u8 = 3;

/// The highest element type of each blob (0 node, 1 way, 2 relation, or
/// `EMPTY`), read when first asked for.
struct Tops(Vec<u8>);

impl Tops {
    /// The first blob from `i` on that holds elements, and its highest
    /// element type; the number of blobs and `EMPTY` if there is none.
    fn next_full(&mut self, idx: &PbfIndex, i: usize) -> Result<(usize, u8)> {
        for j in i..self.0.len() {
            if self.0[j] == UNKNOWN {
                let b = idx.block(idx.blobs[j])?;
                self.0[j] = match kinds(&b) {
                    (_, _, true) => 2,
                    (_, true, _) => 1,
                    (true, _, _) => 0,
                    _ => EMPTY,
                };
            }
            if self.0[j] != EMPTY {
                return Ok((j, self.0[j]));
            }
        }
        Ok((self.0.len(), EMPTY))
    }
}

fn kinds(b: &PrimitiveBlock) -> (bool, bool, bool) {
    let (mut n, mut w, mut r) = (false, false, false);
    for g in b.groups() {
        n |= g.dense_nodes().next().is_some() || g.nodes().next().is_some();
        w |= g.ways().next().is_some();
        r |= g.relations().next().is_some();
    }
    (n, w, r)
}

// ---- order -----------------------------------------------------------------

/// Type (0 node, 1 way, 2 relation) and ID of an element: the order of a
/// sorted file.
pub type Key = (u8, i64);

pub fn type_name(ty: u8) -> &'static str {
    ["node", "way", "relation"]
        .get(ty as usize)
        .copied()
        .unwrap_or("element")
}

/// Why an ID cannot be stored, if it cannot.
pub fn id_problem(id: i64) -> Option<&'static str> {
    if id < 0 {
        Some("negative IDs (as in files from editors such as JOSM) are not supported")
    } else if id > crate::store::MAX_ID {
        Some("IDs of 2^62 and above are not supported")
    } else {
        None
    }
}

fn follows(a: Key, b: Key) -> Result<()> {
    if b > a {
        return Ok(());
    }
    if a == b {
        bail!(
            "the input holds {} {} twice (a history file, or files put together without osmium merge?); \
             Mosaic holds one version of each element",
            type_name(a.0),
            a.1
        );
    }
    bail!(
        "the input is not sorted by type and ID: {} {} comes after {} {}; sort it first (osmium sort)",
        type_name(b.0),
        b.1,
        type_name(a.0),
        a.1
    )
}

/// The first and last element of a block, checked to ascend within it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Span {
    first: Option<Key>,
    last: Key,
}

impl Span {
    /// Note the next element of the block.
    #[inline]
    pub fn see(&mut self, ty: u8, id: i64) -> Result<()> {
        if let Some(why) = id_problem(id) {
            bail!("{} {id}: {why}", type_name(ty));
        }
        let k = (ty, id);
        match self.first {
            None => self.first = Some(k),
            Some(_) => follows(self.last, k)?,
        }
        self.last = k;
        Ok(())
    }

    /// Note the elements of a group that a pass does not read, by ID.
    pub fn see_others(&mut self, g: &osmpbf::PrimitiveGroup, skip: u8) -> Result<()> {
        if skip != 0 {
            for n in g.dense_nodes() {
                self.see(0, n.id())?;
            }
            for n in g.nodes() {
                self.see(0, n.id())?;
            }
        }
        if skip != 1 {
            for w in g.ways() {
                self.see(1, w.id())?;
            }
        }
        if skip != 2 {
            for r in g.relations() {
                self.see(2, r.id())?;
            }
        }
        Ok(())
    }
}

/// Checks that the blocks of a pass follow each other in order. The ranges
/// of the passes overlap by one blob, so the three passes together check
/// every element against the one before it.
#[derive(Default)]
pub struct Order {
    last: Option<Key>,
}

impl Order {
    pub fn next(&mut self, s: &Span) -> Result<()> {
        if let Some(f) = s.first {
            if let Some(l) = self.last {
                follows(l, f)?;
            }
            self.last = Some(s.last);
        }
        Ok(())
    }
}

// ---- strings ---------------------------------------------------------------

/// String `i` of a block's string table. An index outside the table, or a
/// string that is not UTF-8, is damage.
pub fn string<K: TryInto<usize> + Copy + std::fmt::Display>(st: &[Vec<u8>], i: K) -> Result<&str> {
    let Some(s) = i.try_into().ok().and_then(|k| st.get(k)) else {
        bail!(
            "damaged: string {i} is outside the string table of {} strings",
            st.len()
        );
    };
    std::str::from_utf8(s)
        .map_err(|_| anyhow::anyhow!("damaged: string {i} of the string table is not UTF-8"))
}

/// The tags of an element, from the string table indexes `raw` gives.
/// `osmpbf`'s own tag iterators stop at the first index outside the table
/// or string that is not UTF-8, and so drop that tag and every tag after
/// it without a word. Here either is an error, as are more keys than
/// values.
pub struct Tags<'a, I> {
    st: &'a [Vec<u8>],
    raw: I,
    /// Keys not read yet.
    left: usize,
}

pub fn tags<'a, I, K>(st: &'a [Vec<u8>], raw: I) -> Tags<'a, I>
where
    I: ExactSizeIterator<Item = (K, K)>,
{
    Tags {
        st,
        left: raw.len(),
        raw,
    }
}

impl<'a, I, K> Iterator for Tags<'a, I>
where
    I: Iterator<Item = (K, K)>,
    K: TryInto<usize> + Copy + std::fmt::Display,
{
    type Item = Result<(&'a str, &'a str)>;

    fn next(&mut self) -> Option<Self::Item> {
        let Some((k, v)) = self.raw.next() else {
            if self.left == 0 {
                return None;
            }
            self.left = 0;
            return Some(Err(anyhow::anyhow!(
                "damaged: an element has more tag keys than values"
            )));
        };
        self.left = self.left.saturating_sub(1);
        Some(string(self.st, k).and_then(|k| Ok((k, string(self.st, v)?))))
    }
}

// ---- metadata --------------------------------------------------------------

/// The metadata of an element; zero where the file has none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Info<'a> {
    pub version: i32,
    /// Milliseconds since 1970.
    pub milli: i64,
    pub changeset: i64,
    pub uid: i32,
    pub user: &'a str,
    pub visible: bool,
}

impl<'a> Info<'a> {
    /// Metadata of a node, way or relation.
    pub fn of(i: &osmpbf::Info<'a>) -> Result<Info<'a>> {
        Ok(Info {
            version: i.version().unwrap_or(0),
            milli: i.milli_timestamp().unwrap_or(0),
            changeset: i.changeset().unwrap_or(0),
            uid: i.uid().unwrap_or(0),
            user: match i.user() {
                Some(u) => u.context("user name")?,
                None => "",
            },
            visible: i.visible(),
        })
    }

    fn of_dense(i: &DenseNodeInfo<'a>) -> Result<Info<'a>> {
        Ok(Info {
            version: i.version(),
            milli: i.milli_timestamp(),
            changeset: i.changeset(),
            uid: i.uid(),
            user: i.user().context("user name")?,
            visible: i.visible(),
        })
    }

    /// Whether the element has any metadata.
    pub fn any(&self) -> bool {
        self.version != 0
            || self.milli != 0
            || self.changeset != 0
            || self.uid != 0
            || !self.user.is_empty()
    }
}

/// The metadata columns of one group's dense nodes, as stored: absent
/// columns are empty, the others decoded from their deltas.
#[derive(Default)]
struct DenseCols {
    n: usize,
    version: Vec<u64>,
    milli: Vec<i64>,
    changeset: Vec<i64>,
    uid: Vec<i64>,
    user: Vec<i64>,
    visible: Vec<u64>,
}

/// Metadata of the dense nodes of group `group` of a block. `osmpbf` gives
/// it when every column is present; the columns are read here otherwise.
pub struct DenseMeta<'a> {
    block: &'a Block,
    group: usize,
    cols: Option<DenseCols>,
}

impl<'a> DenseMeta<'a> {
    pub fn new(block: &'a Block, group: usize) -> Self {
        DenseMeta {
            block,
            group,
            cols: None,
        }
    }

    /// Metadata of the `k`th dense node of the group, given what `osmpbf`
    /// reports for it.
    pub fn get<'b>(&mut self, k: usize, info: Option<&DenseNodeInfo<'b>>) -> Result<Info<'b>>
    where
        'a: 'b,
    {
        if let Some(i) = info {
            return Info::of_dense(i);
        }
        if self.cols.is_none() {
            self.cols = Some(self.read_cols()?);
        }
        let Some(c) = &self.cols else {
            bail!("dense node metadata");
        };
        let col = |v: &[i64]| v.get(k).copied().unwrap_or(0);
        let sid = col(&c.user);
        let user = if c.user.is_empty() {
            ""
        } else {
            let s = self
                .block
                .raw_stringtable()
                .get(usize::try_from(sid).unwrap_or(usize::MAX))
                .context("damaged: a user name outside the string table")?;
            std::str::from_utf8(s).context("user name")?
        };
        Ok(Info {
            version: c.version.get(k).copied().unwrap_or(0) as i32,
            milli: col(&c.milli),
            changeset: col(&c.changeset),
            uid: col(&c.uid) as i32,
            user,
            visible: c.visible.get(k).is_none_or(|&v| v != 0),
        })
    }

    fn read_cols(&self) -> Result<DenseCols> {
        let raw = &self.block.buf[self.block.raw.clone()];
        let mut granularity = 1000i64;
        let mut c = DenseCols::default();
        let mut group = 0usize;
        let mut f = Fields::new(raw);
        let mut ids = Vec::new();
        let mut cols: [Vec<u64>; 6] = Default::default();
        while let Some((no, v)) = f.next()? {
            match (no, v) {
                (18, Val::Int(x)) => granularity = x as i64,
                (2, Val::Bytes(g)) => {
                    if group == self.group {
                        let mut gf = Fields::new(g);
                        while let Some((no, v)) = gf.next()? {
                            let (2, Val::Bytes(d)) = (no, v) else {
                                continue;
                            };
                            let mut df = Fields::new(d);
                            while let Some((no, v)) = df.next()? {
                                match (no, v) {
                                    (1, v) => ints(v, &mut ids)?,
                                    (5, Val::Bytes(info)) => {
                                        let mut inf = Fields::new(info);
                                        while let Some((no, v)) = inf.next()? {
                                            if (1..=6).contains(&no) {
                                                ints(v, &mut cols[no as usize - 1])?;
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    group += 1;
                }
                _ => {}
            }
        }
        c.n = ids.len();
        for (i, col) in cols.iter().enumerate() {
            if !col.is_empty() && col.len() != c.n {
                bail!(
                    "damaged: a dense node metadata column of {} values for {} nodes",
                    col.len(),
                    c.n
                );
            }
            if i == 0 || i == 5 {
                continue;
            }
            // Deltas of zigzag values.
            let mut acc = 0i64;
            let out: Vec<i64> = col
                .iter()
                .map(|&z| {
                    acc = acc.wrapping_add(crate::varint::unzigzag(z));
                    acc
                })
                .collect();
            match i {
                1 => {
                    c.milli = out
                        .into_iter()
                        .map(|t| t.wrapping_mul(granularity))
                        .collect()
                }
                2 => c.changeset = out,
                3 => c.uid = out,
                _ => c.user = out,
            }
        }
        let [version, _, _, _, _, visible] = cols;
        c.version = version;
        c.visible = visible;
        Ok(c)
    }
}

/// Small PBF files written by hand, for tests.
#[cfg(test)]
pub mod testpbf {
    use crate::varint::{put_u, zigzag};
    use std::path::{Path, PathBuf};

    pub fn field(no: u64, b: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        put_u(&mut v, no << 3 | 2);
        put_u(&mut v, b.len() as u64);
        v.extend_from_slice(b);
        v
    }

    pub fn packed(no: u64, vals: impl IntoIterator<Item = u64>) -> Vec<u8> {
        let mut b = Vec::new();
        for v in vals {
            put_u(&mut b, v);
        }
        field(no, &b)
    }

    pub fn int(no: u64, v: u64) -> Vec<u8> {
        let mut b = Vec::new();
        put_u(&mut b, no << 3);
        put_u(&mut b, v);
        b
    }

    /// Zigzag deltas of a column.
    fn deltas(v: &[i64]) -> Vec<u64> {
        let mut last = 0i64;
        v.iter()
            .map(|&x| {
                let d = zigzag(x.wrapping_sub(last));
                last = x;
                d
            })
            .collect()
    }

    /// A block of one group. Its string table is "", "u", "k", "v".
    fn block(group: Vec<u8>) -> Vec<u8> {
        let mut st = field(1, b"");
        for s in [&b"u"[..], b"k", b"v"] {
            st.extend(field(1, s));
        }
        let mut b = field(1, &st);
        b.extend(field(2, &group));
        b
    }

    /// Dense nodes (id, lon, lat), coordinates in 10⁻⁷ degrees. `info`
    /// holds the metadata columns to write, by field number of DenseInfo
    /// (1 version, 2 timestamp in seconds, 3 changeset, 4 uid, 5 user
    /// string, 6 visible), with plain values.
    pub fn dense(nodes: &[(i64, i32, i32)], info: &[(u64, Vec<i64>)]) -> Vec<u8> {
        let col = |f: fn(&(i64, i32, i32)) -> i64| nodes.iter().map(f).collect::<Vec<i64>>();
        let mut d = packed(1, deltas(&col(|n| n.0)));
        if !info.is_empty() {
            let mut inf = Vec::new();
            for (no, vals) in info {
                inf.extend(match no {
                    1 | 6 => packed(*no, vals.iter().map(|&v| v as u64)),
                    _ => packed(*no, deltas(vals)),
                });
            }
            d.extend(field(5, &inf));
        }
        d.extend(packed(8, deltas(&col(|n| n.2 as i64))));
        d.extend(packed(9, deltas(&col(|n| n.1 as i64))));
        block(field(2, &d))
    }

    /// Ways (id, node refs) with tag k=v.
    pub fn ways(ways: &[(i64, Vec<i64>)]) -> Vec<u8> {
        let mut g = Vec::new();
        for (id, refs) in ways {
            let mut w = int(1, *id as u64);
            w.extend(packed(2, [2]));
            w.extend(packed(3, [3]));
            w.extend(packed(8, deltas(refs)));
            g.extend(field(3, &w));
        }
        block(g)
    }

    /// Relations (id, members as (type, id)) with tag k=v.
    pub fn relations(rels: &[(i64, Vec<(u8, i64)>)]) -> Vec<u8> {
        let mut g = Vec::new();
        for (id, members) in rels {
            let mut r = int(1, *id as u64);
            r.extend(packed(2, [2]));
            r.extend(packed(3, [3]));
            r.extend(packed(8, members.iter().map(|_| 0)));
            r.extend(packed(
                9,
                deltas(&members.iter().map(|m| m.1).collect::<Vec<_>>()),
            ));
            r.extend(packed(10, members.iter().map(|m| m.0 as u64)));
            g.extend(field(4, &r));
        }
        block(g)
    }

    /// A block of one group over the given string table.
    pub fn block_of(strings: &[&[u8]], group: Vec<u8>) -> Vec<u8> {
        let st: Vec<u8> = strings.iter().flat_map(|s| field(1, s)).collect();
        let mut b = field(1, &st);
        b.extend(field(2, &group));
        b
    }

    /// A block without elements: a string table and nothing else.
    pub fn empty_block() -> Vec<u8> {
        field(1, &field(1, b""))
    }

    /// A block of one group that holds a changeset and no elements.
    pub fn changeset_block() -> Vec<u8> {
        let mut b = empty_block();
        b.extend(field(2, &field(5, &int(1, 1))));
        b
    }

    /// The group of one way of node 1 with the given tags, as string table
    /// indexes.
    pub fn tagged_way(id: i64, keys: &[u64], vals: &[u64]) -> Vec<u8> {
        let mut w = int(1, id as u64);
        w.extend(packed(2, keys.iter().copied()));
        w.extend(packed(3, vals.iter().copied()));
        w.extend(packed(8, [zigzag(1)]));
        field(3, &w)
    }

    /// The group of one relation with node 1 as member and the given tags.
    pub fn tagged_relation(id: i64, keys: &[u64], vals: &[u64]) -> Vec<u8> {
        let mut r = int(1, id as u64);
        r.extend(packed(2, keys.iter().copied()));
        r.extend(packed(3, vals.iter().copied()));
        r.extend(packed(8, [0]));
        r.extend(packed(9, [zigzag(1)]));
        r.extend(packed(10, [0]));
        field(4, &r)
    }

    /// The group of one dense node 1 with the given `keys_vals`, the index
    /// list that ends the node's tags with 0.
    pub fn tagged_dense(keys_vals: &[i64]) -> Vec<u8> {
        let mut d = packed(1, [zigzag(1)]);
        d.extend(packed(8, [zigzag(20)]));
        d.extend(packed(9, [zigzag(10)]));
        d.extend(packed(10, keys_vals.iter().map(|&v| v as u64)));
        field(2, &d)
    }

    pub fn header() -> Vec<u8> {
        let mut h = field(4, b"OsmSchema-V0.6");
        h.extend(field(4, b"DenseNodes"));
        h
    }

    pub fn raw(b: &[u8]) -> Vec<u8> {
        field(1, b)
    }

    pub fn zstd(b: &[u8]) -> Vec<u8> {
        let mut v = int(2, b.len() as u64);
        v.extend(field(7, &zstd::bulk::compress(b, 3).unwrap()));
        v
    }

    pub fn lz4(b: &[u8]) -> Vec<u8> {
        let mut v = int(2, b.len() as u64);
        v.extend(field(6, &lz4_flex::block::compress(b)));
        v
    }

    /// A PBF of the given blobs, each (type, blob message).
    pub fn file(blobs: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        for (kind, blob) in blobs {
            let mut head = field(1, kind.as_bytes());
            head.extend(int(3, blob.len() as u64));
            out.extend_from_slice(&(head.len() as u32).to_be_bytes());
            out.extend_from_slice(&head);
            out.extend_from_slice(blob);
        }
        out
    }

    /// A PBF of a header and the given blocks, stored raw.
    pub fn plain(blocks: &[Vec<u8>]) -> Vec<u8> {
        let mut blobs = vec![("OSMHeader", raw(&header()))];
        blobs.extend(blocks.iter().map(|b| ("OSMData", raw(b))));
        file(&blobs)
    }

    pub fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }
}

#[cfg(test)]
mod tests {
    use super::testpbf::*;
    use super::*;

    fn dir_name(test: &str) -> String {
        format!("mosaic-pbf-{test}-{}", std::process::id())
    }

    fn dir(test: &str) -> PathBuf {
        std::env::temp_dir().join(dir_name(test))
    }

    /// Every dense node of a file: ID, metadata, user name.
    fn nodes(path: &Path) -> Vec<(i64, Info<'static>, String)> {
        let idx = PbfIndex::open(path).unwrap();
        let mut out = Vec::new();
        for &off in &idx.blobs {
            let b = idx.block(off).unwrap();
            for (gi, g) in b.groups().enumerate() {
                let mut m = DenseMeta::new(&b, gi);
                for (k, n) in g.dense_nodes().enumerate() {
                    let i = m.get(k, n.info()).unwrap();
                    let user = i.user.to_string();
                    out.push((n.id(), Info { user: "", ..i }, user));
                }
            }
        }
        out
    }

    fn three(info: &[(u64, Vec<i64>)]) -> Vec<u8> {
        dense(&[(1, 10, 20), (2, 11, 21), (3, 12, 22)], info)
    }

    /// Dense node metadata survives when some of its columns are absent;
    /// `osmpbf` alone reports none for such nodes.
    #[test]
    fn dense_nodes_with_some_metadata() {
        let _dir = crate::util::TestDir::new(dir_name("meta"));
        let cases: Vec<(Vec<(u64, Vec<i64>)>, [i32; 3], [i64; 3], &str)> = vec![
            (vec![(1, vec![4, 5, 6])], [4, 5, 6], [0; 3], ""),
            (
                vec![(1, vec![4, 5, 6]), (5, vec![1, 1, 1])],
                [4, 5, 6],
                [0; 3],
                "u",
            ),
            (
                vec![(2, vec![1000, 2000, 3000])],
                [0; 3],
                [1000, 2000, 3000],
                "",
            ),
            (
                vec![(1, vec![4, 5, 6]), (2, vec![1000, 2000, 3000])],
                [4, 5, 6],
                [1000, 2000, 3000],
                "",
            ),
        ];
        for (i, (info, versions, ts, user)) in cases.into_iter().enumerate() {
            let p = write(&dir("meta"), "some-meta.pbf", &plain(&[three(&info)]));
            let got = nodes(&p);
            assert_eq!(
                got.iter().map(|g| g.0).collect::<Vec<_>>(),
                [1, 2, 3],
                "{i}"
            );
            assert_eq!(
                got.iter().map(|g| g.1.version).collect::<Vec<_>>(),
                versions,
                "{i}"
            );
            assert_eq!(
                got.iter().map(|g| g.1.milli / 1000).collect::<Vec<_>>(),
                ts,
                "{i}"
            );
            assert!(got.iter().all(|g| g.2 == user && g.1.visible), "{i}");
        }
        // Complete metadata comes from `osmpbf` and reads the same.
        let all = vec![
            (1, vec![4, 5, 6]),
            (2, vec![1, 2, 3]),
            (3, vec![7, 8, 9]),
            (4, vec![1, 1, 2]),
            (5, vec![1, 1, 1]),
        ];
        let got = nodes(&write(&dir("meta"), "all-meta.pbf", &plain(&[three(&all)])));
        assert_eq!(
            got.iter()
                .map(|g| (g.1.version, g.1.changeset, g.1.uid))
                .collect::<Vec<_>>(),
            [(4, 7, 1), (5, 8, 1), (6, 9, 2)]
        );
        std::fs::remove_dir_all(dir("meta")).ok();
    }

    /// Blobs compressed with zstd and lz4 read as raw ones do.
    #[test]
    fn zstd_and_lz4_blobs() {
        let _dir = crate::util::TestDir::new(dir_name("zstd"));
        let b = three(&[(1, vec![4, 5, 6])]);
        let want = nodes(&write(
            &dir("zstd"),
            "raw.pbf",
            &plain(std::slice::from_ref(&b)),
        ));
        for (name, f) in [("zstd", zstd as fn(&[u8]) -> Vec<u8>), ("lz4", lz4)] {
            let p = write(
                &dir("zstd"),
                name,
                &file(&[("OSMHeader", f(&header())), ("OSMData", f(&b))]),
            );
            assert_eq!(nodes(&p), want, "{name}");
        }
        std::fs::remove_dir_all(dir("zstd")).ok();
    }

    fn open_err(name: &str, bytes: &[u8]) -> String {
        let p = write(&dir("refused"), name, bytes);
        let r = PbfIndex::open(&p).and_then(|idx| {
            for &off in &idx.blobs {
                idx.block(off)?;
            }
            Ok(())
        });
        format!(
            "{:#}",
            r.err().unwrap_or_else(|| panic!("{name}: no error"))
        )
    }

    /// Files that are not PBF, are cut short, or use what this reader does
    /// not support are refused with a message that says so.
    #[test]
    fn refused_files() {
        let _dir = crate::util::TestDir::new(dir_name("refused"));
        let block = three(&[]);
        let good = file(&[("OSMHeader", raw(&header())), ("OSMData", zstd(&block))]);
        assert!(open_err("empty", b"").contains("empty"));
        assert!(open_err("text", b"hello, this is text\n").contains("not a PBF file"));
        assert!(
            open_err("data-first", &file(&[("OSMData", raw(&block))])).contains("not OSMHeader")
        );
        for cut in [2, 10, good.len() / 2, good.len() - 1] {
            let e = open_err("cut", &good[..cut]);
            assert!(e.contains("truncated"), "{cut}: {e}");
        }
        let mut lzma = Vec::new();
        crate::varint::put_u(&mut lzma, 2 << 3);
        crate::varint::put_u(&mut lzma, 10);
        lzma.extend(field(4, b"xxxx"));
        let e = open_err(
            "lzma",
            &file(&[("OSMHeader", raw(&header())), ("OSMData", lzma)]),
        );
        assert!(e.contains("lzma") && e.contains("blob at byte"), "{e}");
        let mut history = header();
        history.extend(field(4, b"HistoricalInformation"));
        assert!(
            open_err("history", &file(&[("OSMHeader", raw(&history))])).contains("history file")
        );
        let mut bad = good.clone();
        let n = bad.len();
        bad[n - 5] ^= 0xff;
        assert!(open_err("zstd-damaged", &bad).contains("damaged"));
        std::fs::remove_dir_all(dir("refused")).ok();
    }

    /// A panic in the PBF reader is reported as damage, a panic elsewhere
    /// as a bug. Before, every panic under `guarded` blamed the input.
    #[test]
    fn panics_name_their_cause() {
        let _dir = crate::util::TestDir::new(dir_name("panic"));
        let e = format!(
            "{:#}",
            guarded(|| -> Result<()> { panic!("boom") }).unwrap_err()
        );
        assert!(
            e.contains("internal error") && e.contains("boom") && !e.contains("damaged"),
            "{e}"
        );
        assert!(in_reader(
            "/home/u/.cargo/registry/src/index.crates.io-1/osmpbf-0.3.8/src/elements.rs"
        ));
        assert!(in_reader(
            "/home/u/.cargo/registry/src/index.crates.io-1/protobuf-3.7.2/src/enums.rs"
        ));
        assert!(!in_reader("src/build.rs"));
        // A member type out of range makes `osmpbf` panic.
        let p = write(
            &dir("panic"),
            "type.pbf",
            &plain(&[relations(&[(1, vec![(7, 1)])])]),
        );
        let idx = PbfIndex::open(&p).unwrap();
        let e = idx.unordered(0..idx.blobs.len(), |b| {
            for g in b.groups() {
                for r in g.relations() {
                    for m in r.members() {
                        let _ = m.member_id;
                    }
                }
            }
            Ok(())
        });
        let e = format!("{:#}", e.unwrap_err());
        assert!(e.contains("damaged: the PBF reader failed"), "{e}");
        std::fs::remove_dir_all(dir("panic")).ok();
    }

    /// Tags are read from the string table strictly: an index outside it
    /// or a string that is not UTF-8 is an error.
    #[test]
    fn strict_tags() {
        let st: Vec<Vec<u8>> = [&b""[..], b"a", b"b", b"c", b"\xff\xfe"]
            .iter()
            .map(|s| s.to_vec())
            .collect();
        let read = |pairs: &[(u32, u32)]| -> Result<Vec<(String, String)>> {
            tags(&st, pairs.iter().copied())
                .map(|t| t.map(|(k, v)| (k.to_string(), v.to_string())))
                .collect()
        };
        assert_eq!(
            read(&[(1, 3), (2, 3)]).unwrap(),
            [("a".into(), "c".into()), ("b".into(), "c".into())]
        );
        let err = |pairs: &[(u32, u32)]| format!("{:#}", read(pairs).unwrap_err());
        assert!(err(&[(1, 3), (4, 3), (2, 3)]).contains("not UTF-8"));
        assert!(err(&[(1, 3), (99, 3)]).contains("outside the string table"));
        assert!(err(&[(1, 99)]).contains("outside the string table"));
        assert!(string(&st, -1i32).is_err());
    }

    /// Damaged files give errors, never a panic, also while their elements
    /// are read.
    #[test]
    fn damaged_files_do_not_panic() {
        let _dir = crate::util::TestDir::new(dir_name("fuzz"));
        use crate::util::fuzz::{mutate, no_panic, Rng};
        let good = file(&[
            ("OSMHeader", raw(&header())),
            (
                "OSMData",
                raw(&three(&[(1, vec![4, 5, 6]), (5, vec![1, 1, 1])])),
            ),
            (
                "OSMData",
                raw(&ways(&[(1, vec![1, 2, 3]), (2, vec![3, 2])])),
            ),
            (
                "OSMData",
                zstd(&relations(&[(1, vec![(0, 1), (1, 2), (2, 1)])])),
            ),
        ]);
        let mut rng = Rng(0x5eed_5eed);
        for i in 0..3000 {
            let bad = mutate(&mut rng, &good, 0);
            no_panic(&format!("case {i}"), || {
                let p = write(&dir("fuzz"), "fuzz.pbf", &bad);
                let Ok(idx) = PbfIndex::open(&p) else { return };
                // Through `unordered`, as the build and the digest read a file.
                let _ = idx.unordered(0..idx.blobs.len(), |b| {
                    for (gi, g) in b.groups().enumerate() {
                        let mut m = DenseMeta::new(b, gi);
                        for (k, n) in g.dense_nodes().enumerate() {
                            let _ = m.get(k, n.info());
                            let _ = n.tags().count();
                        }
                        for w in g.ways() {
                            let _ = Info::of(&w.info());
                            let _ = (w.refs().count(), w.tags().count());
                        }
                        for r in g.relations() {
                            let _ = Info::of(&r.info());
                            let _ = r.tags().count();
                            for m in r.members() {
                                let _ = m.role();
                            }
                        }
                    }
                    Ok(())
                });
            });
        }
        std::fs::remove_dir_all(dir("fuzz")).ok();
    }
}
