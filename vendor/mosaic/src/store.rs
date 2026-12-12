//! The file: two superblocks, then extents.
//!
//! Everything after the superblocks is an extent allocated in 32-byte
//! units: element blocks, ID map pages, directory chunks and the free list.
//! Nothing is overwritten in place. A commit writes the changed extents to
//! free space, then one superblock that points at them; a reader or a
//! recovery after a crash takes the valid superblock with the highest
//! generation, so a commit is atomic. Extents released by a commit become
//! reusable only once that commit is durable.

use crate::envelope::{self, K_DIR_NODE, K_FREE, K_IDMAP_NODE, K_REFS_NODE};
use crate::space::{self, Allocator};
use crate::tile::{BBox, Tile};
use crate::tree::{NodeWriter, Tree};
use crate::varint::{put_i, put_u, Rd};
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use xxhash_rust::xxh3::xxh3_64;

/// First bytes of every Mosaic file. The high first byte and the newline
/// catch a file that went through a text-mode transfer, as PNG's do.
pub const MAGIC: &[u8; 8] = b"\x89MOSAIC\n";
/// The magic of the research prototype, whose files are not readable.
const PROTOTYPE_MAGIC: &[u8; 6] = b"MOSAIC";
pub const MAJOR: u16 = 1;
pub const MINOR: u16 = 0;
pub const SB_SIZE: u64 = 4096;
pub const DATA_START: u64 = 2 * SB_SIZE;
pub const UNIT: u64 = 32;

/// Feature bits, by the rule of ext4: a reader that meets an `incompat` bit
/// it does not know must not open the file; one that meets an unknown
/// `ro_compat` bit may read but must not write; unknown `compat` bits are
/// ignored. Every optional part of the format is one of these bits.
pub const INCOMPAT_NO_METADATA: u64 = 1;
/// Readers ignore unknown compat bits, so nothing checks this; it names
/// the bits this version defines.
#[allow(dead_code)]
pub const KNOWN_COMPAT: u64 = 0;
pub const KNOWN_RO_COMPAT: u64 = 0;
pub const KNOWN_INCOMPAT: u64 = INCOMPAT_NO_METADATA;

/// Longest replication base URL and creator string a superblock holds.
pub const MAX_URL: usize = 256;
pub const MAX_CREATOR: usize = 64;

/// The deepest zoom; `refs_zmax` of a file that indexes every relation.
pub const REFS_ALL: u8 = 16;

pub const NODE: usize = 0;
pub const WAY: usize = 1;
pub const REL: usize = 2;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Extent {
    pub off: u64,
    pub len: u32,
}

impl Extent {
    pub fn units(self) -> u64 {
        (self.len as u64).div_ceil(UNIT)
    }
    pub fn is_null(self) -> bool {
        self.len == 0
    }
}

/// Roots in the superblock, by slot. Slots not listed are zero.
pub const ROOT_DIR: usize = 0;
pub const ROOT_IDMAP: usize = 1; // three slots: nodes, ways, relations
pub const ROOT_FREE: usize = 4;
pub const ROOT_REFS: usize = 5;
/// The newest segment of the free-space journal; `Super::journal_used` says
/// how many of its bytes are committed. `ROOT_FREE` holds the snapshot.
pub const ROOT_JOURNAL: usize = 6;
pub const NROOTS: usize = 16;

#[derive(Clone, Default, Debug)]
pub struct Super {
    pub compat: u64,
    pub ro_compat: u64,
    pub incompat: u64,
    pub generation: u64,
    pub file_end: u64,
    pub repl_seq: i64,
    pub repl_ts: i64,
    /// Base URL of the replication diffs the file follows, if known.
    pub repl_url: String,
    /// Bounding box of every coordinate in the file, as of the build.
    pub bbox: BBox,
    pub counts: [u64; 3],
    pub target_weight: u32,
    /// Relations homed at this zoom or above are listed in the reference
    /// index; `REFS_ALL` means every relation.
    pub refs_zmax: u8,
    /// Extent and tree height of each root slot.
    pub roots: [(Extent, u8); NROOTS],
    /// The program that wrote the file, e.g. `mosaic 1.0.0`.
    pub creator: String,
    /// Committed bytes of the journal segment in `ROOT_JOURNAL`.
    pub journal_used: u32,
}

/// Why a superblock slot was not used.
#[derive(Debug, PartialEq)]
enum SbError {
    /// Not a superblock, or a damaged one: the other slot may be good.
    Invalid,
    Prototype,
    Major(u16),
    Incompat(u64),
}

/// Byte layout of a version 1.0 superblock. Fields are only ever appended,
/// in later minor versions, before the checksum; `header_len` says where
/// the checksum is.
mod sb {
    pub const MAJOR: usize = 8;
    pub const MINOR: usize = 10;
    pub const HEADER_LEN: usize = 12;
    pub const COMPAT: usize = 16;
    pub const RO_COMPAT: usize = 24;
    pub const INCOMPAT: usize = 32;
    pub const GENERATION: usize = 40;
    pub const FILE_END: usize = 48;
    pub const REPL_SEQ: usize = 56;
    pub const REPL_TS: usize = 64;
    pub const BBOX: usize = 72; // four i32
    pub const COUNTS: usize = 88; // three u64
    pub const WEIGHT: usize = 112;
    pub const REFS_ZMAX: usize = 116; // then three reserved bytes
    pub const ROOTS: usize = 120; // NROOTS × (offset u64, length u32, height u8)
    pub const ROOT_SIZE: usize = 13;
    pub const URL: usize = ROOTS + super::NROOTS * ROOT_SIZE; // u16 length, MAX_URL bytes
    pub const CREATOR: usize = URL + 2 + super::MAX_URL; // u8 length, MAX_CREATOR bytes
    pub const JOURNAL_USED: usize = CREATOR + 1 + super::MAX_CREATOR; // u32
    pub const END: usize = JOURNAL_USED + 4;
    /// Header length of version 1.0, rounded up to eight bytes.
    pub const LEN_1_0: usize = END.div_ceil(8) * 8;
}

impl Super {
    pub fn has_metadata(&self) -> bool {
        self.incompat & INCOMPAT_NO_METADATA == 0
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut b = vec![0u8; SB_SIZE as usize];
        let put = |b: &mut Vec<u8>, at: usize, v: &[u8]| b[at..at + v.len()].copy_from_slice(v);
        put(&mut b, 0, MAGIC);
        put(&mut b, sb::MAJOR, &MAJOR.to_le_bytes());
        put(&mut b, sb::MINOR, &MINOR.to_le_bytes());
        put(&mut b, sb::HEADER_LEN, &(sb::LEN_1_0 as u32).to_le_bytes());
        put(&mut b, sb::COMPAT, &self.compat.to_le_bytes());
        put(&mut b, sb::RO_COMPAT, &self.ro_compat.to_le_bytes());
        put(&mut b, sb::INCOMPAT, &self.incompat.to_le_bytes());
        put(&mut b, sb::GENERATION, &self.generation.to_le_bytes());
        put(&mut b, sb::FILE_END, &self.file_end.to_le_bytes());
        put(&mut b, sb::REPL_SEQ, &self.repl_seq.to_le_bytes());
        put(&mut b, sb::REPL_TS, &self.repl_ts.to_le_bytes());
        let bb = self.bbox;
        for (i, v) in [bb.min_lon, bb.min_lat, bb.max_lon, bb.max_lat]
            .iter()
            .enumerate()
        {
            put(&mut b, sb::BBOX + 4 * i, &v.to_le_bytes());
        }
        for (i, c) in self.counts.iter().enumerate() {
            put(&mut b, sb::COUNTS + 8 * i, &c.to_le_bytes());
        }
        put(&mut b, sb::WEIGHT, &self.target_weight.to_le_bytes());
        b[sb::REFS_ZMAX] = self.refs_zmax;
        for (i, (e, h)) in self.roots.iter().enumerate() {
            let at = sb::ROOTS + sb::ROOT_SIZE * i;
            put(&mut b, at, &e.off.to_le_bytes());
            put(&mut b, at + 8, &e.len.to_le_bytes());
            b[at + 12] = *h;
        }
        let url = &self.repl_url.as_bytes()[..self.repl_url.len().min(MAX_URL)];
        put(&mut b, sb::URL, &(url.len() as u16).to_le_bytes());
        put(&mut b, sb::URL + 2, url);
        let cr = &self.creator.as_bytes()[..self.creator.len().min(MAX_CREATOR)];
        b[sb::CREATOR] = cr.len() as u8;
        put(&mut b, sb::CREATOR + 1, cr);
        put(&mut b, sb::JOURNAL_USED, &self.journal_used.to_le_bytes());
        let h = xxh3_64(&b[..sb::LEN_1_0]);
        put(&mut b, sb::LEN_1_0, &h.to_le_bytes());
        b
    }

    fn from_bytes(b: &[u8]) -> std::result::Result<Super, SbError> {
        if b.len() < SB_SIZE as usize {
            return Err(SbError::Invalid);
        }
        if &b[..8] != MAGIC {
            if &b[..6] == PROTOTYPE_MAGIC {
                return Err(SbError::Prototype);
            }
            return Err(SbError::Invalid);
        }
        let u16_at = |p: usize| u16::from_le_bytes([b[p], b[p + 1]]);
        let u32_at = |p: usize| u32::from_le_bytes(b[p..p + 4].try_into().unwrap_or([0; 4]));
        let u64_at = |p: usize| u64::from_le_bytes(b[p..p + 8].try_into().unwrap_or([0; 8]));
        let header_len = u32_at(sb::HEADER_LEN) as usize;
        if header_len < sb::LEN_1_0 || header_len + 8 > b.len() {
            return Err(SbError::Invalid);
        }
        // The fuzz targets cannot forge checksums; they test what lies behind.
        if !crate::util::skip_sums() && u64_at(header_len) != xxh3_64(&b[..header_len]) {
            return Err(SbError::Invalid);
        }
        // Only a superblock with a good checksum says anything about the
        // version: a torn write must not make a file unreadable.
        let major = u16_at(sb::MAJOR);
        if major != MAJOR {
            return Err(SbError::Major(major));
        }
        let incompat = u64_at(sb::INCOMPAT);
        if incompat & !KNOWN_INCOMPAT != 0 {
            return Err(SbError::Incompat(incompat & !KNOWN_INCOMPAT));
        }
        let i32_at = |p: usize| u32_at(p) as i32;
        let mut roots = [(Extent::default(), 0u8); NROOTS];
        for (i, r) in roots.iter_mut().enumerate() {
            let at = sb::ROOTS + sb::ROOT_SIZE * i;
            *r = (
                Extent {
                    off: u64_at(at),
                    len: u32_at(at + 8),
                },
                b[at + 12],
            );
        }
        let url_len = (u16_at(sb::URL) as usize).min(MAX_URL);
        let cr_len = (b[sb::CREATOR] as usize).min(MAX_CREATOR);
        Ok(Super {
            compat: u64_at(sb::COMPAT),
            ro_compat: u64_at(sb::RO_COMPAT),
            incompat,
            generation: u64_at(sb::GENERATION),
            file_end: u64_at(sb::FILE_END),
            repl_seq: u64_at(sb::REPL_SEQ) as i64,
            repl_ts: u64_at(sb::REPL_TS) as i64,
            repl_url: String::from_utf8_lossy(&b[sb::URL + 2..sb::URL + 2 + url_len]).into_owned(),
            bbox: BBox {
                min_lon: i32_at(sb::BBOX),
                min_lat: i32_at(sb::BBOX + 4),
                max_lon: i32_at(sb::BBOX + 8),
                max_lat: i32_at(sb::BBOX + 12),
            },
            counts: [
                u64_at(sb::COUNTS),
                u64_at(sb::COUNTS + 8),
                u64_at(sb::COUNTS + 16),
            ],
            target_weight: u32_at(sb::WEIGHT),
            refs_zmax: b[sb::REFS_ZMAX],
            roots,
            creator: String::from_utf8_lossy(&b[sb::CREATOR + 1..sb::CREATOR + 1 + cr_len])
                .into_owned(),
            journal_used: u32_at(sb::JOURNAL_USED),
        })
    }

    pub fn root(&self, slot: usize) -> Extent {
        self.roots[slot].0
    }
}

/// Parse `b` as a superblock slot, and write it back, for the fuzz
/// targets.
#[cfg(fuzzing)]
pub fn fuzz_superblock(b: &[u8]) {
    if let Ok(sb) = Super::from_bytes(b) {
        let again = Super::from_bytes(&sb.to_bytes()).ok();
        assert!(again.is_some_and(|a| a.generation == sb.generation && a.roots == sb.roots));
    }
}

/// The file, for reading extents: mapped when the store is read-only, read
/// with `pread` otherwise. Shared by the store and its trees.
pub struct Source {
    file: File,
    mmap: Option<memmap2::Mmap>,
    /// For a reader, the end of the file its superblock names: an extent
    /// past it, or in the superblocks, is damage. None for a writer, which
    /// reads what it wrote in the commit in progress.
    bounds: Option<u64>,
}

impl Source {
    fn new(file: File, map: bool) -> Result<Source> {
        let mmap = if map {
            // SAFETY: the mapping is read-only; a writer never overwrites an
            // extent the generation this reader uses refers to.
            Some(unsafe { memmap2::Mmap::map(&file) }.context("mmap")?)
        } else {
            None
        };
        Ok(Source {
            file,
            mmap,
            bounds: None,
        })
    }

    fn check(&self, e: Extent) -> Result<()> {
        if let Some(end) = self.bounds {
            if e.off < 2 * SB_SIZE || e.off.checked_add(e.len as u64).is_none_or(|x| x > end) {
                bail!(
                    "extent of {} bytes at {} is outside the file's extents (they end at {end})",
                    e.len,
                    e.off
                );
            }
        }
        Ok(())
    }

    /// A scratch file, read and written with `pread` and `pwrite`.
    #[cfg(test)]
    pub fn create(path: &Path) -> Result<Source> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        Source::new(file, false)
    }

    #[cfg(test)]
    pub fn write_at(&self, b: &[u8], off: u64) -> Result<()> {
        Ok(self.file.write_all_at(b, off)?)
    }

    /// An extent read with `pread`.
    pub fn read(&self, e: Extent) -> Result<Vec<u8>> {
        self.check(e)?;
        // A writer has no bounds, as it reads what it writes. A damaged
        // pointer may still name gigabytes: those must be in the file
        // before they are allocated.
        if e.len > 1 << 20 {
            let len = self.file.metadata().context("stat")?.len();
            if e.off.checked_add(e.len as u64).is_none_or(|x| x > len) {
                bail!(
                    "extent of {} bytes at {} is past the end of the file ({len} bytes)",
                    e.len,
                    e.off
                );
            }
        }
        let mut buf = vec![0u8; e.len as usize];
        self.file
            .read_exact_at(&mut buf, e.off)
            .with_context(|| format!("read {} bytes at {}", e.len, e.off))?;
        Ok(buf)
    }

    /// An extent borrowed from the mapping.
    pub fn slice(&self, e: Extent) -> Result<&[u8]> {
        self.check(e)?;
        let m = self.mmap.as_ref().context("store is not mapped")?;
        let start = usize::try_from(e.off).context("extent outside the file")?;
        m.get(start..start.saturating_add(e.len as usize))
            .filter(|s| s.len() == e.len as usize)
            .context("extent outside the file")
    }

    /// An extent's bytes: borrowed from the mapping when there is one, read
    /// otherwise.
    pub fn bytes(&self, e: Extent) -> Result<std::borrow::Cow<'_, [u8]>> {
        if self.mmap.is_some() {
            Ok(std::borrow::Cow::Borrowed(self.slice(e)?))
        } else {
            Ok(std::borrow::Cow::Owned(self.read(e)?))
        }
    }
}

/// Positional write. All writes of a store go through here so that the
/// crash test can stop the process in the middle of any of them.
fn pwrite(src: &Source, writes: &AtomicU64, crash_at: u64, bytes: &[u8], off: u64) -> Result<()> {
    let k = writes.fetch_add(1, Ordering::Relaxed) + 1;
    if crash_at != 0 && k == crash_at {
        let _ = src.file.write_all_at(&bytes[..bytes.len() / 2], off);
        eprintln!(
            "crash injected in write {k} ({} bytes at {off})",
            bytes.len()
        );
        std::process::abort();
    }
    src.file
        .write_all_at(bytes, off)
        .with_context(|| format!("write {} bytes at {off}", bytes.len()))
}

/// Size of the region a commit writes tree nodes into.
const REGION_UNITS: u64 = (256 << 10) / UNIT;

/// Writes the nodes of a commit's trees side by side into one region,
/// with one write; a commit that needs more than a region takes another.
pub struct TreeWriter<'a> {
    src: &'a Source,
    alloc: &'a mut Allocator,
    writes: &'a AtomicU64,
    crash_at: u64,
    written: &'a mut [u64; 3],
    /// The slot of `written` the nodes count in.
    pub kind: usize,
    buf: Vec<u8>,
    /// Offset and length of the region, in units; no region if empty.
    region: (u64, u64),
}

impl<'a> TreeWriter<'a> {
    fn new(
        src: &'a Source,
        alloc: &'a mut Allocator,
        writes: &'a AtomicU64,
        crash_at: u64,
        written: &'a mut [u64; 3],
        kind: usize,
    ) -> Self {
        TreeWriter {
            src,
            alloc,
            writes,
            crash_at,
            written,
            kind,
            buf: Vec::new(),
            region: (0, 0),
        }
    }

    /// Write the region and give back what it did not use.
    pub fn finish(&mut self) -> Result<()> {
        let (off, units) = self.region;
        if units == 0 {
            return Ok(());
        }
        if !self.buf.is_empty() {
            pwrite(self.src, self.writes, self.crash_at, &self.buf, off * UNIT)?;
        }
        self.alloc
            .close_region(off, units, self.buf.len() as u64 / UNIT);
        self.buf.clear();
        self.region = (0, 0);
        Ok(())
    }
}

impl NodeWriter for TreeWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> Result<Extent> {
        let units = (bytes.len() as u64).div_ceil(UNIT);
        if self.buf.len() as u64 / UNIT + units > self.region.1 {
            self.finish()?;
            let n = units.max(REGION_UNITS);
            self.region = (self.alloc.open_region(n), n);
        }
        let off = self.region.0 * UNIT + self.buf.len() as u64;
        self.buf.extend_from_slice(bytes);
        self.buf
            .resize(self.buf.len().div_ceil(UNIT as usize) * UNIT as usize, 0);
        self.written[self.kind] += bytes.len() as u64;
        Ok(Extent {
            off,
            len: bytes.len() as u32,
        })
    }

    fn release(&mut self, e: Extent) {
        if !e.is_null() {
            self.alloc.release(e.off / UNIT, e.units());
        }
    }
}

/// IDs are below 2⁶², so that a reference fits a 128-bit key.
pub const MAX_ID: i64 = (1 << 62) - 1;

pub fn check_id(id: i64) -> Result<()> {
    if id < 0 {
        bail!("element ID {id}: negative IDs (as in files from editors such as JOSM) are not supported");
    }
    if id > MAX_ID {
        bail!("element ID {id}: IDs of 2^62 and above are not supported");
    }
    Ok(())
}

/// Key of a reference in the reference tree: the member type and ID in the
/// high half, the referrer type and ID in the low half, so that the
/// referrers of one element are one range.
pub fn ref_key(mty: usize, mid: i64, rty: usize, rid: i64) -> Result<u128> {
    check_id(mid)?;
    check_id(rid)?;
    Ok((((mty as u128) << 62 | mid as u128) << 64) | (rty as u128) << 62 | rid as u128)
}

/// (member type, member ID, (referrer type, referrer ID)) of a key.
pub fn ref_parts(k: u128) -> (usize, i64, (usize, i64)) {
    let (hi, lo) = ((k >> 64) as u64, k as u64);
    let id = |v: u64| (v & MAX_ID as u64) as i64;
    ((hi >> 62) as usize, id(hi), ((lo >> 62) as usize, id(lo)))
}

/// The program and version that writes files, for the superblock.
pub fn creator() -> String {
    format!("mosaic {}", env!("CARGO_PKG_VERSION"))
}

// ---- directory -------------------------------------------------------------

/// Key of a block address in the directory tree: path order (parents before
/// children, siblings in Morton order), then part number.
fn dir_key(addr: Tile) -> u128 {
    let (k, z) = addr.path_key();
    ((k as u128) << 24) | ((z as u128) << 16) | addr.part() as u128
}

fn dir_addr(key: u128) -> Tile {
    let k = (key >> 24) as u64;
    let z = ((key >> 16) & 0xff) as u8;
    Tile::from_path_key(k, z).with_part(key as u16)
}

/// Keys of every block of `tile`.
fn tile_keys(tile: Tile) -> (u128, u128) {
    let lo = dir_key(tile.with_part(0));
    (lo, lo + (1 << 16))
}

/// Block roots. A root is a tile that has one block or more. A feature is
/// stored in a block of the deepest root that is its home tile or an
/// ancestor of it. Entries are block addresses, a tile and a part number,
/// and map to the block's extent. Stored as a tree (`tree.rs`), read node
/// by node as it is needed.
pub struct Directory {
    tree: Tree<Extent>,
}

impl Directory {
    fn new(tree: Tree<Extent>) -> Directory {
        Directory { tree }
    }

    /// Number of blocks.
    pub fn len(&self) -> usize {
        self.tree.len() as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, addr: Tile) -> Result<Option<Extent>> {
        self.tree.get(dir_key(addr))
    }

    pub fn set(&mut self, addr: Tile, e: Extent) -> Result<Option<Extent>> {
        self.tree.insert(dir_key(addr), e)
    }

    pub fn remove(&mut self, addr: Tile) -> Result<Option<Extent>> {
        self.tree.remove(dir_key(addr))
    }

    /// Whether the tile has a block.
    pub fn is_root(&self, tile: Tile) -> Result<bool> {
        let (lo, hi) = tile_keys(tile);
        Ok(!self.tree.range_limit(lo, hi, 1)?.is_empty())
    }

    /// Number of blocks of a tile.
    pub fn part_count(&self, tile: Tile) -> Result<usize> {
        Ok(self.parts(tile)?.len())
    }

    /// The blocks of a tile, by part number.
    pub fn parts(&self, tile: Tile) -> Result<Vec<(Tile, Extent)>> {
        let (lo, hi) = tile_keys(tile);
        Ok(self
            .tree
            .range(lo, hi)?
            .into_iter()
            .map(|(k, e)| (dir_addr(k), e))
            .collect())
    }

    /// The root whose blocks store features homed at `home`. The world tile
    /// is the root of last resort whether or not it has a block yet.
    pub fn root_of(&self, home: Tile) -> Result<Tile> {
        if !home.is_spatial() {
            return Ok(home);
        }
        let mut t = home;
        loop {
            if self.is_root(t)? {
                return Ok(t);
            }
            match t.parent() {
                Some(p) => t = p,
                None => return Ok(Tile::ROOT),
            }
        }
    }

    /// All blocks in path order (parents before children, siblings in
    /// Morton order, the blocks of one tile by part number).
    pub fn iter(&self) -> Result<Vec<(Tile, Extent)>> {
        Ok(self
            .tree
            .range(0, u128::MAX)?
            .into_iter()
            .map(|(k, e)| (dir_addr(k), e))
            .collect())
    }

    /// Whether any root lies strictly below `t`.
    pub fn has_roots_below(&self, t: Tile) -> Result<bool> {
        let (k, z) = t.path_key();
        let lo = ((k as u128) << 24) | (((z + 1) as u128) << 16);
        let hi = (t.path_end() as u128) << 24;
        Ok(!self.tree.range_limit(lo, hi, 1)?.is_empty())
    }

    /// Extents of the directory's tree nodes.
    pub fn node_extents(&self) -> Result<Vec<Extent>> {
        self.tree.node_extents()
    }

    /// Root and height, for the superblock.
    pub fn root(&self) -> (Extent, u8) {
        self.tree.root()
    }
}

/// The roots of a list of blocks, in memory, for passes that ask for the
/// root of every element: the build and `verify`.
pub struct Roots(HashMap<Tile, u32>);

impl Roots {
    pub fn of<'a>(blocks: impl IntoIterator<Item = &'a Tile>) -> Roots {
        let mut m = HashMap::new();
        for a in blocks {
            *m.entry(a.tile()).or_insert(0) += 1;
        }
        Roots(m)
    }

    pub fn part_count(&self, tile: Tile) -> usize {
        self.0.get(&tile).copied().unwrap_or(0) as usize
    }

    /// As `Directory::root_of`.
    pub fn root_of(&self, home: Tile) -> Tile {
        if !home.is_spatial() {
            return home;
        }
        let mut t = home;
        loop {
            if self.0.contains_key(&t) {
                return t;
            }
            match t.parent() {
                Some(p) => t = p,
                None => return Tile::ROOT,
            }
        }
    }
}

// ---- ID maps ---------------------------------------------------------------

pub const PAGE_BITS: u32 = 16;
/// Envelope kind of the pages an `IdMapBuilder` keeps in memory; they are
/// never written to a file.
const K_BUILD_PAGE: u8 = 0xf0;
const PAGE_SIZE: u32 = 1 << PAGE_BITS;

/// One page of an ID map: runs of consecutive IDs in the same block.
#[derive(Clone, Default)]
pub struct Page {
    starts: Vec<u32>,
    codes: Vec<Tile>,
}

impl Page {
    fn empty() -> Page {
        Page {
            starts: vec![0],
            codes: vec![Tile::ABSENT],
        }
    }

    /// (offset in the page, tile) of every run.
    pub fn run_list(&self) -> impl Iterator<Item = (u32, Tile)> + '_ {
        self.starts.iter().copied().zip(self.codes.iter().copied())
    }

    pub fn runs(&self) -> usize {
        self.starts.len()
    }

    #[cfg(test)]
    fn find(&self, off: u32) -> usize {
        self.starts.partition_point(|&s| s <= off) - 1
    }

    #[cfg(test)]
    pub fn get(&self, off: u32) -> Tile {
        self.codes[self.find(off)]
    }

    /// Returns whether the page changed.
    #[cfg(test)]
    pub fn set(&mut self, off: u32, t: Tile) -> bool {
        let i = self.find(off);
        if self.codes[i] == t {
            return false;
        }
        let start = self.starts[i];
        let end = self.starts.get(i + 1).copied().unwrap_or(PAGE_SIZE);
        let old = self.codes[i];
        let mut repl: Vec<(u32, Tile)> = Vec::with_capacity(3);
        if start < off {
            repl.push((start, old));
        }
        repl.push((off, t));
        if off + 1 < end {
            repl.push((off + 1, old));
        }
        self.starts.splice(i..=i, repl.iter().map(|r| r.0));
        self.codes.splice(i..=i, repl.iter().map(|r| r.1));
        // Merge equal neighbours around the edit.
        let mut j = i.saturating_sub(1);
        let stop = (i + repl.len() + 1).min(self.starts.len());
        while j + 1 < stop.min(self.starts.len()) {
            if self.codes[j] == self.codes[j + 1] {
                self.starts.remove(j + 1);
                self.codes.remove(j + 1);
            } else {
                j += 1;
            }
        }
        true
    }

    /// The same page with every run replaced by the runs `f` gives for it.
    /// `f(start, end, tile, emit)` calls `emit(offset, tile)` with ascending
    /// offsets in `start..end`, the first of them `start`.
    pub fn remap_runs(&self, mut f: impl FnMut(u32, u32, Tile, &mut dyn FnMut(u32, Tile))) -> Page {
        let mut p = Page {
            starts: Vec::with_capacity(self.starts.len()),
            codes: Vec::with_capacity(self.starts.len()),
        };
        for (i, (&start, &t)) in self.starts.iter().zip(&self.codes).enumerate() {
            let end = self.starts.get(i + 1).copied().unwrap_or(PAGE_SIZE);
            f(start, end, t, &mut |off, t| p.push_run(off, t));
        }
        p
    }

    fn push_run(&mut self, start: u32, t: Tile) {
        if self.codes.last() == Some(&t) {
            return;
        }
        if self.starts.last() == Some(&start) {
            self.codes.pop();
            self.starts.pop();
            if self.codes.last() == Some(&t) {
                return;
            }
        }
        self.starts.push(start);
        self.codes.push(t);
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut raw = Vec::with_capacity(self.starts.len() * 4);
        put_u(&mut raw, self.starts.len() as u64);
        let (mut ps, mut pz, mut px, mut py) = (0u32, 255u8, 0i64, 0i64);
        for (&s, &t) in self.starts.iter().zip(&self.codes) {
            let z = t.z();
            let part = t.part();
            put_u(
                &mut raw,
                (((s - ps) as u64) << 2) | (((part != 0) as u64) << 1) | (z != pz) as u64,
            );
            if z != pz {
                raw.push(z);
                pz = z;
            }
            if part != 0 {
                put_u(&mut raw, part as u64);
            }
            if t.is_spatial() {
                put_i(&mut raw, t.x() as i64 - px);
                put_i(&mut raw, t.y() as i64 - py);
                px = t.x() as i64;
                py = t.y() as i64;
            } else if t != Tile::ABSENT {
                put_u(&mut raw, t.group());
            }
            ps = s;
        }
        envelope::wrap(K_BUILD_PAGE, &raw)
    }

    pub fn decode(b: &[u8]) -> Result<Page> {
        let raw = envelope::unwrap(K_BUILD_PAGE, b)?;
        let mut rd = Rd::new(&raw);
        let n = rd.get_u() as usize;
        if n == 0 || n > PAGE_SIZE as usize {
            bail!("ID map page: bad run count");
        }
        let mut p = Page {
            starts: Vec::with_capacity(n),
            codes: Vec::with_capacity(n),
        };
        let (mut ps, mut pz, mut px, mut py) = (0u32, 255u8, 0i64, 0i64);
        for _ in 0..n {
            let v = rd.get_u();
            ps = ps.wrapping_add((v >> 2) as u32);
            if v & 1 != 0 {
                pz = rd.get_u8();
            }
            let part = if v & 2 != 0 { rd.get_u() } else { 0 };
            if part > u16::MAX as u64 {
                bail!("ID map page: bad part number");
            }
            let t = if pz <= crate::tile::ZMAX {
                px = px.wrapping_add(rd.get_i());
                py = py.wrapping_add(rd.get_i());
                if !(0..1 << 16).contains(&px) || !(0..1 << 16).contains(&py) {
                    bail!("ID map page: tile out of range");
                }
                Tile::new(pz, px as u32, py as u32)
            } else if pz == Tile::ABSENT.z() {
                Tile::ABSENT
            } else {
                Tile::non_spatial(pz, rd.get_u())
            }
            .with_part(part as u16);
            p.starts.push(ps);
            p.codes.push(t);
        }
        if rd.err || p.starts[0] != 0 || ps >= PAGE_SIZE {
            bail!("ID map page corrupt");
        }
        Ok(p)
    }
}

/// Builds an ID map from (id, home) pairs arriving in ascending ID order.
/// IDs that never arrive take the home of the ID before them: a lookup of an
/// ID that does not exist then names a block that does not contain it, which
/// every caller has to handle anyway, and the map needs no runs for gaps.
///
/// Finished pages are encoded by the thread pool, not by the caller: the
/// caller is the one thread that sees the IDs in order, and encoding its
/// pages there held a bulk build to the speed of that thread.
pub struct IdMapBuilder {
    page_no: u64,
    page: Page,
    last: Tile,
    started: bool,
    pub runs: u64,
    /// Finished pages that have not been handed to the pool yet.
    pending: Vec<(u64, Page)>,
    encoded: (
        Option<mpsc::Sender<Vec<(u64, Vec<u8>)>>>,
        mpsc::Receiver<Vec<(u64, Vec<u8>)>>,
    ),
    /// Every page, in page order, once `finish` has returned. Page numbers
    /// reach 2^46: IDs go up to 2^62.
    pub done: Vec<(u64, Vec<u8>)>,
}

impl Default for IdMapBuilder {
    fn default() -> Self {
        let (tx, rx) = mpsc::channel();
        IdMapBuilder {
            page_no: 0,
            page: Page::empty(),
            last: Tile::ABSENT,
            started: false,
            runs: 0,
            pending: Vec::new(),
            encoded: (Some(tx), rx),
            done: Vec::new(),
        }
    }
}

impl IdMapBuilder {
    /// Pages handed to the pool at a time.
    const BATCH: usize = 32;

    fn flush(&mut self) {
        if self.started {
            let page = std::mem::replace(&mut self.page, Page::empty());
            self.runs += page.runs() as u64;
            self.pending.push((self.page_no, page));
            if self.pending.len() >= Self::BATCH {
                self.hand_over();
            }
        }
    }

    fn hand_over(&mut self) {
        let pages = std::mem::take(&mut self.pending);
        let Some(tx) = self.encoded.0.clone() else {
            return;
        };
        if pages.is_empty() {
            return;
        }
        rayon::spawn(move || {
            let out = pages.into_iter().map(|(n, p)| (n, p.encode())).collect();
            // The receiver is gone if the build failed.
            let _ = tx.send(out);
        });
    }

    pub fn push(&mut self, id: i64, t: Tile) -> Result<()> {
        check_id(id)?;
        let pn = id as u64 >> PAGE_BITS;
        let off = (id as u64 & (PAGE_SIZE as u64 - 1)) as u32;
        if !self.started || pn != self.page_no {
            if self.started && pn < self.page_no {
                bail!("element IDs are not in ascending order");
            }
            self.flush();
            self.page_no = pn;
            self.started = true;
            // The page opens with the home of its first ID.
            self.page = Page {
                starts: vec![0],
                codes: vec![t],
            };
            self.last = t;
            return Ok(());
        }
        if t != self.last {
            self.page.push_run(off, t);
            self.last = t;
        }
        Ok(())
    }

    /// Close the last page and wait for the pool.
    pub fn finish(&mut self) {
        self.flush();
        self.started = false;
        self.hand_over();
        // Every sender but the ones the pool holds is gone after this, so
        // the loop ends when the last batch has arrived.
        self.encoded.0 = None;
        while let Some(batch) = crate::util::recv(&self.encoded.1) {
            self.done.extend(batch);
        }
        self.done.sort_unstable_by_key(|p| p.0);
    }
}

// ---- store -----------------------------------------------------------------

/// How a store takes part in the lock file.
pub enum Role {
    Reader(crate::lock::Pin),
    Writer(crate::lock::Writer),
}

pub struct Store {
    path: std::path::PathBuf,
    role: Role,
    src: Arc<Source>,
    pub sb: Super,
    pub dir: Directory,
    /// Element ID to block, one tree per element type, of runs: the key is
    /// the first ID of a run, the value the block of every ID from there to
    /// the next run. An ID that is not in the file may map to any block.
    pub idmaps: [Tree<Tile>; 3],
    /// Every relation member, and every way node that is not in the file,
    /// as `ref_key(member type, member ID, referrer type, referrer ID)`:
    /// what the spatial index cannot find.
    pub refs: Tree<()>,
    pub alloc: Allocator,
    /// Segments of the free-space journal, oldest first, with their
    /// committed bytes.
    journal: Vec<(Extent, u32)>,
    /// Bytes of the journal's records, which decide when to condense it.
    journal_bytes: u64,
    /// Bytes of the free-space snapshot.
    snapshot_len: u64,
    /// Size of a new journal segment (`MOSAIC_JOURNAL_SEGMENT`, for tests).
    pub segment_size: u64,
    /// Smallest journal that is condensed (`MOSAIC_JOURNAL_MIN`, for tests).
    pub journal_min: u64,
    pub sync: bool,
    /// Bytes written since open, by kind: blocks, ID map pages, tables.
    pub written: [u64; 3],
    /// Write calls since open.
    writes: AtomicU64,
    /// Fault injection for the crash test: abort in the middle of this
    /// write call (`MOSAIC_CRASH_AT_WRITE`).
    crash_at: u64,
    /// A new file not yet in place.
    pending: Option<Pending>,
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn crash_at_from_env() -> u64 {
    env_u64("MOSAIC_CRASH_AT_WRITE", 0)
}

/// For the crash test: a reader that has opened the file creates
/// `<MOSAIC_HOLD_READ>.held`, then waits (at most ten minutes) until
/// `MOSAIC_HOLD_READ` exists, so that writers can crash and recover while
/// it holds its generation.
fn hold_from_env() {
    let Some(go) = std::env::var_os("MOSAIC_HOLD_READ") else {
        return;
    };
    let mut held = go.clone();
    held.push(".held");
    std::fs::write(&held, b"").ok();
    let t0 = std::time::Instant::now();
    while !Path::new(&go).exists() && t0.elapsed().as_secs() < 600 {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// A file being built under a temporary name, renamed over its target by
/// the first commit. Dropped before that, it is removed.
struct Pending {
    tmp: std::path::PathBuf,
    target: std::path::PathBuf,
}

impl Pending {
    /// Move the file into place, and make the rename durable.
    fn persist(mut self, sync: bool) -> Result<()> {
        std::fs::rename(&self.tmp, &self.target).with_context(|| {
            format!("rename {} to {}", self.tmp.display(), self.target.display())
        })?;
        self.tmp.clear();
        if sync {
            let dir = match self.target.parent() {
                Some(d) if !d.as_os_str().is_empty() => d,
                _ => Path::new("."),
            };
            File::open(dir)
                .and_then(|d| d.sync_all())
                .with_context(|| format!("sync {}", dir.display()))?;
        }
        Ok(())
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if !self.tmp.as_os_str().is_empty() {
            std::fs::remove_file(&self.tmp).ok();
        }
    }
}

/// Open a new file for `Store::create`: under a temporary name next to the
/// target (the file a symbolic link names), so that a build that fails,
/// for example on a full disk, leaves a file that was there as it was.
/// Where no other file can be made (a directory that cannot be written),
/// the target itself is truncated, as before.
fn create_file(path: &Path) -> Result<(File, Option<Pending>)> {
    let target = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut name = target
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(format!(".{}.tmp", std::process::id()));
    let tmp = target.with_file_name(name);
    let open_tmp = || {
        OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&tmp)
    };
    let r = match open_tmp() {
        // Left by a process of the same ID that was killed.
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            std::fs::remove_file(&tmp).ok();
            open_tmp()
        }
        r => r,
    };
    match r {
        Ok(f) => {
            let pending = Pending { tmp, target };
            if let Ok(md) = std::fs::metadata(&pending.target) {
                f.set_permissions(md.permissions()).ok();
            }
            Ok((f, Some(pending)))
        }
        Err(e)
            if matches!(
                e.raw_os_error(),
                Some(libc::EACCES | libc::EPERM | libc::EROFS)
            ) =>
        {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)
                .with_context(|| format!("create {}", path.display()))?;
            Ok((f, None))
        }
        Err(e) => Err(e).with_context(|| format!("create {}", tmp.display())),
    }
}

impl Store {
    /// A new, empty file at `path`. Until the first commit it is written
    /// under a temporary name, and a file that was at `path` stays as it
    /// was; the first commit replaces it.
    pub fn create(path: &Path, target_weight: u32) -> Result<Store> {
        let (file, pending) = create_file(path)?;
        // Replacing the file is reuse of everything: not while anyone
        // reads. The lock is taken for the file that is there now, so that
        // this process's readers of it are seen; the first commit moves it
        // to the new file.
        let old = pending.as_ref().and_then(|_| File::open(path).ok());
        let w = crate::lock::Writer::acquire(path, old.as_ref().unwrap_or(&file))?;
        drop(old);
        if let Some(g) = w.oldest_reader()? {
            bail!(
                "{} is being read (generation {g}); not replacing it",
                path.display()
            );
        }
        file.set_len(0)
            .with_context(|| format!("truncate {}", path.display()))?;
        let alloc = Allocator::new(DATA_START / UNIT, 1);
        let src = Arc::new(Source::new(file, false)?);
        Ok(Store {
            path: path.to_path_buf(),
            role: Role::Writer(w),
            dir: Directory::new(Tree::empty(K_DIR_NODE, src.clone())),
            idmaps: [0, 1, 2].map(|_| Tree::empty(K_IDMAP_NODE, src.clone())),
            refs: Tree::empty(K_REFS_NODE, src.clone()),
            src,
            sb: Super {
                target_weight,
                file_end: DATA_START,
                refs_zmax: REFS_ALL,
                creator: creator(),
                ..Default::default()
            },
            alloc,
            journal: Vec::new(),
            journal_bytes: 0,
            snapshot_len: 0,
            segment_size: env_u64("MOSAIC_JOURNAL_SEGMENT", space::SEGMENT_SIZE),
            journal_min: env_u64("MOSAIC_JOURNAL_MIN", space::JOURNAL_MIN),
            sync: true,
            written: [0; 3],
            writes: AtomicU64::new(0),
            crash_at: crash_at_from_env(),
            pending,
        })
    }

    /// The newer of the two superblocks.
    fn read_super(file: &File, path: &Path) -> Result<Super> {
        let mut best: Option<Super> = None;
        for slot in 0..2u64 {
            let mut buf = vec![0u8; SB_SIZE as usize];
            if file.read_exact_at(&mut buf, slot * SB_SIZE).is_err() {
                continue;
            }
            // A slot with a good checksum that this reader does not
            // understand was written by a newer writer: refuse the file
            // rather than fall back to the other slot's older state.
            match Super::from_bytes(&buf) {
                Ok(sb) => {
                    if best.as_ref().is_none_or(|b| sb.generation > b.generation) {
                        best = Some(sb);
                    }
                }
                Err(SbError::Invalid) => {}
                Err(SbError::Prototype) => bail!(
                    "{} is a file of the Mosaic research prototype, which this version \
                     cannot read; build it again from the PBF",
                    path.display()
                ),
                Err(SbError::Major(m)) => bail!(
                    "{} is a Mosaic file of format version {m}; this program reads version {MAJOR}",
                    path.display()
                ),
                Err(SbError::Incompat(bits)) => bail!(
                    "{} uses format features this program does not know (incompat {bits:#x}); \
                     a newer version of mosaic is needed",
                    path.display()
                ),
            }
        }
        best.with_context(|| {
            format!(
                "{}: not a Mosaic file, or no valid superblock",
                path.display()
            )
        })
    }

    pub fn open(path: &Path, writable: bool) -> Result<Store> {
        let file = OpenOptions::new()
            .read(true)
            .write(writable)
            .open(path)
            .with_context(|| format!("open {}", path.display()))?;
        // A writer locks out other writers before it reads the superblock;
        // a reader pins the generation it reads.
        let (role, sb) = if writable {
            let w = crate::lock::Writer::acquire(path, &file)?;
            (Role::Writer(w), Store::read_super(&file, path)?)
        } else {
            let mut sb = None;
            let pin = crate::lock::Pin::new(path, &file, || {
                let s = Store::read_super(&file, path)?;
                let g = s.generation;
                sb = Some(s);
                Ok(g)
            })?;
            (Role::Reader(pin), sb.context("no superblock")?)
        };
        if writable && sb.ro_compat & !KNOWN_RO_COMPAT != 0 {
            bail!(
                "{} uses format features this program can read but not write (ro_compat {:#x})",
                path.display(),
                sb.ro_compat & !KNOWN_RO_COMPAT
            );
        }
        let mut src = Source::new(file, !writable)?;
        if !writable {
            src.bounds = Some(sb.file_end);
        }
        let src = Arc::new(src);
        let (droot, dheight) = sb.roots[ROOT_DIR];
        let dir = Directory::new(
            Tree::open(K_DIR_NODE, src.clone(), droot, dheight).context("directory")?,
        );
        let mut idmaps = Vec::with_capacity(3);
        for ty in 0..3 {
            let (r, h) = sb.roots[ROOT_IDMAP + ty];
            idmaps.push(Tree::open(K_IDMAP_NODE, src.clone(), r, h).context("ID map")?);
        }
        let (r, h) = sb.roots[ROOT_REFS];
        let refs = Tree::open(K_REFS_NODE, src.clone(), r, h).context("reference tree")?;
        let mut s = Store {
            path: path.to_path_buf(),
            role,
            src,
            sb,
            dir,
            idmaps: idmaps.try_into().map_err(|_| anyhow::anyhow!("ID maps"))?,
            refs,
            alloc: Allocator::default(),
            journal: Vec::new(),
            journal_bytes: 0,
            snapshot_len: 0,
            segment_size: env_u64("MOSAIC_JOURNAL_SEGMENT", space::SEGMENT_SIZE),
            journal_min: env_u64("MOSAIC_JOURNAL_MIN", space::JOURNAL_MIN),
            sync: true,
            written: [0; 3],
            writes: AtomicU64::new(0),
            crash_at: crash_at_from_env(),
            pending: None,
        };

        s.load_space()?;
        if !writable {
            hold_from_env();
        }
        Ok(s)
    }

    fn pwrite(&self, bytes: &[u8], off: u64) -> Result<()> {
        pwrite(&self.src, &self.writes, self.crash_at, bytes, off)
    }

    /// The free space: the snapshot, then the journal's records.
    fn load_space(&mut self) -> Result<()> {
        let snap = self.sb.root(ROOT_FREE);
        if snap.is_null() {
            bail!("no free-space snapshot");
        }
        let raw = self
            .read_table(snap, K_FREE)
            .context("free-space snapshot")?;
        self.snapshot_len = raw.len() as u64;
        let mut a = Allocator::load_snapshot(&raw)?;
        let mut segs: Vec<(Extent, u32, Vec<u8>)> = Vec::new();
        let (mut e, mut used) = (self.sb.root(ROOT_JOURNAL), self.sb.journal_used);
        // Segments are extents of the file and do not share space: a chain
        // that comes back to a segment, or holds more bytes than the file,
        // is damaged, and is not followed round and round.
        let mut seen = std::collections::HashSet::new();
        let mut total = 0u64;
        while !e.is_null() {
            total = total.saturating_add(e.len as u64);
            if used > e.len
                || e.off < DATA_START
                || e.off
                    .checked_add(e.len as u64)
                    .is_none_or(|x| x > self.sb.file_end)
                || total > self.sb.file_end
                || !seen.insert(e.off)
            {
                bail!("free-space journal: bad segment pointer");
            }
            let b = self.read_ext(Extent {
                off: e.off,
                len: used,
            })?;
            let (po, pl, pu) = space::parse_segment_header(&b)?;
            segs.push((e, used, b));
            e = Extent { off: po, len: pl };
            used = pu;
        }
        segs.reverse();
        self.journal_bytes = 0;
        for (_, _, b) in &segs {
            for r in space::records(b)? {
                a.replay(r)?;
                self.journal_bytes += r.len() as u64 + 12;
            }
        }
        self.journal = segs.into_iter().map(|(e, u, _)| (e, u)).collect();
        if a.end_units.checked_mul(UNIT) != Some(self.sb.file_end) {
            bail!(
                "free space ends at unit {}, the superblock says byte {}",
                a.end_units,
                self.sb.file_end
            );
        }
        // What the last commits released is free unless a reader still
        // uses a generation from before them.
        a.retire(self.retire_below()?);
        a.check().context("free space after the journal")?;
        a.committed(self.sb.generation);
        self.alloc = a;
        Ok(())
    }

    /// Write the free space as of this commit: a journal record, or a new
    /// snapshot when the journal has grown past twice the old one.
    fn commit_space(&mut self) -> Result<()> {
        let rec = space::frame(&self.alloc.record());
        let condense = self.sb.root(ROOT_FREE).is_null()
            || self.journal_bytes + rec.len() as u64
                > (2 * self.snapshot_len).max(self.journal_min);
        if condense {
            let old = self.sb.root(ROOT_FREE);
            self.release(old);
            for (e, _) in std::mem::take(&mut self.journal) {
                self.release(e);
            }
            self.journal_bytes = 0;
            // The snapshot describes the state after this commit, its own
            // extent included, so the space is taken before it is encoded.
            let units = (envelope::bound(self.alloc.snapshot_bound()) as u64).div_ceil(UNIT);
            let off = self.alloc.alloc(units);
            let mut b = envelope::wrap(K_FREE, &self.alloc.snapshot());
            if b.len() as u64 > units * UNIT {
                bail!("free-space snapshot larger than its reservation");
            }
            self.written[2] += b.len() as u64;
            self.snapshot_len = b.len() as u64;
            b.resize((units * UNIT) as usize, 0);
            self.pwrite(&b, off * UNIT)?;
            self.sb.roots[ROOT_FREE].0 = Extent {
                off: off * UNIT,
                len: (units * UNIT) as u32,
            };
            self.sb.roots[ROOT_JOURNAL].0 = Extent::default();
            self.sb.journal_used = 0;
            return Ok(());
        }
        let n = match self.journal.last() {
            Some(&(e, used)) if used as u64 + rec.len() as u64 <= e.len as u64 => {
                self.pwrite(&rec, e.off + used as u64)?;
                self.journal.last_mut().unwrap().1 += rec.len() as u32;
                rec.len()
            }
            _ => {
                // A new segment, whose allocation the record lists: it
                // grows by a few bytes for it.
                let need = (space::SEGMENT_HEADER + rec.len() + 64) as u64;
                let units = need.max(self.segment_size).div_ceil(UNIT);
                let off = self.alloc.alloc(units);
                let rec = space::frame(&self.alloc.record());
                if (space::SEGMENT_HEADER + rec.len()) as u64 > units * UNIT {
                    bail!("journal record larger than its segment");
                }
                let (po, pl, pu) = self
                    .journal
                    .last()
                    .map_or((0, 0, 0), |&(e, u)| (e.off, e.len, u));
                let mut b = space::segment_header(po, pl, pu).to_vec();
                b.extend_from_slice(&rec);
                self.pwrite(&b, off * UNIT)?;
                let e = Extent {
                    off: off * UNIT,
                    len: (units * UNIT) as u32,
                };
                self.journal.push((e, b.len() as u32));
                rec.len()
            }
        };
        self.journal_bytes += n as u64;
        self.written[2] += n as u64;
        let &(e, used) = self.journal.last().unwrap();
        self.sb.roots[ROOT_JOURNAL].0 = e;
        self.sb.journal_used = used;
        Ok(())
    }

    pub fn write_calls(&self) -> u64 {
        self.writes.load(Ordering::Relaxed)
    }

    pub fn file_len(&self) -> u64 {
        self.sb.file_end
    }

    /// Read an extent with pread.
    pub fn read_ext(&self, e: Extent) -> Result<Vec<u8>> {
        self.src.read(e)
    }

    /// An extent's bytes: borrowed from the mapping when there is one, read
    /// otherwise.
    pub fn bytes(&self, e: Extent) -> Result<std::borrow::Cow<'_, [u8]>> {
        self.src.bytes(e)
    }

    /// The bytes of the block at `addr`, checked to be that block: a block
    /// names its address in its header, so a stale or damaged directory
    /// entry is an error and not another block's elements.
    pub fn block(&self, addr: Tile, e: Extent) -> Result<std::borrow::Cow<'_, [u8]>> {
        let b = self.bytes(e)?;
        let named = crate::block::block_address(&b)
            .with_context(|| format!("block {addr:?} at {}", e.off))?;
        if named != addr.0 {
            bail!(
                "block at {} is {:?}, the directory expects {addr:?}",
                e.off,
                Tile(named)
            );
        }
        Ok(b)
    }

    /// A table's payload; an empty table if the extent is null.
    fn read_table(&self, e: Extent, kind: u8) -> Result<Vec<u8>> {
        if e.is_null() {
            return Ok(vec![0]);
        }
        let b = self.read_ext(e)?;
        let raw = envelope::unwrap(kind, &b)
            .with_context(|| format!("extent of {} bytes at {}", e.len, e.off))?;
        Ok(raw.into_owned())
    }

    /// Write bytes to newly allocated space.
    pub fn write_new(&mut self, bytes: &[u8], kind: usize) -> Result<Extent> {
        let e = Extent {
            off: 0,
            len: bytes.len() as u32,
        };
        let off = self.alloc.alloc(e.units()) * UNIT;
        self.pwrite(bytes, off)?;
        self.written[kind] += bytes.len() as u64;
        Ok(Extent {
            off,
            len: bytes.len() as u32,
        })
    }

    /// Write several extents contiguously at the end of the file (bulk
    /// build). Returns their extents in order.
    pub fn append_all(&mut self, parts: &[Vec<u8>]) -> Result<Vec<Extent>> {
        let mut buf = Vec::with_capacity(parts.iter().map(|p| p.len() + UNIT as usize).sum());
        let units: u64 = parts.iter().map(|p| (p.len() as u64).div_ceil(UNIT)).sum();
        let base = self.alloc.append(units) * UNIT;
        let mut out = Vec::with_capacity(parts.len());
        for p in parts {
            let off = base + buf.len() as u64;
            buf.extend_from_slice(p);
            let padded = buf.len().div_ceil(UNIT as usize) * UNIT as usize;
            buf.resize(padded, 0);
            out.push(Extent {
                off,
                len: p.len() as u32,
            });
            self.written[0] += p.len() as u64;
        }
        self.pwrite(&buf, base)?;
        Ok(out)
    }

    pub fn release(&mut self, e: Extent) {
        if !e.is_null() {
            self.alloc.release(e.off / UNIT, e.units());
        }
    }

    // ---- ID maps ---------------------------------------------------------

    /// The block of element `id`, or `Tile::ABSENT` if the map has nothing
    /// at or below it. For an ID that is not in the file, any block.
    pub fn idmap_get(&self, ty: usize, id: i64) -> Result<Tile> {
        if id < 0 {
            return Ok(Tile::ABSENT);
        }
        Ok(self.idmaps[ty]
            .floor(id as u128)?
            .map_or(Tile::ABSENT, |r| r.1))
    }

    /// Map `id` to `t`, splitting the run it is in and merging equal
    /// neighbours.
    pub fn idmap_set(&mut self, ty: usize, id: i64, t: Tile) -> Result<()> {
        check_id(id)?;
        let k = id as u128;
        let m = &mut self.idmaps[ty];
        let (start, old) = match m.floor(k)? {
            Some((s, v)) => (Some(s), v),
            None => (None, Tile::ABSENT),
        };
        if old == t {
            return Ok(());
        }
        // The IDs after `id` keep what they had.
        match m.next_after(k)? {
            // The next run starts right after `id`, or `id` was before any
            // run (absent IDs may go with it): merge it if it is the same.
            Some((nk, nv)) if nk == k + 1 || old == Tile::ABSENT => {
                if nv == t {
                    m.remove(nk)?;
                }
            }
            _ if old != Tile::ABSENT => {
                m.insert(k + 1, old)?;
            }
            _ => {}
        }
        // `id` itself: a run of its own, or the end of the run before.
        let before = if start == Some(k) {
            if k == 0 {
                None
            } else {
                m.floor(k - 1)?.map(|r| r.1)
            }
        } else {
            Some(old)
        };
        if before == Some(t) {
            m.remove(k)?;
        } else {
            m.insert(k, t)?;
        }
        Ok(())
    }

    // ---- references --------------------------------------------------------

    pub fn ref_insert(&mut self, mty: usize, mid: i64, rty: usize, rid: i64) -> Result<()> {
        self.refs.insert(ref_key(mty, mid, rty, rid)?, ())?;
        Ok(())
    }

    pub fn ref_remove(&mut self, mty: usize, mid: i64, rty: usize, rid: i64) -> Result<()> {
        self.refs.remove(ref_key(mty, mid, rty, rid)?)?;
        Ok(())
    }

    /// The relations that have the element as a member, and the ways that
    /// have it as a node while it is not in the file, as (type, ID).
    pub fn referrers_of(&self, mty: usize, mid: i64) -> Result<Vec<(usize, i64)>> {
        let lo = ref_key(mty, mid, 0, 0)?;
        Ok(self
            .refs
            .range(lo, lo + (1u128 << 64))?
            .into_iter()
            .map(|(k, _)| ref_parts(k).2)
            .collect())
    }

    /// Relations that have the relation `child` as a member.
    pub fn parents_of(&self, child: i64) -> Result<Vec<i64>> {
        Ok(self
            .referrers_of(REL, child)?
            .into_iter()
            .filter(|r| r.0 == REL)
            .map(|r| r.1)
            .collect())
    }

    /// A writer for the nodes of a bulk-loaded tree, written before the
    /// commit that makes them current; `kind` is the slot of `written` they
    /// count in. Call `finish` on it before the commit.
    pub fn node_writer(&mut self, kind: usize) -> TreeWriter<'_> {
        TreeWriter::new(
            &self.src,
            &mut self.alloc,
            &self.writes,
            self.crash_at,
            &mut self.written,
            kind,
        )
    }

    /// Every extent the current state uses, with a label, for the
    /// consistency check.
    pub fn live_extents(&self) -> Result<Vec<(Extent, &'static str)>> {
        let mut v: Vec<(Extent, &'static str)> = Vec::new();
        v.extend(self.dir.iter()?.into_iter().map(|d| (d.1, "block")));
        v.extend(
            self.dir
                .node_extents()?
                .into_iter()
                .map(|e| (e, "directory node")),
        );
        for m in &self.idmaps {
            v.extend(m.node_extents()?.into_iter().map(|e| (e, "ID map node")));
        }
        v.extend(
            self.refs
                .node_extents()?
                .into_iter()
                .map(|e| (e, "reference node")),
        );
        v.push((self.sb.root(ROOT_FREE), "free-space snapshot"));
        v.extend(self.journal.iter().map(|j| (j.0, "free-space journal")));
        v.retain(|e| !e.0.is_null());
        Ok(v)
    }

    // ---- commit ----------------------------------------------------------

    /// Make everything written since the last commit the current state.
    pub fn commit(&mut self) -> Result<()> {
        let gen = self
            .sb
            .generation
            .checked_add(1)
            .context("generation counter exhausted")?;
        // Every tree's nodes into one region.
        let mut w = TreeWriter::new(
            &self.src,
            &mut self.alloc,
            &self.writes,
            self.crash_at,
            &mut self.written,
            2,
        );
        self.dir.tree.commit(gen, &mut w)?;
        w.kind = 1;
        for m in &mut self.idmaps {
            m.commit(gen, &mut w)?;
        }
        w.kind = 2;
        self.refs.commit(gen, &mut w)?;
        w.finish()?;
        self.sb.roots[ROOT_DIR] = self.dir.root();
        for ty in 0..3 {
            self.sb.roots[ROOT_IDMAP + ty] = self.idmaps[ty].root();
        }
        self.sb.roots[ROOT_REFS] = self.refs.root();

        self.commit_space()?;

        self.sb.file_end = self.alloc.end_units * UNIT;
        self.sb.generation += 1;
        if self.sync {
            self.src.file.sync_data().context("sync data")?;
        }
        let slot = self.sb.generation % 2;
        self.pwrite(&self.sb.to_bytes(), slot * SB_SIZE)?;
        if self.sync {
            self.src.file.sync_data().context("sync superblock")?;
        }
        if let Some(p) = self.pending.take() {
            p.persist(self.sync)?;
            if let Role::Writer(w) = &self.role {
                w.rekey(&self.src.file)?;
            }
        }
        self.alloc.committed(self.sb.generation);
        let below = self.retire_below()?;
        self.alloc.retire(below);
        Ok(())
    }

    /// The bound for `Allocator::retire`: generations below it are no
    /// longer in use.
    fn retire_below(&self) -> Result<u64> {
        match &self.role {
            Role::Writer(w) => w.retire_below(self.sb.generation),
            Role::Reader(_) => Ok(self.sb.generation.saturating_add(1)),
        }
    }

    /// The oldest generation a reader uses (a writer's view).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn oldest_reader(&self) -> Result<Option<u64>> {
        match &self.role {
            Role::Writer(w) => w.oldest_reader(),
            Role::Reader(p) => Ok(Some(p.gen)),
        }
    }

    /// (generation, pid) of the file's registered readers.
    pub fn readers(&self) -> Result<Vec<(u64, u64)>> {
        crate::lock::readers(&self.path, &self.src.file)
    }

    /// Move a reader to the newest generation. Returns whether it changed.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn refresh(&mut self) -> Result<bool> {
        ensure!(
            matches!(self.role, Role::Reader(_)),
            "refresh is for readers"
        );
        if Store::read_super(&self.src.file, &self.path)?.generation == self.sb.generation {
            return Ok(false);
        }
        // The new store pins before the old one lets go.
        *self = Store::open(&self.path, false)?;
        Ok(true)
    }

    /// End of a read: an error if the reader was not registered in the
    /// lock file and a commit was made while it read, since the commit may
    /// have reused extents of its generation.
    pub fn finish_read(&self) -> Result<()> {
        if let Role::Reader(p) = &self.role {
            let newest = Store::read_super(&self.src.file, &self.path)?.generation;
            if !p.still_valid(newest) {
                bail!(
                    "{}: the file was changed while it was read (generation {} to {newest}), and no lock file \
                     could be used to hold the generation; repeat the read, or set MOSAIC_LOCK_DIR",
                    self.path.display(),
                    p.gen
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Damaged superblocks give errors, never panics; the checksum is
    /// usually made right again, so that the fields are read.
    #[test]
    fn damaged_superblocks_are_errors() {
        use crate::util::fuzz::{mutate, no_panic, Rng};
        let good = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/fixture-applied.mosaic"
        ))
        .unwrap();
        let mut rng = Rng(0x5b);
        for round in 0..20000 {
            let slot = &good[(round % 2) * SB_SIZE as usize..(round % 2 + 1) * SB_SIZE as usize];
            let mut bad = mutate(&mut rng, slot, 8);
            if round % 8 != 0 && bad.len() >= sb::HEADER_LEN + 4 {
                let n =
                    u32::from_le_bytes(bad[sb::HEADER_LEN..sb::HEADER_LEN + 4].try_into().unwrap())
                        as usize;
                if n + 8 <= bad.len() {
                    let h = xxh3_64(&bad[..n]);
                    bad[n..n + 8].copy_from_slice(&h.to_le_bytes());
                }
            }
            no_panic(&format!("superblock round {round}"), || {
                let _ = Super::from_bytes(&bad);
            });
        }
    }

    /// A damaged file is an error on opening or reading, never a panic.
    #[test]
    fn damaged_files_are_errors() {
        use crate::util::fuzz::{no_panic, Rng};
        let good = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/fixture-applied.mosaic"
        ))
        .unwrap();
        let dir = crate::util::TestDir::new(format!("mosaic-fuzz-file-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut rng = Rng(0xf11e);
        for round in 0..300 {
            let mut bad = good.clone();
            // Damage past the superblocks, where checksums do not hide it
            // from the opener: some bytes, or a run of them.
            for _ in 0..1 + rng.below(4) {
                let at = 2 * SB_SIZE as usize + rng.below(bad.len() - 2 * SB_SIZE as usize);
                let n = (1 + rng.below(64)).min(bad.len() - at);
                for x in &mut bad[at..at + n] {
                    *x = rng.next() as u8;
                }
            }
            let p = dir.join(format!("f{round}.mosaic"));
            std::fs::write(&p, &bad).unwrap();
            no_panic(&format!("file round {round}"), || {
                if let Ok(s) = Store::open(&p, false) {
                    let _ = crate::verify::verify_with(&s, 1 << 16);
                    let _ = crate::scan::digest_mosaic(&s, false);
                }
            });
            std::fs::remove_file(&p).ok();
            std::fs::remove_file(dir.join(format!("f{round}.mosaic.lock"))).ok();
        }
        std::fs::remove_dir_all(&dir).ok();
    }
    use std::collections::BTreeMap;

    #[test]
    fn page_set_get() {
        let mut p = Page::empty();
        let a = Tile::new(16, 100, 200);
        let b = Tile::new(16, 101, 200);
        assert!(p.set(10, a));
        assert!(p.set(11, a));
        assert!(p.set(12, b));
        assert!(!p.set(12, b));
        assert_eq!(p.get(9), Tile::ABSENT);
        assert_eq!(p.get(10), a);
        assert_eq!(p.get(11), a);
        assert_eq!(p.get(12), b);
        assert_eq!(p.get(13), Tile::ABSENT);
        assert_eq!(p.runs(), 4);
        assert!(p.set(11, b));
        assert_eq!(p.runs(), 4);
        assert!(p.set(10, b));
        assert_eq!(p.runs(), 3);
        let q = Page::decode(&p.encode()).unwrap();
        for off in [0, 9, 10, 11, 12, 13, 65535] {
            assert_eq!(p.get(off), q.get(off));
        }
        assert!(p.set(65535, a));
        assert!(p.set(0, Tile::NONE));
        let q = Page::decode(&p.encode()).unwrap();
        assert_eq!(q.get(0), Tile::NONE);
        assert_eq!(q.get(65535), a);
        assert_eq!(q.get(65534), Tile::ABSENT);
    }

    #[test]
    fn page_parts() {
        // Block addresses with part numbers survive the page codec, for
        // tiles and for ID groups.
        let t = Tile::new(3, 5, 6);
        let g = Tile::homeless(123_456_789);
        let mut p = Page::empty();
        p.set(5, t);
        p.set(6, t.with_part(1));
        p.set(7, t.with_part(65535));
        p.set(8, g.with_part(2));
        p.set(9, g);
        let q = Page::decode(&p.encode()).unwrap();
        for off in 0..12 {
            assert_eq!(p.get(off), q.get(off), "{off}");
        }
        assert_eq!(q.get(7).part(), 65535);
        assert_eq!(q.get(7).tile(), t);
        assert_eq!(q.get(8).tile(), g);

        // remap_runs replaces a run by one run or by several, and merges
        // equal neighbours.
        let p = Page {
            starts: vec![0, 100, 200, 300],
            codes: vec![t, g, t, Tile::ABSENT],
        };
        let q = p.remap_runs(|start, end, c, emit| {
            if c == g {
                // Cut in three, the last equal to what follows.
                emit(start, t.with_part(1));
                emit(start + 10, t.with_part(2));
                emit(end - 5, t);
            } else {
                emit(start, c);
            }
        });
        assert_eq!(q.starts, vec![0, 100, 110, 195, 300]);
        assert_eq!(q.get(99), t);
        assert_eq!(q.get(100), t.with_part(1));
        assert_eq!(q.get(194), t.with_part(2));
        assert_eq!(q.get(250), t);
        assert_eq!(q.get(300), Tile::ABSENT);
        // Everything mapped to one block leaves one run.
        assert_eq!(p.remap_runs(|start, _, _, emit| emit(start, g)).runs(), 1);
    }

    #[test]
    fn directory_keys_roundtrip_in_path_order() {
        let mut addrs = vec![
            Tile::ROOT,
            Tile::ROOT.with_part(7),
            Tile::new(1, 1, 0),
            Tile::new(8, 40, 90).with_part(65535),
            Tile::new(16, 65535, 65535),
            Tile::new(16, 12345, 54321).with_part(2),
            Tile::homeless(5_000_000_000),
            Tile::homeless(5_000_000_000).with_part(3),
            Tile::homeless(0),
        ];
        for z in 0..=16u8 {
            let n = 1u32 << z;
            addrs.push(Tile::new(z, n - 1, n / 2));
            addrs.push(Tile::new(z, n / 3, n - 1).with_part(z as u16));
        }
        for &a in &addrs {
            assert_eq!(dir_addr(dir_key(a)), a, "{a:?}");
        }
        // Key order is the order of the prototype's directory: path key,
        // zoom, part.
        let mut by_key = addrs.clone();
        by_key.sort_by_key(|&a| dir_key(a));
        let mut by_tuple = addrs.clone();
        by_tuple.sort_by_key(|&a| {
            let (k, z) = a.path_key();
            (k, z, a.part())
        });
        assert_eq!(by_key, by_tuple);
    }

    fn sample_super() -> Super {
        let mut sb = Super {
            generation: 7,
            file_end: 123 * UNIT,
            repl_seq: 7_404_200,
            repl_ts: 1_796_000_000,
            repl_url: "https://planet.openstreetmap.org/replication/minute".into(),
            bbox: BBox {
                min_lon: -1_245_000_000,
                min_lat: 325_000_000,
                max_lon: -1_141_000_000,
                max_lat: 420_000_000,
            },
            counts: [10, 20, 30],
            target_weight: 65536,
            refs_zmax: REFS_ALL,
            creator: creator(),
            incompat: INCOMPAT_NO_METADATA,
            ..Default::default()
        };
        sb.roots[ROOT_DIR] = (
            Extent {
                off: 8192,
                len: 100,
            },
            2,
        );
        sb.roots[ROOT_FREE] = (Extent { off: 8320, len: 64 }, 0);
        sb
    }

    #[test]
    fn superblock_roundtrip() {
        let sb = sample_super();
        let b = sb.to_bytes();
        assert_eq!(b.len(), SB_SIZE as usize);
        let r = Super::from_bytes(&b).unwrap();
        assert_eq!(format!("{sb:?}"), format!("{r:?}"));
        // Fields are appended only before the checksum, inside one slot.
        assert!(sb::LEN_1_0 + 8 <= SB_SIZE as usize);
        assert_eq!(KNOWN_COMPAT & KNOWN_RO_COMPAT & KNOWN_INCOMPAT, 0);
    }

    #[test]
    fn superblock_refusals() {
        let good = sample_super().to_bytes();
        // Any damaged byte inside the header makes the slot invalid, so a
        // torn write falls back to the other slot.
        for i in (0..sb::LEN_1_0 + 8).step_by(7) {
            let mut b = good.clone();
            b[i] ^= 0x20;
            assert!(Super::from_bytes(&b).is_err(), "byte {i}");
        }
        let mut proto = vec![0u8; SB_SIZE as usize];
        proto[..8].copy_from_slice(b"MOSAIC03");
        assert_eq!(Super::from_bytes(&proto).unwrap_err(), SbError::Prototype);

        // A newer major version or an unknown incompat bit refuses the
        // file, but only with a good checksum.
        let reseal = |mut b: Vec<u8>| {
            let h = xxh3_64(&b[..sb::LEN_1_0]);
            b[sb::LEN_1_0..sb::LEN_1_0 + 8].copy_from_slice(&h.to_le_bytes());
            b
        };
        let mut b = good.clone();
        b[sb::MAJOR..sb::MAJOR + 2].copy_from_slice(&2u16.to_le_bytes());
        assert_eq!(
            Super::from_bytes(&reseal(b)).unwrap_err(),
            SbError::Major(2)
        );
        let mut b = good.clone();
        b[sb::INCOMPAT..sb::INCOMPAT + 8].copy_from_slice(&(1u64 << 40).to_le_bytes());
        assert_eq!(
            Super::from_bytes(&reseal(b)).unwrap_err(),
            SbError::Incompat(1 << 40)
        );
        // A later minor version with a longer header still reads.
        let mut b = good.clone();
        let longer = sb::LEN_1_0 + 16;
        b[sb::MINOR..sb::MINOR + 2].copy_from_slice(&1u16.to_le_bytes());
        b[sb::HEADER_LEN..sb::HEADER_LEN + 4].copy_from_slice(&(longer as u32).to_le_bytes());
        b[sb::LEN_1_0..longer].fill(0xab);
        let h = xxh3_64(&b[..longer]);
        b[longer..longer + 8].copy_from_slice(&h.to_le_bytes());
        assert_eq!(Super::from_bytes(&b).unwrap().generation, 7);
    }

    #[test]
    fn open_refuses_unwritable_features() {
        let dir = crate::util::TestDir::new(format!("mosaic-rocompat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.mosaic");
        {
            let mut s = Store::create(&path, 65536).unwrap();
            s.sb.ro_compat = 1 << 9;
            s.commit().unwrap();
        }
        assert!(Store::open(&path, false).is_ok());
        let err = Store::open(&path, true).err().unwrap().to_string();
        assert!(err.contains("read but not write"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Live extents and free space tile the file, and survive a reopen.
    fn check_space(s: &Store) {
        let mut spans: Vec<(u64, u64)> = s
            .live_extents()
            .unwrap()
            .iter()
            .map(|(e, _)| (e.off / UNIT, e.units()))
            .chain(s.alloc.free_list())
            .collect();
        spans.sort_unstable();
        let mut at = DATA_START / UNIT;
        for (o, l) in spans {
            assert_eq!(o, at, "gap or overlap at unit {at}");
            at += l;
        }
        assert_eq!(at * UNIT, s.sb.file_end);
    }

    /// Found by review: a journal segment that named itself as the one
    /// before it was followed round and round, each time reading it again,
    /// until the count of segments passed the file's size in units.
    #[test]
    fn journal_cycles_are_errors() {
        let dir = crate::util::TestDir::new(format!("mosaic-cycle-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.mosaic");
        let mut s = Store::create(&path, 65536).unwrap();
        for i in 0..3 {
            let e = s.write_new(&[i as u8; 100], 0).unwrap();
            s.dir.set(Tile::new(16, i, 7), e).unwrap();
            s.commit().unwrap();
        }
        let (e, used) = (s.sb.root(ROOT_JOURNAL), s.sb.journal_used);
        assert!(!e.is_null());
        drop(s);
        use std::os::unix::fs::FileExt;
        let f = OpenOptions::new().write(true).open(&path).unwrap();
        f.write_all_at(&space::segment_header(e.off, e.len, used), e.off)
            .unwrap();
        drop(f);
        for writable in [false, true] {
            let err = format!("{:#}", Store::open(&path, writable).err().unwrap());
            assert!(err.contains("bad segment pointer"), "{err}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Found by review: a writer has no bounds on what it reads, and a
    /// damaged pointer of 4 GiB was allocated before the read failed.
    #[test]
    fn reads_past_the_file_are_refused_before_allocating() {
        let dir = crate::util::TestDir::new(format!("mosaic-bigread-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = Source::create(&dir.join("t")).unwrap();
        src.write_at(&[1; 100], DATA_START).unwrap();
        assert_eq!(
            src.read(Extent {
                off: DATA_START,
                len: 100
            })
            .unwrap(),
            vec![1; 100]
        );
        let err = src
            .read(Extent {
                off: DATA_START,
                len: u32::MAX,
            })
            .unwrap_err()
            .to_string();
        assert!(err.contains("past the end of the file"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn free_space_journal_across_reopens() {
        let dir = crate::util::TestDir::new(format!("mosaic-space-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.mosaic");
        let mut rng = 0x2545f4914f6cdd1du64;
        let mut next = move |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % n
        };
        let small = |s: &mut Store| {
            s.segment_size = 512;
            s.journal_min = 1024;
        };
        let mut s = Store::create(&path, 65536).unwrap();
        small(&mut s);
        let mut live: Vec<u32> = Vec::new();
        let mut serial = 0u32;
        let (mut rollovers, mut condenses) = (0, 0);
        for g in 0..300 {
            for _ in 0..next(12) {
                if live.is_empty() || next(3) > 0 {
                    let n = 1 + next(300) as usize;
                    let e = s.write_new(&vec![g as u8; n], 0).unwrap();
                    let t = Tile::new(16, serial, 7);
                    serial += 1;
                    s.dir.set(t, e).unwrap();
                    live.push(t.x());
                } else {
                    let x = live.swap_remove(next(live.len() as u64) as usize);
                    let e = s.dir.remove(Tile::new(16, x, 7)).unwrap().unwrap();
                    s.release(e);
                }
            }
            let (snap, head) = (s.sb.root(ROOT_FREE), s.sb.root(ROOT_JOURNAL));
            s.commit().unwrap();
            rollovers +=
                (s.sb.root(ROOT_JOURNAL) != head && !s.sb.root(ROOT_JOURNAL).is_null()) as u32;
            condenses += (s.sb.root(ROOT_FREE) != snap) as u32;
            check_space(&s);
            if next(5) == 0 {
                let before = (s.alloc.free_list(), s.alloc.end_units, s.journal.clone());
                drop(s);
                s = Store::open(&path, true).unwrap();
                small(&mut s);
                assert_eq!(
                    (s.alloc.free_list(), s.alloc.end_units, s.journal.clone()),
                    before,
                    "commit {g}"
                );
                check_space(&s);
                for &x in &live {
                    let e = s.dir.get(Tile::new(16, x, 7)).unwrap().unwrap();
                    assert!(s
                        .read_ext(e)
                        .unwrap()
                        .iter()
                        .all(|&b| b == s.read_ext(e).unwrap()[0]));
                }
            }
        }
        assert!(
            rollovers > 10 && condenses > 3,
            "rollovers {rollovers}, condenses {condenses}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `idmap_set` against a map of the IDs that were set: every set ID
    /// reads back, across commits and reopens, and no two neighbouring runs
    /// name the same block.
    #[test]
    fn idmap_runs_against_model() {
        let dir = crate::util::TestDir::new(format!("mosaic-idmap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.mosaic");
        let mut s = Store::create(&path, 65536).unwrap();
        s.commit().unwrap();
        let mut rng = 0x853c49e6748fea9bu64;
        let mut next = move |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % n
        };
        let tiles: Vec<Tile> = (0..6).map(|i| Tile::new(10, i, 3)).collect();
        let mut model: BTreeMap<i64, Tile> = BTreeMap::new();
        for round in 0..40 {
            for _ in 0..400 {
                let id = next(3000) as i64;
                let t = tiles[next(tiles.len() as u64) as usize];
                // Runs of consecutive IDs as well as scattered ones.
                let n = if next(4) == 0 { 1 + next(30) as i64 } else { 1 };
                for i in id..id + n {
                    s.idmap_set(WAY, i, t).unwrap();
                    model.insert(i, t);
                }
            }
            for (&id, &t) in &model {
                assert_eq!(s.idmap_get(WAY, id).unwrap(), t, "round {round}, id {id}");
            }
            s.commit().unwrap();
            if round % 4 == 3 {
                drop(s);
                s = Store::open(&path, true).unwrap();
            }
            for (&id, &t) in &model {
                assert_eq!(
                    s.idmap_get(WAY, id).unwrap(),
                    t,
                    "round {round}, id {id}, committed"
                );
            }
            let runs = s.idmaps[WAY].range(0, u128::MAX).unwrap();
            assert!(
                runs.windows(2).all(|w| w[0].1 != w[1].1),
                "neighbouring runs with one block"
            );
        }
        assert_eq!(s.idmap_get(NODE, 5).unwrap(), Tile::ABSENT);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn store_commit_reopen() {
        let dir = crate::util::TestDir::new(format!("mosaic-store-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.mosaic");
        {
            let mut s = Store::create(&path, 65536).unwrap();
            let e = s.write_new(b"hello block", 0).unwrap();
            s.dir.set(Tile::ROOT, e).unwrap();
            s.dir.set(Tile::new(8, 40, 90), e).unwrap();
            s.dir.set(Tile::new(8, 40, 90).with_part(3), e).unwrap();
            s.dir.set(Tile::new(9, 80, 180), e).unwrap();
            assert_eq!(s.dir.remove(Tile::new(9, 80, 180)).unwrap(), Some(e));
            s.idmap_set(NODE, 5_000_000_000, Tile::new(16, 5, 6))
                .unwrap();
            s.commit().unwrap();
            let e2 = s.write_new(b"second", 0).unwrap();
            let old = s.dir.set(Tile::ROOT, e2).unwrap();
            s.release(old.unwrap());
            s.commit().unwrap();
        }
        let s = Store::open(&path, true).unwrap();
        assert_eq!(s.sb.generation, 2);
        assert_eq!(s.dir.len(), 3);
        let t = Tile::new(8, 40, 90);
        assert_eq!(s.dir.part_count(t).unwrap(), 2);
        assert_eq!(
            s.dir
                .parts(t)
                .unwrap()
                .iter()
                .map(|p| p.0.part())
                .collect::<Vec<_>>(),
            vec![0, 3]
        );
        assert!(s.dir.is_root(t).unwrap() && !s.dir.is_root(Tile::new(9, 80, 180)).unwrap());
        assert!(s.dir.has_roots_below(Tile::ROOT).unwrap() && !s.dir.has_roots_below(t).unwrap());
        let e = s.dir.get(Tile::ROOT).unwrap().unwrap();
        assert_eq!(s.read_ext(e).unwrap(), b"second");
        assert_eq!(
            s.dir.root_of(Tile::new(16, 40 << 8, 90 << 8)).unwrap(),
            Tile::new(8, 40, 90)
        );
        assert_eq!(s.dir.root_of(Tile::new(16, 0, 0)).unwrap(), Tile::ROOT);
        assert_eq!(
            s.idmap_get(NODE, 5_000_000_000).unwrap(),
            Tile::new(16, 5, 6)
        );
        assert_eq!(s.idmap_get(WAY, 1).unwrap(), Tile::ABSENT);
        std::fs::remove_dir_all(&dir).ok();
    }
}
