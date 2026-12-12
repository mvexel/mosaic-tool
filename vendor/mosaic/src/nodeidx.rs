//! Lookup structures the conversion needs only while it runs: node ID to
//! coordinates, and the coordinates of ways that are relation members.
//!
//! The node index is a file of coordinates in node ID order, 8 bytes per
//! node, written as the nodes are read and then mapped, plus the set of node
//! IDs in memory. The position of an ID in the set is the position of its
//! coordinates in the file. The set takes at most 2 bytes per node and one
//! bit per ID where IDs are dense: about 1.7 GiB for a planet. The input
//! has to be sorted by ID.
//!
//! The coordinates are not compressed. A planet conversion needs most of
//! the 88 GB file in the page cache; cosmo's compact cache shows the same
//! data fits in about 6 bytes per node.

use crate::util::as_bytes;
use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// IDs per chunk of a `RankSet`, as a power of two.
const CHUNK_BITS: u32 = 16;
/// A chunk with more IDs than this is a bitmap.
const LIST_MAX: usize = 4096;

/// Chunk numbers below this are found by direct index, 4 bytes per chunk
/// number up to the highest in use: at most 16 MiB, for IDs below 2^38.
/// Chunks above it (rare, very large IDs) are found by binary search.
const DIRECT_CHUNKS: u64 = 1 << 22;

/// A set of non-negative IDs, filled in ascending order, that answers the
/// rank of a member: how many members are smaller. Chunks of 2^16 IDs are
/// stored as a sorted list of the low 16 bits, or as a bitmap with a
/// running count every 512 bits when they hold more than 4096 IDs.
#[derive(Default)]
pub struct RankSet {
    /// Per chunk number: its position in `chunks` plus one, or zero.
    index: Vec<u32>,
    /// Chunk number and position in `chunks` of the chunks numbered
    /// `DIRECT_CHUNKS` and above, ascending.
    far: Vec<(u64, u32)>,
    chunks: Vec<Chunk>,
    /// The chunk being filled.
    cur: u64,
    low: Vec<u16>,
    count: u64,
}

struct Chunk {
    /// Members of the set before this chunk.
    base: u64,
    body: Body,
}

enum Body {
    List(Box<[u16]>),
    /// 1024 words of bits; members before each group of 8 words.
    Bits(Box<[u64]>, Box<[u16]>),
}

impl RankSet {
    /// Add an ID larger than every ID added before.
    pub fn push(&mut self, id: u64) {
        let chunk = id >> CHUNK_BITS;
        if chunk != self.cur {
            self.seal();
            self.cur = chunk;
        }
        self.low.push(id as u16);
        self.count += 1;
    }

    /// Close the chunk being filled. Must be called before `rank`.
    pub fn seal(&mut self) {
        if self.low.is_empty() {
            return;
        }
        let base = self.count - self.low.len() as u64;
        let body = if self.low.len() > LIST_MAX {
            let mut words = vec![0u64; 1 << (CHUNK_BITS - 6)];
            for &l in &self.low {
                words[(l >> 6) as usize] |= 1 << (l & 63);
            }
            let mut before = Vec::with_capacity(words.len() / 8);
            let mut n = 0u32;
            for group in words.chunks(8) {
                // At most 65536 - 512 members precede the last group.
                before.push(n as u16);
                n += group.iter().map(|w| w.count_ones()).sum::<u32>();
            }
            Body::Bits(words.into_boxed_slice(), before.into_boxed_slice())
        } else {
            Body::List(self.low.as_slice().into())
        };
        self.chunks.push(Chunk { base, body });
        let slot = self.chunks.len() as u32;
        if self.cur < DIRECT_CHUNKS {
            let c = self.cur as usize;
            if self.index.len() <= c {
                self.index.resize(c + 1, 0);
            }
            self.index[c] = slot;
        } else {
            self.far.push((self.cur, slot));
        }
        self.low.clear();
    }

    #[inline]
    fn chunk(&self, id: i64) -> Option<&Chunk> {
        if id < 0 {
            return None;
        }
        let c = id as u64 >> CHUNK_BITS;
        let slot = if c < DIRECT_CHUNKS {
            *self.index.get(c as usize)?
        } else {
            let i = self.far.binary_search_by_key(&c, |f| f.0).ok()?;
            self.far[i].1
        };
        self.chunks.get((slot as usize).checked_sub(1)?)
    }

    /// Whether the set holds `id`.
    #[inline]
    pub fn contains(&self, id: i64) -> bool {
        let Some(chunk) = self.chunk(id) else {
            return false;
        };
        let low = id as u16;
        match &chunk.body {
            Body::List(l) => l.binary_search(&low).is_ok(),
            Body::Bits(words, _) => words[(low >> 6) as usize] & (1u64 << (low & 63)) != 0,
        }
    }

    #[inline]
    pub fn rank(&self, id: i64) -> Option<u64> {
        let chunk = self.chunk(id)?;
        let low = id as u16;
        match &chunk.body {
            Body::List(l) => l.binary_search(&low).ok().map(|i| chunk.base + i as u64),
            Body::Bits(words, before) => {
                let w = (low >> 6) as usize;
                let bit = 1u64 << (low & 63);
                if words[w] & bit == 0 {
                    return None;
                }
                let group = w >> 3;
                let mut n = before[group] as u32 + (words[w] & (bit - 1)).count_ones();
                for word in &words[group << 3..w] {
                    n += word.count_ones();
                }
                Some(chunk.base + n as u64)
            }
        }
    }

    /// Bytes of memory the set holds.
    pub fn bytes(&self) -> u64 {
        let bodies: usize = self
            .chunks
            .iter()
            .map(|c| match &c.body {
                Body::List(l) => l.len() * 2,
                Body::Bits(w, b) => w.len() * 8 + b.len() * 2,
            })
            .sum();
        (bodies
            + self.chunks.len() * std::mem::size_of::<Chunk>()
            + self.index.len() * 4
            + self.far.len() * 16) as u64
    }
}

pub struct NodeIndexWriter {
    set: RankSet,
    xy: BufWriter<File>,
    /// The coordinate file, reachable through this handle only.
    file: File,
    pub count: u64,
    last: i64,
    pub sorted: bool,
}

impl NodeIndexWriter {
    /// The coordinate file is named for the process and removed at once, so
    /// that builds that share a directory do not meet and a build that is
    /// killed leaves nothing behind.
    pub fn create(dir: &Path) -> Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = dir.join(format!(
            "mosaic-node-xy-{}-{}.tmp",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .with_context(|| format!("create {}", path.display()))?;
        std::fs::remove_file(&path).ok();
        Ok(NodeIndexWriter {
            set: RankSet::default(),
            xy: BufWriter::with_capacity(1 << 20, file.try_clone().context("node index")?),
            file,
            count: 0,
            last: -1,
            sorted: true,
        })
    }

    /// Add nodes. IDs must ascend over all calls; if they do not, `sorted`
    /// turns false and the index is of no use.
    pub fn append(&mut self, ids: &[i64], xy: &[[i32; 2]]) -> Result<()> {
        for &id in ids {
            if id < 0 {
                bail!("node {id}: negative IDs (as in files from editors such as JOSM) are not supported");
            }
            if id <= self.last {
                self.sorted = false;
            } else if self.sorted {
                self.set.push(id as u64);
            }
            self.last = id;
            self.count += 1;
        }
        self.xy
            .write_all(as_bytes(xy))
            .context("node index write")?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<NodeIndex> {
        self.set.seal();
        self.xy.flush().context("node index flush")?;
        drop(self.xy);
        let n = self.count as usize;
        let xy = if n == 0 {
            None
        } else {
            // SAFETY: the file has no name and is not modified after this
            // point.
            Some(unsafe { Mmap::map(&self.file) }.context("node index mmap")?)
        };
        Ok(NodeIndex {
            set: self.set,
            xy,
            n,
        })
    }
}

pub struct NodeIndex {
    set: RankSet,
    xy: Option<Mmap>,
    n: usize,
}

impl NodeIndex {
    fn xy(&self) -> &[[i32; 2]] {
        match &self.xy {
            // SAFETY: the mapping is page aligned and holds exactly n pairs
            // of i32.
            Some(m) => unsafe { std::slice::from_raw_parts(m.as_ptr() as *const [i32; 2], self.n) },
            None => &[],
        }
    }

    /// Coordinates of a node.
    #[inline]
    pub fn lookup(&self, id: i64) -> Option<(i32, i32)> {
        let p = self.xy().get(self.set.rank(id)? as usize)?;
        Some((p[0], p[1]))
    }

    /// Bytes of memory the ID set holds; the coordinates are a mapped file
    /// of 8 bytes per node.
    pub fn set_bytes(&self) -> u64 {
        self.set.bytes()
    }
}

/// Coordinates of the ways that some relation refers to, in way ID order.
#[derive(Default)]
pub struct WayGeoms {
    ids: Vec<i64>,
    ends: Vec<u64>,
    lon: Vec<i32>,
    lat: Vec<i32>,
}

impl WayGeoms {
    pub fn push(&mut self, id: i64, lon: &[i32], lat: &[i32]) {
        self.ids.push(id);
        self.lon.extend_from_slice(lon);
        self.lat.extend_from_slice(lat);
        self.ends.push(self.lon.len() as u64);
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, id: i64) -> Option<(&[i32], &[i32])> {
        let i = self.ids.binary_search(&id).ok()?;
        let s = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        let e = self.ends[i] as usize;
        Some((&self.lon[s..e], &self.lat[s..e]))
    }
}

/// Set of element IDs. Its size follows the number of IDs, not the
/// largest.
#[derive(Default)]
pub struct IdSet {
    set: RankSet,
}

impl IdSet {
    /// The set of the given IDs, which ascend strictly and are not negative.
    pub fn from_sorted(ids: &[i64]) -> IdSet {
        let mut set = RankSet::default();
        for &id in ids {
            set.push(id as u64);
        }
        set.seal();
        IdSet { set }
    }

    #[inline]
    pub fn contains(&self, id: i64) -> bool {
        self.set.contains(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index_of(dir: &Path, ids: &[i64]) -> NodeIndex {
        std::fs::create_dir_all(dir).unwrap();
        let mut w = NodeIndexWriter::create(dir).unwrap();
        let xy: Vec<[i32; 2]> = ids.iter().map(|&i| [i as i32, -(i as i32)]).collect();
        let cut = ids.len() / 3;
        w.append(&ids[..cut], &xy[..cut]).unwrap();
        w.append(&ids[cut..], &xy[cut..]).unwrap();
        assert!(w.sorted);
        w.finish().unwrap()
    }

    /// Every ID of the input is found with its own coordinates and no other
    /// ID is found, in sparse chunks, dense chunks and across empty ones.
    #[test]
    fn lookup_sparse_and_dense() {
        let dir = crate::util::TestDir::new(format!("mosaic-nodeidx-{}", std::process::id()));
        let mut ids: Vec<i64> = Vec::new();
        // A full chunk and a dense partial one (bitmaps).
        ids.extend(0..70_000);
        // Every third ID: 21845 per chunk, bitmaps with gaps.
        ids.extend((200_000..500_000).step_by(3));
        // A sparse stretch (lists), with a chunk of exactly LIST_MAX IDs.
        ids.extend((1_000_000..1_040_000).step_by(37));
        ids.extend((1 << 20..(1 << 20) + 2 * LIST_MAX as i64).step_by(2));
        // Far away, after many empty chunks, and the last ID of a chunk.
        ids.extend([1 << 33, (1 << 33) + 1, (1 << 34) - 1, 1 << 34]);
        let idx = index_of(&dir, &ids);
        for &id in &ids {
            assert_eq!(idx.lookup(id), Some((id as i32, -(id as i32))), "{id}");
        }
        let have: std::collections::HashSet<i64> = ids.iter().copied().collect();
        let mut absent = 0;
        for id in (-5..600_000)
            .chain(999_990..1_200_100)
            .chain((1 << 20) - 3..(1 << 20) + 9000)
            .chain((1 << 33) - 3..(1 << 33) + 3)
            .chain((1 << 34) - 3..(1 << 34) + 3)
            .chain([i64::MAX, i64::MIN, 1 << 40])
        {
            if !have.contains(&id) {
                assert_eq!(idx.lookup(id), None, "{id}");
                absent += 1;
            }
        }
        assert!(absent > 400_000);
        // Two bytes per ID at most, plus four per chunk number up to the last.
        assert!(idx.set_bytes() < 2 * ids.len() as u64 + (5 << 18));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn empty_and_unsorted() {
        let dir = crate::util::TestDir::new(format!("mosaic-nodeidx-e-{}", std::process::id()));
        let idx = index_of(&dir, &[]);
        assert_eq!(idx.lookup(0), None);
        let mut w = NodeIndexWriter::create(&dir).unwrap();
        w.append(&[5, 9, 9], &[[0, 0]; 3]).unwrap();
        assert!(!w.sorted);
        let mut w = NodeIndexWriter::create(&dir).unwrap();
        assert!(w.append(&[-1], &[[0, 0]]).is_err());
        // Node 0 is a valid first ID.
        let idx = index_of(&dir, &[0, 1, 65_536]);
        assert_eq!(idx.lookup(0), Some((0, 0)));
        assert_eq!(idx.lookup(65_536), Some((65_536, -65_536)));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// IDs past the direct index, up to 2^62 - 1, are found, and the memory
    /// follows the number of IDs, not the largest. Before, one node or member
    /// way near 2^62 made the build allocate 2^61 bytes and abort.
    #[test]
    fn very_large_ids() {
        let dir = crate::util::TestDir::new(format!("mosaic-nodeidx-l-{}", std::process::id()));
        let ids = [
            0,
            5,
            (1 << 40) - 1,
            1 << 40,
            (1 << 40) + 70_000,
            (1 << 48) + 5,
            (1 << 62) - 1,
        ];
        let idx = index_of(&dir, &ids);
        for &id in &ids {
            assert_eq!(idx.lookup(id), Some((id as i32, -(id as i32))), "{id}");
        }
        for id in [
            6,
            (1 << 40) + 1,
            (1 << 48) + 4,
            1 << 50,
            (1 << 62) - 2,
            i64::MAX,
        ] {
            assert_eq!(idx.lookup(id), None, "{id}");
        }
        assert!(idx.set_bytes() < 1 << 20, "{}", idx.set_bytes());
        let set = IdSet::from_sorted(&ids);
        assert!(ids.iter().all(|&id| set.contains(id)));
        assert!(!set.contains(6) && !set.contains((1 << 62) - 2) && !set.contains(-1));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Two builds that share a scratch directory keep their coordinates
    /// apart. Before, both wrote one file of a fixed name.
    #[test]
    fn two_writers_in_one_directory() {
        let dir = crate::util::TestDir::new(format!("mosaic-nodeidx-2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut a = NodeIndexWriter::create(&dir).unwrap();
        let mut b = NodeIndexWriter::create(&dir).unwrap();
        a.append(&[1, 2], &[[10, 10], [20, 20]]).unwrap();
        b.append(&[1, 2], &[[-10, -10], [-20, -20]]).unwrap();
        let (a, b) = (a.finish().unwrap(), b.finish().unwrap());
        assert_eq!(
            (a.lookup(2), b.lookup(2)),
            (Some((20, 20)), Some((-20, -20)))
        );
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            0,
            "scratch files left"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
