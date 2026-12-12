//! Free space: the allocator, and how it is kept on disk.
//!
//! Space is counted in units of 32 bytes. A released extent is not reused
//! at once: it is *deferred*, stamped with the generation of the commit
//! that released it, because the superblock before that commit still
//! refers to it (and, once readers register, so may a reader). `retire`
//! makes the deferred extents of generations below a bound free.
//!
//! On disk the state is a *snapshot* (free extents, deferred extents, end
//! of the file) plus a *journal*: one record per commit since the
//! snapshot, holding what that commit allocated and released. Records are
//! appended to segments of about 64 KiB, each of which names the one
//! before it; the superblock names the newest segment and how many of its
//! bytes are committed. A commit therefore writes a few KiB about free
//! space, not the whole free list, and writes nothing that the current
//! superblock refers to. When the journal grows past twice the snapshot,
//! a commit writes a new snapshot instead and starts the journal over.
//!
//! ```text
//! snapshot = end:varint  retired_below:varint
//!            nfree:varint  (offset delta:varint  length:varint){nfree}
//!            ngroups:varint  (generation:varint  n:varint  (offset delta  length){n}){ngroups}
//! segment  = kind:u8=8  0:u8{3}  prev_used:u32  prev_offset:u64  prev_length:u32  0:u32
//!            checksum:u64  record*
//! record   = length:u32  payload  checksum:u64
//! payload  = generation:varint  retired_below:varint
//!            nalloc:varint  (offset delta  length){nalloc}
//!            nfree:varint   (offset delta  length){nfree}
//! ```
//!
//! Offsets and lengths are in units; offsets ascend in each list and are
//! coded as the difference from the previous one. The checksums are
//! XXH3-64: of the segment header's first 24 bytes, and of a record's
//! length and payload.
//!
//! Replaying a record: retire the deferred extents of generations below
//! `retired_below`, take the allocations out of the free space (or extend
//! the file), then defer the frees with the record's generation.

use crate::varint::{put_u, Rd};
use anyhow::{bail, ensure, Result};
use std::collections::{BTreeMap, BTreeSet};
use xxhash_rust::xxh3::xxh3_64;

/// Kind byte of a journal segment.
pub const K_SEGMENT: u8 = 8;
pub const SEGMENT_HEADER: usize = 32;
/// Size of a new journal segment unless a record needs more.
pub const SEGMENT_SIZE: u64 = 64 << 10;
/// The journal is condensed into a snapshot when it would grow past twice
/// the snapshot, but not before it reaches this size.
pub const JOURNAL_MIN: u64 = 1 << 20;

#[derive(Default, Debug, Clone, PartialEq)]
pub struct Allocator {
    free: BTreeMap<u64, u64>,
    by_len: BTreeSet<(u64, u64)>,
    /// Released extents by the generation of the commit that released them.
    deferred: BTreeMap<u64, Vec<(u64, u64)>>,
    /// Deferred extents of generations below this have been made free.
    retired_below: u64,
    pub end_units: u64,
    /// The generation of the commit in progress: what releases are stamped
    /// with.
    pub gen: u64,
    /// What the commit in progress allocated and released, for its record.
    allocs: Vec<(u64, u64)>,
    frees: Vec<(u64, u64)>,
    /// Set when space was made free that already was: the state on disk
    /// is damaged.
    overlap: bool,
}

impl Allocator {
    pub fn new(end_units: u64, gen: u64) -> Allocator {
        Allocator {
            end_units,
            gen,
            retired_below: gen,
            ..Default::default()
        }
    }

    fn insert_free(&mut self, mut off: u64, mut len: u64) {
        // Space freed twice: only a damaged snapshot or journal says so.
        // Inserting it would let two extents share space, so it is noted
        // and the loader refuses the state.
        let before = self
            .free
            .range(..off)
            .next_back()
            .is_some_and(|(&po, &pl)| po + pl > off);
        if before
            || self
                .free
                .range(off..off.saturating_add(len))
                .next()
                .is_some()
        {
            self.overlap = true;
            return;
        }
        if let Some((&po, &pl)) = self.free.range(..off).next_back() {
            if po + pl == off {
                self.free.remove(&po);
                self.by_len.remove(&(pl, po));
                off = po;
                len += pl;
            }
        }
        if let Some(&nl) = self.free.get(&(off + len)) {
            self.free.remove(&(off + len));
            self.by_len.remove(&(nl, off + len));
            len += nl;
        }
        self.free.insert(off, len);
        self.by_len.insert((len, off));
    }

    /// Best fit from the free space, else the end of the file. Not logged.
    fn take(&mut self, units: u64) -> u64 {
        if let Some(&(len, off)) = self.by_len.range((units, 0)..).next() {
            self.by_len.remove(&(len, off));
            self.free.remove(&off);
            if len > units {
                self.free.insert(off + units, len - units);
                self.by_len.insert((len - units, off + units));
            }
            return off;
        }
        let off = self.end_units;
        self.end_units += units;
        off
    }

    fn log_alloc(&mut self, off: u64, units: u64) {
        match self.allocs.last_mut() {
            Some(l) if l.0 + l.1 == off => l.1 += units,
            _ => self.allocs.push((off, units)),
        }
    }

    /// Space at the end of the file (the bulk build).
    pub fn append(&mut self, units: u64) -> u64 {
        let off = self.end_units;
        self.end_units += units;
        self.log_alloc(off, units);
        off
    }

    pub fn alloc(&mut self, units: u64) -> u64 {
        let off = self.take(units);
        self.log_alloc(off, units);
        off
    }

    /// Space for a region that is filled before it is known how much of it
    /// is used: `close_region` keeps the used part and gives the rest back.
    pub fn open_region(&mut self, units: u64) -> u64 {
        self.take(units)
    }

    pub fn close_region(&mut self, off: u64, units: u64, used: u64) {
        if used > 0 {
            self.log_alloc(off, used);
        }
        if used < units {
            // Never referenced: free at once.
            if off + units == self.end_units {
                self.end_units = off + used;
            } else {
                self.insert_free(off + used, units - used);
            }
        }
    }

    /// Release an extent: deferred until `retire` passes this commit.
    pub fn release(&mut self, off: u64, units: u64) {
        if units > 0 {
            self.deferred
                .entry(self.gen)
                .or_default()
                .push((off, units));
            self.frees.push((off, units));
        }
    }

    /// Make the deferred extents of generations below `below` free.
    pub fn retire(&mut self, below: u64) {
        if below <= self.retired_below {
            return;
        }
        let keep = self.deferred.split_off(&below);
        for (_, v) in std::mem::replace(&mut self.deferred, keep) {
            for (o, l) in v {
                self.insert_free(o, l);
            }
        }
        self.retired_below = below;
    }

    /// After a commit: later releases belong to the next one.
    pub fn committed(&mut self, gen: u64) {
        self.allocs.clear();
        self.frees.clear();
        self.gen = gen.saturating_add(1);
    }

    /// Free space, deferred extents included.
    pub fn free_units(&self) -> u64 {
        self.free
            .values()
            .fold(0u64, |a, &l| a.saturating_add(l))
            .saturating_add(self.deferred_units())
    }

    pub fn deferred_units(&self) -> u64 {
        self.deferred
            .values()
            .flatten()
            .fold(0u64, |a, d| a.saturating_add(d.1))
    }

    pub fn free_extents(&self) -> usize {
        self.free.len()
    }

    /// Free and deferred extents as (offset, length) in units, in file order.
    pub fn free_list(&self) -> Vec<(u64, u64)> {
        let mut v: Vec<(u64, u64)> = self.free.iter().map(|(&o, &l)| (o, l)).collect();
        v.extend(self.deferred.values().flatten());
        v.sort_unstable();
        v
    }

    /// An upper bound of the snapshot's encoded size.
    pub fn snapshot_bound(&self) -> usize {
        let n = self.free.len() + self.deferred.values().map(|v| v.len() + 1).sum::<usize>();
        (n + 4) * 20 + 40
    }

    pub fn snapshot(&self) -> Vec<u8> {
        let mut b = Vec::new();
        put_u(&mut b, self.end_units);
        put_u(&mut b, self.retired_below);
        put_list(&mut b, self.free.iter().map(|(&o, &l)| (o, l)).collect());
        put_u(&mut b, self.deferred.len() as u64);
        for (&g, v) in &self.deferred {
            put_u(&mut b, g);
            put_list(&mut b, v.clone());
        }
        b
    }

    /// The state a snapshot describes, ready to replay the journal after it.
    pub fn load_snapshot(b: &[u8]) -> Result<Allocator> {
        let mut rd = Rd::new(b);
        let mut a = Allocator::new(rd.get_u(), 0);
        a.retired_below = rd.get_u();
        for (o, l) in get_list(&mut rd)? {
            ensure!(
                o + l <= a.end_units,
                "free-space snapshot: extent past the end"
            );
            a.insert_free(o, l);
        }
        let n = rd.get_u();
        ensure!(
            n <= rd.remaining() as u64,
            "free-space snapshot: bad encoding"
        );
        for _ in 0..n {
            let g = rd.get_u();
            let v = get_list(&mut rd)?;
            ensure!(
                v.iter().all(|&(o, l)| o + l <= a.end_units),
                "free-space snapshot: extent past the end"
            );
            a.deferred.entry(g).or_default().extend(v);
        }
        ensure!(
            !rd.err && rd.pos() == b.len(),
            "free-space snapshot: bad encoding"
        );
        a.check()
            .map_err(|e| anyhow::anyhow!("free-space snapshot: {e}"))?;
        Ok(a)
    }

    /// No two extents, free or deferred, share space, and none lies past
    /// the end. What a snapshot and a journal say is checked with this once
    /// they are loaded: a damaged one could otherwise make the allocator
    /// give the same space to two extents.
    pub fn check(&self) -> Result<()> {
        let all = self.free_list();
        ensure!(
            !self.overlap && all.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0),
            "extents overlap"
        );
        ensure!(
            all.last().is_none_or(|&(o, l)| o + l <= self.end_units),
            "an extent lies past the end"
        );
        Ok(())
    }

    /// The journal record of the commit in progress.
    pub fn record(&self) -> Vec<u8> {
        let mut b = Vec::new();
        put_u(&mut b, self.gen);
        put_u(&mut b, self.retired_below);
        put_list(&mut b, self.allocs.clone());
        put_list(&mut b, self.frees.clone());
        b
    }

    pub fn replay(&mut self, b: &[u8]) -> Result<()> {
        let mut rd = Rd::new(b);
        let gen = rd.get_u();
        let below = rd.get_u();
        let allocs = get_list(&mut rd)?;
        let frees = get_list(&mut rd)?;
        ensure!(
            !rd.err && rd.pos() == b.len(),
            "free-space journal: bad record"
        );
        ensure!(
            gen >= self.gen && below <= gen && gen < u64::MAX,
            "free-space journal: records out of order"
        );
        self.gen = gen;
        self.retire(below);
        for (o, l) in allocs {
            self.take_range(o, l)?;
        }
        for (o, l) in frees {
            ensure!(
                o + l <= self.end_units,
                "free-space journal: release past the end"
            );
            let free_before = self
                .free
                .range(..o)
                .next_back()
                .is_some_and(|(&fo, &fl)| fo + fl > o);
            ensure!(
                !free_before && self.free.range(o..o + l).next().is_none(),
                "free-space journal: release of space that is free"
            );
            self.deferred.entry(gen).or_default().push((o, l));
        }
        ensure!(!self.overlap, "free-space journal: space freed twice");
        self.gen = gen + 1;
        Ok(())
    }

    /// Take a range that a record says was allocated: out of the free
    /// space, or past the end of the file.
    fn take_range(&mut self, mut off: u64, mut len: u64) -> Result<()> {
        while len > 0 {
            if off >= self.end_units {
                if off > self.end_units {
                    let e = self.end_units;
                    self.insert_free(e, off - e);
                }
                self.end_units = off + len;
                return Ok(());
            }
            let Some((&fo, &fl)) = self.free.range(..=off).next_back() else {
                bail!("free-space journal: allocation of space that is not free");
            };
            if fo + fl <= off {
                bail!("free-space journal: allocation of space that is not free");
            }
            self.free.remove(&fo);
            self.by_len.remove(&(fl, fo));
            if fo < off {
                self.insert_free(fo, off - fo);
            }
            let n = len.min(fo + fl - off);
            if off + n < fo + fl {
                self.insert_free(off + n, fo + fl - off - n);
            }
            off += n;
            len -= n;
        }
        Ok(())
    }
}

fn put_list(b: &mut Vec<u8>, mut v: Vec<(u64, u64)>) {
    v.sort_unstable();
    put_u(b, v.len() as u64);
    let mut p = 0;
    for (o, l) in v {
        put_u(b, o - p);
        put_u(b, l);
        p = o;
    }
}

fn get_list(rd: &mut Rd) -> Result<Vec<(u64, u64)>> {
    let n = rd.get_u();
    ensure!(
        !rd.err && n <= rd.remaining() as u64,
        "free space: bad list"
    );
    let mut v = Vec::with_capacity(n as usize);
    let mut p = 0u64;
    for _ in 0..n {
        p = p
            .checked_add(rd.get_u())
            .filter(|_| !rd.err)
            .ok_or_else(|| anyhow::anyhow!("free space: bad list"))?;
        let l = rd.get_u();
        ensure!(
            !rd.err && l > 0 && p.checked_add(l).is_some(),
            "free space: bad list"
        );
        v.push((p, l));
    }
    Ok(v)
}

/// Header of a new segment that follows the segment `prev` (offset and
/// length in bytes) of which `prev_used` bytes are committed.
pub fn segment_header(prev_off: u64, prev_len: u32, prev_used: u32) -> [u8; SEGMENT_HEADER] {
    let mut h = [0u8; SEGMENT_HEADER];
    h[0] = K_SEGMENT;
    h[4..8].copy_from_slice(&prev_used.to_le_bytes());
    h[8..16].copy_from_slice(&prev_off.to_le_bytes());
    h[16..20].copy_from_slice(&prev_len.to_le_bytes());
    let s = xxh3_64(&h[..24]);
    h[24..32].copy_from_slice(&s.to_le_bytes());
    h
}

/// The previous segment a segment names: (offset, length, committed bytes).
pub fn parse_segment_header(b: &[u8]) -> Result<(u64, u32, u32)> {
    ensure!(
        b.len() >= SEGMENT_HEADER,
        "free-space journal: segment truncated"
    );
    ensure!(
        b[0] == K_SEGMENT,
        "free-space journal: not a journal segment"
    );
    let s = u64::from_le_bytes(b[24..32].try_into()?);
    // The fuzz targets cannot forge checksums; they test what lies behind.
    ensure!(
        crate::util::skip_sums() || s == xxh3_64(&b[..24]),
        "free-space journal: segment header checksum mismatch"
    );
    Ok((
        u64::from_le_bytes(b[8..16].try_into()?),
        u32::from_le_bytes(b[16..20].try_into()?),
        u32::from_le_bytes(b[4..8].try_into()?),
    ))
}

/// A record framed for a segment.
pub fn frame(payload: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(payload.len() + 12);
    b.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    b.extend_from_slice(payload);
    let s = xxh3_64(&b);
    b.extend_from_slice(&s.to_le_bytes());
    b
}

/// The records of a segment's committed bytes, header included.
pub fn records(b: &[u8]) -> Result<Vec<&[u8]>> {
    let mut v = Vec::new();
    let mut at = SEGMENT_HEADER;
    while at < b.len() {
        ensure!(at + 4 <= b.len(), "free-space journal: record truncated");
        let n = u32::from_le_bytes(b[at..at + 4].try_into()?) as usize;
        let end = at + 4 + n;
        ensure!(end + 8 <= b.len(), "free-space journal: record truncated");
        let s = u64::from_le_bytes(b[end..end + 8].try_into()?);
        ensure!(
            crate::util::skip_sums() || s == xxh3_64(&b[at..end]),
            "free-space journal: record checksum mismatch"
        );
        v.push(&b[at + 4..end]);
        at = end + 8;
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    /// A damaged snapshot, segment or record gives an error, never a panic.
    #[test]
    fn damaged_free_space_is_an_error() {
        use crate::util::fuzz::{mutate, no_panic, Rng};
        let mut rng = Rng(0x5ace);
        let mut a = Allocator::new(1000, 1);
        let mut recs = Vec::new();
        for g in 1..20u64 {
            for _ in 0..5 {
                let o = a.alloc(1 + rng.below(50) as u64);
                if rng.below(2) == 0 {
                    a.release(o, 1);
                }
            }
            recs.push(a.record());
            a.committed(g);
            a.retire(g.saturating_sub(2));
        }
        let snap = a.snapshot();
        let mut seg = segment_header(320, 4096, 64).to_vec();
        for r in &recs {
            seg.extend(frame(r));
        }
        for round in 0..20000 {
            let which = round % 3;
            let good: &[u8] = match which {
                0 => &snap,
                1 => &seg,
                _ => &recs[rng.below(recs.len())],
            };
            let bad = mutate(&mut rng, good, 0);
            no_panic(&format!("free space round {round}"), || match which {
                0 => drop(Allocator::load_snapshot(&bad)),
                1 => {
                    let _ = parse_segment_header(&bad);
                    if let Ok(rs) = records(&bad) {
                        let mut b = Allocator::new(1000, 1);
                        for r in rs {
                            if b.replay(r).is_err() {
                                break;
                            }
                        }
                    }
                }
                _ => {
                    let mut b = Allocator::new(1000, 1);
                    let _ = b.replay(&bad);
                }
            });
        }
    }

    use super::*;

    #[test]
    fn deferred_until_retired() {
        let mut a = Allocator::new(10, 1);
        let x = a.alloc(5);
        let y = a.alloc(7);
        let z = a.alloc(3);
        assert_eq!((x, y, z), (10, 15, 22));
        a.release(y, 7);
        // Not reusable before the commit that released it is retired.
        assert_eq!(a.alloc(2), 25);
        a.committed(1);
        a.retire(2);
        assert_eq!(a.alloc(2), 15);
        assert_eq!(a.alloc(5), 17);
        a.release(x, 5);
        a.release(15, 2);
        a.committed(2);
        a.retire(3);
        assert_eq!(a.free_extents(), 1);
        assert_eq!(a.free_units(), 7);
    }

    #[test]
    fn regions_give_back_their_tail() {
        let mut a = Allocator::new(100, 1);
        let r = a.open_region(50);
        a.close_region(r, 50, 20);
        assert_eq!((r, a.end_units, a.free_units()), (100, 120, 0));
        let s = a.alloc(30);
        a.release(s, 30);
        a.committed(1);
        a.retire(2);
        let r = a.open_region(10);
        assert_eq!(r, 120);
        a.close_region(r, 10, 4);
        assert_eq!(a.free_list(), vec![(124, 26)]);
    }

    /// Random allocations, releases and commits; at every commit, the
    /// snapshot of the state and the snapshot plus the journal replayed
    /// from an earlier snapshot must give the same allocator.
    #[test]
    fn journal_replays_to_the_same_state() {
        let mut rng = 0x9e3779b97f4a7c15u64;
        let mut next = move |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % n
        };
        let mut a = Allocator::new(256, 1);
        let mut live: Vec<(u64, u64)> = Vec::new();
        let mut snap = a.snapshot();
        let mut snap_gen = 0;
        let mut journal: Vec<Vec<u8>> = Vec::new();
        for g in 1..400u64 {
            for _ in 0..next(20) {
                match next(3) {
                    0 | 1 => {
                        let n = 1 + next(40);
                        if next(4) == 0 {
                            let r = a.open_region(n + 30);
                            a.close_region(r, n + 30, n);
                            live.push((r, n));
                        } else {
                            live.push((a.alloc(n), n));
                        }
                    }
                    _ if !live.is_empty() => {
                        let (o, l) = live.swap_remove(next(live.len() as u64) as usize);
                        a.release(o, l);
                    }
                    _ => {}
                }
            }
            if next(10) == 0 {
                snap = a.snapshot();
                snap_gen = g;
                journal.clear();
            } else {
                journal.push(frame(&a.record()));
            }
            a.committed(g);
            a.retire(g + 1);
            // Replay from the last snapshot.
            let mut b = Allocator::load_snapshot(&snap).unwrap();
            b.gen = snap_gen + 1;
            for r in &journal {
                let mut seg = segment_header(0, 0, 0).to_vec();
                seg.extend_from_slice(r);
                for rec in records(&seg).unwrap() {
                    b.replay(rec).unwrap();
                }
            }
            b.retire(g + 1);
            b.gen = a.gen;
            assert_eq!(b, a, "generation {g}");
            // Live and free space tile the file.
            let mut all: Vec<(u64, u64)> = live.iter().copied().chain(a.free_list()).collect();
            all.sort_unstable();
            let mut at = 256;
            for (o, l) in all {
                assert_eq!(o, at, "generation {g}");
                at += l;
            }
            assert_eq!(at, a.end_units);
        }
    }

    #[test]
    fn damage_is_detected() {
        let mut a = Allocator::new(10, 1);
        a.alloc(4);
        a.release(10, 4);
        let mut seg = segment_header(123, 456, 78).to_vec();
        seg.extend_from_slice(&frame(&a.record()));
        assert_eq!(parse_segment_header(&seg).unwrap(), (123, 456, 78));
        for i in 0..seg.len() {
            let mut bad = seg.clone();
            bad[i] ^= 4;
            assert!(
                parse_segment_header(&bad).is_err() || records(&bad).is_err(),
                "flip at {i} went unnoticed"
            );
        }
        // A record allocating space that is in use fails to replay.
        let mut b = Allocator::new(20, 1);
        b.alloc(5);
        let mut d = Allocator::new(20, 1);
        d.end_units = 30;
        assert!(d.replay(&b.record()).is_err());
    }

    /// Inputs the fuzz target `free_space` failed on
    /// (fuzz/regressions/free_space): a snapshot, then a journal segment.
    /// What loads and replays passes the check, and then has no two
    /// extents in the same space.
    #[test]
    fn fuzz_regressions() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/fuzz/regressions/free_space");
        for f in std::fs::read_dir(dir).unwrap() {
            let p = f.unwrap().path();
            let data = std::fs::read(&p).unwrap();
            let n = (u16::from_le_bytes([data[0], data[1]]) as usize).min(data.len() - 2);
            let (snap, seg) = data[2..].split_at(n);
            let Ok(mut a) = Allocator::load_snapshot(snap) else {
                continue;
            };
            let replayed = records(seg).map(|r| r.into_iter().all(|r| a.replay(r).is_ok()));
            if replayed.is_ok_and(|ok| !ok) || a.check().is_err() {
                continue;
            }
            a.retire(a.gen);
            let l = a.free_list();
            assert!(l.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "{p:?}");
        }
    }

    /// Found by review: a snapshot or journal that made one extent free
    /// twice, or free and deferred at once, was loaded, and the allocator
    /// then gave the same space to two extents. Such a state is an error.
    #[test]
    fn space_free_twice_is_an_error() {
        let snap = |free: &[(u64, u64)], deferred: &[(u64, u64)]| {
            let mut b = Vec::new();
            put_u(&mut b, 100);
            put_u(&mut b, 1);
            put_list(&mut b, free.to_vec());
            put_u(&mut b, 1);
            put_u(&mut b, 5);
            put_list(&mut b, deferred.to_vec());
            b
        };
        assert!(Allocator::load_snapshot(&snap(&[(10, 5), (20, 5)], &[(40, 5)])).is_ok());
        for (free, deferred) in [
            (vec![(10, 5), (12, 5)], vec![]),
            (vec![(10, 5), (10, 2)], vec![]),
            (vec![(10, 5)], vec![(14, 3)]),
            (vec![], vec![(30, 5), (31, 1)]),
        ] {
            let err = Allocator::load_snapshot(&snap(&free, &deferred))
                .unwrap_err()
                .to_string();
            assert!(err.contains("overlap"), "{free:?} {deferred:?}: {err}");
        }
        // A record that releases space that is free.
        let mut a = Allocator::load_snapshot(&snap(&[(10, 5)], &[])).unwrap();
        let mut r = Allocator::new(100, 7);
        r.release(12, 2);
        let err = a.replay(&r.record()).unwrap_err().to_string();
        assert!(err.contains("release of space that is free"), "{err}");
        // Two records that release the same extent: once both are retired,
        // it would be free twice.
        let mut a = Allocator::load_snapshot(&snap(&[], &[])).unwrap();
        let mut r = Allocator::new(100, 7);
        r.release(50, 4);
        a.replay(&r.record()).unwrap();
        let mut r = Allocator::new(100, 8);
        r.retired_below = 1;
        r.release(51, 1);
        a.replay(&r.record()).unwrap();
        let r = Allocator::new(100, 9);
        let err = a.replay(&r.record()).unwrap_err().to_string();
        assert!(err.contains("freed twice"), "{err}");
    }
}
