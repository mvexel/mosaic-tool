//! A persistent copy-on-write B+tree, the one structure behind every index
//! of the file that changes with the data.
//!
//! A tree maps `u128` keys to small values. Its nodes are extents in the
//! envelope of `envelope.rs`:
//!
//! ```text
//! node  = level:u8  gen:varint  count:varint  key{count}  entry{count}
//! leaf entry  = value (delta coded against the previous value of the node)
//! inner entry = child offset in units (signed delta)  length:varint
//!               generation:varint  entries below:varint
//! ```
//!
//! Level 0 is a leaf. Keys ascend strictly; each is coded against the
//! previous key of the node (the first against zero) as one LEB128 number
//! `d`: if the high 64 bits of the two keys are equal, `d = 2 × (difference
//! of the keys)`; otherwise `d = 2 × (difference of the high halves) + 1`,
//! followed by the low 64 bits of the key as a varint. In an inner node the key of a child is a
//! lower bound of the keys below it, and child `i` holds every key from its
//! own key up to the next child's; keys below the first child's key go to
//! the first child. An inner entry carries the generation of the commit
//! that wrote the child, so a reader that follows a pointer into space that
//! was reused since finds a node of another generation and stops, and the
//! number of entries below it, so a tree knows its size from its root.
//!
//! A commit merges the pending edits into the tree in one pass: it rewrites
//! the leaves that change, splits those that grow past the target size and
//! merges those that shrink below a quarter of it with a neighbour, and
//! rewrites the inner nodes on the paths to them. Nothing else is touched,
//! so a commit writes about one leaf and one path per changed key range,
//! whatever the size of the tree. Node size is the writer's choice; a
//! reader accepts any node up to `MAX_NODE` bytes.

use crate::envelope;
use crate::store::{Extent, Source, UNIT};
use crate::tile::{Tile, ZMAX};
use crate::varint::{put_i, put_u, Rd};
use anyhow::{bail, Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

/// Largest node a reader accepts, inflated.
pub const MAX_NODE: usize = 64 << 10;
/// Default target sizes of a node's payload, before compression.
pub const LEAF_TARGET: usize = 2048;
pub const INNER_TARGET: usize = 4096;
/// Target sizes of new trees: `MOSAIC_TREE_LEAF` (bytes) sets the leaf
/// target, inner nodes twice that; for measuring node sizes.
fn targets() -> (usize, usize) {
    static T: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        match std::env::var("MOSAIC_TREE_LEAF")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(l) if (64..=MAX_NODE / 2).contains(&l) => (l, 2 * l),
            _ => (LEAF_TARGET, INNER_TARGET),
        }
    })
}

/// Decoded leaves kept in memory per tree.
const CACHE_LEAVES: usize = 1 << 14;
/// Decoded inner nodes kept in memory per tree. Every lookup passes through
/// them, and there are few: a tree of a million leaves has about 5000.
const CACHE_INNER: usize = 1 << 16;

/// Decoded nodes by offset. Leaves and inner nodes are bounded apart, so
/// that a run of lookups over many leaves does not evict the inner nodes
/// every lookup needs.
struct NodeCache<V> {
    leaves: HashMap<u64, Arc<Node<V>>>,
    inner: HashMap<u64, Arc<Node<V>>>,
}

impl<V> NodeCache<V> {
    fn new() -> Self {
        NodeCache {
            leaves: HashMap::new(),
            inner: HashMap::new(),
        }
    }

    fn get(&self, off: &u64) -> Option<&Arc<Node<V>>> {
        self.inner.get(off).or_else(|| self.leaves.get(off))
    }

    fn insert(&mut self, off: u64, n: Arc<Node<V>>) {
        let (m, cap) = if n.level == 0 {
            (&mut self.leaves, CACHE_LEAVES)
        } else {
            (&mut self.inner, CACHE_INNER)
        };
        if m.len() >= cap {
            m.clear();
        }
        m.insert(off, n);
    }

    fn remove(&mut self, off: &u64) {
        self.leaves.remove(off);
        self.inner.remove(off);
    }
}

/// A value a tree stores. Values are delta coded against the previous value
/// of the same leaf.
pub trait Value: Copy + PartialEq + std::fmt::Debug + Send + Sync + 'static {
    fn zero() -> Self;
    fn put(&self, prev: &Self, b: &mut Vec<u8>);
    fn get(rd: &mut Rd, prev: &Self) -> Self;
}

impl Value for Extent {
    fn zero() -> Self {
        Extent::default()
    }
    fn put(&self, prev: &Self, b: &mut Vec<u8>) {
        put_i(b, (self.off / UNIT) as i64 - (prev.off / UNIT) as i64);
        put_u(b, self.len as u64);
    }
    fn get(rd: &mut Rd, prev: &Self) -> Self {
        let Some(off) = unit_offset((prev.off / UNIT) as i64, rd.get_i()) else {
            rd.err = true;
            return Extent::default();
        };
        let len = rd.get_u();
        if len > u32::MAX as u64 {
            rd.err = true;
        }
        Extent {
            off,
            len: len as u32,
        }
    }
}

/// The byte offset `units + delta` units into the file, if it is one.
fn unit_offset(units: i64, delta: i64) -> Option<u64> {
    units
        .checked_add(delta)
        .and_then(|u| u64::try_from(u).ok())
        .and_then(|u| u.checked_mul(UNIT))
}

/// A key with no value, for trees that are sets.
impl Value for () {
    fn zero() -> Self {}
    fn put(&self, _: &Self, _: &mut Vec<u8>) {}
    fn get(_: &mut Rd, _: &Self) -> Self {}
}

/// A block address: tiles of one leaf are mostly near one another, so the
/// zoom is written when it changes, and x and y as differences.
///
/// ```text
/// tile = flags:varint (bit 0: zoom follows, bit 1: part follows)  [zoom:u8]  [part:varint]
///        spatial: dx:zigzag dy:zigzag;  group tile: group:varint;  absent: nothing
/// ```
impl Value for Tile {
    fn zero() -> Self {
        Tile::ABSENT
    }
    fn put(&self, prev: &Self, b: &mut Vec<u8>) {
        let (z, part) = (self.z(), self.part());
        put_u(b, (((part != 0) as u64) << 1) | (z != prev.z()) as u64);
        if z != prev.z() {
            b.push(z);
        }
        if part != 0 {
            put_u(b, part as u64);
        }
        if self.is_spatial() {
            let (px, py) = if prev.is_spatial() {
                (prev.x() as i64, prev.y() as i64)
            } else {
                (0, 0)
            };
            put_i(b, self.x() as i64 - px);
            put_i(b, self.y() as i64 - py);
        } else if z != Tile::ABSENT.z() {
            put_u(b, self.group());
        }
    }
    fn get(rd: &mut Rd, prev: &Self) -> Self {
        let f = rd.get_u();
        let z = if f & 1 != 0 { rd.get_u8() } else { prev.z() };
        let part = if f & 2 != 0 { rd.get_u() } else { 0 };
        if f > 3 || part > u16::MAX as u64 {
            rd.err = true;
            return Tile::ABSENT;
        }
        let t = if z <= ZMAX {
            let (px, py) = if prev.is_spatial() {
                (prev.x() as i64, prev.y() as i64)
            } else {
                (0, 0)
            };
            let (x, y) = (px.wrapping_add(rd.get_i()), py.wrapping_add(rd.get_i()));
            if !(0..1 << z).contains(&x) || !(0..1 << z).contains(&y) {
                rd.err = true;
                return Tile::ABSENT;
            }
            Tile::new(z, x as u32, y as u32)
        } else if z == Tile::ABSENT.z() {
            Tile::ABSENT
        } else if z == Tile::NONE.z() {
            let g = rd.get_u();
            if g >> 32 != 0 {
                rd.err = true;
                return Tile::ABSENT;
            }
            Tile::non_spatial(z, g)
        } else {
            rd.err = true;
            return Tile::ABSENT;
        };
        t.with_part(part as u16)
    }
}

/// A key coded against the key before it (see the module comment).
fn put_key_after(b: &mut Vec<u8>, prev: u128, k: u128) {
    let (ph, kh) = (prev >> 64, k >> 64);
    if ph == kh {
        put_key(b, (k - prev) << 1);
    } else {
        put_key(b, ((kh - ph) << 1) | 1);
        put_u(b, k as u64);
    }
}

fn get_key_after(rd: &mut Rd, prev: u128) -> Option<u128> {
    let d = get_key(rd);
    if d & 1 == 0 {
        prev.checked_add(d >> 1)
    } else {
        let h = (prev >> 64).checked_add(d >> 1).filter(|&h| h >> 64 == 0)?;
        Some((h << 64) | rd.get_u() as u128)
    }
}

fn put_key(b: &mut Vec<u8>, mut v: u128) {
    while v >= 0x80 {
        b.push((v as u8) | 0x80);
        v >>= 7;
    }
    b.push(v as u8);
}

fn get_key(rd: &mut Rd) -> u128 {
    let mut v = 0u128;
    let mut shift = 0u32;
    loop {
        if shift > 126 {
            rd.err = true;
            return 0;
        }
        let x = rd.get_u8();
        if rd.err {
            return 0;
        }
        v |= ((x & 0x7f) as u128) << shift;
        if x < 0x80 {
            return v;
        }
        shift += 7;
    }
}

/// A pointer to a node: where it is, the commit that wrote it, and how
/// many entries lie below it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Child {
    pub ext: Extent,
    pub gen: u64,
    pub count: u64,
}

/// The keys a node may hold: from `lo` to below `hi` (no bound if None).
/// Child `j` of an inner node gets the range from its key (the parent's
/// `lo` for the first child) to the next child's key. Checking it on every
/// step down makes the nodes a tree: a node that two pointers share would
/// lie in two ranges that do not meet, so a damaged file cannot make a walk
/// visit one subtree again and again.
#[derive(Clone, Copy, Debug)]
pub struct KeyRange {
    lo: u128,
    hi: Option<u128>,
}

impl KeyRange {
    pub const ALL: KeyRange = KeyRange { lo: 0, hi: None };

    fn holds(&self, keys: &[u128]) -> bool {
        match (keys.first(), keys.last()) {
            (Some(&f), Some(&l)) => f >= self.lo && self.hi.is_none_or(|h| l < h),
            _ => true,
        }
    }
}

#[derive(Debug)]
struct Node<V> {
    level: u8,
    gen: u64,
    keys: Vec<u128>,
    vals: Vec<V>,
    kids: Vec<Child>,
}

impl<V: Value> Node<V> {
    fn count(&self) -> u64 {
        if self.level == 0 {
            self.keys.len() as u64
        } else {
            self.kids
                .iter()
                .fold(0u64, |a, c| a.saturating_add(c.count))
        }
    }

    /// The range of child `j`'s keys, in a node whose keys lie in `r`.
    fn child_range(&self, j: usize, r: KeyRange) -> KeyRange {
        KeyRange {
            lo: if j == 0 { r.lo } else { self.keys[j] },
            hi: self.keys.get(j + 1).copied().or(r.hi),
        }
    }

    fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(LEAF_TARGET + 64);
        b.push(self.level);
        put_u(&mut b, self.gen);
        put_u(&mut b, self.keys.len() as u64);
        let mut p = 0u128;
        for &k in &self.keys {
            put_key_after(&mut b, p, k);
            p = k;
        }
        if self.level == 0 {
            let mut p = V::zero();
            for v in &self.vals {
                v.put(&p, &mut b);
                p = *v;
            }
        } else {
            let mut p = 0i64;
            for c in &self.kids {
                let u = (c.ext.off / UNIT) as i64;
                put_i(&mut b, u - p);
                p = u;
                put_u(&mut b, c.ext.len as u64);
                put_u(&mut b, c.gen);
                put_u(&mut b, c.count);
            }
        }
        b
    }

    fn decode(b: &[u8]) -> Result<Node<V>> {
        let mut rd = Rd::new(b);
        let level = rd.get_u8();
        let gen = rd.get_u();
        let n = rd.get_u() as usize;
        if rd.err || n > b.len() || level > 32 {
            bail!("tree node: bad header");
        }
        let mut keys = Vec::with_capacity(n);
        let mut p = 0u128;
        for _ in 0..n {
            let k = get_key_after(&mut rd, p).context("tree node: key overflow")?;
            if !keys.is_empty() && k <= p {
                bail!("tree node: keys not ascending");
            }
            keys.push(k);
            p = k;
        }
        let (mut vals, mut kids) = (Vec::new(), Vec::new());
        if level == 0 {
            vals.reserve(n);
            let mut p = V::zero();
            for _ in 0..n {
                p = V::get(&mut rd, &p);
                vals.push(p);
            }
        } else {
            kids.reserve(n);
            let mut p = 0i64;
            for _ in 0..n {
                let d = rd.get_i();
                let off = unit_offset(p, d).context("tree node: bad child offset")?;
                p += d;
                let len = rd.get_u();
                if len > u32::MAX as u64 {
                    bail!("tree node: bad child length");
                }
                kids.push(Child {
                    ext: Extent {
                        off,
                        len: len as u32,
                    },
                    gen: rd.get_u(),
                    count: rd.get_u(),
                });
            }
            if n == 0 {
                bail!("tree node: inner node without children");
            }
        }
        if rd.err {
            bail!("tree node truncated");
        }
        Ok(Node {
            level,
            gen,
            keys,
            vals,
            kids,
        })
    }
}

/// Decode `b` as a node of each kind of value, and step into each child,
/// for the fuzz targets.
#[cfg(fuzzing)]
pub fn fuzz_node(b: &[u8]) {
    fn one<V: Value>(b: &[u8]) {
        if let Ok(n) = Node::<V>::decode(b) {
            let _ = n.count();
            let mut r = KeyRange::ALL;
            for j in 0..n.kids.len() {
                r = n.child_range(j, r);
                let _ = r.holds(&n.keys);
            }
            let _ = Node::<V>::decode(&n.encode());
        }
    }
    one::<Extent>(b);
    one::<Tile>(b);
    one::<()>(b);
}

/// Where a commit writes nodes and where it gives back the ones it
/// replaces.
pub trait NodeWriter {
    fn write(&mut self, bytes: &[u8]) -> Result<Extent>;
    fn release(&mut self, e: Extent);
}

/// One tree: what is committed, and the edits since.
pub struct Tree<V: Value> {
    kind: u8,
    src: Arc<Source>,
    root: Option<Child>,
    /// Levels: 0 for an empty tree, 1 for a tree that is one leaf.
    height: u8,
    overlay: BTreeMap<u128, Option<V>>,
    len: u64,
    cache: Mutex<NodeCache<V>>,
    /// Nodes written by the commit in progress, kept until it ends: the
    /// writer may not have put them on disk yet, and the commit reads some
    /// of them back (to merge them, or when the root shrinks to one child).
    /// A commit writes a few MB of nodes at most.
    fresh: Mutex<HashMap<u64, Arc<Node<V>>>>,
    pub leaf_target: usize,
    pub inner_target: usize,
}

impl<V: Value> Tree<V> {
    /// An empty tree, stored in extents of envelope kind `kind`.
    pub fn empty(kind: u8, src: Arc<Source>) -> Tree<V> {
        Tree {
            kind,
            src,
            root: None,
            height: 0,
            overlay: BTreeMap::new(),
            len: 0,
            cache: Mutex::new(NodeCache::new()),
            fresh: Mutex::new(HashMap::new()),
            leaf_target: targets().0,
            inner_target: targets().1,
        }
    }

    /// The tree whose root is `root`, `height` levels high. Reads the root
    /// and nothing else.
    pub fn open(kind: u8, src: Arc<Source>, root: Extent, height: u8) -> Result<Tree<V>> {
        let mut t = Tree::empty(kind, src);
        if root.is_null() {
            if height != 0 {
                bail!(
                    "{}: empty root with height {height}",
                    envelope::kind_name(kind)
                );
            }
            return Ok(t);
        }
        let node = t.load(root)?;
        if node.level as usize + 1 != height as usize {
            bail!(
                "{}: root is level {}, the superblock says height {height}",
                envelope::kind_name(kind),
                node.level
            );
        }
        t.root = Some(Child {
            ext: root,
            gen: node.gen,
            count: node.count(),
        });
        t.len = node.count();
        t.height = height;
        Ok(t)
    }

    /// The root and the height, for the superblock.
    pub fn root(&self) -> (Extent, u8) {
        (self.root.map(|c| c.ext).unwrap_or_default(), self.height)
    }

    /// Entries, edits included.
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_dirty(&self) -> bool {
        !self.overlay.is_empty()
    }

    fn load(&self, e: Extent) -> Result<Arc<Node<V>>> {
        if let Some(n) = self
            .cache
            .lock()
            .map_err(|_| anyhow::anyhow!("tree cache"))?
            .get(&e.off)
        {
            return Ok(n.clone());
        }
        let b = self.src.bytes(e)?;
        let raw = envelope::unwrap_max(self.kind, &b, MAX_NODE)
            .with_context(|| format!("tree node of {} bytes at {}", e.len, e.off))?;
        let node = Arc::new(Node::decode(&raw).with_context(|| format!("tree node at {}", e.off))?);
        self.cache
            .lock()
            .map_err(|_| anyhow::anyhow!("tree cache"))?
            .insert(e.off, node.clone());
        Ok(node)
    }

    fn lock_fresh(&self) -> Result<std::sync::MutexGuard<'_, HashMap<u64, Arc<Node<V>>>>> {
        self.fresh.lock().map_err(|_| anyhow::anyhow!("tree cache"))
    }

    /// The node a pointer names, checked to be the one that was written
    /// there: same generation, same level, keys within `within`.
    fn node(&self, c: &Child, level: u8, within: KeyRange) -> Result<Arc<Node<V>>> {
        let n = self.node_unchecked(c, level)?;
        if !within.holds(&n.keys) {
            bail!(
                "{}: node at {} holds keys outside the range its parent gives it",
                envelope::kind_name(self.kind),
                c.ext.off
            );
        }
        Ok(n)
    }

    fn node_unchecked(&self, c: &Child, level: u8) -> Result<Arc<Node<V>>> {
        if c.gen != 0 {
            if let Some(n) = self.lock_fresh()?.get(&c.ext.off) {
                if n.gen == c.gen {
                    return Ok(n.clone());
                }
            }
        }
        let mut n = self.load(c.ext)?;
        if n.gen != c.gen || n.level != level {
            // The cache may hold what was there before the space was reused
            // by this process: read it again.
            self.cache
                .lock()
                .map_err(|_| anyhow::anyhow!("tree cache"))?
                .remove(&c.ext.off);
            n = self.load(c.ext)?;
        }
        if n.gen != c.gen || n.level != level {
            bail!(
                "{}: node at {} is of generation {} level {}, its parent expects {} level {level}; \
                 the space was reused under this reader",
                envelope::kind_name(self.kind),
                c.ext.off,
                n.gen,
                n.level,
                c.gen
            );
        }
        Ok(n)
    }

    fn committed_get(&self, key: u128) -> Result<Option<V>> {
        let Some(mut c) = self.root else {
            return Ok(None);
        };
        let mut level = self.height - 1;
        let mut r = KeyRange::ALL;
        loop {
            let n = self.node(&c, level, r)?;
            if level == 0 {
                return Ok(n.keys.binary_search(&key).ok().map(|i| n.vals[i]));
            }
            let i = n.keys.partition_point(|&k| k <= key).saturating_sub(1);
            c = n.kids[i];
            r = n.child_range(i, r);
            level -= 1;
        }
    }

    pub fn get(&self, key: u128) -> Result<Option<V>> {
        match self.overlay.get(&key) {
            Some(v) => Ok(*v),
            None => self.committed_get(key),
        }
    }

    /// Set `key`; returns what it held.
    pub fn insert(&mut self, key: u128, v: V) -> Result<Option<V>> {
        let prev = self.get(key)?;
        if prev.is_none() {
            self.len += 1;
        }
        self.overlay.insert(key, Some(v));
        Ok(prev)
    }

    /// Remove `key`; returns what it held.
    pub fn remove(&mut self, key: u128) -> Result<Option<V>> {
        let prev = self.get(key)?;
        if prev.is_some() {
            self.len = self.len.saturating_sub(1);
            self.overlay.insert(key, None);
        }
        Ok(prev)
    }

    /// Committed entries with `lo <= key < hi`, at most `limit`.
    fn committed_range(
        &self,
        c: &Child,
        level: u8,
        r: KeyRange,
        lo: u128,
        hi: u128,
        limit: usize,
        out: &mut Vec<(u128, V)>,
    ) -> Result<()> {
        let n = self.node(c, level, r)?;
        if level == 0 {
            let mut i = n.keys.partition_point(|&k| k < lo);
            while i < n.keys.len() && n.keys[i] < hi && out.len() < limit {
                out.push((n.keys[i], n.vals[i]));
                i += 1;
            }
            return Ok(());
        }
        let start = n.keys.partition_point(|&k| k <= lo).saturating_sub(1);
        for j in start..n.keys.len() {
            if n.keys[j] >= hi || out.len() >= limit {
                break;
            }
            self.committed_range(
                &n.kids[j],
                level - 1,
                n.child_range(j, r),
                lo,
                hi,
                limit,
                out,
            )?;
        }
        Ok(())
    }

    /// Entries with `lo <= key < hi` in key order, edits included, at most
    /// `limit`.
    pub fn range_limit(&self, lo: u128, hi: u128, limit: usize) -> Result<Vec<(u128, V)>> {
        if lo >= hi || limit == 0 {
            return Ok(Vec::new());
        }
        let edits = self.overlay.range(lo..hi);
        // Each edit can hide at most one committed entry.
        let hidden = if self.root.is_some() {
            edits.clone().count()
        } else {
            0
        };
        let mut base = Vec::new();
        if let Some(r) = self.root {
            self.committed_range(
                &r,
                self.height - 1,
                KeyRange::ALL,
                lo,
                hi,
                limit.saturating_add(hidden),
                &mut base,
            )?;
        }
        let mut out = Vec::with_capacity(base.len().min(limit));
        let mut a = base.into_iter().peekable();
        let mut b = edits.peekable();
        while out.len() < limit {
            let take_a = match (a.peek(), b.peek()) {
                (None, None) => break,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (Some(x), Some(y)) => x.0 < *y.0,
            };
            if take_a {
                out.extend(a.next());
            } else {
                let (k, v) = b.next().map(|(k, v)| (*k, *v)).context("tree range")?;
                if a.peek().is_some_and(|x| x.0 == k) {
                    a.next();
                }
                if let Some(v) = v {
                    out.push((k, v));
                }
            }
        }
        Ok(out)
    }

    pub fn range(&self, lo: u128, hi: u128) -> Result<Vec<(u128, V)>> {
        self.range_limit(lo, hi, usize::MAX)
    }

    /// Extents of every committed node.
    /// The greatest key at or below `key`, edits included.
    pub fn floor(&self, key: u128) -> Result<Option<(u128, V)>> {
        let committed = |k: u128| -> Result<Option<(u128, V)>> {
            match self.root {
                Some(r) => self.floor_in(&r, self.height - 1, KeyRange::ALL, k),
                None => Ok(None),
            }
        };
        // Edits at or below `key`, newest key first, merged with the
        // committed floor. A removed edit only hides the committed entry
        // with its key, so the tree is searched again only then.
        let mut c = committed(key)?;
        for (&ok, &ov) in self.overlay.range(..=key).rev() {
            match c {
                Some((ck, _)) if ok < ck => break,
                Some((ck, _)) if ok == ck => match ov {
                    Some(v) => return Ok(Some((ok, v))),
                    None if ok == 0 => return Ok(None),
                    None => c = committed(ok - 1)?,
                },
                _ => {
                    if let Some(v) = ov {
                        return Ok(Some((ok, v)));
                    }
                }
            }
        }
        Ok(c)
    }

    fn floor_in(&self, c: &Child, level: u8, r: KeyRange, k: u128) -> Result<Option<(u128, V)>> {
        let n = self.node(c, level, r)?;
        let i = n.keys.partition_point(|&x| x <= k);
        if level == 0 {
            return Ok(i.checked_sub(1).map(|i| (n.keys[i], n.vals[i])));
        }
        // A child's key is a lower bound of its keys, so the floor is in the
        // last child whose key is at or below `k`, or, if that child holds
        // nothing at or below `k`, in the one before. Keys below the first
        // child's key are in the first child.
        for j in (0..i.max(1)).rev() {
            if let Some(r) = self.floor_in(&n.kids[j], level - 1, n.child_range(j, r), k)? {
                return Ok(Some(r));
            }
        }
        Ok(None)
    }

    /// The least key above `key`, edits included.
    pub fn next_after(&self, key: u128) -> Result<Option<(u128, V)>> {
        if key == u128::MAX {
            return Ok(None);
        }
        let committed = |k: u128| -> Result<Option<(u128, V)>> {
            match self.root {
                Some(r) => self.ceil_in(&r, self.height - 1, KeyRange::ALL, k),
                None => Ok(None),
            }
        };
        // As `floor`, upwards.
        let mut c = committed(key + 1)?;
        for (&ok, &ov) in self.overlay.range(key + 1..) {
            match c {
                Some((ck, _)) if ok > ck => break,
                Some((ck, _)) if ok == ck => match ov {
                    Some(v) => return Ok(Some((ok, v))),
                    None if ok == u128::MAX => return Ok(None),
                    None => c = committed(ok + 1)?,
                },
                _ => {
                    if let Some(v) = ov {
                        return Ok(Some((ok, v)));
                    }
                }
            }
        }
        Ok(c)
    }

    /// The least committed key at or above `k`.
    fn ceil_in(&self, c: &Child, level: u8, r: KeyRange, k: u128) -> Result<Option<(u128, V)>> {
        let n = self.node(c, level, r)?;
        if level == 0 {
            let i = n.keys.partition_point(|&x| x < k);
            return Ok(n.keys.get(i).map(|&key| (key, n.vals[i])));
        }
        // The child that would hold `k`, then the ones after it, whose keys
        // are all above `k`: the first of them that holds anything.
        let i = n.keys.partition_point(|&x| x <= k).max(1) - 1;
        for j in i..n.kids.len() {
            if let Some(r) = self.ceil_in(&n.kids[j], level - 1, n.child_range(j, r), k)? {
                return Ok(Some(r));
            }
        }
        Ok(None)
    }

    /// Make a tree that a `BulkLoader` wrote this tree's content. The tree
    /// must be empty and have no edits.
    pub fn install(&mut self, root: Option<Child>, height: u8) -> Result<()> {
        if self.root.is_some() || self.is_dirty() {
            bail!(
                "{}: bulk load into a tree that is not empty",
                envelope::kind_name(self.kind)
            );
        }
        self.root = root;
        self.height = height;
        self.len = root.map_or(0, |r| r.count);
        Ok(())
    }

    pub fn node_extents(&self) -> Result<Vec<Extent>> {
        let mut out = Vec::new();
        if let Some(r) = self.root {
            self.walk_nodes(&r, self.height - 1, KeyRange::ALL, &mut out)?;
        }
        Ok(out)
    }

    fn walk_nodes(&self, c: &Child, level: u8, r: KeyRange, out: &mut Vec<Extent>) -> Result<()> {
        out.push(c.ext);
        if level > 0 {
            let n = self.node(c, level, r)?;
            for (j, k) in n.kids.iter().enumerate() {
                self.walk_nodes(k, level - 1, n.child_range(j, r), out)?;
            }
        }
        Ok(())
    }

    // ---- commit ----------------------------------------------------------

    /// Write `keys` with their values (a leaf level) or children as nodes of
    /// `level`, each within the target size, as evenly as the sizes allow.
    fn write_nodes(
        &self,
        level: u8,
        gen: u64,
        keys: &[u128],
        vals: &[V],
        kids: &[Child],
        w: &mut dyn NodeWriter,
    ) -> Result<Vec<(u128, Child)>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        // Encoded size of each entry, coded against its neighbour.
        let mut sizes = Vec::with_capacity(keys.len());
        let mut scratch = Vec::new();
        for i in 0..keys.len() {
            scratch.clear();
            put_key_after(&mut scratch, if i > 0 { keys[i - 1] } else { 0 }, keys[i]);
            if level == 0 {
                let p = if i > 0 { vals[i - 1] } else { V::zero() };
                vals[i].put(&p, &mut scratch);
            } else {
                let p = if i > 0 {
                    (kids[i - 1].ext.off / UNIT) as i64
                } else {
                    0
                };
                put_i(&mut scratch, (kids[i].ext.off / UNIT) as i64 - p);
                put_u(&mut scratch, kids[i].ext.len as u64);
                put_u(&mut scratch, kids[i].gen);
                put_u(&mut scratch, kids[i].count);
            }
            sizes.push(scratch.len());
        }
        let target = if level == 0 {
            self.leaf_target
        } else {
            self.inner_target
        };
        let total: usize = sizes.iter().sum();
        let pieces = total.div_ceil(target).max(1);
        let each = total.div_ceil(pieces);
        let mut out = Vec::with_capacity(pieces);
        let mut start = 0;
        while start < keys.len() {
            let mut end = start;
            let mut size = 0;
            // An inner node needs two children unless it is the last.
            while end < keys.len() && (end == start || size + sizes[end] <= each) {
                size += sizes[end];
                end += 1;
            }
            let node = Node {
                level,
                gen,
                keys: keys[start..end].to_vec(),
                vals: if level == 0 {
                    vals[start..end].to_vec()
                } else {
                    Vec::new()
                },
                kids: if level == 0 {
                    Vec::new()
                } else {
                    kids[start..end].to_vec()
                },
            };
            let ext = w.write(&envelope::wrap(self.kind, &node.encode()))?;
            let count = node.count();
            // Whatever was cached at this offset is stale.
            self.cache
                .lock()
                .map_err(|_| anyhow::anyhow!("tree cache"))?
                .remove(&ext.off);
            self.lock_fresh()?.insert(ext.off, Arc::new(node));
            out.push((keys[start], Child { ext, gen, count }));
            start = end;
        }
        Ok(out)
    }

    /// Merge `edits` into the subtree under `c`. Returns the nodes that now
    /// stand at `level` in its place: none if it is empty, itself if
    /// nothing changed, several if it split.
    fn apply(
        &self,
        c: &Child,
        level: u8,
        r: KeyRange,
        edits: &[(u128, Option<V>)],
        gen: u64,
        w: &mut dyn NodeWriter,
        released: &mut Vec<Extent>,
    ) -> Result<Vec<(u128, Child)>> {
        let n = self.node(c, level, r)?;
        if level == 0 {
            let mut keys = Vec::with_capacity(n.keys.len() + edits.len());
            let mut vals = Vec::with_capacity(n.keys.len() + edits.len());
            let mut changed = false;
            let (mut i, mut j) = (0, 0);
            while i < n.keys.len() || j < edits.len() {
                let ek = edits.get(j).map(|e| e.0);
                if ek.is_none_or(|ek| i < n.keys.len() && n.keys[i] < ek) {
                    keys.push(n.keys[i]);
                    vals.push(n.vals[i]);
                    i += 1;
                    continue;
                }
                let (k, v) = edits[j];
                let old = (i < n.keys.len() && n.keys[i] == k).then(|| n.vals[i]);
                if old.is_some() {
                    i += 1;
                }
                if old != v {
                    changed = true;
                }
                if let Some(v) = v {
                    keys.push(k);
                    vals.push(v);
                }
                j += 1;
            }
            // A leaf without keys (only a damaged file has one) is dropped.
            if let (false, Some(&k)) = (changed, n.keys.first()) {
                return Ok(vec![(k, *c)]);
            }
            released.push(c.ext);
            return self.write_nodes(0, gen, &keys, &vals, &[], w);
        }
        // Edits by child: child i holds keys from its key to the next one's.
        let mut items: Vec<(u128, Child)> = Vec::with_capacity(n.kids.len() + 2);
        let mut changed = false;
        let mut j = 0;
        for i in 0..n.kids.len() {
            let end = edits[j..]
                .iter()
                .position(|e| i + 1 < n.keys.len() && e.0 >= n.keys[i + 1])
                .map_or(edits.len(), |p| j + p);
            if end == j {
                items.push((n.keys[i], n.kids[i]));
                continue;
            }
            let sub = self.apply(
                &n.kids[i],
                level - 1,
                n.child_range(i, r),
                &edits[j..end],
                gen,
                w,
                released,
            )?;
            if sub.len() != 1 || sub[0].1 != n.kids[i] {
                changed = true;
            }
            items.extend(sub);
            j = end;
        }
        if !changed {
            return Ok(vec![(n.keys[0], *c)]);
        }
        self.rebalance(level - 1, gen, &mut items, r, w, released)?;
        released.push(c.ext);
        let (keys, kids): (Vec<u128>, Vec<Child>) = items.into_iter().unzip();
        self.write_nodes(level, gen, &keys, &[], &kids, w)
    }

    /// Merge every node of this commit that came out smaller than a quarter
    /// of the target with a neighbour, so that deletions do not leave a
    /// trail of near-empty nodes. `r` is the range of the parent's keys.
    fn rebalance(
        &self,
        level: u8,
        gen: u64,
        items: &mut Vec<(u128, Child)>,
        r: KeyRange,
        w: &mut dyn NodeWriter,
        released: &mut Vec<Extent>,
    ) -> Result<()> {
        let target = if level == 0 {
            self.leaf_target
        } else {
            self.inner_target
        };
        let small = |c: &Child| c.gen == gen && (c.ext.len as usize) < target / 4;
        let mut i = 0;
        while items.len() > 1 && i < items.len() {
            if !small(&items[i].1) {
                i += 1;
                continue;
            }
            let (a, b) = if i + 1 < items.len() {
                (i, i + 1)
            } else {
                (i - 1, i)
            };
            let (mut keys, mut vals, mut kids) = (Vec::new(), Vec::new(), Vec::new());
            for k in a..=b {
                // A neighbour this commit did not visit is checked here:
                // found by fuzzing, a damaged one with keys out of order
                // made the merged node's keys go down.
                let within = KeyRange {
                    lo: if k == 0 { r.lo } else { items[k].0 },
                    hi: items.get(k + 1).map_or(r.hi, |x| Some(x.0)),
                };
                let c = &items[k].1;
                let n = self.node(c, level, within)?;
                keys.extend_from_slice(&n.keys);
                vals.extend_from_slice(&n.vals);
                kids.extend_from_slice(&n.kids);
                released.push(c.ext);
            }
            let merged = self.write_nodes(level, gen, &keys, &vals, &kids, w)?;
            let n = merged.len();
            items.splice(a..=b, merged);
            // A merge that still comes out small is left as it is.
            i = a + n;
        }
        Ok(())
    }

    /// Write the edits. `gen` is the generation of the commit; nodes it
    /// replaces go to `w.release`.
    pub fn commit(&mut self, gen: u64, w: &mut dyn NodeWriter) -> Result<()> {
        if !self.is_dirty() {
            return Ok(());
        }
        let edits: Vec<(u128, Option<V>)> = std::mem::take(&mut self.overlay).into_iter().collect();
        let mut released = Vec::new();
        let (mut items, mut level) = match self.root {
            None => {
                let (keys, vals): (Vec<u128>, Vec<V>) =
                    edits.iter().filter_map(|(k, v)| v.map(|v| (*k, v))).unzip();
                (self.write_nodes(0, gen, &keys, &vals, &[], w)?, 0u8)
            }
            Some(r) => {
                let level = self.height - 1;
                (
                    self.apply(&r, level, KeyRange::ALL, &edits, gen, w, &mut released)?,
                    level,
                )
            }
        };
        while items.len() > 1 {
            let (keys, kids): (Vec<u128>, Vec<Child>) = items.into_iter().unzip();
            level += 1;
            items = self.write_nodes(level, gen, &keys, &[], &kids, w)?;
        }
        let mut root = items.pop().map(|i| i.1);
        // A root with one child is replaced by the child.
        while let (Some(r), true) = (root, level > 0) {
            let n = self.node_unchecked(&r, level)?;
            if n.kids.len() != 1 {
                break;
            }
            released.push(r.ext);
            root = Some(n.kids[0]);
            level -= 1;
        }
        self.root = root;
        self.height = if root.is_some() { level + 1 } else { 0 };
        self.len = root.map_or(0, |r| r.count);
        self.lock_fresh()?.clear();
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| anyhow::anyhow!("tree cache"))?;
        for e in released {
            cache.remove(&e.off);
            w.release(e);
        }
        Ok(())
    }
}

/// Writes a tree from entries that arrive in ascending key order, without
/// holding them: leaves are cut at the target size as the entries come,
/// encoded on the thread pool a batch at a time, and written in order; the
/// inner levels are written at the end.
pub struct BulkLoader<V: Value> {
    kind: u8,
    gen: u64,
    leaf_target: usize,
    inner_target: usize,
    /// Entries not yet in a leaf.
    buf: Vec<(u128, V)>,
    last: Option<u128>,
    /// First key and pointer of every leaf written.
    leaves: Vec<(u128, Child)>,
}

impl<V: Value> BulkLoader<V> {
    /// Entries buffered before their leaves are encoded.
    const BATCH: usize = 1 << 16;

    pub fn new(kind: u8, gen: u64) -> Self {
        BulkLoader {
            kind,
            gen,
            leaf_target: targets().0,
            inner_target: targets().1,
            buf: Vec::new(),
            last: None,
            leaves: Vec::new(),
        }
    }

    #[cfg(test)]
    pub fn with_targets(mut self, leaf: usize, inner: usize) -> Self {
        self.leaf_target = leaf;
        self.inner_target = inner;
        self
    }

    pub fn push(&mut self, k: u128, v: V, w: &mut dyn NodeWriter) -> Result<()> {
        if self.last.is_some_and(|l| k <= l) {
            bail!(
                "{}: bulk load keys not ascending",
                envelope::kind_name(self.kind)
            );
        }
        self.last = Some(k);
        self.buf.push((k, v));
        if self.buf.len() >= Self::BATCH {
            self.write_leaves(false, w)?;
        }
        Ok(())
    }

    /// Cut the buffer into leaves and write them; unless `all`, keep the
    /// tail that does not fill a leaf.
    fn write_leaves(&mut self, all: bool, w: &mut dyn NodeWriter) -> Result<()> {
        use rayon::prelude::*;
        let buf = &self.buf;
        // The size of each entry depends only on the one before it.
        let sizes: Vec<usize> = (0..buf.len())
            .into_par_iter()
            .map(|i| {
                let mut b = Vec::new();
                let (pk, pv) = if i == 0 { (0, V::zero()) } else { buf[i - 1] };
                put_key_after(&mut b, pk, buf[i].0);
                buf[i].1.put(&pv, &mut b);
                b.len()
            })
            .collect();
        let mut cuts = Vec::new();
        let (mut start, mut size) = (0, 0);
        for (i, &n) in sizes.iter().enumerate() {
            if size + n > self.leaf_target && i > start {
                cuts.push((start, i));
                start = i;
                size = 0;
            }
            size += n;
        }
        if all && start < buf.len() {
            cuts.push((start, buf.len()));
            start = buf.len();
        }
        let (kind, gen) = (self.kind, self.gen);
        let nodes: Vec<(u128, u64, Vec<u8>)> = cuts
            .par_iter()
            .map(|&(a, b)| {
                let node = Node {
                    level: 0,
                    gen,
                    keys: buf[a..b].iter().map(|e| e.0).collect(),
                    vals: buf[a..b].iter().map(|e| e.1).collect(),
                    kids: Vec::new(),
                };
                (
                    buf[a].0,
                    (b - a) as u64,
                    envelope::wrap(kind, &node.encode()),
                )
            })
            .collect();
        for (k, count, bytes) in nodes {
            let ext = w.write(&bytes)?;
            self.leaves.push((k, Child { ext, gen, count }));
        }
        self.buf.drain(..start);
        Ok(())
    }

    /// Write what is left and the inner levels. Returns the root and the
    /// height, for `Tree::install`.
    pub fn finish(mut self, w: &mut dyn NodeWriter) -> Result<(Option<Child>, u8)> {
        self.write_leaves(true, w)?;
        let mut items = std::mem::take(&mut self.leaves);
        if items.is_empty() {
            return Ok((None, 0));
        }
        let mut level = 0u8;
        while items.len() > 1 {
            level += 1;
            let mut next = Vec::new();
            let mut start = 0;
            // About 16 bytes an entry: fill inner nodes to the target.
            let per = (self.inner_target / 16).max(2);
            while start < items.len() {
                let mut end = (start + per).min(items.len());
                // No inner node of one child, unless it is the only one.
                if items.len() - end == 1 {
                    end += 1;
                }
                let node: Node<V> = Node {
                    level,
                    gen: self.gen,
                    keys: items[start..end].iter().map(|e| e.0).collect(),
                    vals: Vec::new(),
                    kids: items[start..end].iter().map(|e| e.1).collect(),
                };
                let ext = w.write(&envelope::wrap(self.kind, &node.encode()))?;
                next.push((
                    items[start].0,
                    Child {
                        ext,
                        gen: self.gen,
                        count: node.count(),
                    },
                ));
                start = end;
            }
            items = next;
        }
        Ok((Some(items[0].1), level + 1))
    }
}

#[cfg(test)]
mod tests {
    /// Damaged nodes of every value type give errors, never panics.
    #[test]
    fn damaged_nodes_are_errors() {
        use crate::util::fuzz::{mutate, no_panic, Rng};
        let mut rng = Rng(0x7e);
        let tiles = [
            Tile::ABSENT,
            Tile::ROOT,
            Tile::new(12, 900, 1500).with_part(3),
            Tile::new(16, 65535, 0),
        ];
        let mut good: Vec<(u8, Vec<u8>)> = Vec::new();
        for level in [0u8, 1, 2] {
            let n = 1 + rng.below(80);
            let mut keys: Vec<u128> = (0..n)
                .map(|_| rng.next() as u128 * rng.next() as u128)
                .collect();
            keys.sort_unstable();
            keys.dedup();
            let kids: Vec<Child> = keys
                .iter()
                .map(|_| Child {
                    ext: Extent {
                        off: rng.next() % (1 << 40) * UNIT,
                        len: 1 + rng.next() as u32 % 9000,
                    },
                    gen: rng.next() % 1000,
                    count: rng.next() % 100000,
                })
                .collect();
            let kids = if level == 0 { Vec::new() } else { kids };
            let ext: Node<Extent> = Node {
                level,
                gen: 5,
                keys: keys.clone(),
                vals: if level == 0 {
                    keys.iter()
                        .map(|&k| Extent {
                            off: (k as u64 % 1000) * UNIT,
                            len: 77,
                        })
                        .collect()
                } else {
                    Vec::new()
                },
                kids: kids.clone(),
            };
            let til: Node<Tile> = Node {
                level,
                gen: 6,
                keys: keys.clone(),
                vals: if level == 0 {
                    keys.iter().map(|&k| tiles[k as usize % 4]).collect()
                } else {
                    Vec::new()
                },
                kids: kids.clone(),
            };
            let set: Node<()> = Node {
                level,
                gen: 7,
                keys: keys.clone(),
                vals: if level == 0 {
                    vec![(); keys.len()]
                } else {
                    Vec::new()
                },
                kids,
            };
            good.push((0, ext.encode()));
            good.push((1, til.encode()));
            good.push((2, set.encode()));
        }
        for round in 0..30000 {
            let (ty, g) = &good[rng.below(good.len())];
            let bad = mutate(&mut rng, g, 0);
            no_panic(&format!("tree node round {round}"), || match ty {
                0 => drop(Node::<Extent>::decode(&bad)),
                1 => drop(Node::<Tile>::decode(&bad)),
                _ => drop(Node::<()>::decode(&bad)),
            });
            let wrapped = envelope::wrap(envelope::K_IDMAP_NODE, g);
            let bad = mutate(&mut rng, &wrapped, 0);
            no_panic(&format!("envelope round {round}"), || {
                drop(envelope::unwrap(envelope::K_IDMAP_NODE, &bad))
            });
        }
    }

    use super::*;

    /// Nodes written to a scratch file so that `Source` can read them
    /// back, but only once the commit is over (`flush`), as a writer that
    /// gathers a commit's nodes into one write does: a commit must not read
    /// back from the file what it wrote itself.
    struct Mem {
        src: Arc<Source>,
        end: u64,
        live: HashMap<u64, u32>,
        held: Vec<(u64, Vec<u8>)>,
    }

    impl Mem {
        fn flush(&mut self) {
            for (off, b) in self.held.drain(..) {
                self.src.write_at(&b, off).unwrap();
            }
        }
    }

    impl NodeWriter for Mem {
        fn write(&mut self, bytes: &[u8]) -> Result<Extent> {
            let off = self.end;
            self.held.push((off, bytes.to_vec()));
            self.end += (bytes.len() as u64).div_ceil(UNIT) * UNIT;
            self.live.insert(off, bytes.len() as u32);
            Ok(Extent {
                off,
                len: bytes.len() as u32,
            })
        }
        fn release(&mut self, e: Extent) {
            assert!(self.live.remove(&e.off).is_some(), "released twice: {e:?}");
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn check(t: &Tree<Extent>, model: &BTreeMap<u128, Extent>, mem: &Mem) {
        assert_eq!(t.len(), model.len() as u64);
        let all = t.range(0, u128::MAX).unwrap();
        let want: Vec<(u128, Extent)> = model.iter().map(|(k, v)| (*k, *v)).collect();
        assert_eq!(all, want);
        // Floor and next, edits included, at keys, between them and past
        // both ends.
        let mut probes: Vec<u128> = vec![0, 1, u128::MAX - 1, u128::MAX];
        for (i, &(k, _)) in want.iter().enumerate().step_by(7) {
            probes.extend([
                k,
                k.saturating_sub(1),
                k + 1,
                k.wrapping_mul(31).wrapping_add(i as u128),
            ]);
        }
        for p in probes {
            let floor = model.range(..=p).next_back().map(|(k, v)| (*k, *v));
            assert_eq!(t.floor(p).unwrap(), floor, "floor of {p}");
            let next = if p == u128::MAX {
                None
            } else {
                model.range(p + 1..).next().map(|(k, v)| (*k, *v))
            };
            assert_eq!(t.next_after(p).unwrap(), next, "next after {p}");
        }
        // Every live node is reachable and nothing reachable was released.
        if !t.is_dirty() {
            let mut nodes: Vec<u64> = t.node_extents().unwrap().iter().map(|e| e.off).collect();
            nodes.sort_unstable();
            let mut live: Vec<u64> = mem.live.keys().copied().collect();
            live.sort_unstable();
            assert_eq!(nodes, live, "leaked or released nodes");
        }
    }

    fn run(seed: u64, leaf: usize, inner: usize, min_height: u8) {
        let dir = crate::util::TestDir::new(format!("mosaic-tree-{}-{seed}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = Arc::new(Source::create(&dir.join("t")).unwrap());
        let mut mem = Mem {
            src: src.clone(),
            end: 0,
            live: HashMap::new(),
            held: Vec::new(),
        };
        let mut t: Tree<Extent> = Tree::empty(envelope::K_DIR_NODE, src.clone());
        t.leaf_target = leaf;
        t.inner_target = inner;
        let mut model = BTreeMap::new();
        let mut rng = Rng(seed * 7 + 3);
        let mut gen = 0;
        let mut heights = Vec::new();
        for round in 0..60 {
            // Phases of growth, churn and shrinkage.
            let (ins, del) = match round / 20 {
                0 => (300, 20),
                1 => (100, 100),
                _ => (10, 250),
            };
            for _ in 0..ins {
                // Clustered keys, as tiles are, and a few far ones.
                let k = if rng.next().is_multiple_of(10) {
                    rng.next() as u128 * rng.next() as u128
                } else {
                    (rng.next() % 50_000) as u128 * 1000
                };
                let v = Extent {
                    off: (rng.next() % 1_000_000) * UNIT,
                    len: (rng.next() % 70_000) as u32,
                };
                assert_eq!(t.insert(k, v).unwrap(), model.insert(k, v));
            }
            for _ in 0..del {
                if model.is_empty() {
                    break;
                }
                let lo = (rng.next() % 50_000) as u128 * 1000;
                let k = model
                    .range(lo..)
                    .next()
                    .map(|e| *e.0)
                    .unwrap_or(*model.keys().next().unwrap());
                assert_eq!(t.remove(k).unwrap(), model.remove(&k));
            }
            // A missing key and a key removed twice.
            assert_eq!(t.remove(u128::MAX - 1).unwrap(), None);
            check(&t, &model, &mem);
            if round % 3 != 2 {
                gen += 1;
                t.commit(gen, &mut mem).unwrap();
                mem.flush();
                check(&t, &model, &mem);
                // Reopen from the root, as a reader of the file does.
                let (root, h) = t.root();
                let mut r: Tree<Extent> =
                    Tree::open(envelope::K_DIR_NODE, src.clone(), root, h).unwrap();
                r.leaf_target = leaf;
                r.inner_target = inner;
                check(&r, &model, &mem);
                t = r;
                heights.push(h);
            }
            // Ranges and lookups against the model.
            for _ in 0..20 {
                let a = (rng.next() % 50_000) as u128 * 1000;
                let b = a + (rng.next() % 3_000_000) as u128;
                let lim = (rng.next() % 5) as usize;
                let want: Vec<_> = model.range(a..b).take(lim).map(|(k, v)| (*k, *v)).collect();
                assert_eq!(t.range_limit(a, b, lim).unwrap(), want);
                assert_eq!(t.get(a).unwrap(), model.get(&a).copied());
            }
        }
        assert!(
            heights.iter().any(|&h| h >= min_height),
            "tree never grew: {heights:?}"
        );
        // Remove everything: the tree ends empty with no nodes.
        let keys: Vec<u128> = model.keys().copied().collect();
        for k in keys {
            t.remove(k).unwrap();
            model.remove(&k);
        }
        gen += 1;
        t.commit(gen, &mut mem).unwrap();
        mem.flush();
        assert_eq!(t.root(), (Extent::default(), 0));
        assert!(mem.live.is_empty(), "{} nodes left", mem.live.len());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tree_against_model_small_nodes() {
        for seed in 1..4 {
            run(seed, 64, 96, 3);
        }
    }

    #[test]
    fn tree_against_model_default_nodes() {
        run(9, LEAF_TARGET, INNER_TARGET, 2);
    }

    /// A commit that shrinks the tree to a root with one child reads the
    /// nodes it has just written, before they reach the file.
    #[test]
    fn shrinking_commit_reads_its_own_nodes() {
        for keep in [1u128, 3, 40, 200] {
            let dir = crate::util::TestDir::new(format!(
                "mosaic-tree-shrink-{}-{keep}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let src = Arc::new(Source::create(&dir.join("t")).unwrap());
            let mut mem = Mem {
                src: src.clone(),
                end: 0,
                live: HashMap::new(),
                held: Vec::new(),
            };
            let mut t: Tree<Extent> = Tree::empty(envelope::K_DIR_NODE, src.clone());
            t.leaf_target = 64;
            t.inner_target = 96;
            let mut model = BTreeMap::new();
            for k in 0..3000u128 {
                let v = Extent {
                    off: k as u64 * 32,
                    len: 1,
                };
                t.insert(k * 10, v).unwrap();
                model.insert(k * 10, v);
            }
            t.commit(1, &mut mem).unwrap();
            mem.flush();
            assert!(t.root().1 >= 3);
            // Keep `keep` keys at the end, and change one of them so that
            // the leaf holding them is rewritten.
            for k in 0..3000 - keep {
                t.remove(k * 10).unwrap();
                model.remove(&(k * 10));
            }
            let v = Extent {
                off: 7 * 32,
                len: 2,
            };
            t.insert(2999 * 10, v).unwrap();
            model.insert(2999 * 10, v);
            t.commit(2, &mut mem).unwrap();
            mem.flush();
            check(&t, &model, &mem);
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    #[test]
    fn reused_space_is_detected() {
        let dir = crate::util::TestDir::new(format!("mosaic-tree-gen-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = Arc::new(Source::create(&dir.join("t")).unwrap());
        let mut mem = Mem {
            src: src.clone(),
            end: 0,
            live: HashMap::new(),
            held: Vec::new(),
        };
        let mut t: Tree<Extent> = Tree::empty(envelope::K_DIR_NODE, src.clone());
        t.leaf_target = 64;
        t.inner_target = 96;
        for k in 0..500u128 {
            t.insert(k * 10, Extent { off: 0, len: 1 }).unwrap();
        }
        t.commit(1, &mut mem).unwrap();
        mem.flush();
        let (root, h) = t.root();
        assert!(h >= 2);
        // A reader holds the tree of generation 1; a node under it is
        // overwritten by a node of another generation.
        let r: Tree<Extent> = Tree::open(envelope::K_DIR_NODE, src.clone(), root, h).unwrap();
        let victim = *mem.live.keys().filter(|&&o| o != root.off).min().unwrap();
        let other = Node::<Extent> {
            level: 0,
            gen: 99,
            keys: vec![5],
            vals: vec![Extent::default()],
            kids: vec![],
        };
        src.write_at(
            &envelope::wrap(envelope::K_DIR_NODE, &other.encode()),
            victim,
        )
        .unwrap();
        let err = r.range(0, u128::MAX).unwrap_err().to_string();
        assert!(
            err.contains("reused") || err.contains("checksum") || err.contains("outside"),
            "{err}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    fn random_tile(rng: &mut Rng) -> Tile {
        let z = (rng.next() % 17) as u8;
        let t = match rng.next() % 10 {
            0 => Tile::ABSENT,
            1 => Tile::homeless((rng.next() % (1 << 40)) as i64),
            _ => {
                let n = 1u64 << z;
                Tile::new(z, (rng.next() % n) as u32, (rng.next() % n) as u32)
            }
        };
        if rng.next().is_multiple_of(4) {
            t.with_part((rng.next() % 70_000).min(65_535) as u16)
        } else {
            t
        }
    }

    fn model_floor(m: &BTreeMap<u128, Tile>, k: u128) -> Option<(u128, Tile)> {
        m.range(..=k).next_back().map(|(k, v)| (*k, *v))
    }

    /// Keys that cross the high half, tile values, a bulk load, `floor`
    /// before and after edits and commits.
    #[test]
    fn bulk_load_and_floor_against_model() {
        let dir = crate::util::TestDir::new(format!("mosaic-tree-bulk-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = Arc::new(Source::create(&dir.join("t")).unwrap());
        let mut mem = Mem {
            src: src.clone(),
            end: 0,
            live: HashMap::new(),
            held: Vec::new(),
        };
        let mut rng = Rng(0x517c_c1b7_2722_0a95);
        let key = |rng: &mut Rng| ((rng.next() % 4) as u128) << 64 | (rng.next() % 200_000) as u128;
        let mut model: BTreeMap<u128, Tile> = BTreeMap::new();
        for _ in 0..20_000 {
            let k = key(&mut rng);
            model.insert(k, random_tile(&mut rng));
        }
        model.insert(0, Tile::ROOT);
        model.insert((u64::MAX as u128) << 64 | 77, Tile::ABSENT);
        let mut b = BulkLoader::<Tile>::new(envelope::K_DIR_NODE, 1).with_targets(64, 96);
        for (&k, &v) in &model {
            b.push(k, v, &mut mem).unwrap();
        }
        assert!(b.push(5, Tile::ROOT, &mut mem).is_err());
        let (root, h) = b.finish(&mut mem).unwrap();
        mem.flush();
        assert!(h >= 3, "height {h}");
        let mut t: Tree<Tile> = Tree::empty(envelope::K_DIR_NODE, src.clone());
        t.leaf_target = 64;
        t.inner_target = 96;
        t.install(root, h).unwrap();
        assert_eq!(t.len(), model.len() as u64);
        let all: Vec<(u128, Tile)> = model.iter().map(|(k, v)| (*k, *v)).collect();
        assert_eq!(t.range(0, u128::MAX).unwrap(), all);
        let probe = |t: &Tree<Tile>, model: &BTreeMap<u128, Tile>, rng: &mut Rng| {
            for _ in 0..2000 {
                let k = key(rng);
                assert_eq!(t.floor(k).unwrap(), model_floor(model, k), "floor {k}");
                let next = model.range(k + 1..).next().map(|(k, v)| (*k, *v));
                assert_eq!(t.next_after(k).unwrap(), next, "next after {k}");
            }
        };
        probe(&t, &model, &mut rng);
        for round in 0..6u64 {
            for _ in 0..3000 {
                let k = key(&mut rng);
                if rng.next().is_multiple_of(3) {
                    assert_eq!(t.remove(k).unwrap(), model.remove(&k));
                } else {
                    let v = random_tile(&mut rng);
                    assert_eq!(t.insert(k, v).unwrap(), model.insert(k, v));
                }
            }
            // With the edits in the overlay, then committed and reopened.
            probe(&t, &model, &mut rng);
            t.commit(round + 2, &mut mem).unwrap();
            mem.flush();
            let (root, h) = t.root();
            t = Tree::open(envelope::K_DIR_NODE, src.clone(), root, h).unwrap();
            t.leaf_target = 64;
            t.inner_target = 96;
            probe(&t, &model, &mut rng);
            let all: Vec<(u128, Tile)> = model.iter().map(|(k, v)| (*k, *v)).collect();
            assert_eq!(t.range(0, u128::MAX).unwrap(), all);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Nodes written as envelopes, one after another, from byte 8192.
    struct Raw {
        src: Arc<Source>,
        at: u64,
    }

    impl Raw {
        fn put<V: Value>(&mut self, n: &Node<V>) -> Child {
            let b = envelope::wrap(envelope::K_IDMAP_NODE, &n.encode());
            self.src.write_at(&b, self.at).unwrap();
            let ext = Extent {
                off: self.at,
                len: b.len() as u32,
            };
            self.at += (b.len() as u64).div_ceil(UNIT) * UNIT;
            Child {
                ext,
                gen: n.gen,
                count: n.count(),
            }
        }
    }

    /// Found by review: a damaged file whose inner nodes point twice at
    /// the node below them made a walk of the tree visit the leaf 2^30
    /// times, and the list of extents grow without end. A node that two
    /// pointers share lies in two key ranges that do not meet, and the
    /// range is checked on each step down.
    #[test]
    fn shared_subtrees_are_errors() {
        let dir = crate::util::TestDir::new(format!("mosaic-tree-dag-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut raw = Raw {
            src: Arc::new(Source::create(&dir.join("t")).unwrap()),
            at: 8192,
        };
        let leaf = Node::<Tile> {
            level: 0,
            gen: 1,
            keys: vec![5],
            vals: vec![Tile::ROOT],
            kids: vec![],
        };
        let mut below = raw.put(&leaf);
        for level in 1..=30u8 {
            let n = Node::<Tile> {
                level,
                gen: 1,
                keys: vec![0, 10],
                vals: vec![],
                kids: vec![below, below],
            };
            below = raw.put(&n);
        }
        let t: Tree<Tile> =
            Tree::open(envelope::K_IDMAP_NODE, raw.src.clone(), below.ext, 31).unwrap();
        let err = t.node_extents().unwrap_err().to_string();
        assert!(err.contains("outside the range"), "{err}");
        assert!(t.range(0, u128::MAX).is_err());
        assert!(t.floor(7).is_err() && t.get(5).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Found by review: an update that inserted and removed a key under a
    /// leaf without keys (only a damaged file has one) panicked on the
    /// leaf's first key. The leaf is dropped instead.
    #[test]
    fn empty_leaf_takes_an_update() {
        let dir = crate::util::TestDir::new(format!("mosaic-tree-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut raw = Raw {
            src: Arc::new(Source::create(&dir.join("t")).unwrap()),
            at: 8192,
        };
        let empty = raw.put(&Node::<Tile> {
            level: 0,
            gen: 1,
            keys: vec![],
            vals: vec![],
            kids: vec![],
        });
        let full = raw.put(&Node::<Tile> {
            level: 0,
            gen: 1,
            keys: vec![15],
            vals: vec![Tile::ROOT],
            kids: vec![],
        });
        let root = raw.put(&Node::<Tile> {
            level: 1,
            gen: 1,
            keys: vec![0, 10],
            vals: vec![],
            kids: vec![empty, full],
        });
        let mut t: Tree<Tile> =
            Tree::open(envelope::K_IDMAP_NODE, raw.src.clone(), root.ext, 2).unwrap();
        t.insert(3, Tile::ROOT).unwrap();
        t.remove(3).unwrap();
        let mut mem = Mem {
            src: raw.src.clone(),
            end: 1 << 20,
            live: HashMap::new(),
            held: Vec::new(),
        };
        mem.live
            .extend([(empty.ext.off, 0), (full.ext.off, 0), (root.ext.off, 0)]);
        t.commit(2, &mut mem).unwrap();
        mem.flush();
        assert_eq!(t.range(0, u128::MAX).unwrap(), vec![(15, Tile::ROOT)]);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Found by fuzzing: a commit that merged a small new node with a
    /// neighbour it had not visited took the neighbour's keys unchecked. A
    /// damaged neighbour with keys below its range made the merged keys go
    /// down, and encoding them overflowed. The neighbour is now checked.
    #[test]
    fn damaged_neighbours_are_not_merged() {
        let dir = crate::util::TestDir::new(format!("mosaic-tree-merge-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut raw = Raw {
            src: Arc::new(Source::create(&dir.join("t")).unwrap()),
            at: 8192,
        };
        let leaf = |keys: Vec<u128>| Node::<Tile> {
            level: 0,
            gen: 1,
            vals: vec![Tile::ROOT; keys.len()],
            keys,
            kids: vec![],
        };
        let a = raw.put(&leaf(vec![10, 11, 12]));
        // Should hold keys from 100 on.
        let b = raw.put(&leaf(vec![5, 6]));
        let root = raw.put(&Node::<Tile> {
            level: 1,
            gen: 1,
            keys: vec![0, 100],
            vals: vec![],
            kids: vec![a, b],
        });
        let mut t: Tree<Tile> =
            Tree::open(envelope::K_IDMAP_NODE, raw.src.clone(), root.ext, 2).unwrap();
        t.remove(11).unwrap();
        let mut mem = Mem {
            src: raw.src.clone(),
            end: 1 << 20,
            live: HashMap::new(),
            held: Vec::new(),
        };
        mem.live
            .extend([(a.ext.off, 0), (b.ext.off, 0), (root.ext.off, 0)]);
        let err = t.commit(2, &mut mem).unwrap_err().to_string();
        assert!(err.contains("outside the range"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
