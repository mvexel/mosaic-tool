//! Readers and the writer of one file: the lock file.
//!
//! A commit never overwrites what the current superblock refers to, and
//! the extents it releases are deferred. A reader that opened the file at
//! generation G needs them kept until it is done: the writer frees an
//! extent released by commit g only when no reader uses a generation
//! below g. Readers say which generation they use in a lock file next to
//! the data file, `<file>.lock`:
//!
//! ```text
//! header = magic "MOSAICLK"  version:u32=1  0:u32  device:u64  inode:u64
//!          (byte 32: the writer's lock)  0{31}
//! slot   = generation:u64  pid:u64  nonce:u64  0:u64       (512 of them)
//! ```
//!
//! Integers are little-endian; the slot table starts at byte 64. A process
//! that reads the file takes a slot by locking its first byte (an
//! open-file-description lock on Linux, a POSIX lock elsewhere), and stores
//! in it the oldest generation its readers use. A slot counts only while
//! its lock is held: the lock goes away with the process, so a reader that
//! is killed stops counting at once. The writer holds a lock on byte 32,
//! which keeps a second writer out.
//!
//! Pinning: read the newest generation G, store it in the slot, read the
//! newest generation again. If it is still G, any commit the writer makes
//! from then on sees the slot; if not, a commit may have missed it, and
//! the reader starts over.
//!
//! The table is not durable and need not be: after a reboot no reader is
//! left. Deferred extents are kept in the data file's free space, so they
//! survive a restart of the writer. Without a writable lock file (a file
//! on read-only media), `MOSAIC_LOCK_DIR` names a directory for it; failing
//! that, a reader goes unregistered and checks at the end that no commit
//! was made while it read (`Pin::still_valid`). Files on network file
//! systems are not supported.

use anyhow::{bail, Context, Result};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{fence, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub const MAGIC: &[u8; 8] = b"MOSAICLK";
pub const SLOTS: usize = 512;
const HEADER: usize = 64;
const SLOT: usize = 32;
const WRITER_BYTE: u64 = 32;
const SIZE: usize = HEADER + SLOTS * SLOT;

#[cfg(target_os = "linux")]
const SETLK: libc::c_int = libc::F_OFD_SETLK;
#[cfg(target_os = "linux")]
const GETLK: libc::c_int = libc::F_OFD_GETLK;
#[cfg(not(target_os = "linux"))]
const SETLK: libc::c_int = libc::F_SETLK;
#[cfg(not(target_os = "linux"))]
const GETLK: libc::c_int = libc::F_GETLK;

fn flock(ty: libc::c_int, off: u64) -> libc::flock {
    // SAFETY: flock is a plain C struct; zero is a valid value of each field.
    let mut fl: libc::flock = unsafe { std::mem::zeroed() };
    fl.l_type = ty as _;
    fl.l_whence = libc::SEEK_SET as _;
    fl.l_start = off as _;
    fl.l_len = 1;
    fl
}

/// Lock one byte for writing, without waiting. False if another holds it.
fn try_lock(f: &File, off: u64) -> Result<bool> {
    let mut fl = flock(libc::F_WRLCK as libc::c_int, off);
    // SAFETY: fcntl with a valid descriptor and a flock struct.
    if unsafe { libc::fcntl(f.as_raw_fd(), SETLK, &mut fl) } == 0 {
        return Ok(true);
    }
    let e = std::io::Error::last_os_error();
    match e.raw_os_error() {
        Some(libc::EAGAIN) | Some(libc::EACCES) => Ok(false),
        _ => Err(e).context("lock file: lock"),
    }
}

fn unlock(f: &File, off: u64) {
    let mut fl = flock(libc::F_UNLCK as libc::c_int, off);
    // SAFETY: as in try_lock.
    unsafe { libc::fcntl(f.as_raw_fd(), SETLK, &mut fl) };
}

/// Whether a lock on this byte is held through another open file (another
/// process; on Linux also another descriptor of this process).
fn held_elsewhere(f: &File, off: u64) -> Result<bool> {
    let mut fl = flock(libc::F_WRLCK as libc::c_int, off);
    // SAFETY: as in try_lock.
    if unsafe { libc::fcntl(f.as_raw_fd(), GETLK, &mut fl) } != 0 {
        return Err(std::io::Error::last_os_error()).context("lock file: test lock");
    }
    Ok(fl.l_type as i64 != libc::F_UNLCK as i64)
}

/// One lock file, shared by every store of this process that has the data
/// file open: one descriptor, because closing any descriptor of a file
/// drops all of the process's POSIX locks on it.
struct Shared {
    /// Device and inode of the data file. A file built under another name
    /// changes it when it is renamed into place (`Writer::rekey`).
    key: Mutex<(u64, u64)>,
    file: File,
    map: memmap2::MmapRaw,
    st: Mutex<State>,
}

#[derive(Default)]
struct State {
    /// This process's slot, once it has one.
    slot: Option<usize>,
    /// Generations in use by this process's readers, with their counts.
    gens: std::collections::BTreeMap<u64, usize>,
    writer: bool,
}

static REGISTRY: Mutex<Vec<Arc<Shared>>> = Mutex::new(Vec::new());

impl Shared {
    fn word(&self, off: usize) -> &AtomicU64 {
        debug_assert!(off.is_multiple_of(8) && off + 8 <= SIZE);
        // SAFETY: the mapping is SIZE bytes, page-aligned and shared; the
        // offset is in bounds and 8-aligned. Other processes access the
        // words with atomic operations too.
        unsafe { &*(self.map.as_ptr().add(off) as *const AtomicU64) }
    }

    fn slot_word(&self, slot: usize, field: usize) -> &AtomicU64 {
        self.word(HEADER + slot * SLOT + field * 8)
    }

    fn slot_byte(slot: usize) -> u64 {
        (HEADER + slot * SLOT) as u64
    }

    /// Publish the oldest generation this process's readers use (0: none).
    fn publish(&self, st: &State) {
        if let Some(s) = st.slot {
            let g = st.gens.keys().next().copied().unwrap_or(0);
            self.slot_word(s, 0).store(g, Ordering::SeqCst);
        }
    }

    fn add_reader(&self, gen: u64) -> Result<()> {
        let mut st = self.st.lock().unwrap();
        if st.slot.is_none() {
            let mut got = None;
            for s in 0..SLOTS {
                if try_lock(&self.file, Self::slot_byte(s))? {
                    got = Some(s);
                    break;
                }
            }
            let Some(s) = got else {
                bail!("lock file: all {SLOTS} reader slots are in use");
            };
            self.slot_word(s, 1)
                .store(std::process::id() as u64, Ordering::SeqCst);
            self.slot_word(s, 2).store(nonce(), Ordering::SeqCst);
            st.slot = Some(s);
        }
        *st.gens.entry(gen).or_default() += 1;
        self.publish(&st);
        Ok(())
    }

    fn remove_reader(&self, gen: u64) {
        let mut st = self.st.lock().unwrap();
        if let Some(n) = st.gens.get_mut(&gen) {
            *n -= 1;
            if *n == 0 {
                st.gens.remove(&gen);
            }
        }
        self.publish(&st);
    }

    /// The oldest generation any reader uses, this process's included.
    fn oldest_reader(&self) -> Result<Option<u64>> {
        fence(Ordering::SeqCst);
        let st = self.st.lock().unwrap();
        let mut oldest = st.gens.keys().next().copied();
        for s in 0..SLOTS {
            if Some(s) == st.slot {
                continue;
            }
            let g = self.slot_word(s, 0).load(Ordering::SeqCst);
            if g != 0 && held_elsewhere(&self.file, Self::slot_byte(s))? {
                oldest = Some(oldest.map_or(g, |o: u64| o.min(g)));
            }
        }
        Ok(oldest)
    }

    /// (slot, generation, pid) of every registered reader.
    fn readers(&self) -> Result<Vec<(usize, u64, u64)>> {
        let st = self.st.lock().unwrap();
        let mut v = Vec::new();
        for s in 0..SLOTS {
            let g = self.slot_word(s, 0).load(Ordering::SeqCst);
            let live = if Some(s) == st.slot {
                g != 0
            } else {
                g != 0 && held_elsewhere(&self.file, Self::slot_byte(s))?
            };
            if live {
                v.push((s, g, self.slot_word(s, 1).load(Ordering::SeqCst)));
            }
        }
        Ok(v)
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        let st = self.st.get_mut().unwrap();
        if let Some(s) = st.slot {
            self.slot_word(s, 0).store(0, Ordering::SeqCst);
            self.slot_word(s, 1).store(0, Ordering::SeqCst);
        }
        // Closing the file drops the locks.
    }
}

fn nonce() -> u64 {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    xxhash_rust::xxh3::xxh3_64(
        &[t.to_le_bytes(), (std::process::id() as u64).to_le_bytes()].concat(),
    )
}

/// Where the lock file of a data file may be: next to the name it was
/// opened by, else in `MOSAIC_LOCK_DIR`. A symbolic link is not resolved,
/// as in version 1.0 of the format: processes that open one file by
/// different names do not see each other.
fn candidates(path: &Path, key: (u64, u64)) -> Vec<PathBuf> {
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".lock");
    let mut v = vec![path.with_file_name(name)];
    if let Some(d) = std::env::var_os("MOSAIC_LOCK_DIR") {
        v.push(PathBuf::from(d).join(format!("mosaic-{:x}-{:x}.lock", key.0, key.1)));
    }
    v
}

/// The first lock file that can be opened for writing. A place where the
/// file cannot be written (a read-only directory or file system) is
/// passed over. Any other failure is an error, and so is a symbolic link:
/// following one in a shared directory would let another user choose which
/// file is written.
fn open_lock_file(path: &Path, key: (u64, u64)) -> Result<Option<(File, PathBuf)>> {
    for p in candidates(path, key) {
        let r = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&p);
        match r {
            Ok(f) => return Ok(Some((f, p))),
            Err(e)
                if matches!(
                    e.raw_os_error(),
                    Some(libc::EACCES | libc::EPERM | libc::EROFS | libc::ENOENT)
                ) => {}
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
                bail!("lock file {} is a symbolic link; remove it", p.display())
            }
            Err(e) => return Err(e).with_context(|| format!("lock file {}", p.display())),
        }
    }
    Ok(None)
}

/// Refuse a file that is not a lock file of this version: something else
/// that happens to have the name must not be overwritten. An empty file, or
/// one of zeros, is a lock file being created. A file of the lock file's
/// size whose header is damaged is a lock file too, and is rewritten.
fn check_lock_file(file: &File, p: &Path) -> Result<()> {
    use std::os::unix::fs::FileExt;
    let md = file
        .metadata()
        .with_context(|| format!("lock file {}", p.display()))?;
    if !md.is_file() {
        bail!("lock file {} is not a regular file", p.display());
    }
    let mut h = [0u8; 16];
    let n = file
        .read_at(&mut h, 0)
        .with_context(|| format!("lock file {}", p.display()))?;
    let h = &h[..n];
    let zero = h.iter().all(|&b| b == 0);
    let ours = h.len() >= 12 && &h[..8] == MAGIC;
    if ours && u32::from_le_bytes([h[8], h[9], h[10], h[11]]) != 1 {
        bail!(
            "lock file {} is of another version; a newer mosaic may be using the file",
            p.display()
        );
    }
    if !zero && !ours && md.len() != SIZE as u64 {
        bail!(
            "{} is not a Mosaic lock file; not overwriting it",
            p.display()
        );
    }
    Ok(())
}

/// The lock file of the data file `data` (open at `path`), or None if none
/// can be opened for writing.
fn shared(path: &Path, data: &File) -> Result<Option<Arc<Shared>>> {
    let md = data.metadata().context("lock file: stat the data file")?;
    let key = (md.dev(), md.ino());
    let mut reg = REGISTRY.lock().unwrap();
    if let Some(s) = reg.iter().find(|s| *s.key.lock().unwrap() == key) {
        return Ok(Some(s.clone()));
    }
    let Some((file, lock_path)) = open_lock_file(path, key)? else {
        return Ok(None);
    };
    check_lock_file(&file, &lock_path)?;
    if file.metadata()?.len() < SIZE as u64 {
        file.set_len(SIZE as u64).context("lock file: size")?;
    }
    let map = memmap2::MmapOptions::new()
        .len(SIZE)
        .map_raw(&file)
        .context("lock file: map")?;
    let s = Arc::new(Shared {
        key: Mutex::new(key),
        file,
        map,
        st: Mutex::new(State::default()),
    });
    // Every opener writes the same header; a header naming another file is
    // left from a file that was replaced, and is rewritten.
    let header_ok = s.word(0).load(Ordering::SeqCst) == u64::from_le_bytes(*MAGIC)
        && s.word(16).load(Ordering::SeqCst) == key.0
        && s.word(24).load(Ordering::SeqCst) == key.1;
    if !header_ok {
        s.word(8).store(1, Ordering::SeqCst);
        s.word(16).store(key.0, Ordering::SeqCst);
        s.word(24).store(key.1, Ordering::SeqCst);
        s.word(0)
            .store(u64::from_le_bytes(*MAGIC), Ordering::SeqCst);
    }
    reg.push(s.clone());
    Ok(Some(s))
}

/// Give up a handle on a lock file; the last one closes it. Under the
/// registry's lock, so that the file is never closed while another store of
/// this process opens it again (which would drop the new store's locks).
fn release(s: Arc<Shared>) {
    let mut reg = REGISTRY.lock().unwrap();
    if Arc::strong_count(&s) == 2 {
        reg.retain(|x| !Arc::ptr_eq(x, &s));
    }
    drop(s);
}

/// A reader's hold on a generation.
pub struct Pin {
    shared: Option<Arc<Shared>>,
    pub gen: u64,
}

impl Pin {
    /// Pin the newest generation; `newest` reads it from the data file.
    pub fn new(path: &Path, data: &File, mut newest: impl FnMut() -> Result<u64>) -> Result<Pin> {
        let shared = shared(path, data)?;
        loop {
            let g = newest()?;
            let Some(s) = &shared else {
                return Ok(Pin { shared, gen: g });
            };
            s.add_reader(g)?;
            fence(Ordering::SeqCst);
            if newest()? == g {
                return Ok(Pin { shared, gen: g });
            }
            s.remove_reader(g);
        }
    }

    /// For an unregistered reader: whether what it read is the generation
    /// it pinned. A commit only reuses extents released by an earlier
    /// commit, so while the newest generation is still the pinned one
    /// nothing it refers to was overwritten.
    pub fn still_valid(&self, newest: u64) -> bool {
        self.shared.is_some() || newest == self.gen
    }
}

impl Drop for Pin {
    fn drop(&mut self) {
        if let Some(s) = self.shared.take() {
            s.remove_reader(self.gen);
            release(s);
        }
    }
}

/// The writer's lock.
pub struct Writer {
    shared: Option<Arc<Shared>>,
}

impl Writer {
    pub fn acquire(path: &Path, data: &File) -> Result<Writer> {
        let Some(s) = shared(path, data)? else {
            bail!(
                "{}: cannot create the lock file next to it; set MOSAIC_LOCK_DIR to a writable directory",
                path.display()
            );
        };
        let ok = {
            let mut st = s.st.lock().unwrap();
            let ok = !st.writer && try_lock(&s.file, WRITER_BYTE)?;
            st.writer |= ok;
            ok
        };
        if !ok {
            release(s);
            bail!("{} is being written by another process", path.display());
        }
        Ok(Writer { shared: Some(s) })
    }

    /// The data file is now `data`, renamed over the one the lock was
    /// taken for: this process's stores of it share the lock file, and the
    /// header names it.
    pub fn rekey(&self, data: &File) -> Result<()> {
        let md = data.metadata().context("lock file: stat the data file")?;
        let key = (md.dev(), md.ino());
        let s = self.shared.as_ref().unwrap();
        let _reg = REGISTRY.lock().unwrap();
        *s.key.lock().unwrap() = key;
        s.word(16).store(key.0, Ordering::SeqCst);
        s.word(24).store(key.1, Ordering::SeqCst);
        Ok(())
    }

    /// The oldest generation a reader uses, if any reads the file.
    pub fn oldest_reader(&self) -> Result<Option<u64>> {
        self.shared.as_ref().unwrap().oldest_reader()
    }

    /// The bound for `Allocator::retire` after commit `gen`: extents
    /// released by commits up to `gen` are free unless a reader uses a
    /// generation from before them.
    pub fn retire_below(&self, gen: u64) -> Result<u64> {
        Ok(match self.oldest_reader()? {
            Some(r) => r.saturating_add(1).min(gen.saturating_add(1)),
            None => gen.saturating_add(1),
        })
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        if let Some(s) = self.shared.take() {
            {
                let mut st = s.st.lock().unwrap();
                unlock(&s.file, WRITER_BYTE);
                st.writer = false;
            }
            release(s);
        }
    }
}

/// (generation, pid) of the readers of a file, for `stats`.
pub fn readers(path: &Path, data: &File) -> Result<Vec<(u64, u64)>> {
    let Some(s) = shared(path, data)? else {
        return Ok(Vec::new());
    };
    let v = s.readers();
    release(s);
    Ok(v?.into_iter().map(|(_, g, p)| (g, p)).collect())
}

/// Whether a lock file of the data file `data` (open at `path`) exists,
/// naming its device and inode: Mosaic has opened this very file to write
/// it. Nothing is created.
pub fn names(path: &Path, data: &File) -> bool {
    use std::os::unix::fs::FileExt;
    let Ok(md) = data.metadata() else {
        return false;
    };
    let key = (md.dev(), md.ino());
    candidates(path, key).into_iter().any(|p| {
        let mut h = [0u8; 32];
        let Ok(f) = File::open(p) else {
            return false;
        };
        f.read_exact_at(&mut h, 0).is_ok()
            && &h[..8] == MAGIC
            && h[16..24] == key.0.to_le_bytes()
            && h[24..32] == key.1.to_le_bytes()
    })
}
