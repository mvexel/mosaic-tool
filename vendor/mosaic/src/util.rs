//! Process measurements and small helpers.

use anyhow::{Context, Result};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::Instant;

/// Whether readers skip their checksums: in the fuzz targets, which cannot
/// forge them, and in a test process that replays the targets' inputs
/// (`MOSAIC_TEST_NO_SUMS`, read in test builds only).
pub fn skip_sums() -> bool {
    #[cfg(test)]
    {
        static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SKIP.get_or_init(|| std::env::var_os("MOSAIC_TEST_NO_SUMS").is_some()) {
            return true;
        }
    }
    cfg!(fuzzing)
}

/// How much work an ordered pipeline may have under way, in the weights
/// of its items.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    /// Items are started while the items being worked on weigh less than
    /// this. An item at least this heavy does not count, but only one such
    /// item is worked on at a time.
    pub active: u64,
    /// No item is started while the results that wait for an earlier item
    /// weigh this much.
    pub waiting: u64,
}

/// Run `work` on every item in parallel and hand the results to `consume`
/// in the order of the items, on the calling thread.
///
/// Every item is a task of its own, started in order as the window allows,
/// so the pool always has tasks to take and a result is consumed as soon
/// as it is next in line. A slow item at the head of the line does not
/// stop the pool: the items behind it are worked on and their results
/// wait, up to `window.waiting`.
/// Called from a thread of the pool it uses, that thread works on the
/// pool's tasks while it waits for a result.
///
/// The time the calling thread spends consuming and the time it waits for
/// results are added up for `Phases`: a phase that consumes for most of
/// its wall time is limited by that one thread, whatever the pool does.
/// The next message, or None once every sender is gone. On a thread of
/// the pool, run the pool's tasks while none is there: the senders may be
/// tasks that only this thread is left to run.
pub fn recv<T>(rx: &mpsc::Receiver<T>) -> Option<T> {
    if rayon::current_thread_index().is_none() {
        return rx.recv().ok();
    }
    loop {
        match rx.try_recv() {
            Ok(v) => return Some(v),
            Err(mpsc::TryRecvError::Disconnected) => return None,
            Err(mpsc::TryRecvError::Empty) => {
                if rayon::yield_now() != Some(rayon::Yield::Executed) {
                    match rx.recv_timeout(std::time::Duration::from_millis(1)) {
                        Ok(v) => return Some(v),
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => return None,
                    }
                }
            }
        }
    }
}

pub fn in_order<I: Sync, T: Send>(
    items: &[I],
    window: Window,
    weight: impl Fn(&I) -> u64,
    work: impl Fn(&I) -> T + Sync,
    mut consume: impl FnMut(T) -> Result<()>,
) -> Result<()> {
    /// Tells the consumer if the task ends without a result.
    struct Report<T>(mpsc::Sender<(usize, Option<T>)>, usize, bool);
    impl<T> Drop for Report<T> {
        fn drop(&mut self) {
            if !self.2 {
                let _ = self.0.send((self.1, None));
            }
        }
    }
    let work = &work;
    let weights: Vec<u64> = items.iter().map(weight).collect();
    let (tx, rx) = mpsc::channel::<(usize, Option<T>)>();
    rayon::in_place_scope(|s| {
        // Results of items `head..next`, by position.
        let mut ready: std::collections::VecDeque<Option<T>> = Default::default();
        let (mut head, mut next) = (0usize, 0usize);
        let (mut active, mut waiting, mut oversize) = (0u64, 0u64, false);
        while head < items.len() {
            while next < items.len() {
                let w = weights[next];
                let room = if w >= window.active {
                    !oversize
                } else {
                    active < window.active
                };
                if next != head && !(room && waiting < window.waiting) {
                    break;
                }
                if w >= window.active {
                    oversize = true;
                } else {
                    active += w;
                }
                let (i, item) = (next, &items[next]);
                let tx = tx.clone();
                s.spawn(move |_| {
                    let mut report = Report(tx, i, false);
                    let out = work(item);
                    report.2 = true;
                    // The receiver is gone if the consumer failed.
                    let _ = report.0.send((i, Some(out)));
                });
                ready.push_back(None);
                next += 1;
            }
            let t0 = Instant::now();
            let (i, out) = recv(&rx).context("a worker stopped without a result")?;
            let t1 = Instant::now();
            WAIT_NS.fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
            let out = out.context("a worker stopped without a result")?;
            *ready.get_mut(i - head).context("result out of range")? = Some(out);
            if weights[i] >= window.active {
                oversize = false;
            } else {
                active -= weights[i];
            }
            waiting += weights[i];
            while let Some(Some(_)) = ready.front() {
                if let Some(Some(out)) = ready.pop_front() {
                    consume(out)?;
                }
                waiting -= weights[head];
                head += 1;
            }
            CONSUME_NS.fetch_add(t1.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Ok(())
    })
}

static CONSUME_NS: AtomicU64 = AtomicU64::new(0);
static WAIT_NS: AtomicU64 = AtomicU64::new(0);

/// User plus system CPU seconds of this process so far.
pub fn cpu_seconds() -> f64 {
    // SAFETY: getrusage fills the struct it is given.
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    tv(ru.ru_utime) + tv(ru.ru_stime)
}

/// Peak resident set size in MiB.
pub fn peak_rss_mib() -> f64 {
    // SAFETY: as above.
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    if cfg!(target_os = "macos") {
        ru.ru_maxrss as f64 / (1024.0 * 1024.0)
    } else {
        ru.ru_maxrss as f64 / 1024.0
    }
}

/// Anonymous resident memory of the process now, in MiB: what it has
/// allocated, without the files it has mapped. Linux only.
pub fn anon_rss_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("RssAnon:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / 1024.0)
}

/// Watches the anonymous memory of the process from a thread of its own
/// and reports the largest value seen. A reader that maps its input has the
/// file's pages in its peak RSS; this is the part that is the reader's own.
pub struct AnonPeak {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    watcher: Option<std::thread::JoinHandle<f64>>,
}

impl AnonPeak {
    pub fn start() -> AnonPeak {
        use std::sync::atomic::Ordering;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = stop.clone();
        let watcher = std::thread::spawn(move || {
            let mut peak = 0f64;
            while !flag.load(Ordering::Relaxed) {
                peak = peak.max(anon_rss_mib().unwrap_or(0.0));
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            peak.max(anon_rss_mib().unwrap_or(0.0))
        });
        AnonPeak {
            stop,
            watcher: Some(watcher),
        }
    }

    /// Largest value seen, or `None` where the system does not report it.
    pub fn finish(mut self) -> Option<f64> {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let peak = self.watcher.take()?.join().ok()?;
        (peak > 0.0).then_some(peak)
    }
}

/// Wall and CPU time of named phases.
pub struct Phases {
    start: Instant,
    cpu: f64,
    pub rows: Vec<(String, f64, f64)>,
}

impl Default for Phases {
    fn default() -> Self {
        Phases {
            start: Instant::now(),
            cpu: cpu_seconds(),
            rows: Vec::new(),
        }
    }
}

impl Phases {
    pub fn mark(&mut self, name: &str) {
        let wall = self.start.elapsed().as_secs_f64();
        let cpu = cpu_seconds();
        self.rows.push((name.to_string(), wall, cpu - self.cpu));
        let consume = CONSUME_NS.swap(0, Ordering::Relaxed) as f64 / 1e9;
        let wait = WAIT_NS.swap(0, Ordering::Relaxed) as f64 / 1e9;
        if consume + wait > 0.0 {
            eprintln!(
                "  {name}: {wall:.2} s wall, {:.2} s cpu; its one consuming thread worked {consume:.2} s and waited {wait:.2} s",
                cpu - self.cpu
            );
        } else {
            eprintln!("  {name}: {wall:.2} s wall, {:.2} s cpu", cpu - self.cpu);
        }
        self.start = Instant::now();
        self.cpu = cpu;
    }
}

pub fn mib(b: u64) -> f64 {
    b as f64 / (1024.0 * 1024.0)
}

/// View a slice of plain integers as bytes.
pub fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: T is a plain integer type or array of them at every call site;
    // any byte pattern is a valid u8.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_order_keeps_order_and_its_window() {
        use std::sync::atomic::AtomicUsize;
        // Weights from 1 to 100; the lightest items are the slowest.
        let items: Vec<u64> = (0..300u64).map(|i| 1 + (i * 37) % 100).collect();
        let (now, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let mut seen = Vec::new();
        let window = Window {
            active: 250,
            waiting: 1000,
        };
        in_order(
            &items,
            window,
            |&w| w,
            |&w| {
                let n = now.fetch_add(w as usize, Ordering::SeqCst) + w as usize;
                peak.fetch_max(n, Ordering::SeqCst);
                if w == 1 {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                now.fetch_sub(w as usize, Ordering::SeqCst);
                w
            },
            |w| {
                seen.push(w);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(seen, items);
        // Less than the bound before the last start: at most the bound and
        // one item.
        assert!(peak.load(Ordering::SeqCst) < 250 + 100);

        // Items at least as heavy as the bound go one at a time, next to
        // the lighter ones.
        let items = [1000u64, 1, 1000, 1, 1, 1000, 1];
        let (big, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let mut seen = Vec::new();
        let window = Window {
            active: 10,
            waiting: 5000,
        };
        in_order(
            &items,
            window,
            |&w| w,
            |&w| {
                if w == 1000 {
                    most.fetch_max(big.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    big.fetch_sub(1, Ordering::SeqCst);
                }
                w
            },
            |w| {
                seen.push(w);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(seen, items);
        assert_eq!(most.load(Ordering::SeqCst), 1);

        // An error from the consumer stops the pipeline.
        let mut n = 0;
        let window = Window {
            active: 4,
            waiting: 4,
        };
        let r = in_order(
            &[1u64; 100],
            window,
            |&w| w,
            |&w| w,
            |_| {
                n += 1;
                if n == 3 {
                    anyhow::bail!("stop");
                }
                Ok(())
            },
        );
        assert!(r.is_err());
        assert_eq!(n, 3);
        let none: [u64; 0] = [];
        in_order(&none, window, |&w| w, |&w| w, |_| Ok(())).unwrap();
    }
}

/// Damaged copies of good input, for tests that a parser returns an error
/// and does not panic.
#[cfg(test)]
pub(crate) mod fuzz {
    pub struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        pub fn below(&mut self, n: usize) -> usize {
            (self.next() % n.max(1) as u64) as usize
        }
    }

    /// A copy of `good` with one to three random changes, at or after
    /// `from` (to leave a header alone, for instance).
    pub fn mutate(rng: &mut Rng, good: &[u8], from: usize) -> Vec<u8> {
        let mut b = good.to_vec();
        for _ in 0..1 + rng.below(3) {
            let from = from.min(b.len());
            let at = from + rng.below(b.len() - from + 1);
            match rng.below(7) {
                0 if at < b.len() => b[at] ^= 1 << rng.below(8),
                1 if at < b.len() => b[at] = rng.next() as u8,
                2 => b.truncate(at),
                3 => b.extend((0..1 + rng.below(40)).map(|_| rng.next() as u8)),
                4 if at < b.len() => {
                    let n = (1 + rng.below(16)).min(b.len() - at);
                    b[at..at + n].fill(if rng.next() & 1 == 0 { 0 } else { 0xff });
                }
                5 if at < b.len() => {
                    let n = (1 + rng.below(32)).min(b.len() - at);
                    let piece = b[at..at + n].to_vec();
                    let to = from + rng.below(b.len() - from + 1);
                    b.splice(to..to, piece);
                }
                _ => {
                    // A varint as long as it can be.
                    let n = (1 + rng.below(10)).min(b.len().saturating_sub(at));
                    b[at..at + n].fill(0x80 | rng.next() as u8);
                }
            }
        }
        b
    }

    /// Run `f` and fail the test with `what` if it panics.
    pub fn no_panic(what: &str, f: impl FnOnce()) {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err() {
            panic!("{what}: the parser panicked");
        }
    }
}

/// A directory for one test under the system temp directory, removed when
/// the value is dropped: when the test returns or panics. Whatever an
/// earlier run left under the same name is removed first.
#[cfg(test)]
pub struct TestDir(std::path::PathBuf);

#[cfg(test)]
impl TestDir {
    pub fn new(name: impl AsRef<std::path::Path>) -> TestDir {
        let p = std::env::temp_dir().join(name);
        std::fs::remove_dir_all(&p).ok();
        std::fs::create_dir_all(&p).unwrap();
        TestDir(p)
    }
}

#[cfg(test)]
impl Drop for TestDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

#[cfg(test)]
impl std::ops::Deref for TestDir {
    type Target = std::path::Path;
    fn deref(&self) -> &std::path::Path {
        &self.0
    }
}

#[cfg(test)]
impl AsRef<std::path::Path> for TestDir {
    fn as_ref(&self) -> &std::path::Path {
        &self.0
    }
}
