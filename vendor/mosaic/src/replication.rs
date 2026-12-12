//! Replication sources: the `state.txt` files and osmChange diffs that
//! planet.openstreetmap.org and Geofabrik publish under a base URL, and
//! `mosaic update`, which applies them to a file in order.
//!
//! Sequence number *n* lives at `AAA/BBB/CCC.osc.gz` and
//! `AAA/BBB/CCC.state.txt`, with `AAABBBCCC` its nine digits; the newest
//! state is `state.txt` at the base.

use crate::{apply, osc, store, util};
use anyhow::{bail, Context, Result};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The largest diff or state file read, in bytes. A daily planet diff is
/// well under 1 GiB.
const MAX_BODY: u64 = 4 << 30;

/// Attempts per file before a network error ends the run.
const ATTEMPTS: u32 = 4;

/// A replication state: the diffs up to `seq` bring data to time `ts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    pub seq: i64,
    /// Seconds since 1970.
    pub ts: i64,
}

impl State {
    /// Parse a `state.txt`: Java properties with `sequenceNumber` and
    /// `timestamp`, the colons of which are escaped.
    pub fn parse(text: &str) -> Result<State> {
        let mut seq = None;
        let mut ts = None;
        for line in text.lines() {
            let line = line.trim();
            if line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let v = v.trim().replace('\\', "");
            match k.trim() {
                "sequenceNumber" => {
                    seq = Some(
                        v.parse::<i64>()
                            .ok()
                            .filter(|&n| (0..1_000_000_000).contains(&n))
                            .with_context(|| format!("bad sequenceNumber {v:?}"))?,
                    )
                }
                "timestamp" => ts = Some(osc::parse_timestamp(&v)? as i64),
                _ => {}
            }
        }
        match (seq, ts) {
            (Some(seq), Some(ts)) => Ok(State { seq, ts }),
            _ => bail!("not a replication state: no sequenceNumber or no timestamp"),
        }
    }
}

/// The path of a sequence number below the base, without extension.
pub fn seq_path(seq: i64) -> String {
    format!(
        "{:03}/{:03}/{:03}",
        seq / 1_000_000,
        seq / 1000 % 1000,
        seq % 1000
    )
}

/// Where diffs come from: an HTTP(S) base URL, or a local directory laid
/// out the same way (`file://` URL or plain path), as a mirror is.
pub struct Source {
    base: String,
    agent: Option<ureq::Agent>,
}

impl Source {
    pub fn new(base: &str) -> Result<Source> {
        let base = base.trim().trim_end_matches('/').to_string();
        if base.is_empty() {
            bail!("empty replication URL");
        }
        let agent = if base.starts_with("http://") || base.starts_with("https://") {
            // ring rather than aws-lc-rs: it builds for every release
            // target with a C compiler alone. Its want of post-quantum key
            // exchange does not matter for public data.
            #[allow(deprecated)]
            let ring = rustls::crypto::ring::default_provider();
            let tls = ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::Rustls)
                .root_certs(ureq::tls::RootCerts::WebPki)
                .unversioned_rustls_crypto_provider(Arc::new(ring))
                .build();
            let config = ureq::Agent::config_builder()
                .tls_config(tls)
                .user_agent(format!("mosaic/{}", env!("CARGO_PKG_VERSION")))
                .http_status_as_error(false)
                .timeout_connect(Some(Duration::from_secs(30)))
                .timeout_recv_body(Some(Duration::from_secs(600)))
                .build();
            Some(ureq::Agent::new_with_config(config))
        } else if base.contains("://") && !base.starts_with("file://") {
            bail!("replication URL {base} is not http, https or file");
        } else {
            None
        };
        Ok(Source { base, agent })
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    /// The bytes of a file below the base, or none if there is no such
    /// file. Network errors are retried a few times.
    fn get(&self, rel: &str) -> Result<Option<Vec<u8>>> {
        let url = format!("{}/{rel}", self.base);
        let Some(agent) = &self.agent else {
            let path = PathBuf::from(url.strip_prefix("file://").unwrap_or(&url));
            return match std::fs::read(&path) {
                Ok(b) => Ok(Some(b)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(e).with_context(|| format!("read {}", path.display())),
            };
        };
        let mut wait = Duration::from_secs(2);
        let mut attempt = 1;
        loop {
            let r: Result<Option<Vec<u8>>> = (|| {
                let mut resp = agent.get(&url).call()?;
                match resp.status().as_u16() {
                    200 => Ok(Some(
                        resp.body_mut()
                            .with_config()
                            .limit(MAX_BODY)
                            .read_to_vec()?,
                    )),
                    404 | 410 => Ok(None),
                    s => bail!("HTTP status {s}"),
                }
            })();
            match r {
                Ok(v) => return Ok(v),
                Err(e) if attempt < ATTEMPTS => {
                    eprintln!("{url}: {e:#}; trying again in {} s", wait.as_secs());
                    std::thread::sleep(wait);
                    wait *= 4;
                    attempt += 1;
                }
                Err(e) => return Err(e).with_context(|| format!("fetch {url}")),
            }
        }
    }

    fn state_at(&self, rel: &str) -> Result<Option<State>> {
        match self.get(rel)? {
            None => Ok(None),
            Some(b) => State::parse(&String::from_utf8_lossy(&b))
                .map(Some)
                .with_context(|| format!("{}/{rel}", self.base)),
        }
    }

    /// The newest state.
    pub fn latest(&self) -> Result<State> {
        self.state_at("state.txt")?
            .with_context(|| format!("{}/state.txt not found", self.base))
    }

    /// The state of a sequence number, if the source has it.
    pub fn state(&self, seq: i64) -> Result<Option<State>> {
        self.state_at(&format!("{}.state.txt", seq_path(seq)))
    }

    /// The parsed diff of a sequence number.
    pub fn diff(&self, seq: i64) -> Result<Vec<osc::Change>> {
        let rel = format!("{}.osc.gz", seq_path(seq));
        let bytes = self
            .get(&rel)?
            .with_context(|| format!("{}/{rel} not found", self.base))?;
        osc::read_from(
            std::io::BufReader::new(flate2::read::MultiGzDecoder::new(&bytes[..])),
            osc::Limits::for_file(bytes.len() as u64, true),
        )
        .with_context(|| format!("{}/{rel}", self.base))
    }

    /// The newest sequence number whose timestamp is not after `ts`: data
    /// at time `ts` is brought up to date by the diffs after it. Diffs from
    /// there may hold changes the data has already; applying them again
    /// leaves it as it is.
    pub fn seq_for_time(&self, ts: i64, latest: State) -> Result<i64> {
        if ts >= latest.ts {
            return Ok(latest.seq);
        }
        let need = |seq: i64| -> Result<State> {
            self.state(seq)?.with_context(|| {
                format!(
                    "{} has no state {seq}, so the diffs that follow {} cannot be found",
                    self.base,
                    osc::format_timestamp(ts as u32)
                )
            })
        };
        // Step back, doubling the step, to a state at or before ts. A
        // source keeps a limited history: past its oldest state, find
        // that state, and start there if it is old enough.
        let mut hi = latest.seq;
        let mut step = 1i64;
        let lo = loop {
            let seq = (hi - step).max(0);
            let Some(s) = self.state(seq)? else {
                let (mut gone, mut kept) = (seq, hi);
                while kept - gone > 1 {
                    let mid = gone + (kept - gone) / 2;
                    if self.state(mid)?.is_some() {
                        kept = mid;
                    } else {
                        gone = mid;
                    }
                }
                if need(kept)?.ts <= ts {
                    break kept;
                }
                bail!(
                    "the oldest state {} keeps, {kept}, is after the data ({})",
                    self.base,
                    osc::format_timestamp(ts as u32)
                );
            };
            if s.ts <= ts {
                break seq;
            }
            if seq == 0 {
                bail!(
                    "{} begins after {}",
                    self.base,
                    osc::format_timestamp(ts as u32)
                );
            }
            hi = seq;
            step *= 2;
        };
        // Then halve: ts(lo) <= ts < ts(hi).
        let (mut lo, mut hi) = (lo, hi);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if need(mid)?.ts <= ts {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(lo)
    }
}

/// Options of `mosaic update`.
pub struct UpdateOpts {
    /// Replication base URL to use instead of the file's.
    pub url: Option<String>,
    /// Apply at most this many diffs.
    pub max_diffs: Option<u64>,
}

/// Bring a file up to date from its replication source, one commit per
/// diff. Each commit records the diff's sequence number and timestamp, so
/// an interrupted run continues where it stopped. Returns the number of
/// diffs applied.
pub fn update(store: &mut store::Store, opts: &UpdateOpts) -> Result<u64> {
    let url = match (&opts.url, store.sb.repl_url.as_str()) {
        (Some(u), _) => u.trim().trim_end_matches('/').to_string(),
        (None, "") => bail!(
            "the file has no replication URL; give one with --url, e.g. \
             https://planet.openstreetmap.org/replication/minute"
        ),
        (None, u) => u.to_string(),
    };
    if url.len() > store::MAX_URL {
        bail!("replication URL longer than {} bytes", store::MAX_URL);
    }
    let src = Source::new(&url)?;
    let latest = src.latest()?;
    // Sequence numbers of one source mean nothing in another.
    let same_source = store.sb.repl_url.trim_end_matches('/') == src.base();
    let at = if store.sb.repl_seq > 0 && same_source {
        store.sb.repl_seq
    } else if store.sb.repl_ts > 0 {
        let seq = src.seq_for_time(store.sb.repl_ts, latest)?;
        println!(
            "data at {}: starting after state {seq} of {}",
            osc::format_timestamp(store.sb.repl_ts as u32),
            src.base()
        );
        seq
    } else {
        bail!("the file has no replication timestamp or sequence number to start from");
    };
    if at > latest.seq {
        bail!(
            "the file is at sequence {at}, past the newest state of {} ({})",
            src.base(),
            latest.seq
        );
    }
    let last = match opts.max_diffs {
        Some(m) => latest.seq.min(at.saturating_add(m as i64)),
        None => latest.seq,
    };
    if at == latest.seq {
        println!(
            "up to date: sequence {at}, {}",
            osc::format_timestamp(store.sb.repl_ts as u32)
        );
        return Ok(0);
    }
    if !same_source {
        store.sb.repl_url = src.base().to_string();
    }
    let t0 = Instant::now();
    let mut n = 0;
    for seq in at + 1..=last {
        let t = Instant::now();
        let state = src
            .state(seq)?
            .with_context(|| format!("{} has no state {seq}", src.base()))?;
        let changes = src.diff(seq)?;
        let mut ap = apply::Applier::new(store)?;
        ap.state = Some(state);
        ap.apply(&changes)?;
        let st = ap.stats.clone();
        drop(ap);
        n += 1;
        println!(
            "{seq} {}: {} changes, applied {:?}, {:.2} s",
            osc::format_timestamp(state.ts as u32),
            changes.len(),
            st.applied,
            t.elapsed().as_secs_f64()
        );
    }
    println!(
        "updated {n} diffs to sequence {last}, {}{}; {:.2} s, peak RSS {:.0} MiB",
        osc::format_timestamp(store.sb.repl_ts as u32),
        if last < latest.seq {
            format!(" ({} more to go)", latest.seq - last)
        } else {
            String::new()
        },
        t0.elapsed().as_secs_f64(),
        util::peak_rss_mib()
    );
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_state_files() {
        let s = State::parse(
            "#Tue Dec 09 10:01:02 UTC 2026\nsequenceNumber=4321\ntimestamp=2026-12-09T10\\:00\\:00Z\n",
        )
        .unwrap();
        assert_eq!(s.seq, 4321);
        assert_eq!(osc::format_timestamp(s.ts as u32), "2026-12-09T10:00:00Z");
        assert!(State::parse("sequenceNumber=1\n").is_err());
        assert!(State::parse("timestamp=2026-12-09T10\\:00\\:00Z\n").is_err());
        assert!(State::parse("sequenceNumber=-1\ntimestamp=2026-12-09T10\\:00\\:00Z").is_err());
        assert!(State::parse("<html>not found</html>").is_err());
    }

    #[test]
    fn sequence_paths() {
        assert_eq!(seq_path(0), "000/000/000");
        assert_eq!(seq_path(4321), "000/004/321");
        assert_eq!(seq_path(7_404_200), "007/404/200");
    }

    /// A local source with states 10..=40, an hour apart.
    fn source(dir: &std::path::Path) -> Source {
        let t0 = 1_800_000_000i64;
        let write = |rel: &str, seq: i64| {
            let p = dir.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            let ts = osc::format_timestamp((t0 + seq * 3600) as u32).replace(':', "\\:");
            std::fs::write(p, format!("sequenceNumber={seq}\ntimestamp={ts}\n")).unwrap();
        };
        for seq in 10..=40 {
            write(&format!("{}.state.txt", seq_path(seq)), seq);
        }
        write("state.txt", 40);
        Source::new(&format!("file://{}", dir.display())).unwrap()
    }

    #[test]
    fn finds_the_state_before_a_time() {
        let dir = crate::util::TestDir::new(format!("mosaic-repl-{}", std::process::id()));
        let src = source(&dir);
        let latest = src.latest().unwrap();
        assert_eq!(latest.seq, 40);
        let at = |seq: i64, plus: i64| 1_800_000_000 + seq * 3600 + plus;
        for seq in 10..=40 {
            assert_eq!(src.seq_for_time(at(seq, 0), latest).unwrap(), seq);
            if seq < 40 {
                assert_eq!(src.seq_for_time(at(seq, 1), latest).unwrap(), seq);
                assert_eq!(src.seq_for_time(at(seq + 1, -1), latest).unwrap(), seq);
            }
        }
        assert_eq!(src.seq_for_time(at(50, 0), latest).unwrap(), 40);
        // Before the oldest state the source keeps.
        let e = src.seq_for_time(at(9, 0), latest).unwrap_err();
        assert!(format!("{e:#}").contains("oldest state"), "{e:#}");
        assert!(src.state(99).unwrap().is_none());
    }
}
