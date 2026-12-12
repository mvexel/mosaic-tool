//! The envelope of every extent that is not an element block or a journal
//! segment: tree nodes and the free-space snapshot.
//!
//! ```text
//! envelope = kind:u8  flags:u8  raw_len:varint  stored_len:varint
//!            payload[stored_len]  checksum:u64
//! ```
//!
//! `flags` bit 0 says the payload is a zstd frame that inflates to
//! `raw_len` bytes; otherwise the payload is stored and `stored_len ==
//! raw_len`. The checksum is XXH3-64 of every byte before it. The extent
//! that holds an envelope may be longer than the envelope (the free list
//! is written into a reservation); the bytes after it are ignored.
//!
//! The kind is checked on read, so a pointer to the wrong extent is an
//! error, not garbage.

use crate::varint::{put_u, Rd};
use anyhow::{bail, Context, Result};
use std::borrow::Cow;
use std::cell::RefCell;
use std::io::Read;
use xxhash_rust::xxh3::xxh3_64;

/// A node of the directory tree.
pub const K_DIR_NODE: u8 = 1;
/// A node of an ID map tree.
pub const K_IDMAP_NODE: u8 = 2;
/// A node of the reference tree.
pub const K_REFS_NODE: u8 = 3;
/// The free-space snapshot.
pub const K_FREE: u8 = 4;

const F_ZSTD: u8 = 1;
/// Largest payload an envelope may declare, inflated. Tables of a planet
/// file are tens of MiB; this bounds what a corrupt length can allocate.
pub const MAX_RAW: usize = 1 << 30;
/// Most bytes a zstd frame inflates to per stored byte: an RLE block of
/// four bytes stands for up to 128 KiB. A frame that declares more is
/// damaged.
pub const ZSTD_MAX_RATIO: usize = 1 << 15;
/// A frame that declares at most this many bytes per stored byte, or at
/// most `EAGER_MIN` bytes, is inflated into a buffer of the declared size.
/// A larger one is inflated as a stream into a buffer that grows with what
/// the frame really holds, so a damaged length costs no memory.
const EAGER_RATIO: usize = 64;
const EAGER_MIN: usize = 1 << 20;
/// Payloads shorter than this are stored: a zstd frame header costs more
/// than it saves.
const MIN_DEFLATE: usize = 64;

thread_local! {
    /// Envelopes are small and many; setting a compressor up costs more
    /// than deflating one of them.
    static ZSTD: RefCell<Option<zstd::bulk::Compressor<'static>>> = const { RefCell::new(None) };
    /// The same for inflating: a tree lookup that misses the cache inflates
    /// one node, and the context cost more than the node.
    static UNZSTD: RefCell<Option<zstd::bulk::Decompressor<'static>>> = const { RefCell::new(None) };
}

/// Inflate the zstd frame `src`, which declares `raw_len` bytes, into
/// `out`. An error unless it holds exactly `raw_len` bytes.
pub fn inflate_to(
    d: &mut zstd::bulk::Decompressor<'static>,
    src: &[u8],
    raw_len: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    out.clear();
    if raw_len > src.len().saturating_mul(ZSTD_MAX_RATIO) {
        bail!("{} stored bytes cannot inflate to {raw_len}", src.len());
    }
    if let Ok(Some(n)) = zstd::zstd_safe::get_frame_content_size(src) {
        if n != raw_len as u64 {
            bail!("zstd frame holds {n} bytes, not {raw_len}");
        }
    }
    if raw_len <= src.len().saturating_mul(EAGER_RATIO).max(EAGER_MIN) {
        out.resize(raw_len, 0);
        let n = d
            .decompress_to_buffer(src, &mut out[..])
            .context("zstd decompress")?;
        if n != raw_len {
            bail!("inflated to {n} bytes, not {raw_len}");
        }
        return Ok(());
    }
    let mut r = zstd::stream::read::Decoder::with_buffer(src)
        .context("zstd decompress")?
        .take(raw_len as u64 + 1);
    r.read_to_end(out).context("zstd decompress")?;
    if out.len() != raw_len {
        bail!("inflated to {} bytes, not {raw_len}", out.len());
    }
    Ok(())
}

fn inflate(payload: &[u8], raw_len: usize) -> Result<Vec<u8>> {
    UNZSTD.with(|d| {
        let mut d = d.borrow_mut();
        let d = match &mut *d {
            Some(d) => d,
            none => none.insert(zstd::bulk::Decompressor::new()?),
        };
        let mut out = Vec::new();
        inflate_to(d, payload, raw_len, &mut out)?;
        Ok(out)
    })
}

fn deflate(raw: &[u8]) -> Option<Vec<u8>> {
    ZSTD.with(|c| {
        let mut c = c.borrow_mut();
        if c.is_none() {
            *c = zstd::bulk::Compressor::new(3).ok();
        }
        c.as_mut()?.compress(raw).ok()
    })
}

pub fn kind_name(kind: u8) -> &'static str {
    match kind {
        K_DIR_NODE => "directory node",
        K_IDMAP_NODE => "ID map node",
        K_REFS_NODE => "reference node",
        K_FREE => "free-space snapshot",
        _ => "unknown",
    }
}

/// Wrap `raw` as an envelope of `kind`, compressed when that is smaller.
pub fn wrap(kind: u8, raw: &[u8]) -> Vec<u8> {
    let packed = if raw.len() >= MIN_DEFLATE {
        deflate(raw).filter(|c| c.len() < raw.len())
    } else {
        None
    };
    let (flags, payload): (u8, &[u8]) = match &packed {
        Some(c) => (F_ZSTD, c),
        None => (0, raw),
    };
    let mut b = Vec::with_capacity(payload.len() + 20);
    b.push(kind);
    b.push(flags);
    put_u(&mut b, raw.len() as u64);
    put_u(&mut b, payload.len() as u64);
    b.extend_from_slice(payload);
    let h = xxh3_64(&b);
    b.extend_from_slice(&h.to_le_bytes());
    b
}

/// Check an envelope of `kind` and return its payload, inflated.
pub fn unwrap(kind: u8, b: &[u8]) -> Result<Cow<'_, [u8]>> {
    unwrap_max(kind, b, MAX_RAW)
}

/// The same for a payload of at most `max` bytes: a larger one is an error
/// before anything is inflated.
pub fn unwrap_max(kind: u8, b: &[u8], max: usize) -> Result<Cow<'_, [u8]>> {
    let name = kind_name(kind);
    if b.len() < 2 {
        bail!("{name}: truncated");
    }
    if b[0] != kind {
        bail!("{name}: extent holds a {} (kind {})", kind_name(b[0]), b[0]);
    }
    let flags = b[1];
    if flags & !F_ZSTD != 0 {
        bail!("{name}: unknown flags {flags:#x}");
    }
    let mut rd = Rd::new(&b[2..]);
    let raw_len = rd.get_u();
    let stored_len = rd.get_u();
    if rd.err || raw_len > MAX_RAW as u64 || stored_len > MAX_RAW as u64 {
        bail!("{name}: bad header");
    }
    if raw_len > max as u64 {
        bail!("{name}: payload of {raw_len} bytes, more than {max}");
    }
    let (raw_len, stored_len) = (raw_len as usize, stored_len as usize);
    let start = 2 + rd.pos();
    let end = start
        .checked_add(stored_len)
        .filter(|&e| e + 8 <= b.len())
        .with_context(|| format!("{name}: payload of {stored_len} bytes outside the extent"))?;
    let stored = u64::from_le_bytes(b[end..end + 8].try_into().unwrap_or([0; 8]));
    // The fuzz targets cannot forge checksums; they test what lies behind.
    if !crate::util::skip_sums() && stored != xxh3_64(&b[..end]) {
        bail!("{name}: checksum mismatch");
    }
    let payload = &b[start..end];
    if flags & F_ZSTD == 0 {
        if stored_len != raw_len {
            bail!("{name}: stored payload of {stored_len} bytes declares {raw_len}");
        }
        return Ok(Cow::Borrowed(payload));
    }
    let raw = inflate(payload, raw_len).with_context(|| format!("{name}: inflate"))?;
    Ok(Cow::Owned(raw))
}

/// Bytes an envelope of a payload of `raw_len` bytes can take at most:
/// header, the payload stored, checksum.
pub fn bound(raw_len: usize) -> usize {
    2 + 10 + 10 + raw_len + 8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_stored_and_compressed() {
        for raw in [
            vec![],
            vec![7u8; 10],
            vec![3u8; 10_000],
            (0..5000u32).map(|i| (i * 7919) as u8).collect(),
        ] {
            let b = wrap(K_FREE, &raw);
            assert!(b.len() <= bound(raw.len()));
            assert_eq!(unwrap(K_FREE, &b).unwrap().as_ref(), &raw[..]);
            // Trailing bytes of a reservation are ignored.
            let mut padded = b.clone();
            padded.resize(b.len() + 100, 0);
            assert_eq!(unwrap(K_FREE, &padded).unwrap().as_ref(), &raw[..]);
        }
    }

    /// Found by review: an envelope that declared a payload of 1 GiB made
    /// the reader allocate 1 GiB before it inflated a byte, and a tree node
    /// was checked against its 64 KiB limit only after inflating. Now the
    /// limit comes first, and a declared length is believed only as far as
    /// the frame really inflates.
    #[test]
    fn declared_lengths_are_not_trusted() {
        let raw = vec![9u8; 5000];
        let b = wrap(K_FREE, &raw);
        assert_eq!(b[1], F_ZSTD);
        // The same frame, declaring 1 GiB.
        let mut rd = Rd::new(&b[2..]);
        let (_, stored) = (rd.get_u(), rd.get_u());
        let payload = &b[2 + rd.pos()..2 + rd.pos() + stored as usize];
        let mut big = vec![K_FREE, F_ZSTD];
        put_u(&mut big, 1 << 30);
        put_u(&mut big, stored);
        big.extend_from_slice(payload);
        let h = xxh3_64(&big);
        big.extend_from_slice(&h.to_le_bytes());
        let err = format!("{:#}", unwrap(K_FREE, &big).unwrap_err());
        assert!(
            err.contains("cannot inflate") || err.contains("holds"),
            "{err}"
        );
        let err = format!("{:#}", unwrap_max(K_FREE, &big, 64 << 10).unwrap_err());
        assert!(err.contains("more than 65536"), "{err}");

        // Without a content size in the frame, the buffer grows with what
        // the frame holds, and the length is then found wrong.
        let mut rng = crate::util::fuzz::Rng(3);
        let noise: Vec<u8> = (0..50_000).map(|_| rng.next() as u8).collect();
        let mut c = zstd::bulk::Compressor::new(1).unwrap();
        c.set_parameter(zstd::stream::raw::CParameter::ContentSizeFlag(false))
            .unwrap();
        let packed = c.compress(&noise).unwrap();
        let mut d = zstd::bulk::Decompressor::new().unwrap();
        let mut out = Vec::new();
        let err = inflate_to(&mut d, &packed, 1 << 30, &mut out)
            .unwrap_err()
            .to_string();
        assert!(err.contains("inflated to 50000"), "{err}");
        assert!(out.capacity() < 1 << 20);
        inflate_to(&mut d, &packed, noise.len(), &mut out).unwrap();
        assert_eq!(out, noise);
        // One byte short, or one more, is an error in both ways.
        for n in [noise.len() - 1, noise.len() + 1] {
            assert!(inflate_to(&mut d, &packed, n, &mut out).is_err());
        }
    }

    #[test]
    fn wrong_kind_and_damage_are_errors() {
        let raw = vec![5u8; 1000];
        let b = wrap(K_DIR_NODE, &raw);
        assert!(unwrap(K_FREE, &b).is_err());
        for i in 0..b.len() {
            let mut bad = b.clone();
            bad[i] ^= 0x10;
            assert!(
                unwrap(K_DIR_NODE, &bad).is_err(),
                "flip at {i} went unnoticed"
            );
            assert!(unwrap(K_DIR_NODE, &b[..i]).is_err());
        }
    }
}
