//! Derive an applicable osmChange from two snapshots.
use crate::{
    batch::Batch,
    block::{Decoder, M_ALL},
    osc::{self, Change},
    store::Store,
};
use anyhow::{bail, Result};
use std::{collections::BTreeMap, path::Path};

pub fn derive(before: &Path, after: &Path, output: &Path) -> Result<()> {
    crate::pbfwrite::check_output(before, output)?;
    crate::pbfwrite::check_output(after, output)?;
    let a = Store::open(before, false)?;
    let b = Store::open(after, false)?;
    let mut old = read_all(&a)?;
    let new = read_all(&b)?;
    let mut changes = Vec::new();
    for (key, c) in new {
        if let Some(prior) = old.remove(&key) {
            if prior == c {
                continue;
            }
            if (c.version, c.ts) < (prior.version, prior.ts) {
                bail!("element {:?} goes backwards in version or timestamp; cannot derive an applicable diff", key);
            }
        }
        changes.push(c);
    }
    for (_, mut c) in old {
        c.delete = true;
        changes.push(c);
    }
    changes.sort_unstable_by_key(|c| (c.kind, c.id));
    a.finish_read()?;
    b.finish_read()?;
    // Refuse overwriting existing outputs, including hard links to inputs.
    let mut out = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    if output.extension().is_some_and(|e| e == "gz") {
        let mut gz = flate2::write::GzEncoder::new(out, flate2::Compression::default());
        osc::write(&mut gz, &changes)?;
        use std::io::Write;
        gz.finish()?.flush()?;
    } else {
        osc::write(&mut out, &changes)?;
    }
    Ok(())
}

fn read_all(store: &Store) -> Result<BTreeMap<(u8, i64), Change>> {
    let mut out = BTreeMap::new();
    let mut dec = Decoder::new()?;
    for (addr, ext) in store.dir.iter()? {
        let mut b = Batch::new();
        dec.decode(&store.block(addr, ext)?, M_ALL, &mut b)?;
        let strings = (0..b.strings.len())
            .map(|i| std::str::from_utf8(b.strings.get(i as u32)))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let s = |_: &Batch, id: u32| strings[id as usize].to_owned();
        for r in 0..b.n_id.len() {
            let m = b.n_meta[r];
            let c = Change {
                kind: 0,
                id: b.n_id[r],
                version: m.version,
                ts: m.ts,
                cs: m.cs,
                uid: m.uid,
                user: s(&b, m.user),
                lon: b.n_lon[r],
                lat: b.n_lat[r],
                tags: b.n_tag[r]
                    .range()
                    .map(|i| (s(&b, b.nt_key[i]), s(&b, b.nt_val[i])))
                    .collect(),
                ..Default::default()
            };
            if out.insert((0, c.id), c).is_some() {
                bail!("node stored twice");
            }
        }
        for r in 0..b.w_id.len() {
            let m = b.w_meta[r];
            let c = Change {
                kind: 1,
                id: b.w_id[r],
                version: m.version,
                ts: m.ts,
                cs: m.cs,
                uid: m.uid,
                user: s(&b, m.user),
                tags: b.w_tag[r]
                    .range()
                    .map(|i| (s(&b, b.wt_key[i]), s(&b, b.wt_val[i])))
                    .collect(),
                refs: b.way_refs(r as u32).to_vec(),
                ..Default::default()
            };
            if out.insert((1, c.id), c).is_some() {
                bail!("way stored twice");
            }
        }
        for r in 0..b.r_id.len() {
            let m = b.r_meta[r];
            let c = Change {
                kind: 2,
                id: b.r_id[r],
                version: m.version,
                ts: m.ts,
                cs: m.cs,
                uid: m.uid,
                user: s(&b, m.user),
                tags: b.r_tag[r]
                    .range()
                    .map(|i| (s(&b, b.rt_key[i]), s(&b, b.rt_val[i])))
                    .collect(),
                members: b.r_mem[r]
                    .range()
                    .map(|i| (b.m_type[i], b.m_ref[i], s(&b, b.m_role[i])))
                    .collect(),
                ..Default::default()
            };
            if out.insert((2, c.id), c).is_some() {
                bail!("relation stored twice");
            }
        }
    }
    Ok(out)
}
