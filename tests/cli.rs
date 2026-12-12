//! The command line, run as a user runs it.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn mosaic(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mosaic"))
        .args(args)
        .output()
        .expect("run mosaic")
}

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

/// A directory under the system temp directory, removed on drop.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("mosaic-cli-{name}-{}", std::process::id()));
        std::fs::remove_dir_all(&p).ok();
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

fn text(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

#[test]
fn version() {
    let o = mosaic(&["--version"]);
    assert!(o.status.success());
    assert_eq!(
        String::from_utf8_lossy(&o.stdout).trim(),
        format!("mosaic {} (format 1.0)", env!("CARGO_PKG_VERSION"))
    );
}

/// An extract written over the file it reads is refused, and the file
/// stays as it was.
#[test]
fn extract_refuses_its_own_input() {
    let d = Dir::new("extract-self");
    let f = d.0.join("f.mosaic");
    std::fs::copy(data("fixture.mosaic"), &f).unwrap();
    let before = std::fs::read(&f).unwrap();
    let fs = f.to_str().unwrap();
    let o = mosaic(&["extract", fs, fs, "--bbox", "-180,-90,180,90"]);
    assert!(!o.status.success());
    assert!(text(&o).contains("is the file being read"), "{}", text(&o));
    assert_eq!(std::fs::read(&f).unwrap(), before);
}

fn ok(o: Output) -> String {
    let t = text(&o);
    assert!(o.status.success(), "{t}");
    t
}

/// The elements of the fixture with its diff applied, read from a copy:
/// a reader leaves a lock file next to the file it reads.
fn applied_elements(d: &Path) -> String {
    let f = d.join("fixture-applied.mosaic");
    std::fs::copy(data("fixture-applied.mosaic"), &f).unwrap();
    elements(&f)
}

/// `mosaic digest` without the generation: the elements of a file.
fn elements(f: &Path) -> String {
    let t = ok(mosaic(&["digest", f.to_str().unwrap()]));
    t.split_once(" counts ").unwrap().1.trim().to_string()
}

fn state(seq: u64, ts: &str) -> String {
    format!(
        "#written by a test\nsequenceNumber={seq}\ntimestamp={}\n",
        ts.replace(':', "\\:")
    )
}

/// A replication source in a directory: state 100, then state 101 whose
/// diff is the fixture's. And a copy of the fixture at state 100, from
/// which `update` finds its way to 101 by the timestamp alone.
fn update_setup(d: &Path) -> (PathBuf, String) {
    let src = d.join("src");
    std::fs::create_dir_all(src.join("000/000")).unwrap();
    std::fs::write(
        src.join("000/000/100.state.txt"),
        state(100, "2026-11-30T00:00:00Z"),
    )
    .unwrap();
    std::fs::write(
        src.join("000/000/101.state.txt"),
        state(101, "2026-11-30T01:00:00Z"),
    )
    .unwrap();
    std::fs::copy(data("fixture.osc.gz"), src.join("000/000/101.osc.gz")).unwrap();
    std::fs::write(src.join("state.txt"), state(101, "2026-11-30T01:00:00Z")).unwrap();

    let f = d.join("base.mosaic");
    std::fs::copy(data("fixture.mosaic"), &f).unwrap();
    let empty = d.join("empty.osc");
    std::fs::write(&empty, "<osmChange version=\"0.6\"></osmChange>\n").unwrap();
    let st = d.join("100.state.txt");
    std::fs::write(&st, state(100, "2026-11-30T00:00:00Z")).unwrap();
    ok(mosaic(&[
        "apply",
        f.to_str().unwrap(),
        empty.to_str().unwrap(),
        "--state",
        st.to_str().unwrap(),
    ]));
    (f, format!("file://{}", src.display()))
}

/// Update applies the diffs after the file's state, records where it got
/// to, and then has nothing more to do. The elements are those of the
/// fixture with its diff applied.
#[test]
fn update_from_a_local_source() {
    let d = Dir::new("update");
    let (f, url) = update_setup(&d.0);
    let fs = f.to_str().unwrap();
    let t = ok(mosaic(&["update", fs, "--url", &url]));
    assert!(t.contains("updated 1 diffs to sequence 101"), "{t}");
    assert_eq!(elements(&f), applied_elements(&d.0));
    ok(mosaic(&["verify", fs]));
    // The URL is stored with the sequence number.
    let t = ok(mosaic(&["update", fs]));
    assert!(t.contains("up to date: sequence 101"), "{t}");
    // An export carries the sequence number again.
    let out = d.0.join("out.osm.pbf");
    ok(mosaic(&[
        "export",
        fs,
        out.to_str().unwrap(),
        "--compression",
        "none",
    ]));
    let pbf = std::fs::read(&out).unwrap();
    assert!(pbf.windows(url.len()).any(|w| w == url.as_bytes()));
    // A diff of a sequence number the file has is refused.
    let st = d.0.join("101.state.txt");
    std::fs::write(&st, state(101, "2026-11-30T01:00:00Z")).unwrap();
    let o = mosaic(&[
        "apply",
        fs,
        data("fixture.osc.gz").to_str().unwrap(),
        "--state",
        st.to_str().unwrap(),
    ]);
    assert!(!o.status.success());
    assert!(text(&o).contains("at sequence 101 already"), "{}", text(&o));
}

/// An update killed inside any of its writes and run again ends with the
/// file an uninterrupted update makes.
#[test]
fn update_killed_at_every_write() {
    let d = Dir::new("update-crash");
    let (base, url) = update_setup(&d.0);
    let want = applied_elements(&d.0);
    let f = d.0.join("f.mosaic");
    let fs = f.to_str().unwrap();
    let mut crashed = 0;
    for k in 1.. {
        assert!(k < 10_000, "update never finished");
        std::fs::copy(&base, &f).unwrap();
        let o = Command::new(env!("CARGO_BIN_EXE_mosaic"))
            .args(["update", fs, "--url", &url])
            .env("MOSAIC_CRASH_AT_WRITE", k.to_string())
            .output()
            .unwrap();
        if o.status.success() {
            break;
        }
        crashed += 1;
        // Killed before its commit, or after it.
        let t = ok(mosaic(&["update", fs, "--url", &url]));
        assert!(
            t.contains("updated 1 diffs to sequence 101") || t.contains("up to date: sequence 101"),
            "write {k}: {t}"
        );
        assert_eq!(elements(&f), want, "write {k}");
        let t = ok(mosaic(&["update", fs]));
        assert!(t.contains("up to date: sequence 101"), "write {k}: {t}");
    }
    assert!(crashed > 5, "only {crashed} writes");
}

/// Derived changes reconstruct the target snapshot, including deletions.
#[test]
fn derived_changes_round_trip() {
    let d = Dir::new("derive");
    let original = data("fixture.mosaic");
    let target = data("fixture-applied.mosaic");
    for suffix in ["osc", "osc.gz"] {
        let diff = d.0.join(format!("derived.{suffix}"));
        let copy = d.0.join(format!("copy-{suffix}.mosaic"));
        let pbf = d.0.join(format!("target-{suffix}.osm.pbf"));
        let o = mosaic(&[
            "derive-changes",
            original.to_str().unwrap(),
            target.to_str().unwrap(),
            diff.to_str().unwrap(),
        ]);
        assert!(o.status.success(), "{}", text(&o));
        std::fs::copy(&original, &copy).unwrap();
        let o = mosaic(&["apply", copy.to_str().unwrap(), diff.to_str().unwrap()]);
        assert!(o.status.success(), "{}", text(&o));
        let o = mosaic(&["export", target.to_str().unwrap(), pbf.to_str().unwrap()]);
        assert!(o.status.success(), "{}", text(&o));
        let o = mosaic(&["check", copy.to_str().unwrap(), pbf.to_str().unwrap()]);
        assert!(o.status.success(), "{}", text(&o));
        let o = mosaic(&["validate", copy.to_str().unwrap()]);
        assert!(o.status.success(), "{}", text(&o));
        let saved = std::fs::read(&diff).unwrap();
        let o = mosaic(&[
            "derive-changes",
            original.to_str().unwrap(),
            target.to_str().unwrap(),
            diff.to_str().unwrap(),
        ]);
        assert!(!o.status.success());
        assert_eq!(saved, std::fs::read(diff).unwrap());
    }
}

#[test]
fn conversion_and_area_extraction() {
    let d = Dir::new("conversion-extract");
    let source = data("fixture.osm.pbf");
    let file = d.0.join("built.mosaic");
    let exported = d.0.join("exported.osm.pbf");
    ok(mosaic(&[
        "build",
        source.to_str().unwrap(),
        file.to_str().unwrap(),
    ]));
    ok(mosaic(&["validate", file.to_str().unwrap()]));
    ok(mosaic(&[
        "export",
        file.to_str().unwrap(),
        exported.to_str().unwrap(),
    ]));
    ok(mosaic(&[
        "check",
        file.to_str().unwrap(),
        source.to_str().unwrap(),
    ]));
    let (expected, _) = mosaic::scan::digest_pbf(&source, false).unwrap();
    let (actual, _) = mosaic::scan::digest_pbf(&exported, false).unwrap();
    assert_eq!(expected.count, actual.count);
    assert_eq!(expected.sum, actual.sum);
    assert_eq!(expected.xor, actual.xor);

    // A box within the source bounds; polygon and box selectors must agree.
    let store = mosaic::store::Store::open(&file, false).unwrap();
    let b = store.sb.bbox;
    let mut longitudes = std::collections::HashSet::new();
    let mut decoder = mosaic::block::Decoder::new().unwrap();
    for (address, extent) in store.dir.iter().unwrap() {
        let mut batch = mosaic::batch::Batch::new();
        decoder
            .decode(
                &store.block(address, extent).unwrap(),
                mosaic::block::M_ALL,
                &mut batch,
            )
            .unwrap();
        longitudes.extend(batch.n_lon);
    }
    store.finish_read().unwrap();
    // Avoid nodes exactly on an edge: osmium box and polygon boundary rules differ.
    let mut east_coord = ((b.min_lon as i64 + b.max_lon as i64) / 2) as i32;
    while longitudes.contains(&east_coord) {
        east_coord += 1;
    }
    let west = (b.min_lon - 1) as f64 / 1e7;
    let south = (b.min_lat - 1) as f64 / 1e7;
    let east = east_coord as f64 / 1e7;
    let north = (b.max_lat + 1) as f64 / 1e7;
    let bbox = format!("{west:.7},{south:.7},{east:.7},{north:.7}");
    let poly = d.0.join("area.poly");
    std::fs::write(&poly, format!("area\n1\n{west:.7} {south:.7}\n{east:.7} {south:.7}\n{east:.7} {north:.7}\n{west:.7} {north:.7}\n{west:.7} {south:.7}\nEND\nEND\n")).unwrap();
    for strategy in ["simple", "complete_ways", "smart"] {
        let boxed = d.0.join(format!("box-{strategy}.osm.pbf"));
        let polygon = d.0.join(format!("poly-{strategy}.osm.pbf"));
        ok(mosaic(&[
            "extract",
            file.to_str().unwrap(),
            boxed.to_str().unwrap(),
            "--bbox",
            &bbox,
            "-s",
            strategy,
        ]));
        ok(mosaic(&[
            "extract",
            file.to_str().unwrap(),
            polygon.to_str().unwrap(),
            "--polygon",
            poly.to_str().unwrap(),
            "-s",
            strategy,
        ]));
        let (a, _) = mosaic::scan::digest_pbf(&boxed, false).unwrap();
        let (b, _) = mosaic::scan::digest_pbf(&polygon, false).unwrap();
        assert!(a.count[0] > 0, "extract should contain nodes");
        assert!(
            a.count[0] < expected.count[0],
            "extract should select a subset"
        );
        assert_eq!(a.count, b.count);
        assert_eq!(a.sum, b.sum);
        assert_eq!(a.xor, b.xor);
    }
    // Validate must actually detect damage, rather than merely open the header.
    let mut bytes = std::fs::read(&file).unwrap();
    bytes.fill(0);
    let damaged = d.0.join("damaged.mosaic");
    std::fs::write(&damaged, bytes).unwrap();
    assert!(!mosaic(&["validate", damaged.to_str().unwrap()])
        .status
        .success());
}
