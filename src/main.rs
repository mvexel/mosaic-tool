//! User-facing Mosaic command-line tool. Storage and codecs live in the
//! mosaic format library under vendor/mosaic; see vendor/README.md.
#![allow(clippy::type_complexity, clippy::too_many_arguments)]

use mosaic::{
    apply, block, build, derive, extract, osc, pbfwrite, polygon, regional, replication, scan, sim,
    store, tile, util, verify,
};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::time::Instant;

/// The tool's version and the file format version it reads and writes.
/// They are numbered apart: the format is specified in docs/format.md.
const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), " (format 1.0)");

#[derive(Parser)]
#[command(
    name = "mosaic",
    version = VERSION,
    about = "OpenStreetMap data stored by place, with inline geometry, kept current in place",
    long_about = "OpenStreetMap data stored by place, with inline geometry, kept current in place.\n\nBuild a file from a PBF, keep it current with `update` or `apply`, and \
write areas or the whole of it back to PBF with `extract` and `export`."
)]
struct Cli {
    /// Worker threads (default: all cores).
    #[arg(long, global = true)]
    jobs: Option<usize>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Convert a PBF to a Mosaic file.
    ///
    /// The PBF must be sorted by type and ID, as planet files, Geofabrik
    /// extracts and osmium output are. Input out of order, with an element
    /// twice, with IDs that cannot be stored, or damaged, is refused. An
    /// existing output is replaced only if it is a Mosaic file, or what an
    /// interrupted build left, that no one reads or writes.
    Build {
        input: PathBuf,
        output: PathBuf,
        /// Zoom of the tiles the input is sorted into before blocks are
        /// built. Deeper means smaller partitions and less memory, and a
        /// few more blocks: sparse areas are not gathered into a block
        /// above this zoom.
        #[arg(long, default_value_t = 11)]
        part_zoom: u8,
        /// Upper bound of the weight of one block, the sum of the estimated
        /// stored sizes of its elements (format.md, section 2).
        #[arg(long, default_value_t = 65536)]
        block_weight: u32,
        /// zstd level of the blocks.
        #[arg(long, default_value_t = 3)]
        level: i32,
        /// Size of one batch of scratch data, in MiB.
        #[arg(long, default_value_t = 4, hide = true)]
        spill_mib: usize,
        /// Memory for the partition buffers of all threads together, in MiB.
        #[arg(long, default_value_t = 512)]
        buffer_mib: usize,
        /// Directory for scratch files (default: that of the output).
        #[arg(long)]
        tmp: Option<PathBuf>,
        /// Do not wait for the data to reach the disk (for benchmarks).
        #[arg(long, hide = true)]
        no_sync: bool,
    },
    /// Fetch the diffs a file lacks from its replication source and apply
    /// them.
    ///
    /// The source is the replication base URL of the file, which a build
    /// takes from the PBF header (planet files and Geofabrik extracts carry
    /// one), or --url. Each diff is one commit that records its sequence
    /// number, so an interrupted update continues where it stopped. Stops
    /// when the file is up to date.
    Update {
        file: PathBuf,
        /// Replication base URL, e.g.
        /// https://planet.openstreetmap.org/replication/minute or
        /// https://download.geofabrik.de/europe/monaco-updates. Stored in
        /// the file for later updates. A local directory laid out the
        /// same way works too.
        #[arg(long)]
        url: Option<String>,
        /// Apply at most this many diffs.
        #[arg(long)]
        max_diffs: Option<u64>,
        /// Do not wait for the data to reach the disk (for benchmarks).
        #[arg(long, hide = true)]
        no_sync: bool,
    },
    /// Apply osmChange files in place, one commit per file.
    #[command(visible_alias = "apply-changes")]
    Apply {
        file: PathBuf,
        #[arg(required = true, num_args = 1..)]
        diffs: Vec<PathBuf>,
        /// The replication state file (state.txt) of the diff, when one
        /// diff is given: its sequence number and timestamp are recorded
        /// in the file. Without it the sequence number becomes unknown.
        #[arg(long)]
        state: Option<PathBuf>,
        /// Append one line of statistics per diff to this file.
        #[arg(long)]
        stats: Option<PathBuf>,
        /// Do not wait for the data to reach the disk (for benchmarks).
        #[arg(long, hide = true)]
        no_sync: bool,
    },
    /// Extract a box or a polygon to a PBF, by one of osmium's strategies.
    Extract {
        file: PathBuf,
        output: PathBuf,
        /// Two corners in degrees, LONG1,LAT1,LONG2,LAT2, read as osmium
        /// reads them.
        #[arg(
            short = 'b',
            long,
            allow_hyphen_values = true,
            conflicts_with = "polygon"
        )]
        bbox: Option<String>,
        /// Polygon file: osmium's .poly format, or GeoJSON (Polygon,
        /// MultiPolygon, Feature or the first feature of a collection).
        #[arg(short = 'p', long, required_unless_present = "bbox")]
        polygon: Option<PathBuf>,
        /// simple, complete_ways or smart, as in osmium extract.
        #[arg(short = 's', long, default_value = "complete_ways")]
        strategy: String,
        /// Strategy option, key=value (complete_ways: relations; smart:
        /// types, complete-partial-relations, tags).
        #[arg(short = 'S', long = "option")]
        options: Vec<String>,
        #[arg(long)]
        tmp: Option<PathBuf>,
    },
    /// Write every element to a PBF sorted by type and ID.
    Export {
        file: PathBuf,
        /// The PBF to write; `-` for standard output.
        output: PathBuf,
        /// Directory for scratch files (default: that of the output).
        #[arg(long)]
        tmp: Option<PathBuf>,
        /// Compression of the PBF blocks: `zlib` (level 6), `zlib:0` to
        /// `zlib:9`, or `none`.
        #[arg(long, default_value = "zlib")]
        compression: String,
    },
    /// Check a file against itself.
    ///
    /// Compares inline geometry with the node records and checks the ID
    /// maps, the reference tree, block placement and free space. Reads
    /// every extent.
    #[command(name = "validate", visible_alias = "verify")]
    Verify {
        file: PathBuf,
        /// Heap memory to use, in MiB, roughly: the comparisons between
        /// elements run over as many ranges of IDs as fit. The keys of all
        /// relation members stay in memory throughout (about 1.3 GiB for
        /// the United States), so less than that is not kept. The file is
        /// read through a mapping, whose pages count in RSS as page cache.
        #[arg(long, default_value_t = verify::DEFAULT_BUDGET >> 20)]
        memory: u64,
    },
    /// Derive an osmChange between snapshots (holds elements in memory).
    DeriveChanges {
        before: PathBuf,
        after: PathBuf,
        /// New .osc or .osc.gz output file.
        output: PathBuf,
    },
    /// Show where the bytes of a file are: blocks by zoom, indexes, free
    /// space.
    Stats { file: PathBuf },
    /// Compare a Mosaic file with a PBF element by element.
    Check {
        file: PathBuf,
        pbf: PathBuf,
        /// On a mismatch, list this many differing elements.
        #[arg(long, default_value_t = 20)]
        show: usize,
    },
    /// Cut planet diffs down to a region and apply them (for testing).
    ///
    /// For each diff, write the regional diff, then apply it to the file.
    /// The regional diffs can then be given to another tool.
    #[command(hide = true)]
    RegionalApply {
        file: PathBuf,
        diffs: Vec<PathBuf>,
        /// min_lon,min_lat,max_lon,max_lat in degrees
        #[arg(long, allow_hyphen_values = true)]
        region: Option<String>,
        /// Osmosis .poly file; new nodes are admitted inside it.
        #[arg(long)]
        region_poly: Option<PathBuf>,
        /// Directory for the regional diffs (same file names).
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        stats: Option<PathBuf>,
        #[arg(long)]
        no_sync: bool,
        /// Only write the regional diffs; do not apply them.
        #[arg(long)]
        filter_only: bool,
    },
    /// Decode every block and count (read benchmark).
    #[command(hide = true)]
    Scan {
        file: PathBuf,
        /// all | geometry (tagged nodes, ways and relations with tags and coordinates, no IDs of way nodes, no metadata)
        #[arg(long, default_value = "all")]
        what: String,
    },
    /// The same count from a PBF through the osmpbf crate.
    #[command(hide = true)]
    ScanPbf { file: PathBuf },
    /// Build the rings of every multipolygon and boundary relation from the
    /// relation records alone and count them.
    #[command(hide = true)]
    Rings { file: PathBuf },
    /// Print the element digest of a file.
    #[command(hide = true)]
    Digest { file: PathBuf },
    /// Count the vertices the relations of a PBF would carry, without
    /// converting it.
    #[command(hide = true)]
    SimRelations {
        input: PathBuf,
        #[arg(long, default_value_t = 65536)]
        block_weight: u64,
    },
    /// Measure the node ID map a PBF would get, without converting it.
    #[command(hide = true)]
    SimIdmap {
        input: PathBuf,
        /// A subtree of the tile tree is one block up to this many nodes.
        #[arg(long, default_value_t = 3540)]
        nodes_per_block: u64,
    },
    /// Compare two PBF files element by element.
    #[command(hide = true)]
    PbfDiff {
        a: PathBuf,
        b: PathBuf,
        #[arg(long, default_value_t = 20)]
        show: usize,
    },
}

fn tmp_dir(tmp: Option<PathBuf>, output: &std::path::Path) -> PathBuf {
    match tmp {
        Some(t) => t,
        None => output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from(".")),
    }
}

/// The zlib level of `--compression`, or none for uncompressed blocks.
fn parse_compression(s: &str) -> Result<Option<u32>> {
    match s {
        "none" => Ok(None),
        "zlib" => Ok(Some(6)),
        _ => match s.strip_prefix("zlib:").map(|l| l.parse::<u32>()) {
            Some(Ok(l)) if l <= 9 => Ok(Some(l)),
            _ => bail!("--compression is none, zlib or zlib:0 to zlib:9"),
        },
    }
}

/// Degrees to 1e-7 degree integers without going through binary floats
/// more than once.
fn parse_bbox(s: &str) -> Result<tile::BBox> {
    let v: Vec<i32> = s
        .split(',')
        .map(|p| {
            p.trim()
                .parse::<f64>()
                .map(|d| (d * 1e7).round() as i32)
                .with_context(|| format!("bad bbox value {p:?}"))
        })
        .collect::<Result<_>>()?;
    if v.len() != 4 || v[0] > v[2] || v[1] > v[3] {
        bail!("--bbox is min_lon,min_lat,max_lon,max_lat");
    }
    Ok(tile::BBox {
        min_lon: v[0],
        min_lat: v[1],
        max_lon: v[2],
        max_lat: v[3],
    })
}

/// Apply diffs one commit each, printing a line of statistics per diff. With
/// a region, each diff is first cut down to the region and the regional
/// diff written to the directory.
fn run_apply(
    store: &mut store::Store,
    diffs: &[PathBuf],
    stats: Option<&std::path::Path>,
    regional: Option<(regional::Region, PathBuf, bool)>,
    state: Option<replication::State>,
) -> Result<()> {
    use std::io::Write;
    let mut stats_out = match stats {
        Some(p) => Some(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .with_context(|| format!("open {}", p.display()))?,
        ),
        None => None,
    };
    let cpu0 = util::cpu_seconds();
    let t0 = Instant::now();
    let mut total = [0u64; 3];
    let mut t_filter_total = 0.0;
    for d in diffs {
        let name = d
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mut changes = osc::read(d)?;
        let mut t_filter = 0.0;
        let mut only_filter = false;
        if let Some((region, dir, filter_only)) = &regional {
            let tf = Instant::now();
            let (kept, st) = regional::filter(store, &changes, region)?;
            osc::write_gz(&dir.join(&name), &kept)?;
            changes = kept;
            t_filter = tf.elapsed().as_secs_f64();
            t_filter_total += t_filter;
            only_filter = *filter_only;
            if only_filter {
                println!(
                    "{name}\tinput {:?}\tkept {:?}\tways leaving {}\tlookups {:?}\t{t_filter:.2} s",
                    st.input, st.kept, st.ways_leaving, st.lookups
                );
            }
        }
        if only_filter {
            continue;
        }
        // Timed from here: parsing the regional diff again would cost what
        // parsing `changes` did, which is included below as t_parse.
        let cpu1 = util::cpu_seconds();
        let t1 = Instant::now();
        let t_parse = if regional.is_some() {
            let tp = Instant::now();
            let again = osc::read(
                &regional
                    .as_ref()
                    .map(|r| r.1.join(&name))
                    .unwrap_or_default(),
            )?;
            if again.len() != changes.len() {
                bail!("regional diff {name} does not read back");
            }
            changes = again;
            tp.elapsed().as_secs_f64()
        } else {
            0.0
        };
        let writes0 = store.write_calls();
        let mut ap = apply::Applier::new(store)?;
        ap.state = state;
        ap.apply(&changes)?;
        let st = ap.stats.clone();
        drop(ap);
        for (t, a) in total.iter_mut().zip(st.applied) {
            *t += a;
        }
        let wall = t1.elapsed().as_secs_f64();
        let line = format!(
            "{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{:.4}",
            st.changes[0], st.changes[1], st.changes[2],
            st.applied[0], st.applied[1], st.applied[2],
            st.skipped[0], st.skipped[1], st.skipped[2],
            st.moved_nodes, st.ways_patched, st.rels_patched,
            st.blocks_loaded, st.bytes_loaded, st.blocks_scanned, st.bytes_scanned,
            st.blocks_written, st.splits,
            st.block_bytes_written, st.idmap_bytes_written, st.table_bytes_written,
            t_parse, st.t_nodes, st.t_ways, st.t_rels, st.t_flush, st.t_commit,
            wall, util::cpu_seconds() - cpu1,
            store.file_len(), store.alloc.free_units() * store::UNIT, store.alloc.free_extents(),
            store.write_calls() - writes0, t_filter,
        );
        match stats_out.as_mut() {
            Some(f) => writeln!(f, "{line}")?,
            None => println!("{line}"),
        }
    }
    println!(
        "applied {} diffs: {:?} elements; {:.2} s wall ({:.2} s of it cutting diffs to the region), {:.2} s cpu, peak RSS {:.0} MiB; file {:.1} MiB, free {:.1} MiB in {} extents, {} blocks",
        diffs.len(),
        total,
        t0.elapsed().as_secs_f64(),
        t_filter_total,
        util::cpu_seconds() - cpu0,
        util::peak_rss_mib(),
        util::mib(store.file_len()),
        util::mib(store.alloc.free_units() * store::UNIT),
        store.alloc.free_extents(),
        store.dir.len(),
    );
    Ok(())
}

/// Column names of the statistics line `apply` writes per diff.
pub const APPLY_COLUMNS: &str = "diff\tin_nodes\tin_ways\tin_rels\tapplied_nodes\tapplied_ways\tapplied_rels\tskipped_nodes\tskipped_ways\tskipped_rels\tmoved_nodes\tways_patched\trels_patched\tblocks_loaded\tbytes_loaded\tblocks_scanned\tbytes_scanned\tblocks_written\tsplits\tblock_bytes_written\tidmap_bytes_written\ttable_bytes_written\tt_parse\tt_nodes\tt_ways\tt_rels\tt_flush\tt_commit\twall\tcpu\tfile_bytes\tfree_bytes\tfree_extents\twrite_calls\tt_filter";

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(j) = cli.jobs {
        rayon::ThreadPoolBuilder::new()
            .num_threads(j)
            .build_global()
            .context("thread pool")?;
    }
    match cli.cmd {
        Cmd::Build {
            input,
            output,
            part_zoom,
            block_weight,
            level,
            spill_mib,
            buffer_mib,
            tmp,
            no_sync,
        } => {
            if part_zoom > tile::ZMAX {
                bail!("--part-zoom is at most {}", tile::ZMAX);
            }
            let tmp = match tmp {
                Some(t) => t,
                None => output
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(|p| p.to_path_buf())
                    .unwrap_or_else(|| PathBuf::from(".")),
            };
            let opts = build::BuildOpts {
                part_zoom,
                target_weight: block_weight,
                level,
                spill_batch: spill_mib << 20,
                buffer: buffer_mib << 20,
                tmp,
                sync: !no_sync,
            };
            let rep = build::build(&input, &output, &opts)?;
            let input_bytes = std::fs::metadata(&input)?.len();
            rep.print(input_bytes);
        }
        Cmd::Scan { file, what } => {
            let mask = match what.as_str() {
                "all" => block::M_ALL,
                "geometry" => block::M_NT | block::M_W | block::M_R | block::M_TAGS | block::M_GEOM,
                _ => bail!("--what is all or geometry"),
            };
            let cpu0 = util::cpu_seconds();
            let t0 = Instant::now();
            let anon = util::AnonPeak::start();
            let store = store::Store::open(&file, false)?;
            let t = scan::scan(&store, mask)?;
            store.finish_read()?;
            println!("{t:?}");
            println!(
                "scan: {:.2} s wall, {:.2} s cpu, peak RSS {:.0} MiB",
                t0.elapsed().as_secs_f64(),
                util::cpu_seconds() - cpu0,
                util::peak_rss_mib()
            );
            // The file is mapped, so its pages count in the peak.
            if let Some(a) = anon.finish() {
                println!(
                    "memory of the reader itself, without the mapped file: {a:.0} MiB at most"
                );
            }
        }
        Cmd::Rings { file } => {
            let cpu0 = util::cpu_seconds();
            let t0 = Instant::now();
            let store = store::Store::open(&file, false)?;
            let t = scan::rings(&store)?;
            store.finish_read()?;
            println!(
                "{} multipolygon and boundary relations carry rings, {} of them with every way member in a ring; {} rings ({} inner) of {} vertices; {} rings are not closed",
                t.relations, t.complete, t.rings, t.inner, t.vertices, t.open
            );
            println!(
                "rings: {:.2} s wall, {:.2} s cpu, peak RSS {:.0} MiB",
                t0.elapsed().as_secs_f64(),
                util::cpu_seconds() - cpu0,
                util::peak_rss_mib()
            );
            if t.open != 0 {
                bail!(
                    "{} rings are not closed, one of them in relation {}",
                    t.open,
                    t.open_example
                );
            }
        }
        Cmd::ScanPbf { file } => {
            let cpu0 = util::cpu_seconds();
            let t0 = Instant::now();
            let t = scan::scan_pbf(&file)?;
            println!("{t:?}");
            println!(
                "scan: {:.2} s wall, {:.2} s cpu, peak RSS {:.0} MiB",
                t0.elapsed().as_secs_f64(),
                util::cpu_seconds() - cpu0,
                util::peak_rss_mib()
            );
        }
        Cmd::Export {
            file,
            output,
            tmp,
            compression,
        } => {
            let zlib = parse_compression(&compression)?;
            pbfwrite::check_output(&file, &output)?;
            let cpu0 = util::cpu_seconds();
            let t0 = Instant::now();
            let anon = util::AnonPeak::start();
            let store = store::Store::open(&file, false)?;
            let header = pbfwrite::PbfHeader::of(&store.sb);
            let sink = pbfwrite::PbfSink::new(&tmp_dir(tmp, &output), header)?.compression(zlib);
            extract::export(&store, &sink)?;
            store.finish_read()?;
            drop(store);
            let t_read = t0.elapsed().as_secs_f64();
            let anon_read = anon.finish();
            let anon = util::AnonPeak::start();
            let counts = sink.finish(&output)?;
            let mut report = format!(
                "exported {counts:?} elements\nexport: {:.2} s wall (read {t_read:.2} s, write {:.2} s), {:.2} s cpu, peak RSS {:.0} MiB",
                t0.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64() - t_read,
                util::cpu_seconds() - cpu0,
                util::peak_rss_mib()
            );
            // The file is mapped, so its pages count in the peak.
            if let (Some(r), Some(w)) = (anon_read, anon.finish()) {
                report += &format!(
                    "\nmemory of the export itself, without the mapped file: {r:.0} MiB at most while reading, {w:.0} MiB while writing"
                );
            }
            // Standard output may be the PBF.
            if output == std::path::Path::new("-") {
                eprintln!("{report}");
            } else {
                println!("{report}");
            }
        }
        Cmd::Extract {
            file,
            output,
            bbox,
            polygon,
            strategy,
            options,
            tmp,
        } => {
            let area = match (bbox, polygon) {
                (Some(b), _) => polygon::Area::Box(polygon::parse_bbox(&b)?),
                (None, Some(p)) => {
                    let poly = polygon::Polygon::read(&p)?;
                    let e = poly.envelope();
                    println!(
                        "polygon: {} segments, envelope {:.7},{:.7},{:.7},{:.7}",
                        poly.segment_count(),
                        e.min_lon as f64 / 1e7,
                        e.min_lat as f64 / 1e7,
                        e.max_lon as f64 / 1e7,
                        e.max_lat as f64 / 1e7
                    );
                    polygon::Area::Polygon(poly)
                }
                (None, None) => bail!("give --bbox or --polygon"),
            };
            let strategy = extract::Strategy::parse(&strategy, &options)?;
            pbfwrite::check_output(&file, &output)?;
            let cpu0 = util::cpu_seconds();
            let t0 = Instant::now();
            let mut store = store::Store::open(&file, false)?;
            let t_open = t0.elapsed().as_secs_f64();
            let header = pbfwrite::PbfHeader {
                bbox: Some(area.envelope()),
                ..pbfwrite::PbfHeader::of(&store.sb)
            };
            let sink = pbfwrite::PbfSink::new(&tmp_dir(tmp, &output), header)?;
            let st = extract::extract(&mut store, &area, &strategy, &sink)?;
            store.finish_read()?;
            let t_select = t0.elapsed().as_secs_f64();
            let counts = sink.finish(&output)?;
            println!("{st:#?}");
            println!("wrote {counts:?} elements");
            let read = st.bytes_total();
            println!(
                "read {:.1} MiB of {:.1} MiB ({:.2}%), output {:.1} MiB; the blocks of the tiles over the area hold {:.1} MiB",
                util::mib(read),
                util::mib(store.file_len()),
                100.0 * read as f64 / store.file_len() as f64,
                util::mib(std::fs::metadata(&output)?.len()),
                util::mib(st.bytes_candidates)
            );
            println!(
                "extract: open {t_open:.2} s, select {:.2} s, write {:.2} s; {:.2} s cpu, peak RSS {:.0} MiB; strategy {}",
                t_select - t_open,
                t0.elapsed().as_secs_f64() - t_select,
                util::cpu_seconds() - cpu0,
                util::peak_rss_mib(),
                strategy.name()
            );
        }
        Cmd::Update {
            file,
            url,
            max_diffs,
            no_sync,
        } => {
            let mut store = store::Store::open(&file, true)?;
            store.sync = !no_sync;
            replication::update(&mut store, &replication::UpdateOpts { url, max_diffs })?;
        }
        Cmd::Apply {
            file,
            diffs,
            state,
            stats,
            no_sync,
        } => {
            let state = match state {
                None => None,
                Some(_) if diffs.len() != 1 => bail!("--state goes with one diff"),
                Some(p) => {
                    let text = std::fs::read_to_string(&p)
                        .with_context(|| format!("read {}", p.display()))?;
                    Some(
                        replication::State::parse(&text)
                            .with_context(|| format!("{}", p.display()))?,
                    )
                }
            };
            let mut store = store::Store::open(&file, true)?;
            store.sync = !no_sync;
            if let Some(st) = state {
                if store.sb.repl_seq != 0 && st.seq <= store.sb.repl_seq {
                    bail!(
                        "the file is at sequence {} already; this diff is {}",
                        store.sb.repl_seq,
                        st.seq
                    );
                }
            }
            run_apply(&mut store, &diffs, stats.as_deref(), None, state)?;
        }
        Cmd::RegionalApply {
            file,
            diffs,
            region,
            region_poly,
            out_dir,
            stats,
            no_sync,
            filter_only,
        } => {
            let region = match (region, region_poly) {
                (Some(b), None) => regional::Region::from_bbox(parse_bbox(&b)?),
                (None, Some(p)) => regional::Region::from_poly(&p)?,
                _ => bail!("give one of --region and --region-poly"),
            };
            std::fs::create_dir_all(&out_dir)?;
            let mut store = store::Store::open(&file, true)?;
            store.sync = !no_sync;
            run_apply(
                &mut store,
                &diffs,
                stats.as_deref(),
                Some((region, out_dir, filter_only)),
                None,
            )?;
        }
        Cmd::DeriveChanges {
            before,
            after,
            output,
        } => derive::derive(&before, &after, &output)?,
        Cmd::Verify { file, memory } => {
            let cpu0 = util::cpu_seconds();
            let t0 = Instant::now();
            let store = store::Store::open(&file, false)?;
            let rep = verify::verify_with(&store, memory.max(1) << 20)?;
            store.finish_read()?;
            println!(
                "elements: {:?}; {} way vertices ({} without a node), {} member vertices, {} members without geometry, {} ring relations",
                rep.counts, rep.way_vertices, rep.way_vertices_missing, rep.member_vertices,
                rep.members_without_geometry, rep.ring_relations
            );
            println!(
                "blocks: {}; {} tiles have more than one block, at most {}; the heaviest block weighs {} ({} elements; the bound is {})",
                store.dir.len(), rep.split_tiles, rep.most_parts, rep.heaviest, rep.heaviest_elements,
                store.sb.target_weight
            );
            println!(
                "references: {}; compared over {} ranges of node IDs and {} of way IDs; space: {} extents, {:.1} MiB in use, {:.1} MiB free, {:.1} MiB slack in allocation units",
                rep.refs, rep.node_ranges, rep.way_ranges, rep.live_extents,
                util::mib(rep.live_bytes), util::mib(rep.free_bytes), util::mib(rep.slack_bytes)
            );
            println!(
                "verify: {:.2} s wall, {:.2} s cpu, peak RSS {:.0} MiB",
                t0.elapsed().as_secs_f64(),
                util::cpu_seconds() - cpu0,
                util::peak_rss_mib()
            );
            for m in &rep.messages {
                println!("  {m}");
            }
            if rep.errors > 0 {
                bail!("{} inconsistencies", rep.errors);
            }
            println!("consistent");
        }
        Cmd::SimIdmap {
            input,
            nodes_per_block,
        } => sim::node_idmap(&input, nodes_per_block)?,
        Cmd::SimRelations {
            input,
            block_weight,
        } => sim::relation_load(&input, block_weight)?,
        Cmd::Stats { file } => {
            let store = store::Store::open(&file, false)?;
            stats(&store)?;
        }
        Cmd::Digest { file } => {
            let store = store::Store::open(&file, false)?;
            let (d, _) = scan::digest_mosaic(&store, false)?;
            store.finish_read()?;
            println!(
                "generation {} counts {:?} sum {:032x}{:032x}{:032x} xor {:032x}{:032x}{:032x}",
                store.sb.generation,
                d.count,
                d.sum[0],
                d.sum[1],
                d.sum[2],
                d.xor[0],
                d.xor[1],
                d.xor[2]
            );
        }
        Cmd::PbfDiff { a, b, show } => {
            let (da, _) = scan::digest_pbf(&a, false)?;
            let (db, _) = scan::digest_pbf(&b, false)?;
            println!("first:  {:?} elements", da.count);
            println!("second: {:?} elements", db.count);
            if da.count == db.count && da.sum == db.sum && da.xor == db.xor {
                println!("elements: identical");
            } else {
                println!("elements: DIFFERENT");
                let (_, la) = scan::digest_pbf(&a, true)?;
                let (_, lb) = scan::digest_pbf(&b, true)?;
                let n = scan::diff_lists(la, lb, show);
                bail!("{n} elements differ");
            }
        }
        Cmd::Check { file, pbf, show } => {
            let store = store::Store::open(&file, false)?;
            let (dm, _) = scan::digest_mosaic(&store, false)?;
            store.finish_read()?;
            let (dp, _) = scan::digest_pbf(&pbf, false)?;
            println!(
                "mosaic: {:?} elements, {} ways with geometry",
                dm.count, dm.geom_ways
            );
            println!(
                "pbf:    {:?} elements, {} ways with geometry",
                dp.count, dp.geom_ways
            );
            let same = dm.count == dp.count && dm.sum == dp.sum && dm.xor == dp.xor;
            if dp.geom_ways > 0 {
                let g = dm.geom_ways == dp.geom_ways && dm.geom_sum == dp.geom_sum;
                println!(
                    "way geometry: {}",
                    if g { "identical" } else { "DIFFERENT" }
                );
                if !g {
                    bail!("way geometry differs");
                }
            }
            if same {
                println!("elements: identical");
            } else {
                println!("elements: DIFFERENT");
                let (_, lm) = scan::digest_mosaic(&store, true)?;
                let (_, lp) = scan::digest_pbf(&pbf, true)?;
                let n = scan::diff_lists(lm, lp, show);
                bail!("{n} elements differ");
            }
        }
    }
    Ok(())
}

/// Print where the bytes of a file are. Reads the directory and the
/// tables only, no block.
fn stats(store: &store::Store) -> Result<()> {
    use std::collections::BTreeMap;
    #[derive(Default)]
    struct Z {
        tiles: u64,
        blocks: u64,
        bytes: u64,
        largest: u64,
        most_parts: u64,
    }
    let mut by_zoom: BTreeMap<u8, Z> = BTreeMap::new();
    let mut last = None;
    let mut parts = 0u64;
    let mut sizes: Vec<u32> = Vec::with_capacity(store.dir.len());
    for (addr, ext) in store.dir.iter()? {
        let z = by_zoom.entry(addr.z()).or_default();
        if last != Some(addr.tile()) {
            z.tiles += 1;
            parts = 0;
            last = Some(addr.tile());
        }
        parts += 1;
        z.blocks += 1;
        z.bytes += ext.len as u64;
        z.largest = z.largest.max(ext.len as u64);
        z.most_parts = z.most_parts.max(parts);
        sizes.push(ext.len);
    }
    sizes.sort_unstable();
    let pct = |p: f64| {
        sizes
            .get(((sizes.len() as f64 - 1.0) * p) as usize)
            .copied()
            .unwrap_or(0)
    };
    println!(
        "file: {} bytes, generation {}, elements {:?}",
        store.file_len(),
        store.sb.generation,
        store.sb.counts
    );
    println!("blocks by zoom of their tile (zoom, tiles, blocks, MiB, largest block KiB, most blocks of one tile):");
    let mut total = 0u64;
    for (z, v) in &by_zoom {
        let name = if *z > tile::ZMAX {
            "no geometry".to_string()
        } else {
            z.to_string()
        };
        println!(
            "  {name:>11} {:>9} {:>9} {:>10.1} {:>9.1} {:>6}",
            v.tiles,
            v.blocks,
            util::mib(v.bytes),
            v.largest as f64 / 1024.0,
            v.most_parts
        );
        total += v.bytes;
    }
    println!(
        "blocks: {} holding {:.1} MiB; size median {:.1} KiB, 90% {:.1}, 99% {:.1}, largest {:.1} KiB",
        sizes.len(),
        util::mib(total),
        pct(0.5) as f64 / 1024.0,
        pct(0.9) as f64 / 1024.0,
        pct(0.99) as f64 / 1024.0,
        sizes.last().copied().unwrap_or(0) as f64 / 1024.0
    );
    let mut kinds: BTreeMap<&'static str, (u64, u64, u64)> = BTreeMap::new();
    for (e, what) in store.live_extents()? {
        let k = kinds.entry(what).or_default();
        k.0 += 1;
        k.1 += e.len as u64;
        k.2 += e.units() * store::UNIT;
    }
    println!("extents (kind, count, MiB of content, MiB of space):");
    for (what, (n, bytes, space)) in &kinds {
        println!(
            "  {what:<26} {n:>9} {:>10.2} {:>10.2}",
            util::mib(*bytes),
            util::mib(*space)
        );
    }
    println!(
        "free: {:.1} MiB in {} extents; {} references",
        util::mib(store.alloc.free_units() * store::UNIT),
        store.alloc.free_extents(),
        store.refs.len()
    );
    // This process is a reader too: leave it out.
    let me = std::process::id() as u64;
    let others: Vec<(u64, u64)> = store.readers()?.into_iter().filter(|r| r.1 != me).collect();
    match others.iter().map(|r| r.0).min() {
        Some(g) => println!("readers: {} (oldest generation {g})", others.len()),
        None => println!("readers: none"),
    }
    store.finish_read()
}

#[cfg(test)]
mod version_tests {
    /// The format version in `--version` is written out for `concat!`;
    /// it must follow the superblock's.
    #[test]
    fn version_names_the_format() {
        let fmt = format!("(format {}.{})", crate::store::MAJOR, crate::store::MINOR);
        assert!(super::VERSION.ends_with(&fmt), "{}", super::VERSION);
    }
}
