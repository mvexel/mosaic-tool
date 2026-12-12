# Mosaic tool

`mosaic` is a command-line tool for OpenStreetMap data in the Mosaic format.
Convert PBF files, apply osmChange diffs, derive changes between snapshots,
extract areas, and validate files. This repository owns the user-facing tool;
the [Mosaic format repository](https://github.com/mvexel/mosaic) owns the format
specification and storage engine.

## Install

With stable Rust and a C compiler, clone this repository and install from it:

```sh
git clone https://github.com/mvexel/mosaic-tool.git
cd mosaic-tool
cargo install --locked --path .
mosaic --help
```

The package is named `mosaic-tool`; the installed executable is `mosaic`.
Build without installing with `cargo build --release --locked`.
Neither the library nor this tool has been published to crates.io; use the
checkout above rather than `cargo install mosaic-tool`.

## Commands

```sh
mosaic build region.osm.pbf region.mosaic
mosaic export region.mosaic region.osm.pbf
mosaic apply region.mosaic changes.osc.gz
mosaic derive-changes before.mosaic after.mosaic changes.osc.gz
mosaic extract region.mosaic city.osm.pbf --bbox=-112.1,40.6,-111.7,40.9
mosaic extract region.mosaic area.osm.pbf --polygon area.poly
mosaic validate region.mosaic
```

| Command | Purpose |
| --- | --- |
| `build INPUT OUTPUT` | Convert a PBF sorted by type and ID to Mosaic. |
| `export FILE OUTPUT` | Convert Mosaic to PBF, sorted by type and ID; `-` writes stdout. |
| `apply FILE DIFF...` | Apply `.osc` or `.osc.gz` diffs in place, one atomic commit per diff. |
| `derive-changes BEFORE AFTER OUTPUT` | Write `.osc` or `.osc.gz` changes between two Mosaic snapshots. |
| `extract FILE OUTPUT --bbox W,S,E,N` | Extract a bounding box to PBF. |
| `extract FILE OUTPUT --polygon FILE` | Extract a `.poly` or GeoJSON polygon to PBF. |
| `validate FILE` | Check geometry, references, indexes and space allocation. `verify` is an alias. |
| `update FILE` | Fetch and apply missing replication diffs. |
| `stats FILE` | Report file size, blocks and space allocation. |
| `check FILE INPUT.osm.pbf` | Compare Mosaic and PBF elements. |

`mosaic help COMMAND` lists its options. Use `--jobs N` to limit workers.
Extraction supports `simple`, `complete_ways` (default) and `smart` strategies,
with `-s` and `-S` options matching the corresponding osmium strategies.

Derived changes reconstruct AFTER's elements when applied to a copy of BEFORE.
They require forward version/timestamp order and a new output path. Derivation
holds both snapshots' elements in memory and does not transfer replication state.
Updates require the source's replication metadata or `--url`; `apply --state`
can record a supplied replication state file.

## Development

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

The integration tests execute this repository's binary. They cover conversion,
diff application and derivation, area extraction and validation, plus replication
recovery. The format engine is vendored for reproducible standalone builds. It is a
snapshot, so changes in the format repository do not reach this tool until the
snapshot is updated. The format repository builds only a library; this repository
owns the executable and all command-line tests. See
[vendor/README.md](vendor/README.md) for provenance and updating instructions.
Linux and macOS are supported. Format 1.0 is read and written by tool 0.1.0.

ISC license; see [LICENSE](LICENSE).
