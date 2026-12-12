# Mosaic format engine

`mosaic/` contains an ISC-licensed library snapshot from
`https://github.com/mvexel/mosaic` at commit `5cc7156543efdad795421c3e625f840c0d5de9ff`, with the local
library extraction and derive-changes additions made when this tool was split
out. Those additions have since landed in the format repository; this vendored
copy remains the original snapshot. It also adds standard collection helpers needed for public API lint checks and uses
`mosaic` as the osmChange generator name.
The source license is preserved in `mosaic/LICENSE`.

Vendoring keeps this CLI independently buildable: it requires neither a sibling
checkout nor an installed executable from the format repository. Upstream now
builds only the `mosaic-osm` library; its first crates.io publication is pending.
The engine owns codecs, storage, locking, geometry and replication;
[the tool's main module](../src/main.rs) owns command-line behavior.
The format's specification and research reports remain in the format repository.

## Updating the snapshot

1. Select a format-repository commit and copy its production `src/*.rs`,
   `src/lib.rs` and license into `mosaic/`. Remove test-only module declarations
   from the vendored crate root; the format repository retains the engine tests
   and their fixtures.
2. Update dependency versions in `mosaic/Cargo.toml` as needed. Preserve its
   library-only configuration and package name `mosaic`, which the tool's path
   dependency uses. Upstream's package is now named `mosaic-osm`, so do not blindly
   replace the vendored manifest with upstream's.
3. Run the upstream library tests at that commit and this repository's full
   test/lint suite, then update the provenance above to identify the new snapshot.

Library changes do not update this snapshot automatically. After `mosaic-osm`
is published to crates.io, the tool can replace its path dependency with
`mosaic = { package = "mosaic-osm", version = "0.1" }`, regenerate the lockfile,
run the full CLI tests and remove the vendored engine in the same change.
The public module API is experimental in 0.1.
