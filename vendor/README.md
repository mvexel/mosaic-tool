# Mosaic format engine

`mosaic/` contains an ISC-licensed library snapshot from
`https://github.com/mvexel/mosaic` at commit `5cc7156543efdad795421c3e625f840c0d5de9ff`, with the local
library extraction and derive-changes additions from this worktree. The snapshot
also adds standard collection helpers needed for public API lint checks and uses
`mosaic` as the osmChange generator name.
The source license is preserved in `mosaic/LICENSE`.

Vendoring keeps this CLI independently buildable: it requires neither a sibling
checkout nor an installed reference executable. The engine owns codecs, storage,
locking, geometry and replication; `../src/main.rs` owns command-line behavior.
The format's specification and research reports remain in the format repository.

To update the engine, copy the format crate's non-test `src/*.rs`, `src/lib.rs`,
manifest and license here, removing the reference binary and test-only modules
from the vendored crate. Run this repository's full test and lint suite. Keep
this provenance entry current. The public module API is experimental in 0.1.
