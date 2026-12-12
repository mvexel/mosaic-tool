# Changelog

## Unreleased

- Clarify ownership: this repository provides the executable; the format
  repository builds only the Rust library and no longer ships a reference CLI.
- Document installation from GitHub and explicit engine-snapshot updates while
  the first `mosaic-osm` crates.io publication is pending.

- Standalone user-facing `mosaic` executable backed by the Mosaic format library.
- PBF import/export, osmChange application and derivation, polygon/bbox extraction,
  validation, replication updates, file statistics and PBF comparisons.
