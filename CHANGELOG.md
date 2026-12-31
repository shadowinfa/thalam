# Changelog

All notable changes to `thalam` are documented in this file.

## [1.0.0] - 2026-12-31

### Added
- **Zero-Bias `BitSlicedBundler` (`thalam-hv`):** 64-lane bit-parallel 4-bit saturating bundler (`5,120 B`, `align(64)`) with `new()`, `with_seed(seed)`, `reset()`, and `reset_with_seed(seed)`, using symmetric zero-bias tie-breaking (`tie == 1 -> 8`, `tie == 0 -> 7`).
- **`const` Hypervector Helpers (`thalam-hv`):** `HyperVec::from_seed_const`, `bind_const`, and `flip_bit_range`.
- **Sub-Linear Scaling Index (`thalam-memory`):** Pure `#![no_std]` `Sketch128` (exact 80-bit stride across 10,240 bits) and `feature = "alloc"` 8-band Multi-Index Hashing `MihAssociativeIndex` with flat sorted/deduplicated `Vec<u32>` candidate buffering, `active_len()`, `remove_class()`, and compact sketch fallback sweep (`<= 2,048` active entries).
- **Direct Hypervector Seams Across All Frontends:** `teach_hv` / `query_hv` in `thalam-engine`, `thalam_teach_hv` / `thalam_query_hv` in `thalam-ffi`, `teach_hv_u32` / `query_hv_u32` in `thalam-wasm`, and `ThalamEngine.teach_hv` / `query_hv` (`HV_WORDS = 160`) in `python/thalam`.
- **Public SDK Packaging & CI:** Unified `1.0.0` version across all 7 Rust crates and Python package, added `rust-version = "1.85"`, `homepage`, `documentation` (`docs.rs`), runnable rustdoc doc-tests across all 4 published crates, and continuous integration workflow (`.github/workflows/ci.yml`).

### Fixed
- Fixed positive bias in `BitSlicedBundler::new()` / `reset()` where initializing counters to all-`8` (`0b1000`) biased empty bundles to 100% ones and even-tied bundles to ~75% ones.
- Hardened `MihAssociativeIndex` against `u32::MAX` overflow, removed per-query `BTreeSet` allocations, and added `remove_class()` tombstoning.
- Fixed `.github/workflows/crates-release.yml` to run `--all-features` clippy/test and zero-warning `cargo doc` before dry-run/publishing.

### Removed
- Archived out-of-tree `ui/` Observatory and `examples/fastllm_autolabel.py` outside the core SDK repository so `thalam` stays a focused standalone Rust, Python, and WASM library.

## [0.2.0] - 2026-12-14

### Added
- Multi-channel `TemporalEncoding::ChannelStream`, top-down `inject_surprise`, fault-onset latching (`latch_ood_candidate` / `teach_latched`), efference-copy route conditioning, debounced `TemporalSignal`, and `THLM` v2 binary prototype persistence.
- Published `crates.io` metadata and OIDC release workflows.
