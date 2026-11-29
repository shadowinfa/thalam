# Thalam

**Pure-Rust `#![no_std]`, SIMD-Accelerated Liquid-Spiking Hyperdimensional Computing Runtime**

Thalam fuses continuous-time Spiking Liquid Time-Constant (`sLTC`) dynamics with 10,240-bit binary Hyperdimensional Computing (HDC) into a closed-loop, zero-GPU cognitive core that fits in **`< 256 KB`**, learns new temporal patterns in **1 shot (`< 1 µs`)**, flags out-of-distribution (OOD) anomalies at **$5\sigma$**, and maintains **100% recall under 30% RAM bit-corruption**.

---

## Architecture

```text
  Irregular Event Stream (channel, value, timestamp_us)
                     │
                     ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. SENSORY CORTEX (thalam-liquid)                                   │
  │    • Closed-form continuous-time sLTC ODE (zero Euler drift)        │
  │    • Homeostatic adaptive firing thresholds                         │
  │    • Bounded min-heap spike scheduler & 3-factor STDP               │
  └──────────────────┬─────────────────────────────────▲────────────────┘
                     │ Sparse spikes: (neuron_id, t)   │ Surprise M(t)
                     ▼                                 │
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 2. TEMPORAL BRIDGE (thalam-engine + thalam-hv)                      │
  │    • Binds B[i] ⊗ LevelBasis(Δt) into 20 KB LeakyBundler            │
  └──────────────────┬──────────────────────────────────────────────────┘
                     │ 10,240-bit HyperVec (1,280 B = 20 cache lines)
                     ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 3. COGNITIVE CORTEX (thalam-memory)                                 │
  │    • 4-bit bit-sliced saturating prototypes (zero binarize() pass)  │
  │    • SIMD XOR + POPCNT (< 35 ns/vector on NEON)                     │
  │    • 5σ OOD novelty detector + 1-shot online learning               │
  └─────────────────────────────────────────────────────────────────────┘
```

---

## Workspace Crates

| Crate / Package | `#![no_std]` | Description |
| :--- | :---: | :--- |
| `crates/thalam-hv` | Yes | 10,240-bit cache-aligned `HyperVec` (NEON/AVX2/WASM SIMD128), `LevelBasis`, `LeakyBundler` |
| `crates/thalam-liquid` | Yes | Event-driven `LiquidNeuron` (`sLTC`), bounded `EventQueue`, CSR `LiquidNetwork`, 3-factor STDP |
| `crates/thalam-memory` | Yes | 4-bit bit-sliced `AssociativeMemory` (`planes[3]` = live prototype) + optional `alloc` exact store |
| `crates/thalam-engine` | Yes | Closed-loop `ThalamEngine` orchestrator + chaos/recall proof suite |
| `crates/thalam-bench` | — | Criterion SIMD microbenchmarks |
| `crates/thalam-wasm` | — | `wasm32` (`+simd128`) zero-copy linear-memory telemetry bridge (`~22 KB` gzipped) |
| `ui/` | — | SolidJS + TypeScript + WebGPU "Living Connectome & Hypercube" Observatory |

---

## Quick Start

```rust
use thalam_engine::{EngineConfig, ThalamEngine};

// Fits in < 256 KB with zero heap allocation inside the engine
type EdgeBrain = ThalamEngine<128, 1024, 512, 32, 16>;

let mut brain = Box::new(EdgeBrain::new(EngineConfig::default()));

// Ingest irregular (channel, impulse, timestamp_us) events
let _ = brain.ingest_event(4, 3.2, 10_000);
let _ = brain.ingest_event(7, 2.8, 12_500);

// 1-shot online learning
brain.teach_current(0, 2);

// Query with 5σ OOD novelty detection
let m = brain.query_current();
assert!(!m.is_unknown);
```

---

## Build, Test & Observatory

```bash
# Format, lint (zero panics/unwraps), and run unit + chaos proof tests
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Verify bare-metal #![no_std] compilation (RISC-V)
cargo check -p thalam-hv -p thalam-liquid -p thalam-memory -p thalam-engine \
  --target riscv32imac-unknown-none-elf

# Run Criterion SIMD benchmarks
cargo bench -p thalam-bench --bench core_bench

# Build WASM SIMD128 bundle + launch WebGPU Observatory (http://localhost:5173)
RUSTFLAGS="-C target-feature=+simd128" wasm-pack build crates/thalam-wasm \
  --target web --release --out-dir ../../ui/src/wasm
cd ui && pnpm install && pnpm dev
```

---

## Observed Benchmarks (Apple Silicon NEON)

| Operation | Median Latency |
| :--- | :---: |
| `HyperVec::hamming_bits` (10,240b POPCNT) | **32.7 ns** |
| `BitSlicedSlot::bundle_unit` (4-bit 64-wide) | **142.0 ns** |
| `AssociativeMemory::query` (64 classes) | **2.20 µs** |
| `sLTC propagate_spike` (fan-out 32) | **203.0 ns** |

---

## License

Dual-licensed under **MIT OR Apache-2.0**.
