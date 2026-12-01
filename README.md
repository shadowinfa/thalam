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

## References

Thalam builds upon and synthesizes work across hyperdimensional computing, continuous-time spiking dynamics, neuromodulated plasticity, and sensorimotor neuroscience:

### Hyperdimensional Computing (HDC / VSA)
- **Kanerva, P.** (1996). *Binary Spatter-Coding of Ordered K-Tuples.* In *Artificial Neural Networks — ICANN 96*, Lecture Notes in Computer Science, vol. 1112, pp. 869–873. Springer.
- **Kanerva, P.** (2009). *Hyperdimensional Computing: An Introduction to Computing in Distributed Representation with High-Dimensional Random Vectors.* Cognitive Computation, 1(2), 139–159. https://doi.org/10.1007/s12559-009-9009-8
- **Kleyko, D., Rachkovskij, D. A., Osipov, E., & Rahimi, A.** (2022). *A Survey on Hyperdimensional Computing aka Vector Symbolic Architectures, Part I: Models and Data Transformations.* ACM Computing Surveys, 55(6), Article 130, 1–40. https://doi.org/10.1145/3538531

### Continuous-Time Liquid & Adaptive Spiking Dynamics
- **Hasani, R., Lechner, M., Amini, A., Rus, D., & Grosu, R.** (2021). *Liquid Time-constant Networks.* Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-21), 35(9), 7657–7666. https://doi.org/10.1609/aaai.v35i9.16936
- **Hasani, R., Lechner, M., Amini, A., Liebenwein, L., Ray, A., Tschaikowski, M., Teschl, G., & Rus, D.** (2022). *Closed-form continuous-time neural networks.* Nature Machine Intelligence, 4(11), 992–1003. https://doi.org/10.1038/s42256-022-00556-7
- **Yin, B., Corradi, F., & Bohté, S. M.** (2023). *Accurate online training of dynamical spiking neural networks through Forward Propagation Through Time.* Nature Machine Intelligence, 5(5), 518–527. https://doi.org/10.1038/s42256-023-00650-4
- **Bellec, G., Salaj, D., Subramoney, A., Legenstein, R., & Maass, W.** (2018). *Long short-term memory and Learning-to-learn in networks of spiking neurons.* Advances in Neural Information Processing Systems (NeurIPS 2018), 31, 795–805. https://arxiv.org/abs/1803.09574

### Three-Factor Neuromodulated Plasticity (STDP)
- **Frémaux, N., & Gerstner, W.** (2016). *Neuromodulated Spike-Timing-Dependent Plasticity, and Theory of Three-Factor Learning Rules.* Frontiers in Neural Circuits, 9, Article 85. https://doi.org/10.3389/fncir.2015.00085
- **Gerstner, W., Lehmann, M., Liakoni, V., Corneil, D., & Brea, J.** (2018). *Eligibility Traces and Plasticity on Behavioral Time Scales: Experimental Support of NeoHebbian Three-Factor Learning Rules.* Frontiers in Neural Circuits, 12, Article 53. https://doi.org/10.3389/fncir.2018.00053

### SNN–HDC Hybrid Architectures & OOD Detection
- **Zou, Z., Alimohamadi, H., Zakeri, A., Imani, F., Kim, Y., Najafi, M. H., & Imani, M.** (2022). *Memory-inspired spiking hyperdimensional network for robust online learning.* Scientific Reports, 12, Article 7641. https://doi.org/10.1038/s41598-022-11073-3
- **Kinavuidi, C., Peres, L., & Rhodes, O.** (2026). *Hyperdimensional decoding of spiking neural networks.* Neuromorphic Computing and Engineering, 6(1), 014021. https://doi.org/10.1088/2634-4386/ae4f1e

### Efference Copy & Corollary Discharge
- **von Holst, E., & Mittelstaedt, H.** (1950). *Das Reafferenzprinzip (Wechselwirkungen zwischen Zentralnervensystem und Peripherie).* Naturwissenschaften, 37(20), 464–476. https://doi.org/10.1007/BF00622503
- **Crapse, T. B., & Sommer, M. A.** (2008). *Corollary discharge across the animal kingdom.* Nature Reviews Neuroscience, 9(8), 587–600. https://doi.org/10.1038/nrn2457

---

## Citation

If you use **Thalam** in research or production systems, please cite it as:

```bibtex
@software{thalam2026,
  author  = {Joshua Tracey},
  title   = {Thalam: Pure-Rust Liquid-Spiking Hyperdimensional Computing Runtime},
  year    = {2026},
  url     = {https://github.com/shadowinfa/thalam},
  license = {MIT OR Apache-2.0}
}
```

---

## License

Dual-licensed under **MIT OR Apache-2.0**.
