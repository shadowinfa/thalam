<p align="center"><img src="assets/thalam.png" width="144" alt="Thalam hedgehog mascot"></p>

# Thalam

**Learn and recognise patterns in timestamped events, in Rust or Python.** Teach Thalam a rhythm once, then replay a stream to find the closest learned pattern or flag an unfamiliar one. Each event carries a channel, a value and a timestamp in microseconds.

The Rust core combines a spiking network with 10,240-bit hyperdimensional vectors and runs without a GPU. Embed the `no_std` engine in a Rust application, or use the Python bindings to replay recordings, teach prototypes and inspect match distances. Both interfaces run the same native engine.

[Live showcase](#checkout-rhythm-showcase) · [Python quick start](#python-quick-start) · [Rust quick start](#rust-quick-start) · [Benchmarks](#observed-benchmarks)

## Checkout Rhythm Showcase

> **Eight checkout events. One second. Two different rhythms.** In this toy demo, Thalam learns a checkout rhythm from one example and recognises it when the timing varies. A different rhythm gets flagged as unfamiliar. Give it the label `Botnet-A` once, and Thalam recognises it on the next pass.

<p align="center"><img src="assets/bot_shield_reel.gif" width="840" alt="Eight checkout events in one second with two different rhythms in Thalam"></p>

```sh
# Run the showcase directly in Rust
cargo run --release -p thalam-engine --example bot_shield

# Or run the same scenario via Python bindings
cargo build --release -p thalam-ffi && python3 examples/bot_shield.py
```

## Python quick start

With Python 3.9+ on a platform with a published wheel, install the bindings and bundled native runtime:

```sh
python -m pip install "thalam==0.2.0"
```

Teach class 7 a rhythm with three short gaps followed by four long ones. Replay it at a later timestamp to check recall.

```python
from thalam import EngineConfig, ThalamEngine

offsets_us = [0, 2_000, 4_000, 6_000, 14_000, 22_000, 30_000, 38_000]

def play(brain, start_us):
    brain.reset_window(start_us)
    brain.ingest_batch([(4, 3.2, start_us + offset) for offset in offsets_us])

with ThalamEngine(EngineConfig.temporal_rhythm_preset()) as brain:
    play(brain, 200_000)
    brain.teach_current(7, weight=2)
    play(brain, 600_000)
    match = brain.query_current()
    assert match.class_id == 7 and not match.is_unknown
```

For a source build, run `cargo build --release -p thalam-ffi` and `python -m pip install -e ./python` from the repository root. The editable wrapper finds the shared library in `target/release`. [Python examples and tests](python/tests/test_thalam.py)

## Rust quick start

Add the engine crate to your application:

```sh
cargo add thalam-engine
```

This example uses the Python rhythm preset’s encoding and timing parameters. The type parameters bound the neuron, synapse, queue, class and time-level capacities at compile time.

```rust
use thalam_engine::{EngineConfig, TemporalEncoding, ThalamEngine};

type Engine = ThalamEngine<128, 1024, 512, 16, 32>;

fn play(brain: &mut Engine, start_us: u64) {
    brain.reset_window(start_us);
    for offset in [0, 2_000, 4_000, 6_000, 14_000, 22_000, 30_000, 38_000] {
        brain.ingest_event(4, 3.2, start_us + offset).expect("ingest rhythm");
    }
}

fn main() {
    let mut brain = Box::new(Engine::new(EngineConfig {
        fan_out: 4,
        plasticity_enabled: false,
        refractory_us: 100,
        theta_jump: 0.05,
        ood_threshold: 0.36,
        temporal_encoding: TemporalEncoding::LogIsiChain {
            isi_min_us: 1_500,
            isi_max_us: 10_000,
        },
        ..EngineConfig::default()
    }));

    play(&mut brain, 200_000);
    brain.teach_current(7, 2);
    play(&mut brain, 600_000);
    let result = brain.query_current();
    assert_eq!(result.class_id, 7);
    assert!(!result.is_unknown);
}
```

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
| `crates/thalam-ffi` | — | Native C interface used by the Python bindings |
| `python/thalam` | — | Python API for single-event and batch ingestion, classification and prototype persistence |
| `ui/` | — | SolidJS + TypeScript + WebGPU "Living Connectome & Hypercube" Observatory |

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

## Observed Benchmarks

### Criterion SIMD Microbenchmarks (`core_bench`)

| Operation | Apple Silicon NEON | Raspberry Pi Zero 2 W (`Cortex-A53` @ 1.00 GHz) |
| :--- | :---: | :---: |
| `HyperVec::hamming_bits` (10,240b POPCNT) | **32.8 ns** | **833.5 ns** |
| `HyperVec::bind` (10,240b XOR by-value) | **87.7 ns** | **1.58 µs** |
| `BitSlicedSlot::bundle_unit` (4-bit 64-wide) | **140.4 ns** | **3.39 µs** |
| `sLTC propagate_spike` (fan-out 32) | **201.8 ns** | **5.31 µs** |
| `HyperVec::permute` (shift=37) | **248.3 ns** | **5.35 µs** |
| `AssociativeMemory::query` (64 classes) | **2.24 µs** | **61.85 µs** |
| `ThalamEngine::teach_current` (prototype update after trace ingestion) | **319.6 ns** | — |

### End-to-End 1-Shot Rhythm Evaluation (`temporal_eval`, Seed `100`)

8-event fixed-channel sequence (`reset_window` + 8 closed-form `sLTC` steps + `LogIsiChain` encoding + associative lookup), `n = 3,000` timed trials at primary ±10% jitter (`600/600` known recall, `300/300` unseen `U` rejection across ±5%/±10%/±20%):

| Target Hardware | Known / Unseen | Median Latency | p99 Latency |
| :--- | :---: | :---: | :---: |
| **Apple Silicon NEON** | `600/600` · `300/300` | **96.96 µs** | **131.58 µs** |
| **Raspberry Pi Zero 2 W** (`aarch64` Linux `6.18.50`, `415 MB` RAM) | `600/600` · `300/300` | **1.063 ms** | **1.117 ms** |

After trace ingestion completes, storing or updating a learned prototype via `teach_current(class_id, weight=2)` measured **319.6 ns** median in Criterion (`core_bench`) on **Apple Silicon NEON** *(not yet measured separately on the Raspberry Pi Zero 2 W)*.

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
