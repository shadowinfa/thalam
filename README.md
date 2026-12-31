<p align="center"><img src="assets/thalam.png" width="144" alt="Thalam hedgehog mascot"></p>

# Thalam

**Thalam is a Rust and Python library for recognising patterns in timestamped events.** Teach it a rhythm from one labelled example. When another sequence arrives, Thalam compares it with the patterns it has learned and flags it as unfamiliar if the match is too weak.

Use Python to explore recorded streams or Rust to embed the same CPU-only engine in an application. The core Rust crates support `no_std`. On a Raspberry Pi Zero 2 W, the eight-event rhythm benchmark took **1.06 ms** end to end at the median. [Benchmark details](#observed-benchmarks)

[Watch the demo](#checkout-rhythm-showcase) · [Start with Python](#python-quick-start) · [Start with Rust](#rust-quick-start) · [How it works](#how-it-works)

## Checkout rhythm showcase

> **Eight checkout events. One second. Two different rhythms.** In this toy demo, Thalam learns a checkout rhythm from one example and recognises it when the timing varies. A different rhythm gets flagged as unfamiliar. Give it the label `Botnet-A` once, and Thalam recognises it on the next pass.

<p align="center"><img src="assets/bot_shield_reel.gif" width="840" alt="Eight checkout events in one second with two different rhythms in Thalam"></p>

```sh
# From the repository root, run the Rust example
cargo run --release -p thalam-engine --example bot_shield

# Or run the Python example from the same checkout
cargo build --release -p thalam-ffi && python3 examples/bot_shield.py
```

## Using Thalam on your own events

Each input is a `(channel, value, timestamp_us)` event. The channel identifies the source, the value is its numeric input and the timestamp places it in the sequence. In the quick starts below, the channel and value stay fixed so you can see what the timing alone contributes.

1. Call `reset_window` at the start of a sequence and feed its events in timestamp order. Learned classes persist across windows.
2. When you know what the sequence represents, call `teach_current` with a class ID of your choice.
3. For a new sequence, call `query_current`. Check `is_unknown` before using the closest `class_id`. A smaller `distance` means a closer match.

## Python quick start

With Python 3.9+ on a platform with a published wheel, install the bindings and bundled native runtime:

```sh
python -m pip install "thalam==1.0.0"
```

In a Python session or script, teach one rhythm as class 7 and replay it at a later timestamp. Then reverse the spacing between events and inspect the result.

```python
from thalam import EngineConfig, ThalamEngine

rhythm = [0, 2_000, 4_000, 6_000, 14_000, 22_000, 30_000, 38_000]

def play(brain, start_us, offsets_us):
    brain.reset_window(start_us)
    brain.ingest_batch([(4, 3.2, start_us + offset) for offset in offsets_us])

with ThalamEngine(EngineConfig.temporal_rhythm_preset()) as brain:
    play(brain, 200_000, rhythm)
    brain.teach_current(7, weight=2)
    play(brain, 600_000, rhythm)
    match = brain.query_current()
    assert match.class_id == 7 and not match.is_unknown

    reversed_rhythm = [0, 8_000, 16_000, 24_000, 32_000, 34_000, 36_000, 38_000]
    play(brain, 800_000, reversed_rhythm)
    assert brain.query_current().is_unknown
```

For a source build, run `cargo build --release -p thalam-ffi` and `python -m pip install -e ./python` from the repository root. The editable wrapper finds the shared library in `target/release`. [Python examples and tests](python/tests/test_thalam.py)

## Rust quick start

Add the engine crate to your application:

```sh
cargo add thalam-engine
```

Put the following in `src/main.rs` and run `cargo run --release`. It uses the same rhythm and settings as the Python example. The five type parameters set the capacities for neurons, synapses, queued events, classes and timing levels.

```rust
use thalam_engine::{EngineConfig, TemporalEncoding, ThalamEngine};

type Engine = ThalamEngine<128, 1024, 512, 16, 32>;

fn play(brain: &mut Engine, start_us: u64, offsets_us: &[u64]) {
    brain.reset_window(start_us);
    for &offset in offsets_us {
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

    let rhythm = [0, 2_000, 4_000, 6_000, 14_000, 22_000, 30_000, 38_000];
    play(&mut brain, 200_000, &rhythm);
    brain.teach_current(7, 2);
    play(&mut brain, 600_000, &rhythm);
    let result = brain.query_current();
    assert_eq!(result.class_id, 7);
    assert!(!result.is_unknown);

    let reversed_rhythm = [0, 8_000, 16_000, 24_000, 32_000, 34_000, 36_000, 38_000];
    play(&mut brain, 800_000, &reversed_rhythm);
    assert!(brain.query_current().is_unknown);
}
```

## How it works

In the rhythm examples, events drive a spiking network. The engine encodes the gaps between input spikes into a 10,240-bit vector, preserving information about their order. Teaching updates the stored vector for a class (its *prototype*). Querying compares the current vector with the learned prototypes using normalised Hamming distance, the fraction of bits that differ.

For continuous, multi-channel data, the engine also supports a channel-stream encoding. The [Python tests](python/tests/test_thalam.py) show it learning telemetry patterns, calibrating a baseline and saving learned prototypes for reuse.

## Observed benchmarks

### Eight-event rhythm recognition

Each timed trial resets the window, ingests eight events and looks up the closest class. Latency covers 3,000 trials at ±10% timing jitter. The recall and rejection counts cover separate evaluation fixtures at ±5%, ±10% and ±20% jitter (seed 100). [Recorded evaluation](results/temporal-v2/manifest.json)

| Target Hardware | Known / Unseen | Median Latency | p99 Latency |
| :--- | :---: | :---: | :---: |
| **Apple Silicon NEON** | `600/600` · `300/300` | **96.96 µs** | **131.58 µs** |
| **Raspberry Pi Zero 2 W** (`aarch64` Linux `6.18.50`, `415 MB` RAM) | `600/600` · `300/300` | **1.063 ms** | **1.117 ms** |

### Individual operations

| Operation | Apple Silicon NEON | Raspberry Pi Zero 2 W (`Cortex-A53` @ 1.00 GHz) |
| :--- | :---: | :---: |
| `HyperVec::hamming_bits` (10,240b POPCNT) | **32.8 ns** | **833.5 ns** |
| `HyperVec::bind` (10,240b XOR by-value) | **87.7 ns** | **1.58 µs** |
| `BitSlicedSlot::bundle_unit` (4-bit 64-wide) | **140.4 ns** | **3.39 µs** |
| `sLTC propagate_spike` (fan-out 32) | **201.8 ns** | **5.31 µs** |
| `HyperVec::permute` (shift=37) | **248.3 ns** | **5.35 µs** |
| `AssociativeMemory::query` (64 classes) | **2.24 µs** | **61.85 µs** |
| `ThalamEngine::teach_current` (prototype update after trace ingestion) | **319.6 ns** | — |

## Repository guide

| Crate / Package | `#![no_std]` | Description |
| :--- | :---: | :--- |
| `crates/thalam-hv` | Yes | 10,240-bit cache-aligned `HyperVec` (NEON/AVX2/WASM SIMD128), `LevelBasis`, zero-bias `BitSlicedBundler`, `LeakyBundler` |
| `crates/thalam-liquid` | Yes | Event-driven `LiquidNeuron` (`sLTC`), bounded `EventQueue`, CSR `LiquidNetwork`, 3-factor STDP |
| `crates/thalam-memory` | Yes | 4-bit bit-sliced `AssociativeMemory` (`planes[3]` = live prototype) + `Sketch128` + optional `alloc` `MihAssociativeIndex` & `ExactAssociativeMemory` |
| `crates/thalam-engine` | Yes | Closed-loop `ThalamEngine` orchestrator (`teach_current`, `query_current`, `teach_hv`, `query_hv`) + chaos/recall proof suite |
| `crates/thalam-bench` | — | Criterion SIMD microbenchmarks |
| `crates/thalam-wasm` | — | Standalone `wasm32` (`+simd128`) zero-copy linear-memory telemetry bridge (`teach_hv_u32` / `query_hv_u32`) |
| `crates/thalam-ffi` | — | Native C interface used by the Python bindings (`thalam_teach_hv` / `thalam_query_hv`) |
| `python/thalam` | — | Python API for single-event/batch ingestion, raw `teach_hv`/`query_hv` classification, and prototype persistence |

See [CHANGELOG.md](CHANGELOG.md) for release notes.

---

## Building and testing

```bash
# Check formatting, lint the workspace, and run all tests + doc-tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features

# Verify bare-metal #![no_std] (RISC-V) and WASM compilation
cargo check -p thalam-hv -p thalam-liquid -p thalam-memory -p thalam-engine \
  --target riscv32imac-unknown-none-elf
cargo check -p thalam-wasm --target wasm32-unknown-unknown

# Run Criterion SIMD benchmarks
cargo bench -p thalam-bench --bench core_bench

# Build native FFI library & run Python tests
cargo build --release -p thalam-ffi
PYTHONPATH=python python3 -m unittest discover -s python/tests -v
```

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
