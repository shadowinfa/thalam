#![no_std]

//! `thalam-engine`: Closed-loop `#![no_std]` cognitive core wiring:
//! `Sensory Stream -> sLTC LiquidNetwork -> Temporal Bridge (B[i] ⊗ T(Δt)) -> AssociativeMemory -> Surprise M(t) -> 3-Factor STDP`.

use libm::log2f;
use thalam_hv::{HyperVec, LeakyBundler, LevelBasis};
use thalam_liquid::{LiquidError, LiquidNetwork, NO_TIMESTAMP};
use thalam_memory::{AssociativeMemory, DEFAULT_OOD_THRESHOLD, QueryMatch};

const NEURON_BASIS_SEED: u64 = 0x517C_C1B7_2722_0A95;
const TIME_BASIS_SEED: u64 = 0x243F_6A88_85A3_08D3;
const BUNDLER_SEED: u64 = 0x1319_8A2E_0370_7344;
const CHAIN_INIT_SEED: u64 = 0x6A09_E667_BB67_AE85;

/// Temporal encoding strategy used by the bridge between `thalam-liquid` and `thalam-memory`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemporalEncoding {
    /// Absolute phase inside `phase_window_us`: bundles `B[i] ⊗ T(phase)`.
    PhaseWindow,
    /// Order-sensitive log-scaled inter-spike interval chain:
    /// encodes `log2(isi_us)` across `[isi_min_us, isi_max_us]` into `T(isi)`, binds with `B[i]`,
    /// and folds into a cyclic-permuted rolling trajectory `chain = Π^1(chain) ⊗ (B[i] ⊗ T(isi))`
    /// so interval permutations separate toward `d ≈ 0.50` while multiplicative jitter stays close.
    LogIsiChain { isi_min_us: u64, isi_max_us: u64 },
}

/// Configuration parameters for `ThalamEngine`.
#[derive(Clone, Copy, Debug)]
pub struct EngineConfig {
    pub seed: u64,
    pub fan_out: usize,
    pub exc_ratio: f32,
    pub base_delay_us: u32,
    pub delay_jitter_us: u32,
    pub ood_threshold: f32,
    pub phase_window_us: u64,
    pub decay_interval_us: u64,
    pub decay_shift: u8,
    pub max_events_per_step: usize,
    pub stdp_learning_rate: f32,
    pub plasticity_enabled: bool,
    pub refractory_us: u64,
    pub theta_jump: f32,
    pub temporal_encoding: TemporalEncoding,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            seed: 0x5EED_CAFE_BABE_0001,
            fan_out: 8,
            exc_ratio: 0.80,
            base_delay_us: 600,
            delay_jitter_us: 400,
            ood_threshold: DEFAULT_OOD_THRESHOLD,
            phase_window_us: 100_000, // 100ms temporal phase window
            decay_interval_us: 15_000,
            decay_shift: 3, // ~12.5% leak per decay interval
            max_events_per_step: 128,
            stdp_learning_rate: 0.08,
            plasticity_enabled: true,
            refractory_us: 2_000,
            theta_jump: 0.35,
            temporal_encoding: TemporalEncoding::PhaseWindow,
        }
    }
}

/// Telemetry returned from each `ingest_event` step.
#[derive(Clone, Copy, Debug)]
pub struct StepTelemetry {
    pub spikes_emitted: usize,
    pub query: QueryMatch,
}

/// Closed-loop `#![no_std]` Thalam runtime.
///
/// Neuron basis vectors `B[i]` are generated deterministically on spike via SplitMix64 rather
/// than storing `[HyperVec; N]` in RAM, saving `N × 1.28 KB` (e.g., 655 KB for 512 neurons).
pub struct ThalamEngine<
    const N: usize,
    const E: usize,
    const Q: usize,
    const CLASSES: usize,
    const TIME_LEVELS: usize,
> {
    pub liquid: LiquidNetwork<N, E, Q>,
    pub time_basis: LevelBasis<TIME_LEVELS>,
    pub working_memory: LeakyBundler,
    pub current_hv: HyperVec,
    pub memory: AssociativeMemory<CLASSES>,
    pub config: EngineConfig,
    pub last_decay_us: u64,
    pub window_origin_us: u64,
    pub last_spike_us: u64,
    pub chain_hv: HyperVec,
    pub total_spikes: u64,
}

impl<const N: usize, const E: usize, const Q: usize, const CLASSES: usize, const TIME_LEVELS: usize>
    ThalamEngine<N, E, Q, CLASSES, TIME_LEVELS>
{
    /// Construct a new closed-loop engine with deterministic topology and orthogonal bases.
    pub fn new(config: EngineConfig) -> Self {
        let mut liquid = LiquidNetwork::from_seed_topology(
            config.seed,
            config.fan_out,
            config.exc_ratio,
            config.base_delay_us,
            config.delay_jitter_us,
        );
        for n in &mut liquid.neurons {
            n.refractory_us = config.refractory_us;
            n.theta_jump = config.theta_jump;
        }
        let time_basis = LevelBasis::new(config.seed ^ TIME_BASIS_SEED);
        let working_memory = LeakyBundler::new(config.seed ^ BUNDLER_SEED);
        let current_hv = working_memory.binarize();
        let memory = AssociativeMemory::new(config.ood_threshold);
        let chain_hv = HyperVec::from_seed(config.seed ^ CHAIN_INIT_SEED);

        Self {
            liquid,
            time_basis,
            working_memory,
            current_hv,
            memory,
            config,
            last_decay_us: 0,
            window_origin_us: 0,
            last_spike_us: NO_TIMESTAMP,
            chain_hv,
            total_spikes: 0,
        }
    }

    /// Deterministic orthogonal basis hypervector `B[neuron_id]` generated on-the-fly.
    #[inline]
    pub fn neuron_basis(&self, neuron_id: usize) -> HyperVec {
        HyperVec::from_seed(
            self.config.seed
                ^ NEURON_BASIS_SEED
                ^ (neuron_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        )
    }

    /// Start a fresh temporal observation window (clears working memory & liquid state, keeps
    /// learned prototypes and adapted synaptic weights).
    pub fn reset_window(&mut self, t_us: u64) {
        self.liquid.reset_state(t_us);
        for n in &mut self.liquid.neurons {
            n.refractory_us = self.config.refractory_us;
            n.theta_jump = self.config.theta_jump;
        }
        self.working_memory.clear();
        self.current_hv = self.working_memory.binarize();
        self.last_decay_us = t_us;
        self.window_origin_us = t_us;
        self.last_spike_us = NO_TIMESTAMP;
        self.chain_hv = HyperVec::from_seed(self.config.seed ^ CHAIN_INIT_SEED);
    }

    /// Ingest a single irregular sensory event `(channel, value, now_us)` and advance the closed
    /// loop (`sLTC -> Temporal Bridge -> AssociativeMemory -> Surprise-Gated 3-Factor STDP`).
    pub fn ingest_event(
        &mut self,
        channel: usize,
        value: f32,
        now_us: u64,
    ) -> Result<StepTelemetry, LiquidError> {
        self.ingest_event_with_hook(channel, value, now_us, |_, _| {})
    }

    /// Same as `ingest_event`, invoking `on_spike(neuron_id, spike_us)` for every emitted spike
    /// (used by telemetry ring buffers and visualizers).
    pub fn ingest_event_with_hook<F>(
        &mut self,
        channel: usize,
        value: f32,
        now_us: u64,
        mut on_spike: F,
    ) -> Result<StepTelemetry, LiquidError>
    where
        F: FnMut(usize, u64),
    {
        if self.config.decay_interval_us > 0
            && now_us.saturating_sub(self.last_decay_us) >= self.config.decay_interval_us
        {
            self.working_memory.decay_shift(self.config.decay_shift);
            self.last_decay_us = now_us;
        }

        let target = channel.checked_rem(N).unwrap_or(0);
        let seed = self.config.seed;
        let phase_window = self.config.phase_window_us.max(1);
        let window_origin = self.window_origin_us;
        let encoding = self.config.temporal_encoding;
        let time_basis = &self.time_basis;
        let working_memory = &mut self.working_memory;
        let last_spike_us = &mut self.last_spike_us;
        let chain_hv = &mut self.chain_hv;

        let spikes = self.liquid.inject_and_step(
            target,
            now_us,
            value,
            self.config.max_events_per_step,
            |neuron_id, spike_us| {
                on_spike(neuron_id, spike_us);
                let b_i = HyperVec::from_seed(
                    seed ^ NEURON_BASIS_SEED
                        ^ (neuron_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                );
                match encoding {
                    TemporalEncoding::PhaseWindow => {
                        let rel_us = spike_us.saturating_sub(window_origin) % phase_window;
                        let phase = (rel_us as f32) / (phase_window as f32);
                        let t_phase = time_basis.encode(phase);
                        let bound = b_i.bind(t_phase);
                        working_memory.bundle(&bound, 16);
                    }
                    TemporalEncoding::LogIsiChain {
                        isi_min_us,
                        isi_max_us,
                    } => {
                        if neuron_id == target && spike_us == now_us {
                            let norm = if *last_spike_us == NO_TIMESTAMP {
                                0.0
                            } else {
                                let isi = spike_us.saturating_sub(*last_spike_us);
                                let lo = isi_min_us.max(1) as f32;
                                let hi = isi_max_us.max(isi_min_us.saturating_add(1)) as f32;
                                let val = (isi as f32).clamp(lo, hi);
                                ((log2f(val) - log2f(lo)) / (log2f(hi) - log2f(lo))).clamp(0.0, 1.0)
                            };
                            *last_spike_us = spike_us;
                            let t_isi = time_basis.encode(norm);
                            let step_hv = b_i.bind(t_isi);
                            *chain_hv = chain_hv.permute(313).bind(&step_hv);
                            working_memory.bundle(chain_hv, 16);
                        }
                    }
                }
            },
        )?;

        self.total_spikes = self.total_spikes.saturating_add(spikes as u64);
        if spikes > 0 {
            self.current_hv = match encoding {
                TemporalEncoding::PhaseWindow => self.working_memory.binarize(),
                TemporalEncoding::LogIsiChain { .. } => self.chain_hv,
            };
        }

        let query = self.memory.query(&self.current_hv);

        // Closed-loop feedback: unlock 3-factor STDP proportionally to HDC surprise M(t)
        if self.config.plasticity_enabled && spikes > 0 {
            self.liquid
                .apply_modulator(query.surprise, self.config.stdp_learning_rate);
        }

        Ok(StepTelemetry {
            spikes_emitted: spikes,
            query,
        })
    }

    /// 1-Shot online teaching of the current working-memory hypervector as `class_id`.
    pub fn teach_current(&mut self, class_id: u16, weight: u8) {
        self.current_hv = match self.config.temporal_encoding {
            TemporalEncoding::PhaseWindow => self.working_memory.binarize(),
            TemporalEncoding::LogIsiChain { .. } => self.chain_hv,
        };
        self.memory.learn(class_id, &self.current_hv, weight);
    }

    /// Query associative memory against the current working-memory snapshot.
    #[inline]
    pub fn query_current(&self) -> QueryMatch {
        self.memory.query(&self.current_hv)
    }

    /// Query associative memory and populate per-class normalized distances for UI gauges.
    #[inline]
    pub fn query_current_with_distances(&self, out_distances: &mut [f32]) -> QueryMatch {
        self.memory
            .query_with_distances(&self.current_hv, out_distances)
    }
}
