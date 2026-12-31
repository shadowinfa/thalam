#![no_std]

//! `thalam-engine`: Closed-loop `#![no_std]` cognitive core wiring:
//! `Sensory Stream -> sLTC LiquidNetwork -> Temporal Bridge -> AssociativeMemory -> Surprise M(t) -> 3-Factor STDP`.
//!
//! `v0.2.0` adds System-0/System-1/System-2 closed-loop integration hooks:
//! - Multi-channel continuous stream encoding (`TemporalEncoding::ChannelStream`)
//! - Top-down `inject_surprise(f32)` with exponential vigilance decay ($\tau = 8\text{ s}$) + supranormal STDP
//! - Fault-onset candidate latching (`latch_ood_candidate` / `discard_ood_candidate` / `teach_latched`)
//! - Efference copy route conditioning (`set_efference_route` / `mirror_class_to_routes`)
//! - Debounced regime & dwell telemetry (`TemporalSignal`, `calibrate_baseline`)
//! - Zero-allocation `#![no_std]` prototype bank persistence (`save_prototypes` / `load_prototypes`)
//!
//! ```
//! use thalam_engine::{EngineConfig, HyperVec, ThalamEngine};
//!
//! let mut engine = Box::new(ThalamEngine::<16, 64, 32, 8, 16>::new(EngineConfig::default()));
//! let hv = HyperVec::from_seed_const(42);
//! engine.teach_hv(5, &hv, 2);
//! let m = engine.query_hv(&hv);
//! assert_eq!(m.class_id, 5);
//! assert!(!m.is_unknown);
//! ```

use libm::{expf, log2f};
pub use thalam_hv as hv;
pub use thalam_hv::{DIM, HyperVec, LeakyBundler, LevelBasis, WORDS};
pub use thalam_liquid as liquid;
use thalam_liquid::NO_TIMESTAMP;
pub use thalam_liquid::{LiquidError, LiquidNetwork, LiquidNeuron, MAX_MODULATOR_GAIN, Synapse};
pub use thalam_memory as memory;
pub use thalam_memory::{
    ALL_ROUTES_MASK, AssociativeMemory, BitSlicedSlot, DEFAULT_OOD_THRESHOLD, MemoryCodecError,
    QueryMatch,
};

const NEURON_BASIS_SEED: u64 = 0x517C_C1B7_2722_0A95;
const TIME_BASIS_SEED: u64 = 0x243F_6A88_85A3_08D3;
const BUNDLER_SEED: u64 = 0x1319_8A2E_0370_7344;
const CHAIN_INIT_SEED: u64 = 0x6A09_E667_BB67_AE85;

/// Maximum number of continuous scalar channels tracked in `TemporalEncoding::ChannelStream`.
pub const MAX_STREAM_CHANNELS: usize = 15;
/// Default decay time constant (`8.0 s`) for top-down `inject_surprise` vigilance boosts.
const EXTERNAL_SURPRISE_TAU_US: f32 = 8_000_000.0;
/// Debounce streak required to confirm OOD or regime transitions in `TemporalSignal`.
const DEBOUNCE_STREAK: u8 = 3;

/// Temporal encoding strategy used by the bridge between `thalam-liquid` and `thalam-memory`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TemporalEncoding {
    /// Absolute phase inside `phase_window_us`: bundles `B[i] ⊗ T(phase)`.
    PhaseWindow,
    /// Order-sensitive log-scaled inter-spike interval chain:
    /// encodes `log2(isi_us)` across `[isi_min_us, isi_max_us]` into `T(isi)`, binds with `B[i]`,
    /// and folds into a cyclic-permuted rolling trajectory `chain = Π^313(chain) ⊗ (B[i] ⊗ T(isi))`.
    LogIsiChain { isi_min_us: u64, isi_max_us: u64 },
    /// Multi-channel continuous sensor stream (`0..num_channels`, `num_channels <= 15`):
    /// tracks adaptive per-channel EMA values quantized across `[val_min, val_max]` into correlated
    /// `LevelBasis` vectors bound with orthogonal channel roles via 64-wide bitwise majority vote,
    /// while driving `sLTC` liquid neurons proportionally to channel innovation `|x - ema|`.
    ChannelStream {
        num_channels: usize,
        val_min: f32,
        val_max: f32,
    },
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

/// Debounced System-0 -> System-1 temporal regime & anomaly signal (`v0.2.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalSignal {
    pub timestamp_us: u64,
    pub class_id: u16,
    /// `true` when matched to a known regime (`!is_ood` and at least one prototype active).
    pub has_regime: bool,
    /// Normalized Hamming similarity `1.0 - distance` in `[0.0, 1.0]`.
    pub similarity: f32,
    /// Normalized Hamming distance in `[0.0, 1.0]`.
    pub distance: f32,
    /// Raw modulator surprise score (`>= 0.0`, includes decaying external surprise).
    pub surprise: f32,
    /// Calibrated novelty in $\sigma$ units (`>= 5.0` indicates $5\sigma$ OOD) + external boost.
    pub surprise_sigma: f32,
    /// Debounced $5\sigma$ unknown flag (suppressed during efference transition grace windows).
    pub is_ood: bool,
    /// Edge-triggered `true` on the step a new debounced regime is entered.
    pub regime_changed: bool,
    /// Microseconds elapsed since entering the current debounced regime.
    pub dwell_us: u64,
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
    pub last_event_us: u64,
    pub chain_hv: HyperVec,
    pub total_spikes: u64,
    // --- v0.2.0 System 0 / 1 / 2 closed-loop state ---
    latched_hv: HyperVec,
    latched_route_id: u8,
    has_latched: bool,
    active_route_id: u8,
    efference_grace_until_us: u64,
    external_surprise_boost: f32,
    external_surprise_ts_us: u64,
    baseline_calibrated: bool,
    mu_sim: f32,
    sigma_sim: f32,
    ood_sigma_thresh: f32,
    current_regime: u16,
    has_current_regime: bool,
    regime_enter_us: u64,
    candidate_regime: u16,
    candidate_streak: u8,
    ood_streak: u8,
    channel_ema: [f32; MAX_STREAM_CHANNELS],
    channel_last_us: [u64; MAX_STREAM_CHANNELS],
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
            last_event_us: 0,
            chain_hv,
            total_spikes: 0,
            latched_hv: HyperVec::zero(),
            latched_route_id: 0,
            has_latched: false,
            active_route_id: 0,
            efference_grace_until_us: 0,
            external_surprise_boost: 0.0,
            external_surprise_ts_us: 0,
            baseline_calibrated: false,
            mu_sim: 0.975,
            sigma_sim: 0.007,
            ood_sigma_thresh: 5.0,
            current_regime: 0,
            has_current_regime: false,
            regime_enter_us: 0,
            candidate_regime: 0,
            candidate_streak: 0,
            ood_streak: 0,
            channel_ema: [0.0; MAX_STREAM_CHANNELS],
            channel_last_us: [NO_TIMESTAMP; MAX_STREAM_CHANNELS],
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
        self.last_event_us = t_us;
        self.chain_hv = HyperVec::from_seed(self.config.seed ^ CHAIN_INIT_SEED);
        self.channel_ema = [0.0; MAX_STREAM_CHANNELS];
        self.channel_last_us = [NO_TIMESTAMP; MAX_STREAM_CHANNELS];
        self.ood_streak = 0;
        self.candidate_streak = 0;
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
        self.last_event_us = now_us;

        if let TemporalEncoding::ChannelStream {
            num_channels,
            val_min,
            val_max,
        } = self.config.temporal_encoding
        {
            return self.ingest_channel_stream_step(
                channel,
                value,
                now_us,
                num_channels,
                val_min,
                val_max,
                on_spike,
            );
        }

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
                    TemporalEncoding::ChannelStream { .. } => {}
                }
            },
        )?;

        self.total_spikes = self.total_spikes.saturating_add(spikes as u64);
        if spikes > 0 {
            self.current_hv = match encoding {
                TemporalEncoding::PhaseWindow => self.working_memory.binarize(),
                TemporalEncoding::LogIsiChain { .. } => self.chain_hv,
                TemporalEncoding::ChannelStream { .. } => self.current_hv,
            };
        }

        let mut query = self
            .memory
            .query_for_route(&self.current_hv, self.active_route_id);
        let ext_boost = self.decayed_external_surprise(now_us);
        query.surprise += ext_boost;

        if self.config.plasticity_enabled && spikes > 0 {
            let _ = self
                .liquid
                .apply_modulator(query.surprise, self.config.stdp_learning_rate);
        }

        Ok(StepTelemetry {
            spikes_emitted: spikes,
            query,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_channel_stream_step<F>(
        &mut self,
        channel: usize,
        value: f32,
        now_us: u64,
        num_channels: usize,
        val_min: f32,
        val_max: f32,
        on_spike: F,
    ) -> Result<StepTelemetry, LiquidError>
    where
        F: FnMut(usize, u64),
    {
        let k = num_channels.clamp(1, MAX_STREAM_CHANNELS);
        let mut innovation = 0.0f32;
        if channel < k && value.is_finite() {
            let prev_ts = self.channel_last_us[channel];
            let prev_ema = self.channel_ema[channel];
            let alpha = if prev_ts == NO_TIMESTAMP {
                1.0
            } else if now_us.saturating_sub(prev_ts) < 250_000 {
                0.55
            } else {
                0.70
            };
            let next_ema = (1.0 - alpha) * prev_ema + alpha * value;
            innovation = (value - prev_ema).abs();
            self.channel_ema[channel] = next_ema;
            self.channel_last_us[channel] = now_us;
        }

        // Drive sLTC neuron proportionally to channel innovation so eligibility traces track jumps
        let target = channel.checked_rem(N).unwrap_or(0);
        let drive = 0.65 + innovation * 3.2;
        let spikes = self.liquid.inject_and_step(
            target,
            now_us,
            drive,
            self.config.max_events_per_step,
            on_spike,
        )?;
        self.total_spikes = self.total_spikes.saturating_add(spikes as u64);

        self.current_hv = self.encode_channel_stream_hv(k, val_min, val_max);

        let mut query = self
            .memory
            .query_for_route(&self.current_hv, self.active_route_id);
        query.surprise += self.decayed_external_surprise(now_us);

        if self.config.plasticity_enabled && spikes > 0 {
            let _ = self
                .liquid
                .apply_modulator(query.surprise, self.config.stdp_learning_rate);
        }

        Ok(StepTelemetry {
            spikes_emitted: spikes,
            query,
        })
    }

    /// 64-way bit-parallel majority-vote encoder across `k` continuous EMA channels (`< 1.5 µs`).
    fn encode_channel_stream_hv(&self, k: usize, val_min: f32, val_max: f32) -> HyperVec {
        let span = (val_max - val_min).max(1e-6);
        let mut level_refs: [&HyperVec; MAX_STREAM_CHANNELS] =
            [self.time_basis.level(0); MAX_STREAM_CHANNELS];
        let mut role_states = [0u64; MAX_STREAM_CHANNELS];

        for c in 0..k {
            let norm = ((self.channel_ema[c] - val_min) / span).clamp(0.0, 1.0);
            level_refs[c] = self.time_basis.encode(norm);
            role_states[c] = self.config.seed
                ^ NEURON_BASIS_SEED
                ^ (c as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }

        let need_tie = (k & 1) == 0;
        let total_inputs = if need_tie { k + 1 } else { k };
        let threshold = (total_inputs / 2) + 1;
        let mut tie_state = self.config.seed ^ BUNDLER_SEED;

        let mut out = HyperVec::zero();
        for (w, out_word) in out.words.iter_mut().enumerate() {
            // 4-bit vertical carry-save counter across 64 dimensions in parallel (`0..=15`)
            let mut s0 = 0u64;
            let mut s1 = 0u64;
            let mut s2 = 0u64;
            let mut s3 = 0u64;

            for c in 0..k {
                let role_w = splitmix64_next(&mut role_states[c]);
                // Coprime word offset (gcd(23, 160) == 1) decorrelates level flips across channels
                let lvl_w = level_refs[c].words[(w + c * 23) % WORDS];
                let x = role_w ^ lvl_w;

                let c0 = s0 & x;
                s0 ^= x;
                let c1 = s1 & c0;
                s1 ^= c0;
                let c2 = s2 & c1;
                s2 ^= c1;
                s3 ^= c2;
            }

            if need_tie {
                let x = splitmix64_next(&mut tie_state);
                let c0 = s0 & x;
                s0 ^= x;
                let c1 = s1 & c0;
                s1 ^= c0;
                let c2 = s2 & c1;
                s2 ^= c1;
                s3 ^= c2;
            }

            *out_word = ge_threshold_mask(s0, s1, s2, s3, threshold as u8);
        }

        out
    }

    /// 1-Shot online teaching of the current working-memory hypervector as `class_id` in the
    /// active efference route (`0` by default).
    pub fn teach_current(&mut self, class_id: u16, weight: u8) {
        self.current_hv = match self.config.temporal_encoding {
            TemporalEncoding::PhaseWindow => self.working_memory.binarize(),
            TemporalEncoding::LogIsiChain { .. } => self.chain_hv,
            TemporalEncoding::ChannelStream {
                num_channels,
                val_min,
                val_max,
            } => self.encode_channel_stream_hv(
                num_channels.clamp(1, MAX_STREAM_CHANNELS),
                val_min,
                val_max,
            ),
        };
        self.memory
            .learn_for_route(class_id, self.active_route_id, &self.current_hv, weight);
        self.current_regime = class_id;
        self.has_current_regime = true;
        self.regime_enter_us = self.last_event_us;
        self.ood_streak = 0;
    }

    /// 1-Shot online teaching of an external 10,240-bit hypervector as `class_id`
    /// in the active efference route.
    #[inline]
    pub fn teach_hv(&mut self, class_id: u16, hv: &HyperVec, weight: u8) {
        self.memory
            .learn_for_route(class_id, self.active_route_id, hv, weight);
    }

    /// Latch the current working-memory hypervector and efference route at anomaly onset so
    /// outcome-gated plasticity can compile the pre-mitigation state after verification.
    pub fn latch_ood_candidate(&mut self) {
        self.latched_hv = self.current_hv;
        self.latched_route_id = self.active_route_id;
        self.has_latched = true;
    }

    /// Discard any latched OOD candidate without modifying prototype memory (e.g. when System 1
    /// rejects a hallucinated System 2 action).
    pub fn discard_ood_candidate(&mut self) {
        self.has_latched = false;
    }

    /// Whether an OOD candidate hypervector is currently latched.
    #[inline]
    pub const fn has_latched_candidate(&self) -> bool {
        self.has_latched
    }

    /// Compile the previously latched OOD candidate into `class_id` (falls back to `teach_current`
    /// if no candidate is latched).
    pub fn teach_latched(&mut self, class_id: u16, weight: u8) {
        if self.has_latched {
            self.memory
                .learn_for_route(class_id, self.latched_route_id, &self.latched_hv, weight);
            self.has_latched = false;
        } else {
            self.teach_current(class_id, weight);
        }
    }

    /// Inject a top-down neuromodulator surprise signal (e.g. `external_surprise = 3.5` from
    /// System 1 semantic alerts).
    ///
    /// 1. Consolidates active `sLTC` synaptic eligibility traces immediately via 3-factor STDP.
    /// 2. Sets an exponentially decaying vigilance boost ($\tau = 8\text{ s}$) reflected in
    ///    subsequent `query_current` / `query_signal` calls.
    ///
    /// Returns the number of `sLTC` synapses updated immediately.
    pub fn inject_surprise(&mut self, boost: f32) -> usize {
        if !boost.is_finite() {
            return 0;
        }
        if boost > 0.0 {
            let current = self.decayed_external_surprise(self.last_event_us);
            self.external_surprise_boost = current.max(boost);
            self.external_surprise_ts_us = self.last_event_us;
        }
        self.liquid
            .apply_modulator(boost, self.config.stdp_learning_rate)
    }

    /// Set the active efference maneuver route (`0..64`) and start a transition grace window
    /// (`grace_us`, e.g. `1_000_000` for `1.0 s`) to suppress transient OOD alarms during
    /// commanded physical state transitions.
    pub fn set_efference_route(&mut self, route_id: u8, grace_us: u64) {
        let clamped = route_id & 63;
        if clamped != self.active_route_id {
            self.active_route_id = clamped;
            self.efference_grace_until_us = self.last_event_us.saturating_add(grace_us);
            self.ood_streak = 0;
            self.candidate_streak = 0;
        }
    }

    /// Current active efference route ID (`0..64`).
    #[inline]
    pub const fn active_route_id(&self) -> u8 {
        self.active_route_id
    }

    /// Mirror an already-learned `class_id` prototype across all routes set in `extra_routes_mask`.
    pub fn mirror_class_to_routes(&mut self, class_id: u16, extra_routes_mask: u64) -> usize {
        self.memory
            .mirror_class_to_routes(class_id, extra_routes_mask)
    }

    /// Calibrate the similarity baseline `(mean_similarity, std_similarity)` used to compute
    /// `TemporalSignal.surprise_sigma` and $5\sigma$ OOD gating.
    pub fn calibrate_baseline(&mut self, mean_similarity: f32, std_similarity: f32) {
        if mean_similarity.is_finite() && std_similarity.is_finite() {
            self.mu_sim = mean_similarity.clamp(0.5, 1.0);
            self.sigma_sim = std_similarity.clamp(0.007, 0.25);
            self.baseline_calibrated = true;
        }
    }

    /// Remove all prototypes associated with `class_id`.
    pub fn forget_class(&mut self, class_id: u16) {
        self.memory.forget(class_id);
    }

    /// Update the normalized Hamming OOD threshold at runtime.
    pub fn set_ood_threshold(&mut self, ood_threshold: f32) {
        if ood_threshold.is_finite() {
            let clamped = ood_threshold.clamp(0.01, 0.50);
            self.config.ood_threshold = clamped;
            self.memory.ood_threshold = clamped;
        }
    }

    /// Exact byte size required to serialize all currently active prototypes (`THLM` v2).
    #[inline]
    pub fn prototypes_encoded_size(&self) -> usize {
        self.memory.encoded_size()
    }

    /// Save active prototype bank into `out` (`#![no_std]`, zero heap allocation).
    #[inline]
    pub fn save_prototypes(&self, out: &mut [u8]) -> Result<usize, MemoryCodecError> {
        self.memory.save_prototypes(out)
    }

    /// Load prototype bank from `src` (`#![no_std]`, fail-closed validation).
    #[inline]
    pub fn load_prototypes(&mut self, src: &[u8]) -> Result<usize, MemoryCodecError> {
        let count = self.memory.load_prototypes(src)?;
        self.config.ood_threshold = self.memory.ood_threshold;
        Ok(count)
    }

    /// Query associative memory against the current working-memory snapshot.
    #[inline]
    pub fn query_current(&self) -> QueryMatch {
        let mut q = self
            .memory
            .query_for_route(&self.current_hv, self.active_route_id);
        q.surprise += self.decayed_external_surprise(self.last_event_us);
        q
    }

    /// Query associative memory against an external 10,240-bit hypervector in the active route.
    #[inline]
    pub fn query_hv(&self, hv: &HyperVec) -> QueryMatch {
        let mut q = self.memory.query_for_route(hv, self.active_route_id);
        q.surprise += self.decayed_external_surprise(self.last_event_us);
        q
    }

    /// Query associative memory and update debounced regime / OOD / dwell state (`TemporalSignal`).
    pub fn query_signal(&mut self) -> TemporalSignal {
        let active_any = self.memory.active_count() > 0;
        let decayed_boost = self.decayed_external_surprise(self.last_event_us);

        if !active_any {
            return TemporalSignal {
                timestamp_us: self.last_event_us,
                class_id: 0,
                has_regime: false,
                similarity: 0.0,
                distance: 0.5,
                surprise: 1.0 + decayed_boost,
                surprise_sigma: decayed_boost,
                is_ood: false,
                regime_changed: false,
                dwell_us: 0,
            };
        }

        let q = self
            .memory
            .query_for_route(&self.current_hv, self.active_route_id);
        let best_sim = (1.0 - q.distance).clamp(0.0, 1.0);

        let raw_sigma = if self.baseline_calibrated {
            ((self.mu_sim - best_sim) / self.sigma_sim).max(0.0)
        } else {
            let denom = self.memory.ood_threshold.max(0.05);
            (q.distance / denom) * self.ood_sigma_thresh
        };
        let surprise_sigma = raw_sigma + decayed_boost;

        let in_grace = self.last_event_us < self.efference_grace_until_us;
        let raw_ood = if self.baseline_calibrated {
            (raw_sigma >= self.ood_sigma_thresh) && !in_grace
        } else {
            q.is_unknown && !in_grace
        };

        if raw_ood {
            self.ood_streak = self.ood_streak.saturating_add(1);
        } else {
            self.ood_streak = 0;
        }

        let is_ood = self.ood_streak >= DEBOUNCE_STREAK;
        let mut regime_changed = false;

        if !is_ood {
            if !self.has_current_regime || q.class_id != self.current_regime {
                if self.candidate_streak > 0 && q.class_id == self.candidate_regime {
                    self.candidate_streak = self.candidate_streak.saturating_add(1);
                } else {
                    self.candidate_regime = q.class_id;
                    self.candidate_streak = 1;
                }
                if self.candidate_streak >= DEBOUNCE_STREAK {
                    self.current_regime = q.class_id;
                    self.has_current_regime = true;
                    self.regime_enter_us = self.last_event_us;
                    self.candidate_streak = 0;
                    regime_changed = true;
                }
            } else {
                self.candidate_streak = 0;
            }
        } else if self.has_current_regime {
            self.has_current_regime = false;
            self.regime_enter_us = self.last_event_us;
            self.candidate_streak = 0;
        }

        let dwell_us = self.last_event_us.saturating_sub(self.regime_enter_us);
        let reported_class = if self.has_current_regime {
            self.current_regime
        } else {
            q.class_id
        };

        TemporalSignal {
            timestamp_us: self.last_event_us,
            class_id: reported_class,
            has_regime: !is_ood,
            similarity: best_sim,
            distance: q.distance,
            surprise: q.surprise + decayed_boost,
            surprise_sigma,
            is_ood,
            regime_changed,
            dwell_us,
        }
    }

    /// Query associative memory and populate per-class normalized distances for UI gauges.
    #[inline]
    pub fn query_current_with_distances(&self, out_distances: &mut [f32]) -> QueryMatch {
        let mut q = self
            .memory
            .query_with_distances(&self.current_hv, out_distances);
        q.surprise += self.decayed_external_surprise(self.last_event_us);
        q
    }

    fn decayed_external_surprise(&self, now_us: u64) -> f32 {
        if self.external_surprise_boost <= 0.0 {
            return 0.0;
        }
        let dt_us = now_us.saturating_sub(self.external_surprise_ts_us) as f32;
        let decayed = self.external_surprise_boost * expf(-dt_us / EXTERNAL_SURPRISE_TAU_US);
        if decayed < 0.05 { 0.0 } else { decayed }
    }
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Bit-parallel unsigned 4-bit `>= thresh` comparator across 64 lanes (`thresh` in `1..=15`).
#[inline]
fn ge_threshold_mask(s0: u64, s1: u64, s2: u64, s3: u64, thresh: u8) -> u64 {
    let t0 = if (thresh & 1) != 0 { !0u64 } else { 0u64 };
    let t1 = if (thresh & 2) != 0 { !0u64 } else { 0u64 };
    let t2 = if (thresh & 4) != 0 { !0u64 } else { 0u64 };
    let t3 = if (thresh & 8) != 0 { !0u64 } else { 0u64 };

    // Borrow chain for `s - thresh`; lane is `>= thresh` iff final borrow `b4 == 0`
    let b1 = (!s0) & t0;
    let b2 = ((!s1) & t1) | (((!s1) | t1) & b1);
    let b3 = ((!s2) & t2) | (((!s2) | t2) & b2);
    let b4 = ((!s3) & t3) | (((!s3) | t3) & b3);
    !b4
}

#[cfg(test)]
mod hv_seam_tests {
    use super::*;

    #[test]
    fn test_teach_hv_and_query_hv_roundtrip() {
        let mut engine = ThalamEngine::<8, 4, 2, 16, 8>::new(EngineConfig::default());
        let h1 = HyperVec::from_seed_const(101);
        let h2 = HyperVec::from_seed_const(202);
        engine.teach_hv(1, &h1, 2);
        engine.teach_hv(2, &h2, 2);

        let m1 = engine.query_hv(&h1);
        assert!(!m1.is_unknown);
        assert_eq!(m1.class_id, 1);

        let m2 = engine.query_hv(&h2);
        assert!(!m2.is_unknown);
        assert_eq!(m2.class_id, 2);
    }
}
