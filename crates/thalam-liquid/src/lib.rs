#![no_std]

//! `thalam-liquid`: Pure-Rust `#![no_std]` event-driven Spiking Liquid Time-Constant (`sLTC`)
//! neural core with CSR sparse connectivity, bounded spike scheduler, and 3-factor STDP.
//!
//! ```
//! use thalam_liquid::LiquidNeuron;
//!
//! let mut neuron = LiquidNeuron::default_at(0);
//! let fired = neuron.receive_input(1_000, 3.0);
//! assert!(fired);
//! ```

pub mod queue;

use libm::expf;
use queue::{EventQueue, SpikeEvent};

/// Errors returned by `LiquidNetwork` operations (no panics on runtime inputs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiquidError {
    InvalidNeuron,
    QueueFull,
}

/// Sentinel timestamp indicating "never spiked / never arrived" (compact 8-byte representation
/// without `Option<u64>` discriminant padding, while keeping `t = 0` a valid timestamp).
pub const NO_TIMESTAMP: u64 = u64::MAX;

/// Closed-form continuous-time Spiking Liquid Time-Constant (`sLTC`) neuron.
#[derive(Clone, Copy, Debug)]
pub struct LiquidNeuron {
    pub v: f32,              // Membrane potential (v_rest = 0.0)
    pub g_exc: f32,          // Excitatory liquid conductance
    pub g_inh: f32,          // Inhibitory liquid conductance
    pub theta: f32,          // Adaptive homeostatic threshold
    pub last_update_us: u64, // Timestamp of last state integration
    pub last_spike_us: u64,  // Timestamp of last emitted spike (`NO_TIMESTAMP` if never)
    pub tau_mem_us: f32,     // Base passive membrane time constant (e.g. 20ms)
    pub tau_syn_us: f32,     // Synaptic conductance decay (e.g. 5ms)
    pub tau_theta_us: f32,   // Threshold adaptation decay (e.g. 100ms)
    pub theta_base: f32,     // Base firing threshold (e.g. 1.0)
    pub theta_jump: f32,     // Homeostatic increment on spike (e.g. 0.35)
    pub refractory_us: u64,  // Absolute refractory window (e.g. 2ms)
}

impl LiquidNeuron {
    pub const fn default_at(t_us: u64) -> Self {
        Self {
            v: 0.0,
            g_exc: 0.0,
            g_inh: 0.0,
            theta: 1.0,
            last_update_us: t_us,
            last_spike_us: NO_TIMESTAMP,
            tau_mem_us: 20_000.0,
            tau_syn_us: 5_000.0,
            tau_theta_us: 100_000.0,
            theta_base: 1.0,
            theta_jump: 0.35,
            refractory_us: 2_000,
        }
    }

    /// Advance membrane, conductance, and threshold analytically to `now_us` without injecting input.
    #[inline]
    pub fn decay_to(&mut self, now_us: u64) {
        let dt = now_us.saturating_sub(self.last_update_us) as f32;
        if dt <= 0.0 {
            return;
        }
        let decay_syn = expf(-dt / self.tau_syn_us);
        let g_exc_new = self.g_exc * decay_syn;
        let g_inh_new = self.g_inh * decay_syn;

        let g_exc_bar = 0.5 * (self.g_exc + g_exc_new);
        let g_inh_bar = 0.5 * (self.g_inh + g_inh_new);

        // Liquid effective decay rate compresses automatically during bursts
        let lambda_eff = (1.0 / self.tau_mem_us) + (g_exc_bar + g_inh_bar) * 0.001;
        const E_EXC: f32 = 1.6;
        const E_INH: f32 = -0.6;
        let v_inf = ((g_exc_bar * E_EXC + g_inh_bar * E_INH) * 0.001) / lambda_eff;

        let decay_mem = expf(-lambda_eff * dt);
        self.v = v_inf + (self.v - v_inf) * decay_mem;

        self.g_exc = g_exc_new;
        self.g_inh = g_inh_new;
        self.theta =
            self.theta_base + (self.theta - self.theta_base) * expf(-dt / self.tau_theta_us);
        self.last_update_us = now_us;
    }

    /// Exact closed-form continuous-time jump + impulse injection.
    ///
    /// Returns `true` if the neuron fires a spike at `now_us`.
    pub fn receive_input(&mut self, now_us: u64, weight: f32) -> bool {
        self.decay_to(now_us);

        if weight >= 0.0 {
            self.g_exc += weight;
            self.v += weight * 0.45;
        } else {
            self.g_inh += -weight;
            self.v += weight * 0.45;
        }

        let in_refractory = self.last_spike_us != NO_TIMESTAMP
            && now_us.saturating_sub(self.last_spike_us) < self.refractory_us;

        if !in_refractory && self.v >= self.theta {
            self.v = 0.0;
            self.theta += self.theta_jump;
            self.last_spike_us = now_us;
            true
        } else {
            false
        }
    }
}

/// Compact CSR synapse edge with 3-factor STDP eligibility trace.
#[derive(Clone, Copy, Debug)]
pub struct Synapse {
    pub dst: u16,
    pub weight: f32,
    pub eligibility: f32,
    pub delay_us: u32,
    pub last_pre_us: u64,
}

/// Maximum absolute neuromodulator gain accepted by 3-factor STDP (`[-10.0, 10.0]`),
/// supporting supranormal top-down surprise signals (e.g. `external_surprise = 3.5`)
/// as well as signed anti-Hebbian modulation while preventing unbounded weight blow-up.
pub const MAX_MODULATOR_GAIN: f32 = 10.0;

impl Synapse {
    pub const ZERO: Self = Self {
        dst: 0,
        weight: 0.0,
        eligibility: 0.0,
        delay_us: 1_000,
        last_pre_us: NO_TIMESTAMP,
    };

    /// Update eligibility trace on pre-synaptic arrival against the post-synaptic spike history.
    #[inline]
    pub fn update_stdp(&mut self, pre_us: u64, post_last_spike_us: u64) {
        const TAU_E: f32 = 80_000.0; // 80ms eligibility decay
        const TAU_PLUS: f32 = 20_000.0; // 20ms causal window
        const TAU_MINUS: f32 = 20_000.0; // 20ms anti-causal window
        const A_PLUS: f32 = 0.12;
        const A_MINUS: f32 = 0.10;

        if self.last_pre_us != NO_TIMESTAMP {
            let prev_pre = self.last_pre_us;
            let dt_e = pre_us.saturating_sub(prev_pre) as f32;
            if dt_e > 0.0 {
                self.eligibility *= expf(-dt_e / TAU_E);
            }
            // Lazy causal potentiation if post fired after previous pre spike
            if post_last_spike_us != NO_TIMESTAMP
                && post_last_spike_us >= prev_pre
                && post_last_spike_us <= pre_us
            {
                let dt_causal = (post_last_spike_us - prev_pre) as f32;
                self.eligibility += A_PLUS * expf(-dt_causal / TAU_PLUS);
            }
        }

        // Anti-causal depression if post fired shortly before this pre spike
        if post_last_spike_us != NO_TIMESTAMP && pre_us > post_last_spike_us {
            let dt_anti = (pre_us - post_last_spike_us) as f32;
            if dt_anti < 100_000.0 {
                self.eligibility -= A_MINUS * expf(-dt_anti / TAU_MINUS);
            }
        }

        self.eligibility = self.eligibility.clamp(-2.0, 2.0);
        self.last_pre_us = pre_us;
    }

    /// Update synaptic weight gated by neuromodulator signal `modulator` (clamped to
    /// `[-MAX_MODULATOR_GAIN, MAX_MODULATOR_GAIN]`; non-finite inputs are ignored).
    #[inline]
    pub fn apply_three_factor(&mut self, modulator: f32, learning_rate: f32) {
        if !modulator.is_finite() || !learning_rate.is_finite() {
            return;
        }
        let m = modulator.clamp(-MAX_MODULATOR_GAIN, MAX_MODULATOR_GAIN);
        self.weight = (self.weight + learning_rate * m * self.eligibility).clamp(-2.0, 2.0);
        self.eligibility *= 0.85;
    }
}

/// Deterministic SplitMix64 helper for topology generation.
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Sparse CSR `sLTC` spiking neural network with fixed-capacity event queue.
///
/// - `N`: Number of `LiquidNeuron`s
/// - `E`: Maximum number of CSR `Synapse` edges
/// - `Q`: Bounded min-heap `EventQueue` capacity
pub struct LiquidNetwork<const N: usize, const E: usize, const Q: usize> {
    pub neurons: [LiquidNeuron; N],
    pub row_ptr: [u32; N],
    pub row_len: [u16; N],
    pub synapses: [Synapse; E],
    pub edge_count: usize,
    pub queue: EventQueue<Q>,
}

impl<const N: usize, const E: usize, const Q: usize> LiquidNetwork<N, E, Q> {
    /// Deterministically wire a sparse recurrent/feedforward `sLTC` graph in CSR layout.
    ///
    /// - `fan_out`: outgoing synapses per neuron (clamped so `N * fan_out <= E`).
    /// - `exc_ratio`: fraction of excitatory synapses (e.g. `0.80`).
    /// - `base_delay_us`: minimum axonal delay in microseconds (e.g. `500`).
    pub fn from_seed_topology(
        mut seed: u64,
        fan_out: usize,
        exc_ratio: f32,
        base_delay_us: u32,
        delay_jitter_us: u32,
    ) -> Self {
        let neurons = [LiquidNeuron::default_at(0); N];
        let mut row_ptr = [0u32; N];
        let mut row_len = [0u16; N];
        let mut synapses = [Synapse::ZERO; E];

        let max_per_neuron = E.checked_div(N).unwrap_or(0);
        let actual_fan_out = fan_out.min(max_per_neuron).min(N.saturating_sub(1));
        let exc_thresh = (exc_ratio.clamp(0.0, 1.0) * (u32::MAX as f32)) as u32;

        let mut cursor = 0usize;
        for src in 0..N {
            row_ptr[src] = cursor as u32;
            let mut written = 0u16;
            for _ in 0..actual_fan_out {
                if cursor >= E {
                    break;
                }
                let r1 = splitmix64(&mut seed);
                let r2 = splitmix64(&mut seed);

                // Pick a destination neuron != src
                let mut dst = (r1 as usize) % N;
                if dst == src {
                    dst = (dst + 1) % N;
                }

                let is_exc = (r2 as u32) <= exc_thresh;
                let mag = 0.06 + ((r2 >> 32) as u32 as f32 / (u32::MAX as f32)) * 0.10;
                let weight = if is_exc { mag } else { -mag * 1.25 };
                let jitter = if delay_jitter_us > 0 {
                    ((r1 >> 32) as u32) % delay_jitter_us
                } else {
                    0
                };

                synapses[cursor] = Synapse {
                    dst: dst as u16,
                    weight,
                    eligibility: 0.0,
                    delay_us: base_delay_us.saturating_add(jitter),
                    last_pre_us: NO_TIMESTAMP,
                };
                cursor += 1;
                written = written.saturating_add(1);
            }
            row_len[src] = written;
        }

        Self {
            neurons,
            row_ptr,
            row_len,
            synapses,
            edge_count: cursor,
            queue: EventQueue::new(),
        }
    }

    /// Return the CSR slice range of outgoing synapses for `src`.
    #[inline]
    pub fn outgoing_range(&self, src: usize) -> Option<core::ops::Range<usize>> {
        if src >= N {
            return None;
        }
        let start = self.row_ptr[src] as usize;
        let end = start.saturating_add(self.row_len[src] as usize).min(E);
        Some(start..end)
    }

    /// Propagate a spike from `src` at `spike_us` onto all its outgoing CSR synapses.
    pub fn propagate_spike(&mut self, src: usize, spike_us: u64) -> Result<usize, LiquidError> {
        let Some(range) = self.outgoing_range(src) else {
            return Err(LiquidError::InvalidNeuron);
        };
        let mut scheduled = 0usize;
        for syn_idx in range {
            let dst = self.synapses[syn_idx].dst as usize;
            if dst >= N {
                continue;
            }
            let post_last = self.neurons[dst].last_spike_us;
            let syn = &mut self.synapses[syn_idx];
            syn.update_stdp(spike_us, post_last);
            let ev = SpikeEvent {
                deliver_us: spike_us.saturating_add(u64::from(syn.delay_us)),
                src: src as u16,
                dst: syn.dst,
                synapse_idx: syn_idx as u32,
                weight: syn.weight,
            };
            if self.queue.push(ev) {
                scheduled += 1;
            }
        }
        Ok(scheduled)
    }

    /// Inject an external sensory impulse into `target` at `now_us` and process due events up to
    /// `now_us` (strictly bounded by `max_events` to guarantee deterministic latency).
    ///
    /// Invokes `on_spike(neuron_id, spike_time_us)` for every spike emitted during this step.
    pub fn inject_and_step<F>(
        &mut self,
        target: usize,
        now_us: u64,
        weight: f32,
        max_events: usize,
        mut on_spike: F,
    ) -> Result<usize, LiquidError>
    where
        F: FnMut(usize, u64),
    {
        if target >= N {
            return Err(LiquidError::InvalidNeuron);
        }

        let mut processed = 0usize;
        let mut spikes = 0usize;

        // 1. Drain any previously scheduled spikes due on or before `now_us`.
        while processed < max_events {
            let Some(ev) = self.queue.pop_if_due(now_us) else {
                break;
            };
            processed += 1;
            let dst = ev.dst as usize;
            if dst < N && self.neurons[dst].receive_input(ev.deliver_us, ev.weight) {
                spikes += 1;
                on_spike(dst, ev.deliver_us);
                let _ = self.propagate_spike(dst, ev.deliver_us);
            }
        }

        // 2. Apply the new sensory input impulse at `now_us`.
        if self.neurons[target].receive_input(now_us, weight) {
            spikes += 1;
            on_spike(target, now_us);
            let _ = self.propagate_spike(target, now_us);
        }

        // 3. Drain any zero-delay spikes emitted at `now_us`.
        while processed < max_events {
            let Some(ev) = self.queue.pop_if_due(now_us) else {
                break;
            };
            processed += 1;
            let dst = ev.dst as usize;
            if dst < N && self.neurons[dst].receive_input(ev.deliver_us, ev.weight) {
                spikes += 1;
                on_spike(dst, ev.deliver_us);
                let _ = self.propagate_spike(dst, ev.deliver_us);
            }
        }

        Ok(spikes)
    }

    /// Apply neuromodulator `M(t)` (endogenous `[0.0, 1.0]` or top-down supranormal/signed gain
    /// in `[-10.0, 10.0]`) to active eligibility traces. Returns the number of updated synapses.
    pub fn apply_modulator(&mut self, modulator: f32, learning_rate: f32) -> usize {
        if !modulator.is_finite() || !learning_rate.is_finite() || modulator.abs() <= 1e-4 {
            return 0;
        }
        let mut updated = 0usize;
        for syn in &mut self.synapses[..self.edge_count] {
            if syn.eligibility.abs() > 1e-5 {
                syn.apply_three_factor(modulator, learning_rate);
                updated += 1;
            }
        }
        updated
    }

    /// Reset all neuron states and pending queue events while keeping topology and weights.
    pub fn reset_state(&mut self, t_us: u64) {
        for n in &mut self.neurons {
            *n = LiquidNeuron::default_at(t_us);
        }
        self.queue.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sltc_neuron_fires_and_respects_refractory_at_t_zero() {
        let mut n = LiquidNeuron::default_at(0);
        // Strong impulse at t = 0 should fire
        assert!(n.receive_input(0, 3.0));
        assert_eq!(n.last_spike_us, 0);
        assert!(n.theta > n.theta_base);

        // Within refractory window (1ms < 2ms), even huge input must not fire
        assert!(!n.receive_input(1_000, 10.0));

        // After refractory window (3ms >= 2ms), strong input can fire again
        assert!(n.receive_input(3_000, 5.0));
    }

    #[test]
    fn liquid_network_propagates_and_modulates_weights() {
        let mut net = LiquidNetwork::<64, 512, 256>::from_seed_topology(42, 8, 0.8, 500, 200);
        let initial_weights: [f32; 8] = core::array::from_fn(|i| net.synapses[i].weight);

        let mut total_spikes = 0usize;
        for step in 0..10u64 {
            let t = step * 1_000;
            let res = net.inject_and_step(0, t, 3.5, 64, |_, _| {
                total_spikes += 1;
            });
            assert!(res.is_ok());
        }
        assert!(total_spikes > 0, "expected network to emit spikes");

        // High surprise should unlock 3-factor STDP weight updates
        net.apply_modulator(0.95, 0.2);
        let changed = (0..8).any(|i| (net.synapses[i].weight - initial_weights[i]).abs() > 1e-6);
        assert!(
            changed,
            "expected high-surprise modulator to update active synapse weights"
        );
    }
}
