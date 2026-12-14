//! `thalam-wasm`: `wasm32-unknown-unknown` (+ `simd128`) bridge exposing zero-copy linear-memory
//! telemetry views (`Float32Array`, `Uint32Array`, `Uint16Array`, `Uint8Array`) for the
//! SolidJS + WebGPU "Living Connectome & Hypercube" Observatory.

use thalam_engine::{EngineConfig, ThalamEngine};
use thalam_hv::{HyperVec, WORDS};
use thalam_memory::QueryMatch;
use wasm_bindgen::prelude::*;

pub const NEURONS: usize = 512;
pub const EDGES: usize = 3072;
pub const QUEUE: usize = 1024;
pub const CLASSES: usize = 16;
pub const TIME_LEVELS: usize = 32;

type WasmEngine = ThalamEngine<NEURONS, EDGES, QUEUE, CLASSES, TIME_LEVELS>;

/// Zero-copy WASM handle for the Thalam closed-loop engine.
#[wasm_bindgen]
pub struct WasmThalam {
    engine: Box<WasmEngine>,
    // Zero-copy telemetry buffers exposed as raw pointers into WASM linear memory
    potentials: Box<[f32; NEURONS]>,
    spike_flash: Box<[f32; NEURONS]>,
    positions: Box<[f32; NEURONS * 3]>,
    edge_endpoints: Box<[u16; EDGES * 2]>,
    edge_weights: Box<[f32; EDGES]>,
    hv_words_u32: Box<[u32; WORDS * 2]>,
    class_distances: Box<[f32; CLASSES]>,
    class_active: Box<[u8; CLASSES]>,
    // Clean learned prototype snapshots so the RAM chaos slider can apply exact ratios
    clean_prototypes: Box<[HyperVec; CLASSES]>,
    corruption_ratio: f32,
    iot_rng: u64,
    last_match: QueryMatch,
    last_step_spikes: u32,
}

impl Default for WasmThalam {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl WasmThalam {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        let config = EngineConfig {
            fan_out: 6,
            ood_threshold: 0.475,
            ..EngineConfig::default()
        };
        let engine = Box::new(WasmEngine::new(config));

        // Deterministic 3D layered connectome layout (4 concentric cortical shells)
        let mut positions = Box::new([0.0f32; NEURONS * 3]);
        for i in 0..NEURONS {
            let layer = i / 128; // 0..4
            let idx_in_layer = i % 128;
            let golden_angle = 2.399_963_2f32 * (idx_in_layer as f32);
            let y_norm = 1.0 - (2.0 * (idx_in_layer as f32 + 0.5) / 128.0);
            let ring_r = (1.0 - y_norm * y_norm).max(0.0).sqrt();
            let shell_r = 0.35 + (layer as f32) * 0.22;

            positions[i * 3] = ring_r * golden_angle.cos() * shell_r;
            positions[i * 3 + 1] = y_norm * shell_r * 0.85;
            positions[i * 3 + 2] = ring_r * golden_angle.sin() * shell_r;
        }

        let mut edge_endpoints = Box::new([0u16; EDGES * 2]);
        let mut edge_weights = Box::new([0.0f32; EDGES]);
        let mut e_cursor = 0usize;
        for src in 0..NEURONS {
            if let Some(range) = engine.liquid.outgoing_range(src) {
                for syn_idx in range {
                    if e_cursor >= EDGES {
                        break;
                    }
                    let syn = engine.liquid.synapses[syn_idx];
                    edge_endpoints[e_cursor * 2] = src as u16;
                    edge_endpoints[e_cursor * 2 + 1] = syn.dst;
                    edge_weights[e_cursor] = syn.weight;
                    e_cursor += 1;
                }
            }
        }

        let mut inst = Self {
            engine,
            potentials: Box::new([0.0f32; NEURONS]),
            spike_flash: Box::new([0.0f32; NEURONS]),
            positions,
            edge_endpoints,
            edge_weights,
            hv_words_u32: Box::new([0u32; WORDS * 2]),
            class_distances: Box::new([1.0f32; CLASSES]),
            class_active: Box::new([0u8; CLASSES]),
            clean_prototypes: Box::new([HyperVec::zero(); CLASSES]),
            corruption_ratio: 0.0,
            iot_rng: 0x1070_CAFE_BABE_1337,
            last_match: QueryMatch {
                class_id: 0,
                distance: 0.5,
                is_unknown: true,
                surprise: 1.0,
            },
            last_step_spikes: 0,
        };
        inst.sync_telemetry();
        inst
    }

    // --- Zero-Copy Linear Memory Accessors ---

    pub fn neuron_count(&self) -> usize {
        NEURONS
    }

    pub fn edge_count(&self) -> usize {
        self.engine.liquid.edge_count.min(EDGES)
    }

    pub fn max_classes(&self) -> usize {
        CLASSES
    }

    pub fn hv_words_len(&self) -> usize {
        WORDS * 2
    }

    pub fn potentials_ptr(&self) -> *const f32 {
        self.potentials.as_ptr()
    }

    pub fn positions_ptr(&self) -> *const f32 {
        self.positions.as_ptr()
    }

    pub fn edge_endpoints_ptr(&self) -> *const u16 {
        self.edge_endpoints.as_ptr()
    }

    pub fn edge_weights_ptr(&self) -> *const f32 {
        self.edge_weights.as_ptr()
    }

    pub fn hv_words_ptr(&self) -> *const u32 {
        self.hv_words_u32.as_ptr()
    }

    pub fn distances_ptr(&self) -> *const f32 {
        self.class_distances.as_ptr()
    }

    pub fn class_active_ptr(&self) -> *const u8 {
        self.class_active.as_ptr()
    }

    // --- Scalar Telemetry ---

    pub fn last_match_class(&self) -> u16 {
        self.last_match.class_id
    }

    pub fn last_match_distance(&self) -> f32 {
        self.last_match.distance
    }

    pub fn last_match_unknown(&self) -> bool {
        self.last_match.is_unknown
    }

    pub fn last_match_surprise(&self) -> f32 {
        self.last_match.surprise
    }

    pub fn total_spikes(&self) -> f64 {
        self.engine.total_spikes as f64
    }

    pub fn last_step_spikes(&self) -> u32 {
        self.last_step_spikes
    }

    pub fn ood_threshold(&self) -> f32 {
        self.engine.memory.ood_threshold
    }

    // --- Stream Ingestion & Controls ---

    pub fn ingest_event(&mut self, channel: u32, value: f32, now_us: f64) {
        let t = now_us.max(0.0) as u64;
        self.decay_visual_flashes();
        let flashes = &mut *self.spike_flash;
        if let Ok(tel) = self
            .engine
            .ingest_event_with_hook(channel as usize, value, t, |nid, _| {
                if nid < NEURONS {
                    flashes[nid] = 1.0;
                }
            })
        {
            self.last_step_spikes = tel.spikes_emitted as u32;
            self.last_match = tel.query;
        }
        self.sync_telemetry();
    }

    /// Encode FFT audio magnitude bands (`[0.0..1.0]`) into sensory spikes.
    pub fn ingest_audio_bands(&mut self, bands: &[f32], now_us: f64) {
        let t = now_us.max(0.0) as u64;
        self.decay_visual_flashes();
        let mut step_spikes = 0u32;
        let flashes = &mut *self.spike_flash;

        for (i, &mag) in bands.iter().enumerate() {
            if mag < 0.08 {
                continue;
            }
            let ch = (i * 7) % 128;
            if let Ok(tel) = self.engine.ingest_event_with_hook(
                ch,
                mag * 4.0,
                t.saturating_add(i as u64 * 120),
                |nid, _| {
                    if nid < NEURONS {
                        flashes[nid] = 1.0;
                    }
                },
            ) {
                step_spikes = step_spikes.saturating_add(tel.spikes_emitted as u32);
                self.last_match = tel.query;
            }
        }
        self.last_step_spikes = step_spikes;
        self.sync_telemetry();
    }

    /// Encode 2D pointer gesture kinematics `(x, y, vx, vy)` into sensory channels.
    pub fn ingest_gesture(&mut self, x: f32, y: f32, vx: f32, vy: f32, now_us: f64) {
        let t = now_us.max(0.0) as u64;
        self.decay_visual_flashes();
        let flashes = &mut *self.spike_flash;

        let bx = ((x.clamp(0.0, 1.0) * 31.0) as usize).min(31);
        let by = ((y.clamp(0.0, 1.0) * 31.0) as usize).min(31);
        let speed = (vx * vx + vy * vy).sqrt().clamp(0.0, 4.0);
        let impulse = 1.8 + speed * 1.2;

        let mut step_spikes = 0u32;
        for (idx, ch) in [bx, 32 + by, 64 + ((bx ^ by) % 32)].into_iter().enumerate() {
            if let Ok(tel) = self.engine.ingest_event_with_hook(
                ch,
                impulse,
                t.saturating_add(idx as u64 * 250),
                |nid, _| {
                    if nid < NEURONS {
                        flashes[nid] = 1.0;
                    }
                },
            ) {
                step_spikes = step_spikes.saturating_add(tel.spikes_emitted as u32);
                self.last_match = tel.query;
            }
        }
        self.last_step_spikes = step_spikes;
        self.sync_telemetry();
    }

    /// Generate and ingest synthetic IoT / eBPF packet bursts:
    /// - `0`: Normal IoT Heartbeat
    /// - `1`: Stealth Port Scan
    /// - `2`: Data Exfiltration Burst
    /// - `3`: Volumetric DDoS SYN Flood
    pub fn step_iot_stream(&mut self, mode: u32, now_us: f64) {
        let t = now_us.max(0.0) as u64;
        self.decay_visual_flashes();
        let mut step_spikes = 0u32;

        let (burst_len, base_ch, stride, weight): (usize, usize, usize, f32) = match mode {
            0 => (3, 4, 3, 2.4),    // Calm periodic telemetry
            1 => (6, 40, 11, 2.8),  // Sweeping port entropy
            2 => (8, 84, 5, 3.6),   // Dense outbound exfil
            _ => (12, 100, 7, 4.4), // High-intensity DDoS flood
        };

        for k in 0..burst_len {
            let r = self.next_rng();
            let jitter_ch = (r as usize) % 3;
            let ch = (base_ch + k * stride + jitter_ch) % 128;
            let flashes = &mut *self.spike_flash;
            if let Ok(tel) = self.engine.ingest_event_with_hook(
                ch,
                weight,
                t.saturating_add(k as u64 * 350),
                |nid, _| {
                    if nid < NEURONS {
                        flashes[nid] = 1.0;
                    }
                },
            ) {
                step_spikes = step_spikes.saturating_add(tel.spikes_emitted as u32);
                self.last_match = tel.query;
            }
        }

        self.last_step_spikes = step_spikes;
        self.sync_telemetry();
    }

    /// 1-Shot teach current working-memory hypervector into `class_id`.
    pub fn teach_class(&mut self, class_id: u16, weight: u8) {
        let idx = (class_id as usize) % CLASSES;
        // Restore clean plane before bundling if corruption is currently active
        if self.corruption_ratio > 0.0
            && let Some(slot) = self.engine.memory.slot_mut(idx)
            && slot.active
        {
            slot.planes[3] = self.clean_prototypes[idx];
        }

        self.engine.teach_current(class_id, weight.max(1));

        if let Some(slot) = self.engine.memory.slot(idx) {
            self.clean_prototypes[idx] = *slot.prototype();
        }
        // Re-apply active corruption ratio if non-zero
        if self.corruption_ratio > 0.0 {
            self.apply_corruption_snapshot(self.corruption_ratio);
        }
        self.sync_telemetry();
    }

    /// 1-Shot teach an external `10,240`-bit hypervector (`320` little-endian `u32` words) into `class_id`.
    pub fn teach_hv_u32(&mut self, class_id: u16, words_u32: &[u32], weight: u8) -> bool {
        if words_u32.len() != WORDS * 2 {
            return false;
        }
        let mut words = [0u64; WORDS];
        for i in 0..WORDS {
            words[i] = u64::from(words_u32[i * 2]) | (u64::from(words_u32[i * 2 + 1]) << 32);
        }
        let hv = thalam_hv::HyperVec { words };
        self.engine.teach_hv(class_id, &hv, weight.max(1));
        self.sync_telemetry();
        true
    }

    /// Query associative memory against an external `10,240`-bit hypervector (`320` `u32` words),
    /// updating `last_match` telemetry (`class_id`, `distance`, `is_unknown`, `surprise`).
    pub fn query_hv_u32(&mut self, words_u32: &[u32]) -> bool {
        if words_u32.len() != WORDS * 2 {
            return false;
        }
        let mut words = [0u64; WORDS];
        for i in 0..WORDS {
            words[i] = u64::from(words_u32[i * 2]) | (u64::from(words_u32[i * 2 + 1]) << 32);
        }
        let hv = thalam_hv::HyperVec { words };
        self.last_match = self.engine.query_hv(&hv);
        true
    }

    /// Set exact RAM bit-corruption ratio (`0.0..=0.45`) across all active prototypes.
    pub fn set_corruption_ratio(&mut self, ratio: f32) {
        let clamped = ratio.clamp(0.0, 0.45);
        self.corruption_ratio = clamped;
        self.apply_corruption_snapshot(clamped);
        self.sync_telemetry();
    }

    pub fn set_plasticity_enabled(&mut self, enabled: bool) {
        self.engine.config.plasticity_enabled = enabled;
    }

    pub fn reset_window(&mut self, now_us: f64) {
        self.engine.reset_window(now_us.max(0.0) as u64);
        self.spike_flash.fill(0.0);
        self.sync_telemetry();
    }

    pub fn clear_memory(&mut self) {
        self.engine.memory.clear();
        for p in self.clean_prototypes.iter_mut() {
            *p = HyperVec::zero();
        }
        self.corruption_ratio = 0.0;
        self.sync_telemetry();
    }

    fn apply_corruption_snapshot(&mut self, ratio: f32) {
        for i in 0..CLASSES {
            if let Some(slot) = self.engine.memory.slot_mut(i)
                && slot.active
            {
                let mut hv = self.clean_prototypes[i];
                if ratio > 0.0 {
                    hv.corrupt_bits(
                        ratio,
                        0xC4A0_5000_u64.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9)),
                    );
                }
                slot.planes[3] = hv;
            }
        }
    }

    fn decay_visual_flashes(&mut self) {
        for f in self.spike_flash.iter_mut() {
            *f *= 0.84;
        }
    }

    fn next_rng(&mut self) -> u64 {
        self.iot_rng = self.iot_rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.iot_rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Synchronize all zero-copy linear-memory telemetry buffers.
    pub fn sync_telemetry(&mut self) {
        for i in 0..NEURONS {
            let v_norm = (self.engine.liquid.neurons[i].v / self.engine.liquid.neurons[i].theta)
                .clamp(0.0, 1.0);
            self.potentials[i] = v_norm.max(self.spike_flash[i]);
        }

        let ec = self.engine.liquid.edge_count.min(EDGES);
        for i in 0..ec {
            self.edge_weights[i] = self.engine.liquid.synapses[i].weight;
        }

        for (i, &w) in self.engine.current_hv.words.iter().enumerate() {
            self.hv_words_u32[i * 2] = w as u32;
            self.hv_words_u32[i * 2 + 1] = (w >> 32) as u32;
        }

        self.last_match = self
            .engine
            .query_current_with_distances(&mut *self.class_distances);

        for i in 0..CLASSES {
            self.class_active[i] = match self.engine.memory.slot(i) {
                Some(s) if s.active => 1,
                _ => 0,
            };
        }
    }
}
