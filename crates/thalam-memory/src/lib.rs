#![no_std]

//! `thalam-memory`: Pure-Rust `#![no_std]` SIMD associative memory with $5\sigma$ OOD novelty
//! detection, 1-shot online learning, route-scoped efference conditioning, and zero-allocation
//! binary prototype persistence (`THLM`).
//!
//! - **Default (`no_std`, Option C):** 4-bit bit-sliced saturating counters (`[HyperVec; 4]` per
//!   class slot). `planes[3]` (MSB, value `>= 8`) **is** the live binarized `HyperVec`, eliminating
//!   any separate `cached_hv` or `binarize()` pass.
//! - **Optional (`feature = "alloc"`, Option B):** `ExactAssociativeMemory` backed by heap-boxed
//!   `[i16; 10_240]` `LeakyBundler` slots for exact high-sample offline workloads ($N \le 32\text{k}$),
//!   and [`MihAssociativeIndex`] (8-band MIH + [`Sketch128`]) for large class counts.
//!
//! ```
//! use thalam_hv::HyperVec;
//! use thalam_memory::{AssociativeMemory, DEFAULT_OOD_THRESHOLD};
//!
//! let mut mem = Box::new(AssociativeMemory::<8>::new(DEFAULT_OOD_THRESHOLD));
//! let proto = HyperVec::from_seed_const(7);
//! mem.learn(3, &proto, 2);
//! let m = mem.query(&proto);
//! assert_eq!(m.class_id, 3);
//! assert!(!m.is_unknown);
//! ```

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod mih;

pub use mih::Sketch128;
#[cfg(feature = "alloc")]
pub use mih::{MihAssociativeIndex, MihPrototype};

use thalam_hv::{DIM, HyperVec, WORDS};

/// Default $6\sigma$ OOD threshold (`0.470` vs. `0.500` random orthogonality, `σ ≈ 0.00494`).
pub const DEFAULT_OOD_THRESHOLD: f32 = 0.470;
/// Bitmask matching all 64 efference routes (`0..64`).
pub const ALL_ROUTES_MASK: u64 = u64::MAX;

/// Binary wire header size in bytes for `save_prototypes` / `load_prototypes`.
pub const CODEC_HEADER_BYTES: usize = 16;
/// Binary wire record size in bytes per serialized active `BitSlicedSlot`
/// (`slot_idx: u16` + `class_id: u16` + `route_mask: u64` + `4 * 1280` plane bytes = `5,132` B).
pub const CODEC_SLOT_BYTES: usize = 12 + (4 * WORDS * 8);
const CODEC_MAGIC: [u8; 4] = *b"THLM";
const CODEC_VERSION: u8 = 2;

/// Errors returned by `#![no_std]` binary prototype serialization/deserialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryCodecError {
    BufferTooSmall { required: usize },
    InvalidHeader,
    UnsupportedVersion(u8),
    GeometryMismatch,
    TruncatedPayload,
    SlotOutOfRange { slot_idx: u16, max_classes: usize },
}

/// Result of an associative memory lookup.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QueryMatch {
    pub class_id: u16,
    pub distance: f32,    // [0.0..1.0], lower = closer
    pub is_unknown: bool, // True if distance >= ood_threshold
    pub surprise: f32,    // Neuromodulator M(t) >= 0.0 fed back to sLTC
}

/// 4-bit bit-sliced saturating prototype slot (`5,184` bytes total with `align(64)`).
///
/// Stores an unsigned counter `[0..=15]` across all 10,240 dimensions in parallel using 4
/// cache-aligned bitplanes (`planes[0]` = LSB .. `planes[3]` = MSB).
/// `planes[3]` (counter `>= 8`) IS the live binarized prototype `HyperVec`.
/// `route_mask` occupies existing 64B alignment padding (zero extra RAM).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BitSlicedSlot {
    /// 4 bitplanes: `planes[0]` (LSB) .. `planes[3]` (MSB = live `HyperVec`).
    pub planes: [HyperVec; 4],
    /// 64-bit efference route visibility mask (`ALL_ROUTES_MASK` = global across all routes).
    pub route_mask: u64,
    pub class_id: u16,
    pub active: bool,
}

impl BitSlicedSlot {
    /// Create a symmetrically initialized slot with zero bias (`tie == 1 -> 8`, `tie == 0 -> 7`).
    pub fn new_inactive(class_id: u16, seed: u64) -> Self {
        let mut slot = Self {
            planes: [HyperVec::zero(); 4],
            route_mask: ALL_ROUTES_MASK,
            class_id,
            active: false,
        };
        slot.reset(class_id, seed);
        slot
    }

    /// Symmetric zero-bias reset: `tie == 1` -> `8 (1000)`, `tie == 0` -> `7 (0111)`.
    pub fn reset(&mut self, class_id: u16, seed: u64) {
        let tie = HyperVec::from_seed(seed);
        let inv = tie.invert();
        self.class_id = class_id;
        self.route_mask = ALL_ROUTES_MASK;
        self.active = false;
        self.planes = [inv, inv, inv, tie];
    }

    /// Live binarized prototype (`planes[3]`, zero re-binarization cost).
    #[inline]
    pub fn prototype(&self) -> &HyperVec {
        &self.planes[3]
    }

    /// 64-way parallel saturating `+1` (bit=1) / `-1` (bit=0) across all 10,240 dimensions.
    ///
    /// Runs in ~140–250 ns (pure bitwise ops, auto-vectorizes cleanly to NEON/AVX2/WASM128).
    pub fn bundle_unit(&mut self, sample: &HyperVec) {
        self.active = true;
        for w in 0..WORDS {
            let x = sample.words[w];
            let (b0, b1, b2, b3) = (
                self.planes[0].words[w],
                self.planes[1].words[w],
                self.planes[2].words[w],
                self.planes[3].words[w],
            );

            // Disjoint increment (unless 1111) and decrement (unless 0000) masks
            let do_inc = x & !(b3 & b2 & b1 & b0);
            let do_dec = (!x) & (b3 | b2 | b1 | b0);

            // Ripple carries (inc) and borrows (dec)
            let c1 = b0 & do_inc;
            let c2 = b1 & c1;
            let c3 = b2 & c2;

            let d1 = (!b0) & do_dec;
            let d2 = (!b1) & d1;
            let d3 = (!b2) & d2;

            self.planes[0].words[w] = b0 ^ (do_inc | do_dec);
            self.planes[1].words[w] = b1 ^ (c1 | d1);
            self.planes[2].words[w] = b2 ^ (c2 | d2);
            self.planes[3].words[w] = b3 ^ (c3 | d3);
        }
    }

    /// Apply `weight` unit bundles (for small integer weights such as `1..=5`).
    #[inline]
    pub fn bundle_weighted(&mut self, sample: &HyperVec, weight: u8) {
        for _ in 0..weight {
            self.bundle_unit(sample);
        }
    }

    /// Corrupt the live prototype bitplane (`planes[3]`) for chaos testing.
    pub fn corrupt_prototype(&mut self, flip_ratio: f32, seed: u64) {
        self.planes[3].corrupt_bits(flip_ratio, seed);
    }

    /// Corrupt all 4 bitplanes to simulate physical DRAM bit-flips across the entire slot.
    pub fn corrupt_all_planes(&mut self, flip_ratio: f32, seed: u64) {
        for (p_idx, plane) in self.planes.iter_mut().enumerate() {
            plane.corrupt_bits(
                flip_ratio,
                seed ^ ((p_idx as u64).wrapping_mul(0x9E37_79B9)),
            );
        }
    }
}

/// Fixed-capacity `#![no_std]` associative memory backed by 4-bit bit-sliced slots.
///
/// Exact static size is `MAX_CLASSES * 5,184 B` (e.g. `32` ≈ `162 KiB`, `64` ≈ `324 KiB`).
/// For large class counts (`> 64`) on `alloc` targets, prefer [`MihAssociativeIndex`] or
/// `ExactAssociativeMemory` (heap-allocated). On stack-constrained hosts, wrap `new()` in
/// `Box::new(...)` or place it in `static` storage.
pub struct AssociativeMemory<const MAX_CLASSES: usize> {
    slots: [BitSlicedSlot; MAX_CLASSES],
    pub ood_threshold: f32,
}

impl<const MAX_CLASSES: usize> AssociativeMemory<MAX_CLASSES> {
    /// Create a new associative memory with the given normalized OOD Hamming threshold.
    pub fn new(ood_threshold: f32) -> Self {
        let slots =
            core::array::from_fn(|i| BitSlicedSlot::new_inactive(i as u16, 0xC0DE_0000 + i as u64));
        Self {
            slots,
            ood_threshold,
        }
    }

    /// 1-Shot / Online Incremental Learning across all routes (`ALL_ROUTES_MASK`).
    pub fn learn(&mut self, class_id: u16, sample: &HyperVec, weight: u8) {
        if MAX_CLASSES == 0 {
            return;
        }
        let idx = (class_id as usize) % MAX_CLASSES;
        let slot = &mut self.slots[idx];
        slot.class_id = class_id;
        slot.route_mask = ALL_ROUTES_MASK;
        slot.bundle_weighted(sample, weight.max(1));
    }

    /// Route-scoped 1-shot / incremental learning for efference-conditioned contexts (`0..64`).
    ///
    /// Reuses an existing active slot matching `(class_id, route_bit)`, or allocates an inactive
    /// slot (preferring `class_id % MAX_CLASSES` first so slot layout stays deterministic).
    pub fn learn_for_route(&mut self, class_id: u16, route_id: u8, sample: &HyperVec, weight: u8) {
        if MAX_CLASSES == 0 {
            return;
        }
        let route_bit = 1u64 << (route_id & 63);

        // 1. Existing active slot for this (class_id, route_id)
        if let Some(slot) = self
            .slots
            .iter_mut()
            .find(|s| s.active && s.class_id == class_id && (s.route_mask & route_bit) != 0)
        {
            slot.bundle_weighted(sample, weight.max(1));
            return;
        }

        // 2. Preferred home index if currently inactive
        let pref = (class_id as usize) % MAX_CLASSES;
        if !self.slots[pref].active {
            let slot = &mut self.slots[pref];
            slot.reset(class_id, 0xC0DE_0000 + pref as u64);
            slot.route_mask = route_bit;
            slot.bundle_weighted(sample, weight.max(1));
            return;
        }

        // 3. First available inactive slot
        if let Some((idx, slot)) = self.slots.iter_mut().enumerate().find(|(_, s)| !s.active) {
            slot.reset(class_id, 0xC0DE_0000 + idx as u64);
            slot.route_mask = route_bit;
            slot.bundle_weighted(sample, weight.max(1));
            return;
        }

        // 4. Pool full fallback: overwrite preferred slot
        let slot = &mut self.slots[pref];
        slot.reset(class_id, 0xC0DE_0000 + pref as u64);
        slot.route_mask = route_bit;
        slot.bundle_weighted(sample, weight.max(1));
    }

    /// Extend the visibility mask of all active prototypes matching `class_id` with `extra_routes_mask`.
    pub fn mirror_class_to_routes(&mut self, class_id: u16, extra_routes_mask: u64) -> usize {
        let mut updated = 0usize;
        for slot in &mut self.slots {
            if slot.active && slot.class_id == class_id {
                slot.route_mask |= extra_routes_mask;
                updated += 1;
            }
        }
        updated
    }

    /// Reset all slots belonging to `class_id` back to their neutral zero-bias state.
    pub fn forget(&mut self, class_id: u16) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.active && slot.class_id == class_id {
                slot.reset(i as u16, 0xC0DE_0000 + i as u64);
            }
        }
    }

    /// Reset all class slots.
    pub fn clear(&mut self) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            slot.reset(i as u16, 0xC0DE_0000 + i as u64);
        }
    }

    /// Number of currently learned active prototype slots.
    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.active).count()
    }

    /// Inspect a slot by index.
    #[inline]
    pub fn slot(&self, idx: usize) -> Option<&BitSlicedSlot> {
        self.slots.get(idx)
    }

    /// Mutably inspect a slot by index.
    #[inline]
    pub fn slot_mut(&mut self, idx: usize) -> Option<&mut BitSlicedSlot> {
        self.slots.get_mut(idx)
    }

    /// Microsecond SIMD Hamming lookup across all active prototypes.
    pub fn query(&self, probe: &HyperVec) -> QueryMatch {
        self.query_filtered(probe, ALL_ROUTES_MASK)
    }

    /// Route-conditioned SIMD Hamming lookup for `route_id` (`0..64`).
    ///
    /// Falls back to route `0` if no prototype has been registered for `route_id`.
    pub fn query_for_route(&self, probe: &HyperVec, route_id: u8) -> QueryMatch {
        let route_bit = 1u64 << (route_id & 63);
        let has_route = self
            .slots
            .iter()
            .any(|s| s.active && (s.route_mask & route_bit) != 0);
        let mask = if has_route { route_bit } else { 1u64 };
        self.query_filtered(probe, mask)
    }

    fn query_filtered(&self, probe: &HyperVec, route_mask: u64) -> QueryMatch {
        let mut best_id = 0u16;
        let mut best_dist = 1.0f32;
        let mut any = false;

        for slot in &self.slots {
            if !slot.active || (slot.route_mask & route_mask) == 0 {
                continue;
            }
            any = true;
            let d = probe.distance(slot.prototype());
            if d < best_dist {
                best_dist = d;
                best_id = slot.class_id;
            }
        }

        if !any {
            return QueryMatch {
                class_id: 0,
                distance: 0.5,
                is_unknown: true,
                surprise: 1.0,
            };
        }

        let is_unknown = best_dist >= self.ood_threshold;
        // Map [0.15..0.50] smoothly to surprise [0.0..1.0]
        let surprise = ((best_dist - 0.15) / 0.35).clamp(0.0, 1.0);

        QueryMatch {
            class_id: best_id,
            distance: best_dist,
            is_unknown,
            surprise,
        }
    }

    /// Query and also write every slot's normalized distance into `out_distances` (`1.0` if
    /// inactive) for zero-copy UI gauges.
    pub fn query_with_distances(&self, probe: &HyperVec, out_distances: &mut [f32]) -> QueryMatch {
        let mut best_id = 0u16;
        let mut best_dist = 1.0f32;
        let mut any = false;

        for (i, slot) in self.slots.iter().enumerate() {
            let d = if slot.active {
                any = true;
                let dist = probe.distance(slot.prototype());
                if dist < best_dist {
                    best_dist = dist;
                    best_id = slot.class_id;
                }
                dist
            } else {
                1.0
            };
            if let Some(cell) = out_distances.get_mut(i) {
                *cell = d;
            }
        }

        if !any {
            return QueryMatch {
                class_id: 0,
                distance: 0.5,
                is_unknown: true,
                surprise: 1.0,
            };
        }

        let is_unknown = best_dist >= self.ood_threshold;
        let surprise = ((best_dist - 0.15) / 0.35).clamp(0.0, 1.0);

        QueryMatch {
            class_id: best_id,
            distance: best_dist,
            is_unknown,
            surprise,
        }
    }

    /// Exact byte length required to serialize all currently active slots (`THLM` v2).
    #[inline]
    pub fn encoded_size(&self) -> usize {
        CODEC_HEADER_BYTES + self.active_count() * CODEC_SLOT_BYTES
    }

    /// Worst-case byte buffer size when all `MAX_CLASSES` slots are active.
    #[inline]
    pub const fn max_encoded_size() -> usize {
        CODEC_HEADER_BYTES + MAX_CLASSES * CODEC_SLOT_BYTES
    }

    /// Serialize active prototype slots into `out` in little-endian `THLM` v2 wire format.
    ///
    /// Zero heap allocation; returns total bytes written.
    pub fn save_prototypes(&self, out: &mut [u8]) -> Result<usize, MemoryCodecError> {
        let active = self.active_count();
        let required = CODEC_HEADER_BYTES + active * CODEC_SLOT_BYTES;
        if out.len() < required {
            return Err(MemoryCodecError::BufferTooSmall { required });
        }

        out[0..4].copy_from_slice(&CODEC_MAGIC);
        out[4] = CODEC_VERSION;
        out[5] = 4; // 4 bitplanes
        out[6..8].copy_from_slice(&(DIM as u16).to_le_bytes());
        out[8..12].copy_from_slice(&self.ood_threshold.to_bits().to_le_bytes());
        out[12..14].copy_from_slice(&(active as u16).to_le_bytes());
        out[14..16].copy_from_slice(&(MAX_CLASSES as u16).to_le_bytes());

        let mut cursor = CODEC_HEADER_BYTES;
        for (idx, slot) in self.slots.iter().enumerate() {
            if !slot.active {
                continue;
            }
            out[cursor..cursor + 2].copy_from_slice(&(idx as u16).to_le_bytes());
            out[cursor + 2..cursor + 4].copy_from_slice(&slot.class_id.to_le_bytes());
            out[cursor + 4..cursor + 12].copy_from_slice(&slot.route_mask.to_le_bytes());
            cursor += 12;

            for plane in &slot.planes {
                for &word in &plane.words {
                    out[cursor..cursor + 8].copy_from_slice(&word.to_le_bytes());
                    cursor += 8;
                }
            }
        }

        Ok(cursor)
    }

    /// Deserialize a `THLM` v2 prototype bank snapshot from `src`, validating the entire payload
    /// before mutating memory (fail-closed). Returns number of active slots loaded.
    pub fn load_prototypes(&mut self, src: &[u8]) -> Result<usize, MemoryCodecError> {
        if src.len() < CODEC_HEADER_BYTES || src[0..4] != CODEC_MAGIC {
            return Err(MemoryCodecError::InvalidHeader);
        }
        let version = src[4];
        if version != CODEC_VERSION {
            return Err(MemoryCodecError::UnsupportedVersion(version));
        }
        let planes = src[5];
        let dim_bits = u16::from_le_bytes([src[6], src[7]]) as usize;
        if planes != 4 || dim_bits != DIM {
            return Err(MemoryCodecError::GeometryMismatch);
        }

        let ood_bits = u32::from_le_bytes([src[8], src[9], src[10], src[11]]);
        let ood_threshold = f32::from_bits(ood_bits);
        if !ood_threshold.is_finite() || !(0.0..=1.0).contains(&ood_threshold) {
            return Err(MemoryCodecError::InvalidHeader);
        }

        let active_count = u16::from_le_bytes([src[12], src[13]]) as usize;
        let expected_len = CODEC_HEADER_BYTES
            .checked_add(active_count.saturating_mul(CODEC_SLOT_BYTES))
            .ok_or(MemoryCodecError::TruncatedPayload)?;
        if src.len() < expected_len {
            return Err(MemoryCodecError::TruncatedPayload);
        }

        // Pre-validate all slot indices before mutating `self`
        for rec in 0..active_count {
            let base = CODEC_HEADER_BYTES + rec * CODEC_SLOT_BYTES;
            let slot_idx = u16::from_le_bytes([src[base], src[base + 1]]);
            if (slot_idx as usize) >= MAX_CLASSES {
                return Err(MemoryCodecError::SlotOutOfRange {
                    slot_idx,
                    max_classes: MAX_CLASSES,
                });
            }
        }

        // Validation passed: reset and populate slots
        self.clear();
        self.ood_threshold = ood_threshold;

        let mut cursor = CODEC_HEADER_BYTES;
        for _ in 0..active_count {
            let slot_idx = u16::from_le_bytes([src[cursor], src[cursor + 1]]) as usize;
            let class_id = u16::from_le_bytes([src[cursor + 2], src[cursor + 3]]);
            let route_mask = u64::from_le_bytes([
                src[cursor + 4],
                src[cursor + 5],
                src[cursor + 6],
                src[cursor + 7],
                src[cursor + 8],
                src[cursor + 9],
                src[cursor + 10],
                src[cursor + 11],
            ]);
            cursor += 12;

            let slot = &mut self.slots[slot_idx];
            slot.class_id = class_id;
            slot.route_mask = route_mask;
            slot.active = true;
            for plane in &mut slot.planes {
                for word in &mut plane.words {
                    *word = u64::from_le_bytes([
                        src[cursor],
                        src[cursor + 1],
                        src[cursor + 2],
                        src[cursor + 3],
                        src[cursor + 4],
                        src[cursor + 5],
                        src[cursor + 6],
                        src[cursor + 7],
                    ]);
                    cursor += 8;
                }
            }
        }

        Ok(active_count)
    }

    /// Inject bit-flip corruption into every active prototype (`planes[3]`) for chaos testing.
    pub fn corrupt_all_prototypes(&mut self, flip_ratio: f32, seed: u64) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.active {
                slot.corrupt_prototype(
                    flip_ratio,
                    seed.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
                );
            }
        }
    }
}

/// Optional exact `i16`-accumulator associative memory (Option B) for high-sample ($N \le 32\text{k}$)
/// offline workloads where heap allocation is available.
#[cfg(feature = "alloc")]
pub mod exact {
    use super::QueryMatch;
    use alloc::boxed::Box;
    use alloc::vec::Vec;
    use thalam_hv::{HyperVec, LeakyBundler};

    pub struct ExactSlot {
        pub class_id: u16,
        pub accumulator: LeakyBundler,
        pub cached_hv: HyperVec,
        pub active: bool,
    }

    pub struct ExactAssociativeMemory {
        slots: Vec<Box<ExactSlot>>,
        pub ood_threshold: f32,
    }

    impl ExactAssociativeMemory {
        pub fn new(max_classes: usize, ood_threshold: f32) -> Self {
            let mut slots = Vec::with_capacity(max_classes);
            for i in 0..max_classes {
                slots.push(Box::new(ExactSlot {
                    class_id: i as u16,
                    accumulator: LeakyBundler::new(0xC0DE_0000 + i as u64),
                    cached_hv: HyperVec::zero(),
                    active: false,
                }));
            }
            Self {
                slots,
                ood_threshold,
            }
        }

        pub fn learn(&mut self, class_id: u16, sample: &HyperVec, weight: i16) {
            if self.slots.is_empty() {
                return;
            }
            let idx = (class_id as usize) % self.slots.len();
            let slot = &mut self.slots[idx];
            slot.class_id = class_id;
            slot.accumulator.bundle(sample, weight);
            slot.cached_hv = slot.accumulator.binarize();
            slot.active = true;
        }

        pub fn query(&self, probe: &HyperVec) -> QueryMatch {
            let mut best_id = 0u16;
            let mut best_dist = 1.0f32;
            let mut any = false;

            for slot in &self.slots {
                if !slot.active {
                    continue;
                }
                any = true;
                let d = probe.distance(&slot.cached_hv);
                if d < best_dist {
                    best_dist = d;
                    best_id = slot.class_id;
                }
            }

            if !any {
                return QueryMatch {
                    class_id: 0,
                    distance: 0.5,
                    is_unknown: true,
                    surprise: 1.0,
                };
            }

            let is_unknown = best_dist >= self.ood_threshold;
            let surprise = ((best_dist - 0.15) / 0.35).clamp(0.0, 1.0);
            QueryMatch {
                class_id: best_id,
                distance: best_dist,
                is_unknown,
                surprise,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_size_unchanged_with_route_mask() {
        assert_eq!(core::mem::size_of::<BitSlicedSlot>(), 5_184);
    }

    #[test]
    fn bit_sliced_slot_matches_scalar_saturating_counters_exactly() {
        let mut slot = BitSlicedSlot::new_inactive(0, 0x1234);
        let tie = HyperVec::from_seed(0x1234);
        let mut scalar = [0u8; DIM];
        for (i, lane) in scalar.iter_mut().enumerate() {
            let tie_bit = (tie.words[i / 64] >> (i % 64)) & 1;
            *lane = if tie_bit == 1 { 8 } else { 7 };
        }

        for s in 0..25u64 {
            let sample = HyperVec::from_seed(10_000 + s);
            slot.bundle_unit(&sample);
            for (i, lane) in scalar.iter_mut().enumerate() {
                let bit = (sample.words[i / 64] >> (i % 64)) & 1;
                if bit == 1 {
                    *lane = (*lane).saturating_add(1).min(15);
                } else {
                    *lane = (*lane).saturating_sub(1);
                }
            }
        }

        for (i, &expected) in scalar.iter().enumerate() {
            let w = i / 64;
            let b = i % 64;
            let b0 = ((slot.planes[0].words[w] >> b) & 1) as u8;
            let b1 = ((slot.planes[1].words[w] >> b) & 1) as u8;
            let b2 = ((slot.planes[2].words[w] >> b) & 1) as u8;
            let b3 = ((slot.planes[3].words[w] >> b) & 1) as u8;
            let got = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
            assert_eq!(got, expected, "mismatch at dim {i}");
        }
    }

    #[test]
    fn one_shot_learning_ood_and_30pct_corruption_recall() {
        let mut mem = AssociativeMemory::<16>::new(DEFAULT_OOD_THRESHOLD);
        let patterns: [HyperVec; 4] = core::array::from_fn(|i| HyperVec::from_seed(500 + i as u64));

        for (i, p) in patterns.iter().enumerate() {
            mem.learn(i as u16, p, 2);
        }

        let ood = HyperVec::from_seed(999_999);
        let ood_match = mem.query(&ood);
        assert!(
            ood_match.is_unknown,
            "expected OOD flag, got d={}",
            ood_match.distance
        );

        mem.corrupt_all_prototypes(0.30, 0xCAFE_BABE);
        for (i, p) in patterns.iter().enumerate() {
            let m = mem.query(p);
            assert_eq!(m.class_id, i as u16);
            assert!(
                !m.is_unknown,
                "class {i} should still match under 30% corruption, got d={}",
                m.distance
            );
        }
    }

    #[test]
    fn save_and_load_prototypes_roundtrip_and_validation() {
        let mut src = AssociativeMemory::<8>::new(0.42);
        let hv_a = HyperVec::from_seed(101);
        let hv_b = HyperVec::from_seed(202);
        src.learn_for_route(0, 0, &hv_a, 3);
        src.mirror_class_to_routes(0, (1 << 1) | (1 << 4));
        src.learn_for_route(0, 2, &hv_b, 2);

        let mut buf = [0u8; AssociativeMemory::<8>::max_encoded_size()];
        let written = src.save_prototypes(&mut buf);
        assert_eq!(written, Ok(CODEC_HEADER_BYTES + 2 * CODEC_SLOT_BYTES));
        let len = written.unwrap_or(0);

        let mut dst = AssociativeMemory::<8>::new(DEFAULT_OOD_THRESHOLD);
        let loaded = dst.load_prototypes(&buf[..len]);
        assert_eq!(loaded, Ok(2));
        assert!((dst.ood_threshold - 0.42).abs() < 1e-6);

        // Route 0 & mirrored route 4 match hv_a; route 2 matches hv_b without collision
        assert!(dst.query_for_route(&hv_a, 0).distance < 1e-6);
        assert!(dst.query_for_route(&hv_a, 4).distance < 1e-6);
        assert!(dst.query_for_route(&hv_b, 2).distance < 1e-6);
        assert!(dst.query_for_route(&hv_b, 0).is_unknown);

        // Corrupted magic fails closed without wiping existing dst prototypes
        let mut bad = buf;
        bad[0] = b'X';
        assert_eq!(
            dst.load_prototypes(&bad[..len]),
            Err(MemoryCodecError::InvalidHeader)
        );
        assert_eq!(dst.active_count(), 2);
    }
}
