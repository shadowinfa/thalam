#![no_std]

//! `thalam-memory`: Pure-Rust `#![no_std]` SIMD associative memory with $5\sigma$ OOD novelty
//! detection and 1-shot online learning.
//!
//! - **Default (`no_std`, Option C):** 4-bit bit-sliced saturating counters (`[HyperVec; 4]` per
//!   class slot). `planes[3]` (MSB, value `>= 8`) **is** the live binarized `HyperVec`, eliminating
//!   any separate `cached_hv` or `binarize()` pass.
//! - **Optional (`feature = "alloc"`, Option B):** `ExactAssociativeMemory` backed by heap-boxed
//!   `[i16; 10_240]` `LeakyBundler` slots for exact high-sample offline workloads ($N \le 32\text{k}$).

#[cfg(feature = "alloc")]
extern crate alloc;

use thalam_hv::{HyperVec, WORDS};

/// Default $6\sigma$ OOD threshold (`0.470` vs. `0.500` random orthogonality, `σ ≈ 0.00494`).
pub const DEFAULT_OOD_THRESHOLD: f32 = 0.470;

/// Result of an associative memory lookup.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QueryMatch {
    pub class_id: u16,
    pub distance: f32,    // [0.0..1.0], lower = closer
    pub is_unknown: bool, // True if distance >= ood_threshold
    pub surprise: f32,    // Neuromodulator M(t) in [0.0..1.0] fed back to sLTC
}

/// 4-bit bit-sliced saturating prototype slot (`5,120` bytes + metadata).
///
/// Stores an unsigned counter `[0..=15]` across all 10,240 dimensions in parallel using 4
/// cache-aligned bitplanes (`planes[0]` = LSB .. `planes[3]` = MSB).
/// `planes[3]` (counter `>= 8`) IS the live binarized prototype `HyperVec`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BitSlicedSlot {
    /// 4 bitplanes: `planes[0]` (LSB) .. `planes[3]` (MSB = live `HyperVec`).
    pub planes: [HyperVec; 4],
    pub class_id: u16,
    pub active: bool,
}

impl BitSlicedSlot {
    /// Create a symmetrically initialized slot with zero bias (`tie == 1 -> 8`, `tie == 0 -> 7`).
    pub fn new_inactive(class_id: u16, seed: u64) -> Self {
        let mut slot = Self {
            planes: [HyperVec::zero(); 4],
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
    /// Runs in ~150–250 ns (pure bitwise ops, auto-vectorizes cleanly to NEON/AVX2/WASM128).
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
/// - `MAX_CLASSES = 32` -> ~164 KB
/// - `MAX_CLASSES = 64` -> ~328 KB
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

    /// 1-Shot / Online Incremental Learning (`< 1 µs`, zero backpropagation, zero `binarize()`).
    pub fn learn(&mut self, class_id: u16, sample: &HyperVec, weight: u8) {
        if MAX_CLASSES == 0 {
            return;
        }
        let idx = (class_id as usize) % MAX_CLASSES;
        let slot = &mut self.slots[idx];
        slot.class_id = class_id;
        slot.bundle_weighted(sample, weight.max(1));
    }

    /// Reset a single class slot back to its neutral zero-bias state.
    pub fn forget(&mut self, class_id: u16) {
        if MAX_CLASSES == 0 {
            return;
        }
        let idx = (class_id as usize) % MAX_CLASSES;
        self.slots[idx].reset(class_id, 0xC0DE_0000 + idx as u64);
    }

    /// Reset all class slots.
    pub fn clear(&mut self) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            slot.reset(i as u16, 0xC0DE_0000 + i as u64);
        }
    }

    /// Number of currently learned active classes.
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

    /// Microsecond SIMD Hamming lookup + continuous surprise score for 3-factor STDP.
    pub fn query(&self, probe: &HyperVec) -> QueryMatch {
        let mut best_id = 0u16;
        let mut best_dist = 1.0f32;
        let mut any = false;

        for slot in &self.slots {
            if !slot.active {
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
    use thalam_hv::DIM;

    #[test]
    fn bit_sliced_slot_matches_scalar_saturating_counters_exactly() {
        let mut slot = BitSlicedSlot::new_inactive(0, 0x1234);
        let tie = HyperVec::from_seed(0x1234);
        let mut scalar = [0u8; DIM];
        for (i, lane) in scalar.iter_mut().enumerate() {
            let tie_bit = (tie.words[i / 64] >> (i % 64)) & 1;
            *lane = if tie_bit == 1 { 8 } else { 7 };
        }

        // Feed 25 samples (enough to saturate both 0 and 15 on many bits)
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

        // Verify all 4 bitplanes match scalar counters bit-for-bit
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

        // Unseen random vector must trigger 5-sigma OOD flag
        let ood = HyperVec::from_seed(999_999);
        let ood_match = mem.query(&ood);
        assert!(
            ood_match.is_unknown,
            "expected OOD flag, got d={}",
            ood_match.distance
        );

        // Corrupt 30% of all prototype bits in RAM and verify 100% recall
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
}
