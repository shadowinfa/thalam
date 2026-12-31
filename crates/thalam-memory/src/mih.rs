//! 128-bit Hamming-preserving strided sketch (`#![no_std]`) and 8-band Multi-Index
//! Hashing (MIH) scaling index (`feature = "alloc"`) for large `thalam-memory` banks.
//!
//! - Pure `#![no_std]` [`Sketch128`] samples 128 evenly strided bits across all 10,240
//!   bits (`128 * 80 == 10_240` exact stride).
//! - [`MihAssociativeIndex`] splits the 128-bit sketch into 8×16-bit bands. By the
//!   pigeonhole principle, any match with `<= 7` differing bits across the 128-bit sketch
//!   is **guaranteed** to collide in at least one band; higher noise ratios are retrieved
//!   probabilistically, with a compact sketch sweep fallback for stores with `<= 2,048`
//!   active entries.

#[cfg(feature = "alloc")]
use alloc::collections::BTreeMap;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use thalam_hv::HyperVec;

#[cfg(feature = "alloc")]
use crate::QueryMatch;

/// 128-bit coarse sketch sampled evenly across all 10,240 bits of a `HyperVec`.
#[repr(C, align(16))]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Sketch128(pub [u64; 2]);

impl Sketch128 {
    pub const ZERO: Self = Self([0, 0]);

    /// Extract 128 evenly strided bits (`bit = i * 80`, exact across `10_240` bits).
    #[inline]
    pub fn from_hypervec(hv: &HyperVec) -> Self {
        let mut lo = 0u64;
        let mut hi = 0u64;
        let mut i = 0usize;
        while i < 64 {
            let bit_lo = i * 80;
            let w_lo = bit_lo / 64;
            let s_lo = bit_lo & 63;
            if let Some(&word) = hv.words.get(w_lo) {
                lo |= ((word >> s_lo) & 1) << i;
            }

            let bit_hi = (i + 64) * 80;
            let w_hi = bit_hi / 64;
            let s_hi = bit_hi & 63;
            if let Some(&word) = hv.words.get(w_hi) {
                hi |= ((word >> s_hi) & 1) << i;
            }
            i += 1;
        }
        Self([lo, hi])
    }

    /// Hamming distance in bits (`0..=128`).
    #[inline(always)]
    pub fn hamming(&self, other: &Self) -> u32 {
        (self.0[0] ^ other.0[0]).count_ones() + (self.0[1] ^ other.0[1]).count_ones()
    }

    /// Split the 128-bit sketch into 8 little-endian 16-bit Multi-Index Hashing bands.
    #[inline]
    pub fn bands(&self) -> [u16; 8] {
        [
            self.0[0] as u16,
            (self.0[0] >> 16) as u16,
            (self.0[0] >> 32) as u16,
            (self.0[0] >> 48) as u16,
            self.0[1] as u16,
            (self.0[1] >> 16) as u16,
            (self.0[1] >> 32) as u16,
            (self.0[1] >> 48) as u16,
        ]
    }
}

/// Entry stored inside [`MihAssociativeIndex`].
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct MihPrototype {
    pub class_id: u16,
    pub route_mask: u64,
    pub sketch: Sketch128,
    pub hv: HyperVec,
    pub active: bool,
}

/// Sub-linear 8-band MIH + 128-bit sketch scaling index (`#![no_std]` + `alloc`).
///
/// Recommended over stack-allocated [`crate::AssociativeMemory`] when storing more than
/// `64` learned classes.
#[cfg(feature = "alloc")]
pub struct MihAssociativeIndex {
    entries: Vec<MihPrototype>,
    bands: [BTreeMap<u16, Vec<u32>>; 8],
    active_count: usize,
    pub ood_threshold: f32,
}

#[cfg(feature = "alloc")]
impl MihAssociativeIndex {
    pub fn new(ood_threshold: f32) -> Self {
        Self {
            entries: Vec::new(),
            bands: core::array::from_fn(|_| BTreeMap::new()),
            active_count: 0,
            ood_threshold,
        }
    }

    /// Total stored slots (including tombstoned entries removed via [`Self::remove_class`]).
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Number of live active prototypes matching queries.
    #[inline]
    pub fn active_len(&self) -> usize {
        self.active_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active_count == 0
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        for b in &mut self.bands {
            b.clear();
        }
        self.active_count = 0;
    }

    /// Insert a prototype into the 8-band MIH index and return its entry index.
    ///
    /// Returns `usize::MAX` if the index has reached the `u32::MAX` posting-ID ceiling.
    pub fn insert(&mut self, class_id: u16, route_mask: u64, hv: HyperVec) -> usize {
        let idx = self.entries.len();
        let Ok(idx_u32) = u32::try_from(idx) else {
            return usize::MAX;
        };
        let sketch = Sketch128::from_hypervec(&hv);
        for (b_idx, &key) in sketch.bands().iter().enumerate() {
            if let Some(map) = self.bands.get_mut(b_idx) {
                map.entry(key).or_default().push(idx_u32);
            }
        }
        self.entries.push(MihPrototype {
            class_id,
            route_mask,
            sketch,
            hv,
            active: true,
        });
        self.active_count = self.active_count.saturating_add(1);
        idx
    }

    /// Tombstone all active prototypes belonging to `class_id`, returning how many were removed.
    pub fn remove_class(&mut self, class_id: u16) -> usize {
        let mut removed = 0usize;
        for entry in &mut self.entries {
            if entry.active && entry.class_id == class_id {
                entry.active = false;
                removed += 1;
            }
        }
        self.active_count = self.active_count.saturating_sub(removed);
        removed
    }

    /// Coarse-to-fine MIH + `Sketch128` lookup followed by exact 10,240-bit Hamming check.
    ///
    /// Uses a flat sorted/deduplicated `Vec<u32>` candidate buffer (no per-node tree
    /// allocations). Falls back to a compact sketch sweep when no MIH band collides and
    /// `active_len() <= 2_048`.
    pub fn query(&self, probe: &HyperVec, route_mask: u64, sketch_max_dist: u32) -> QueryMatch {
        if self.active_count == 0 {
            return QueryMatch {
                class_id: 0,
                distance: 0.5,
                is_unknown: true,
                surprise: 1.0,
            };
        }

        let q_sketch = Sketch128::from_hypervec(probe);
        let mut candidates: Vec<u32> = Vec::new();
        for (b_idx, &key) in q_sketch.bands().iter().enumerate() {
            if let Some(postings) = self.bands.get(b_idx).and_then(|m| m.get(&key)) {
                candidates.extend_from_slice(postings);
            }
        }
        candidates.sort_unstable();
        candidates.dedup();

        let mut best_id = 0u16;
        let mut best_dist = 1.0f32;
        let mut found = false;

        for id in candidates {
            if let Some(entry) = self.entries.get(id as usize)
                && entry.active
                && (entry.route_mask & route_mask) != 0
                && q_sketch.hamming(&entry.sketch) <= sketch_max_dist
            {
                let d = probe.distance(&entry.hv);
                if d < best_dist {
                    best_dist = d;
                    best_id = entry.class_id;
                    found = true;
                }
            }
        }

        // Fallback compact sketch sweep for small stores under high noise (>15% flipped bits).
        if !found && self.active_count <= 2048 {
            for entry in &self.entries {
                if !entry.active || (entry.route_mask & route_mask) == 0 {
                    continue;
                }
                if q_sketch.hamming(&entry.sketch) <= sketch_max_dist {
                    let d = probe.distance(&entry.hv);
                    if d < best_dist {
                        best_dist = d;
                        best_id = entry.class_id;
                        found = true;
                    }
                }
            }
        }

        if !found {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sketch128_estimates_full_hamming_ratio() {
        let base = HyperVec::from_seed(12345);
        let mut perturbed = base;
        perturbed.corrupt_bits(0.25, 777);
        let full_ratio = base.distance(&perturbed);
        let sketch_ratio = Sketch128::from_hypervec(&base)
            .hamming(&Sketch128::from_hypervec(&perturbed)) as f32
            / 128.0;
        assert!(
            (full_ratio - sketch_ratio).abs() < 0.12,
            "sketch ratio {sketch_ratio} deviated from full {full_ratio}"
        );
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn mih_index_retrieves_exact_and_noisy_across_5000_prototypes() {
        let mut index = MihAssociativeIndex::new(0.42);
        let target_idx = 3141usize;
        let mut target_hv = HyperVec::zero();

        for i in 0..5000usize {
            let hv = HyperVec::from_seed(0x9000_0000 + i as u64);
            if i == target_idx {
                target_hv = hv;
            }
            index.insert((i % 65_000) as u16, u64::MAX, hv);
        }

        assert_eq!(index.active_len(), 5000);
        let exact = index.query(&target_hv, u64::MAX, 36);
        assert_eq!(exact.class_id, target_idx as u16);
        assert!(!exact.is_unknown);
        assert!(exact.distance < 1e-6);

        let mut noisy = target_hv;
        noisy.corrupt_bits(0.08, 0xCAFE_BABE);
        let m_noisy = index.query(&noisy, u64::MAX, 36);
        assert_eq!(m_noisy.class_id, target_idx as u16);
        assert!(!m_noisy.is_unknown);

        let unseen = HyperVec::from_seed(0xDEAD_BEEF_1234);
        let m_unseen = index.query(&unseen, u64::MAX, 24);
        assert!(m_unseen.is_unknown);

        // Removing the class must immediately prevent retrieval.
        assert_eq!(index.remove_class(target_idx as u16), 1);
        assert_eq!(index.active_len(), 4999);
        assert!(index.query(&target_hv, u64::MAX, 36).is_unknown);
    }
}
