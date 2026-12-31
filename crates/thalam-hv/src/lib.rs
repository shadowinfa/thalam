#![no_std]

//! `thalam-hv`: Pure-Rust `#![no_std]` 10,240-bit SIMD-accelerated Hyperdimensional Computing algebra.
//!
//! - `DIM = 10_240` bits = `160 × u64` = `1,280` bytes = **20 exact 64B CPU cache lines**.
//! - Exact multiple of WASM128/NEON (80 regs), AVX2 (40 regs), and AVX-512 (20 regs) with zero
//!   scalar remainder loops.
//!
//! ```
//! use thalam_hv::{BitSlicedBundler, HyperVec};
//!
//! let a = HyperVec::from_seed_const(1);
//! let b = HyperVec::from_seed_const(2);
//! let bound = a.bind(&b);
//! assert_eq!(bound.bind(&b), a);
//!
//! let mut bundler = BitSlicedBundler::new();
//! bundler.add_weighted(&a, 3);
//! bundler.add_weighted(&b, 1);
//! assert_eq!(bundler.finalize(), a);
//! ```

/// Hypervector dimensionality in bits (10,240 bits = 20 cache lines).
pub const DIM: usize = 10_240;
/// Number of 64-bit words per hypervector (`10_240 / 64 = 160`).
pub const WORDS: usize = DIM / 64;

/// 10,240-bit cache-line-aligned binary hypervector.
#[repr(C, align(64))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HyperVec {
    pub words: [u64; WORDS],
}

impl Default for HyperVec {
    #[inline]
    fn default() -> Self {
        Self::zero()
    }
}

impl HyperVec {
    /// All-zero hypervector.
    #[inline]
    pub const fn zero() -> Self {
        Self {
            words: [0u64; WORDS],
        }
    }

    /// Deterministic SplitMix64 orthogonal basis generator (no `std` RNG needed).
    pub fn from_seed(seed: u64) -> Self {
        Self::from_seed_const(seed)
    }

    /// `const`-compatible SplitMix64 orthogonal basis generator for compile-time FPE bases.
    #[must_use]
    pub const fn from_seed_const(mut seed: u64) -> Self {
        let mut words = [0u64; WORDS];
        let mut i = 0usize;
        while i < WORDS {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            words[i] = z ^ (z >> 31);
            i += 1;
        }
        Self { words }
    }

    /// `const`-compatible bitwise XOR binding (`self ⊗ other`) for compile-time FPE bases.
    #[inline]
    #[must_use]
    pub const fn bind_const(&self, other: &Self) -> Self {
        let mut out = [0u64; WORDS];
        let mut i = 0usize;
        while i < WORDS {
            out[i] = self.words[i] ^ other.words[i];
            i += 1;
        }
        Self { words: out }
    }

    /// Bitwise NOT across all 10,240 bits.
    #[inline]
    pub fn invert(&self) -> Self {
        let mut out = [0u64; WORDS];
        for (dst, &src) in out.iter_mut().zip(self.words.iter()) {
            *dst = !src;
        }
        Self { words: out }
    }

    /// Binding (`⊗`): Bitwise XOR.
    ///
    /// Uses explicit `v128_xor` on `wasm32 +simd128` and auto-vectorizes cleanly to
    /// NEON / AVX2 / AVX-512 on native targets.
    #[inline]
    pub fn bind(&self, other: &Self) -> Self {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            self.bind_wasm_simd128(other)
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let mut out = [0u64; WORDS];
            for (o, (&a, &b)) in out
                .iter_mut()
                .zip(self.words.iter().zip(other.words.iter()))
            {
                *o = a ^ b;
            }
            Self { words: out }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    fn bind_wasm_simd128(&self, other: &Self) -> Self {
        use core::arch::wasm32::{v128, v128_load, v128_store, v128_xor};
        let mut out = Self::zero();
        let a_ptr = self.words.as_ptr().cast::<v128>();
        let b_ptr = other.words.as_ptr().cast::<v128>();
        let o_ptr = out.words.as_mut_ptr().cast::<v128>();
        // SAFETY: `HyperVec` is 64-byte aligned and 1,280 bytes = 80 exact `v128` lanes.
        for i in 0..(WORDS / 2) {
            unsafe {
                let va = v128_load(a_ptr.add(i));
                let vb = v128_load(b_ptr.add(i));
                v128_store(o_ptr.add(i), v128_xor(va, vb));
            }
        }
        out
    }

    /// Cyclic bit permutation (`Π^shift`) across the full 10,240-bit ring.
    pub fn permute(&self, shift: isize) -> Self {
        let s = shift.rem_euclid(DIM as isize) as usize;
        if s == 0 {
            return *self;
        }
        let word_shift = s / 64;
        let bit_shift = s % 64;
        let mut out = [0u64; WORDS];

        if bit_shift == 0 {
            for (j, dst) in out.iter_mut().enumerate() {
                let src = (j + WORDS - word_shift) % WORDS;
                *dst = self.words[src];
            }
        } else {
            let inv = 64 - bit_shift;
            for (j, dst) in out.iter_mut().enumerate() {
                let src_hi = (j + WORDS - word_shift) % WORDS;
                let src_lo = (src_hi + WORDS - 1) % WORDS;
                *dst = (self.words[src_hi] << bit_shift) | (self.words[src_lo] >> inv);
            }
        }
        Self { words: out }
    }

    /// Exact Hamming distance in bits `[0..=10_240]`.
    #[inline]
    pub fn hamming_bits(&self, other: &Self) -> u32 {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            self.hamming_bits_wasm_simd128(other)
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let mut acc = 0u32;
            for i in 0..WORDS {
                acc += (self.words[i] ^ other.words[i]).count_ones();
            }
            acc
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    fn hamming_bits_wasm_simd128(&self, other: &Self) -> u32 {
        use core::arch::wasm32::{
            i8x16_popcnt, i16x8_add, i16x8_extadd_pairwise_i8x16, i32x4_add,
            i32x4_extadd_pairwise_i16x8, u32x4_extract_lane, u32x4_splat, v128, v128_load,
            v128_xor,
        };
        let a_ptr = self.words.as_ptr().cast::<v128>();
        let b_ptr = other.words.as_ptr().cast::<v128>();
        let mut total_u32 = u32x4_splat(0);

        // Process 80 v128 vectors in 5 groups of 16 so i16x8 accumulators never overflow
        // (max per byte = 8 <= 127, pairwise sum = 16, 16 iterations = 256 << 32767).
        for group in 0..5 {
            let mut sum_u16 = u32x4_splat(0);
            let base = group * 16;
            for k in 0..16 {
                // SAFETY: `base + k < 80`, and `HyperVec` is 64-byte aligned with 80 `v128` lanes.
                let (va, vb) = unsafe {
                    (
                        v128_load(a_ptr.add(base + k)),
                        v128_load(b_ptr.add(base + k)),
                    )
                };
                let pop = i8x16_popcnt(v128_xor(va, vb));
                let pair16 = i16x8_extadd_pairwise_i8x16(pop);
                sum_u16 = i16x8_add(sum_u16, pair16);
            }
            total_u32 = i32x4_add(total_u32, i32x4_extadd_pairwise_i16x8(sum_u16));
        }

        u32x4_extract_lane::<0>(total_u32)
            + u32x4_extract_lane::<1>(total_u32)
            + u32x4_extract_lane::<2>(total_u32)
            + u32x4_extract_lane::<3>(total_u32)
    }

    /// Normalized Hamming distance in `[0.0, 1.0]`.
    /// Random orthogonal vectors sit at `0.50` (`σ ≈ 0.00494`).
    #[inline]
    pub fn distance(&self, other: &Self) -> f32 {
        self.hamming_bits(other) as f32 / (DIM as f32)
    }

    /// Normalized Hamming similarity in `[0.0, 1.0]` (`1.0` = identical, `0.50` = orthogonal).
    #[inline]
    pub fn similarity(&self, other: &Self) -> f32 {
        (1.0 - self.distance(other)).clamp(0.0, 1.0)
    }

    /// Flip `count` contiguous bits starting at `start_bit` using word-level `u64` masks.
    ///
    /// Designed for continuous Fractional Power Encoding (FPE) in `#![no_std]` without LUTs.
    #[inline]
    pub fn flip_bit_range(&mut self, start_bit: usize, count: usize) {
        if count == 0 {
            return;
        }
        let end_bit = (start_bit + count).min(DIM);
        if start_bit >= end_bit {
            return;
        }
        let first_word = start_bit / 64;
        let last_word = (end_bit - 1) / 64;
        let first_off = start_bit % 64;
        let last_off = (end_bit - 1) % 64;

        if first_word == last_word {
            let hi_mask = if last_off == 63 {
                u64::MAX
            } else {
                (1u64 << (last_off + 1)) - 1
            };
            let lo_mask = u64::MAX << first_off;
            self.words[first_word] ^= hi_mask & lo_mask;
            return;
        }

        self.words[first_word] ^= u64::MAX << first_off;
        let mut w = first_word + 1;
        while w < last_word {
            self.words[w] ^= u64::MAX;
            w += 1;
        }
        let tail_mask = if last_off == 63 {
            u64::MAX
        } else {
            (1u64 << (last_off + 1)) - 1
        };
        self.words[last_word] ^= tail_mask;
    }

    /// Inject synthetic bit-flip noise for fault-tolerance chaos testing (`0.0..=1.0`).
    pub fn corrupt_bits(&mut self, flip_ratio: f32, mut seed: u64) {
        let clamped = flip_ratio.clamp(0.0, 1.0);
        if clamped <= 0.0 {
            return;
        }
        let threshold = if clamped >= 1.0 {
            u64::MAX
        } else {
            (clamped as f64 * (u64::MAX as f64)) as u64
        };
        for w in &mut self.words {
            let mut mask = 0u64;
            for bit in 0..64 {
                seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = seed;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                if z <= threshold {
                    mask |= 1u64 << bit;
                }
            }
            *w ^= mask;
        }
    }
}

/// Level-Encoded Continuous Scalar / Temporal Phase Basis.
///
/// Adjacent levels share high similarity while endpoints (`0` vs `LEVELS - 1`) flip
/// `DIM / 2` disjoint bits and become statistically orthogonal (`d ≈ 0.50`).
pub struct LevelBasis<const LEVELS: usize> {
    levels: [HyperVec; LEVELS],
}

impl<const LEVELS: usize> LevelBasis<LEVELS> {
    /// Construct a deterministic thermometer/level basis.
    ///
    /// Compile-time invariant: `LEVELS >= 1`.
    pub fn new(seed: u64) -> Self {
        const {
            assert!(LEVELS >= 1, "LevelBasis requires LEVELS >= 1");
        }
        let mut levels = [HyperVec::zero(); LEVELS];
        levels[0] = HyperVec::from_seed(seed);

        let bits_per_step = if LEVELS > 1 {
            (DIM / 2) / (LEVELS - 1)
        } else {
            0
        };
        // Deterministic SplitMix64 Fisher-Yates permutation of bit indices 0..DIM
        // so disjoint level flips are uniformly scattered with zero aliasing under permute().
        let mut perm = [0u16; DIM];
        for (i, slot) in perm.iter_mut().enumerate() {
            *slot = i as u16;
        }
        let mut rng = seed ^ 0xD1B5_4A32_D192_ED03;
        for i in (1..DIM).rev() {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let j = (z as usize) % (i + 1);
            perm.swap(i, j);
        }

        let mut bit_cursor = 0usize;
        for l in 1..LEVELS {
            let mut next = levels[l - 1];
            for _ in 0..bits_per_step {
                let idx = perm[bit_cursor % DIM] as usize;
                next.words[idx / 64] ^= 1u64 << (idx % 64);
                bit_cursor += 1;
            }
            levels[l] = next;
        }
        Self { levels }
    }

    /// Encode a normalized scalar in `[0.0, 1.0]` to its nearest level hypervector.
    #[inline]
    pub fn encode(&self, normalized_0_to_1: f32) -> &HyperVec {
        let clamped = normalized_0_to_1.clamp(0.0, 1.0);
        let max_idx = LEVELS - 1;
        let idx = ((clamped * (max_idx as f32)) + 0.5) as usize;
        &self.levels[idx.min(max_idx)]
    }

    /// Access a specific level by index (clamped to `LEVELS - 1`).
    #[inline]
    pub fn level(&self, idx: usize) -> &HyperVec {
        &self.levels[idx.min(LEVELS - 1)]
    }
}

/// Default deterministic tie-breaking seed for [`BitSlicedBundler::new`] / [`BitSlicedBundler::reset`].
const DEFAULT_BUNDLER_TIE_SEED: u64 = 0xB07D_1E5E_ED00_0001;

/// 64-lane bit-parallel 4-bit saturating hypervector bundler (`5,120 B`, `align(64)`).
///
/// Replaces `20 KiB` scalar `i16` accumulators with 4 bitplanes (`[0..=15]`) initialized with
/// symmetric zero-bias tie-breaking (`tie == 1 -> 8`, `tie == 0 -> 7`) so all 10,240 dimensions
/// bundle 64 bits per instruction with zero positive bias on empty or even-tied bundles.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BitSlicedBundler {
    planes: [[u64; WORDS]; 4],
}

impl Default for BitSlicedBundler {
    fn default() -> Self {
        Self::new()
    }
}

impl BitSlicedBundler {
    /// Construct an empty bundler with symmetric zero-bias tie-breaking (`8`/`7` via default seed).
    #[must_use]
    pub const fn new() -> Self {
        Self::with_seed(DEFAULT_BUNDLER_TIE_SEED)
    }

    /// Construct an empty bundler with symmetric zero-bias tie-breaking derived from `seed`
    /// (`tie == 1 -> 8 (0b1000)`, `tie == 0 -> 7 (0b0111)`).
    #[must_use]
    pub const fn with_seed(seed: u64) -> Self {
        let tie = HyperVec::from_seed_const(seed);
        let mut inv = [0u64; WORDS];
        let mut w = 0usize;
        while w < WORDS {
            inv[w] = !tie.words[w];
            w += 1;
        }
        Self {
            planes: [inv, inv, inv, tie.words],
        }
    }

    /// Reset all 10,240 counters to the default symmetric zero-bias state (`8`/`7`).
    #[inline]
    pub fn reset(&mut self) {
        self.reset_with_seed(DEFAULT_BUNDLER_TIE_SEED);
    }

    /// Reset all 10,240 counters to a symmetric zero-bias state derived from `seed`.
    #[inline]
    pub fn reset_with_seed(&mut self, seed: u64) {
        let tie = HyperVec::from_seed_const(seed);
        for w in 0..WORDS {
            let inv = !tie.words[w];
            self.planes[0][w] = inv;
            self.planes[1][w] = inv;
            self.planes[2][w] = inv;
            self.planes[3][w] = tie.words[w];
        }
    }

    /// Accumulate one binary hypervector (`+1` for `1`-bits, `-1` for `0`-bits, clamped `0..=15`).
    #[inline]
    pub fn add(&mut self, hv: &HyperVec) {
        let mut w = 0usize;
        while w < WORDS {
            let v = hv.words[w];
            let mut s0 = self.planes[0][w];
            let mut s1 = self.planes[1][w];
            let mut s2 = self.planes[2][w];
            let mut s3 = self.planes[3][w];

            let inc = v & !(s0 & s1 & s2 & s3);
            let dec = (!v) & (s0 | s1 | s2 | s3);

            let c0 = s0 & inc;
            s0 ^= inc;
            let c1 = s1 & c0;
            s1 ^= c0;
            let c2 = s2 & c1;
            s2 ^= c1;
            s3 ^= c2;

            let b0 = (!s0) & dec;
            s0 ^= dec;
            let b1 = (!s1) & b0;
            s1 ^= b0;
            let b2 = (!s2) & b1;
            s2 ^= b1;
            s3 ^= b2;

            self.planes[0][w] = s0;
            self.planes[1][w] = s1;
            self.planes[2][w] = s2;
            self.planes[3][w] = s3;
            w += 1;
        }
    }

    /// Accumulate `hv` with integer weight `weight` (clamped to `15`).
    #[inline]
    pub fn add_weighted(&mut self, hv: &HyperVec, weight: u8) {
        let count = weight.min(15);
        let mut k = 0u8;
        while k < count {
            self.add(hv);
            k += 1;
        }
    }

    /// Binarize to a `10,240`-bit [`HyperVec`] (MSB plane `counter >= 8`).
    #[inline]
    #[must_use]
    pub const fn finalize(&self) -> HyperVec {
        HyperVec {
            words: self.planes[3],
        }
    }
}

/// Leaky Fixed-Point Working Memory Accumulator (Zero-Float Bundling, 20 KB).
#[repr(C, align(64))]
pub struct LeakyBundler {
    acc: [i16; DIM],
    tie_breaker: HyperVec,
}

impl LeakyBundler {
    /// Initialize an empty working-memory accumulator with a deterministic tie-breaker.
    pub fn new(seed: u64) -> Self {
        Self {
            acc: [0i16; DIM],
            tie_breaker: HyperVec::from_seed(seed ^ 0xA5A5_5A5A_DEAD_BEEF),
        }
    }

    /// Apply fast symmetric integer exponential decay: `acc -= acc / 2^shift`.
    ///
    /// Uses toward-zero division so positive and negative lanes decay identically with zero DC
    /// bias (avoiding two's-complement arithmetic-right-shift asymmetry on negative values).
    /// Example: `shift = 3` leaks ~12.5% per call. Values `shift >= 15` are no-ops; `shift == 0`
    /// clears the accumulator.
    pub fn decay_shift(&mut self, shift: u8) {
        if shift == 0 {
            self.acc.fill(0);
            return;
        }
        if shift >= 15 {
            return;
        }
        let divisor = 1i16 << shift;
        for v in &mut self.acc {
            *v = v.saturating_sub(*v / divisor);
        }
    }

    /// Bundle a binary hypervector with saturating signed weight.
    pub fn bundle(&mut self, hv: &HyperVec, weight: i16) {
        let neg_weight = weight.saturating_neg();
        for (w_idx, &word) in hv.words.iter().enumerate() {
            let mut bits = word;
            let base = w_idx * 64;
            for b in 0..64 {
                let delta = if (bits & 1) != 0 { weight } else { neg_weight };
                self.acc[base + b] = self.acc[base + b].saturating_add(delta);
                bits >>= 1;
            }
        }
    }

    /// Collapse continuous working memory into a 10,240-bit binary snapshot.
    pub fn binarize(&self) -> HyperVec {
        let mut out = HyperVec::zero();
        for w_idx in 0..WORDS {
            let base = w_idx * 64;
            let mut word = 0u64;
            let tie = self.tie_breaker.words[w_idx];
            for b in 0..64 {
                let v = self.acc[base + b];
                let bit = if v > 0 {
                    1u64
                } else if v < 0 {
                    0u64
                } else {
                    (tie >> b) & 1
                };
                word |= bit << b;
            }
            out.words[w_idx] = word;
        }
        out
    }

    /// Clear all accumulator lanes to zero.
    pub fn clear(&mut self) {
        self.acc.fill(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_and_size_match_20_cache_lines() {
        assert_eq!(core::mem::size_of::<HyperVec>(), 1_280);
        assert_eq!(core::mem::align_of::<HyperVec>(), 64);
    }

    #[test]
    fn random_vectors_are_statistically_orthogonal() {
        let a = HyperVec::from_seed(1);
        let b = HyperVec::from_seed(2);
        let d = a.distance(&b);
        assert!(
            (d - 0.5).abs() < 0.025,
            "expected ~0.50 orthogonal distance, got {d}"
        );
    }

    #[test]
    fn bind_is_self_inverse() {
        let a = HyperVec::from_seed(11);
        let b = HyperVec::from_seed(22);
        assert_eq!(a.bind(&b).bind(&b), a);
    }

    #[test]
    fn permute_is_invertible_for_word_and_bit_shifts() {
        let a = HyperVec::from_seed(42);
        for shift in [-257isize, -64, -1, 0, 1, 13, 64, 193, 10_240] {
            assert_eq!(a.permute(shift).permute(-shift), a);
        }
    }

    #[test]
    fn level_basis_is_smooth_and_orthogonal_at_endpoints() {
        let basis = LevelBasis::<32>::new(999);
        let first = basis.encode(0.0);
        let second = basis.encode(1.0 / 31.0);
        let last = basis.encode(1.0);

        let d_adj = first.distance(second);
        let d_end = first.distance(last);
        assert!(d_adj < 0.05, "adjacent levels should be close, got {d_adj}");
        assert!(
            (d_end - 0.5).abs() < 0.03,
            "endpoint levels should be orthogonal (~0.50), got {d_end}"
        );
    }

    #[test]
    fn corrupt_bits_matches_requested_ratio() {
        let orig = HyperVec::from_seed(777);
        let mut noisy = orig;
        noisy.corrupt_bits(0.30, 12345);
        let d = orig.distance(&noisy);
        assert!(
            (d - 0.30).abs() < 0.025,
            "expected ~0.30 corruption distance, got {d}"
        );
    }

    #[test]
    fn leaky_bundler_recovers_dominant_signal() {
        let mut bundler = LeakyBundler::new(55);
        let a = HyperVec::from_seed(100);
        let b = HyperVec::from_seed(200);
        bundler.bundle(&a, 3);
        bundler.bundle(&b, 1);
        let snap = bundler.binarize();
        assert_eq!(snap, a);
    }

    #[test]
    fn test_bit_sliced_bundler_majority_and_saturation() {
        let mut b = BitSlicedBundler::new();
        let x = HyperVec::from_seed_const(101);
        let y = HyperVec::from_seed_const(202);
        b.add_weighted(&x, 5);
        b.add_weighted(&y, 2);
        assert_eq!(b.finalize(), x);
    }

    #[test]
    fn test_bit_sliced_bundler_zero_bias_on_empty_and_ties() {
        let empty = BitSlicedBundler::new().finalize();
        let ones: u32 = empty.words.iter().map(|w| w.count_ones()).sum();
        let density = ones as f32 / DIM as f32;
        assert!(
            (0.45..=0.55).contains(&density),
            "empty bundler density biased: {density}"
        );

        let a = HyperVec::from_seed_const(111);
        let b = HyperVec::from_seed_const(222);
        let mut bundler = BitSlicedBundler::with_seed(333);
        bundler.add(&a);
        bundler.add(&b);
        let bundled = bundler.finalize();
        let b_ones: u32 = bundled.words.iter().map(|w| w.count_ones()).sum();
        let b_density = b_ones as f32 / DIM as f32;
        assert!(
            (0.45..=0.55).contains(&b_density),
            "even-tied bundler density biased: {b_density}"
        );
        let da = bundled.distance(&a);
        let db = bundled.distance(&b);
        assert!(
            (da - db).abs() < 0.05,
            "even-tied bundle should stay equidistant (da={da}, db={db})"
        );
    }

    #[test]
    fn test_flip_bit_range_and_const_fpe_bases() {
        const BASE: HyperVec =
            HyperVec::from_seed_const(11).bind_const(&HyperVec::from_seed_const(22));
        let mut v = BASE;
        v.flip_bit_range(60, 200);
        assert_eq!(BASE.hamming_bits(&v), 200);
        assert!((BASE.similarity(&v) - (1.0 - 200.0 / DIM as f32)).abs() < 1e-6);
    }
}
