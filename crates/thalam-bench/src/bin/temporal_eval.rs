//! One-shot temporal rhythm classification evaluation for Thalam (`temporal-v1`).
//!
//! Invocation:
//! `cargo run --release -p thalam-bench --bin temporal_eval -- --out results/temporal-v1`

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use thalam_engine::{EngineConfig, TemporalEncoding, ThalamEngine};
use thalam_liquid::LiquidError;
use thalam_memory::QueryMatch;

type EvalEngine = ThalamEngine<128, 1024, 512, 16, 32>;

const FIXTURE_GENERATOR_VERSION: &str = "thalam-temporal-v1/splitmix64-v1";
const DEFAULT_SEED: u64 = 42;
const DEFAULT_TIMING_REPS: usize = 10;
const BASELINE_TIMING_BATCH: usize = 1_000;
const CHANNEL: usize = 4;
const EVENT_VALUE: f32 = 3.2;
const WINDOW_STRIDE_US: u64 = 200_000; // 200 ms (>= 100 ms requirement)
const TRIPLETS_PER_JITTER: usize = 100;
const JITTER_PCTS: [u8; 3] = [5, 10, 20];

const SHORT_NOMINAL_US: u64 = 2_000;
const LONG_NOMINAL_US: u64 = 8_000;

const CLEAN_GAPS_A: [u64; 7] = [2_000, 2_000, 2_000, 8_000, 8_000, 8_000, 8_000];
const CLEAN_GAPS_B: [u64; 7] = [8_000, 8_000, 8_000, 8_000, 2_000, 2_000, 2_000];
const CLEAN_GAPS_U: [u64; 7] = [2_000, 8_000, 2_000, 8_000, 2_000, 8_000, 8_000];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Label {
    A,
    B,
    U,
}

impl Label {
    const fn as_str(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::U => "U",
        }
    }

    const fn class_id(self) -> Option<u16> {
        match self {
            Self::A => Some(0),
            Self::B => Some(1),
            Self::U => None,
        }
    }

    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "A" => Ok(Self::A),
            "B" => Ok(Self::B),
            "U" => Ok(Self::U),
            other => Err(format!("invalid label in CSV: {other}")),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Fixture {
    fixture_id: usize,
    triplet_id: usize,
    jitter_pct: u8,
    true_label: Label,
    gaps_us: [u64; 7],
}

impl Fixture {
    fn observation_duration_us(&self) -> u64 {
        self.gaps_us.iter().copied().sum()
    }

    fn timestamps_at(&self, origin_us: u64) -> [u64; 8] {
        let mut ts = [origin_us; 8];
        let mut acc = origin_us;
        for (i, &g) in self.gaps_us.iter().enumerate() {
            acc = acc.saturating_add(g);
            ts[i + 1] = acc;
        }
        ts
    }
}

#[derive(Clone, Debug, PartialEq)]
struct TrialRow {
    fixture_id: usize,
    triplet_id: usize,
    jitter_pct: u8,
    true_label: Label,
    observation_duration_us: u64,
    gaps_us: [u64; 7],
    pred_class_id: Option<u16>,
    is_unknown: Option<bool>,
    distance: Option<f32>,
    surprise: Option<f32>,
    spike_count: Option<usize>,
    error: Option<String>,
    baseline_pred: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ConfusionMatrix {
    // Rows: 0=A, 1=B, 2=U
    // Cols: 0=A, 1=B, 2=unknown, 3=error
    cells: [[usize; 4]; 3],
}

impl ConfusionMatrix {
    fn record(&mut self, true_label: Label, row: &TrialRow) {
        let r = match true_label {
            Label::A => 0,
            Label::B => 1,
            Label::U => 2,
        };
        let c = if row.error.is_some() {
            3
        } else if row.is_unknown == Some(true) {
            2
        } else {
            match row.pred_class_id {
                Some(0) => 0,
                Some(1) => 1,
                _ => 2,
            }
        };
        self.cells[r][c] += 1;
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct JitterSummary {
    jitter_pct: u8,
    attempted_known: usize,
    succeeded_known: usize,
    failed_known: usize,
    known_class_correct: usize,
    known_accepted_correct: usize,
    known_false_rejections: usize,
    attempted_unseen: usize,
    succeeded_unseen: usize,
    failed_unseen: usize,
    unseen_rejected: usize,
    zero_spike_trials: usize,
    baseline_known_correct: usize,
    confusion: ConfusionMatrix,
    min_obs_us: u64,
    max_obs_us: u64,
    sum_obs_us: u64,
    obs_count: usize,
}

#[derive(Clone, Debug, Default)]
struct LatencyStats {
    sample_count: usize,
    failed_count: usize,
    median_us: f64,
    p99_us: f64,
}

#[derive(Clone, Debug)]
struct VerificationReport {
    counts_and_histograms_ok: bool,
    only_a_and_b_taught_ok: bool,
    baseline_known_100pct_ok: bool,
    csv_recomputation_matches_ok: bool,
    determinism_replay_ok: bool,
    reverse_order_isolation_ok: bool,
}

impl VerificationReport {
    fn all_passed(&self) -> bool {
        self.counts_and_histograms_ok
            && self.only_a_and_b_taught_ok
            && self.baseline_known_100pct_ok
            && self.csv_recomputation_matches_ok
            && self.determinism_replay_ok
            && self.reverse_order_isolation_ok
    }
}

/// Deterministic versioned SplitMix64 RNG (`splitmix64-v1`).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Unbiased uniform integer draw from `[lo, hi]` inclusive using rejection sampling.
    fn gen_range_inclusive(&mut self, lo: u64, hi: u64) -> u64 {
        if lo >= hi {
            return lo;
        }
        let span = hi - lo + 1;
        let zone = u64::MAX - (u64::MAX % span);
        loop {
            let v = self.next_u64();
            if v < zone {
                return lo + (v % span);
            }
        }
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.gen_range_inclusive(0, i as u64) as usize;
            slice.swap(i, j);
        }
    }
}

/// Pure-Rust SHA-256 for deterministic fixture digests (zero external dependencies).
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    const fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        while !data.is_empty() {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().enumerate().take(16) {
            let base = i * 4;
            *word = u32::from_be_bytes([
                block[base],
                block[base + 1],
                block[base + 2],
                block[base + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (&wi, &ki) in w.iter().zip(Self::K.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(ki)
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        let next = [a, b, c, d, e, f, g, h];
        for (dst, &delta) in self.state.iter_mut().zip(next.iter()) {
            *dst = dst.wrapping_add(delta);
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = [0u8; 64];
            self.update(&pad[..64 - self.buf_len]);
        }
        let pad = [0u8; 56];
        self.update(&pad[..56 - self.buf_len]);
        self.update(&bit_len.to_be_bytes());

        let mut out = String::with_capacity(64);
        for word in self.state {
            out.push_str(&format!("{word:08x}"));
        }
        out
    }
}

/// Nearest-template L1 baseline trained on clean A and clean B.
struct NearestTemplateBaseline {
    template_a: [u64; 7],
    template_b: [u64; 7],
}

impl NearestTemplateBaseline {
    fn from_clean_timestamps(ts_a: &[u64; 8], ts_b: &[u64; 8]) -> Self {
        Self {
            template_a: extract_gaps(ts_a),
            template_b: extract_gaps(ts_b),
        }
    }

    #[inline]
    fn predict(&self, timestamps: &[u64; 8]) -> u16 {
        let gaps = extract_gaps(timestamps);
        let mut dist_a = 0u64;
        let mut dist_b = 0u64;
        for (i, &g) in gaps.iter().enumerate() {
            dist_a = dist_a.saturating_add(g.abs_diff(self.template_a[i]));
            dist_b = dist_b.saturating_add(g.abs_diff(self.template_b[i]));
        }
        if dist_a <= dist_b { 0 } else { 1 }
    }
}

#[inline]
fn extract_gaps(timestamps: &[u64; 8]) -> [u64; 7] {
    let mut gaps = [0u64; 7];
    for i in 0..7 {
        gaps[i] = timestamps[i + 1].saturating_sub(timestamps[i]);
    }
    gaps
}

fn reference_config(encoding: TemporalEncoding) -> EngineConfig {
    match encoding {
        TemporalEncoding::PhaseWindow => EngineConfig {
            fan_out: 4,
            plasticity_enabled: false,
            temporal_encoding: encoding,
            ..EngineConfig::default()
        },
        TemporalEncoding::LogIsiChain { .. } => EngineConfig {
            fan_out: 4,
            plasticity_enabled: false,
            refractory_us: 100,
            theta_jump: 0.05,
            ood_threshold: 0.36,
            temporal_encoding: encoding,
            ..EngineConfig::default()
        },
        TemporalEncoding::ChannelStream { .. } => EngineConfig {
            fan_out: 4,
            plasticity_enabled: false,
            temporal_encoding: encoding,
            ..EngineConfig::default()
        },
    }
}

fn jitter_bounds(nominal_us: u64, jitter_pct: u8) -> (u64, u64) {
    let delta = (nominal_us * u64::from(jitter_pct)) / 100;
    (nominal_us - delta, nominal_us + delta)
}

fn generate_fixtures(seed: u64) -> Vec<Fixture> {
    let mut rng = SplitMix64::new(seed);
    let mut fixtures = Vec::with_capacity(JITTER_PCTS.len() * TRIPLETS_PER_JITTER * 3);
    let mut fixture_id = 0usize;
    let mut triplet_id = 0usize;

    for jitter_pct in JITTER_PCTS {
        let (s_lo, s_hi) = jitter_bounds(SHORT_NOMINAL_US, jitter_pct);
        let (l_lo, l_hi) = jitter_bounds(LONG_NOMINAL_US, jitter_pct);

        for _ in 0..TRIPLETS_PER_JITTER {
            let s0 = rng.gen_range_inclusive(s_lo, s_hi);
            let s1 = rng.gen_range_inclusive(s_lo, s_hi);
            let s2 = rng.gen_range_inclusive(s_lo, s_hi);

            let l0 = rng.gen_range_inclusive(l_lo, l_hi);
            let l1 = rng.gen_range_inclusive(l_lo, l_hi);
            let l2 = rng.gen_range_inclusive(l_lo, l_hi);
            let l3 = rng.gen_range_inclusive(l_lo, l_hi);

            fixtures.push(Fixture {
                fixture_id,
                triplet_id,
                jitter_pct,
                true_label: Label::A,
                gaps_us: [s0, s1, s2, l0, l1, l2, l3],
            });
            fixture_id += 1;

            fixtures.push(Fixture {
                fixture_id,
                triplet_id,
                jitter_pct,
                true_label: Label::B,
                gaps_us: [l0, l1, l2, l3, s0, s1, s2],
            });
            fixture_id += 1;

            fixtures.push(Fixture {
                fixture_id,
                triplet_id,
                jitter_pct,
                true_label: Label::U,
                gaps_us: [s0, l0, s1, l1, s2, l2, l3],
            });
            fixture_id += 1;

            triplet_id += 1;
        }
    }

    rng.shuffle(&mut fixtures);
    fixtures
}

fn digest_fixtures(fixtures: &[Fixture]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(FIXTURE_GENERATOR_VERSION.as_bytes());
    for f in fixtures {
        hasher.update(&(f.fixture_id as u64).to_le_bytes());
        hasher.update(&(f.triplet_id as u64).to_le_bytes());
        hasher.update(&[f.jitter_pct]);
        hasher.update(f.true_label.as_str().as_bytes());
        for g in f.gaps_us {
            hasher.update(&g.to_le_bytes());
        }
    }
    hasher.finalize_hex()
}

fn replay_sequence(
    engine: &mut EvalEngine,
    origin_us: u64,
    timestamps: &[u64; 8],
) -> Result<(QueryMatch, usize), LiquidError> {
    engine.reset_window(origin_us);
    let mut total_spikes = 0usize;
    let mut last_query = QueryMatch {
        class_id: 0,
        distance: 0.5,
        is_unknown: true,
        surprise: 1.0,
    };

    for &ts in timestamps {
        let tel = engine.ingest_event(CHANNEL, EVENT_VALUE, ts)?;
        total_spikes = total_spikes.saturating_add(tel.spikes_emitted);
        last_query = tel.query;
    }

    Ok((last_query, total_spikes))
}

fn train_fresh_engine(cfg: EngineConfig) -> Result<(Box<EvalEngine>, u64), String> {
    let mut engine = Box::new(EvalEngine::new(cfg));
    let mut next_origin_us = WINDOW_STRIDE_US;

    let clean_a = Fixture {
        fixture_id: 0,
        triplet_id: 0,
        jitter_pct: 0,
        true_label: Label::A,
        gaps_us: CLEAN_GAPS_A,
    };
    let clean_b = Fixture {
        fixture_id: 1,
        triplet_id: 0,
        jitter_pct: 0,
        true_label: Label::B,
        gaps_us: CLEAN_GAPS_B,
    };

    let ts_a = clean_a.timestamps_at(next_origin_us);
    replay_sequence(&mut engine, next_origin_us, &ts_a)
        .map_err(|e| format!("training failed on clean A: {e:?}"))?;
    engine.teach_current(0, 2);
    next_origin_us = next_origin_us.saturating_add(WINDOW_STRIDE_US);

    let ts_b = clean_b.timestamps_at(next_origin_us);
    replay_sequence(&mut engine, next_origin_us, &ts_b)
        .map_err(|e| format!("training failed on clean B: {e:?}"))?;
    engine.teach_current(1, 2);
    next_origin_us = next_origin_us.saturating_add(WINDOW_STRIDE_US);

    Ok((engine, next_origin_us))
}

fn evaluate_fixtures(
    engine: &mut EvalEngine,
    baseline: &NearestTemplateBaseline,
    fixtures: &[Fixture],
    mut origin_us: u64,
) -> (Vec<TrialRow>, u64) {
    let mut rows = Vec::with_capacity(fixtures.len());
    for f in fixtures {
        let ts = f.timestamps_at(origin_us);
        let baseline_pred = baseline.predict(&ts);
        let obs_dur = f.observation_duration_us();
        let row = match replay_sequence(engine, origin_us, &ts) {
            Ok((q, spikes)) => TrialRow {
                fixture_id: f.fixture_id,
                triplet_id: f.triplet_id,
                jitter_pct: f.jitter_pct,
                true_label: f.true_label,
                observation_duration_us: obs_dur,
                gaps_us: f.gaps_us,
                pred_class_id: Some(q.class_id),
                is_unknown: Some(q.is_unknown),
                distance: Some(q.distance),
                surprise: Some(q.surprise),
                spike_count: Some(spikes),
                error: None,
                baseline_pred,
            },
            Err(e) => TrialRow {
                fixture_id: f.fixture_id,
                triplet_id: f.triplet_id,
                jitter_pct: f.jitter_pct,
                true_label: f.true_label,
                observation_duration_us: obs_dur,
                gaps_us: f.gaps_us,
                pred_class_id: None,
                is_unknown: None,
                distance: None,
                surprise: None,
                spike_count: None,
                error: Some(format!("{e:?}")),
                baseline_pred,
            },
        };
        rows.push(row);
        origin_us = origin_us.saturating_add(WINDOW_STRIDE_US);
    }
    (rows, origin_us)
}

fn summarize_by_jitter(rows: &[TrialRow]) -> BTreeMap<u8, JitterSummary> {
    let mut map: BTreeMap<u8, JitterSummary> = BTreeMap::new();
    for &j in &JITTER_PCTS {
        map.insert(
            j,
            JitterSummary {
                jitter_pct: j,
                min_obs_us: u64::MAX,
                ..JitterSummary::default()
            },
        );
    }

    for row in rows {
        let entry = map.entry(row.jitter_pct).or_insert_with(|| JitterSummary {
            jitter_pct: row.jitter_pct,
            min_obs_us: u64::MAX,
            ..JitterSummary::default()
        });

        entry.min_obs_us = entry.min_obs_us.min(row.observation_duration_us);
        entry.max_obs_us = entry.max_obs_us.max(row.observation_duration_us);
        entry.sum_obs_us = entry.sum_obs_us.saturating_add(row.observation_duration_us);
        entry.obs_count += 1;

        entry.confusion.record(row.true_label, row);

        if row.spike_count == Some(0) {
            entry.zero_spike_trials += 1;
        }

        match row.true_label.class_id() {
            Some(expected_id) => {
                entry.attempted_known += 1;
                if row.baseline_pred == expected_id {
                    entry.baseline_known_correct += 1;
                }
                if row.error.is_some() {
                    entry.failed_known += 1;
                } else {
                    entry.succeeded_known += 1;
                    let is_unk = row.is_unknown == Some(true);
                    if is_unk {
                        entry.known_false_rejections += 1;
                    }
                    if row.pred_class_id == Some(expected_id) {
                        entry.known_class_correct += 1;
                        if !is_unk {
                            entry.known_accepted_correct += 1;
                        }
                    }
                }
            }
            None => {
                entry.attempted_unseen += 1;
                if row.error.is_some() {
                    entry.failed_unseen += 1;
                } else {
                    entry.succeeded_unseen += 1;
                    if row.is_unknown == Some(true) {
                        entry.unseen_rejected += 1;
                    }
                }
            }
        }
    }

    map
}

fn nearest_rank_percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((p * sorted.len() as f64).ceil() as usize).max(1);
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

fn benchmark_latency(
    engine: &mut EvalEngine,
    baseline: &NearestTemplateBaseline,
    fixtures: &[Fixture],
    mut origin_us: u64,
    reps: usize,
) -> (BTreeMap<u8, LatencyStats>, BTreeMap<u8, LatencyStats>) {
    // Warm-up pass (unscored, untimed)
    for f in fixtures {
        let ts = f.timestamps_at(origin_us);
        let _ = black_box(replay_sequence(engine, origin_us, &ts));
        origin_us = origin_us.saturating_add(WINDOW_STRIDE_US);
    }

    let mut thalam_samples: BTreeMap<u8, Vec<f64>> = BTreeMap::new();
    let mut thalam_fails: BTreeMap<u8, usize> = BTreeMap::new();
    let mut base_samples: BTreeMap<u8, Vec<f64>> = BTreeMap::new();

    for &j in &JITTER_PCTS {
        thalam_samples.insert(j, Vec::with_capacity(reps * TRIPLETS_PER_JITTER * 3));
        thalam_fails.insert(j, 0);
        base_samples.insert(j, Vec::with_capacity(reps * TRIPLETS_PER_JITTER * 3));
    }

    for _ in 0..reps {
        for f in fixtures {
            let ts = f.timestamps_at(origin_us);

            let t0 = Instant::now();
            let res = replay_sequence(engine, origin_us, &ts);
            let elapsed_us = t0.elapsed().as_nanos() as f64 / 1_000.0;
            match res {
                Ok((q, spikes)) => {
                    black_box((q, spikes));
                    if let Some(vec) = thalam_samples.get_mut(&f.jitter_pct) {
                        vec.push(elapsed_us);
                    }
                }
                Err(_) => {
                    if let Some(cnt) = thalam_fails.get_mut(&f.jitter_pct) {
                        *cnt += 1;
                    }
                }
            }

            let b0 = Instant::now();
            let mut acc = 0u16;
            for _ in 0..BASELINE_TIMING_BATCH {
                acc = acc.wrapping_add(baseline.predict(black_box(&ts)));
            }
            let base_us =
                (b0.elapsed().as_nanos() as f64 / 1_000.0) / (BASELINE_TIMING_BATCH as f64);
            black_box(acc);
            if let Some(vec) = base_samples.get_mut(&f.jitter_pct) {
                vec.push(base_us);
            }

            origin_us = origin_us.saturating_add(WINDOW_STRIDE_US);
        }
    }

    let mut thalam_stats = BTreeMap::new();
    let mut base_stats = BTreeMap::new();
    for &j in &JITTER_PCTS {
        let mut ts = thalam_samples.remove(&j).unwrap_or_default();
        ts.sort_by(|a, b| a.total_cmp(b));
        let fails = thalam_fails.get(&j).copied().unwrap_or(0);
        thalam_stats.insert(
            j,
            LatencyStats {
                sample_count: ts.len(),
                failed_count: fails,
                median_us: nearest_rank_percentile(&ts, 0.50),
                p99_us: nearest_rank_percentile(&ts, 0.99),
            },
        );

        let mut bs = base_samples.remove(&j).unwrap_or_default();
        bs.sort_by(|a, b| a.total_cmp(b));
        base_stats.insert(
            j,
            LatencyStats {
                sample_count: bs.len(),
                failed_count: 0,
                median_us: nearest_rank_percentile(&bs, 0.50),
                p99_us: nearest_rank_percentile(&bs, 0.99),
            },
        );
    }

    (thalam_stats, base_stats)
}

fn write_csv(path: &Path, rows: &[TrialRow]) -> Result<(), String> {
    let file =
        File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(file);
    writeln!(
        w,
        "fixture_id,triplet_id,jitter_pct,true_label,observation_duration_us,gap0_us,gap1_us,gap2_us,gap3_us,gap4_us,gap5_us,gap6_us,pred_class_id,is_unknown,distance,surprise,spike_count,error,baseline_pred"
    )
    .map_err(|e| format!("CSV header write error: {e}"))?;

    for r in rows {
        let pred = r.pred_class_id.map_or(String::new(), |v| v.to_string());
        let unk = r.is_unknown.map_or(String::new(), |v| v.to_string());
        let dist = r.distance.map_or(String::new(), |v| format!("{v:.6}"));
        let surp = r.surprise.map_or(String::new(), |v| format!("{v:.6}"));
        let spk = r.spike_count.map_or(String::new(), |v| v.to_string());
        let err = r.error.as_deref().unwrap_or("");
        writeln!(
            w,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            r.fixture_id,
            r.triplet_id,
            r.jitter_pct,
            r.true_label.as_str(),
            r.observation_duration_us,
            r.gaps_us[0],
            r.gaps_us[1],
            r.gaps_us[2],
            r.gaps_us[3],
            r.gaps_us[4],
            r.gaps_us[5],
            r.gaps_us[6],
            pred,
            unk,
            dist,
            surp,
            spk,
            err,
            r.baseline_pred
        )
        .map_err(|e| format!("CSV row write error: {e}"))?;
    }
    w.flush().map_err(|e| format!("CSV flush error: {e}"))?;
    Ok(())
}

fn read_csv(path: &Path) -> Result<Vec<TrialRow>, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    let mut rows = Vec::new();

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| format!("CSV read error line {line_idx}: {e}"))?;
        if line_idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() != 19 {
            return Err(format!(
                "expected 19 CSV columns at line {line_idx}, got {}",
                cols.len()
            ));
        }
        let parse_u64 = |s: &str, name: &str| {
            s.parse::<u64>()
                .map_err(|e| format!("invalid {name} '{s}': {e}"))
        };
        let gaps_us = [
            parse_u64(cols[5], "gap0")?,
            parse_u64(cols[6], "gap1")?,
            parse_u64(cols[7], "gap2")?,
            parse_u64(cols[8], "gap3")?,
            parse_u64(cols[9], "gap4")?,
            parse_u64(cols[10], "gap5")?,
            parse_u64(cols[11], "gap6")?,
        ];

        rows.push(TrialRow {
            fixture_id: cols[0]
                .parse::<usize>()
                .map_err(|e| format!("invalid fixture_id: {e}"))?,
            triplet_id: cols[1]
                .parse::<usize>()
                .map_err(|e| format!("invalid triplet_id: {e}"))?,
            jitter_pct: cols[2]
                .parse::<u8>()
                .map_err(|e| format!("invalid jitter_pct: {e}"))?,
            true_label: Label::from_str(cols[3])?,
            observation_duration_us: parse_u64(cols[4], "observation_duration_us")?,
            gaps_us,
            pred_class_id: if cols[12].is_empty() {
                None
            } else {
                Some(
                    cols[12]
                        .parse::<u16>()
                        .map_err(|e| format!("invalid pred_class_id: {e}"))?,
                )
            },
            is_unknown: if cols[13].is_empty() {
                None
            } else {
                Some(
                    cols[13]
                        .parse::<bool>()
                        .map_err(|e| format!("invalid is_unknown: {e}"))?,
                )
            },
            distance: if cols[14].is_empty() {
                None
            } else {
                Some(
                    cols[14]
                        .parse::<f32>()
                        .map_err(|e| format!("invalid distance: {e}"))?,
                )
            },
            surprise: if cols[15].is_empty() {
                None
            } else {
                Some(
                    cols[15]
                        .parse::<f32>()
                        .map_err(|e| format!("invalid surprise: {e}"))?,
                )
            },
            spike_count: if cols[16].is_empty() {
                None
            } else {
                Some(
                    cols[16]
                        .parse::<usize>()
                        .map_err(|e| format!("invalid spike_count: {e}"))?,
                )
            },
            error: if cols[17].is_empty() {
                None
            } else {
                Some(cols[17].to_string())
            },
            baseline_pred: cols[18]
                .parse::<u16>()
                .map_err(|e| format!("invalid baseline_pred: {e}"))?,
        });
    }
    Ok(rows)
}

fn verify_counts_and_histograms(fixtures: &[Fixture]) -> bool {
    if fixtures.len() != JITTER_PCTS.len() * TRIPLETS_PER_JITTER * 3 {
        return false;
    }
    let mut by_triplet: BTreeMap<usize, Vec<&Fixture>> = BTreeMap::new();
    let mut counts: BTreeMap<(u8, Label), usize> = BTreeMap::new();
    for f in fixtures {
        by_triplet.entry(f.triplet_id).or_default().push(f);
        *counts.entry((f.jitter_pct, f.true_label)).or_insert(0) += 1;
    }
    for &j in &JITTER_PCTS {
        for lbl in [Label::A, Label::B, Label::U] {
            if counts.get(&(j, lbl)).copied().unwrap_or(0) != TRIPLETS_PER_JITTER {
                return false;
            }
        }
    }
    for group in by_triplet.values() {
        if group.len() != 3 {
            return false;
        }
        let mut ref_sorted = group[0].gaps_us;
        ref_sorted.sort_unstable();
        let ref_dur = group[0].observation_duration_us();
        for item in &group[1..] {
            let mut s = item.gaps_us;
            s.sort_unstable();
            if s != ref_sorted || item.observation_duration_us() != ref_dur {
                return false;
            }
        }
    }
    true
}

type DiscreteOutcome = (Option<u16>, Option<bool>, Option<usize>);

fn discrete_signature(rows: &[TrialRow]) -> BTreeMap<usize, DiscreteOutcome> {
    let mut map = BTreeMap::new();
    for r in rows {
        map.insert(r.fixture_id, (r.pred_class_id, r.is_unknown, r.spike_count));
    }
    map
}

fn run_cmd_trimmed(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map_or_else(|| "unknown".to_string(), |s| s.trim().to_string())
}

fn detect_cpu_model() -> String {
    #[cfg(target_os = "macos")]
    {
        run_cmd_trimmed("sysctl", &["-n", "machdep.cpu.brand_string"])
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(model) = fs::read_to_string("/proc/device-tree/model") {
            let clean = model.trim_matches('\0').trim().to_string();
            if !clean.is_empty() {
                return clean;
            }
        }
        if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
            for line in cpuinfo.lines() {
                if let Some(rest) = line.strip_prefix("model name") {
                    if let Some((_, val)) = rest.split_once(':') {
                        return val.trim().to_string();
                    }
                }
            }
        }
        "unknown".to_string()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        "unknown".to_string()
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn write_manifest(
    path: &Path,
    seed: u64,
    digest: &str,
    cfg: EngineConfig,
    timing_reps: usize,
    verif: &VerificationReport,
    thalam_lat: &BTreeMap<u8, LatencyStats>,
    base_lat: &BTreeMap<u8, LatencyStats>,
) -> Result<(), String> {
    let commit = run_cmd_trimmed("git", &["rev-parse", "HEAD"]);
    let dirty = !run_cmd_trimmed("git", &["status", "--porcelain"]).is_empty();
    let rustc_version = run_cmd_trimmed("rustc", &["--version"]);
    let cpu_model = detect_cpu_model();
    let build_profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };

    let mut lat_json = String::new();
    for (idx, &j) in JITTER_PCTS.iter().enumerate() {
        let tl = thalam_lat.get(&j);
        let bl = base_lat.get(&j);
        let comma = if idx + 1 < JITTER_PCTS.len() { "," } else { "" };
        lat_json.push_str(&format!(
            "    \"{}pct\": {{ \"thalam\": {{ \"samples\": {}, \"failures\": {}, \"median_us\": {:.3}, \"p99_us\": {:.3} }}, \"baseline\": {{ \"samples\": {}, \"failures\": {}, \"median_us\": {:.5}, \"p99_us\": {:.5} }} }}{}\n",
            j,
            tl.map_or(0, |s| s.sample_count),
            tl.map_or(0, |s| s.failed_count),
            tl.map_or(0.0, |s| s.median_us),
            tl.map_or(0.0, |s| s.p99_us),
            bl.map_or(0, |s| s.sample_count),
            bl.map_or(0, |s| s.failed_count),
            bl.map_or(0.0, |s| s.median_us),
            bl.map_or(0.0, |s| s.p99_us),
            comma
        ));
    }

    let manifest = format!(
        "{{\n\
  \"fixture_generator_version\": \"{}\",\n\
  \"fixture_seed\": {},\n\
  \"fixture_count\": {},\n\
  \"fixture_digest_sha256\": \"{}\",\n\
  \"engine_topology\": {{ \"neurons\": 128, \"edges\": 1024, \"queue\": 512, \"classes\": 16, \"time_levels\": 32 }},\n\
  \"engine_config\": {{\n\
    \"seed\": \"0x{:016x}\",\n\
    \"fan_out\": {},\n\
    \"exc_ratio\": {:.4},\n\
    \"base_delay_us\": {},\n\
    \"delay_jitter_us\": {},\n\
    \"ood_threshold\": {:.4},\n\
    \"phase_window_us\": {},\n\
    \"decay_interval_us\": {},\n\
    \"decay_shift\": {},\n\
    \"max_events_per_step\": {},\n\
    \"stdp_learning_rate\": {:.4},\n\
    \"plasticity_enabled\": {},\n\
    \"refractory_us\": {},\n\
    \"theta_jump\": {:.4},\n\
    \"temporal_encoding\": \"{}\"\n\
  }},\n\
  \"environment\": {{\n\
    \"git_commit\": \"{}\",\n\
    \"git_dirty\": {},\n\
    \"rustc_version\": \"{}\",\n\
    \"build_profile\": \"{}\",\n\
    \"target_os\": \"{}\",\n\
    \"target_arch\": \"{}\",\n\
    \"cpu_model\": \"{}\"\n\
  }},\n\
  \"timing\": {{\n\
    \"repetitions\": {},\n\
    \"baseline_batch_size\": {},\n\
    \"percentile_method\": \"nearest-rank\",\n\
    \"by_jitter\": {{\n{}\
    }}\n\
  }},\n\
  \"verification\": {{\n\
    \"counts_and_histograms_ok\": {},\n\
    \"only_a_and_b_taught_ok\": {},\n\
    \"baseline_known_100pct_ok\": {},\n\
    \"csv_recomputation_matches_ok\": {},\n\
    \"determinism_replay_ok\": {},\n\
    \"reverse_order_isolation_ok\": {},\n\
    \"all_passed\": {}\n\
  }}\n\
}}\n",
        json_escape(FIXTURE_GENERATOR_VERSION),
        seed,
        JITTER_PCTS.len() * TRIPLETS_PER_JITTER * 3,
        digest,
        cfg.seed,
        cfg.fan_out,
        cfg.exc_ratio,
        cfg.base_delay_us,
        cfg.delay_jitter_us,
        cfg.ood_threshold,
        cfg.phase_window_us,
        cfg.decay_interval_us,
        cfg.decay_shift,
        cfg.max_events_per_step,
        cfg.stdp_learning_rate,
        cfg.plasticity_enabled,
        cfg.refractory_us,
        cfg.theta_jump,
        json_escape(&format!("{:?}", cfg.temporal_encoding)),
        json_escape(&commit),
        dirty,
        json_escape(&rustc_version),
        build_profile,
        env::consts::OS,
        env::consts::ARCH,
        json_escape(&cpu_model),
        timing_reps,
        BASELINE_TIMING_BATCH,
        lat_json,
        verif.counts_and_histograms_ok,
        verif.only_a_and_b_taught_ok,
        verif.baseline_known_100pct_ok,
        verif.csv_recomputation_matches_ok,
        verif.determinism_replay_ok,
        verif.reverse_order_isolation_ok,
        verif.all_passed(),
    );

    fs::write(path, manifest)
        .map_err(|e| format!("failed to write manifest {}: {e}", path.display()))
}

struct CliArgs {
    out_dir: PathBuf,
    seed: u64,
    timing_reps: usize,
    encoding: TemporalEncoding,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut out_dir = PathBuf::from("results/temporal-v1");
    let mut seed = DEFAULT_SEED;
    let mut timing_reps = DEFAULT_TIMING_REPS;
    let mut encoding = TemporalEncoding::PhaseWindow;

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for --out".to_string())?;
                out_dir = PathBuf::from(val);
            }
            "--seed" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for --seed".to_string())?;
                seed = val
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed '{val}': {e}"))?;
            }
            "--timing-reps" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for --timing-reps".to_string())?;
                timing_reps = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --timing-reps '{val}': {e}"))?;
            }
            "--encoding" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for --encoding".to_string())?;
                encoding = match val.as_str() {
                    "phase" => TemporalEncoding::PhaseWindow,
                    "isi-chain" => TemporalEncoding::LogIsiChain {
                        isi_min_us: 1_500,
                        isi_max_us: 10_000,
                    },
                    other => {
                        return Err(format!(
                            "invalid --encoding '{other}' (expected 'phase' or 'isi-chain')"
                        ));
                    }
                };
            }
            "--help" | "-h" => {
                println!(
                    "Usage: temporal_eval [--out <dir>] [--seed <u64>] [--timing-reps <usize>] [--encoding phase|isi-chain]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unrecognized argument: {other}")),
        }
        i += 1;
    }

    Ok(CliArgs {
        out_dir,
        seed,
        timing_reps,
        encoding,
    })
}

fn pct(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        (num as f64 / den as f64) * 100.0
    }
}

fn run() -> Result<(), String> {
    let cli = parse_args()?;
    fs::create_dir_all(&cli.out_dir)
        .map_err(|e| format!("failed to create output dir {}: {e}", cli.out_dir.display()))?;

    let cfg = reference_config(cli.encoding);
    let fixtures = generate_fixtures(cli.seed);
    let digest = digest_fixtures(&fixtures);

    // Build baseline comparator on the exact same two clean sequences
    let clean_a_ts = Fixture {
        fixture_id: 0,
        triplet_id: 0,
        jitter_pct: 0,
        true_label: Label::A,
        gaps_us: CLEAN_GAPS_A,
    }
    .timestamps_at(WINDOW_STRIDE_US);
    let clean_b_ts = Fixture {
        fixture_id: 1,
        triplet_id: 0,
        jitter_pct: 0,
        true_label: Label::B,
        gaps_us: CLEAN_GAPS_B,
    }
    .timestamps_at(WINDOW_STRIDE_US * 2);
    let baseline = NearestTemplateBaseline::from_clean_timestamps(&clean_a_ts, &clean_b_ts);

    // 1. Train fresh engine on clean A then clean B
    let (mut engine, mut origin_us) = train_fresh_engine(cfg)?;

    let only_a_and_b_taught_ok = engine.memory.active_count() == 2
        && engine.memory.slot(0).is_some_and(|s| s.active)
        && engine.memory.slot(1).is_some_and(|s| s.active);

    // 2. Clean controls (excluded from held-out metrics)
    let controls = [
        Fixture {
            fixture_id: 0,
            triplet_id: 0,
            jitter_pct: 0,
            true_label: Label::A,
            gaps_us: CLEAN_GAPS_A,
        },
        Fixture {
            fixture_id: 1,
            triplet_id: 0,
            jitter_pct: 0,
            true_label: Label::B,
            gaps_us: CLEAN_GAPS_B,
        },
        Fixture {
            fixture_id: 2,
            triplet_id: 0,
            jitter_pct: 0,
            true_label: Label::U,
            gaps_us: CLEAN_GAPS_U,
        },
    ];
    let (control_rows, next_origin) =
        evaluate_fixtures(&mut engine, &baseline, &controls, origin_us);
    origin_us = next_origin;

    // 3. Score 900 held-out fixtures once
    let (trial_rows, next_origin) = evaluate_fixtures(&mut engine, &baseline, &fixtures, origin_us);
    origin_us = next_origin;
    let summaries = summarize_by_jitter(&trial_rows);

    // 4. Write CSV outputs and re-read to verify exported rows reproduce exact summaries
    let controls_csv = cli.out_dir.join("controls.csv");
    let trials_csv = cli.out_dir.join("trials.csv");
    write_csv(&controls_csv, &control_rows)?;
    write_csv(&trials_csv, &trial_rows)?;

    let reloaded = read_csv(&trials_csv)?;
    let reloaded_summaries = summarize_by_jitter(&reloaded);
    let csv_recomputation_matches_ok = reloaded_summaries == summaries;

    // 5. Verification replays: identical order determinism & reverse-order isolation
    let primary_sig = discrete_signature(&trial_rows);

    let (mut det_engine, det_origin) = train_fresh_engine(cfg)?;
    let (det_rows, _) = evaluate_fixtures(&mut det_engine, &baseline, &fixtures, det_origin);
    let determinism_replay_ok = discrete_signature(&det_rows) == primary_sig;

    let mut rev_fixtures = fixtures.clone();
    rev_fixtures.reverse();
    let (mut rev_engine, rev_origin) = train_fresh_engine(cfg)?;
    let (rev_rows, _) = evaluate_fixtures(&mut rev_engine, &baseline, &rev_fixtures, rev_origin);
    let reverse_order_isolation_ok = discrete_signature(&rev_rows) == primary_sig;

    let counts_and_histograms_ok = verify_counts_and_histograms(&fixtures);
    let baseline_known_100pct_ok = summaries
        .values()
        .all(|s| s.baseline_known_correct == s.attempted_known);

    let verif = VerificationReport {
        counts_and_histograms_ok,
        only_a_and_b_taught_ok,
        baseline_known_100pct_ok,
        csv_recomputation_matches_ok,
        determinism_replay_ok,
        reverse_order_isolation_ok,
    };

    // 6. Compute latency benchmark (1 unscored warm-up + timing_reps repetitions)
    let (thalam_lat, base_lat) = benchmark_latency(
        &mut engine,
        &baseline,
        &fixtures,
        origin_us,
        cli.timing_reps,
    );

    // 7. Write run manifest
    let manifest_path = cli.out_dir.join("manifest.json");
    write_manifest(
        &manifest_path,
        cli.seed,
        &digest,
        cfg,
        cli.timing_reps,
        &verif,
        &thalam_lat,
        &base_lat,
    )?;

    // 8. Print human-readable evaluation summary on stdout
    println!("=== Thalam One-Shot Temporal Classification Evaluation (temporal-v1) ===");
    println!(
        "Generator: {} | Seed: {} | Digest (sha256): {}",
        FIXTURE_GENERATOR_VERSION, cli.seed, digest
    );
    println!(
        "Engine: ThalamEngine<128,1024,512,16,32> | fan_out={} | plasticity={} | ood_threshold={:.3} | phase_window={}us",
        cfg.fan_out, cfg.plasticity_enabled, cfg.ood_threshold, cfg.phase_window_us
    );
    println!();

    println!("--- Clean Controls (excluded from held-out metrics) ---");
    for r in &control_rows {
        println!(
            "  {} clean (dur={}us): pred={:?} unknown={:?} dist={:?} surprise={:?} spikes={:?} err={:?} | baseline={}",
            r.true_label.as_str(),
            r.observation_duration_us,
            r.pred_class_id,
            r.is_unknown,
            r.distance.map(|d| format!("{d:.4}")),
            r.surprise.map(|s| format!("{s:.4}")),
            r.spike_count,
            r.error,
            r.baseline_pred
        );
    }
    println!();

    for &j in &JITTER_PCTS {
        let Some(s) = summaries.get(&j) else {
            continue;
        };
        let tl = thalam_lat.get(&j);
        let bl = base_lat.get(&j);
        let mean_obs = if s.obs_count > 0 {
            s.sum_obs_us as f64 / s.obs_count as f64
        } else {
            0.0
        };

        println!("--- Jitter ±{j}% (300 held-out: 200 known, 100 unseen) ---");
        println!(
            "  Known-class accuracy (Thalam):   {}/{} ({:.1}%)",
            s.known_class_correct,
            s.attempted_known,
            pct(s.known_class_correct, s.attempted_known)
        );
        println!(
            "  Known accepted & correct:        {}/{} ({:.1}%)",
            s.known_accepted_correct,
            s.attempted_known,
            pct(s.known_accepted_correct, s.attempted_known)
        );
        println!(
            "  Known false rejection:           {}/{} ({:.1}%) | ingestion errors: {}",
            s.known_false_rejections,
            s.succeeded_known,
            pct(s.known_false_rejections, s.succeeded_known),
            s.failed_known
        );
        println!(
            "  Unseen (U) rejection:            {}/{} ({:.1}%) | ingestion errors: {}",
            s.unseen_rejected,
            s.attempted_unseen,
            pct(s.unseen_rejected, s.attempted_unseen),
            s.failed_unseen
        );
        println!(
            "  Baseline known-class accuracy:   {}/{} ({:.1}%) | OOD/FR: N/A",
            s.baseline_known_correct,
            s.attempted_known,
            pct(s.baseline_known_correct, s.attempted_known)
        );
        println!(
            "  Zero-spike trials:               {} | Obs duration (us): min={} mean={:.1} max={}",
            s.zero_spike_trials, s.min_obs_us, mean_obs, s.max_obs_us
        );
        println!("  Confusion (True \\ Emitted -> A, B, unknown, error):");
        println!("    True A: {:?}", s.confusion.cells[0]);
        println!("    True B: {:?}", s.confusion.cells[1]);
        println!("    True U: {:?}", s.confusion.cells[2]);
        if let Some(tl) = tl {
            println!(
                "  Thalam latency (nearest-rank, n={}, fails={}): median={:.2} us, p99={:.2} us",
                tl.sample_count, tl.failed_count, tl.median_us, tl.p99_us
            );
        }
        if let Some(bl) = bl {
            println!(
                "  Baseline latency (nearest-rank, n={}, batch={}, fails={}): median={:.4} us, p99={:.4} us",
                bl.sample_count, BASELINE_TIMING_BATCH, bl.failed_count, bl.median_us, bl.p99_us
            );
        }
        println!();
    }

    println!("--- Verification Checks ---");
    println!(
        "  counts_and_histograms_ok:     {}",
        verif.counts_and_histograms_ok
    );
    println!(
        "  only_a_and_b_taught_ok:       {}",
        verif.only_a_and_b_taught_ok
    );
    println!(
        "  baseline_known_100pct_ok:     {}",
        verif.baseline_known_100pct_ok
    );
    println!(
        "  csv_recomputation_matches_ok: {}",
        verif.csv_recomputation_matches_ok
    );
    println!(
        "  determinism_replay_ok:        {}",
        verif.determinism_replay_ok
    );
    println!(
        "  reverse_order_isolation_ok:   {}",
        verif.reverse_order_isolation_ok
    );
    println!(
        "Outputs written to: {}, {}, {}",
        trials_csv.display(),
        controls_csv.display(),
        manifest_path.display()
    );

    if !verif.all_passed() {
        return Err("one or more verification checks failed".to_string());
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("temporal_eval error: {err}");
        std::process::exit(1);
    }
}
