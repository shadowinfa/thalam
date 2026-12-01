//! Human vs. Bot Click/API Reflex Shield showcase for `thalam-engine`.
//!
//! Demonstrates:
//! 1. Teaching 1 organic human checkout burst (< 1 us, zero dataset, zero GPU).
//! 2. Passing messy real-human jitter (~10%) while catching a throttled stealth bot
//!    running at the exact same 8.0 req/sec (fooling a naive rate limiter).
//! 3. Instant 1-shot self-immunization via `latch_ood_candidate` + `teach_latched`
//!    so the very next botnet hit is named `Botnet-A` with zero retraining or redeploy.
//!
//! Run:
//!   cargo run --release -p thalam-engine --example bot_shield
//! Export ground-truth telemetry JSON:
//!   cargo run --release -p thalam-engine --example bot_shield -- --export-json out.json

use std::env;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::time::Instant;

use thalam_engine::{EngineConfig, HyperVec, TemporalEncoding, ThalamEngine};

type ShieldEngine = ThalamEngine<128, 1024, 512, 16, 32>;

const CLASS_HUMAN: u16 = 1;
const CLASS_BOTNET_A: u16 = 2;
const EVENT_VALUE: f32 = 3.2;
const OOD_THRESHOLD: f32 = 0.36;
const HV_SAMPLE_BITS: usize = 2048;

const STEPS: [(usize, &str); 8] = [
    (1, "GET /drop"),
    (2, "render"),
    (2, "hover #buy"),
    (3, "click #buy"),
    (4, "focus #cvv"),
    (4, "key '4'"),
    (4, "key '2'"),
    (5, "POST /pay"),
];

#[derive(Clone, Copy)]
struct ActSpec {
    act_num: u8,
    id: &'static str,
    title: &'static str,
    session_label: &'static str,
    gaps_us: [u64; 7],
}

const ACTS: [ActSpec; 4] = [
    ActSpec {
        act_num: 1,
        id: "enroll_human",
        title: "1. 1-Shot Enroll (Human Checkout)",
        session_label: "Human #1 (teach)",
        gaps_us: [25_000, 30_000, 320_000, 290_000, 25_000, 30_000, 280_000],
    },
    ActSpec {
        act_num: 2,
        id: "real_human",
        title: "2. Real Human (+/-10% Jitter)",
        session_label: "Human #2 (+/-10%)",
        gaps_us: [27_000, 28_000, 345_000, 275_000, 27_000, 32_000, 281_000],
    },
    ActSpec {
        act_num: 3,
        id: "stealth_bot",
        title: "3. Throttled Stealth Bot (Same 8.0 req/s)",
        session_label: "Stealth Bot #1",
        gaps_us: [290_000, 280_000, 22_000, 22_000, 175_000, 185_000, 26_000],
    },
    ActSpec {
        act_num: 4,
        id: "botnet_wave2",
        title: "4. Botnet-A Wave #2 (+/-8% Sleep Jitter)",
        session_label: "Botnet-A #2 (+/-8%)",
        gaps_us: [275_000, 295_000, 24_000, 21_000, 168_000, 181_000, 28_000],
    },
];

struct ActResult {
    spec: ActSpec,
    offsets_us: [u64; 8],
    duration_us: u64,
    rate_rps: f64,
    ingest_us: f64,
    teach_us: Option<f64>,
    query_us: f64,
    total_us: f64,
    spikes: usize,
    best_class_id: u16,
    is_unknown: bool,
    best_distance: f32,
    surprise: f32,
    dist_human: Option<f32>,
    dist_bot: Option<f32>,
    rate_limiter_verdict: &'static str,
    thalam_verdict: &'static str,
    step_hv_hex: [String; 8],
    human_proto_hex: Option<String>,
    bot_proto_hex: Option<String>,
}

fn build_config() -> EngineConfig {
    EngineConfig {
        seed: 0x5EED_CAFE_BABE_0001,
        fan_out: 4,
        plasticity_enabled: false,
        refractory_us: 100,
        theta_jump: 0.05,
        ood_threshold: OOD_THRESHOLD,
        temporal_encoding: TemporalEncoding::LogIsiChain {
            isi_min_us: 15_000,
            isi_max_us: 500_000,
        },
        ..EngineConfig::default()
    }
}

fn offsets_from_gaps(gaps_us: &[u64; 7]) -> [u64; 8] {
    let mut out = [0u64; 8];
    let mut acc = 0u64;
    for (idx, &gap) in gaps_us.iter().enumerate() {
        acc = acc.saturating_add(gap);
        out[idx + 1] = acc;
    }
    out
}

/// Sample `HV_SAMPLE_BITS` (`2048`) evenly spaced bits across the 10,240-bit hypervector as hex.
fn sample_hv_hex(hv: &HyperVec) -> String {
    let mut out = String::with_capacity(HV_SAMPLE_BITS / 4);
    let mut nibble = 0u8;
    for sample_idx in 0..HV_SAMPLE_BITS {
        let bit_idx = sample_idx * 5;
        let word = hv.words[bit_idx / 64];
        let bit = ((word >> (bit_idx % 64)) & 1) as u8;
        nibble = (nibble << 1) | bit;
        if (sample_idx & 3) == 3 {
            let ch = match nibble {
                0..=9 => (b'0' + nibble) as char,
                10..=15 => (b'a' + (nibble - 10)) as char,
                _ => '0',
            };
            out.push(ch);
            nibble = 0;
        }
    }
    out
}

fn distance_to_class(brain: &ShieldEngine, class_id: u16) -> Option<f32> {
    let idx = usize::from(class_id);
    brain
        .memory
        .slot(idx)
        .filter(|s| s.active && s.class_id == class_id)
        .map(|s| brain.current_hv.distance(s.prototype()))
}

fn proto_hex_for_class(brain: &ShieldEngine, class_id: u16) -> Option<String> {
    let idx = usize::from(class_id);
    brain
        .memory
        .slot(idx)
        .filter(|s| s.active && s.class_id == class_id)
        .map(|s| sample_hv_hex(s.prototype()))
}

fn play_and_measure_ingest(
    brain: &mut ShieldEngine,
    origin_us: u64,
    offsets_us: &[u64; 8],
) -> Result<(f64, usize, [String; 8]), Box<dyn Error>> {
    // Capture step hypervectors on a single clean pass first.
    let mut step_hex: [String; 8] = std::array::from_fn(|_| String::new());
    brain.reset_window(origin_us);
    let mut total_spikes = 0usize;
    for (idx, ((ch, _), &offset)) in STEPS.iter().zip(offsets_us.iter()).enumerate() {
        let telem = brain
            .ingest_event(*ch, EVENT_VALUE, origin_us.saturating_add(offset))
            .map_err(|e| format!("ingest failed: {e:?}"))?;
        total_spikes = total_spikes.saturating_add(telem.spikes_emitted);
        step_hex[idx] = sample_hv_hex(&brain.current_hv);
    }

    // Measure median-free microsecond batch cost cleanly (warm L1 cache, state-preserving on a clone-like window).
    let timed_runs = 64u32;
    let start = Instant::now();
    for r in 0..timed_runs {
        let base = origin_us.saturating_add(u64::from(r + 1) * 1_500_000);
        brain.reset_window(base);
        for ((ch, _), &offset) in STEPS.iter().zip(offsets_us.iter()) {
            let telem = brain
                .ingest_event(*ch, EVENT_VALUE, base.saturating_add(offset))
                .map_err(|e| format!("ingest failed: {e:?}"))?;
            black_box(telem);
        }
    }
    let elapsed = start.elapsed();
    let ingest_us = elapsed.as_secs_f64() * 1_000_000.0 / f64::from(timed_runs);

    // Replay the exact act window once more so `brain.current_hv` holds this act's final state.
    brain.reset_window(origin_us);
    for ((ch, _), &offset) in STEPS.iter().zip(offsets_us.iter()) {
        brain
            .ingest_event(*ch, EVENT_VALUE, origin_us.saturating_add(offset))
            .map_err(|e| format!("ingest failed: {e:?}"))?;
    }

    Ok((ingest_us, total_spikes, step_hex))
}

fn parse_export_path() -> Result<Option<String>, Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let Some(arg) = args.next() else {
        return Ok(None);
    };
    if arg != "--export-json" {
        return Err(format!("unknown argument: {arg}").into());
    }
    let Some(path) = args.next() else {
        return Err("missing path after --export-json".into());
    };
    if let Some(extra) = args.next() {
        return Err(format!("unexpected argument: {extra}").into());
    }
    Ok(Some(path))
}

fn export_json(path: &str, results: &[ActResult]) -> Result<(), Box<dyn Error>> {
    let mut out = String::from("{\n");
    let _ = writeln!(out, "  \"ood_threshold\": {OOD_THRESHOLD:.4},");
    let _ = writeln!(out, "  \"hv_sample_bits\": {HV_SAMPLE_BITS},");
    out.push_str("  \"steps\": [\n");
    for (idx, (ch, label)) in STEPS.iter().enumerate() {
        let comma = if idx + 1 == STEPS.len() { "" } else { "," };
        let _ = writeln!(
            out,
            "    {{ \"index\": {idx}, \"channel\": {ch}, \"label\": \"{label}\" }}{comma}"
        );
    }
    out.push_str("  ],\n");
    out.push_str("  \"acts\": [\n");
    for (a_idx, act) in results.iter().enumerate() {
        let comma = if a_idx + 1 == results.len() { "" } else { "," };
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"act_num\": {},", act.spec.act_num);
        let _ = writeln!(out, "      \"id\": \"{}\",", act.spec.id);
        let _ = writeln!(out, "      \"title\": \"{}\",", act.spec.title);
        let _ = writeln!(
            out,
            "      \"session_label\": \"{}\",",
            act.spec.session_label
        );
        let _ = writeln!(out, "      \"duration_us\": {},", act.duration_us);
        let _ = writeln!(out, "      \"rate_rps\": {:.4},", act.rate_rps);
        let _ = writeln!(out, "      \"ingest_us\": {:.3},", act.ingest_us);
        match act.teach_us {
            Some(t) => {
                let _ = writeln!(out, "      \"teach_us\": {t:.3},");
            }
            None => {
                out.push_str("      \"teach_us\": null,\n");
            }
        }
        let _ = writeln!(out, "      \"query_us\": {:.3},", act.query_us);
        let _ = writeln!(out, "      \"total_us\": {:.3},", act.total_us);
        let _ = writeln!(out, "      \"spikes\": {},", act.spikes);
        let _ = writeln!(out, "      \"best_class_id\": {},", act.best_class_id);
        let _ = writeln!(out, "      \"is_unknown\": {},", act.is_unknown);
        let _ = writeln!(out, "      \"best_distance\": {:.6},", act.best_distance);
        let _ = writeln!(out, "      \"surprise\": {:.6},", act.surprise);
        match act.dist_human {
            Some(d) => {
                let _ = writeln!(out, "      \"dist_human\": {d:.6},");
            }
            None => {
                out.push_str("      \"dist_human\": null,\n");
            }
        }
        match act.dist_bot {
            Some(d) => {
                let _ = writeln!(out, "      \"dist_bot\": {d:.6},");
            }
            None => {
                out.push_str("      \"dist_bot\": null,\n");
            }
        }
        let _ = writeln!(
            out,
            "      \"rate_limiter_verdict\": \"{}\",",
            act.rate_limiter_verdict
        );
        let _ = writeln!(out, "      \"thalam_verdict\": \"{}\",", act.thalam_verdict);
        out.push_str("      \"offsets_us\": [");
        for (i, v) in act.offsets_us.iter().enumerate() {
            let sep = if i + 1 == act.offsets_us.len() {
                ""
            } else {
                ", "
            };
            let _ = write!(out, "{v}{sep}");
        }
        out.push_str("],\n");
        out.push_str("      \"step_hv_hex\": [");
        for (i, hex) in act.step_hv_hex.iter().enumerate() {
            let sep = if i + 1 == act.step_hv_hex.len() {
                ""
            } else {
                ", "
            };
            let _ = write!(out, "\"{hex}\"{sep}");
        }
        out.push_str("],\n");
        match &act.human_proto_hex {
            Some(hex) => {
                let _ = writeln!(out, "      \"human_proto_hex\": \"{hex}\",");
            }
            None => {
                out.push_str("      \"human_proto_hex\": null,\n");
            }
        }
        match &act.bot_proto_hex {
            Some(hex) => {
                let _ = writeln!(out, "      \"bot_proto_hex\": \"{hex}\"");
            }
            None => {
                out.push_str("      \"bot_proto_hex\": null\n");
            }
        }
        let _ = writeln!(out, "    }}{comma}");
    }
    out.push_str("  ]\n}\n");
    fs::write(path, out)?;
    Ok(())
}

fn run_demo() -> Result<Vec<ActResult>, Box<dyn Error>> {
    let mut brain = Box::new(ShieldEngine::new(build_config()));
    let mut results = Vec::with_capacity(ACTS.len());

    // Act 1: 1-Shot Enroll Human #1
    {
        let spec = ACTS[0];
        let offsets = offsets_from_gaps(&spec.gaps_us);
        let duration_us = offsets[7];
        let rate_rps = 8.0 / (duration_us as f64 / 1_000_000.0);
        let (ingest_us, spikes, step_hex) = play_and_measure_ingest(&mut brain, 200_000, &offsets)?;

        let t0 = Instant::now();
        brain.teach_current(CLASS_HUMAN, 2);
        let teach_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

        let q0 = Instant::now();
        let q = black_box(brain.query_current());
        let query_us = q0.elapsed().as_secs_f64() * 1_000_000.0;

        if q.is_unknown || q.class_id != CLASS_HUMAN {
            return Err("Act 1 invariant failed: enrolled human should match Class 1".into());
        }

        results.push(ActResult {
            spec,
            offsets_us: offsets,
            duration_us,
            rate_rps,
            ingest_us,
            teach_us: Some(teach_us),
            query_us,
            total_us: ingest_us + query_us,
            spikes,
            best_class_id: q.class_id,
            is_unknown: q.is_unknown,
            best_distance: q.distance,
            surprise: q.surprise,
            dist_human: distance_to_class(&brain, CLASS_HUMAN),
            dist_bot: distance_to_class(&brain, CLASS_BOTNET_A),
            rate_limiter_verdict: "ALLOW (200 OK)",
            thalam_verdict: "LEARNED Human (1-shot)",
            step_hv_hex: step_hex,
            human_proto_hex: proto_hex_for_class(&brain, CLASS_HUMAN),
            bot_proto_hex: proto_hex_for_class(&brain, CLASS_BOTNET_A),
        });
    }

    // Act 2: Real Human #2 (+/-10% jitter)
    {
        let spec = ACTS[1];
        let offsets = offsets_from_gaps(&spec.gaps_us);
        let duration_us = offsets[7];
        let rate_rps = 8.0 / (duration_us as f64 / 1_000_000.0);
        let (ingest_us, spikes, step_hex) =
            play_and_measure_ingest(&mut brain, 120_000_000, &offsets)?;

        let q0 = Instant::now();
        let q = black_box(brain.query_current());
        let query_us = q0.elapsed().as_secs_f64() * 1_000_000.0;

        if q.is_unknown || q.class_id != CLASS_HUMAN || q.distance >= OOD_THRESHOLD {
            return Err(format!(
                "Act 2 invariant failed: jittered human rejected (d={:.4}, unknown={})",
                q.distance, q.is_unknown
            )
            .into());
        }

        results.push(ActResult {
            spec,
            offsets_us: offsets,
            duration_us,
            rate_rps,
            ingest_us,
            teach_us: None,
            query_us,
            total_us: ingest_us + query_us,
            spikes,
            best_class_id: q.class_id,
            is_unknown: q.is_unknown,
            best_distance: q.distance,
            surprise: q.surprise,
            dist_human: distance_to_class(&brain, CLASS_HUMAN),
            dist_bot: distance_to_class(&brain, CLASS_BOTNET_A),
            rate_limiter_verdict: "ALLOW (200 OK)",
            thalam_verdict: "ALLOW -> Human",
            step_hv_hex: step_hex,
            human_proto_hex: proto_hex_for_class(&brain, CLASS_HUMAN),
            bot_proto_hex: proto_hex_for_class(&brain, CLASS_BOTNET_A),
        });
    }

    // Act 3: Throttled Stealth Bot (identical 8.00 req/s) + instant latch self-immunization
    {
        let spec = ACTS[2];
        let offsets = offsets_from_gaps(&spec.gaps_us);
        let duration_us = offsets[7];
        let rate_rps = 8.0 / (duration_us as f64 / 1_000_000.0);
        let (ingest_us, spikes, step_hex) =
            play_and_measure_ingest(&mut brain, 240_000_000, &offsets)?;

        let q0 = Instant::now();
        let q = black_box(brain.query_current());
        let query_us = q0.elapsed().as_secs_f64() * 1_000_000.0;
        let dist_human_before = distance_to_class(&brain, CLASS_HUMAN);

        if !q.is_unknown || q.distance <= OOD_THRESHOLD {
            return Err(format!(
                "Act 3 invariant failed: stealth bot not flagged OOD (d={:.4}, unknown={})",
                q.distance, q.is_unknown
            )
            .into());
        }

        // Instant self-immunization on first OOD sighting: latch + compile Botnet-A (< 1 us)
        let t0 = Instant::now();
        brain.latch_ood_candidate();
        brain.teach_latched(CLASS_BOTNET_A, 2);
        let teach_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

        results.push(ActResult {
            spec,
            offsets_us: offsets,
            duration_us,
            rate_rps,
            ingest_us,
            teach_us: Some(teach_us),
            query_us,
            total_us: ingest_us + query_us,
            spikes,
            best_class_id: q.class_id,
            is_unknown: q.is_unknown,
            best_distance: q.distance,
            surprise: q.surprise,
            dist_human: dist_human_before,
            dist_bot: distance_to_class(&brain, CLASS_BOTNET_A),
            rate_limiter_verdict: "ALLOW (BYPASSED!)",
            thalam_verdict: "BLOCK (5-sigma OOD+Latch)",
            step_hv_hex: step_hex,
            human_proto_hex: proto_hex_for_class(&brain, CLASS_HUMAN),
            bot_proto_hex: proto_hex_for_class(&brain, CLASS_BOTNET_A),
        });
    }

    // Act 4: Botnet-A Wave #2 (+/-8% randomized sleep jitter)
    {
        let spec = ACTS[3];
        let offsets = offsets_from_gaps(&spec.gaps_us);
        let duration_us = offsets[7];
        let rate_rps = 8.0 / (duration_us as f64 / 1_000_000.0);
        let (ingest_us, spikes, step_hex) =
            play_and_measure_ingest(&mut brain, 360_000_000, &offsets)?;

        let q0 = Instant::now();
        let q = black_box(brain.query_current());
        let query_us = q0.elapsed().as_secs_f64() * 1_000_000.0;

        if q.is_unknown || q.class_id != CLASS_BOTNET_A || q.distance >= OOD_THRESHOLD {
            return Err(format!(
                "Act 4 invariant failed: botnet wave #2 not matched as Botnet-A (class={}, d={:.4}, unknown={})",
                q.class_id, q.distance, q.is_unknown
            )
            .into());
        }

        results.push(ActResult {
            spec,
            offsets_us: offsets,
            duration_us,
            rate_rps,
            ingest_us,
            teach_us: None,
            query_us,
            total_us: ingest_us + query_us,
            spikes,
            best_class_id: q.class_id,
            is_unknown: q.is_unknown,
            best_distance: q.distance,
            surprise: q.surprise,
            dist_human: distance_to_class(&brain, CLASS_HUMAN),
            dist_bot: distance_to_class(&brain, CLASS_BOTNET_A),
            rate_limiter_verdict: "ALLOW (BYPASSED!)",
            thalam_verdict: "BLOCK -> Botnet-A",
            step_hv_hex: step_hex,
            human_proto_hex: proto_hex_for_class(&brain, CLASS_HUMAN),
            bot_proto_hex: proto_hex_for_class(&brain, CLASS_BOTNET_A),
        });
    }

    Ok(results)
}

fn print_report(results: &[ActResult]) {
    println!(
        "Thalam 1-Shot Click & API Reflex Shield (0 GPU | #![no_std] | OOD gate d < {OOD_THRESHOLD:.2})"
    );
    println!("{}", "=".repeat(98));
    println!(
        "{:<21} | {:>9} | {:<18} | {:>8} | {:<25} | {:>10}",
        "Session", "Rate", "Naive Limiter", "Dist (d)", "Thalam Verdict", "Latency"
    );
    println!("{}", "-".repeat(98));
    for r in results {
        let teach_note = r
            .teach_us
            .map(|t| format!(" (+{t:.2} us learn)"))
            .unwrap_or_default();
        println!(
            "{:<21} | {:>5.2} /s | {:<18} | {:>8.4} | {:<25} | {:>6.1} us{}",
            r.spec.session_label,
            r.rate_rps,
            r.rate_limiter_verdict,
            r.best_distance,
            r.thalam_verdict,
            r.total_us,
            teach_note,
        );
    }
    println!("{}", "=".repeat(98));
    println!("Takeaway:");
    println!(
        "  - Naive rate limiting sees ~8.0 req/sec on every burst and lets the throttled bot walk right in."
    );
    println!(
        "  - Thalam folds exact inter-event cadence (LogIsiChain) into 10,240-bit space, accepts messy human"
    );
    println!(
        "    timing, catches the stealth bot in microseconds, and self-immunizes against Botnet-A on the spot."
    );
}

fn main() -> Result<(), Box<dyn Error>> {
    let export_path = parse_export_path()?;
    let results = run_demo()?;
    print_report(&results);
    if let Some(path) = export_path {
        export_json(&path, &results)?;
        println!("Exported ground-truth telemetry JSON to {path}");
    }
    Ok(())
}
