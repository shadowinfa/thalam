use thalam_engine::{EngineConfig, TemporalEncoding, ThalamEngine};

type TestEngine = ThalamEngine<128, 1024, 512, 16, 32>;

/// Drive a deterministic spatiotemporal spike burst cadence into the engine.
fn feed_burst_pattern(engine: &mut TestEngine, pattern_id: usize, base_t_us: u64) {
    engine.reset_window(base_t_us);
    let base_channel = (pattern_id * 24) % 128;
    let stride_us = match pattern_id {
        0 => 2_500u64, // Fast regular cadence
        1 => 6_000u64, // Medium cadence
        2 => 1_200u64, // High-frequency burst
        3 => 9_500u64, // Slow sparse cadence
        _ => 4_100u64, // Unseen OOD cadence
    };

    for step in 0..15u64 {
        let ch = (base_channel + (step as usize)) % 128;
        let t = base_t_us + step * stride_us;
        let res = engine.ingest_event(ch, 3.2, t);
        assert!(res.is_ok());
    }
}

#[test]
fn proof_one_shot_learning_ood_and_30pct_bit_corruption() {
    let config = EngineConfig {
        fan_out: 4,
        plasticity_enabled: false, // Freeze sensory weights for exact recall proof
        ..EngineConfig::default()
    };
    let mut engine = Box::new(TestEngine::new(config));

    // (a) 1-Shot learning of 4 distinct spatiotemporal spike bursts
    for class_id in 0..4usize {
        feed_burst_pattern(&mut engine, class_id, 100_000 * (class_id as u64 + 1));
        engine.teach_current(class_id as u16, 2);
    }

    // Verify 100% recall on fresh presentations of all 4 learned cadences
    for class_id in 0..4usize {
        feed_burst_pattern(
            &mut engine,
            class_id,
            1_000_000 + 100_000 * (class_id as u64),
        );
        let m = engine.query_current();
        assert_eq!(
            m.class_id, class_id as u16,
            "failed recall for class {class_id}"
        );
        assert!(
            !m.is_unknown,
            "learned class {class_id} unexpectedly flagged OOD (d={})",
            m.distance
        );
    }

    // (b) 100% OOD novelty flag on unseen burst cadence
    feed_burst_pattern(&mut engine, 4, 2_000_000);
    let mut dists = [0.0f32; 16];
    let ood_match = engine.query_current_with_distances(&mut dists);
    assert!(
        ood_match.is_unknown,
        "expected unseen burst cadence to be flagged OOD, got class={} d={} dists={:?} total_spikes={}",
        ood_match.class_id,
        ood_match.distance,
        &dists[..4],
        engine.total_spikes
    );
    assert!(
        ood_match.surprise > 0.85,
        "expected high surprise on OOD pattern, got {}",
        ood_match.surprise
    );

    // (c) 30% RAM bit-corruption stress test: 100% recall must survive!
    engine.memory.corrupt_all_prototypes(0.30, 0xDEAD_BEEF_1337);
    for class_id in 0..4usize {
        feed_burst_pattern(
            &mut engine,
            class_id,
            3_000_000 + 100_000 * (class_id as u64),
        );
        let m = engine.query_current();
        assert_eq!(
            m.class_id, class_id as u16,
            "30% RAM corruption broke recall for class {class_id} (d={})",
            m.distance
        );
        assert!(
            !m.is_unknown,
            "class {class_id} crossed OOD line under 30% corruption (d={})",
            m.distance
        );
    }
}

#[test]
fn proof_surprise_gated_three_factor_stdp() {
    let config = EngineConfig {
        plasticity_enabled: true,
        stdp_learning_rate: 0.15,
        ..EngineConfig::default()
    };
    let mut engine = Box::new(TestEngine::new(config));

    let before_sum: f32 = engine.liquid.synapses[..engine.liquid.edge_count]
        .iter()
        .map(|s| s.weight.abs())
        .sum();

    // Unseen pattern (empty memory => surprise = 1.0) must unlock STDP plasticity
    feed_burst_pattern(&mut engine, 0, 10_000);

    let after_sum: f32 = engine.liquid.synapses[..engine.liquid.edge_count]
        .iter()
        .map(|s| s.weight.abs())
        .sum();

    assert!(
        (after_sum - before_sum).abs() > 1e-4,
        "expected surprise-gated 3-factor STDP to modify synaptic weights on novel stream"
    );
}

#[test]
fn proof_embedded_footprint_under_256kb() {
    // 128 neurons + 1024 synapses + 512 event queue + 32 classes (4-bit bit-sliced) + 16 time levels
    type EdgeBrain = ThalamEngine<128, 1024, 512, 32, 16>;
    let bytes = core::mem::size_of::<EdgeBrain>();
    assert!(
        bytes < 256 * 1024,
        "expected EdgeBrain footprint < 256 KB, got {} bytes ({:.1} KB)",
        bytes,
        bytes as f64 / 1024.0
    );
}

/// Regression test preserving the `temporal-v1 -> v2` clean-U separation under fixed-channel
/// timing-only inputs (same channel 4, same 38ms duration, same gap histogram).
#[test]
fn regression_fixed_channel_clean_u_separation() {
    let cfg = EngineConfig {
        fan_out: 4,
        plasticity_enabled: false,
        refractory_us: 100,
        theta_jump: 0.05,
        ood_threshold: 0.36,
        temporal_encoding: TemporalEncoding::LogIsiChain {
            isi_min_us: 1_500,
            isi_max_us: 10_000,
        },
        ..EngineConfig::default()
    };
    let mut engine = Box::new(TestEngine::new(cfg));

    let gaps_a = [2_000u64, 2_000, 2_000, 8_000, 8_000, 8_000, 8_000];
    let gaps_b = [8_000u64, 8_000, 8_000, 8_000, 2_000, 2_000, 2_000];
    let gaps_u = [2_000u64, 8_000, 2_000, 8_000, 2_000, 8_000, 8_000];

    let replay = |eng: &mut TestEngine, origin_us: u64, gaps: &[u64; 7]| {
        eng.reset_window(origin_us);
        let mut ts = origin_us;
        let res0 = eng.ingest_event(4, 3.2, ts);
        assert!(res0.is_ok());
        for &g in gaps {
            ts += g;
            let res = eng.ingest_event(4, 3.2, ts);
            assert!(res.is_ok());
        }
        eng.query_current()
    };

    // Teach clean A (class 0) and clean B (class 1) once each
    let _ = replay(&mut engine, 200_000, &gaps_a);
    engine.teach_current(0, 2);
    let _ = replay(&mut engine, 400_000, &gaps_b);
    engine.teach_current(1, 2);

    // Controls: A and B recall at d == 0.0; unseen ordering U stays strongly separated (d >= 0.40)
    let ma = replay(&mut engine, 600_000, &gaps_a);
    assert_eq!(ma.class_id, 0);
    assert!(!ma.is_unknown);
    assert!(
        ma.distance < 1e-6,
        "expected exact A recall, got {}",
        ma.distance
    );

    let mb = replay(&mut engine, 800_000, &gaps_b);
    assert_eq!(mb.class_id, 1);
    assert!(!mb.is_unknown);
    assert!(
        mb.distance < 1e-6,
        "expected exact B recall, got {}",
        mb.distance
    );

    let mu = replay(&mut engine, 1_000_000, &gaps_u);
    assert!(
        mu.is_unknown && mu.distance >= 0.40,
        "regression: clean U collapsed (d={}, unknown={})",
        mu.distance,
        mu.is_unknown
    );
}

#[test]
fn proof_v02_supranormal_surprise_latching_efference_and_codec() {
    let cfg = EngineConfig {
        fan_out: 4,
        plasticity_enabled: false,
        temporal_encoding: TemporalEncoding::ChannelStream {
            num_channels: 7,
            val_min: -1.0,
            val_max: 1.2,
        },
        ..EngineConfig::default()
    };
    let mut engine = Box::new(TestEngine::new(cfg));

    // 1. Seed nominal cruise on route 0 (class 0)
    let nominal = [0.10f32, 0.08, 0.00, 0.05, 0.08, 0.05, 0.04];
    let mut ts = 10_000u64;
    for _ in 0..4 {
        for (ch, &v) in nominal.iter().enumerate() {
            assert!(engine.ingest_event(ch, v, ts).is_ok());
            ts += 10_000;
        }
    }
    engine.teach_current(0, 2);
    engine.calibrate_baseline(0.975, 0.007);

    // 2. Efference route conditioning: teach controlled descent (route 2 -> class 0)
    engine.set_efference_route(2, 1_000_000);
    engine.mirror_class_to_routes(0, (1 << 1) | (1 << 4));
    let descent = [0.10f32, 0.08, -0.65, 0.40, 0.30, 0.05, 0.04];
    for _ in 0..4 {
        for (ch, &v) in descent.iter().enumerate() {
            assert!(engine.ingest_event(ch, v, ts).is_ok());
            ts += 10_000;
        }
    }
    engine.teach_current(0, 2);
    engine.set_efference_route(0, 0);

    // Without efference route 2, descent telemetry triggers debounced 5-sigma OOD
    for _ in 0..4 {
        for (ch, &v) in descent.iter().enumerate() {
            assert!(engine.ingest_event(ch, v, ts).is_ok());
            ts += 10_000;
        }
    }
    let _ = engine.query_signal();
    let _ = engine.query_signal();
    let sig_no_eff = engine.query_signal();
    assert!(sig_no_eff.is_ood, "expected OOD on descent when route=0");

    // With efference route 2, descent telemetry matches cleanly with 0 OOD
    engine.set_efference_route(2, 0);
    let sig_eff = engine.query_signal();
    assert!(!sig_eff.is_ood && sig_eff.class_id == 0);
    engine.set_efference_route(0, 0);

    // 3. Fault-onset candidate latching across recovery + top-down inject_surprise(3.5)
    let fault = [0.10f32, 0.86, 0.00, 0.83, 0.08, 0.05, 0.04];
    for _ in 0..4 {
        for (ch, &v) in fault.iter().enumerate() {
            assert!(engine.ingest_event(ch, v, ts).is_ok());
            ts += 10_000;
        }
    }
    engine.latch_ood_candidate();
    assert!(engine.has_latched_candidate());

    // Simulate aircraft recovering back to nominal before verification completes
    for _ in 0..4 {
        for (ch, &v) in nominal.iter().enumerate() {
            assert!(engine.ingest_event(ch, v, ts).is_ok());
            ts += 10_000;
        }
    }
    // Compile latched fault (class 2), NOT current nominal state
    engine.teach_latched(2, 2);
    assert!(!engine.has_latched_candidate());

    // Inject supranormal external_surprise = 3.5 -> updates STDP weights & boosts surprise_sigma
    let w_before: f32 = engine.liquid.synapses[..engine.liquid.edge_count]
        .iter()
        .map(|s| s.weight.abs())
        .sum();
    let updated = engine.inject_surprise(3.5);
    let w_after: f32 = engine.liquid.synapses[..engine.liquid.edge_count]
        .iter()
        .map(|s| s.weight.abs())
        .sum();
    assert!(updated > 0 && (w_after - w_before).abs() > 1e-4);
    assert!(engine.query_signal().surprise_sigma >= 3.4);

    // 4. Save prototypes to raw bytes, load into a brand-new engine, and verify fault recall
    let mut blob = vec![0u8; engine.prototypes_encoded_size()];
    let written = engine.save_prototypes(&mut blob);
    assert!(written.is_ok());

    let mut fresh = Box::new(TestEngine::new(cfg));
    fresh.calibrate_baseline(0.975, 0.007);
    assert_eq!(fresh.load_prototypes(&blob), Ok(3));

    for _ in 0..4 {
        for (ch, &v) in fault.iter().enumerate() {
            assert!(fresh.ingest_event(ch, v, ts).is_ok());
            ts += 10_000;
        }
    }
    let _ = fresh.query_signal();
    let _ = fresh.query_signal();
    let rec = fresh.query_signal();
    assert!(!rec.is_ood && rec.class_id == 2 && rec.regime_changed);
}
