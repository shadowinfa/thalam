use thalam_engine::{EngineConfig, ThalamEngine};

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
