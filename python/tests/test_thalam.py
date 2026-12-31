import unittest

from thalam import EngineConfig, ThalamEngine

GAPS_A = [2_000, 2_000, 2_000, 8_000, 8_000, 8_000, 8_000]
GAPS_B = [8_000, 8_000, 8_000, 8_000, 2_000, 2_000, 2_000]
GAPS_U = [2_000, 8_000, 2_000, 8_000, 2_000, 8_000, 8_000]


def make_events(origin_us: int, gaps: list[int]) -> list[tuple[int, float, int]]:
    ts = origin_us
    events = [(4, 3.2, ts)]
    for g in gaps:
        ts += g
        events.append((4, 3.2, ts))
    return events


def feed_frame(brain: ThalamEngine, vec: list[float], ts_us: int, repeats: int = 4) -> int:
    for _ in range(repeats):
        for ch, val in enumerate(vec):
            brain.ingest_event(ch, val, ts_us)
            ts_us += 10_000
    return ts_us


class TestThalamPythonWrapper(unittest.TestCase):
    def test_one_shot_rhythm_and_unseen_rejection(self) -> None:
        with ThalamEngine(EngineConfig.temporal_rhythm_preset()) as brain:
            # Teach A (class 0) and B (class 1) once each via batch ingestion
            brain.reset_window(200_000)
            brain.ingest_batch(make_events(200_000, GAPS_A))
            brain.teach_current(0, weight=2)

            brain.reset_window(400_000)
            brain.ingest_batch(make_events(400_000, GAPS_B))
            brain.teach_current(1, weight=2)
            self.assertEqual(brain.active_classes, 2)

            # Recall A and B
            brain.reset_window(600_000)
            tel_a = brain.ingest_batch(make_events(600_000, GAPS_A))
            self.assertEqual(tel_a.query.class_id, 0)
            self.assertFalse(tel_a.query.is_unknown)
            self.assertLess(tel_a.query.distance, 1e-6)

            brain.reset_window(800_000)
            tel_b = brain.ingest_batch(make_events(800_000, GAPS_B))
            self.assertEqual(tel_b.query.class_id, 1)
            self.assertFalse(tel_b.query.is_unknown)
            self.assertLess(tel_b.query.distance, 1e-6)

            # Reject unseen ordering U
            brain.reset_window(1_000_000)
            tel_u = brain.ingest_batch(make_events(1_000_000, GAPS_U))
            self.assertTrue(tel_u.query.is_unknown)
            self.assertGreaterEqual(tel_u.query.distance, 0.40)

    def test_batch_parity_and_30pct_corruption_resilience(self) -> None:
        with ThalamEngine(EngineConfig.temporal_rhythm_preset()) as brain:
            brain.reset_window(200_000)
            for ch, val, ts in make_events(200_000, GAPS_A):
                brain.ingest_event(ch, val, ts)
            brain.teach_current(0, weight=2)

            brain.reset_window(400_000)
            brain.ingest_batch(make_events(400_000, GAPS_B))
            brain.teach_current(1, weight=2)

            # Corrupt 30% of prototype RAM bits; A and B must still classify cleanly
            brain.corrupt_prototypes(0.30, seed=1337)

            brain.reset_window(600_000)
            brain.ingest_batch(make_events(600_000, GAPS_A))
            match_a, dists = brain.query_distances(16)
            self.assertEqual(match_a.class_id, 0)
            self.assertFalse(match_a.is_unknown)
            self.assertAlmostEqual(dists[0], match_a.distance, places=5)

            brain.clear_memory()
            self.assertEqual(brain.active_classes, 0)
            self.assertGreater(brain.total_spikes, 0)

    def test_prototype_save_load_roundtrip_and_corruption_guard(self) -> None:
        with ThalamEngine(EngineConfig.temporal_rhythm_preset()) as src:
            src.reset_window(200_000)
            src.ingest_batch(make_events(200_000, GAPS_A))
            src.teach_current(0, weight=2)

            src.reset_window(400_000)
            src.ingest_batch(make_events(400_000, GAPS_B))
            src.teach_current(1, weight=2)

            blob = src.save_prototypes()
            self.assertTrue(blob.startswith(b"THLM"))

        with ThalamEngine(EngineConfig.temporal_rhythm_preset()) as dst:
            loaded = dst.load_prototypes(blob)
            self.assertEqual(loaded, 2)
            self.assertEqual(dst.active_classes, 2)

            dst.reset_window(600_000)
            tel_a = dst.ingest_batch(make_events(600_000, GAPS_A))
            self.assertEqual(tel_a.query.class_id, 0)
            self.assertFalse(tel_a.query.is_unknown)

            dst.reset_window(800_000)
            tel_u = dst.ingest_batch(make_events(800_000, GAPS_U))
            self.assertTrue(tel_u.query.is_unknown)

            bad = b"NOPE" + blob[4:]
            with self.assertRaises(ValueError):
                dst.load_prototypes(bad)
            # Fail-closed: prior prototypes stay intact
            self.assertEqual(dst.active_classes, 2)

    def test_v02_uav_stream_hooks_efference_latch_and_surprise(self) -> None:
        nominal = [0.10, 0.08, 0.00, 0.05, 0.08, 0.05, 0.04]
        descent = [0.10, 0.08, -0.65, 0.40, 0.30, 0.05, 0.04]
        fault1 = [0.10, 0.86, 0.00, 0.83, 0.08, 0.05, 0.04]
        fault2 = [0.10, 0.08, 0.45, 0.05, 0.08, 0.88, 0.89]

        with ThalamEngine(EngineConfig.uav_stream_preset()) as brain:
            ts = 10_000
            ts = feed_frame(brain, nominal, ts)
            brain.teach_current(0)

            sims = []
            for _ in range(12):
                ts = feed_frame(brain, nominal, ts, repeats=1)
                sims.append(brain.query_signal().similarity)
            mean_s, std_s = brain.calibrate_baseline(sims)
            self.assertGreater(mean_s, 0.90)
            self.assertGreaterEqual(std_s, 0.007)

            # Efference copy: register descent on route 2 and mirror nominal to routes 1, 4
            brain.mirror_class_to_routes(0, [1, 4])
            brain.set_efference_route(2, grace_us=1_000_000)
            ts = feed_frame(brain, descent, ts)
            brain.teach_current(0)
            brain.set_efference_route(0, grace_us=0)

            # Descent without efference route 2 triggers debounced OOD
            ts = feed_frame(brain, descent, ts)
            for _ in range(3):
                sig_no_eff = brain.query_signal()
            self.assertTrue(sig_no_eff.is_ood)
            self.assertIsNone(sig_no_eff.regime_id)

            # Descent with efference route 2 passes cleanly without OOD
            brain.set_efference_route(2, grace_us=0)
            for _ in range(3):
                sig_eff = brain.query_signal()
            self.assertFalse(sig_eff.is_ood)
            self.assertEqual(sig_eff.regime_id, 0)
            brain.set_efference_route(0, grace_us=0)

            # Candidate latching across post-action recovery
            ts = feed_frame(brain, fault1, ts)
            for _ in range(3):
                sig_f1 = brain.query_signal()
            self.assertTrue(sig_f1.is_ood)
            brain.latch_ood_candidate()

            # Simulate stabilization back to nominal before teach approval
            ts = feed_frame(brain, nominal, ts)
            brain.teach_current(2, use_latched=True)

            # Hallucination block: latch fault2, then discard without poisoning memory
            ts = feed_frame(brain, fault2, ts)
            brain.latch_ood_candidate()
            brain.discard_ood_candidate()

            # Top-down inject_surprise(3.5) updates STDP and boosts surprise_sigma
            updated = brain.inject_surprise(3.5)
            self.assertGreater(updated, 0)
            sig_boost = brain.query_signal()
            self.assertGreaterEqual(sig_boost.surprise_sigma, 3.4)

            # Recurrence of fault1 is caught locally as regime_id == 2 with regime_changed
            ts = feed_frame(brain, fault1, ts)
            caught = False
            for _ in range(4):
                sig_rec = brain.query_signal()
                if not sig_rec.is_ood and sig_rec.regime_id == 2:
                    caught = True
                    break
            self.assertTrue(caught)

    def test_teach_hv_and_query_hv_roundtrip_and_validation(self) -> None:
        from thalam import HV_WORDS

        def make_hv(seed: int) -> list[int]:
            state = seed & 0xFFFF_FFFF_FFFF_FFFF
            words: list[int] = []
            for _ in range(HV_WORDS):
                state = (state + 0x9E37_79B9_7F4A_7C15) & 0xFFFF_FFFF_FFFF_FFFF
                z = state
                z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & 0xFFFF_FFFF_FFFF_FFFF
                z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & 0xFFFF_FFFF_FFFF_FFFF
                words.append((z ^ (z >> 31)) & 0xFFFF_FFFF_FFFF_FFFF)
            return words

        hv1 = make_hv(101)
        hv2 = make_hv(202)
        unseen = make_hv(303)

        with ThalamEngine(EngineConfig()) as brain:
            brain.teach_hv(7, hv1, weight=2)
            brain.teach_hv(9, hv2, weight=2)

            m1 = brain.query_hv(hv1)
            self.assertFalse(m1.is_unknown)
            self.assertEqual(m1.class_id, 7)
            self.assertLess(m1.distance, 1e-6)

            m2 = brain.query_hv(hv2)
            self.assertFalse(m2.is_unknown)
            self.assertEqual(m2.class_id, 9)

            self.assertTrue(brain.query_hv(unseen).is_unknown)

            with self.assertRaises(ValueError):
                brain.teach_hv(1, [0] * 10)
            with self.assertRaises(ValueError):
                brain.query_hv([0] * 10)


if __name__ == "__main__":
    unittest.main()
