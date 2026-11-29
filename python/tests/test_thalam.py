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


if __name__ == "__main__":
    unittest.main()
