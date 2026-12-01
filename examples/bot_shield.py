#!/usr/bin/env python3
"""Human vs. Bot Click/API Reflex Shield showcase for Thalam (Python bindings).

Demonstrates:
1. Teaching 1 organic human checkout burst (< 1 us teach, zero dataset, zero GPU).
2. Passing messy real-human jitter (+/-10%) while catching a throttled stealth bot
   running at the exact same 8.0 req/sec (fooling a naive rate limiter).
3. Instant 1-shot self-immunization via `latch_ood_candidate()` + `teach_latched()`
   so the very next botnet hit is named `Botnet-A` with zero retraining or redeploy.

Run from the repository root:
  cargo build --release -p thalam-ffi && python3 examples/bot_shield.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Allow running directly from a source checkout before `pip install -e ./python`.
REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_PKG_ROOT = REPO_ROOT / "python"
if str(PYTHON_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_PKG_ROOT))

from thalam import EngineConfig, ThalamEngine  # noqa: E402

CLASS_HUMAN = 1
CLASS_BOTNET_A = 2
EVENT_VALUE = 3.2
OOD_THRESHOLD = 0.36

CHANNELS = [1, 2, 2, 3, 4, 4, 4, 5]

ACTS = [
    {
        "label": "Human #1 (teach)",
        "gaps_us": [25_000, 30_000, 320_000, 290_000, 25_000, 30_000, 280_000],
        "origin_us": 200_000,
    },
    {
        "label": "Human #2 (+/-10%)",
        "gaps_us": [27_000, 28_000, 345_000, 275_000, 27_000, 32_000, 281_000],
        "origin_us": 120_000_000,
    },
    {
        "label": "Stealth Bot #1",
        "gaps_us": [290_000, 280_000, 22_000, 22_000, 175_000, 185_000, 26_000],
        "origin_us": 240_000_000,
    },
    {
        "label": "Botnet-A #2 (+/-8%)",
        "gaps_us": [275_000, 295_000, 24_000, 21_000, 168_000, 181_000, 28_000],
        "origin_us": 360_000_000,
    },
]


def offsets_from_gaps(gaps_us: list[int]) -> list[int]:
    acc = 0
    offsets = [0]
    for gap in gaps_us:
        acc += gap
        offsets.append(acc)
    return offsets


def replay_burst(brain: ThalamEngine, origin_us: int, offsets: list[int]) -> float:
    batch = [(ch, EVENT_VALUE, origin_us + off) for ch, off in zip(CHANNELS, offsets)]
    t0 = time.perf_counter()
    brain.reset_window(origin_us)
    brain.ingest_batch(batch)
    return (time.perf_counter() - t0) * 1_000_000.0


def main() -> None:
    cfg = EngineConfig(
        fan_out=4,
        plasticity_enabled=False,
        refractory_us=100,
        theta_jump=0.05,
        ood_threshold=OOD_THRESHOLD,
        encoding="isi-chain",
        isi_min_us=15_000,
        isi_max_us=500_000,
    )

    rows: list[tuple[str, float, str, float, str, float]] = []

    with ThalamEngine(cfg) as brain:
        # 1. Enroll Human #1 in 1 shot
        act1 = ACTS[0]
        off1 = offsets_from_gaps(act1["gaps_us"])
        rate1 = 8.0 / (off1[-1] / 1_000_000.0)
        lat1 = replay_burst(brain, act1["origin_us"], off1)
        brain.teach_current(CLASS_HUMAN, weight=2)
        m1 = brain.query_current()
        assert not m1.is_unknown and m1.class_id == CLASS_HUMAN
        rows.append((act1["label"], rate1, "ALLOW (200 OK)", m1.distance, "LEARNED Human (1-shot)", lat1))

        # 2. Real Human #2 (+/-10% jitter)
        act2 = ACTS[1]
        off2 = offsets_from_gaps(act2["gaps_us"])
        rate2 = 8.0 / (off2[-1] / 1_000_000.0)
        lat2 = replay_burst(brain, act2["origin_us"], off2)
        m2 = brain.query_current()
        assert not m2.is_unknown and m2.class_id == CLASS_HUMAN and m2.distance < OOD_THRESHOLD
        rows.append((act2["label"], rate2, "ALLOW (200 OK)", m2.distance, "ALLOW -> Human", lat2))

        # 3. Throttled Stealth Bot #1 (identical 8.00 req/s -> bypasses rate limiter)
        act3 = ACTS[2]
        off3 = offsets_from_gaps(act3["gaps_us"])
        rate3 = 8.0 / (off3[-1] / 1_000_000.0)
        lat3 = replay_burst(brain, act3["origin_us"], off3)
        m3 = brain.query_current()
        assert m3.is_unknown and m3.distance > OOD_THRESHOLD
        brain.latch_ood_candidate()
        brain.teach_latched(CLASS_BOTNET_A, weight=2)
        rows.append((act3["label"], rate3, "ALLOW (BYPASSED!)", m3.distance, "BLOCK (5-sigma OOD+Latch)", lat3))

        # 4. Botnet-A Wave #2 (+/-8% randomized sleep jitter)
        act4 = ACTS[3]
        off4 = offsets_from_gaps(act4["gaps_us"])
        rate4 = 8.0 / (off4[-1] / 1_000_000.0)
        lat4 = replay_burst(brain, act4["origin_us"], off4)
        m4 = brain.query_current()
        assert not m4.is_unknown and m4.class_id == CLASS_BOTNET_A and m4.distance < OOD_THRESHOLD
        rows.append((act4["label"], rate4, "ALLOW (BYPASSED!)", m4.distance, "BLOCK -> Botnet-A", lat4))

    print(f"Thalam Python 1-Shot Click & API Reflex Shield (OOD gate d < {OOD_THRESHOLD:.2f})")
    print("=" * 96)
    print(f"{'Session':<21} | {'Rate':>9} | {'Naive Limiter':<18} | {'Dist (d)':>8} | {'Thalam Verdict':<25} | {'Latency'}")
    print("-" * 96)
    for label, rate, rl_verdict, dist, verdict, us in rows:
        print(f"{label:<21} | {rate:>5.2f} /s | {rl_verdict:<18} | {dist:>8.4f} | {verdict:<25} | {us:>7.1f} us")
    print("=" * 96)


if __name__ == "__main__":
    main()
