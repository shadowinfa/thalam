#!/usr/bin/env python3
"""Synthetic 4-trace checkout rhythm demo for Thalam (Python bindings).

Each hard-coded trace delivers 8 checkout events across ~1.00 second (~8 events/sec)
in the exact same order, evaluated against a fixed normalised Hamming distance
threshold of 0.36:
1. Teach one 8-event checkout rhythm once (`Class 1: Checkout`).
2. Vary the inter-event timing (+/-10%) and confirm `d < 0.36` recognises `Checkout`.
3. Keep the same 1.00 s span (~8.00 events/s) but shift the pauses to different steps;
   Thalam flags `d >= 0.36` as unfamiliar, then labels it once as `Botnet-A`.
4. Replay a +/-8% variation of that shifted rhythm and confirm `Botnet-A` is recognised.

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

CLASS_CHECKOUT = 1
CLASS_BOTNET_A = 2
EVENT_VALUE = 3.2
HAMMING_THRESHOLD = 0.36

CHANNELS = [1, 2, 2, 3, 4, 4, 4, 5]

ACTS = [
    {
        "label": "Checkout #1 (teach)",
        "gaps_us": [25_000, 30_000, 320_000, 290_000, 25_000, 30_000, 280_000],
        "origin_us": 200_000,
    },
    {
        "label": "Checkout #2 (+/-10%)",
        "gaps_us": [27_000, 28_000, 345_000, 275_000, 27_000, 32_000, 281_000],
        "origin_us": 120_000_000,
    },
    {
        "label": "Shifted rhythm #1",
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


def fmt_dist(val: float | None) -> str:
    return "-" if val is None else f"{val:.4f}"


def main() -> None:
    cfg = EngineConfig(
        fan_out=4,
        plasticity_enabled=False,
        refractory_us=100,
        theta_jump=0.05,
        ood_threshold=HAMMING_THRESHOLD,
        encoding="isi-chain",
        isi_min_us=15_000,
        isi_max_us=500_000,
    )

    rows: list[tuple[str, int, float, float | None, float | None, str, float]] = []

    with ThalamEngine(cfg) as brain:
        # 1. Teach Checkout #1 in 1 shot
        act1 = ACTS[0]
        off1 = offsets_from_gaps(act1["gaps_us"])
        span1 = off1[-1] // 1_000
        rate1 = 8.0 / (off1[-1] / 1_000_000.0)
        lat1 = replay_burst(brain, act1["origin_us"], off1)
        brain.teach_current(CLASS_CHECKOUT, weight=2)
        m1, d1 = brain.query_distances(max_classes=4)
        assert not m1.is_unknown and m1.class_id == CLASS_CHECKOUT
        rows.append((act1["label"], span1, rate1, d1[CLASS_CHECKOUT], None, "Taught -> Checkout (Class 1)", lat1))

        # 2. Vary timing (+/-10%)
        act2 = ACTS[1]
        off2 = offsets_from_gaps(act2["gaps_us"])
        span2 = off2[-1] // 1_000
        rate2 = 8.0 / (off2[-1] / 1_000_000.0)
        lat2 = replay_burst(brain, act2["origin_us"], off2)
        m2, d2 = brain.query_distances(max_classes=4)
        assert not m2.is_unknown and m2.class_id == CLASS_CHECKOUT and m2.distance < HAMMING_THRESHOLD
        rows.append((act2["label"], span2, rate2, d2[CLASS_CHECKOUT], None, "Recognised: Checkout (d < 0.36)", lat2))

        # 3. Shift pauses to different steps (exact same 8.00 events/s), flag unfamiliar, label Botnet-A
        act3 = ACTS[2]
        off3 = offsets_from_gaps(act3["gaps_us"])
        span3 = off3[-1] // 1_000
        rate3 = 8.0 / (off3[-1] / 1_000_000.0)
        lat3 = replay_burst(brain, act3["origin_us"], off3)
        m3, d3 = brain.query_distances(max_classes=4)
        assert m3.is_unknown and m3.distance >= HAMMING_THRESHOLD
        brain.latch_ood_candidate()
        brain.teach_latched(CLASS_BOTNET_A, weight=2)
        rows.append(
            (
                act3["label"],
                span3,
                rate3,
                d3[CLASS_CHECKOUT],
                None,
                "Unfamiliar (d >= 0.36) -> label Botnet-A",
                lat3,
            )
        )

        # 4. Next pass (+/-8% variation)
        act4 = ACTS[3]
        off4 = offsets_from_gaps(act4["gaps_us"])
        span4 = off4[-1] // 1_000
        rate4 = 8.0 / (off4[-1] / 1_000_000.0)
        lat4 = replay_burst(brain, act4["origin_us"], off4)
        m4, d4 = brain.query_distances(max_classes=4)
        assert not m4.is_unknown and m4.class_id == CLASS_BOTNET_A and m4.distance < HAMMING_THRESHOLD
        rows.append(
            (
                act4["label"],
                span4,
                rate4,
                d4[CLASS_CHECKOUT],
                d4[CLASS_BOTNET_A],
                "Recognised: Botnet-A (d < 0.36)",
                lat4,
            )
        )

    print(f"Thalam Synthetic Checkout Rhythm Demo (8 events in ~1.00 s | threshold d < {HAMMING_THRESHOLD:.2f})")
    print("=" * 117)
    print(
        f"{'Trace':<21} | {'Span':>7} | {'Event Rate':>10} | {'d(Checkout)':>11} | {'d(Botnet-A)':>11} | {'Verdict':<40} | {'Ingest+Query'}"
    )
    print("-" * 117)
    for label, span_ms, rate, dc, db, verdict, us in rows:
        print(
            f"{label:<21} | {span_ms:>4} ms | {rate:>6.2f} /s | {fmt_dist(dc):>11} | {fmt_dist(db):>11} | {verdict:<40} | {us:>8.1f} us"
        )
    print("=" * 117)


if __name__ == "__main__":
    main()
