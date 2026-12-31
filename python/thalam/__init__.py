"""Python wrapper for Thalam (pure-Rust SIMD-accelerated liquid-spiking HDC runtime)."""

from __future__ import annotations

import ctypes
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

__version__ = "1.0.0"

HV_WORDS = 160

EncodingMode = Literal["phase", "isi-chain", "channel-stream"]


class _CConfig(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint64),
        ("fan_out", ctypes.c_uint32),
        ("exc_ratio", ctypes.c_float),
        ("base_delay_us", ctypes.c_uint32),
        ("delay_jitter_us", ctypes.c_uint32),
        ("ood_threshold", ctypes.c_float),
        ("phase_window_us", ctypes.c_uint64),
        ("decay_interval_us", ctypes.c_uint64),
        ("decay_shift", ctypes.c_uint8),
        ("plasticity_enabled", ctypes.c_uint8),
        ("encoding_mode", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
        ("max_events_per_step", ctypes.c_uint32),
        ("stdp_learning_rate", ctypes.c_float),
        ("refractory_us", ctypes.c_uint64),
        ("theta_jump", ctypes.c_float),
        ("_pad2", ctypes.c_uint32),
        ("isi_min_us", ctypes.c_uint64),
        ("isi_max_us", ctypes.c_uint64),
        ("stream_num_channels", ctypes.c_uint32),
        ("stream_val_min", ctypes.c_float),
        ("stream_val_max", ctypes.c_float),
        ("_pad3", ctypes.c_uint32),
    ]


class _CQueryMatch(ctypes.Structure):
    _fields_ = [
        ("class_id", ctypes.c_uint16),
        ("is_unknown", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
        ("distance", ctypes.c_float),
        ("surprise", ctypes.c_float),
    ]


class _CTelemetry(ctypes.Structure):
    _fields_ = [
        ("spikes_emitted", ctypes.c_uint64),
        ("query", _CQueryMatch),
    ]


class _CTemporalSignal(ctypes.Structure):
    _fields_ = [
        ("timestamp_us", ctypes.c_uint64),
        ("dwell_us", ctypes.c_uint64),
        ("similarity", ctypes.c_float),
        ("distance", ctypes.c_float),
        ("surprise", ctypes.c_float),
        ("surprise_sigma", ctypes.c_float),
        ("class_id", ctypes.c_uint16),
        ("has_regime", ctypes.c_uint8),
        ("is_unknown_ood", ctypes.c_uint8),
        ("regime_changed", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


@dataclass(frozen=True)
class EngineConfig:
    """Configuration for ``ThalamEngine``."""

    seed: int = 0x5EED_CAFE_BABE_0001
    fan_out: int = 4
    exc_ratio: float = 0.80
    base_delay_us: int = 600
    delay_jitter_us: int = 400
    ood_threshold: float = 0.470
    phase_window_us: int = 100_000
    decay_interval_us: int = 15_000
    decay_shift: int = 3
    max_events_per_step: int = 128
    stdp_learning_rate: float = 0.08
    plasticity_enabled: bool = True
    refractory_us: int = 2_000
    theta_jump: float = 0.35
    encoding: EncodingMode = "phase"
    isi_min_us: int = 1_500
    isi_max_us: int = 10_000
    stream_num_channels: int = 7
    stream_val_min: float = -1.0
    stream_val_max: float = 1.2

    @classmethod
    def temporal_rhythm_preset(cls) -> EngineConfig:
        """Frozen v2 preset for order-sensitive inter-spike interval classification."""
        return cls(
            fan_out=4,
            plasticity_enabled=False,
            refractory_us=100,
            theta_jump=0.05,
            ood_threshold=0.36,
            encoding="isi-chain",
            isi_min_us=1_500,
            isi_max_us=10_000,
        )

    @classmethod
    def uav_stream_preset(
        cls,
        num_channels: int = 7,
        val_min: float = -1.0,
        val_max: float = 1.2,
    ) -> EngineConfig:
        """Preset for multi-channel continuous telemetry streams with efference routing."""
        return cls(
            fan_out=4,
            plasticity_enabled=False,
            encoding="channel-stream",
            stream_num_channels=num_channels,
            stream_val_min=val_min,
            stream_val_max=val_max,
        )

    def _to_c(self) -> _CConfig:
        if self.encoding == "isi-chain":
            enc_mode = 1
        elif self.encoding == "channel-stream":
            enc_mode = 2
        else:
            enc_mode = 0

        return _CConfig(
            seed=self.seed,
            fan_out=self.fan_out,
            exc_ratio=self.exc_ratio,
            base_delay_us=self.base_delay_us,
            delay_jitter_us=self.delay_jitter_us,
            ood_threshold=self.ood_threshold,
            phase_window_us=self.phase_window_us,
            decay_interval_us=self.decay_interval_us,
            decay_shift=self.decay_shift,
            plasticity_enabled=1 if self.plasticity_enabled else 0,
            encoding_mode=enc_mode,
            _pad=0,
            max_events_per_step=self.max_events_per_step,
            stdp_learning_rate=self.stdp_learning_rate,
            refractory_us=self.refractory_us,
            theta_jump=self.theta_jump,
            _pad2=0,
            isi_min_us=self.isi_min_us,
            isi_max_us=self.isi_max_us,
            stream_num_channels=self.stream_num_channels,
            stream_val_min=self.stream_val_min,
            stream_val_max=self.stream_val_max,
            _pad3=0,
        )


@dataclass(frozen=True)
class QueryMatch:
    class_id: int
    distance: float
    is_unknown: bool
    surprise: float


@dataclass(frozen=True)
class StepTelemetry:
    spikes_emitted: int
    query: QueryMatch


@dataclass(frozen=True)
class TemporalSignal:
    """Debounced System-0 -> System-1 regime & anomaly signal (``v0.2.0``)."""

    timestamp_us: int
    regime_id: int | None
    class_id: int
    similarity: float
    distance: float
    surprise: float
    surprise_sigma: float
    is_ood: bool
    regime_changed: bool
    dwell_us: int


def _lib_filename() -> str:
    if sys.platform == "darwin":
        return "libthalam_ffi.dylib"
    if sys.platform == "win32":
        return "thalam_ffi.dll"
    return "libthalam_ffi.so"


def _resolve_library_path(explicit_path: str | Path | None = None) -> Path:
    if explicit_path is not None:
        return Path(explicit_path)
    env_path = os.environ.get("THALAM_LIB_PATH")
    if env_path:
        return Path(env_path)

    name = _lib_filename()
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    candidates = [
        pkg_dir / name,
        repo_root / "target" / "release" / name,
        repo_root / "target" / "debug" / name,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find {name}. Build it with `cargo build --release -p thalam-ffi` "
        "or set THALAM_LIB_PATH."
    )


_CACHED_LIB: ctypes.CDLL | None = None


def _load_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    global _CACHED_LIB
    if _CACHED_LIB is not None and lib_path is None:
        return _CACHED_LIB

    path = _resolve_library_path(lib_path)
    lib = ctypes.CDLL(str(path))

    lib.thalam_default_config.argtypes = []
    lib.thalam_default_config.restype = _CConfig

    lib.thalam_new.argtypes = [ctypes.POINTER(_CConfig)]
    lib.thalam_new.restype = ctypes.c_void_p

    lib.thalam_free.argtypes = [ctypes.c_void_p]
    lib.thalam_free.restype = None

    lib.thalam_reset_window.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.thalam_reset_window.restype = ctypes.c_int32

    lib.thalam_ingest_event.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.POINTER(_CTelemetry),
    ]
    lib.thalam_ingest_event.restype = ctypes.c_int32

    lib.thalam_ingest_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.POINTER(_CTelemetry),
    ]
    lib.thalam_ingest_batch.restype = ctypes.c_int32

    lib.thalam_teach_current.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint8]
    lib.thalam_teach_current.restype = ctypes.c_int32

    lib.thalam_query_current.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CQueryMatch)]
    lib.thalam_query_current.restype = ctypes.c_int32

    lib.thalam_teach_hv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_uint8,
    ]
    lib.thalam_teach_hv.restype = ctypes.c_int32

    lib.thalam_query_hv.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.POINTER(_CQueryMatch),
    ]
    lib.thalam_query_hv.restype = ctypes.c_int32

    lib.thalam_query_signal.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CTemporalSignal)]
    lib.thalam_query_signal.restype = ctypes.c_int32

    lib.thalam_inject_surprise.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.thalam_inject_surprise.restype = ctypes.c_int64

    lib.thalam_latch_ood_candidate.argtypes = [ctypes.c_void_p]
    lib.thalam_latch_ood_candidate.restype = ctypes.c_int32

    lib.thalam_discard_ood_candidate.argtypes = [ctypes.c_void_p]
    lib.thalam_discard_ood_candidate.restype = ctypes.c_int32

    lib.thalam_teach_latched.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint8]
    lib.thalam_teach_latched.restype = ctypes.c_int32

    lib.thalam_set_efference_route.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.c_uint64,
    ]
    lib.thalam_set_efference_route.restype = ctypes.c_int32

    lib.thalam_mirror_class_to_routes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_uint64,
    ]
    lib.thalam_mirror_class_to_routes.restype = ctypes.c_int64

    lib.thalam_calibrate_baseline.argtypes = [
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.thalam_calibrate_baseline.restype = ctypes.c_int32

    lib.thalam_forget_class.argtypes = [ctypes.c_void_p, ctypes.c_uint16]
    lib.thalam_forget_class.restype = ctypes.c_int32

    lib.thalam_set_ood_threshold.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.thalam_set_ood_threshold.restype = ctypes.c_int32

    lib.thalam_prototypes_encoded_size.argtypes = [ctypes.c_void_p]
    lib.thalam_prototypes_encoded_size.restype = ctypes.c_size_t

    lib.thalam_save_prototypes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.thalam_save_prototypes.restype = ctypes.c_int32

    lib.thalam_load_prototypes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
    ]
    lib.thalam_load_prototypes.restype = ctypes.c_int32

    lib.thalam_query_distances.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(_CQueryMatch),
    ]
    lib.thalam_query_distances.restype = ctypes.c_int32

    lib.thalam_corrupt_prototypes.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_uint64]
    lib.thalam_corrupt_prototypes.restype = ctypes.c_int32

    lib.thalam_clear_memory.argtypes = [ctypes.c_void_p]
    lib.thalam_clear_memory.restype = ctypes.c_int32

    lib.thalam_active_classes.argtypes = [ctypes.c_void_p]
    lib.thalam_active_classes.restype = ctypes.c_size_t

    lib.thalam_total_spikes.argtypes = [ctypes.c_void_p]
    lib.thalam_total_spikes.restype = ctypes.c_uint64

    if lib_path is None:
        _CACHED_LIB = lib
    return lib


class ThalamEngine:
    """Closed-loop Thalam runtime (`128` neurons, `16` classes, `32` time levels)."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        *,
        lib_path: str | Path | None = None,
    ) -> None:
        self._lib = _load_lib(lib_path)
        cfg = (config or EngineConfig())._to_c()
        handle = self._lib.thalam_new(ctypes.byref(cfg))
        if not handle:
            raise RuntimeError("thalam_new returned null handle")
        self._handle: int | None = handle

    def _require_handle(self) -> int:
        if self._handle is None:
            raise RuntimeError("ThalamEngine has already been closed")
        return self._handle

    def close(self) -> None:
        if self._handle is not None:
            self._lib.thalam_free(self._handle)
            self._handle = None

    def __enter__(self) -> ThalamEngine:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def reset_window(self, t_us: int) -> None:
        rc = self._lib.thalam_reset_window(self._require_handle(), int(t_us))
        if rc != 0:
            raise RuntimeError(f"thalam_reset_window failed with code {rc}")

    def ingest_event(self, channel: int, value: float, now_us: int) -> StepTelemetry:
        out = _CTelemetry()
        rc = self._lib.thalam_ingest_event(
            self._require_handle(),
            int(channel),
            float(value),
            int(now_us),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"thalam_ingest_event failed with code {rc}")
        return _convert_telemetry(out)

    def ingest_batch(self, events: Sequence[tuple[int, float, int]]) -> StepTelemetry:
        """Ingest a sequence of ``(channel, value, timestamp_us)`` tuples in one FFI call."""
        n = len(events)
        channels = (ctypes.c_uint32 * n)()
        values = (ctypes.c_float * n)()
        timestamps = (ctypes.c_uint64 * n)()
        for i, (ch, val, ts) in enumerate(events):
            channels[i] = int(ch)
            values[i] = float(val)
            timestamps[i] = int(ts)

        out = _CTelemetry()
        rc = self._lib.thalam_ingest_batch(
            self._require_handle(),
            channels,
            values,
            timestamps,
            n,
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"thalam_ingest_batch failed with code {rc}")
        return _convert_telemetry(out)

    def teach_current(self, class_id: int, weight: int = 2, *, use_latched: bool = False) -> None:
        if use_latched:
            self.teach_latched(class_id, weight)
            return
        rc = self._lib.thalam_teach_current(self._require_handle(), int(class_id), int(weight))
        if rc != 0:
            raise RuntimeError(f"thalam_teach_current failed with code {rc}")

    def teach_latched(self, class_id: int, weight: int = 2) -> None:
        rc = self._lib.thalam_teach_latched(self._require_handle(), int(class_id), int(weight))
        if rc != 0:
            raise RuntimeError(f"thalam_teach_latched failed with code {rc}")

    def latch_ood_candidate(self) -> None:
        rc = self._lib.thalam_latch_ood_candidate(self._require_handle())
        if rc != 0:
            raise RuntimeError(f"thalam_latch_ood_candidate failed with code {rc}")

    def discard_ood_candidate(self) -> None:
        rc = self._lib.thalam_discard_ood_candidate(self._require_handle())
        if rc != 0:
            raise RuntimeError(f"thalam_discard_ood_candidate failed with code {rc}")

    def inject_surprise(self, boost: float) -> int:
        updated = int(self._lib.thalam_inject_surprise(self._require_handle(), float(boost)))
        if updated < 0:
            raise RuntimeError(f"thalam_inject_surprise failed with code {updated}")
        return updated

    def set_efference_route(self, route_id: int, grace_us: int = 1_000_000) -> None:
        rc = self._lib.thalam_set_efference_route(
            self._require_handle(), int(route_id), int(grace_us)
        )
        if rc != 0:
            raise RuntimeError(f"thalam_set_efference_route failed with code {rc}")

    def mirror_class_to_routes(self, class_id: int, route_ids: Sequence[int]) -> int:
        mask = 0
        for r in route_ids:
            mask |= 1 << (int(r) & 63)
        updated = int(
            self._lib.thalam_mirror_class_to_routes(self._require_handle(), int(class_id), mask)
        )
        if updated < 0:
            raise RuntimeError(f"thalam_mirror_class_to_routes failed with code {updated}")
        return updated

    def calibrate_baseline(
        self,
        similarities_or_mean: Sequence[float] | float,
        std_similarity: float | None = None,
    ) -> tuple[float, float]:
        """Calibrate ``(mean_similarity, std_similarity)`` from either a sample list or explicit scalars."""
        if isinstance(similarities_or_mean, (int, float)):
            mean_sim = float(similarities_or_mean)
            std_sim = 0.007 if std_similarity is None else float(std_similarity)
        else:
            vals = [float(x) for x in similarities_or_mean]
            if not vals:
                mean_sim = 0.975
                std_sim = 0.007
            else:
                mean_sim = sum(vals) / len(vals)
                if len(vals) >= 2:
                    var = sum((x - mean_sim) ** 2 for x in vals) / len(vals)
                    std_sim = max(math.sqrt(var), 0.007)
                else:
                    std_sim = 0.007

        rc = self._lib.thalam_calibrate_baseline(self._require_handle(), mean_sim, std_sim)
        if rc != 0:
            raise RuntimeError(f"thalam_calibrate_baseline failed with code {rc}")
        return mean_sim, std_sim

    def forget_class(self, class_id: int) -> None:
        rc = self._lib.thalam_forget_class(self._require_handle(), int(class_id))
        if rc != 0:
            raise RuntimeError(f"thalam_forget_class failed with code {rc}")

    def set_ood_threshold(self, ood_threshold: float) -> None:
        rc = self._lib.thalam_set_ood_threshold(self._require_handle(), float(ood_threshold))
        if rc != 0:
            raise RuntimeError(f"thalam_set_ood_threshold failed with code {rc}")

    def save_prototypes(self) -> bytes:
        handle = self._require_handle()
        size = int(self._lib.thalam_prototypes_encoded_size(handle))
        buf = (ctypes.c_uint8 * size)()
        written = ctypes.c_size_t(0)
        rc = self._lib.thalam_save_prototypes(handle, buf, size, ctypes.byref(written))
        if rc != 0:
            raise RuntimeError(f"thalam_save_prototypes failed with code {rc}")
        return bytes(buf[: written.value])

    def load_prototypes(self, blob: bytes | bytearray | memoryview) -> int:
        handle = self._require_handle()
        raw = bytes(blob)
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        rc = int(self._lib.thalam_load_prototypes(handle, buf, len(raw)))
        if rc == -2:
            raise ValueError("Invalid or corrupted THLM prototype payload")
        if rc < 0:
            raise RuntimeError(f"thalam_load_prototypes failed with code {rc}")
        return rc

    def teach_hv(self, class_id: int, words: Sequence[int], weight: int = 1) -> None:
        """One-shot teach an external 10,240-bit hypervector (160 ``u64`` words) as ``class_id``."""
        if len(words) != HV_WORDS:
            raise ValueError(f"Expected {HV_WORDS} u64 words, got {len(words)}")
        arr = (ctypes.c_uint64 * HV_WORDS)(*(int(w) & 0xFFFF_FFFF_FFFF_FFFF for w in words))
        rc = self._lib.thalam_teach_hv(
            self._require_handle(), int(class_id), arr, HV_WORDS, int(weight)
        )
        if rc != 0:
            raise RuntimeError(f"thalam_teach_hv failed with code {rc}")

    def query_hv(self, words: Sequence[int]) -> QueryMatch:
        """Query associative memory against an external 10,240-bit hypervector (160 ``u64`` words)."""
        if len(words) != HV_WORDS:
            raise ValueError(f"Expected {HV_WORDS} u64 words, got {len(words)}")
        arr = (ctypes.c_uint64 * HV_WORDS)(*(int(w) & 0xFFFF_FFFF_FFFF_FFFF for w in words))
        out = _CQueryMatch()
        rc = self._lib.thalam_query_hv(
            self._require_handle(), arr, HV_WORDS, ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"thalam_query_hv failed with code {rc}")
        return _convert_match(out)

    def query_current(self) -> QueryMatch:
        out = _CQueryMatch()
        rc = self._lib.thalam_query_current(self._require_handle(), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"thalam_query_current failed with code {rc}")
        return _convert_match(out)

    def query_signal(self) -> TemporalSignal:
        out = _CTemporalSignal()
        rc = self._lib.thalam_query_signal(self._require_handle(), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"thalam_query_signal failed with code {rc}")
        return _convert_temporal_signal(out)

    def query_distances(self, max_classes: int = 16) -> tuple[QueryMatch, list[float]]:
        buf = (ctypes.c_float * max_classes)()
        out = _CQueryMatch()
        rc = self._lib.thalam_query_distances(
            self._require_handle(),
            buf,
            max_classes,
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"thalam_query_distances failed with code {rc}")
        return _convert_match(out), [float(buf[i]) for i in range(max_classes)]

    def corrupt_prototypes(self, flip_ratio: float, seed: int = 0xCAFE_BABE) -> None:
        rc = self._lib.thalam_corrupt_prototypes(
            self._require_handle(), float(flip_ratio), int(seed)
        )
        if rc != 0:
            raise RuntimeError(f"thalam_corrupt_prototypes failed with code {rc}")

    def clear_memory(self) -> None:
        rc = self._lib.thalam_clear_memory(self._require_handle())
        if rc != 0:
            raise RuntimeError(f"thalam_clear_memory failed with code {rc}")

    @property
    def active_classes(self) -> int:
        return int(self._lib.thalam_active_classes(self._require_handle()))

    @property
    def total_spikes(self) -> int:
        return int(self._lib.thalam_total_spikes(self._require_handle()))


def _convert_match(m: _CQueryMatch) -> QueryMatch:
    return QueryMatch(
        class_id=int(m.class_id),
        distance=float(m.distance),
        is_unknown=bool(m.is_unknown),
        surprise=float(m.surprise),
    )


def _convert_telemetry(t: _CTelemetry) -> StepTelemetry:
    return StepTelemetry(
        spikes_emitted=int(t.spikes_emitted),
        query=_convert_match(t.query),
    )


def _convert_temporal_signal(s: _CTemporalSignal) -> TemporalSignal:
    is_ood = bool(s.is_unknown_ood)
    has_regime = bool(s.has_regime)
    return TemporalSignal(
        timestamp_us=int(s.timestamp_us),
        regime_id=None if (is_ood or not has_regime) else int(s.class_id),
        class_id=int(s.class_id),
        similarity=float(s.similarity),
        distance=float(s.distance),
        surprise=float(s.surprise),
        surprise_sigma=float(s.surprise_sigma),
        is_ood=is_ood,
        regime_changed=bool(s.regime_changed),
        dwell_us=int(s.dwell_us),
    )


__all__ = [
    "HV_WORDS",
    "EncodingMode",
    "EngineConfig",
    "QueryMatch",
    "StepTelemetry",
    "TemporalSignal",
    "ThalamEngine",
    "__version__",
]
