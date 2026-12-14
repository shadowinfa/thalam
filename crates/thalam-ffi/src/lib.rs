//! C ABI FFI layer for `thalam-engine` (consumed by Python `ctypes`, C, C++, Go, etc.).

use core::slice;
use thalam_engine::{EngineConfig, TemporalEncoding, TemporalSignal, ThalamEngine};
use thalam_memory::QueryMatch;

type FfiEngine = ThalamEngine<128, 1024, 512, 16, 32>;

/// Opaque handle owning a heap-allocated `ThalamEngine`.
pub struct ThalamHandle {
    engine: Box<FfiEngine>,
}

/// C-compatible configuration struct.
///
/// `encoding_mode`:
/// - `0` = `PhaseWindow`
/// - `1` = `LogIsiChain { isi_min_us, isi_max_us }`
/// - `2` = `ChannelStream { num_channels, val_min, val_max }`
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ThalamConfig {
    pub seed: u64,
    pub fan_out: u32,
    pub exc_ratio: f32,
    pub base_delay_us: u32,
    pub delay_jitter_us: u32,
    pub ood_threshold: f32,
    pub phase_window_us: u64,
    pub decay_interval_us: u64,
    pub decay_shift: u8,
    pub plasticity_enabled: u8,
    pub encoding_mode: u8,
    pub _pad: u8,
    pub max_events_per_step: u32,
    pub stdp_learning_rate: f32,
    pub refractory_us: u64,
    pub theta_jump: f32,
    pub _pad2: u32,
    pub isi_min_us: u64,
    pub isi_max_us: u64,
    pub stream_num_channels: u32,
    pub stream_val_min: f32,
    pub stream_val_max: f32,
    pub _pad3: u32,
}

/// C-compatible associative memory query match.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ThalamQueryMatch {
    pub class_id: u16,
    pub is_unknown: u8,
    pub _pad: u8,
    pub distance: f32,
    pub surprise: f32,
}

impl From<QueryMatch> for ThalamQueryMatch {
    fn from(q: QueryMatch) -> Self {
        Self {
            class_id: q.class_id,
            is_unknown: u8::from(q.is_unknown),
            _pad: 0,
            distance: q.distance,
            surprise: q.surprise,
        }
    }
}

/// C-compatible telemetry returned by `thalam_ingest_event` / `thalam_ingest_batch`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ThalamTelemetry {
    pub spikes_emitted: u64,
    pub query: ThalamQueryMatch,
}

/// C-compatible debounced temporal regime & novelty signal (`v0.2.0`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ThalamTemporalSignal {
    pub timestamp_us: u64,
    pub dwell_us: u64,
    pub similarity: f32,
    pub distance: f32,
    pub surprise: f32,
    pub surprise_sigma: f32,
    pub class_id: u16,
    pub has_regime: u8,
    pub is_unknown_ood: u8,
    pub regime_changed: u8,
    pub _pad: [u8; 3],
}

impl From<TemporalSignal> for ThalamTemporalSignal {
    fn from(s: TemporalSignal) -> Self {
        Self {
            timestamp_us: s.timestamp_us,
            dwell_us: s.dwell_us,
            similarity: s.similarity,
            distance: s.distance,
            surprise: s.surprise,
            surprise_sigma: s.surprise_sigma,
            class_id: s.class_id,
            has_regime: u8::from(s.has_regime),
            is_unknown_ood: u8::from(s.is_ood),
            regime_changed: u8::from(s.regime_changed),
            _pad: [0; 3],
        }
    }
}

/// Return default `ThalamConfig` matching `EngineConfig::default()`.
#[unsafe(no_mangle)]
pub extern "C" fn thalam_default_config() -> ThalamConfig {
    let d = EngineConfig::default();
    ThalamConfig {
        seed: d.seed,
        fan_out: d.fan_out as u32,
        exc_ratio: d.exc_ratio,
        base_delay_us: d.base_delay_us,
        delay_jitter_us: d.delay_jitter_us,
        ood_threshold: d.ood_threshold,
        phase_window_us: d.phase_window_us,
        decay_interval_us: d.decay_interval_us,
        decay_shift: d.decay_shift,
        plasticity_enabled: u8::from(d.plasticity_enabled),
        encoding_mode: 0,
        _pad: 0,
        max_events_per_step: d.max_events_per_step as u32,
        stdp_learning_rate: d.stdp_learning_rate,
        refractory_us: d.refractory_us,
        theta_jump: d.theta_jump,
        _pad2: 0,
        isi_min_us: 1_500,
        isi_max_us: 10_000,
        stream_num_channels: 7,
        stream_val_min: -1.0,
        stream_val_max: 1.2,
        _pad3: 0,
    }
}

/// Construct a new `ThalamHandle`. Passing null uses `thalam_default_config()`.
///
/// # Safety
/// If `cfg` is non-null, it must point to a valid initialized `ThalamConfig`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_new(cfg: *const ThalamConfig) -> *mut ThalamHandle {
    let c = if cfg.is_null() {
        thalam_default_config()
    } else {
        // SAFETY: Caller guarantees non-null `cfg` points to a valid `ThalamConfig`.
        unsafe { *cfg }
    };

    let temporal_encoding = match c.encoding_mode {
        1 => TemporalEncoding::LogIsiChain {
            isi_min_us: c.isi_min_us,
            isi_max_us: c.isi_max_us,
        },
        2 => TemporalEncoding::ChannelStream {
            num_channels: c.stream_num_channels as usize,
            val_min: c.stream_val_min,
            val_max: c.stream_val_max,
        },
        _ => TemporalEncoding::PhaseWindow,
    };

    let engine_cfg = EngineConfig {
        seed: c.seed,
        fan_out: c.fan_out as usize,
        exc_ratio: c.exc_ratio,
        base_delay_us: c.base_delay_us,
        delay_jitter_us: c.delay_jitter_us,
        ood_threshold: c.ood_threshold,
        phase_window_us: c.phase_window_us,
        decay_interval_us: c.decay_interval_us,
        decay_shift: c.decay_shift,
        max_events_per_step: c.max_events_per_step as usize,
        stdp_learning_rate: c.stdp_learning_rate,
        plasticity_enabled: c.plasticity_enabled != 0,
        refractory_us: c.refractory_us,
        theta_jump: c.theta_jump,
        temporal_encoding,
    };

    let handle = Box::new(ThalamHandle {
        engine: Box::new(FfiEngine::new(engine_cfg)),
    });
    Box::into_raw(handle)
}

/// Free a `ThalamHandle` created by `thalam_new`. Passing null is a safe no-op.
///
/// # Safety
/// `handle` must be null or a pointer returned by `thalam_new` that has not already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_free(handle: *mut ThalamHandle) {
    if !handle.is_null() {
        // SAFETY: `handle` was created via `Box::into_raw` in `thalam_new`.
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

/// Reset the temporal observation window (keeps learned prototypes and synaptic weights).
///
/// # Safety
/// `handle` must be a valid pointer returned by `thalam_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_reset_window(handle: *mut ThalamHandle, t_us: u64) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    h.engine.reset_window(t_us);
    0
}

/// Ingest a single `(channel, value, now_us)` event. Returns `0` on success, negative on error.
///
/// # Safety
/// `handle` must be valid. If `out` is non-null, it must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_ingest_event(
    handle: *mut ThalamHandle,
    channel: u32,
    value: f32,
    now_us: u64,
    out: *mut ThalamTelemetry,
) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    match h.engine.ingest_event(channel as usize, value, now_us) {
        Ok(tel) => {
            if let Some(dst) = unsafe { out.as_mut() } {
                *dst = ThalamTelemetry {
                    spikes_emitted: tel.spikes_emitted as u64,
                    query: tel.query.into(),
                };
            }
            0
        }
        Err(_) => -2,
    }
}

/// Ingest a contiguous batch of `len` events in a single FFI call.
///
/// Sums `spikes_emitted` across the batch and writes the final event's `QueryMatch` into `out`.
///
/// # Safety
/// `handle` must be valid, and `channels`, `values`, `timestamps_us` must each be readable for
/// `len` elements when `len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_ingest_batch(
    handle: *mut ThalamHandle,
    channels: *const u32,
    values: *const f32,
    timestamps_us: *const u64,
    len: usize,
    out: *mut ThalamTelemetry,
) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    if len == 0 {
        if let Some(dst) = unsafe { out.as_mut() } {
            *dst = ThalamTelemetry {
                spikes_emitted: 0,
                query: h.engine.query_current().into(),
            };
        }
        return 0;
    }
    if channels.is_null() || values.is_null() || timestamps_us.is_null() {
        return -1;
    }

    // SAFETY: Caller guarantees non-null pointers valid for `len` elements.
    let (ch_s, val_s, ts_s) = unsafe {
        (
            slice::from_raw_parts(channels, len),
            slice::from_raw_parts(values, len),
            slice::from_raw_parts(timestamps_us, len),
        )
    };

    let mut total_spikes = 0u64;
    let mut last_query = h.engine.query_current();
    for i in 0..len {
        match h.engine.ingest_event(ch_s[i] as usize, val_s[i], ts_s[i]) {
            Ok(tel) => {
                total_spikes = total_spikes.saturating_add(tel.spikes_emitted as u64);
                last_query = tel.query;
            }
            Err(_) => return -2,
        }
    }

    if let Some(dst) = unsafe { out.as_mut() } {
        *dst = ThalamTelemetry {
            spikes_emitted: total_spikes,
            query: last_query.into(),
        };
    }
    0
}

/// 1-Shot teach the current working-memory hypervector as `class_id`.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_teach_current(
    handle: *mut ThalamHandle,
    class_id: u16,
    weight: u8,
) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    h.engine.teach_current(class_id, weight);
    0
}

/// Query associative memory against the current working-memory snapshot.
///
/// # Safety
/// `handle` and `out` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_query_current(
    handle: *const ThalamHandle,
    out: *mut ThalamQueryMatch,
) -> i32 {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return -1;
    };
    let Some(dst) = (unsafe { out.as_mut() }) else {
        return -1;
    };
    *dst = h.engine.query_current().into();
    0
}

/// 1-Shot teach an external `10,240`-bit hypervector (`160` `u64` words) as `class_id`.
///
/// # Safety
/// `handle` must be valid, and `words_ptr` must point to `words_len` readable `u64`s (`words_len == 160`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_teach_hv(
    handle: *mut ThalamHandle,
    class_id: u16,
    words_ptr: *const u64,
    words_len: usize,
    weight: u8,
) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    if words_ptr.is_null() || words_len != thalam_hv::WORDS {
        return -1;
    }
    let slice = unsafe { slice::from_raw_parts(words_ptr, thalam_hv::WORDS) };
    let mut words = [0u64; thalam_hv::WORDS];
    words.copy_from_slice(slice);
    let hv = thalam_hv::HyperVec { words };
    h.engine.teach_hv(class_id, &hv, weight.max(1));
    0
}

/// Query associative memory against an external `10,240`-bit hypervector (`160` `u64` words).
///
/// # Safety
/// `handle`, `out`, and `words_ptr` (`words_len == 160`) must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_query_hv(
    handle: *const ThalamHandle,
    words_ptr: *const u64,
    words_len: usize,
    out: *mut ThalamQueryMatch,
) -> i32 {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return -1;
    };
    let Some(dst) = (unsafe { out.as_mut() }) else {
        return -1;
    };
    if words_ptr.is_null() || words_len != thalam_hv::WORDS {
        return -1;
    }
    let slice = unsafe { slice::from_raw_parts(words_ptr, thalam_hv::WORDS) };
    let mut words = [0u64; thalam_hv::WORDS];
    words.copy_from_slice(slice);
    let hv = thalam_hv::HyperVec { words };
    *dst = h.engine.query_hv(&hv).into();
    0
}

/// Query associative memory and update debounced regime / OOD / dwell state (`TemporalSignal`).
///
/// # Safety
/// `handle` and `out` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_query_signal(
    handle: *mut ThalamHandle,
    out: *mut ThalamTemporalSignal,
) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    let Some(dst) = (unsafe { out.as_mut() }) else {
        return -1;
    };
    *dst = h.engine.query_signal().into();
    0
}

/// Inject a top-down neuromodulator surprise signal (e.g. `3.5`).
///
/// Returns the number of `sLTC` synapses updated (`>= 0`), or `-1` if `handle` is null.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_inject_surprise(handle: *mut ThalamHandle, boost: f32) -> i64 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    h.engine.inject_surprise(boost) as i64
}

/// Latch the current working-memory hypervector and efference route at anomaly onset.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_latch_ood_candidate(handle: *mut ThalamHandle) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    h.engine.latch_ood_candidate();
    0
}

/// Discard any latched OOD candidate without modifying prototype memory.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_discard_ood_candidate(handle: *mut ThalamHandle) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    h.engine.discard_ood_candidate();
    0
}

/// Compile the latched OOD candidate into `class_id` (falls back to `teach_current` if unlatched).
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_teach_latched(
    handle: *mut ThalamHandle,
    class_id: u16,
    weight: u8,
) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    h.engine.teach_latched(class_id, weight);
    0
}

/// Set the active efference route (`0..64`) and transition grace window in microseconds.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_set_efference_route(
    handle: *mut ThalamHandle,
    route_id: u8,
    grace_us: u64,
) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    h.engine.set_efference_route(route_id, grace_us);
    0
}

/// Mirror `class_id` prototypes across all route bits set in `extra_routes_mask`.
///
/// Returns the number of updated slots (`>= 0`), or `-1` if `handle` is null.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_mirror_class_to_routes(
    handle: *mut ThalamHandle,
    class_id: u16,
    extra_routes_mask: u64,
) -> i64 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    h.engine.mirror_class_to_routes(class_id, extra_routes_mask) as i64
}

/// Calibrate baseline `(mean_similarity, std_similarity)` for $5\sigma$ `surprise_sigma`.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_calibrate_baseline(
    handle: *mut ThalamHandle,
    mean_similarity: f32,
    std_similarity: f32,
) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    h.engine.calibrate_baseline(mean_similarity, std_similarity);
    0
}

/// Remove all prototypes associated with `class_id`.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_forget_class(handle: *mut ThalamHandle, class_id: u16) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    h.engine.forget_class(class_id);
    0
}

/// Update the normalized Hamming OOD threshold at runtime.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_set_ood_threshold(
    handle: *mut ThalamHandle,
    ood_threshold: f32,
) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    h.engine.set_ood_threshold(ood_threshold);
    0
}

/// Return exact byte size required to serialize active prototypes via `thalam_save_prototypes`.
///
/// # Safety
/// `handle` must be valid or null (returns `0` on null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_prototypes_encoded_size(handle: *const ThalamHandle) -> usize {
    match unsafe { handle.as_ref() } {
        Some(h) => h.engine.prototypes_encoded_size(),
        None => 0,
    }
}

/// Serialize active prototypes into `out_buf` (`cap` bytes). Writes bytes written to `out_written`.
///
/// Returns `0` on success, `-1` on invalid pointers, `-2` if `cap` is too small.
///
/// # Safety
/// `handle` must be valid, `out_buf` writable for `cap` bytes, and `out_written` writable if non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_save_prototypes(
    handle: *const ThalamHandle,
    out_buf: *mut u8,
    cap: usize,
    out_written: *mut usize,
) -> i32 {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return -1;
    };
    if out_buf.is_null() {
        return -1;
    }
    // SAFETY: Caller guarantees `out_buf` is writable for `cap` bytes.
    let buf = unsafe { slice::from_raw_parts_mut(out_buf, cap) };
    match h.engine.save_prototypes(buf) {
        Ok(written) => {
            if let Some(dst) = unsafe { out_written.as_mut() } {
                *dst = written;
            }
            0
        }
        Err(_) => -2,
    }
}

/// Deserialize a `THLM` v2 prototype bank snapshot from `src_buf` (`len` bytes).
///
/// Returns loaded slot count (`>= 0`) on success, `-1` on invalid pointers, `-2` on codec error.
///
/// # Safety
/// `handle` must be valid and `src_buf` readable for `len` bytes when `len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_load_prototypes(
    handle: *mut ThalamHandle,
    src_buf: *const u8,
    len: usize,
) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    if src_buf.is_null() {
        return -1;
    }
    // SAFETY: Caller guarantees `src_buf` is readable for `len` bytes.
    let src = unsafe { slice::from_raw_parts(src_buf, len) };
    match h.engine.load_prototypes(src) {
        Ok(count) => i32::try_from(count).unwrap_or(i32::MAX),
        Err(_) => -2,
    }
}

/// Query associative memory and write up to `max_len` per-class distances into `out_distances`.
///
/// # Safety
/// `handle` and `out_match` must be valid; `out_distances` must be writable for `max_len` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_query_distances(
    handle: *const ThalamHandle,
    out_distances: *mut f32,
    max_len: usize,
    out_match: *mut ThalamQueryMatch,
) -> i32 {
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return -1;
    };
    let Some(dst_match) = (unsafe { out_match.as_mut() }) else {
        return -1;
    };
    if max_len > 0 && !out_distances.is_null() {
        // SAFETY: Caller guarantees `out_distances` is writable for `max_len` elements.
        let dists = unsafe { slice::from_raw_parts_mut(out_distances, max_len) };
        *dst_match = h.engine.query_current_with_distances(dists).into();
    } else {
        *dst_match = h.engine.query_current().into();
    }
    0
}

/// Inject bit-flip corruption (`0.0..=1.0`) into all active prototypes for resilience testing.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_corrupt_prototypes(
    handle: *mut ThalamHandle,
    flip_ratio: f32,
    seed: u64,
) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    h.engine.memory.corrupt_all_prototypes(flip_ratio, seed);
    0
}

/// Clear all learned prototypes from associative memory.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_clear_memory(handle: *mut ThalamHandle) -> i32 {
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    h.engine.memory.clear();
    0
}

/// Return number of currently active learned classes.
///
/// # Safety
/// `handle` must be valid or null (returns 0 on null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_active_classes(handle: *const ThalamHandle) -> usize {
    match unsafe { handle.as_ref() } {
        Some(h) => h.engine.memory.active_count(),
        None => 0,
    }
}

/// Return cumulative spikes emitted by the engine.
///
/// # Safety
/// `handle` must be valid or null (returns 0 on null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn thalam_total_spikes(handle: *const ThalamHandle) -> u64 {
    match unsafe { handle.as_ref() } {
        Some(h) => h.engine.total_spikes,
        None => 0,
    }
}
