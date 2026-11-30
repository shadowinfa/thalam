#ifndef THALAM_H
#define THALAM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ThalamHandle ThalamHandle;

typedef struct ThalamConfig {
    uint64_t seed;
    uint32_t fan_out;
    float exc_ratio;
    uint32_t base_delay_us;
    uint32_t delay_jitter_us;
    float ood_threshold;
    uint64_t phase_window_us;
    uint64_t decay_interval_us;
    uint8_t decay_shift;
    uint8_t plasticity_enabled;
    uint8_t encoding_mode; /* 0 = PhaseWindow, 1 = LogIsiChain, 2 = ChannelStream */
    uint8_t _pad;
    uint32_t max_events_per_step;
    float stdp_learning_rate;
    uint64_t refractory_us;
    float theta_jump;
    uint32_t _pad2;
    uint64_t isi_min_us;
    uint64_t isi_max_us;
    uint32_t stream_num_channels;
    float stream_val_min;
    float stream_val_max;
    uint32_t _pad3;
} ThalamConfig;

typedef struct ThalamQueryMatch {
    uint16_t class_id;
    uint8_t is_unknown;
    uint8_t _pad;
    float distance;
    float surprise;
} ThalamQueryMatch;

typedef struct ThalamTelemetry {
    uint64_t spikes_emitted;
    ThalamQueryMatch query;
} ThalamTelemetry;

typedef struct ThalamTemporalSignal {
    uint64_t timestamp_us;
    uint64_t dwell_us;
    float similarity;
    float distance;
    float surprise;
    float surprise_sigma;
    uint16_t class_id;
    uint8_t has_regime;
    uint8_t is_unknown_ood;
    uint8_t regime_changed;
    uint8_t _pad[3];
} ThalamTemporalSignal;

ThalamConfig thalam_default_config(void);
ThalamHandle* thalam_new(const ThalamConfig* cfg);
void thalam_free(ThalamHandle* handle);
int32_t thalam_reset_window(ThalamHandle* handle, uint64_t t_us);
int32_t thalam_ingest_event(ThalamHandle* handle, uint32_t channel, float value, uint64_t now_us, ThalamTelemetry* out);
int32_t thalam_ingest_batch(ThalamHandle* handle, const uint32_t* channels, const float* values, const uint64_t* timestamps_us, size_t len, ThalamTelemetry* out);
int32_t thalam_teach_current(ThalamHandle* handle, uint16_t class_id, uint8_t weight);
int32_t thalam_query_current(const ThalamHandle* handle, ThalamQueryMatch* out);
int32_t thalam_query_signal(ThalamHandle* handle, ThalamTemporalSignal* out);
int64_t thalam_inject_surprise(ThalamHandle* handle, float boost);
int32_t thalam_latch_ood_candidate(ThalamHandle* handle);
int32_t thalam_discard_ood_candidate(ThalamHandle* handle);
int32_t thalam_teach_latched(ThalamHandle* handle, uint16_t class_id, uint8_t weight);
int32_t thalam_set_efference_route(ThalamHandle* handle, uint8_t route_id, uint64_t grace_us);
int64_t thalam_mirror_class_to_routes(ThalamHandle* handle, uint16_t class_id, uint64_t extra_routes_mask);
int32_t thalam_calibrate_baseline(ThalamHandle* handle, float mean_similarity, float std_similarity);
int32_t thalam_forget_class(ThalamHandle* handle, uint16_t class_id);
int32_t thalam_set_ood_threshold(ThalamHandle* handle, float ood_threshold);
size_t thalam_prototypes_encoded_size(const ThalamHandle* handle);
int32_t thalam_save_prototypes(const ThalamHandle* handle, uint8_t* out_buf, size_t cap, size_t* out_written);
int32_t thalam_load_prototypes(ThalamHandle* handle, const uint8_t* src_buf, size_t len);
int32_t thalam_query_distances(const ThalamHandle* handle, float* out_distances, size_t max_len, ThalamQueryMatch* out_match);
int32_t thalam_corrupt_prototypes(ThalamHandle* handle, float flip_ratio, uint64_t seed);
int32_t thalam_clear_memory(ThalamHandle* handle);
size_t thalam_active_classes(const ThalamHandle* handle);
uint64_t thalam_total_spikes(const ThalamHandle* handle);

#ifdef __cplusplus
}
#endif

#endif /* THALAM_H */
