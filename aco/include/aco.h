#ifndef ACO_H
#define ACO_H

#include "aco-row.h"

#if defined(_WIN32) && defined(ACO_SHARED)
#if defined(ACO_BUILD)
#define ACO_API __declspec(dllexport)
#else
#define ACO_API __declspec(dllimport)
#endif
#elif defined(__GNUC__)
#define ACO_API __attribute__((visibility("default")))
#else
#define ACO_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// All calls are synchronous, stateless and host-only. Buffers belong to the
// caller, must not overlap, and must remain stable for the duration of a call.
// Each input covers one request, generation and attention layer or group.
enum aco_status_v1 {
    ACO_OK = 0,
    ACO_INVALID = 1,
    ACO_PIN_OVERFLOW = 2,
    ACO_NO_SPACE = 3,
    ACO_STALE = 4,
    ACO_MISSING_ROW = 5,
    ACO_UNAVAILABLE = 6,
};

enum aco_page_flags_v1 {
    ACO_RESIDENT  = 1u << 0,
    ACO_PREVIOUS  = 1u << 1, // in the last published target
    ACO_OBSERVED  = 1u << 2, // completed attention evidence
    ACO_RECENT    = 1u << 3,
    ACO_STRUCTURE = 1u << 4,
    ACO_PINNED    = 1u << 5, // current, anchor, shared, in flight or speculative
};

typedef struct aco_page_v1 {
    uint64_t id; // opaque, unique and nonzero, never a reusable GPU slot
    uint64_t age, recency;
    uint64_t attention_ema, recent_peak, reuse_count;
    uint64_t dirty_cost, fault_cost;
    uint32_t flags;
    uint32_t reserved; // zero
} aco_page_v1;

typedef struct aco_snapshot_v1 {
    uint64_t epoch;    // nonzero, must still match when committing
    uint64_t write_id; // zero if no active write
    const aco_page_v1 * pages;
    uint32_t page_count, capacity_pages;
    const uint64_t * summary_ids;
    const uint64_t * exploration_ids;
    uint32_t summary_count, exploration_count;
} aco_snapshot_v1;

typedef struct aco_plan_v1 {
    uint64_t * target;
    uint64_t * victims;
    uint32_t target_capacity, victim_capacity;
    uint32_t target_count, victim_count;
    uint64_t epoch;
} aco_plan_v1;

// Reports required counts on ACO_NO_SPACE. Neither array is modified on
// failure. The target is a policy decision, never permission to reuse a slot.
ACO_API int32_t aco_plan_dense_v1(const aco_snapshot_v1 * snapshot, aco_plan_v1 * plan);

typedef struct aco_selection_v1 {
    uint64_t generation;
    int32_t index; // index in bindings, -1 for intentional padding
    uint32_t reserved;
} aco_selection_v1;

typedef struct aco_binding_v1 {
    uint64_t generation; // invalidate on reuse, edits or rollback
    int32_t hot, cold;   // -1 when absent
} aco_binding_v1;

// Resolve an already expanded model selection in original query order.
// No top-k, deduplication, copying of KV data or implicit missing-row mask.
// refs has count entries and is untouched on error.
ACO_API int32_t aco_resolve_rows_v1(
        const aco_selection_v1 * selected, uint32_t count,
        const aco_binding_v1 * bindings, uint32_t binding_count,
        uint32_t hot_rows, uint32_t cold_rows, int32_t * refs);

#ifdef __cplusplus
}
#endif
#endif
