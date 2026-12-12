#include "aco.h"
#include "llama-kv-policy.h"

#include <algorithm>
#include <vector>

namespace {

bool valid_inputs(const aco_snapshot_v1 & in, const aco_plan_v1 & out) {
    return in.epoch && in.capacity_pages && in.page_count && in.pages &&
        (!in.summary_count || in.summary_ids) && (!in.exploration_count || in.exploration_ids) &&
        (!out.target_capacity || out.target) && (!out.victim_capacity || out.victims);
}

} // namespace

extern "C" int32_t aco_plan_dense_v1(const aco_snapshot_v1 * snapshot, aco_plan_v1 * plan) {
    if (!plan) {
        return ACO_INVALID;
    }
    plan->epoch = 0;
    plan->target_count = plan->victim_count = 0;
    if (!snapshot || !valid_inputs(*snapshot, *plan)) {
        return ACO_INVALID;
    }
    const auto & in = *snapshot;
    try {
        llama_kv_policy_trace trace;
        trace.epoch = in.epoch;
        trace.write_page = in.write_id;
        trace.capacity_pages = in.capacity_pages;
        trace.require_known_ids = true;
        trace.pages.reserve(in.page_count);
        std::vector<uint64_t> previous;
        constexpr uint32_t flags = ACO_RESIDENT | ACO_PREVIOUS | ACO_OBSERVED |
                ACO_RECENT | ACO_STRUCTURE | ACO_PINNED;
        for (uint32_t i = 0; i < in.page_count; ++i) {
            const auto & page = in.pages[i];
            if (page.reserved || (page.flags & ~flags) ||
                    (!(page.flags & ACO_OBSERVED) && (page.attention_ema || page.recent_peak))) {
                return ACO_INVALID;
            }
            if (page.flags & ACO_PREVIOUS) {
                previous.push_back(page.id);
            }
            llama_kv_policy_page p;
            p.id = page.id;
            p.age = page.age;
            p.recency = page.recency;
            p.attention_ema_q = page.attention_ema;
            p.recent_peak_q = page.recent_peak;
            p.reuse_count = page.reuse_count;
            p.dirty_cost = page.dirty_cost;
            p.fault_cost = page.fault_cost;
            p.resident = (page.flags & ACO_RESIDENT) != 0;
            p.attention_observed = (page.flags & ACO_OBSERVED) != 0;
            p.recent = (page.flags & ACO_RECENT) != 0;
            p.structural = (page.flags & ACO_STRUCTURE) != 0;
            p.application_pin = (page.flags & ACO_PINNED) != 0;
            trace.pages.push_back(p);
        }
        if (in.summary_count) {
            trace.summary_top_k.assign(in.summary_ids, in.summary_ids + in.summary_count);
        }
        if (in.exploration_count) {
            trace.exploration.assign(in.exploration_ids, in.exploration_ids + in.exploration_count);
        }
        const auto decision = llama_kv_policy_decide(
                trace, llama_kv_policy_release_defaults(in.capacity_pages), previous);
        switch (decision.status) {
            case llama_kv_policy_status::ok: break;
            case llama_kv_policy_status::pin_overflow: return ACO_PIN_OVERFLOW;
            case llama_kv_policy_status::invalid_trace: return ACO_INVALID;
            default: return ACO_UNAVAILABLE;
        }
        plan->target_count = uint32_t(decision.target.size());
        plan->victim_count = uint32_t(decision.victims.size());
        if (plan->target_count > plan->target_capacity || plan->victim_count > plan->victim_capacity) {
            return ACO_NO_SPACE;
        }
        if (plan->target_count) {
            std::copy(decision.target.begin(), decision.target.end(), plan->target);
        }
        if (plan->victim_count) {
            std::copy(decision.victims.begin(), decision.victims.end(), plan->victims);
        }
        plan->epoch = decision.epoch;
        return ACO_OK;
    } catch (...) {
        return ACO_UNAVAILABLE;
    }
}

extern "C" int32_t aco_resolve_rows_v1(
        const aco_selection_v1 * selected, uint32_t count,
        const aco_binding_v1 * bindings, uint32_t binding_count,
        uint32_t hot_rows, uint32_t cold_rows, int32_t * refs) {
    if ((count && (!selected || !refs)) || (binding_count && !bindings)) {
        return ACO_INVALID;
    }
    // Validate the immutable view first so a stale suffix cannot publish a
    // partial set of references. Device kernels can do this at block bind time.
    for (uint32_t i = 0; i < count; ++i) {
        const auto & row = selected[i];
        if (row.reserved || row.index < -1) {
            return ACO_INVALID;
        }
        if (row.index == -1) {
            continue;
        }
        if (uint32_t(row.index) >= binding_count) {
            return ACO_MISSING_ROW;
        }
        const auto & b = bindings[row.index];
        if (!row.generation || row.generation != b.generation) {
            return ACO_STALE;
        }
        if (aco_row_ref(b.hot, b.cold, hot_rows, cold_rows) == ACO_ROW_MASKED) {
            return ACO_MISSING_ROW;
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        const auto index = selected[i].index;
        refs[i] = index == -1 ? ACO_ROW_MASKED :
                aco_row_ref(bindings[index].hot, bindings[index].cold, hot_rows, cold_rows);
    }
    return ACO_OK;
}
