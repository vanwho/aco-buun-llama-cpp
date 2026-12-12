#include "llama-kv-policy.h"

#include <algorithm>
#include <limits>
#include <unordered_map>

namespace {

using page_index = std::unordered_map<uint64_t, size_t>;

bool build_page_index(const llama_kv_policy_trace & trace, page_index & index) {
    index.reserve(trace.pages.size());
    for (size_t i = 0; i < trace.pages.size(); ++i) {
        const uint64_t id = trace.pages[i].id;
        if (id == 0 || !index.emplace(id, i).second) return false;
    }
    if (!trace.require_known_ids) return true;

    // Check even the tail of a hint list that would exceed the target quota.
    // A previous target can legitimately contain IDs absent from this epoch.
    const auto known = [&](uint64_t id) { return index.find(id) != index.end(); };
    return (trace.write_page == 0 || known(trace.write_page)) &&
            std::all_of(trace.summary_top_k.begin(), trace.summary_top_k.end(), known) &&
            std::all_of(trace.exploration.begin(), trace.exploration.end(), known);
}

bool pinned(const llama_kv_policy_page & page) {
    return page.application_pin || page.inflight_pin;
}

bool colder(const llama_kv_policy_page & a, const llama_kv_policy_page & b) {
    // Unobserved attention is unavailable, not a zero score. Both pages therefore
    // remain ordered by the explicit safe fallbacks until evidence arrives.
    if (a.attention_observed != b.attention_observed) return a.attention_observed;
    if (a.attention_observed && a.attention_ema_q != b.attention_ema_q) {
        return a.attention_ema_q < b.attention_ema_q;
    }
    const uint64_t a_reuse = a.reuse_count != 0 ? a.reuse_count : a.retrieval_hits;
    const uint64_t b_reuse = b.reuse_count != 0 ? b.reuse_count : b.retrieval_hits;
    if (a_reuse != b_reuse) return a_reuse < b_reuse;
    if (a.recent != b.recent) return a.recent;
    if (a.dirty_cost != b.dirty_cost) return a.dirty_cost > b.dirty_cost;
    if (a.age != b.age) return a.age > b.age;
    if (a.recency != b.recency) return a.recency < b.recency;
    return a.id < b.id;
}

} // namespace

namespace {

uint64_t normalized(uint64_t value, uint64_t maximum) {
    if (maximum == 0) return 0;
    return static_cast<uint64_t>((static_cast<long double>(value) * 1000000.0L) / maximum);
}

uint64_t weighted_normalized(uint64_t value, uint64_t maximum, uint32_t weight) {
    return (normalized(value, maximum) * uint64_t(weight)) /
        LLAMA_KV_POLICY_WEIGHT_SCALE;
}

struct quota_split {
    uint32_t recent = 0;
    uint32_t structural = 0;
    uint32_t historical = 0;
    uint32_t transient = 0;
};

quota_split resolve_quotas(
        const llama_kv_policy_controller_config & config,
        uint32_t available) {
    const uint32_t explicit_values[] = {
        config.recent_pages, config.structural_pages,
        config.historical_pages, config.transient_pages,
    };
    const uint32_t ratios[] = {
        config.recent_ratio, config.structural_ratio,
        config.historical_ratio, config.transient_ratio,
    };
    const uint32_t minima[] = {
        config.recent_min_pages, config.structural_min_pages,
        config.historical_min_pages, config.transient_min_pages,
    };
    uint64_t explicit_sum = 0;
    uint64_t ratio_sum = 0;
    bool needs_auto = false;
    for (size_t i = 0; i < 4; ++i) {
        explicit_sum += explicit_values[i];
        ratio_sum += ratios[i];
        needs_auto = needs_auto || explicit_values[i] == 0;
    }
    if ((needs_auto && ratio_sum == 0) || ratio_sum > LLAMA_KV_POLICY_RATIO_SCALE * 4ull) {
        return {};
    }

    quota_split output;
    uint32_t * values[] = {
        &output.recent, &output.structural,
        &output.historical, &output.transient,
    };
    uint32_t explicit_remaining = std::min<uint64_t>(available, explicit_sum);
    for (size_t i = 0; i < 4; ++i) {
        *values[i] = std::min(explicit_values[i], explicit_remaining);
        explicit_remaining -= *values[i];
    }

    const uint32_t auto_capacity = available -
        uint32_t(std::min<uint64_t>(available, explicit_sum));
    uint32_t auto_assigned = 0;
    for (size_t i = 0; i < 4; ++i) {
        if (explicit_values[i] == 0) {
            const uint32_t value = std::min(minima[i], auto_capacity - auto_assigned);
            *values[i] += value;
            auto_assigned += value;
        }
    }
    const uint32_t ratio_capacity = auto_capacity - auto_assigned;
    uint32_t ratio_assigned = 0;
    for (size_t i = 0; i < 4; ++i) {
        if (explicit_values[i] != 0 || ratio_sum == 0) continue;
        const uint32_t share = uint32_t(
            (uint64_t(ratio_capacity) * ratios[i]) / ratio_sum);
        *values[i] += share;
        ratio_assigned += share;
    }
    // Assign integer division remainders in policy priority order. This makes
    // the automatic partition deterministic and ensures its quota sum is the
    // entire available capacity before candidate deduplication.
    for (size_t i = 0; auto_assigned + ratio_assigned < auto_capacity && i < 4; ++i) {
        if (explicit_values[i] == 0) {
            ++*values[i];
            ++ratio_assigned;
        }
    }
    return output;
}

bool controller_pinned(const llama_kv_policy_page & page) {
    // Recent and structural evidence are capacity-relative choices, not
    // mandatory pins. Only the active write/current page, caller/sink
    // anchors, and lifecycle pins consume H before quotas are resolved.
    return page.current || page.anchor || page.application_pin || page.inflight_pin ||
           page.speculative_pin;
}

llama_kv_policy_decision_entry record(uint64_t id, llama_kv_policy_reason reason,
                                      uint64_t score = 0) {
    llama_kv_policy_decision_entry entry;
    entry.id = id;
    entry.reason = reason;
    entry.normalized_keep_q = score;
    return entry;
}

} // namespace

llama_kv_policy_decision llama_kv_policy_decide(
        const llama_kv_policy_trace & trace,
        const llama_kv_policy_controller_config & config,
        const std::vector<uint64_t> & previous_target) noexcept {
    llama_kv_policy_decision out;
    out.epoch = trace.epoch;
    try {
        if (trace.version != LLAMA_KV_POLICY_TRACE_VERSION || trace.epoch == 0 ||
            trace.pages.empty() || trace.pages.size() > std::numeric_limits<uint32_t>::max() ||
            config.capacity_pages == 0 ||
            trace.summary_top_k.size() > std::numeric_limits<uint32_t>::max() ||
            trace.exploration.size() > std::numeric_limits<uint32_t>::max()) {
            out.status = llama_kv_policy_status::invalid_trace;
            return out;
        }
        const uint64_t ratio_sum = uint64_t(config.recent_ratio) +
            config.structural_ratio + config.historical_ratio + config.transient_ratio;
        const uint64_t weight_sum = uint64_t(config.attention_ema_weight) +
            config.recent_peak_weight + config.frequency_weight + config.recency_weight;
        const bool needs_auto = config.recent_pages == 0 || config.structural_pages == 0 ||
            config.historical_pages == 0 || config.transient_pages == 0;
        if ((needs_auto && ratio_sum == 0) || ratio_sum > LLAMA_KV_POLICY_RATIO_SCALE * 4ull ||
            weight_sum == 0 || weight_sum > LLAMA_KV_POLICY_WEIGHT_SCALE * 4ull) {
            out.status = llama_kv_policy_status::invalid_trace;
            return out;
        }

        // Use the index for lookups only. Trace order still controls pins,
        // fallback selection and evidence records, including for sparse IDs.
        const size_t n_pages = trace.pages.size();
        page_index index;
        if (!build_page_index(trace, index)) {
            out.status = llama_kv_policy_status::invalid_trace;
            return out;
        }
        uint64_t mandatory = 0;
        uint64_t max_ema = 0, max_peak = 0, max_frequency = 0, max_recency = 0;
        uint64_t max_fault = 0, max_dirty = 0, max_age = 0;
        for (const auto & page : trace.pages) {
            mandatory += controller_pinned(page) || page.id == trace.write_page;
            max_ema = std::max(max_ema, page.attention_ema_q);
            max_peak = std::max(max_peak, page.recent_peak_q);
            max_frequency = std::max(max_frequency,
                    page.reuse_count != 0 ? page.reuse_count : page.retrieval_hits);
            max_recency = std::max(max_recency, page.recency);
            max_fault = std::max(max_fault, page.fault_cost);
            max_dirty = std::max(max_dirty, page.dirty_cost);
            max_age = std::max(max_age, page.age);
        }
        if (mandatory > config.capacity_pages) {
            out.status = llama_kv_policy_status::pin_overflow;
            return out;
        }

        struct page_state {
            uint64_t score = 0;
            bool previous = false;
            bool selected = false;
        };
        std::vector<page_state> state(n_pages);
        for (uint64_t id : previous_target) {
            const auto it = index.find(id);
            if (it != index.end()) state[it->second].previous = true;
        }
        out.target.reserve(std::min<size_t>(config.capacity_pages, n_pages));
        out.records.reserve(n_pages);
        auto add = [&](size_t i, llama_kv_policy_reason reason) {
            if (state[i].selected || out.target.size() >= config.capacity_pages) return;
            const uint64_t id = trace.pages[i].id;
            state[i].selected = true;
            out.target.push_back(id);
            out.records.push_back(record(id, reason, state[i].score));
            (state[i].previous ? out.keeps : out.adds).push_back(id);
        };
        const auto write = index.find(trace.write_page);
        if (write != index.end()) add(write->second, llama_kv_policy_reason::mandatory);
        for (size_t i = 0; i < n_pages; ++i) {
            if (controller_pinned(trace.pages[i])) add(i, llama_kv_policy_reason::mandatory);
        }

        const uint32_t available = config.capacity_pages - uint32_t(mandatory);
        const quota_split effective = resolve_quotas(config, available);

        for (size_t i = 0; i < n_pages; ++i) {
            // Mandatory records intentionally carry zero and are not victims.
            if (state[i].selected) continue;
            const auto & page = trace.pages[i];
            // Inputs are normalized independently before applying the locked
            // release weights. This keeps the policy deterministic when a
            // trace omits one evidence stream and makes the coefficients
            // auditable in the calibration artifact.
            uint64_t value = weighted_normalized(page.attention_ema_q, max_ema,
                    config.attention_ema_weight) +
                weighted_normalized(page.recent_peak_q, max_peak,
                    config.recent_peak_weight) +
                weighted_normalized(page.reuse_count != 0 ? page.reuse_count : page.retrieval_hits,
                        max_frequency,
                    config.frequency_weight) +
                weighted_normalized(page.recency, max_recency,
                    config.recency_weight) + page.hysteresis_q;
            if (state[i].previous) value += config.hysteresis_q;
            const uint64_t cost = normalized(page.fault_cost, max_fault) + normalized(page.dirty_cost, max_dirty);
            const uint64_t decay = normalized(page.age, max_age);
            state[i].score = value > cost + decay ? value - cost - decay : 0;
        }

        // Only the quota-sized prefix is consumed. Unique page IDs make
        // the order total even when all normalized scores are equal.
        std::vector<size_t> candidates;
        candidates.reserve(n_pages);
        auto take = [&](bool (*predicate)(const llama_kv_policy_page &),
                        uint32_t limit, llama_kv_policy_reason reason) {
            if (!limit || out.target.size() >= config.capacity_pages) return;
            candidates.clear();
            for (size_t i = 0; i < n_pages; ++i) {
                if (!state[i].selected && predicate(trace.pages[i])) candidates.push_back(i);
            }
            const size_t count = std::min<size_t>({
                    limit, candidates.size(), config.capacity_pages - out.target.size()});
            std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(),
                    [&](size_t lhs, size_t rhs) {
                const uint64_t ls = state[lhs].score, rs = state[rhs].score;
                if (ls != rs) return ls > rs;
                return trace.pages[lhs].id < trace.pages[rhs].id;
            });
            for (size_t j = 0; j < count; ++j) add(candidates[j], reason);
        };
        auto is_recent = [](const llama_kv_policy_page & p) { return p.recent; };
        auto is_structural = [](const llama_kv_policy_page & p) { return p.structural || p.anchor; };
        auto is_historical = [](const llama_kv_policy_page & p) { return p.resident || p.attention_observed; };
        auto is_transient = [](const llama_kv_policy_page & p) { return !p.resident && !p.attention_observed; };
        take(is_recent, effective.recent, llama_kv_policy_reason::recent);
        take(is_structural, effective.structural, llama_kv_policy_reason::structural);

        auto include_ids = [&](const std::vector<uint64_t> & values, llama_kv_policy_reason reason) {
            for (uint64_t id : values) {
                if (out.target.size() >= config.capacity_pages) break;
                const auto it = index.find(id);
                if (it != index.end()) add(it->second, reason);
            }
        };
        include_ids(trace.summary_top_k, llama_kv_policy_reason::summary);
        take(is_historical, effective.historical, llama_kv_policy_reason::retention);
        include_ids(trace.exploration, llama_kv_policy_reason::exploration);
        take(is_transient, effective.transient, llama_kv_policy_reason::exploration);

        candidates.clear();
        for (size_t i = 0; i < n_pages; ++i) {
            const auto & page = trace.pages[i];
            if (!page.attention_observed) {
                ++out.unavailable_evidence;
                // Before fallback, only selected pages have a record. A
                // missing-evidence record may precede retention or eviction.
                if (!state[i].selected) {
                    out.records.push_back(record(page.id, llama_kv_policy_reason::unavailable));
                }
            }
            add(i, llama_kv_policy_reason::retention);
            if (page.resident && !state[i].selected && !controller_pinned(page)) {
                candidates.push_back(i);
            }
        }
        std::sort(candidates.begin(), candidates.end(), [&](size_t lhs, size_t rhs) {
            const uint64_t ls = state[lhs].score, rs = state[rhs].score;
            if (ls != rs) return ls < rs;
            return trace.pages[lhs].id < trace.pages[rhs].id;
        });
        out.victims.reserve(candidates.size());
        for (size_t i : candidates) {
            const uint64_t id = trace.pages[i].id;
            out.victims.push_back(id);
            out.records.push_back(record(id, llama_kv_policy_reason::victim, state[i].score));
        }
        out.status = llama_kv_policy_status::ok;
        return out;
    } catch (...) {
        // No partial records, counters or scratch allocations escape.
        llama_kv_policy_decision refused;
        refused.status = llama_kv_policy_status::unavailable;
        refused.epoch = trace.epoch;
        return refused;
    }
}

llama_kv_policy_controller_config llama_kv_policy_release_defaults(
        uint32_t capacity_pages) noexcept {
    llama_kv_policy_controller_config output;
    output.capacity_pages = capacity_pages;
    return output;
}

llama_kv_policy_result llama_kv_policy_replay(
        const llama_kv_policy_trace & trace) noexcept {
    llama_kv_policy_result out;
    try {
        if (trace.version != LLAMA_KV_POLICY_TRACE_VERSION || trace.epoch == 0 ||
            trace.capacity_pages == 0 || trace.pages.empty() ||
            trace.pages.size() > std::numeric_limits<uint32_t>::max() ||
            trace.summary_top_k.size() > std::numeric_limits<uint32_t>::max() ||
            trace.exploration.size() > std::numeric_limits<uint32_t>::max()) {
            out.status = llama_kv_policy_status::invalid_trace;
            return out;
        }
        page_index index;
        if (!build_page_index(trace, index)) {
            out.status = llama_kv_policy_status::invalid_trace;
            return out;
        }
        out.retrieve.reserve(trace.pages.size());
        std::vector<uint8_t> included(trace.pages.size());
        auto include = [&](uint64_t id) {
            const auto it = index.find(id);
            if (it == index.end() || included[it->second]) return;
            included[it->second] = 1;
            out.retrieve.push_back(id);
        };
        include(trace.write_page);
        for (const auto & page : trace.pages) {
            if (page.recent || page.anchor || page.application_pin || page.inflight_pin) {
                include(page.id);
            }
        }
        for (const uint64_t id : trace.summary_top_k) include(id);
        for (const uint64_t id : trace.exploration) include(id);

        size_t mandatory = 0;
        for (const auto & page : trace.pages) {
            if (pinned(page)) mandatory++;
        }
        if (mandatory > trace.capacity_pages) {
            out.status = llama_kv_policy_status::pin_overflow;
            out.retrieve.clear();
            return out;
        }

        std::vector<const llama_kv_policy_page *> residents;
        for (const auto & page : trace.pages) {
            if (page.resident && !pinned(page)) residents.push_back(&page);
        }
        std::sort(residents.begin(), residents.end(),
            [](const auto * a, const auto * b) { return colder(*a, *b); });
        size_t resident_count = 0;
        for (const auto & page : trace.pages) resident_count += page.resident;
        if (resident_count > trace.capacity_pages) {
            const size_t need = resident_count - trace.capacity_pages;
            for (size_t i = 0; i < need && i < residents.size(); ++i) {
                out.victims.push_back(residents[i]->id);
            }
            if (out.victims.size() != need) {
                out.status = llama_kv_policy_status::pin_overflow;
                out.retrieve.clear(); out.victims.clear(); return out;
            }
        }
        out.status = llama_kv_policy_status::ok;
        return out;
    } catch (...) {
        out.status = llama_kv_policy_status::unavailable;
        out.retrieve.clear(); out.victims.clear();
        return out;
    }
}

const char * llama_kv_policy_status_name(llama_kv_policy_status status) noexcept {
    switch (status) {
        case llama_kv_policy_status::ok: return "ok";
        case llama_kv_policy_status::pin_overflow: return "pin_overflow";
        case llama_kv_policy_status::invalid_trace: return "invalid_trace";
        case llama_kv_policy_status::unavailable: return "unavailable";
        case llama_kv_policy_status::_count: return "invalid";
    }
    return "invalid";
}
