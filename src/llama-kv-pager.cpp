#include "llama-kv-pager.h"
#include "llama-vbr-artifact-stage.h"
#include "llama-model.h"


#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <set>
#include <utility>

bool llama_kv_pager_history_selection_equal(
        const std::vector<llama_kv_pager_selected_history> & lhs,
        const std::vector<llama_kv_pager_selected_history> & rhs) noexcept {
    if (lhs.size() != rhs.size()) return false;
    for (const auto & item : lhs) {
        const auto match = std::find_if(rhs.begin(), rhs.end(),
                [&](const auto & candidate) {
            return candidate.identity == item.identity &&
                candidate.content_version == item.content_version;
        });
        if (match == rhs.end()) return false;
    }
    return true;
}

bool llama_kv_pager_page_is_before_query(
        int64_t page_position_begin, uint32_t page_tokens,
        int64_t query_start) noexcept {
    return page_position_begin >= 0 && query_start >= page_position_begin &&
        uint64_t(page_tokens) <= uint64_t(query_start - page_position_begin);
}

const char * llama_kv_pager_selector_trace_outcome_name(
        llama_kv_pager_selector_trace_outcome outcome) noexcept {
    switch (outcome) {
        case llama_kv_pager_selector_trace_outcome::none: return "none";
        case llama_kv_pager_selector_trace_outcome::selector_not_run: return "selector_not_run";
        case llama_kv_pager_selector_trace_outcome::no_eligible_cold_page: return "no_eligible_cold_page";
        case llama_kv_pager_selector_trace_outcome::selector_no_rankable_score: return "selector_no_rankable_score";
        case llama_kv_pager_selector_trace_outcome::selector_no_eligible_candidate: return "selector_no_eligible_candidate";
        case llama_kv_pager_selector_trace_outcome::eligible_ranked_out: return "eligible_ranked_out";
        case llama_kv_pager_selector_trace_outcome::selected_pending: return "selected_pending";
        case llama_kv_pager_selector_trace_outcome::mailbox_dropped: return "mailbox_dropped";
        case llama_kv_pager_selector_trace_outcome::stale_invalid_identity: return "stale_invalid_identity";
        case llama_kv_pager_selector_trace_outcome::no_host_source: return "no_host_source";
        case llama_kv_pager_selector_trace_outcome::mandatory_capacity: return "mandatory_capacity";
        case llama_kv_pager_selector_trace_outcome::policy_target_omission: return "policy_target_omission";
        case llama_kv_pager_selector_trace_outcome::query_commit_selection_truncated: return "query_commit_selection_truncated";
        case llama_kv_pager_selector_trace_outcome::query_commit_capacity_refusal: return "query_commit_capacity_refusal";
        case llama_kv_pager_selector_trace_outcome::budget_limited: return "budget_limited";
        case llama_kv_pager_selector_trace_outcome::slot_admission: return "slot_admission";
        case llama_kv_pager_selector_trace_outcome::transfer_plan_rejected: return "transfer_plan_rejected";
        case llama_kv_pager_selector_trace_outcome::async_transfer_failed: return "async_transfer_failed";
        case llama_kv_pager_selector_trace_outcome::publication_failed: return "publication_failed";
        case llama_kv_pager_selector_trace_outcome::promoted: return "promoted";
        case llama_kv_pager_selector_trace_outcome::target_used: return "target_used";
    }
    return "invalid_outcome";
}

const char * llama_kv_pager_selector_gate_name(
        llama_kv_pager_selector_gate gate) noexcept {
    switch (gate) {
        case llama_kv_pager_selector_gate::callback_not_invoked: return "callback_not_invoked";
        case llama_kv_pager_selector_gate::callback_name_mismatch: return "callback_name_mismatch";
        case llama_kv_pager_selector_gate::null_memory_context: return "null_memory_context";
        case llama_kv_pager_selector_gate::invalid_query_shape: return "invalid_query_shape";
        case llama_kv_pager_selector_gate::query_rows_mismatch: return "query_rows_mismatch";
        case llama_kv_pager_selector_gate::invalid_positions: return "invalid_positions";
        case llama_kv_pager_selector_gate::callback_matched: return "callback_matched";
        case llama_kv_pager_selector_gate::routing_query_created: return "routing_query_created";
        case llama_kv_pager_selector_gate::selector_nodes_created: return "selector_nodes_created";
        case llama_kv_pager_selector_gate::selector_builder_returned_null: return "selector_builder_returned_null";
        case llama_kv_pager_selector_gate::graph_input_rejected_reuse: return "graph_input_rejected_reuse";
        case llama_kv_pager_selector_gate::sideband_inputs_rejected: return "sideband_inputs_rejected";
        case llama_kv_pager_selector_gate::capture_called: return "capture_called";
        case llama_kv_pager_selector_gate::missing_owner_context_or_query: return "missing_owner_context_or_query";
        case llama_kv_pager_selector_gate::invalid_query_or_ubatch: return "invalid_query_or_ubatch";
        case llama_kv_pager_selector_gate::pager_sequence_or_inventory_absent: return "pager_sequence_or_inventory_absent";
        case llama_kv_pager_selector_gate::layer_not_registered: return "layer_not_registered";
        case llama_kv_pager_selector_gate::invalid_geometry_or_count: return "invalid_geometry_or_count";
        case llama_kv_pager_selector_gate::no_attention_capacity: return "no_attention_capacity";
        case llama_kv_pager_selector_gate::tensor_allocation_failed: return "tensor_allocation_failed";
        case llama_kv_pager_selector_gate::unsupported_query_head_width: return "unsupported_query_head_width";
        case llama_kv_pager_selector_gate::kv_layer_storage_absent: return "kv_layer_storage_absent";
    }
    return "invalid_gate";
}

llama_kv_pager_selector_gate llama_kv_pager_selector_q_shape_gate(
        int32_t rank, int64_t query_dim, int64_t query_heads,
        int64_t query_rows, int64_t outer_dim, uint32_t ubatch_tokens) noexcept {
    if (rank != 3 || query_dim <= 0 || query_heads <= 0 || query_rows <= 0 || outer_dim != 1) {
        return llama_kv_pager_selector_gate::invalid_query_shape;
    }
    if (uint64_t(query_rows) != ubatch_tokens) {
        return llama_kv_pager_selector_gate::query_rows_mismatch;
    }
    return llama_kv_pager_selector_gate::callback_matched;
}

namespace {
bool mul(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b; return true;
}

bool add(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b; return true;
}

uint64_t advance_content_version(uint64_t version) noexcept {
    return version == std::numeric_limits<uint64_t>::max() ? 1 : version + 1;
}

void increment_counter(uint64_t & value) noexcept {
    if (value != std::numeric_limits<uint64_t>::max()) ++value;
}

uint64_t routing_coordinate_identity(
        uint64_t codec_digest, uint64_t codebook_digest,
        uint64_t rotation_digest, uint64_t meansub_digest) noexcept {
    // A rotation digest alone does not identify the coefficient coordinates:
    // codec/codebook/calibration changes must stale retained summaries too.
    uint64_t hash = 1469598103934665603ull;
    const uint64_t values[] = {
        5, // router coordinate contract revision
        codec_digest, codebook_digest, rotation_digest, meansub_digest,
    };
    for (const uint64_t value : values) {
        for (size_t byte = 0; byte < sizeof(value); ++byte) {
            hash ^= uint8_t(value >> (byte * 8));
            hash *= 1099511628211ull;
        }
    }
    return hash == 0 ? 1 : hash;
}

// The catalog is the authority for cold-page metadata.  Keep this conversion
// in one place so exact and routing inventories cannot disagree about which
// canonical pages are executable candidates.
auto stable_page_identity_key(const llama_kv_page_id & id) noexcept {
    return std::make_tuple(id.session_generation, id.sequence_id,
            id.sequence_generation, id.logical_page, id.attention_layer);
}

bool canonical_host_page_record(
        const vbr_selected_page_host_view & host_page,
        uint32_t page_tokens,
        llama_kv_page_record & output) noexcept {
    output = {};
    const auto & page = host_page.page;
    const auto & id = page.identity;
    if (host_page.obsolete || host_page.dirty || page_tokens == 0 ||
            id.sequence_id < 0 || id.session_generation == 0 ||
            id.sequence_generation == 0 || id.page_generation == 0 ||
            id.position_begin < 0 || id.position_end <= id.position_begin ||
            uint64_t(id.position_begin) % page_tokens != 0) {
        return false;
    }
    const uint64_t extent = uint64_t(id.position_end) - uint64_t(id.position_begin);
    if (extent == 0 || extent > page_tokens ||
            page.positions.size() != extent ||
            page.positions.front() != id.position_begin ||
            page.positions.back() != id.position_end - 1 ||
            page.tail != (extent != page_tokens)) {
        return false;
    }
    for (uint64_t row = 0; row < extent; ++row) {
        if (page.positions[size_t(row)] != id.position_begin + llama_pos(row)) {
            return false;
        }
    }
    if (page.units.empty() || page.units.size() % 2 != 0 ||
        page.units.size() > UINT32_MAX) return false;

    std::vector<bool> seen(page.units.size(), false);
    uint64_t repr_gen = 0;
    int32_t current_type = -1;
    for (const auto & unit : page.units) {
        if (unit.logical_unit_id >= page.units.size() ||
            seen[unit.logical_unit_id] || unit.layer != unit.logical_unit_id / 2 ||
                unit.side != ((unit.logical_unit_id & 1u)
                    ? vbr_artifact_side::value : vbr_artifact_side::key) ||
                unit.valid_rows != extent || unit.row_bytes == 0 ||
                extent > std::numeric_limits<uint64_t>::max() / unit.row_bytes ||
                !unit.bytes || unit.bytes->size() != extent * unit.row_bytes ||
                unit.representation.current_type != GGML_TYPE_TURBO4_0 ||
                unit.representation.wm_cells < extent ||
                unit.representation.shards.empty()) {
            return false;
        }
        if (repr_gen == 0) {
            repr_gen = unit.representation.repr_gen;
            current_type = unit.representation.current_type;
        } else if (unit.representation.repr_gen != repr_gen ||
                unit.representation.current_type != current_type) {
            return false;
        }
        seen[unit.logical_unit_id] = true;
    }
    if (!std::all_of(seen.begin(), seen.end(), [](bool value) { return value; })) {
        return false;
    }

    output.id = id;
    output.physical_slot = UINT32_MAX;
    output.state = llama_kv_page_state::host_clean;
    output.host_valid = true;
    output.dirty = false;
    output.content_version = id.page_generation;
    output.valid_length = uint32_t(extent);
    return true;
}

} // namespace

void llama_kv_pager::record_natural_proof(
        const llama_kv_pager_natural_proof & proof) noexcept {
    natural_proof_ = proof;
    auto next_event = [&]() noexcept {
        if (natural_proof_event_sequence_ != UINT64_MAX) {
            ++natural_proof_event_sequence_;
        }
        return natural_proof_event_sequence_;
    };
    if (natural_proof_.selector_published) {
        natural_proof_.selector_event_sequence = next_event();
    }
    if (natural_proof_.h2d_completed) {
        natural_proof_.h2d_event_sequence = next_event();
    }
    if (natural_proof_.mapping_published) {
        natural_proof_.publication_event_sequence = next_event();
    }
}

void llama_kv_pager::record_natural_proof_target_use(
        const std::vector<uint32_t> & selected_page_ids,
        uint64_t table_epoch, uint64_t query_generation) noexcept {
    auto & proof = natural_proof_;
    if (!proof.mapping_published || proof.logical_page == UINT32_MAX ||
            proof.sequence_id < 0 || proof.sequence_generation == 0 ||
            (query_generation != 0 && !proof.matches_query(
                proof.sequence_id, proof.sequence_generation, query_generation)) ||
            std::find(selected_page_ids.begin(), selected_page_ids.end(),
                proof.logical_page) == selected_page_ids.end()) {
        return;
    }
    const auto snapshot = residency_.snapshot();
    const auto found = std::find_if(snapshot.pages().begin(), snapshot.pages().end(),
            [&](const auto & page) {
        return page.id.sequence_id == proof.sequence_id &&
            page.id.sequence_generation == proof.sequence_generation &&
            page.id.logical_page == proof.logical_page &&
            page.id.page_generation == proof.page_generation &&
            page.content_version == proof.content_version &&
            page.physical_slot != UINT32_MAX;
    });
    if (found == snapshot.pages().end()) return;
    proof.target_graph_used = true;
    proof.target_use_epoch = table_epoch != 0 ? table_epoch : snapshot.epoch();
    proof.target_use_query_generation = query_generation != 0
        ? query_generation : proof.query_generation;
    if (selector_trace_.enabled && selector_trace_.mapping_published &&
            selector_trace_.target_logical_page == int32_t(proof.logical_page) &&
            selector_trace_.target_content_version == proof.content_version) {
        selector_trace_.target_graph_used = true;
        selector_trace_.outcome = llama_kv_pager_selector_trace_outcome::target_used;
    }
    if (natural_proof_event_sequence_ != UINT64_MAX) ++natural_proof_event_sequence_;
    proof.target_event_sequence = natural_proof_event_sequence_;
}

void llama_kv_pager::record_natural_proof_draft_use(
        const std::vector<uint32_t> & selected_page_ids,
        uint64_t table_epoch, uint64_t query_generation) noexcept {
    auto & proof = natural_proof_;
    if (!proof.mapping_published || proof.logical_page == UINT32_MAX ||
            proof.sequence_id < 0 || proof.sequence_generation == 0 ||
            (query_generation != 0 && !proof.matches_query(
                proof.sequence_id, proof.sequence_generation, query_generation)) ||
            std::find(selected_page_ids.begin(), selected_page_ids.end(),
                proof.logical_page) == selected_page_ids.end()) {
        return;
    }
    const auto snapshot = residency_.snapshot();
    const auto found = std::find_if(snapshot.pages().begin(), snapshot.pages().end(),
            [&](const auto & page) {
        return page.id.sequence_id == proof.sequence_id &&
            page.id.sequence_generation == proof.sequence_generation &&
            page.id.logical_page == proof.logical_page &&
            page.id.page_generation == proof.page_generation &&
            page.content_version == proof.content_version &&
            page.physical_slot != UINT32_MAX;
    });
    if (found == snapshot.pages().end()) return;
    proof.draft_graph_used = true;
    proof.draft_use_epoch = table_epoch != 0 ? table_epoch : snapshot.epoch();
    proof.draft_use_query_generation = query_generation != 0
        ? query_generation : proof.query_generation;
    if (natural_proof_event_sequence_ != UINT64_MAX) ++natural_proof_event_sequence_;
    proof.draft_event_sequence = natural_proof_event_sequence_;
}

void llama_kv_pager::record_rejection_no_candidate() noexcept {
    increment_counter(rejection_histogram_.no_candidate);
}

void llama_kv_pager::record_rejection_invalid_candidate() noexcept {
    increment_counter(rejection_histogram_.invalid_candidate);
}

void llama_kv_pager::record_rejection_not_cold() noexcept {
    increment_counter(rejection_histogram_.not_cold);
}

void llama_kv_pager::record_rejection_identity_mismatch() noexcept {
    increment_counter(rejection_histogram_.identity_mismatch);
}

void llama_kv_pager::record_rejection_missing_host_source() noexcept {
    increment_counter(rejection_histogram_.missing_host_source);
}

void llama_kv_pager::record_rejection_admission() noexcept {
    increment_counter(rejection_histogram_.admission_rejected);
}

void llama_kv_pager::record_rejection_transfer() noexcept {
    increment_counter(rejection_histogram_.transfer_rejected);
}

void llama_kv_pager::record_rejection_publication() noexcept {
    increment_counter(rejection_histogram_.publication_rejected);
}

bool llama_kv_pager_geometry_from_model(
        const llama_model & model,
        ggml_type type_k,
        ggml_type type_v,
        bool v_trans,
        uint32_t page_tokens,
        uint64_t context_tokens,
        llama_kv_pager_geometry & output) noexcept {
    output = {};
    output.page_tokens = page_tokens;
    output.context_tokens = context_tokens;
    if (page_tokens == 0 || context_tokens == 0 ||
            type_k != GGML_TYPE_TURBO4_0 || type_v != GGML_TYPE_TURBO4_0 ||
            v_trans) {
        return false;
    }

    try {
        uint64_t offset = 0;
        const uint32_t n_layer = model.hparams.n_layer();
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (!model.hparams.has_kv(il) || model.hparams.is_recr(il)) {
                continue;
            }

            const uint32_t n_head_kv = model.hparams.n_head_kv(il);
            const uint32_t head_k = model.hparams.n_embd_head_k(il);
            const uint32_t head_v = model.hparams.n_embd_head_v(il);
            if (n_head_kv == 0 || head_k == 0 || head_v == 0 ||
                    head_k > 512 || head_v > 512) {
                return false;
            }
            const uint32_t padded_k = ((head_k + 127) / 128) * 128;
            const uint32_t padded_v = ((head_v + 127) / 128) * 128;
            if (padded_k > UINT32_MAX / n_head_kv ||
                    padded_v > UINT32_MAX / n_head_kv) {
                return false;
            }
            const uint64_t k_row = ggml_row_size(
                    GGML_TYPE_TURBO4_0, uint64_t(padded_k) * n_head_kv);
            const uint64_t v_row = ggml_row_size(
                    GGML_TYPE_TURBO4_0, uint64_t(padded_v) * n_head_kv);
            if (k_row == 0 || v_row == 0 ||
                    k_row > UINT64_MAX / page_tokens ||
                    v_row > UINT64_MAX / page_tokens) {
                return false;
            }
            const uint64_t k_bytes = k_row * page_tokens;
            const uint64_t v_bytes = v_row * page_tokens;
            if (offset > UINT64_MAX - k_bytes ||
                    offset + k_bytes > UINT64_MAX - v_bytes ||
                    output.page_bytes > UINT64_MAX - k_bytes - v_bytes) {
                return false;
            }

            if (output.attention_layers == 0) {
                output.kv_heads = n_head_kv;
                output.key_length = padded_k;
                output.value_length = padded_v;
            }
            output.model_layer_ids.push_back(il);
            output.layer_k_offsets.push_back(offset);
            output.layer_k_page_bytes.push_back(k_bytes);
            output.layer_v_offsets.push_back(offset + k_bytes);
            output.layer_v_page_bytes.push_back(v_bytes);
            output.unit_descriptors.push_back({
                uint32_t(output.unit_descriptors.size()), output.attention_layers,
                il, 0, GGML_TYPE_TURBO4_0, n_head_kv, head_k,
                k_row, k_bytes, offset,
            });
            output.unit_descriptors.push_back({
                uint32_t(output.unit_descriptors.size()), output.attention_layers,
                il, 1, GGML_TYPE_TURBO4_0, n_head_kv, head_v,
                v_row, v_bytes, offset + k_bytes,
            });
            output.page_bytes += k_bytes + v_bytes;
            offset += k_bytes + v_bytes;
            ++output.attention_layers;
        }
        return output.attention_layers != 0 && output.kv_heads != 0 &&
               output.key_length != 0 && output.value_length != 0 &&
               output.page_bytes != 0 &&
               output.model_layer_ids.size() == output.attention_layers &&
               output.layer_k_offsets.size() == output.attention_layers &&
               output.layer_v_offsets.size() == output.attention_layers &&
               output.layer_k_page_bytes.size() == output.attention_layers &&
               output.layer_v_page_bytes.size() == output.attention_layers &&
               output.unit_descriptors.size() == size_t(output.attention_layers) * 2;
    } catch (...) {
        output = {};
        return false;
    }
}

const char * llama_kv_pager_host_status_name(
        llama_kv_pager_host_status status) noexcept {
    switch (status) {
        case llama_kv_pager_host_status::ok: return "ok";
        case llama_kv_pager_host_status::not_configured: return "not_configured";
        case llama_kv_pager_host_status::invalid_page: return "invalid_page";
        case llama_kv_pager_host_status::prepare_failed: return "prepare_failed";
        case llama_kv_pager_host_status::capture_failed: return "capture_failed";
        case llama_kv_pager_host_status::catalog_failed: return "catalog_failed";
        case llama_kv_pager_host_status::accounting_failed: return "accounting_failed";
        case llama_kv_pager_host_status::ring_unavailable: return "ring_unavailable";
    }
    return "invalid";
}

llama_kv_pager_host::llama_kv_pager_host(
    const llama_kv_pager_resources & resources)
    : resources_(resources), provider_ {}, ledger_ {}, catalog_(ledger_) {}

struct llama_kv_pager_host::pending_capture {
    llama_kv_page_record page;
    uint64_t content_version = 0;
    prepared_capture prepared;
    bool cancelled = false;
};

llama_kv_pager_host::~llama_kv_pager_host() {
    if (worker_.joinable()) {
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            worker_stop_ = true;
        }
        worker_cv_.notify_all();
        worker_.join();
    }
    std::deque<completed_capture> completed;
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        completed.swap(completed_);
    }
    for (auto & item : completed) {
        release_prepared(item.prepared);
    }
    // The ring is a process-bounded physical allocation.  It is deliberately
    // charged once here, rather than once per catalog page.
    ring_.reset();
    const auto pinned = llama_cache_acct_resource_domain::non_device(
            llama_cache_acct_residency::pinned_host);
    const auto category = llama_cache_acct_category::pinned_preimage_ring;
    ledger_.gauge_set(category, pinned,
            llama_cache_acct_measure::logical_payload, 0);
    ledger_.gauge_set(category, pinned,
            llama_cache_acct_measure::resident_allocated, 0);
}

std::unique_ptr<llama_kv_pager_host> llama_kv_pager_host::create(
        const llama_kv_pager_resources & resources,
        llama_kv_pager_host_provider provider,
        llama_kv_pager_host_status & status) noexcept {
    status = llama_kv_pager_host_status::not_configured;
    if (!resources.host_capture_enabled) {
        return nullptr;
    }
    try {
        const auto pageable = llama_cache_acct_resource_domain::non_device(
                llama_cache_acct_residency::pageable_host);
        const auto pinned = llama_cache_acct_resource_domain::non_device(
                llama_cache_acct_residency::pinned_host);
        const llama_cache_acct_completeness_requirement requirements[] = {
            { pageable, llama_cache_acct_producer::observer_init },
            { pinned, llama_cache_acct_producer::observer_init },
        };
        auto output = std::unique_ptr<llama_kv_pager_host>(
                new (std::nothrow) llama_kv_pager_host(resources));
        if (!output || !output->ledger_.configure_required_producers(
                    requirements, 2) ||
            !output->ledger_.certify_complete(
                    pageable, llama_cache_acct_producer::observer_init) ||
            !output->ledger_.certify_complete(
                    pinned, llama_cache_acct_producer::observer_init)) {
            status = llama_kv_pager_host_status::accounting_failed;
            return nullptr;
        }
        const llama_cache_acct_category ring_category =
                llama_cache_acct_category::pinned_preimage_ring;
        const llama_cache_acct_category pageable_category =
                llama_cache_acct_category::unit_version_payload;
        if (!output->ledger_.ensure_cells(
                    &ring_category, 1, &pinned, 1) ||
            !output->ledger_.ensure_cells(
                    &pageable_category, 1, &pageable, 1)) {
            status = llama_kv_pager_host_status::accounting_failed;
            return nullptr;
        }
        for (const auto measure : {
                llama_cache_acct_measure::logical_payload,
                llama_cache_acct_measure::resident_allocated,
                llama_cache_acct_measure::reserved }) {
            output->ledger_.gauge_set(ring_category, pinned, measure, 0);
            output->ledger_.gauge_set(pageable_category, pageable, measure, 0);
        }

        output->provider_ = provider;
        std::vector<vbr_capture_lane> lanes = resources.host_lanes;
        if (lanes.empty()) {
            lanes.push_back({ nullptr, nullptr, true });
        }
        if (resources.host_ring_bytes == 0 ||
            resources.host_chunk_bytes == 0) {
            status = llama_kv_pager_host_status::not_configured;
            return nullptr;
        }
        llama_cache_budget_config budget = resources.host_budget;
        if (budget.host.pinned_state !=
                llama_cache_budget_capacity_state::known) {
            budget.host.pinned_state =
                    llama_cache_budget_capacity_state::known;
            budget.host.pinned_cap = resources.host_ring_bytes;
        }
        output->resources_.host_budget = std::move(budget);
        if (output->resources_.host_budget.host.pinned_state ==
                    llama_cache_budget_capacity_state::known &&
            resources.host_ring_bytes >
                    output->resources_.host_budget.host.pinned_cap) {
            status = llama_kv_pager_host_status::accounting_failed;
            return nullptr;
        }
        vbr_capture_stream_status ring_status =
                vbr_capture_stream_status::ring_unavailable;
        auto ring = vbr_pinned_chunk_ring::create(
                lanes, resources.host_ring_bytes, resources.host_chunk_bytes,
                ring_status);
        if (!ring) {
            status = llama_kv_pager_host_status::ring_unavailable;
            return nullptr;
        }
        output->ledger_.gauge_set(ring_category, pinned,
                llama_cache_acct_measure::logical_payload,
                resources.host_ring_bytes);
        output->ledger_.gauge_set(ring_category, pinned,
                llama_cache_acct_measure::resident_allocated,
                resources.host_ring_bytes);
        output->ring_ = std::move(ring);
        std::vector<vbr_h2d_lane_binding> upload_lanes;
        upload_lanes.reserve(lanes.size());
        for (const auto & lane : lanes) {
            upload_lanes.push_back({
                {}, lane.device, lane.backend, lane.force_synchronous,
            });
        }
        output->upload_ring_ = vbr_h2d_chunk_ring::attach(
            output->ring_->shared_core(), upload_lanes);
        if (!output->upload_ring_) {
            status = llama_kv_pager_host_status::ring_unavailable;
            return nullptr;
        }
        if (resources.host_backend != nullptr && !lanes.empty() &&
            !lanes.front().force_synchronous) {
            const auto device = ggml_backend_get_device(resources.host_backend);
            if (device != nullptr) {
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(device, &props);
                output->async_enabled_ = props.caps.async && props.caps.events;
            }
        }
        // One worker owns the transfer backend and the direction-neutral ring.
        // Keep the descriptor queue no larger than the ring's physical
        // two-chunk minimum; a failed admission remains queued in the pager
        // and is retried at the next owner boundary.
        output->max_pending_ = std::max<size_t>(
                1, std::min<size_t>(2,
                    resources.host_ring_bytes / resources.host_chunk_bytes));
        if (output->async_enabled_) {
            output->worker_ = std::thread(
                    &llama_kv_pager_host::worker_main, output.get());
        }
        status = llama_kv_pager_host_status::ok;
        return output;
    } catch (...) {
        status = llama_kv_pager_host_status::accounting_failed;
        return nullptr;
    }
}

llama_kv_pager_host_result llama_kv_pager_host::seal(
        const llama_kv_page_record & page) noexcept {
    llama_kv_pager_host_result result;
    result.capture_status = vbr_selected_page_capture_status::invalid_argument;
    if (!ring_ || !provider_.prepare) {
        result.status = llama_kv_pager_host_status::not_configured;
        return result;
    }
    if (!llama_kv_page_id_valid(page.id, llama_kv_page_id_is_tail(page.id)) ||
        page.physical_slot == UINT32_MAX ||
        page.state == llama_kv_page_state::absent || page.pin_count != 0) {
        result.status = llama_kv_pager_host_status::invalid_page;
        return result;
    }
    prepared_capture prepared;
    if (!prepare(page, prepared)) {
        result.status = llama_kv_pager_host_status::prepare_failed;
        return result;
    }
    result = execute(page, prepared);
    if (result.status == llama_kv_pager_host_status::ok &&
            prepared.owner_snapshots.recheck &&
            !prepared.owner_snapshots.recheck(
                prepared.owner_snapshots.context, prepared.snapshot)) {
        vbr_selected_page_host_key key;
        key.source_namespace = resources_.host_source_namespace;
        key.child_id = resources_.host_child_id;
        key.stream_index = resources_.host_stream_index;
        key.page = page.id;
        {
            std::lock_guard<std::mutex> lock(catalog_mutex_);
            (void) catalog_.invalidate(key);
        }
        result.status = llama_kv_pager_host_status::capture_failed;
        result.capture_status = vbr_selected_page_capture_status::snapshot_changed;
    }
    release_prepared(prepared);
    return result;
}

bool llama_kv_pager_host::prepare(
        const llama_kv_page_record & page,
        prepared_capture & output) noexcept {
    if (!ring_ || !provider_.prepare) {
        return false;
    }
    if (!llama_kv_page_id_valid(page.id, llama_kv_page_id_is_tail(page.id)) ||
        page.physical_slot == UINT32_MAX ||
        page.state == llama_kv_page_state::absent || page.pin_count != 0) {
        return false;
    }
    try {
        output = {};
        if (!provider_.prepare(provider_.context, page, output.request,
                               output.sources, output.owner_snapshots)) {
            return false;
        }
        if (output.request.source_namespace != resources_.host_source_namespace ||
            output.request.child_id != resources_.host_child_id ||
            output.request.stream_index != resources_.host_stream_index) {
            return false;
        }
        if (!output.owner_snapshots.acquire ||
                !output.owner_snapshots.recheck ||
                !output.owner_snapshots.release ||
                !output.owner_snapshots.acquire(
                    output.owner_snapshots.context, output.request,
                    output.snapshot)) {
            return false;
        }
        output.snapshot_acquired = true;
        if (output.snapshot.source_namespace != output.request.source_namespace ||
                output.snapshot.child_id != output.request.child_id ||
                output.snapshot.stream_index != output.request.stream_index ||
                output.snapshot.pages.size() != output.request.pages.size() ||
                output.snapshot.units.size() != output.request.unit_count ||
                output.snapshot.unit_descriptors.size() != output.request.unit_count) {
            release_prepared(output);
            return false;
        }
        if (output.request.expected_unit_generations.size() !=
                output.request.unit_count) {
            output.request.expected_unit_generations.resize(
                    output.request.unit_count);
        }
        for (const auto & unit : output.snapshot.units) {
            if (unit.logical_unit_id >= output.request.unit_count) {
                release_prepared(output);
                return false;
            }
            output.request.expected_unit_generations[unit.logical_unit_id] =
                    unit.generation;
        }
        return true;
    } catch (...) {
        release_prepared(output);
        output = {};
        return false;
    }
}

bool llama_kv_pager_host::prepared_snapshot_acquire(
        void * context,
        const vbr_selected_page_capture_request & request,
        vbr_selected_page_capture_snapshot & output) noexcept {
    const auto * prepared =
            static_cast<const prepared_capture *>(context);
    if (prepared == nullptr ||
            request.source_namespace != prepared->snapshot.source_namespace ||
            request.child_id != prepared->snapshot.child_id ||
            request.stream_index != prepared->snapshot.stream_index ||
            request.pages.size() != prepared->snapshot.pages.size()) {
        return false;
    }
    for (size_t i = 0; i < request.pages.size(); ++i) {
        if (request.pages[i].identity != prepared->snapshot.pages[i]) {
            return false;
        }
    }
    output = prepared->snapshot;
    return true;
}

bool llama_kv_pager_host::prepared_snapshot_recheck(
        void * context,
        const vbr_selected_page_capture_snapshot & expected) noexcept {
    const auto * prepared =
            static_cast<const prepared_capture *>(context);
    if (prepared == nullptr ||
            expected.source_namespace != prepared->snapshot.source_namespace ||
            expected.child_id != prepared->snapshot.child_id ||
            expected.stream_index != prepared->snapshot.stream_index ||
            expected.pages != prepared->snapshot.pages ||
            expected.units.size() != prepared->snapshot.units.size() ||
            expected.unit_descriptors.size() !=
                prepared->snapshot.unit_descriptors.size()) {
        return false;
    }
    // The worker owns no live cache handle here. Compare the immutable
    // generation/schema tuple it acquired at the owner boundary instead of
    // calling back into mutable cache metadata.
    for (size_t i = 0; i < expected.units.size(); ++i) {
        const auto & lhs = expected.units[i];
        const auto & rhs = prepared->snapshot.units[i];
        if (lhs.source_namespace != rhs.source_namespace ||
                lhs.child_id != rhs.child_id ||
                lhs.logical_unit_id != rhs.logical_unit_id ||
                lhs.lineage_uuid != rhs.lineage_uuid ||
                lhs.controller_generation != rhs.controller_generation ||
                lhs.mutation_serial != rhs.mutation_serial ||
                lhs.generation.repr_gen != rhs.generation.repr_gen ||
                lhs.generation.publish_seq != rhs.generation.publish_seq ||
                lhs.generation.current_type != rhs.generation.current_type ||
                lhs.generation.last_source_type != rhs.generation.last_source_type ||
                lhs.generation.domain != rhs.generation.domain ||
                lhs.generation.promote_hops != rhs.generation.promote_hops ||
                lhs.generation.last_transition != rhs.generation.last_transition ||
                lhs.generation.flags != rhs.generation.flags ||
                lhs.shard_count != rhs.shard_count ||
                lhs.shard_topology_digest != rhs.shard_topology_digest) {
            return false;
        }
    }
    for (size_t i = 0; i < expected.unit_descriptors.size(); ++i) {
        const auto & lhs = expected.unit_descriptors[i];
        const auto & rhs = prepared->snapshot.unit_descriptors[i];
        if (lhs.child_id != rhs.child_id ||
                lhs.logical_unit_id != rhs.logical_unit_id ||
                lhs.lineage_uuid != rhs.lineage_uuid ||
                lhs.repr_gen != rhs.repr_gen ||
                lhs.current_type != rhs.current_type ||
                lhs.last_source_type != rhs.last_source_type ||
                lhs.side != rhs.side || lhs.layout != rhs.layout ||
                lhs.n_stream != rhs.n_stream || lhs.wm_cells != rhs.wm_cells ||
                lhs.codebook_digest != rhs.codebook_digest ||
                lhs.rotation_digest != rhs.rotation_digest ||
                lhs.meansub_digest != rhs.meansub_digest ||
                lhs.shards.size() != rhs.shards.size()) {
            return false;
        }
    }
    return true;
}

void llama_kv_pager_host::prepared_snapshot_release(
        void *, const vbr_selected_page_capture_snapshot &) noexcept {}

void llama_kv_pager_host::release_prepared(
        prepared_capture & prepared) noexcept {
    if (prepared.snapshot_acquired && prepared.owner_snapshots.release) {
        prepared.owner_snapshots.release(
                prepared.owner_snapshots.context, prepared.snapshot);
    }
    prepared.snapshot_acquired = false;
    prepared.owner_snapshots = {};
}

llama_kv_pager_host_result llama_kv_pager_host::execute(
        const llama_kv_page_record & page,
        prepared_capture & prepared) noexcept {
    (void) page;
    llama_kv_pager_host_result result;
    result.capture_status = vbr_selected_page_capture_status::invalid_argument;
    try {
        vbr_selected_page_capture capture;
        vbr_capture_stream_stats attempted;
        vbr_selected_page_capture_snapshot_provider snapshots {
            &prepared, prepared_snapshot_acquire,
            prepared_snapshot_recheck, prepared_snapshot_release,
        };
        result.capture_status = vbr_selected_page_capture_transfer(
                prepared.request, prepared.sources, resources_.host_capture_limits,
                snapshots, *ring_, capture, &attempted);
        result.transfer = attempted;
        if (result.capture_status != vbr_selected_page_capture_status::ok) {
            result.status = llama_kv_pager_host_status::capture_failed;
            return result;
        }
        vbr_selected_page_host_result published;
        {
            std::lock_guard<std::mutex> lock(catalog_mutex_);
            published = catalog_.publish(
                    capture, resources_.host_budget, false, 0);
        }
        result.catalog_status = published.status;
        result.pageable_bytes = published.pageable_bytes;
        result.metadata_bytes = published.metadata_bytes;
        result.pinned_bytes = published.pinned_bytes;
        if (published.status != vbr_selected_page_host_status::stored &&
            published.status != vbr_selected_page_host_status::alias) {
            result.status = llama_kv_pager_host_status::catalog_failed;
            return result;
        }
        result.status = llama_kv_pager_host_status::ok;
        return result;
    } catch (...) {
        result.status = llama_kv_pager_host_status::capture_failed;
        return result;
    }
}

llama_kv_pager_host_result llama_kv_pager_host::enqueue(
        const llama_kv_page_record & page, uint64_t content_version) noexcept {
    if (!async_enabled_) {
        return seal(page);
    }
    llama_kv_pager_host_result result;
    if (!ring_ || !provider_.prepare ||
            !llama_kv_page_id_valid(page.id, llama_kv_page_id_is_tail(page.id)) ||
            page.physical_slot == UINT32_MAX ||
            page.state == llama_kv_page_state::absent || page.pin_count != 0) {
        result.status = llama_kv_pager_host_status::invalid_page;
        return result;
    }
    try {
        std::shared_ptr<pending_capture> job(new pending_capture);
        job->page = page;
        job->content_version = content_version;
        if (!prepare(page, job->prepared)) {
            result.status = llama_kv_pager_host_status::prepare_failed;
            return result;
        }
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            if (pending_.size() + active_.size() + completed_.size() >=
                    max_pending_) {
                release_prepared(job->prepared);
                result.status = llama_kv_pager_host_status::ring_unavailable;
                return result;
            }
            // Preparation is deliberately complete before this lock handoff:
            // the worker receives immutable page/source/snapshot metadata, not
            // an instruction to traverse mutable cache vectors later.
            pending_.push_back(std::move(job));
        }
        worker_cv_.notify_one();
        result.status = llama_kv_pager_host_status::ok;
        result.queued = true;
        return result;
    } catch (...) {
        result.status = llama_kv_pager_host_status::capture_failed;
        return result;
    }
}

size_t llama_kv_pager_host::drain(
        std::vector<llama_kv_pager_host_completion> & output) noexcept {
    output.clear();
    try {
        std::deque<completed_capture> completed;
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            completed.swap(completed_);
            worker_cv_.notify_all();
        }
        output.reserve(completed.size());
        for (auto & item : completed) {
            if (item.completion.result.status == llama_kv_pager_host_status::ok &&
                    item.prepared.owner_snapshots.recheck &&
                    !item.prepared.owner_snapshots.recheck(
                        item.prepared.owner_snapshots.context,
                        item.prepared.snapshot)) {
                vbr_selected_page_host_key key;
                key.source_namespace = resources_.host_source_namespace;
                key.child_id = resources_.host_child_id;
                key.stream_index = resources_.host_stream_index;
                key.page = item.completion.page;
                {
                    std::lock_guard<std::mutex> lock(catalog_mutex_);
                    (void) catalog_.invalidate(key);
                }
                item.completion.result.status =
                        llama_kv_pager_host_status::capture_failed;
                item.completion.result.capture_status =
                        vbr_selected_page_capture_status::snapshot_changed;
            }
            output.push_back(std::move(item.completion));
            release_prepared(item.prepared);
        }
    } catch (...) {
        // `completed` is intentionally local to keep the queue drained even
        // when a caller's output allocation fails. Any item already moved to
        // output has released its owner snapshot above.
        output.clear();
    }
    return output.size();
}

bool llama_kv_pager_host::completion_ready() const noexcept {
    try {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        return !completed_.empty();
    } catch (...) {
        return false;
    }
}

size_t llama_kv_pager_host::wait() noexcept {
    try {
        std::unique_lock<std::mutex> lock(worker_mutex_);
        worker_cv_.wait(lock, [&] {
            return pending_.empty() && active_.empty();
        });
        return completed_.size();
    } catch (...) {
        return 0;
    }
}

void llama_kv_pager_host::worker_main() noexcept {
    for (;;) {
        std::shared_ptr<pending_capture> job;
        {
            std::unique_lock<std::mutex> lock(worker_mutex_);
            worker_cv_.wait(lock, [&] {
                return worker_stop_ || !pending_.empty();
            });
            if (pending_.empty()) {
                if (worker_stop_) return;
                continue;
            }
            job = std::move(pending_.front());
            pending_.pop_front();
            active_.push_back(job);
        }

        bool cancelled = false;
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            cancelled = job->cancelled;
        }
        llama_kv_pager_host_result result;
        if (cancelled) {
            result.status = llama_kv_pager_host_status::capture_failed;
        } else {
            result = execute(job->page, job->prepared);
        }
        {
            {
                std::lock_guard<std::mutex> lock(worker_mutex_);
                cancelled = job->cancelled;
            }
            if (cancelled) {
                vbr_selected_page_host_key key;
                key.source_namespace = resources_.host_source_namespace;
                key.child_id = resources_.host_child_id;
                key.stream_index = resources_.host_stream_index;
                key.page = job->page.id;
                // Invalidate again after execute(): invalidate() may have
                // raced the final catalog publication while the copy was in
                // flight.
                std::lock_guard<std::mutex> catalog_lock(catalog_mutex_);
                (void) catalog_.invalidate(key);
            }
            std::unique_lock<std::mutex> lock(worker_mutex_);
            if (!cancelled && result.status == llama_kv_pager_host_status::ok) {
                completed_.push_back({ { job->page.id, job->content_version,
                                         std::move(result) },
                                       std::move(job->prepared) });
            } else {
                if (cancelled) {
                    result.status = llama_kv_pager_host_status::capture_failed;
                }
                completed_.push_back({ { job->page.id, job->content_version,
                                         std::move(result) },
                                       std::move(job->prepared) });
            }
            active_.erase(std::remove(active_.begin(), active_.end(), job),
                          active_.end());
            worker_cv_.notify_all();
        }
    }
}

bool llama_kv_pager_host::invalidate(const llama_kv_page_id & page) noexcept {
    vbr_selected_page_host_key key;
    key.source_namespace = resources_.host_source_namespace;
    key.child_id = resources_.host_child_id;
    key.stream_index = resources_.host_stream_index;
    key.page = page;
    bool invalidated = false;
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        for (const auto & job : pending_) {
            if (job->page.id == page) {
                job->cancelled = true;
                invalidated = true;
            }
        }
        for (const auto & job : active_) {
            if (job->page.id == page) {
                job->cancelled = true;
                invalidated = true;
            }
        }
        for (auto & item : completed_) {
            if (item.completion.page == page) {
                item.completion.result.status =
                        llama_kv_pager_host_status::capture_failed;
                item.completion.result.capture_status =
                        vbr_selected_page_capture_status::snapshot_changed;
                invalidated = true;
            }
        }
    }
    {
        std::lock_guard<std::mutex> lock(catalog_mutex_);
        invalidated = catalog_.invalidate(key) || invalidated;
    }
    return invalidated;
}

vbr_selected_page_host_catalog_snapshot llama_kv_pager_host::snapshot() const noexcept {
    std::lock_guard<std::mutex> lock(catalog_mutex_);
    return catalog_.snapshot();
}

std::vector<vbr_selected_page_host_view> llama_kv_pager_host::pages() const noexcept {
    std::lock_guard<std::mutex> lock(catalog_mutex_);
    return catalog_.pages();
}

std::vector<llama_kv_page_id> llama_kv_pager_host::page_ids(llama_pos begin, llama_pos end) const {
    std::lock_guard<std::mutex> lock(catalog_mutex_);
    return catalog_.page_ids(begin, end);
}

bool llama_kv_pager_host::find_page(
        const llama_kv_page_id & page,
        vbr_selected_page_host_view & output) const noexcept {
    vbr_selected_page_host_key key;
    key.source_namespace = resources_.host_source_namespace;
    key.child_id = resources_.host_child_id;
    key.stream_index = resources_.host_stream_index;
    key.page = page;
    std::lock_guard<std::mutex> lock(catalog_mutex_);
    return catalog_.find_copy(key, output);
}

std::vector<llama_kv_page_record> llama_kv_pager::exact_page_records(
        int32_t sequence_id) const noexcept {
    std::vector<llama_kv_page_record> output;
    if (sequence_id < 0 || !snapshot_.initialized) {
        return output;
    }
    try {
        const auto resident = residency(sequence_id);
        output = resident.pages();
        std::set<logical_page_key> resident_keys;
        for (const auto & page : output) resident_keys.insert(stable_page_identity_key(page.id));
        for (const auto & entry : logical_catalogue_) {
            const auto & logical = entry.second;
            const auto & id = logical.id;
            if (id.sequence_id != sequence_id || id.logical_page >= snapshot_.logical_page_count) {
                continue;
            }
            if (resident_keys.find(entry.first) != resident_keys.end()) {
                continue;
            }
            // The catalogue retains canonical bytes after a live transaction
            // drops GPU residency. Its old physical slot is NOT ownership:
            // it may now hold another page. Normalize every nonresident at
            // this authority boundary, before selectors or rerank read it.
            auto cold = logical;
            cold.physical_slot = UINT32_MAX;
            cold.state = llama_kv_page_state::host_clean;
            cold.dirty = false;
            cold.pin_count = 0;
            cold.consumer_events = 0;
            output.push_back(cold);
        }
        std::sort(output.begin(), output.end(),
                [](const llama_kv_page_record & lhs,
                   const llama_kv_page_record & rhs) {
            if (lhs.id.logical_page != rhs.id.logical_page) {
                return lhs.id.logical_page < rhs.id.logical_page;
            }
            return lhs.id.attention_layer < rhs.id.attention_layer;
        });
    } catch (...) {
        output.clear();
    }
    return output;
}

namespace {

struct live_transfer_context {
    llama_kv_pager * pager = nullptr;
    llama_kv_residency_pool * pool = nullptr;
    uint64_t epoch = 0;
    std::vector<vbr_selected_page_host_view> host_pages;
    std::vector<llama_kv_page_record> desired;
};

// A canonical host object is bundle-scoped (attention_layer == UINT32_MAX).
// A transfer may be layer-scoped, so its concrete layer identity is allowed
// to resolve to that same bundle. The reverse direction is intentionally not
// allowed: a bundle request must never consume a layer-only host object.
bool same_canonical_host_page(
        const llama_kv_page_id & requested,
        const llama_kv_page_id & host) noexcept {
    if (requested == host) return true;
    if (requested.attention_layer == UINT32_MAX &&
        host.attention_layer != UINT32_MAX) return false;
    auto requested_bundle = requested;
    auto host_bundle = host;
    requested_bundle.attention_layer = UINT32_MAX;
    host_bundle.attention_layer = UINT32_MAX;
    return requested_bundle == host_bundle;
}

const vbr_selected_page_host_view * live_host_page(
        const live_transfer_context & context, uint32_t page_index) noexcept {
    if (page_index >= context.host_pages.size()) return nullptr;
    return &context.host_pages[page_index];
}

bool live_host_read(void * opaque, uint32_t page_index, uint64_t offset,
        uint8_t * destination, size_t size) noexcept {
    auto * context = static_cast<live_transfer_context *>(opaque);
    const auto * page = context != nullptr ? live_host_page(*context, page_index) : nullptr;
    if (!page || !destination || size == 0) return false;
    uint64_t cursor = 0;
    for (const auto & unit : page->page.units) {
        if (!unit.bytes) return false;
        if (offset < cursor + unit.bytes->size()) {
            const uint64_t local = offset - cursor;
            if (local > unit.bytes->size() || size > unit.bytes->size() - local) return false;
            return unit.bytes->read(local, destination, size);
        }
        if (cursor > UINT64_MAX - unit.bytes->size()) return false;
        cursor += unit.bytes->size();
    }
    return false;
}

bool live_has_host(void * opaque, const llama_kv_page_id & id,
        uint64_t useful_bytes) noexcept {
    auto * context = static_cast<live_transfer_context *>(opaque);
    if (!context) return false;
    for (const auto & page : context->host_pages) {
        if (!same_canonical_host_page(id, page.page.identity)) continue;
        uint64_t bytes = 0;
        for (const auto & unit : page.page.units) {
            if (!unit.bytes || unit.bytes->size() > UINT64_MAX - bytes) return false;
            bytes += unit.bytes->size();
        }
        // A concrete layer promotion reads only its two units from the
        // canonical full bundle. The plan has already authenticated every
        // run and its offset; requiring the bundle to be at least as large as
        // the bounded request keeps this check valid for both scopes.
        return useful_bytes != 0 && bytes >= useful_bytes;
    }
    return false;
}

bool live_recheck_transfer(void * opaque,
        const llama_kv_residency_completion & completion) noexcept {
    auto * context = static_cast<live_transfer_context *>(opaque);
    if (!context || !context->pager || context->pager->residency().epoch() != context->epoch) {
        return false;
    }
    return std::any_of(context->desired.begin(), context->desired.end(),
            [&](const auto & page) {
                return page.id == completion.page &&
                    page.physical_slot == completion.physical_slot;
            });
}

bool live_drop(void * opaque, const llama_kv_page_record & page) noexcept {
    auto * context = static_cast<live_transfer_context *>(opaque);
    if (!context || !context->pool) return false;
    bool dropped = false;
    const auto status = context->pool->drop_logical_page(page.id, dropped);
    return status == llama_kv_residency_pool_status::ok && dropped;
}

bool live_restore(void * opaque, const llama_kv_page_record & page) noexcept {
    auto * context = static_cast<live_transfer_context *>(opaque);
    return context && context->pool &&
        context->pool->restore_logical_page(page) == llama_kv_residency_pool_status::ok;
}

bool live_recheck_table(void * opaque, uint64_t epoch,
        const std::vector<llama_kv_page_record> & desired) noexcept {
    auto * context = static_cast<live_transfer_context *>(opaque);
    if (!context || !context->pager || !context->pool ||
        context->pager->residency().epoch() != epoch) return false;
    for (const auto & page : desired) {
        uint32_t slot = UINT32_MAX;
        if (!context->pool->find_logical_page(page.id, slot) ||
            slot != page.physical_slot) return false;
    }
    return true;
}

} // namespace

const char * llama_kv_pager_status_name(llama_kv_pager_status status) noexcept {
    switch (status) {
        case llama_kv_pager_status::ok: return "ok";
        case llama_kv_pager_status::disabled: return "disabled";
        case llama_kv_pager_status::invalid_geometry: return "invalid_geometry";
        case llama_kv_pager_status::unsupported_authority: return "unsupported_authority";
        case llama_kv_pager_status::missing_backend: return "missing_backend";
        case llama_kv_pager_status::host_budget: return "host_budget";
        case llama_kv_pager_status::admission: return "admission";
        case llama_kv_pager_status::allocation: return "allocation";
        case llama_kv_pager_status::realized_mismatch: return "realized_mismatch";
        case llama_kv_pager_status::overflow: return "overflow";
    }
    return "invalid";
}

void llama_kv_pager::reconcile_live_target(
        const std::vector<llama_kv_page_record> & target) noexcept {
    try {
        // A live-policy commit can replace the in-memory mirror while an
        // asynchronous host seal is still completing.  Cancel captures whose
        // immutable page identity is no longer retained before their mirror
        // is recycled; otherwise a later completion can never authenticate to
        // a page_state and the recycled state may carry its old version.
        drain_host_completions();
        if (host_) {
            for (const auto & state : pages_) {
                if (!state.present || !state.host_inflight) continue;
                const bool retained = std::any_of(target.begin(), target.end(),
                        [&](const auto & page) {
                    return page.id == state.record.id &&
                        page.content_version == state.host_inflight_version;
                });
                if (!retained) {
                    (void) host_->invalidate(state.record.id);
                }
            }
        }
        llama_kv_page_id old_current;
        bool had_current = current_page_index_ < pages_.size() &&
            pages_[current_page_index_].present;
        if (had_current) old_current = pages_[current_page_index_].record.id;
        std::fill(slot_pages_.begin(), slot_pages_.end(), -1);
        current_page_index_ = UINT32_MAX;
        for (const auto & page : target) {
            page_state * state = nullptr;
            for (auto & candidate : pages_) {
                if (candidate.present && candidate.record.id == page.id) {
                    state = &candidate;
                    break;
                }
            }
            const bool preserve_host_inflight = state != nullptr &&
                state->host_inflight &&
                state->host_inflight_version == page.content_version;
            const uint64_t preserved_host_inflight_version =
                preserve_host_inflight ? state->host_inflight_version : 0;
            if (state == nullptr) {
                for (auto & candidate : pages_) {
                    if (!candidate.present) {
                        state = &candidate;
                        break;
                    }
                }
            }
            if (state == nullptr) {
                pages_.push_back({});
                state = &pages_.back();
            }
            state->record = page;
            state->present = true;
            state->content_version = page.content_version;
            state->host_content_version = page.host_valid
                ? page.content_version : 0;
            state->host_inflight = preserve_host_inflight;
            state->host_inflight_version = preserved_host_inflight_version;
            const bool needs_host_seal = host_ != nullptr &&
                (!page.host_valid || page.dirty ||
                 state->host_content_version != page.content_version);
            const bool needs_summary = routing_summary_provider_.build != nullptr &&
                state->summary_content_version != page.content_version;
            // Reconciliation replaces the live-policy mirror after a table
            // publication. Keep immutable maintenance work visible across that
            // boundary so a later decode fence can seal host bytes and publish
            // the content-version-matched routing summary.
            state->maintenance_pending = !preserve_host_inflight &&
                (needs_host_seal || needs_summary);
            state->completed_segments = snapshot_.geometry.attention_layers * 2;
            const uint32_t rows = uint32_t(std::min<uint64_t>(
                    snapshot_.geometry.page_tokens,
                    uint64_t(std::max<llama_pos>(0,
                        page.id.position_end - page.id.position_begin))));
            state->valid_rows.assign(snapshot_.geometry.page_tokens, 0);
            std::fill(state->valid_rows.begin(), state->valid_rows.begin() + rows, 1);
            if (page.physical_slot < slot_pages_.size()) {
                slot_pages_[page.physical_slot] = int32_t(state - pages_.data());
            }
            if (had_current && page.id == old_current) {
                current_page_index_ = uint32_t(state - pages_.data());
            }
        }
        for (auto & state : pages_) {
            if (!state.present) continue;
            const bool retained = std::any_of(target.begin(), target.end(),
                    [&](const auto & page) { return page.id == state.record.id; });
            if (!retained) state = {};
        }
        rebuild_maintenance_queue();
    } catch (...) {
        // The immutable residency table remains authoritative if host-side
        // mirror maintenance cannot allocate; the next quiet boundary retries
        // reconciliation before issuing another transaction.
    }
}

llama_kv_live_policy_result llama_kv_pager::apply_live_policy(
        const llama_kv_live_policy_boundary & boundary,
        const llama_kv_residency_transfer_transport & transport,
        const llama_kv_residency_transaction_hooks & hooks) noexcept {
    llama_kv_live_policy_result output;
    if (!snapshot_.initialized || !residency_pool_) {
        output.status = llama_kv_live_policy_status::not_configured;
        output.base_epoch = residency_.snapshot().epoch();
        return output;
    }
    output = llama_kv_live_policy_apply(
            residency_, *residency_pool_, boundary, residency_backend_,
            transport, hooks);
    if (output.published) {
        reconcile_live_target(output.target_pages);
    }
    const auto add = [](uint64_t & target, uint64_t value) {
        target = value > std::numeric_limits<uint64_t>::max() - target
            ? std::numeric_limits<uint64_t>::max() : target + value;
    };
    const auto & counters = output.transaction.transfer_counters;
    add(transfer_counters_.queued, counters.queued);
    add(transfer_counters_.submitted, counters.submitted);
    add(transfer_counters_.copied_useful_bytes, counters.copied_useful_bytes);
    add(transfer_counters_.copied_aligned_bytes, counters.copied_aligned_bytes);
    add(transfer_counters_.waits, counters.waits);
    add(transfer_counters_.cancellations, counters.cancellations);
    add(transfer_counters_.stale_completions, counters.stale_completions);
    add(transfer_counters_.event_completions, counters.event_completions);
    add(transfer_counters_.evictions, counters.evictions);
    add(transfer_counters_.backpressure_waits, counters.backpressure_waits);
    add(transfer_counters_.transfer_time_us, counters.transfer_time_us);
    add(transfer_counters_.map_failures, counters.map_failures);
    const auto add_direction = [&](llama_kv_residency_transfer_counters & target,
                                   const llama_kv_residency_transfer_counters & source) {
        add(target.queued, source.queued);
        add(target.submitted, source.submitted);
        add(target.copied_useful_bytes, source.copied_useful_bytes);
        add(target.copied_aligned_bytes, source.copied_aligned_bytes);
        add(target.waits, source.waits);
        add(target.cancellations, source.cancellations);
        add(target.stale_completions, source.stale_completions);
        add(target.event_completions, source.event_completions);
        add(target.evictions, source.evictions);
        add(target.backpressure_waits, source.backpressure_waits);
        add(target.transfer_time_us, source.transfer_time_us);
        add(target.map_failures, source.map_failures);
    };
    add_direction(h2d_counters_, output.transaction.h2d_counters);
    add_direction(d2h_counters_, output.transaction.d2h_counters);
    add(promotion_pages_, output.transaction.loaded_pages);
    add(eviction_pages_, output.transaction.dropped_pages);
    return output;
}

llama_kv_live_policy_result llama_kv_pager::apply_live_policy(
        const llama_kv_live_policy_boundary & boundary) noexcept {
    llama_kv_live_policy_result output;
    if (!snapshot_.initialized || !residency_pool_ || !host_ ||
        !residency_adapter_ || !upload_ring()) {
        output.status = llama_kv_live_policy_status::not_configured;
        output.base_epoch = residency_.snapshot().epoch();
        return output;
    }
    if (residency_pool_->reconcile(residency_.snapshot()) !=
            llama_kv_residency_pool_status::ok) {
        output.status = llama_kv_live_policy_status::transaction_failed;
        output.base_epoch = residency_.snapshot().epoch();
        return output;
    }
    live_transfer_context context;
    context.pager = this;
    context.pool = residency_pool_.get();
    context.epoch = boundary.snapshot.epoch();
    try {
        const auto host_pages = host_->pages();
        for (const auto & transfer : boundary.transaction.transfers) {
            if (transfer.direction != llama_kv_residency_transfer_direction::h2d_promotion) continue;
            for (const auto & page : transfer.pages) {
                const auto found = std::find_if(host_pages.begin(), host_pages.end(),
                        [&](const auto & value) {
                    return same_canonical_host_page(page.page, value.page.identity);
                });
                if (found == host_pages.end()) {
                    output.status = llama_kv_live_policy_status::missing_host_source;
                    output.base_epoch = residency_.snapshot().epoch();
                    return output;
                }
                context.host_pages.push_back(*found);
                context.desired.push_back({ page.page, page.physical_slot,
                        llama_kv_page_state::gpu_host_clean, true, false, 0 });
            }
        }
        llama_kv_residency_transfer_transport transport;
        transport.upload_ring = upload_ring();
        // Keep the bounded upload ring's event path enabled for promotion.
        // The transaction publishes the residency table only after every
        // chunk completion and its epoch/identity recheck, so asynchronous
        // H2D can overlap host reads without exposing an incomplete mapping.
        transport.force_synchronous = false;
        transport.context = &context;
        transport.host_read = live_host_read;
        transport.recheck = live_recheck_transfer;

        llama_kv_residency_transaction_hooks hooks;
        hooks.context = &context;
        hooks.drop_clean = live_drop;
        hooks.restore_clean = live_restore;
        hooks.has_clean_host = live_has_host;
        hooks.recheck = live_recheck_table;
        return apply_live_policy(boundary, transport, hooks);
    } catch (...) {
        output.status = llama_kv_live_policy_status::transaction_failed;
        output.base_epoch = residency_.snapshot().epoch();
        return output;
    }
}

const char * llama_kv_pager_write_status_name(llama_kv_pager_write_status status) noexcept {
    switch (status) {
        case llama_kv_pager_write_status::ok: return "ok";
        case llama_kv_pager_write_status::disabled: return "disabled";
        case llama_kv_pager_write_status::invalid_position: return "invalid_position";
        case llama_kv_pager_write_status::no_victim: return "no_victim";
        case llama_kv_pager_write_status::all_pinned: return "all_pinned";
        case llama_kv_pager_write_status::stale_generation: return "stale_generation";
        case llama_kv_pager_write_status::transaction: return "transaction";
        case llama_kv_pager_write_status::overflow: return "overflow";
        case llama_kv_pager_write_status::pending_copy: return "pending_copy";
    }
    return "invalid";
}

bool llama_kv_pager_plan(const llama_kv_pager_config & config,
        const llama_kv_pager_geometry & geometry, llama_kv_pager_resources resources,
        llama_kv_pager_snapshot & output, llama_kv_pager_status & status) noexcept {
    output = {};
    status = llama_kv_pager_status::invalid_geometry;
    if (!config.enabled()) { status = llama_kv_pager_status::disabled; return true; }
    std::string error;
    if (!config.validate(error) || geometry.context_tokens == 0 || geometry.page_tokens == 0 ||
        geometry.page_tokens != config.page_size || geometry.attention_layers == 0 ||
        geometry.kv_heads == 0 || geometry.key_length == 0 || geometry.value_length == 0 ||
        geometry.page_bytes == 0) return false;
    if (!geometry.unit_descriptors.empty()) {
        if (geometry.unit_descriptors.size() != size_t(geometry.attention_layers) * 2) {
            return false;
        }
        for (uint32_t unit = 0; unit < geometry.unit_descriptors.size(); ++unit) {
            const auto & descriptor = geometry.unit_descriptors[unit];
            if (descriptor.logical_unit_id != unit || descriptor.layer != unit / 2 ||
                descriptor.side != unit % 2 || descriptor.type == GGML_TYPE_COUNT ||
                descriptor.row_bytes == 0 || descriptor.page_bytes == 0) return false;
        }
    }
    if (resources.duplicate_representation_authority) { status = llama_kv_pager_status::unsupported_authority; return false; }
    const uint64_t logical = (geometry.context_tokens - 1) / geometry.page_tokens + 1;
    if (logical > std::numeric_limits<uint32_t>::max()) {
        status = llama_kv_pager_status::overflow;
        return false;
    }
    if (!resources.host_budget_known || resources.host_budget_bytes == 0) { status = llama_kv_pager_status::host_budget; return false; }
    if (!mul(logical, sizeof(llama_kv_page_id), resources.host_metadata_bytes) ||
        resources.host_metadata_bytes > resources.host_budget_bytes) { status = llama_kv_pager_status::host_budget; return false; }
    auto & admission = resources.admission;
    admission.page_tokens = geometry.page_tokens;
    admission.logical_page_count = logical;
    admission.target_page_bytes = geometry.page_bytes;
    admission.user_page_cap = config.hot_pages.automatic ? 0 : config.hot_pages.value;
    admission.physical_page_cap = resources.physical_page_cap;
    admission.allocation_granularity = resources.allocator_granularity;
    const auto result = llama_cache_budget_admit(admission);
    if (result.refusal != llama_cache_budget_admission_refusal::none || !result.accepted) {
        status = llama_kv_pager_status::admission; output.admission = result; return false;
    }
    uint64_t rows = 0, bytes = 0;
    if (!mul(result.admitted_pages, geometry.page_tokens, rows) ||
        !mul(result.admitted_pages, result.page_charge_bytes, bytes)) { status = llama_kv_pager_status::overflow; return false; }
    output.geometry = geometry;
    output.admission = result;
    output.router_refresh_tokens = config.router_refresh_tokens;
    output.logical_page_count = uint32_t(logical);
    output.physical_page_count = uint32_t(result.admitted_pages);
    const uint64_t anchor_tokens = config.pin_recent.automatic
        ? 0 : config.pin_recent.value;
    const uint64_t anchor_pages =
        (anchor_tokens + geometry.page_tokens - 1) / geometry.page_tokens;
    // MTP capacity is the logical draft context length, not generation slack.
    // Only explicitly admitted in-flight transfer destinations are counted
    // here as mandatory extra GPU pages.
    const uint64_t slack_pages = resources.admission.transfer_destination_pages;
    // One page suited 400-token throughput samples but is too short for
    // ordinary tool use and multi-thousand-token reasoning. Reserve a rolling
    // quarter of H (up to 16K tokens) for new query/output state. This partitions
    // the existing pool; it does not allocate more K/V or CUDA scratch.
    const uint32_t auto_generation_pages = std::max<uint32_t>(1,
        std::min<uint32_t>(output.physical_page_count / 4,
            std::max<uint32_t>(1, 16384 / geometry.page_tokens)));
    const uint32_t generation_tokens = config.generation_tail_tokens.automatic
        ? auto_generation_pages * geometry.page_tokens : config.generation_tail_tokens.value;
    llama_kv_pager_turn_geometry turn_geometry;
    if (anchor_pages > UINT32_MAX || slack_pages > UINT32_MAX ||
        !llama_kv_pager_derive_turn_geometry(
            output.physical_page_count, geometry.page_tokens, generation_tokens,
            uint32_t(anchor_pages), uint32_t(slack_pages),
            turn_geometry, config.retrieval_pages.automatic
                ? UINT32_MAX : config.retrieval_pages.value)) {
        status = llama_kv_pager_status::admission;
        output.admission = result;
        return false;
    }
    output.retrieval_pages = turn_geometry.retrieval_pages;
    output.generation_pages = turn_geometry.generation_pages;
    output.generation_tail_tokens = turn_geometry.generation_tokens;
    output.physical_rows = rows;
    output.physical_bytes = bytes;
    uint64_t slab_offset = 0;
    if (output.geometry.layer_k_page_bytes.empty() &&
        output.geometry.layer_v_page_bytes.empty()) {
        // Synthetic/legacy geometry used by admission-only callers has no
        // layer slab map; its page charge remains the complete opaque page.
        slab_offset = output.physical_bytes;
    } else if (output.geometry.layer_k_page_bytes.size() !=
            output.geometry.layer_k_offsets.size() ||
        output.geometry.layer_v_page_bytes.size() !=
            output.geometry.layer_v_offsets.size()) {
        status = llama_kv_pager_status::invalid_geometry;
        return false;
    } else {
        for (size_t i = 0; i < output.geometry.layer_k_offsets.size(); ++i) {
            const uint64_t k_span = uint64_t(output.physical_page_count) *
                output.geometry.layer_k_page_bytes[i];
            const uint64_t v_span = uint64_t(output.physical_page_count) *
                output.geometry.layer_v_page_bytes[i];
            if (slab_offset > UINT64_MAX - k_span ||
                slab_offset + k_span > UINT64_MAX - v_span) {
                status = llama_kv_pager_status::overflow;
                return false;
            }
            output.geometry.layer_k_offsets[i] = slab_offset;
            output.geometry.layer_v_offsets[i] = slab_offset + k_span;
            slab_offset += k_span + v_span;
        }
    }
    if (slab_offset != output.physical_bytes) {
        status = llama_kv_pager_status::invalid_geometry;
        return false;
    }
    if (!output.geometry.layer_k_page_bytes.empty()) {
        try {
            output.geometry.layer_slot_counts.assign(
                    output.geometry.attention_layers,
                    output.physical_page_count);
            output.geometry.layer_slot_bases.resize(
                    output.geometry.attention_layers);
            uint64_t total_slots = 0;
            for (uint32_t layer = 0; layer < output.geometry.attention_layers; ++layer) {
                if (total_slots > UINT32_MAX) {
                    status = llama_kv_pager_status::overflow;
                    return false;
                }
                output.geometry.layer_slot_bases[layer] = uint32_t(total_slots);
                total_slots += output.physical_page_count;
            }
            if (total_slots > UINT32_MAX) {
                status = llama_kv_pager_status::overflow;
                return false;
            }
            output.physical_layer_slot_count = uint32_t(total_slots);
        } catch (...) {
            status = llama_kv_pager_status::overflow;
            return false;
        }
    }
    output.host_metadata_bytes = resources.host_metadata_bytes;
    output.mtp_rows = resources.admission.mtp_tokens;
    output.host_budget_bytes = resources.host_budget_bytes;
    output.vram_budget_bytes = resources.admission.user_budget_bytes != 0
        ? resources.admission.user_budget_bytes : result.usable_device_bytes;
    status = llama_kv_pager_status::ok;
    return true;
}

llama_kv_pager_turn_state llama_kv_pager::turn_state(int32_t sequence_id) const {
    const auto found = turn_states_.find(sequence_id);
    return found == turn_states_.end() ? llama_kv_pager_turn_state{} : found->second;
}

llama_kv_pager_turn_phase llama_kv_pager::turn_phase(int32_t sequence_id) const noexcept {
    const auto found = turn_states_.find(sequence_id);
    return found == turn_states_.end() ? llama_kv_pager_turn_phase::idle : found->second.phase;
}

bool llama_kv_pager::set_request_retention(int32_t sequence_id, int64_t instruction_end,
        const std::vector<std::pair<int64_t, int64_t>> & recent, int64_t query_start, int64_t query_end, int64_t /* planned_end */) {
    if (sequence_id < 0 || instruction_end < 0 || query_start < 0 || snapshot_.geometry.page_tokens == 0) return false;
    const uint64_t width = snapshot_.geometry.page_tokens;
    const uint64_t prefix_pages = (uint64_t(instruction_end) + width - 1) / width;
    uint32_t generation_pages = snapshot_.generation_pages;
    uint32_t retrieval_pages = snapshot_.retrieval_pages;
    if (automatic_generation_tail_) {
        const uint32_t minimum = 1 + snapshot_.admission.transfer_destination_pages;
        const uint32_t available = prefix_pages + 2 < snapshot_.physical_page_count
            ? uint32_t(snapshot_.physical_page_count - prefix_pages - 2) : 0;
        if (instruction_end > 0 && available < minimum) return false;
        const uint32_t max_generation = instruction_end > 0
            ? std::min(snapshot_.physical_page_count / 2, available)
            : snapshot_.physical_page_count / 2;
        const uint32_t base = std::max<uint32_t>(minimum,
            std::max<uint32_t>(1, std::min<uint32_t>(snapshot_.physical_page_count / 4,
                std::max<uint32_t>(1, 16384 / width))));
        // max_tokens is an output ceiling, not a demand to reserve that many
        // resident rows. G rolls and recycles sealed pages, so a large client
        // ceiling must not silently halve useful historical attention even
        // for a short tool reply. Keep automatic G stable at H/4, <=16K;
        // explicit generation-tail settings still override this policy.
        generation_pages = std::max<uint32_t>(minimum,
            std::min(max_generation, base));
        retrieval_pages = std::min(configured_retrieval_pages_, snapshot_.physical_page_count - generation_pages);
    }
    const auto commit_budgets = [&]() {
        snapshot_.generation_pages = generation_pages;
        snapshot_.generation_tail_tokens = uint32_t(uint64_t(generation_pages) * width);
        snapshot_.retrieval_pages = retrieval_pages;
    };
    if (instruction_end == 0 && recent.empty()) {
        commit_budgets();
        request_retained_pages_.erase(sequence_id);
        return true;
    }
    // Leave generation slack plus a crossing microbatch free. An instruction
    // prefix which cannot fit is an explicit capacity error, never silent loss.
    const uint32_t reserve = generation_pages + 2;
    if (prefix_pages + reserve > snapshot_.physical_page_count) return false;
    std::vector<uint32_t> pages;
    for (uint32_t page = 0; page < prefix_pages; ++page) pages.push_back(page);
    const uint64_t query_pages = query_end > query_start
        ? (uint64_t(query_end - 1) / width - uint64_t(query_start) / width + 1) : 0;
    const uint64_t extra_query_pages = query_pages > generation_pages ? query_pages - generation_pages : 0;
    const uint64_t ordinary_history_budget = retrieval_pages > extra_query_pages
        ? retrieval_pages - extra_query_pages : 0;
    const uint64_t first_query_page = uint64_t(query_start) / width;
    // A boundary page shared with Q is already charged to the query window.
    // For Q longer than H, its existing rolling window must leave the
    // instruction anchors in R, not silently displace those anchors.
    const uint64_t history_budget = std::max(ordinary_history_budget, std::min(prefix_pages, first_query_page));
    const uint64_t prefix_history = std::min(prefix_pages, first_query_page);
    const uint64_t ranked_reserve = std::min<uint64_t>(history_budget - prefix_history,
        std::max<uint64_t>(1, history_budget / 8));
    const uint64_t retained_history_limit = history_budget - ranked_reserve;
    const size_t limit = std::min<size_t>(snapshot_.physical_page_count - reserve,
            pages.size() + snapshot_.physical_page_count / 2);
    for (const auto & range : recent) {
        if (range.first < 0 || range.second <= range.first || range.second > query_start) continue;
        const uint64_t first = uint64_t(range.first) / width;
        if (first >= first_query_page) continue;
        // A partial page shared with Q belongs to the rolling Q/output window,
        // not historical retention. Pinning it for the whole turn prevents its
        // eventual reuse after generation advances beyond G. An instruction
        // page remains protected through the prefix admission above.
        const uint64_t last = std::min((uint64_t(range.second) - 1) / width, first_query_page - 1);
        if (last >= snapshot_.logical_page_count || last - first + 1 > limit) continue;
        auto next = pages;
        for (uint32_t page = uint32_t(first); page <= last; ++page) next.push_back(page);
        std::sort(next.begin(), next.end());
        next.erase(std::unique(next.begin(), next.end()), next.end());
        // Fit ordered recent ranges without consuming the ranked-history or
        // write reserve; oversized optional spans remain rank candidates.
        const size_t history_count = size_t(std::lower_bound(next.begin(), next.end(), first_query_page) - next.begin());
        if (next.size() <= limit && history_count <= retained_history_limit) pages = std::move(next);
    }
    request_retained_pages_[sequence_id] = std::move(pages);
    commit_budgets();
    return true;
}

bool llama_kv_pager::request_retained(const llama_kv_page_id & id) const noexcept {
    const auto found = request_retained_pages_.find(id.sequence_id);
    return found != request_retained_pages_.end() &&
        std::binary_search(found->second.begin(), found->second.end(), id.logical_page);
}

bool llama_kv_pager::frozen_history_page(const page_state * page) const noexcept {
    if (page == nullptr || !page->present) return false;
    if (page->owner == page_owner::frozen_history) return true;
    for (const auto & entry : turn_states_) {
        if (entry.second.phase == llama_kv_pager_turn_phase::idle) continue;
        for (const auto & selected : entry.second.selected_history) {
            if (selected.identity == page->record.id) return true;
        }
    }
    return false;
}

bool llama_kv_pager::write_victim_before(
        const page_state & lhs, const page_state & rhs) noexcept {
    // Logical positions provide recency only within one sequence. Keep
    // cross-sequence ordering deterministic without claiming a global LRU.
    if (lhs.record.id.sequence_id != rhs.record.id.sequence_id) {
        return lhs.record.id.sequence_id < rhs.record.id.sequence_id;
    }
    if (lhs.record.id.position_begin != rhs.record.id.position_begin) {
        return lhs.record.id.position_begin < rhs.record.id.position_begin;
    }
    if (lhs.record.id.logical_page != rhs.record.id.logical_page) {
        return lhs.record.id.logical_page < rhs.record.id.logical_page;
    }
    return lhs.record.id.page_generation < rhs.record.id.page_generation;
}

bool llama_kv_pager::generation_page_evictable(const page_state * page,
        int32_t sequence_id, uint64_t turn_id) const noexcept {
    return page != nullptr && page->present &&
        page->record.id.sequence_id == sequence_id &&
        page->owner == page_owner::current_turn_generation &&
        page->owner_turn_id == turn_id && !page->host_inflight &&
        page->generation_queued && page->record.pin_count == 0 && page->record.host_valid &&
        !page->record.dirty &&
        page->host_content_version == page->content_version &&
        page->record.content_version == page->content_version &&
        !frozen_history_page(page) && !request_retained(page->record.id) &&
        (routing_summary_provider_.build == nullptr ||
         page->summary_content_version == page->content_version) &&
        (page->record.state == llama_kv_page_state::host_clean ||
         page->record.state == llama_kv_page_state::gpu_host_clean);
}

llama_kv_pager::page_state * llama_kv_pager::oldest_generation_victim(
        int32_t sequence_id, uint64_t turn_id) noexcept {
    const auto found = turn_states_.find(sequence_id);
    if (found == turn_states_.end() || found->second.turn_id != turn_id) return nullptr;
    auto & queue = found->second.completed_generation_pages;
    while (!queue.empty()) {
        const llama_kv_page_id identity = queue.front();
        page_state * page = find_page(sequence_id, identity.logical_page);
        if (page == nullptr || page->record.id != identity ||
                page->owner != page_owner::current_turn_generation ||
                page->owner_turn_id != turn_id || !page->generation_queued) {
            queue.erase(queue.begin());
            continue;
        }
        if (request_retained(page->record.id)) {
            // A Q page can share the instruction prefix. It is permanently
            // protected for this request, not a pending seal/pin fence. Keep
            // it resident without blocking recycling of later G pages.
            page->generation_queued = false;
            queue.erase(queue.begin());
            continue;
        }
        if (generation_page_evictable(page, sequence_id, turn_id)) return page;
        return nullptr;
    }
    return nullptr;
}

llama_kv_pager::page_state * llama_kv_pager::oldest_unselected_history_victim(
        int32_t sequence_id, const llama_kv_pager_turn_state & turn,
        const std::vector<uint32_t> & excluded_logical_pages) noexcept {
    page_state * oldest = nullptr;
    // Until generation first writes into the query tail, retain that page as
    // the query frontier. Afterward the current-write pin and generation FIFO
    // govern it; older completed Q pages are pageable when host-authenticated.
    const uint64_t query_tail_page = turn.query_end > turn.query_start &&
            turn.query_end > 0 && snapshot_.geometry.page_tokens != 0
        ? uint64_t(turn.query_end - 1) / snapshot_.geometry.page_tokens
        : UINT64_MAX;
    for (auto & page : pages_) {
        if (!page.present || page.record.id.sequence_id != sequence_id ||
                page.owner != page_owner::prior_turn_history ||
                page.host_inflight || page.record.pin_count != 0 ||
                !page.record.host_valid || page.record.dirty ||
                page.host_content_version != page.content_version ||
                page.record.content_version != page.content_version ||
                (routing_summary_provider_.build != nullptr &&
                 page.summary_content_version != page.content_version) ||
                (page.record.state != llama_kv_page_state::host_clean &&
                 page.record.state != llama_kv_page_state::gpu_host_clean) ||
                frozen_history_page(&page) || request_retained(page.record.id) ||
                std::find(excluded_logical_pages.begin(), excluded_logical_pages.end(),
                    page.record.id.logical_page) != excluded_logical_pages.end()) {
            continue;
        }
        if (page.record.id.logical_page == query_tail_page) continue;
        if (oldest == nullptr || page.record.id.position_begin <
                oldest->record.id.position_begin) {
            oldest = &page;
        }
    }
    return oldest;
}

void llama_kv_pager::queue_generation_page(page_state & page) noexcept {
    if (!page.present || page.generation_queued ||
            page.owner != page_owner::current_turn_generation || request_retained(page.record.id) || page.host_inflight ||
            page.record.pin_count != 0 || !page.record.host_valid || page.record.dirty ||
            page.host_content_version != page.content_version ||
            page.record.content_version != page.content_version) return;
    const auto found = turn_states_.find(page.record.id.sequence_id);
    if (found == turn_states_.end() || found->second.phase != llama_kv_pager_turn_phase::generating ||
            found->second.turn_id != page.owner_turn_id) return;
    auto & queue = found->second.completed_generation_pages;
    try {
        const auto at = std::lower_bound(queue.begin(), queue.end(), page.record.id,
                [](const llama_kv_page_id & lhs, const llama_kv_page_id & rhs) {
            if (lhs.position_begin != rhs.position_begin) return lhs.position_begin < rhs.position_begin;
            return lhs.page_generation < rhs.page_generation;
        });
        if (at != queue.end() && *at == page.record.id) {
            page.generation_queued = true;
            return;
        }
        queue.insert(at, page.record.id);
        page.generation_queued = true;
    } catch (...) {
        // Fail closed: without the per-turn index this page cannot be used by
        // generation admission, but generic eviction remains available later.
    }
}

llama_kv_pager_turn_status llama_kv_pager::transition_turn(
        int32_t sequence_id, uint64_t turn_id, uint64_t expected_retrieval_epoch,
        llama_kv_pager_turn_phase next_phase, int64_t query_start, int64_t query_end,
        const llama_kv_page_id & committed_frontier, uint64_t frozen_history_generation,
        std::vector<llama_kv_pager_selected_history> selected_history) noexcept {
    if (sequence_id < 0 || turn_id == 0 || query_start < 0 || query_end <= query_start ||
        committed_frontier.sequence_id != sequence_id ||
        committed_frontier.sequence_generation == 0 ||
        committed_frontier.position_begin < 0 ||
        committed_frontier.position_end <= committed_frontier.position_begin) {
        return llama_kv_pager_turn_status::invalid_query;
    }
    const auto found = turn_states_.find(sequence_id);
    const llama_kv_pager_turn_state current = found == turn_states_.end()
        ? llama_kv_pager_turn_state{} : found->second;
    if (current.phase == llama_kv_pager_turn_phase::idle) {
        if (turn_id <= current.turn_id) return llama_kv_pager_turn_status::stale_turn;
        if (expected_retrieval_epoch != current.retrieval_epoch) {
            return llama_kv_pager_turn_status::stale_epoch;
        }
        if (next_phase != llama_kv_pager_turn_phase::query_provisional) {
            return llama_kv_pager_turn_status::invalid_transition;
        }
    } else {
        if (turn_id != current.turn_id) return llama_kv_pager_turn_status::stale_turn;
        if (expected_retrieval_epoch != current.retrieval_epoch) {
            return llama_kv_pager_turn_status::stale_epoch;
        }
        const bool legal =
            (current.phase == llama_kv_pager_turn_phase::query_provisional &&
                next_phase == llama_kv_pager_turn_phase::retrieval_commit) ||
            (current.phase == llama_kv_pager_turn_phase::retrieval_commit &&
                (next_phase == llama_kv_pager_turn_phase::query_replay ||
                 next_phase == llama_kv_pager_turn_phase::generating)) ||
            (current.phase == llama_kv_pager_turn_phase::query_replay &&
                next_phase == llama_kv_pager_turn_phase::generating);
        if (!legal) return llama_kv_pager_turn_status::invalid_transition;
        if (query_start != current.query_start || query_end != current.query_end ||
            committed_frontier != current.committed_frontier ||
            (current.phase != llama_kv_pager_turn_phase::query_provisional &&
             frozen_history_generation != current.frozen_history_generation)) {
            return llama_kv_pager_turn_status::invalid_query;
        }
    }
    if (next_phase == llama_kv_pager_turn_phase::retrieval_commit) {
        if (selected_history.size() > UINT32_MAX) {
            return llama_kv_pager_turn_status::invalid_transition;
        }
        for (size_t i = 0; i < selected_history.size(); ++i) {
            const auto & selected = selected_history[i];
            if (selected.content_version == 0 || selected.identity.sequence_id != sequence_id) {
                return llama_kv_pager_turn_status::invalid_transition;
            }
            for (size_t j = 0; j < i; ++j) {
                if (selected_history[j].identity == selected.identity) {
                    return llama_kv_pager_turn_status::invalid_transition;
                }
            }
        }
    } else if (!selected_history.empty()) {
        return llama_kv_pager_turn_status::invalid_transition;
    }
    try {
        auto next = current;
        if (current.phase == llama_kv_pager_turn_phase::idle) {
            next.turn_id = turn_id;
            next.query_start = query_start;
            next.query_end = query_end;
            next.committed_frontier = committed_frontier;
            next.has_committed_frontier = true;
        }
        next.phase = next_phase;
        if (next_phase == llama_kv_pager_turn_phase::retrieval_commit) {
            if (next.retrieval_epoch == UINT64_MAX) return llama_kv_pager_turn_status::stale_epoch;
            ++next.retrieval_epoch;
            next.selected_history = std::move(selected_history);
            next.frozen_history_generation = frozen_history_generation;
            next.completed_generation_pages.clear();
        }
        next.mutable_page_table_epoch = residency_.snapshot().epoch();
        turn_states_[sequence_id] = std::move(next);
        const auto & stored = turn_states_[sequence_id];
        if (next_phase == llama_kv_pager_turn_phase::retrieval_commit) {
            for (auto & page : pages_) {
                if (!page.present) continue;
                const bool selected = std::any_of(stored.selected_history.begin(),
                        stored.selected_history.end(), [&](const auto & item) {
                    return item.identity == page.record.id;
                });
                if (selected) {
                    page.owner = page_owner::frozen_history;
                    page.owner_turn_id = turn_id;
                    page.generation_queued = false;
                }
            }
        }
        snapshot_.turn_id = stored.turn_id;
        snapshot_.retrieval_epoch = stored.retrieval_epoch;
        snapshot_.frozen_history_generation = stored.frozen_history_generation;
        snapshot_.mutable_page_table_epoch = stored.mutable_page_table_epoch;
        snapshot_.query_start = stored.query_start;
        snapshot_.query_end = stored.query_end;
        snapshot_.selected_history_count = uint32_t(stored.selected_history.size());
        snapshot_.turn_phase = uint8_t(stored.phase);
    } catch (...) {
        return llama_kv_pager_turn_status::invalid_transition;
    }
    return llama_kv_pager_turn_status::ok;
}


llama_kv_pager_turn_status llama_kv_pager::clear_turn_state(
        int32_t sequence_id, uint64_t turn_id, uint64_t expected_retrieval_epoch) noexcept {
    const auto found = turn_states_.find(sequence_id);
    if (found == turn_states_.end() || found->second.turn_id != turn_id) {
        return llama_kv_pager_turn_status::stale_turn;
    }
    if (found->second.retrieval_epoch != expected_retrieval_epoch) {
        return llama_kv_pager_turn_status::stale_epoch;
    }
    auto & state = found->second;
    for (auto & page : pages_) {
        if (!page.present || page.record.id.sequence_id != sequence_id) continue;
        if (page.owner_turn_id == turn_id && page.owner != page_owner::frozen_history) {
            page.owner = page_owner::prior_turn_history;
            page.owner_turn_id = 0;
            page.generation_queued = false;
        }
        if (current_page_index_ < pages_.size() && &page == &pages_[current_page_index_]) {
            // A full frontier may already have exchanged its write pin for
            // the host capture's pin. Only completion may retire that pin;
            // ending the turn must not relabel a still-sealing source dirty.
            if (!page.host_inflight) {
                if (page.record.pin_count != 0) page.record.pin_count--;
                page.record.state = page.record.host_valid
                    ? llama_kv_page_state::gpu_host_clean : llama_kv_page_state::gpu_dirty;
            }
            queue_maintenance(page);
            (void) publish_page(page);
            current_page_index_ = UINT32_MAX;
        }
    }
    (void) seal_ready_pages(false);
    if (host_ && host_->async_enabled() && host_inflight_pages() != 0) {
        drain_host_completions();
        if (host_inflight_pages() != 0) wait_host_completions();
        (void) seal_ready_pages(false);
    }
    for (auto & page : pages_) {
        if (page.present && page.owner == page_owner::frozen_history &&
                page.owner_turn_id == turn_id) {
            page.owner = page_owner::prior_turn_history;
            page.owner_turn_id = 0;
        }
    }
    state.phase = llama_kv_pager_turn_phase::idle;
    state.query_start = -1;
    state.query_end = -1;
    state.committed_frontier = {};
    state.has_committed_frontier = false;
    state.frozen_history_generation = 0;
    state.mutable_page_table_epoch = residency_.snapshot().epoch();
    state.selected_history.clear();
    state.completed_generation_pages.clear();
    snapshot_.turn_id = state.turn_id;
    snapshot_.retrieval_epoch = state.retrieval_epoch;
    snapshot_.frozen_history_generation = 0;
    snapshot_.mutable_page_table_epoch = state.mutable_page_table_epoch;
    snapshot_.query_start = -1;
    snapshot_.query_end = -1;
    snapshot_.selected_history_count = 0;
    snapshot_.turn_phase = uint8_t(llama_kv_pager_turn_phase::idle);
    return llama_kv_pager_turn_status::ok;
}

std::unique_ptr<llama_kv_pager> llama_kv_pager::create(
        const llama_kv_pager_config & config, const llama_kv_pager_geometry & geometry,
        llama_kv_pager_resources resources, llama_kv_pager_backend backend,
        llama_kv_pager_status & status) noexcept {
    status = llama_kv_pager_status::invalid_geometry;
    if (!config.enabled()) { status = llama_kv_pager_status::disabled; return nullptr; }
    if (config.mode != llama_kv_pager_mode::observe &&
        resources.external_storage_tensor == nullptr &&
        (!backend.allocate || !backend.release)) {
        status = llama_kv_pager_status::missing_backend;
        return nullptr;
    }
    auto output = std::unique_ptr<llama_kv_pager>(new (std::nothrow) llama_kv_pager);
    if (!output) { status = llama_kv_pager_status::allocation; return nullptr; }
    output->backend_ = std::move(backend);
    output->router_mode_ = config.router;
    output->automatic_generation_tail_ = config.generation_tail_tokens.automatic;
    output->configured_retrieval_pages_ = config.retrieval_pages.automatic ? UINT32_MAX : config.retrieval_pages.value;
    try {
        if (!llama_kv_pager_plan(config, geometry, resources, output->snapshot_, status)) return nullptr;
        output->routing_summary_config_ = resources.routing_summary;
        if (output->routing_summary_config_.vector_dim == 0) {
            output->routing_summary_config_.vector_dim = geometry.key_length;
        }
        if (output->routing_summary_config_.representative_count < 4 ||
            output->routing_summary_config_.representative_count > 8) {
            output->routing_summary_config_.representative_count = 4;
        }
        if (config.mode == llama_kv_pager_mode::observe) {
            output->snapshot_.physical_page_count = 0;
            output->snapshot_.physical_rows = 0;
            output->snapshot_.physical_bytes = 0;
            output->snapshot_.initialized = true;
            output->pages_.reserve(output->snapshot_.logical_page_count);
            output->slot_pages_.clear();
            output->residency_ = llama_kv_residency_table(0);
            return output;
        }
        const bool external = resources.external_storage_tensor != nullptr;
        if (external) {
            if (resources.external_storage_buffer == nullptr ||
                resources.external_storage_tensor->buffer != resources.external_storage_buffer ||
                resources.external_storage_tensor->type != GGML_TYPE_I8 ||
                ggml_nbytes(resources.external_storage_tensor) < output->snapshot_.physical_bytes ||
                ggml_backend_buffer_get_size(resources.external_storage_buffer) < output->snapshot_.physical_bytes) {
                status = llama_kv_pager_status::allocation;
                return nullptr;
            }
            output->owns_allocation_ = false;
            output->allocation_.handle = resources.external_storage_buffer;
            output->allocation_.requested_bytes = output->snapshot_.physical_bytes;
            output->allocation_.realized_bytes = output->snapshot_.physical_bytes;
        } else {
            if (!output->backend_.allocate || !output->backend_.release) {
                status = llama_kv_pager_status::missing_backend;
                return nullptr;
            }
            // Allocation failure is the one point where the allocator can
            // provide stronger information than a free-byte sample. Retry a
            // strictly smaller, page-aligned target pool; retain every
            // attempted tuple for startup diagnostics and to make termination
            // auditable. A realized-size mismatch is not an OOM and is never
            // retried.
            while (true) {
                auto & attempt = output->snapshot_.admission_attempts.emplace_back();
                attempt.page_cap = output->snapshot_.physical_page_count;
                attempt.admitted_pages = output->snapshot_.physical_page_count;
                attempt.requested_bytes = output->snapshot_.physical_bytes;
                attempt.fingerprint = output->snapshot_.physical_bytes ^
                    (uint64_t(output->snapshot_.physical_page_count) *
                     UINT64_C(0x9e3779b97f4a7c15)) ^
                    output->snapshot_.admission.charged_bytes;
                const bool allocated = output->backend_.allocate(
                        output->snapshot_.physical_bytes, output->allocation_);
                const bool mismatch = allocated && output->allocation_.handle != nullptr &&
                    output->allocation_.realized_bytes != output->snapshot_.physical_bytes;
                if (allocated && output->allocation_.handle != nullptr && !mismatch) {
                    attempt.allocation_succeeded = true;
                    break;
                }
                if (mismatch) {
                    output->backend_.release(output->allocation_);
                    status = llama_kv_pager_status::realized_mismatch;
                    return nullptr;
                }
                if (output->allocation_.handle != nullptr) {
                    output->backend_.release(output->allocation_);
                }
                if (output->snapshot_.physical_page_count <= 1) {
                    status = llama_kv_pager_status::allocation;
                    return nullptr;
                }
                const uint32_t reduction = std::max<uint32_t>(1,
                        (output->snapshot_.physical_page_count + 3) / 4);
                const uint32_t next_cap = output->snapshot_.physical_page_count - reduction;
                resources.physical_page_cap = next_cap;
                llama_kv_pager_snapshot next;
                if (!llama_kv_pager_plan(config, geometry, resources, next, status)) {
                    return nullptr;
                }
                next.admission_attempts = std::move(
                        output->snapshot_.admission_attempts);
                output->snapshot_ = std::move(next);
            }
        }
        output->snapshot_.realized_bytes = output->allocation_.realized_bytes;
        output->snapshot_.initialized = true;
        output->resources_host_backend_ = resources.host_backend;
        output->resources_ranking_backend_ = resources.ranking_backend;
        output->resources_ranking_host_buft_ = resources.ranking_host_buft;
        output->resources_host_source_namespace_ = resources.host_source_namespace;
        output->resources_host_topology_identity_ = resources.host_topology_identity;
        output->resources_host_child_id_ = resources.host_child_id;
        output->resources_host_stream_index_ = resources.host_stream_index;
        output->test_force_logical_page_ = config.test_force_logical_page;
        output->pages_.reserve(output->snapshot_.logical_page_count);
        output->slot_pages_.assign(output->snapshot_.physical_page_count, -1);
        output->residency_ = llama_kv_residency_table(output->snapshot_.physical_page_count);
        if (resources.host_backend != nullptr) {
            const uint64_t bytes_per_slot = output->snapshot_.physical_page_count != 0
                ? output->snapshot_.physical_bytes /
                    output->snapshot_.physical_page_count : 0;
            llama_kv_residency_ggml_status adapter_status;
            llama_kv_residency_ggml_adapter_config adapter_config;
            adapter_config.backend = resources.host_backend;
            adapter_config.buffer = static_cast<ggml_backend_buffer_t>(
                    output->allocation_.handle);
            adapter_config.slot_capacity = output->snapshot_.physical_page_count;
            adapter_config.bytes_per_slot = bytes_per_slot;
            adapter_config.external_storage = resources.external_storage_tensor;
            adapter_config.page_tokens = output->snapshot_.geometry.page_tokens;
            adapter_config.layer_count = output->snapshot_.geometry.attention_layers;
            adapter_config.layer_k_offsets = output->snapshot_.geometry.layer_k_offsets;
            adapter_config.layer_v_offsets = output->snapshot_.geometry.layer_v_offsets;
            adapter_config.layer_k_page_bytes = output->snapshot_.geometry.layer_k_page_bytes;
            adapter_config.layer_v_page_bytes = output->snapshot_.geometry.layer_v_page_bytes;
            output->residency_adapter_ =
                    llama_kv_residency_ggml_adapter::create(
                        adapter_config, adapter_status);
            if (!output->residency_adapter_) {
                if (output->owns_allocation_ && output->backend_.release) {
                    output->backend_.release(output->allocation_);
                }
                output->allocation_ = {};
                status = llama_kv_pager_status::allocation;
                return nullptr;
            }
            output->residency_backend_ =
                    output->residency_adapter_->pool_backend();
            const uint64_t event_units = output->snapshot_.geometry.unit_descriptors.empty()
                ? VBR_SELECTED_PAGE_REQUIRED_UNITS
                : output->snapshot_.geometry.unit_descriptors.size();
            const uint64_t event_capacity = std::min<uint64_t>(
                    UINT32_MAX,
                    std::max<uint64_t>(1,
                        uint64_t(output->snapshot_.physical_page_count) * event_units));
            llama_kv_residency_pool_status pool_status;
            output->residency_pool_ = llama_kv_residency_pool::create(
                    { output->snapshot_.physical_page_count,
                      bytes_per_slot, std::max<uint64_t>(1,
                          resources.allocator_granularity),
                      uint32_t(event_capacity),
                      std::max<uint64_t>(output->snapshot_.physical_bytes,
                          uint64_t(1)) },
                    output->residency_backend_, pool_status);
            if (!output->residency_pool_) {
                output->residency_adapter_.reset();
                if (output->owns_allocation_ && output->backend_.release) {
                    output->backend_.release(output->allocation_);
                }
                output->allocation_ = {};
                status = llama_kv_pager_status::allocation;
                return nullptr;
            }
        }
        if (resources.host_capture_enabled) {
            llama_kv_pager_host_status host_status;
            output->host_ = llama_kv_pager_host::create(
                    resources, {}, host_status);
            if (!output->host_) {
                if (output->owns_allocation_ && output->backend_.release) {
                    output->backend_.release(output->allocation_);
                }
                output->allocation_ = {};
                status = llama_kv_pager_status::host_budget;
                return nullptr;
            }
        }
        // Keep the legacy selector's five-ID result unchanged while sizing
        // the owner slot for the wider rank shortlist R+K as well. The old
        // fixed 128-record mailbox could not hold one layer at H=200 pages.
        // These are host metadata slots, not another GPU K/V pool.
        const uint64_t resident_ids = std::min<uint64_t>(
                output->snapshot_.logical_page_count,
                std::min<uint64_t>(output->snapshot_.physical_page_count,
                    output->snapshot_.admission.attention_pages != 0
                        ? output->snapshot_.admission.attention_pages
                        : output->snapshot_.physical_page_count));
        const uint64_t legacy_ids_per_layer = resident_ids +
                std::min<uint64_t>(LLAMA_KV_QUERY_COLD_SELECTOR_PAGES,
                    output->snapshot_.logical_page_count);
        const uint64_t cold_pages = output->snapshot_.logical_page_count > resident_ids
                ? output->snapshot_.logical_page_count - resident_ids : 0;
        const uint64_t rank_ids_per_layer = resident_ids +
                llama_kv_query_cold_rank_width(uint32_t(std::min<uint64_t>(cold_pages, UINT32_MAX)));
        const uint64_t ids_per_layer = std::max(legacy_ids_per_layer, rank_ids_per_layer);
        const uint64_t selector_layers = std::max<uint64_t>(1, geometry.attention_layers);
        if (ids_per_layer == 0 || ids_per_layer > UINT32_MAX / selector_layers ||
                ids_per_layer * selector_layers > SIZE_MAX / sizeof(llama_kv_prefetch_candidate) ||
                !output->prefetch_candidate_mailbox_.configure(
                    {2, uint32_t(ids_per_layer * selector_layers)})) {
            status = llama_kv_pager_status::allocation;
            return nullptr;
        }
        // Selector readback uses the same bounded ownership rule as the
        // residency rings: two fixed slots, allocated from the device's host
        // buffer type, and never reused while their completion event is live.
        // If a backend cannot provide pinned/event-capable storage, leave the
        // optional path disabled; the cache will retain the last selection.
        if (resources.host_backend != nullptr) {
            const auto device = ggml_backend_get_device(resources.host_backend);
            ggml_backend_dev_props props{};
            if (device != nullptr) ggml_backend_dev_get_props(device, &props);
            const auto host_buft = device != nullptr
                ? ggml_backend_dev_host_buffer_type(device) : nullptr;
            const size_t bytes = size_t(output->prefetch_candidate_mailbox_.candidates_per_slot()) *
                sizeof(llama_kv_prefetch_candidate);
            try {
                output->prefetch_candidate_buffers_.reserve(
                        output->prefetch_candidate_mailbox_.slot_count());
                if (device != nullptr && host_buft != nullptr &&
                        props.caps.async && props.caps.host_buffer && props.caps.events &&
                        bytes != 0) {
                    for (uint32_t slot = 0;
                            slot < output->prefetch_candidate_mailbox_.slot_count(); ++slot) {
                        auto buffer = ggml_backend_buft_alloc_buffer(host_buft, bytes);
                        if (buffer == nullptr || !ggml_backend_buffer_is_host(buffer) ||
                                ggml_backend_buffer_get_size(buffer) < bytes ||
                                !output->prefetch_candidate_mailbox_.attach_storage(
                                    slot, static_cast<llama_kv_prefetch_candidate *>(
                                        ggml_backend_buffer_get_base(buffer))) ) {
                            if (buffer != nullptr) ggml_backend_buffer_free(buffer);
                            throw std::bad_alloc();
                        }
                        output->prefetch_candidate_buffers_.push_back(buffer);
                    }
                }
            } catch (...) {
                for (auto buffer : output->prefetch_candidate_buffers_) {
                    ggml_backend_buffer_free(buffer);
                }
                output->prefetch_candidate_buffers_.clear();
            }
        }
        return output;
    } catch (...) {
        status = llama_kv_pager_status::allocation;
        return nullptr;
    }
}

llama_kv_pager::~llama_kv_pager() {
    // Event-backed selector slots own in-flight device-to-host operations.
    // Cancel them before tearing down the host backend and pinned storage.
    prefetch_candidate_mailbox_.cancel();
    host_.reset();
    residency_pool_.reset();
    residency_adapter_.reset();
    for (auto buffer : prefetch_candidate_buffers_) {
        ggml_backend_buffer_free(buffer);
    }
    prefetch_candidate_buffers_.clear();
    if (owns_allocation_ && allocation_.handle && backend_.release) {
        backend_.release(allocation_);
    }
}

bool llama_kv_pager::test_page_checksums(uint32_t logical_page,
        uint64_t & host_checksum, uint64_t & device_checksum,
        uint32_t & physical_slot, uint64_t & page_generation,
        uint64_t & content_version) const noexcept {
    host_checksum = 0;
    device_checksum = 0;
    physical_slot = UINT32_MAX;
    page_generation = 0;
    content_version = 0;
    try {
        const auto page = std::find_if(pages_.begin(), pages_.end(),
                [&](const auto & value) {
            return value.present && value.record.id.logical_page == logical_page;
        });
        if (page == pages_.end() || host_ == nullptr) return false;
        physical_slot = page->record.physical_slot;
        page_generation = page->record.id.page_generation;
        content_version = page->content_version;
        const auto host_pages = host_->pages();
        const auto host = std::find_if(host_pages.begin(), host_pages.end(),
                [&](const auto & value) { return value.page.identity == page->record.id; });
        if (host == host_pages.end()) return false;

        constexpr uint64_t fnv_offset = 1469598103934665603ull;
        constexpr uint64_t fnv_prime = 1099511628211ull;
        const auto update = [](uint64_t & hash, const uint8_t * bytes, size_t size) {
            for (size_t i = 0; i < size; ++i) {
                hash ^= bytes[i];
                hash *= fnv_prime;
            }
        };
        uint64_t host_hash = fnv_offset;
        uint64_t device_hash = fnv_offset;
        const auto & geometry = snapshot_.geometry;
        const auto storage = residency_adapter_ ? residency_adapter_->storage_tensor() : nullptr;
        for (const auto & unit : host->page.units) {
            if (!unit.bytes || unit.layer >= geometry.layer_k_page_bytes.size() ||
                    unit.layer >= geometry.layer_v_page_bytes.size()) return false;
            const size_t size = size_t(unit.bytes->size());
            std::vector<uint8_t> host_bytes(size);
            if (!unit.bytes->read(0, host_bytes.data(), size)) return false;
            update(host_hash, host_bytes.data(), host_bytes.size());
            if (storage == nullptr || page->record.physical_slot == UINT32_MAX) return false;
            const bool value = unit.side == vbr_artifact_side::value;
            const uint64_t page_bytes = value
                ? geometry.layer_v_page_bytes[unit.layer]
                : geometry.layer_k_page_bytes[unit.layer];
            const uint64_t layer_offset = value
                ? geometry.layer_v_offsets[unit.layer]
                : geometry.layer_k_offsets[unit.layer];
            const uint64_t slot_offset = uint64_t(page->record.physical_slot) * page_bytes;
            if (layer_offset > UINT64_MAX - slot_offset ||
                    slot_offset + layer_offset > UINT64_MAX - size ||
                    size > page_bytes) return false;
            std::vector<uint8_t> device_bytes(size);
            ggml_backend_tensor_get(storage, device_bytes.data(),
                    size_t(layer_offset + slot_offset), size);
            update(device_hash, device_bytes.data(), device_bytes.size());
        }
        host_checksum = host_hash;
        device_checksum = device_hash;
        return host_checksum != 0 && device_checksum != 0;
    } catch (...) {
        host_checksum = 0;
        device_checksum = 0;
        return false;
    }
}

uint64_t llama_kv_pager::routing_summary_content_version(
        const llama_kv_page_id & id) const noexcept {
    const auto * page = find_page(id.sequence_id, id.logical_page);
    if (page != nullptr && page->record.id == id) {
        return page->summary_content_version;
    }
    // Cold records have no resident page_state. Their retained summary keeps
    // the independent content tag captured at the same seal boundary as the
    // canonical bytes; page_generation is not a substitute after overwrite.
    return routing_summaries_.content_version(id);
}

void llama_kv_pager::set_host_provider(
        llama_kv_pager_host_provider provider) noexcept {
    if (host_) {
        host_->set_provider(provider);
    }
}

void llama_kv_pager::set_routing_summary_provider(
        llama_kv_pager_routing_summary_provider provider) noexcept {
    routing_summary_provider_ = provider;
}

llama_kv_routing_page_inventory llama_kv_pager::routing_inventory() const noexcept {
    ++inventory_copy_count_;
    llama_kv_routing_page_inventory output;
    try {
        output = residency_.snapshot().pages();
        std::set<logical_page_key> resident_keys;
        for (const auto & page : output) resident_keys.insert(stable_page_identity_key(page.id));
        for (const auto & entry : logical_catalogue_) {
            // Catalogue keys are unique; only the bounded resident set needs
            // a membership check, not the growing resident+cold output.
            if (resident_keys.find(entry.first) == resident_keys.end()) {
                auto cold = entry.second;
                cold.physical_slot = UINT32_MAX;
                cold.state = llama_kv_page_state::host_clean;
                cold.dirty = false;
                cold.pin_count = 0;
                cold.consumer_events = 0;
                output.push_back(cold);
            }
        }
        std::sort(output.begin(), output.end(), [](const auto & lhs, const auto & rhs) {
            if (lhs.id.sequence_id != rhs.id.sequence_id) {
                return lhs.id.sequence_id < rhs.id.sequence_id;
            }
            if (lhs.id.logical_page != rhs.id.logical_page) {
                return lhs.id.logical_page < rhs.id.logical_page;
            }
            return lhs.id.attention_layer < rhs.id.attention_layer;
        });
    } catch (...) {
        output.clear();
    }
    return output;
}

void llama_kv_pager::remember_logical_page(
        const llama_kv_page_record & page) noexcept {
    if (page.id.sequence_id < 0 || page.id.sequence_generation == 0 ||
            page.id.page_generation == 0) return;
    try {
        logical_catalogue_.insert_or_assign(stable_page_identity_key(page.id), page);
    } catch (...) {
        // Residency remains authoritative if this diagnostic index cannot grow.
    }
}

void llama_kv_pager::forget_logical_page(
        const llama_kv_page_id & page) noexcept {
    // A retired host object may already have a newer owner at this key.
    const auto it = logical_catalogue_.find(stable_page_identity_key(page));
    if (it != logical_catalogue_.end() && it->second.id == page) {
        logical_catalogue_.erase(it);
    }
}

std::vector<llama_kv_routing_summary_config>
llama_kv_pager::routing_summary_configs() const noexcept {
    std::vector<llama_kv_routing_summary_config> output;
    try {
        const uint32_t layers = snapshot_.geometry.attention_layers;
        if (layers == 0 || snapshot_.geometry.kv_heads == 0) {
            output.push_back(routing_summary_config_);
            return output;
        }
        // Summary ownership follows the attention domain: every layer and KV
        // head has an independently tagged buffer. Query grouping can still
        // share a head's result, but it must never merge different KV heads.
        output.reserve(size_t(layers) * snapshot_.geometry.kv_heads);
        for (uint32_t layer = 0; layer < layers; ++layer) {
            for (uint32_t head = 0; head < snapshot_.geometry.kv_heads; ++head) {
                auto config = routing_summary_config_;
                config.layer_index = layer;
                config.head_index = head;
                output.push_back(config);
            }
        }
    } catch (...) {
        output.clear();
    }
    return output;
}

bool llama_kv_pager::invalidate_routing_summaries(
        const std::vector<llama_kv_page_id> & page_ids) noexcept {
    return invalidate_routing_summaries(page_ids, residency_.snapshot());
}

bool llama_kv_pager::invalidate_routing_summaries(
        const std::vector<llama_kv_page_id> & page_ids,
        const llama_kv_residency_snapshot & snapshot) noexcept {
    if (page_ids.empty()) return true;
    try {
        llama_kv_routing_summary_status status;
        const auto affected = [&](const llama_kv_routing_summary_store & store) {
            return std::any_of(page_ids.begin(), page_ids.end(),
                    [&](const auto & id) { return store.contains(id); });
        };
        // Avoid even the descriptor copy when no requested identity is present.
        // Retained cold summaries intentionally outlive residency epoch changes.
        const bool compatibility_changed = affected(routing_summaries_);
        llama_kv_routing_summary_store compatibility_next;
        if (compatibility_changed) {
            compatibility_next = routing_summaries_.invalidate_pages(snapshot, page_ids, status);
            if (status != llama_kv_routing_summary_status::ok) return false;
        }
        std::vector<std::pair<llama_kv_routing_summary_store *, llama_kv_routing_summary_store>> staged;
        const auto configs = routing_summary_configs();
        if (configs.empty()) return false;
        for (const auto & config : configs) {
            auto * current = routing_summary_index_.find(config.layer_index, config.head_index);
            if (current == nullptr || !current->valid() || !affected(*current)) continue;
            auto next = current->invalidate_pages(snapshot, page_ids, status);
            if (status != llama_kv_routing_summary_status::ok) return false;
            staged.emplace_back(current, std::move(next));
        }
        // Publish only after every affected head succeeds. Existing index
        // entries are replaced in place, so this step cannot allocate or
        // invalidate the staged pointers.
        if (compatibility_changed) routing_summaries_ = std::move(compatibility_next);
        for (auto & entry : staged) *entry.first = std::move(entry.second);
        return true;
    } catch (...) {
        return false;
    }
}

void llama_kv_pager::queue_maintenance(page_state & page) noexcept {
    if (!page.present || page.maintenance_pending) {
        return;
    }
    page.maintenance_pending = true;
    if (!maintenance_queue_complete_) {
        return;
    }
    try {
        maintenance_page_indices_.push_back(size_t(&page - pages_.data()));
    } catch (...) {
        // The next seal falls back to a complete scan.  Keeping the pending
        // bit set preserves the page's work even when the queue cannot grow.
        maintenance_queue_complete_ = false;
    }
}

void llama_kv_pager::rebuild_maintenance_queue() noexcept {
    maintenance_page_indices_.clear();
    maintenance_processing_indices_.clear();
    maintenance_queue_complete_ = true;
    try {
        for (size_t index = 0; index < pages_.size(); ++index) {
            if (pages_[index].present && pages_[index].maintenance_pending) {
                maintenance_page_indices_.push_back(index);
            }
        }
    } catch (...) {
        maintenance_queue_complete_ = false;
    }
}

void llama_kv_pager::drain_host_completions() noexcept {
    const char * profile_env = std::getenv("LLAMA_HOTPATH_PROFILE");
    struct completion_timer {
        llama_kv_pager * pager;
        std::chrono::steady_clock::time_point start;
        bool active;
        ~completion_timer() {
            if (!active || pager == nullptr) return;
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - start).count();
            const uint64_t value = uint64_t(std::max<int64_t>(0, elapsed));
            pager->diagnostic_host_completion_us_ =
                pager->diagnostic_host_completion_us_ > UINT64_MAX - value
                ? UINT64_MAX : pager->diagnostic_host_completion_us_ + value;
        }
    } timer { this, profile_env != nullptr && std::strcmp(profile_env, "1") == 0
            ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{},
        profile_env != nullptr && std::strcmp(profile_env, "1") == 0 };
    if (host_ && host_->async_enabled()) {
        std::vector<llama_kv_pager_host_completion> completed;
        host_->drain(completed);
        for (const auto & item : completed) {
            auto page_it = std::find_if(pages_.begin(), pages_.end(),
                    [&](const auto & page) {
                const auto & current = page.record.id;
                const bool immutable_identity =
                    current.session_generation == item.page.session_generation &&
                    current.sequence_id == item.page.sequence_id &&
                    current.sequence_generation == item.page.sequence_generation &&
                    current.logical_page == item.page.logical_page &&
                    current.page_generation == item.page.page_generation &&
                    current.representation_epoch == item.page.representation_epoch &&
                    current.model_identity == item.page.model_identity &&
                    current.topology_identity == item.page.topology_identity &&
                    current.codec_digest == item.page.codec_digest &&
                    current.codebook_digest == item.page.codebook_digest &&
                    current.rotation_digest == item.page.rotation_digest &&
                    current.meansub_digest == item.page.meansub_digest &&
                    current.position_begin == item.page.position_begin &&
                    current.attention_layer == item.page.attention_layer;
                // position_end is a mutable tail boundary.  It may advance
                // after capture preparation, so do not strand the write
                // frontier when the completion carries the earlier tail.
                return page.present && immutable_identity && page.host_inflight &&
                    page.host_inflight_version == item.content_version;
            });
            if (page_it == pages_.end()) {
                // The completion is no longer authoritative for any live
                // page_state.  Do not leave its stale catalog object
                // competing with a newer generation of the same logical
                // page.
                (void) host_->invalidate(item.page);
                continue;
            }
            auto & page = *page_it;
            const bool capture_is_current = page.record.id == item.page;
            page.host_inflight = false;
            page.host_inflight_version = 0;
            if (page.record.pin_count != 0) page.record.pin_count--;
            if (item.result.status == llama_kv_pager_host_status::ok && capture_is_current) {
                page.record.host_valid = true;
                page.record.dirty = false;
                page.record.state = llama_kv_page_state::gpu_host_clean;
                page.host_content_version = item.content_version;
                host_seal_d2h_calls_ = host_seal_d2h_calls_ > UINT64_MAX -
                        item.result.transfer.submitted_chunks
                    ? UINT64_MAX
                    : host_seal_d2h_calls_ + item.result.transfer.submitted_chunks;
                host_seal_d2h_bytes_ = host_seal_d2h_bytes_ > UINT64_MAX -
                        item.result.transfer.bytes
                    ? UINT64_MAX
                    : host_seal_d2h_bytes_ + item.result.transfer.bytes;
                host_seal_d2h_async_completions_ = host_seal_d2h_async_completions_ >
                        UINT64_MAX - item.result.transfer.event_completions
                    ? UINT64_MAX
                    : host_seal_d2h_async_completions_ +
                        item.result.transfer.event_completions;
                remember_logical_page(page.record);
                queue_generation_page(page);
            } else {
                page.record.host_valid = false;
                page.record.dirty = true;
                page.record.state = llama_kv_page_state::gpu_dirty;
                page.host_content_version = 0;
            }
            queue_maintenance(page);
            (void) publish_page(page);
        }
    }
}

void llama_kv_pager::wait_host_completions() noexcept {
    if (!host_ || !host_->async_enabled()) return;
    (void) host_->wait();
    drain_host_completions();

    // A live-policy reconciliation can invalidate the page identity between
    // enqueue and completion.  The worker is quiescent after wait(), so an
    // in-flight flag with no matching catalog entry is now stale bookkeeping,
    // not an active device transfer.  Clear it fail-closed and let the next
    // write reseal the current bytes.
    for (auto & page : pages_) {
        if (!page.present || !page.host_inflight) continue;
        vbr_selected_page_host_view host_page;
        const bool published = host_->find_page(page.record.id, host_page);
        if (published) continue;
        (void) host_->invalidate(page.record.id);
        page.host_inflight = false;
        page.host_inflight_version = 0;
        if (page.record.pin_count != 0) page.record.pin_count--;
        page.record.host_valid = false;
        page.record.dirty = true;
        const bool full = page.valid_rows.size() == snapshot_.geometry.page_tokens &&
            std::all_of(page.valid_rows.begin(), page.valid_rows.end(),
                        [](uint8_t value) { return value != 0; });
        page.record.state = full
            ? llama_kv_page_state::gpu_dirty : llama_kv_page_state::filling_gpu;
        page.host_content_version = 0;
        queue_maintenance(page);
        (void) publish_page(page);
    }
}

bool llama_kv_pager::host_maintenance_pending() const noexcept {
    if (!host_) return false;
    if (host_->completion_ready()) return true;
    if (!maintenance_queue_complete_) return true;
    const auto needs_host_work = [&](size_t index) {
        if (index >= pages_.size()) return false;
        const auto & page = pages_[index];
        if (!page.present || !page.maintenance_pending || page.host_inflight) return false;
        const bool full = page.valid_rows.size() == snapshot_.geometry.page_tokens &&
            std::all_of(page.valid_rows.begin(), page.valid_rows.end(),
                        [](uint8_t value) { return value != 0; });
        const bool current_partial = current_page_index_ == index && !full;
        return !current_partial && (!page.record.host_valid ||
                page.host_content_version != page.content_version);
    };
    for (const size_t index : maintenance_page_indices_) {
        if (needs_host_work(index)) return true;
    }
    for (const size_t index : maintenance_processing_indices_) {
        if (needs_host_work(index)) return true;
    }
    return false;
}

bool llama_kv_pager::catalogue_maintenance_pending() const noexcept {
    if (routing_summary_provider_.build == nullptr) return false;
    if (!maintenance_queue_complete_) return true;
    const auto needs_catalogue_work = [&](size_t index) {
        if (index >= pages_.size()) return false;
        const auto & page = pages_[index];
        if (!page.present || !page.maintenance_pending || page.host_inflight ||
                page.summary_content_version == page.content_version) return false;
        const bool full = page.valid_rows.size() == snapshot_.geometry.page_tokens &&
            std::all_of(page.valid_rows.begin(), page.valid_rows.end(),
                        [](uint8_t value) { return value != 0; });
        const bool current_partial = current_page_index_ == index && !full;
        return !current_partial;
    };
    for (const size_t index : maintenance_page_indices_) {
        if (needs_catalogue_work(index)) return true;
    }
    for (const size_t index : maintenance_processing_indices_) {
        if (needs_catalogue_work(index)) return true;
    }
    return false;
}

void llama_kv_pager::poll_host_completions() noexcept {
    drain_host_completions();
}

uint32_t llama_kv_pager::seal_ready_pages(bool publish_catalogue) noexcept {
    const char * profile_env = std::getenv("LLAMA_HOTPATH_PROFILE");
    const bool profile = profile_env != nullptr && std::strcmp(profile_env, "1") == 0;
    struct seal_timer {
        llama_kv_pager * pager;
        std::chrono::steady_clock::time_point start;
        bool active;
        ~seal_timer() {
            if (!active || pager == nullptr) return;
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - start).count();
            const uint64_t value = uint64_t(std::max<int64_t>(0, elapsed));
            pager->diagnostic_seal_us_ = pager->diagnostic_seal_us_ > UINT64_MAX - value
                ? UINT64_MAX : pager->diagnostic_seal_us_ + value;
        }
    } timer { this, profile ? std::chrono::steady_clock::now()
                            : std::chrono::steady_clock::time_point{}, profile };
    const bool queued_work = !maintenance_queue_complete_ ||
        !maintenance_page_indices_.empty() || !maintenance_processing_indices_.empty();
    if (!queued_work && (!host_ || !host_->completion_ready())) return 0;
    ++seal_calls_;
    drain_host_completions();
    const bool full_scan = !maintenance_queue_complete_;
    if (full_scan) {
        maintenance_processing_indices_.clear();
        try {
            maintenance_processing_indices_.reserve(pages_.size());
            for (size_t index = 0; index < pages_.size(); ++index) {
                maintenance_processing_indices_.push_back(index);
            }
        } catch (...) {
            return 0;
        }
        maintenance_page_indices_.clear();
        maintenance_queue_complete_ = true;
    } else {
        maintenance_processing_indices_.swap(maintenance_page_indices_);
    }
    // finish_pager_batch() runs at graph submission time, so a full page can
    // still carry the last write-frontier pin while the graph is in flight.
    // This method is entered after the context fence and is the first point at
    // which that pin may be released safely.
    for (const size_t page_index : maintenance_processing_indices_) {
        if (page_index >= pages_.size()) {
            continue;
        }
        auto & page = pages_[page_index];
        page.maintenance_pending = false;
        ++seal_pages_scanned_;
        if (!page.present || page.host_inflight || page.record.pin_count == 0) {
            if (page.present && !page.host_inflight && page.record.pin_count != 0) {
                queue_maintenance(page);
            }
            continue;
        }
        const bool full = page.valid_rows.size() == snapshot_.geometry.page_tokens &&
            std::all_of(page.valid_rows.begin(), page.valid_rows.end(),
                        [](uint8_t value) { return value != 0; });
        const bool current_partial = current_page_index_ < pages_.size() &&
            &pages_[current_page_index_] == &page && !full;
        if (current_partial) {
            // The append tail is still mutable. Its asynchronous host copy is
            // intentionally deferred until a later page takes over, so its
            // write-frontier pin must remain live in the meantime. This is
            // also true for synchronous/fake lanes: the tail must not become
            // canonical merely because a scheduler fence happened.
            continue;
        }
        const auto previous = page.record;
        page.record.pin_count = page.host_inflight ? 1 : 0;
        if (full && page.record.state == llama_kv_page_state::filling_gpu) {
            page.record.state = llama_kv_page_state::gpu_dirty;
        }
        if (publish_page(page) != llama_kv_pager_write_status::ok) {
            page.record = previous;
            (void) publish_page(page);
            queue_maintenance(page);
        }
    }
    if (!host_ && routing_summary_provider_.build == nullptr) {
        maintenance_processing_indices_.clear();
        return 0;
    }

    struct changed_page {
        size_t index = 0;
        bool needs_summary = false;
        bool summary_ok = true;
    };
    const auto configs = routing_summary_configs();
    std::vector<changed_page> changed;
    try {
        // The queue contains every page whose content, pin, or asynchronous
        // host state can require work.  A full scan is retained only as the
        // allocation-failure fallback above, never as the normal per-token
        // maintenance path.
        for (const size_t page_index : maintenance_processing_indices_) {
            if (page_index >= pages_.size()) continue;
            auto & page = pages_[page_index];
            if (!page.present || page.record.pin_count != 0 || page.valid_rows.empty() ||
                page.record.id.position_end <= page.record.id.position_begin ||
                (page.record.state != llama_kv_page_state::filling_gpu &&
                 page.record.state != llama_kv_page_state::gpu_dirty &&
                 page.record.state != llama_kv_page_state::gpu_host_clean)) continue;
            const uint64_t end_row = uint64_t(page.record.id.position_end) -
                uint64_t(page.record.id.position_begin);
            if (end_row > page.valid_rows.size() ||
                !std::all_of(page.valid_rows.begin(), page.valid_rows.begin() + end_row,
                             [](uint8_t value) { return value != 0; })) continue;

            const bool needs_host_seal = host_ != nullptr &&
                (!page.record.host_valid || page.host_content_version != page.content_version);
            const bool needs_summary = routing_summary_provider_.build != nullptr &&
                page.summary_content_version != page.content_version;
            if (!needs_host_seal && !needs_summary) continue;

            const bool full = page.valid_rows.size() == snapshot_.geometry.page_tokens &&
                std::all_of(page.valid_rows.begin(), page.valid_rows.end(),
                        [](uint8_t value) { return value != 0; });
            if (!full && current_page_index_ == page_index) {
                // The append frontier is still mutable. Leave its bytes in
                // the GPU write slab and publish one contiguous tail only
                // when a later page takes over; this avoids re-copying the
                // complete prefix once per generated token.
                continue;
            }

            const auto previous = page.record;
            if (needs_host_seal) {
                page.record.state = llama_kv_page_state::sealing_host;
                if (publish_page(page) != llama_kv_pager_write_status::ok) {
                    page.record = previous;
                    continue;
                }
                const auto enqueue_start = profile ? std::chrono::steady_clock::now()
                                                   : std::chrono::steady_clock::time_point{};
                auto result = full && host_->async_enabled()
                    ? host_->enqueue(page.record, page.content_version)
                    : host_->seal(page.record);
                if (profile) {
                    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - enqueue_start).count();
                    const uint64_t value = uint64_t(std::max<int64_t>(0, elapsed));
                    diagnostic_host_enqueue_us_ = diagnostic_host_enqueue_us_ > UINT64_MAX - value
                        ? UINT64_MAX : diagnostic_host_enqueue_us_ + value;
                }
                if (result.status == llama_kv_pager_host_status::ring_unavailable &&
                        full && host_->async_enabled()) {
                    // Backpressure only when the bounded capture queue has no
                    // safe slot for another immutable page snapshot. The worker
                    // drains independently while the next prefill chunk runs;
                    // waiting here is limited to actual queue exhaustion.
                    const auto wait_start = std::chrono::steady_clock::now();
                    (void) host_->wait();
                    const auto wait_elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - wait_start).count();
                    const uint64_t wait_value = uint64_t(std::max<int64_t>(0, wait_elapsed));
                    diagnostic_queue_waits_ = diagnostic_queue_waits_ == UINT64_MAX
                        ? UINT64_MAX : diagnostic_queue_waits_ + 1;
                    diagnostic_queue_wait_us_ = diagnostic_queue_wait_us_ > UINT64_MAX - wait_value
                        ? UINT64_MAX : diagnostic_queue_wait_us_ + wait_value;
                    drain_host_completions();
                    result = host_->enqueue(page.record, page.content_version);
                }
                if (result.status != llama_kv_pager_host_status::ok) {
                    page.record = previous;
                    (void) publish_page(page);
                    queue_maintenance(page);
                    continue;
                }
                if (result.queued) {
                    page.host_inflight = true;
                    page.host_inflight_version = page.content_version;
                    page.record.pin_count = 1;
                    if (publish_page(page) != llama_kv_pager_write_status::ok) {
                        page.host_inflight = false;
                        page.host_inflight_version = 0;
                        page.record = previous;
                        (void) host_->invalidate(previous.id);
                        (void) publish_page(page);
                    }
                    ++host_seal_queued_;
                    continue;
                }
                page.record.host_valid = true;
                page.record.dirty = false;
                page.record.state = llama_kv_page_state::gpu_host_clean;
                page.host_content_version = page.content_version;
                host_seal_d2h_calls_ = host_seal_d2h_calls_ > UINT64_MAX -
                        result.transfer.submitted_chunks
                    ? UINT64_MAX
                    : host_seal_d2h_calls_ + result.transfer.submitted_chunks;
                host_seal_d2h_bytes_ = host_seal_d2h_bytes_ > UINT64_MAX -
                        result.transfer.bytes
                    ? UINT64_MAX
                    : host_seal_d2h_bytes_ + result.transfer.bytes;
                host_seal_d2h_async_completions_ = host_seal_d2h_async_completions_ >
                        UINT64_MAX - result.transfer.event_completions
                    ? UINT64_MAX
                    : host_seal_d2h_async_completions_ +
                        result.transfer.event_completions;
                remember_logical_page(page.record);
                if (publish_page(page) != llama_kv_pager_write_status::ok) {
                    page.record = previous;
                    (void) publish_page(page);
                    (void) host_->invalidate(previous.id);
                    queue_maintenance(page);
                    continue;
                }
            }
            if (needs_summary && !publish_catalogue) {
                // Canonical host bytes can be made evictable independently of
                // routing refresh. Keep the page queued so the next accepted-
                // token refresh builds the catalogue in one coalesced batch.
                queue_maintenance(page);
                continue;
            }
            changed.push_back({ page_index, needs_summary, true });
        }

        // An empty configuration list can mean the grid allocation failed.
        // It must not be interpreted as a vacuously complete summary.
        if (routing_summary_provider_.build != nullptr && configs.empty()) {
            for (auto & item : changed) {
                if (item.needs_summary) item.summary_ok = false;
            }
        }

        if (routing_summary_provider_.build != nullptr && !changed.empty()) {
            struct pending_group {
                std::vector<llama_kv_routing_page_input> inputs;
                std::vector<size_t> pages;
            };
            std::vector<pending_group> groups(configs.size());
            // The provider owns a deliberately one-page cache. Collect each
            // page's configurations together so its all-layer decode is reused
            // until that page's final head has been transferred.
            for (auto & item : changed) {
                if (!item.needs_summary || !item.summary_ok) continue;
                for (size_t config_index = 0; config_index < configs.size(); ++config_index) {
                    llama_kv_routing_page_input input;
                    auto & page = pages_[item.index];
                    if (!routing_summary_provider_.build(
                            routing_summary_provider_.context, page.record,
                            configs[config_index], input)) {
                        if (page.record.id.logical_page >= 15 &&
                                page.record.id.logical_page <= 18) {
                            static std::atomic<uint32_t> tail_summary_failure_logs{0};
                            if (tail_summary_failure_logs.fetch_add(1,
                                    std::memory_order_relaxed) < 16) {
                                std::fprintf(stderr, "kv pager: routing summary source unavailable page=%u generation=%llu version=%llu host_valid=%d state=%u slot=%u layer=%u head=%u\n",
                                        page.record.id.logical_page,
                                        (unsigned long long) page.record.id.page_generation,
                                        (unsigned long long) page.content_version,
                                        page.record.host_valid ? 1 : 0,
                                        unsigned(page.record.state),
                                        page.record.physical_slot,
                                        configs[config_index].layer_index,
                                        configs[config_index].head_index);
                            }
                        }
                        item.summary_ok = false;
                        break;
                    }
                    ++summary_build_calls_;
                    summary_build_bytes_ = summary_build_bytes_ > UINT64_MAX - input.source_bytes
                        ? UINT64_MAX : summary_build_bytes_ + input.source_bytes;
                    groups[config_index].inputs.push_back(std::move(input));
                    groups[config_index].pages.push_back(item.index);
                }
            }

            // A source failure invalidates the entire page/config batch. Drop
            // any earlier inputs for that page before a store can see them.
            for (const auto & item : changed) {
                if (item.summary_ok) continue;
                for (auto & group : groups) {
                    for (size_t input_index = group.pages.size(); input_index > 0; --input_index) {
                        const size_t index = input_index - 1;
                        if (group.pages[index] != item.index) continue;
                        group.pages.erase(group.pages.begin() + index);
                        group.inputs.erase(group.inputs.begin() + index);
                    }
                }
            }

            bool have_inputs = false;
            for (const auto & group : groups) have_inputs = have_inputs || !group.inputs.empty();
            if (have_inputs) {
                const auto snapshot = residency_.snapshot();
                const auto inventory = routing_inventory();
                struct staged_store {
                    size_t config_index;
                    llama_kv_routing_summary_store store;
                };
                std::vector<staged_store> staged;
                bool publication_failed = false;
                for (size_t config_index = 0; config_index < configs.size(); ++config_index) {
                    const auto & group = groups[config_index];
                    if (group.inputs.empty()) continue;
                    llama_kv_routing_summary_status summary_status;
                    const auto * indexed = routing_summary_index_.find(
                            configs[config_index].layer_index, configs[config_index].head_index);
                    auto next = indexed != nullptr
                        ? indexed->update_pages(snapshot, inventory, group.inputs,
                            configs[config_index], summary_status, true)
                        : llama_kv_routing_summary_store{}.update_pages(snapshot, inventory,
                            group.inputs, configs[config_index], summary_status, true);
                    if (summary_status != llama_kv_routing_summary_status::ok) {
                        static std::atomic<uint32_t> summary_failure_logs{0};
                        if (summary_failure_logs.fetch_add(1, std::memory_order_relaxed) < 8) {
                            std::fprintf(stderr, "kv pager: routing summary publication failed status=%s layer=%u head=%u inputs=%zu inventory=%zu snapshot_pages=%zu\n",
                                    llama_kv_routing_summary_status_name(summary_status),
                                    configs[config_index].layer_index,
                                    configs[config_index].head_index,
                                    group.inputs.size(), inventory.size(),
                                    snapshot.pages().size());
                        }
                        publication_failed = true;
                        break;
                    }
                    staged.push_back({ config_index, std::move(next) });
                }
                // A page is globally ready only if every configured
                // layer/head store contains its exact sealed content version.
                // Checking this before the index transaction prevents a
                // partially populated grid from being advertised as ready.
                if (!publication_failed && staged.size() != configs.size()) {
                    publication_failed = true;
                }
                if (!publication_failed) {
                    for (const auto & item : changed) {
                        if (!item.needs_summary || !item.summary_ok) continue;
                        const auto & page = pages_[item.index];
                        for (const auto & entry : staged) {
                            const auto & store = entry.store;
                            if (store.content_version(page.record.id) != page.content_version) {
                                publication_failed = true;
                                break;
                            }
                            if (store.form() == llama_kv_routing_summary_form::minmax_ranges) {
                                const auto * range_min = store.range_min(page.record.id);
                                const auto * range_max = store.range_max(page.record.id);
                                const size_t expected = size_t(store.subblock_count(
                                        page.record.id.logical_page)) * configs[entry.config_index].vector_dim;
                                if (range_min == nullptr || range_max == nullptr ||
                                        range_min->size() != expected || range_max->size() != expected) {
                                    publication_failed = true;
                                    break;
                                }
                            }
                        }
                        if (publication_failed) break;
                    }
                }
                if (!publication_failed) {
                    std::vector<llama_kv_routing_summary_store> stores;
                    stores.reserve(staged.size());
                    // Preserve the historical compatibility view (the last
                    // layer-zero head) before mutating the indexed grid, so
                    // allocation failure cannot leave the two views split.
                    llama_kv_routing_summary_store compatibility;
                    bool have_compatibility = false;
                    for (const auto & entry : staged) {
                        if (configs[entry.config_index].layer_index == 0) {
                            compatibility = entry.store;
                            have_compatibility = true;
                        }
                    }
                    if (!have_compatibility) publication_failed = true;
                    if (!publication_failed) {
                        for (auto & entry : staged) stores.push_back(std::move(entry.store));
                        const uint32_t layers = snapshot_.geometry.attention_layers == 0
                            ? 1 : snapshot_.geometry.attention_layers;
                        const uint32_t heads = snapshot_.geometry.kv_heads == 0
                            ? 1 : snapshot_.geometry.kv_heads;
                        if (!routing_summary_index_.set_all(std::move(stores), layers, heads)) {
                            publication_failed = true;
                        } else {
                            routing_summaries_ = std::move(compatibility);
                            store_copy_count_ += staged.size();
                        }
                    }
                }
                if (publication_failed) {
                    // Stores are staged locally, so discard the whole seal
                    // wave and leave every changed page queued for retry.
                    for (auto & item : changed) {
                        if (item.needs_summary) item.summary_ok = false;
                    }
                }
            }
        }

        uint32_t sealed = 0;
        for (const auto & item : changed) {
            auto & page = pages_[item.index];
            if (item.needs_summary && item.summary_ok) {
                page.summary_content_version = page.content_version;
            } else if (item.needs_summary) {
                queue_maintenance(page);
            }
            if (!item.needs_summary || item.summary_ok) {
                ++seal_pages_changed_;
                ++sealed;
            }
            queue_generation_page(page);
        }
        maintenance_processing_indices_.clear();
        return sealed;
    } catch (...) {
        maintenance_processing_indices_.clear();
        return 0;
    }
}

bool llama_kv_pager::invalidate_host_page(
        const llama_kv_page_id & page) noexcept {
    if (!invalidate_routing_summaries({ page })) return false;
    const bool invalidated = !host_ || host_->invalidate(page);
    if (invalidated) forget_logical_page(page);
    for (auto & resident : pages_) {
        if (!resident.present || resident.record.id != page) continue;
        resident.record.host_valid = false;
        resident.record.dirty = true;
        resident.host_content_version = 0;
        resident.summary_content_version = 0;
        if (resident.record.state == llama_kv_page_state::host_clean ||
                resident.record.state == llama_kv_page_state::gpu_host_clean) {
            resident.record.state = llama_kv_page_state::gpu_dirty;
        }
        queue_maintenance(resident);
        (void) publish_page(resident);
    }
    return invalidated;
}

void llama_kv_pager::bind_representation_identity(
        uint64_t model_identity,
        uint64_t topology_identity,
        uint64_t codec_digest,
        uint64_t codebook_digest,
        uint64_t rotation_digest,
        uint64_t meansub_digest,
        uint64_t representation_epoch) noexcept {
    page_identity_ = {};
    page_identity_.session_generation = 1;
    page_identity_.representation_epoch = representation_epoch;
    page_identity_.model_identity = model_identity;
    page_identity_.topology_identity = topology_identity;
    page_identity_.codec_digest = codec_digest;
    page_identity_.codebook_digest = codebook_digest;
    page_identity_.rotation_digest = rotation_digest;
    page_identity_.meansub_digest = meansub_digest;
    // Summary vectors are authenticated by the same representation identity
    // as page records. This prevents a retained summary from being compared
    // with a query captured under a different codec/rotation domain.
    routing_summary_config_.coordinate_identity = routing_coordinate_identity(
            codec_digest, codebook_digest, rotation_digest, meansub_digest);
}

llama_kv_pager_write_status llama_kv_pager::publish_page(page_state & page) noexcept {
    page.record.content_version = page.content_version;
    uint32_t valid_length = 0;
    uint32_t valid_count = 0;
    for (uint32_t row = 0; row < page.valid_rows.size(); ++row) {
        if (page.valid_rows[row] != 0) {
            valid_length = row + 1;
            ++valid_count;
        }
    }
    page.record.valid_length = valid_length;
    page.record.contiguous_prefix = valid_count == valid_length;
    auto tx = residency_.begin();
    llama_kv_residency_status result = llama_kv_residency_status::not_found;
    for (const auto & existing : tx.pages()) {
        if (existing.id.session_generation == page.record.id.session_generation &&
            existing.id.sequence_id == page.record.id.sequence_id &&
            existing.id.sequence_generation == page.record.id.sequence_generation &&
            existing.id.logical_page == page.record.id.logical_page &&
            existing.id.attention_layer == page.record.id.attention_layer) {
            result = residency_.update(tx, page.record);
            break;
        }
        // begin_restore_page intentionally replaces the serialized identity
        // after begin_write has reserved a physical slot.  The slot is unique,
        // so it is the safe transaction key for that one identity transition.
        if (existing.physical_slot == page.record.physical_slot) {
            // Restore publication may replace the provisional identity created
            // by begin_write() with the authenticated checkpoint identity.
            // The indexed cold catalogue must lose that provisional record at
            // the same boundary, or exact enumeration will expose both
            // generations after the physical slot is reused.
            forget_logical_page(existing.id);
            result = residency_.update(tx, page.record);
            break;
        }
    }
    if (result == llama_kv_residency_status::not_found) {
        result = residency_.replace(tx, page.record);
    }
    const auto publication = result == llama_kv_residency_status::ok
        ? residency_.publish(tx) : result;
    if (publication != llama_kv_residency_status::ok) {
        // Failure-only evidence: successful writes do not scan, time, or log
        // anything extra. Retain the producing status before rollback.
        std::fprintf(stderr, "KV pager publish failure result=%u publish=%u seq=%d page=%u slot=%u begin=%d end=%d pins=%u\n",
                unsigned(result), unsigned(publication), page.record.id.sequence_id,
                page.record.id.logical_page, page.record.physical_slot,
                page.record.id.position_begin, page.record.id.position_end,
                page.record.pin_count);
        residency_.rollback(tx);
        return llama_kv_pager_write_status::transaction;
    }
    remember_logical_page(page.record);
    return llama_kv_pager_write_status::ok;
}

llama_kv_pager_write_status llama_kv_pager::erase_page(
        page_state & page, bool preserve_host) noexcept {
    if (!page.present) return llama_kv_pager_write_status::ok;
    const uint32_t page_index = uint32_t(&page - pages_.data());
    auto tx = residency_.begin();
    // The in-memory record may have just had its pin count or valid range changed
    // (for example while cancelling the write frontier). Bring the transaction up
    // to that record before erasing it, otherwise erase() would inspect the older
    // pinned snapshot and reject an otherwise legal removal.
    const auto update = residency_.update(tx, page.record);
    const auto result = update == llama_kv_residency_status::ok
        ? residency_.erase(tx, page.record.id)
        : update;
    if (result != llama_kv_residency_status::ok ||
        residency_.publish(tx) != llama_kv_residency_status::ok) {
        residency_.rollback(tx);
        return result == llama_kv_residency_status::pinned_slot
            ? llama_kv_pager_write_status::all_pinned
            : llama_kv_pager_write_status::transaction;
    }
    if (page.owner == page_owner::current_turn_generation && page.owner_turn_id != 0) {
        const auto turn = turn_states_.find(page.record.id.sequence_id);
        if (turn != turn_states_.end() && turn->second.turn_id == page.owner_turn_id) {
            auto & queue = turn->second.completed_generation_pages;
            const auto queued = std::find(queue.begin(), queue.end(), page.record.id);
            if (queued != queue.end()) queue.erase(queued);
        }
    }
    if (page.record.physical_slot < slot_pages_.size()) {
        slot_pages_[page.record.physical_slot] = -1;
    }
    if (host_ && !preserve_host) {
        (void) host_->invalidate(page.record.id);
    }
    // An eviction with preserve_host=true leaves the canonical bytes alive;
    // its sealed routing summary is part of that cold-page authority and must
    // remain selectable for a later natural promotion.  Destructive removal
    // still invalidates the summary together with the host object.
    if (!preserve_host) {
        invalidate_routing_summaries({ page.record.id });
        forget_logical_page(page.record.id);
    } else {
        auto cold = page.record;
        cold.physical_slot = UINT32_MAX;
        cold.state = llama_kv_page_state::host_clean;
        cold.host_valid = true;
        cold.dirty = false;
        cold.pin_count = 0;
        // Keep the content version captured by the sealed routing summary.
        // The serialized page generation authenticates the host object, but
        // it is independent of the version proving the summary describes
        // these bytes.
        cold.content_version = page.content_version;
        remember_logical_page(cold);
    }
    page = {};
    if (current_page_index_ == page_index) {
        current_page_index_ = UINT32_MAX;
    }
    return llama_kv_pager_write_status::ok;
}

llama_kv_pager::page_state * llama_kv_pager::find_page(
        int32_t sequence_id, uint32_t logical_page) noexcept {
    for (auto & page : pages_) {
        if (page.present && page.record.id.sequence_id == sequence_id &&
            page.record.id.logical_page == logical_page) return &page;
    }
    return nullptr;
}

const llama_kv_pager::page_state * llama_kv_pager::find_page(
        int32_t sequence_id, uint32_t logical_page) const noexcept {
    for (const auto & page : pages_) {
        if (page.present && page.record.id.sequence_id == sequence_id &&
            page.record.id.logical_page == logical_page) return &page;
    }
    return nullptr;
}

llama_kv_pager::page_state * llama_kv_pager::find_slot(uint32_t slot) noexcept {
    if (slot >= slot_pages_.size() || slot_pages_[slot] < 0 ||
        size_t(slot_pages_[slot]) >= pages_.size()) return nullptr;
    page_state & page = pages_[size_t(slot_pages_[slot])];
    return page.present ? &page : nullptr;
}

void llama_kv_pager::release_current_pin(page_state * except) noexcept {
    if (current_page_index_ == UINT32_MAX || current_page_index_ >= pages_.size()) return;
    page_state & page = pages_[current_page_index_];
    if (!page.present || &page == except || page.host_inflight ||
        page.record.pin_count == 0) return;
    page.record.pin_count--;
    if (page.record.state == llama_kv_page_state::filling_gpu &&
        page.valid_rows.size() == snapshot_.geometry.page_tokens &&
        std::all_of(page.valid_rows.begin(), page.valid_rows.end(), [](uint8_t value) { return value != 0; })) {
        page.record.state = llama_kv_page_state::gpu_dirty;
    }
    queue_maintenance(page);
    (void) publish_page(page);
}

void llama_kv_pager::release_sequence_pins(int32_t sequence_id) noexcept {
    for (auto & page : pages_) {
        if (!page.present || (sequence_id >= 0 && page.record.id.sequence_id != sequence_id) ||
            page.record.pin_count == 0) {
            continue;
        }
        page.record.pin_count = 0;
        if (page.record.state == llama_kv_page_state::filling_gpu &&
            page.valid_rows.size() == snapshot_.geometry.page_tokens &&
            std::all_of(page.valid_rows.begin(), page.valid_rows.end(),
                        [](uint8_t value) { return value != 0; })) {
            page.record.state = llama_kv_page_state::gpu_dirty;
        }
        queue_maintenance(page);
        (void) publish_page(page);
    }
}

llama_kv_pager_write_status llama_kv_pager::begin_write(
        int32_t sequence_id, uint64_t sequence_generation, llama_pos position,
        llama_kv_pager_write_ticket & ticket) noexcept {
    return begin_write_planned(sequence_id, sequence_generation, position,
            ticket, UINT32_MAX, nullptr, 0);
}

llama_kv_pager_write_status llama_kv_pager::begin_write_planned(
        int32_t sequence_id, uint64_t sequence_generation, llama_pos position,
        llama_kv_pager_write_ticket & ticket, uint32_t planned_slot,
        const llama_kv_page_id * planned_victim,
        uint64_t planned_victim_content_version) noexcept {
    ticket = {};
    ticket.attention_layer = UINT32_MAX;
    if (!snapshot_.initialized || snapshot_.physical_page_count == 0) {
        return llama_kv_pager_write_status::disabled;
    }
    if (sequence_id < 0 || position < 0 || uint64_t(position) >= snapshot_.geometry.context_tokens ||
        snapshot_.geometry.page_tokens == 0) {
        return llama_kv_pager_write_status::invalid_position;
    }
    // Older callers did not carry the sequence-generation sideband.  Bind
    // those writes to the first live generation instead of emitting an
    // unauthenticated zero into a sealed host-page identity.
    sequence_generation = sequence_generation == 0 ? 1 : sequence_generation;
    const uint64_t logical64 = uint64_t(position) / snapshot_.geometry.page_tokens;
    const uint64_t offset64 = uint64_t(position) % snapshot_.geometry.page_tokens;
    if (logical64 >= snapshot_.logical_page_count || offset64 > UINT32_MAX ||
        snapshot_.geometry.page_tokens > UINT32_MAX) {
        return llama_kv_pager_write_status::overflow;
    }
    const uint32_t logical = uint32_t(logical64);
    const uint32_t offset = uint32_t(offset64);
    const auto transaction_failure = [&](const char * stage, const page_state * failed) {
        // Bounded on errors only; never a per-token success diagnostic or a
        // cold-catalogue dump. This distinguishes a stale host tail from a
        // planned-victim conflict without changing admission semantics.
        std::fprintf(stderr, "KV pager write transaction stage=%s seq=%d position=%d logical=%u planned_slot=%u page=%u slot=%u state=%u pins=%u host=%u dirty=%u inflight=%u content=%llu host_content=%llu summary_content=%llu\n",
                stage, sequence_id, position, logical, planned_slot,
                failed ? failed->record.id.logical_page : UINT32_MAX,
                failed ? failed->record.physical_slot : UINT32_MAX,
                failed ? unsigned(failed->record.state) : 0,
                failed ? failed->record.pin_count : 0,
                failed ? unsigned(failed->record.host_valid) : 0,
                failed ? unsigned(failed->record.dirty) : 0,
                failed ? unsigned(failed->host_inflight) : 0,
                failed ? (unsigned long long) failed->content_version : 0,
                failed ? (unsigned long long) failed->host_content_version : 0,
                failed ? (unsigned long long) failed->summary_content_version : 0);
        return llama_kv_pager_write_status::transaction;
    };
    const auto turn = turn_states_.find(sequence_id);
    const bool generation_active = turn != turn_states_.end() &&
        turn->second.phase == llama_kv_pager_turn_phase::generating;
    const uint64_t active_turn_id = generation_active ? turn->second.turn_id : 0;
    const auto find_victim = [&]() -> page_state * {
        if (generation_active) {
            if (auto * generated = oldest_generation_victim(sequence_id, active_turn_id)) {
                return generated;
            }
            return oldest_unselected_history_victim(
                sequence_id, turn->second, {});
        }
        page_state * oldest = nullptr;
        for (uint32_t i = 0; i < slot_pages_.size(); ++i) {
            page_state * candidate = find_slot(i);
            if (candidate && !frozen_history_page(candidate) && !request_retained(candidate->record.id) && !candidate->host_inflight &&
                    !candidate->record.dirty &&
                    candidate->record.pin_count == 0 && candidate->record.host_valid &&
                    candidate->host_content_version == candidate->content_version &&
                    candidate->record.content_version == candidate->content_version &&
                    (routing_summary_provider_.build == nullptr ||
                     candidate->summary_content_version == candidate->content_version) &&
                    (candidate->record.state == llama_kv_page_state::host_clean ||
                     candidate->record.state == llama_kv_page_state::gpu_host_clean) &&
                    (oldest == nullptr || write_victim_before(*candidate, *oldest))) {
                oldest = candidate;
            }
        }
        return oldest;
    };
    const uint64_t physical = uint64_t(snapshot_.physical_page_count - 1) * snapshot_.geometry.page_tokens + offset;
    if (physical > UINT32_MAX) return llama_kv_pager_write_status::overflow;
    page_state * page = find_page(sequence_id, logical);
    if (page != nullptr && page->record.id.sequence_generation != sequence_generation) {
        return llama_kv_pager_write_status::stale_generation;
    }
    if (frozen_history_page(page)) return llama_kv_pager_write_status::all_pinned;
    if (page != nullptr && page->host_inflight) {
        // The GPU source slot is pinned until its D2H event has completed. A
        // tail rewrite must wait for that publication rather than racing the
        // canonical copy or silently overwriting its version.  The completion
        // may already be ready, but not yet drained by synchronize(); consume
        // it here before failing a valid append boundary.  This is one bounded
        // wait per affected page boundary, never one wait per row.
        if (host_ && host_->async_enabled()) {
            drain_host_completions();
            if (page->host_inflight) {
                wait_host_completions();
            }
        }
        if (page->host_inflight) {
            return llama_kv_pager_write_status::pending_copy;
        }
    }
    const uint64_t content_version_before = page != nullptr ? page->content_version : 0;
    const llama_kv_page_id previous_id = page != nullptr ? page->record.id : llama_kv_page_id{};
    const page_owner owner_before = page != nullptr ? page->owner : page_owner::prior_turn_history;
    const uint64_t owner_turn_before = page != nullptr ? page->owner_turn_id : 0;
    const bool generation_queued_before = page != nullptr && page->generation_queued;
    if (page != nullptr) {
        // The first rewrite invalidates a sealed summary; subsequent rows of
        // the dirty append tail must not copy/recount every historical store.
        // A promoted cold page can still have a retained summary with a zero
        // resident marker, so also check its complete retained identity.
        if (page->summary_content_version != 0 || routing_summaries_.contains(previous_id)) {
            if (!invalidate_routing_summaries({ previous_id })) {
                return transaction_failure("tail_summary_invalidation", page);
            }
        }
        page->content_version = advance_content_version(page->content_version);
        page->host_content_version = 0;
        page->summary_content_version = 0;
    }
    if (page != nullptr && page->record.host_valid && host_ &&
        !host_->invalidate(page->record.id)) {
        page->content_version = content_version_before;
        page->host_content_version = page->content_version;
        page->summary_content_version = 0;
        return transaction_failure("tail_host_invalidation", page);
    }
    if (page != nullptr && page->record.host_valid) {
        page->record.host_valid = false;
        page->record.dirty = true;
    }
    if (page != nullptr) {
        page->owner = page_owner::mutable_current_write;
        page->owner_turn_id = generation_active ? active_turn_id : 0;
        page->generation_queued = false;
    }

    // Crossing into another logical page closes the previous append tail.
    // Release its frontier pin before admission, then clear the frontier
    // identity so the bounded maintenance pass may seal that now-immutable
    // tail before selecting a replacement slot.
    release_current_pin(page);
    if (current_page_index_ < pages_.size() &&
            (page == nullptr || &pages_[current_page_index_] != page)) {
        current_page_index_ = UINT32_MAX;
    }
    bool created = false;
    if (page == nullptr) {
        uint32_t slot = UINT32_MAX;
        if (planned_slot != UINT32_MAX) {
            slot = planned_slot;
            if (slot >= slot_pages_.size()) return transaction_failure("planned_slot_range", page);
            if (planned_victim != nullptr) {
                page_state * candidate = find_slot(slot);
                if (candidate == nullptr || candidate->record.id != *planned_victim ||
                        candidate->content_version != planned_victim_content_version ||
                        candidate->host_inflight || candidate->record.pin_count != 0 ||
                        frozen_history_page(candidate) || request_retained(candidate->record.id) || !candidate->record.host_valid ||
                        candidate->record.dirty ||
                        candidate->host_content_version != candidate->content_version ||
                        candidate->record.content_version != candidate->content_version ||
                        (routing_summary_provider_.build != nullptr &&
                         candidate->summary_content_version != candidate->content_version) ||
                        (candidate->record.state != llama_kv_page_state::host_clean &&
                         candidate->record.state != llama_kv_page_state::gpu_host_clean)) {
                    return transaction_failure("planned_victim_revalidation", candidate);
                }
                const auto turn_state = turn_states_.find(sequence_id);
                if (turn_state != turn_states_.end() &&
                        turn_state->second.phase == llama_kv_pager_turn_phase::generating) {
                    const auto * generation_victim = oldest_generation_victim(
                        sequence_id, turn_state->second.turn_id);
                    const auto * history_victim = oldest_unselected_history_victim(
                        sequence_id, turn_state->second, {});
                    if (generation_victim != candidate && history_victim != candidate) {
                        return transaction_failure("planned_generation_victim", candidate);
                    }
                }
                if (erase_page(*candidate, true) != llama_kv_pager_write_status::ok) {
                    return transaction_failure("planned_victim_erase", candidate);
                }
            } else if (slot_pages_[slot] >= 0) {
                return transaction_failure("planned_slot_occupied", find_slot(slot));
            }
        } else {
            for (uint32_t i = 0; i < slot_pages_.size(); ++i) {
                if (slot_pages_[i] < 0) { slot = i; break; }
            }
        }
        if (slot == UINT32_MAX && planned_slot == UINT32_MAX) {
            // A page may only leave the target pool after both canonical host
            // bytes and its immutable routing summary have been published.
            // Give the maintenance queue one bounded opportunity to finish
            // that pair before selecting an eviction victim.
            (void) seal_ready_pages(false);
            page_state * candidate = find_victim();
            if (candidate != nullptr) {
                slot = candidate->record.physical_slot;
                if (erase_page(*candidate, true) != llama_kv_pager_write_status::ok) {
                    return transaction_failure("victim_erase", candidate);
                }
            }
        }
        if (slot == UINT32_MAX) {
            // A completed GPU page may still be temporarily pinned while its
            // asynchronous canonical host capture is in flight. Do not turn
            // that transient state into a permanent all-pinned refusal: wait
            // for the bounded host queue, publish its completions, then retry
            // the same victim search once. Other callers and backends retain
            // the original fail-closed behavior when no host page is usable.
            if (host_ && host_->async_enabled()) {
                // Drain already-published completions first. The host worker
                // bounds its notification queue, so waiting before this drain
                // could otherwise wait for a worker that is waiting for room.
                drain_host_completions();
                wait_host_completions();
                page_state * candidate = find_victim();
                if (candidate != nullptr) {
                    slot = candidate->record.physical_slot;
                    if (erase_page(*candidate, true) != llama_kv_pager_write_status::ok) {
                        return transaction_failure("async_victim_erase", candidate);
                    }
                }
            }
        }
        if (slot == UINT32_MAX) {
            bool pinned = false;
            for (const auto & candidate : pages_) {
                pinned = pinned || (candidate.present && candidate.record.pin_count != 0);
            }
            return pinned ? llama_kv_pager_write_status::all_pinned : llama_kv_pager_write_status::no_victim;
        }
        size_t page_index = 0;
        while (page_index < pages_.size() && pages_[page_index].present) ++page_index;
        if (page_index == pages_.size()) pages_.push_back({});
        page = &pages_[page_index];
        page->record = {};
        page->record.id = page_identity_;
        page->record.physical_slot = slot;
        page->record.id.session_generation = 1;
        page->record.id.sequence_id = sequence_id;
        page->record.id.sequence_generation = sequence_generation;
        page->record.id.logical_page = logical;
        page->record.id.page_generation = uint32_t(++mutation_generation_);
        page->record.id.position_begin = llama_pos(
                uint64_t(logical) * snapshot_.geometry.page_tokens);
        page->valid_rows.assign(snapshot_.geometry.page_tokens, 0);
        page->present = true;
        page->completed_segments = 0;
        page->content_version = 1;
        page->host_content_version = 0;
        page->summary_content_version = 0;
        page->owner = page_owner::mutable_current_write;
        page->owner_turn_id = generation_active ? active_turn_id : 0;
        page->generation_queued = false;
        slot_pages_[slot] = int32_t(page_index);
        created = true;
    }
    const bool row_was_valid = page->valid_rows[offset] != 0;
    page->valid_rows[offset] = 1;
    uint32_t end_row = 0;
    for (uint32_t i = 0; i < page->valid_rows.size(); ++i) {
        if (page->valid_rows[i]) end_row = i + 1;
    }
    const uint64_t end = std::min<uint64_t>(snapshot_.geometry.context_tokens,
            uint64_t(page->record.id.position_begin) + end_row);
    page->record.id.position_end = llama_pos(end);
    const bool full = page->valid_rows.size() == snapshot_.geometry.page_tokens &&
        std::all_of(page->valid_rows.begin(), page->valid_rows.end(),
                    [](uint8_t value) { return value != 0; });
    page->record.state = full
        ? llama_kv_page_state::gpu_dirty : llama_kv_page_state::filling_gpu;
    page->record.host_valid = false;
    page->record.dirty = true;
    page->record.pin_count++;
    current_page_index_ = uint32_t(page - pages_.data());
    // The mutable tail is intentionally not a maintenance item. It becomes
    // eligible when it fills, or when a later page takes over and releases
    // the old frontier pin.
    if (full) {
        queue_maintenance(*page);
    }
    if (publish_page(*page) != llama_kv_pager_write_status::ok) {
        page->valid_rows[offset] = row_was_valid;
        if (!created) {
            page->content_version = content_version_before;
            page->host_content_version = 0;
            page->summary_content_version = 0;
            page->owner = owner_before;
            page->owner_turn_id = owner_turn_before;
            page->generation_queued = generation_queued_before;
        }
        if (created) {
            slot_pages_[page->record.physical_slot] = -1;
            *page = {};
        }
        return transaction_failure("write_publication", page);
    }
    page->owner = generation_active
        ? page_owner::current_turn_generation : page_owner::prior_turn_history;
    if (!generation_active) page->owner_turn_id = 0;
    ticket.sequence_id = sequence_id;
    ticket.sequence_generation = sequence_generation;
    ticket.logical_page = logical;
    ticket.physical_slot = page->record.physical_slot;
    ticket.physical_row = uint32_t(uint64_t(page->record.physical_slot) * snapshot_.geometry.page_tokens + offset);
    ticket.page_generation = page->record.id.page_generation;
    ticket.position = position;
    ticket.page_created = created;
    ticket.row_was_valid = row_was_valid;
    ticket.content_version_before = content_version_before;
    return llama_kv_pager_write_status::ok;
}

llama_kv_pager_write_status llama_kv_pager::begin_write(
        int32_t sequence_id, uint64_t sequence_generation, llama_pos position,
        uint32_t attention_layer, llama_kv_pager_write_ticket & ticket) noexcept {
    if (attention_layer != UINT32_MAX) {
        const auto & layer_ids = snapshot_.geometry.model_layer_ids;
        const bool known = layer_ids.empty()
            ? attention_layer < snapshot_.geometry.attention_layers
            : std::find(layer_ids.begin(), layer_ids.end(), attention_layer) != layer_ids.end();
        if (!known) {
            ticket = {};
            ticket.attention_layer = attention_layer;
            return llama_kv_pager_write_status::invalid_position;
        }
    }
    const auto status = begin_write(sequence_id, sequence_generation, position, ticket);
    if (status == llama_kv_pager_write_status::ok) {
        ticket.attention_layer = attention_layer;
    }
    return status;
}

llama_kv_pager_write_status llama_kv_pager::begin_write_batch(
        int32_t sequence_id, uint64_t sequence_generation,
        const std::vector<llama_pos> & positions,
        std::vector<llama_kv_pager_write_ticket> & tickets) noexcept {
    tickets.clear();
    if (positions.empty()) {
        return llama_kv_pager_write_status::ok;
    }
    try {
        // Admission must be decided before begin_write() can evict a clean
        // page.  Otherwise a batch that crosses H can fail after its first
        // new page and ticket cancellation cannot restore the evicted page.
        std::vector<uint32_t> written_logical_pages;
        std::vector<uint32_t> new_logical_pages;
        new_logical_pages.reserve(positions.size());
        written_logical_pages.reserve(positions.size());
        for (const llama_pos position : positions) {
            if (sequence_id < 0 || position < 0 ||
                    snapshot_.geometry.page_tokens == 0 ||
                    uint64_t(position) >= snapshot_.geometry.context_tokens) {
                return llama_kv_pager_write_status::invalid_position;
            }
            const uint64_t logical64 = uint64_t(position) /
                    snapshot_.geometry.page_tokens;
            if (logical64 >= snapshot_.logical_page_count || logical64 > UINT32_MAX) {
                return llama_kv_pager_write_status::overflow;
            }
            const uint32_t logical = uint32_t(logical64);
            if (std::find(written_logical_pages.begin(), written_logical_pages.end(), logical) ==
                    written_logical_pages.end()) {
                written_logical_pages.push_back(logical);
            }
            const auto * page = find_page(sequence_id, logical);
            if (page != nullptr) {
                if (page->record.id.sequence_generation !=
                        (sequence_generation == 0 ? 1 : sequence_generation)) {
                    return llama_kv_pager_write_status::stale_generation;
                }
                continue;
            }
            if (std::find(new_logical_pages.begin(), new_logical_pages.end(), logical) ==
                    new_logical_pages.end()) {
                new_logical_pages.push_back(logical);
            }
        }

        struct planned_page_slot {
            uint32_t logical_page = UINT32_MAX;
            uint32_t slot = UINT32_MAX;
            llama_kv_page_id victim{};
            uint64_t victim_content_version = 0;
            bool has_victim = false;
        };
        std::vector<planned_page_slot> reservation;
        const auto build_reservation_plan = [&]() {
            reservation.clear();
            std::vector<uint32_t> slots;
            std::vector<llama_kv_page_id> victims;
            for (uint32_t slot = 0; slot < slot_pages_.size(); ++slot) {
                if (slot_pages_[slot] < 0) slots.push_back(slot);
            }
            const auto active = turn_states_.find(sequence_id);
            if (active != turn_states_.end() &&
                    active->second.phase == llama_kv_pager_turn_phase::generating) {
                auto & fifo = active->second.completed_generation_pages;
                size_t at = 0;
                while (at < fifo.size()) {
                    const auto identity = fifo[at];
                    page_state * page = find_page(sequence_id, identity.logical_page);
                    if (page == nullptr || page->record.id != identity ||
                            page->owner != page_owner::current_turn_generation ||
                            page->owner_turn_id != active->second.turn_id ||
                            !page->generation_queued) {
                        fifo.erase(fifo.begin() + at);
                        continue;
                    }
                    if (request_retained(page->record.id)) {
                        page->generation_queued = false;
                        fifo.erase(fifo.begin() + at);
                        continue;
                    }
                    // A valid oldest page awaiting a pin or seal fence blocks
                    // younger entries. Touched pages are protected by the same
                    // FIFO rule and cannot be skipped to satisfy this batch.
                    if (std::find(written_logical_pages.begin(), written_logical_pages.end(),
                            identity.logical_page) != written_logical_pages.end() ||
                            !generation_page_evictable(page, sequence_id, active->second.turn_id)) {
                        break;
                    }
                    victims.push_back(identity);
                    ++at;
                }
                // Explicitly selected history and currently pinned writes are
                // protected, but any other authenticated host-backed prior
                // page may supply the generation tail's first physical slot
                // before the turn has produced a completed FIFO page.
                while (victims.size() < new_logical_pages.size()) {
                    std::vector<uint32_t> excluded = written_logical_pages;
                    for (const auto & victim : victims) {
                        excluded.push_back(victim.logical_page);
                    }
                    const auto * candidate = oldest_unselected_history_victim(
                        sequence_id, active->second, excluded);
                    if (candidate == nullptr) break;
                    victims.push_back(candidate->record.id);
                }
            } else {
                const size_t needed = new_logical_pages.size() > slots.size()
                    ? new_logical_pages.size() - slots.size() : 0;
                std::vector<const page_state *> oldest_candidates;
                oldest_candidates.reserve(needed);
                for (uint32_t slot = 0; slot < slot_pages_.size(); ++slot) {
                    if (slot_pages_[slot] < 0) continue;
                    const page_state * page = find_slot(slot);
                    if (page == nullptr || (page->record.id.sequence_id == sequence_id &&
                            std::find(written_logical_pages.begin(), written_logical_pages.end(),
                                page->record.id.logical_page) != written_logical_pages.end())) continue;
                    if (!frozen_history_page(page) && !request_retained(page->record.id) && !page->host_inflight && !page->record.dirty &&
                            page->record.pin_count == 0 && page->record.host_valid &&
                            page->host_content_version == page->content_version &&
                            page->record.content_version == page->content_version &&
                            (routing_summary_provider_.build == nullptr ||
                             page->summary_content_version == page->content_version) &&
                            (page->record.state == llama_kv_page_state::host_clean ||
                             page->record.state == llama_kv_page_state::gpu_host_clean)) {
                        const auto at = std::lower_bound(oldest_candidates.begin(),
                                oldest_candidates.end(), page,
                                [](const page_state * lhs, const page_state * rhs) {
                            return write_victim_before(*lhs, *rhs);
                        });
                        if (needed != 0 && (oldest_candidates.size() < needed ||
                                at != oldest_candidates.end())) {
                            oldest_candidates.insert(at, page);
                            if (oldest_candidates.size() > needed) {
                                oldest_candidates.pop_back();
                            }
                        }
                    }
                }
                for (const auto * candidate : oldest_candidates) {
                    victims.push_back(candidate->record.id);
                }
            }
            size_t victim_at = 0;
            for (const uint32_t logical : new_logical_pages) {
                if (!slots.empty()) {
                    reservation.push_back({ logical, slots.front(), {}, 0, false });
                    slots.erase(slots.begin());
                } else if (victim_at < victims.size()) {
                    const auto victim = victims[victim_at++];
                    const page_state * page = find_page(victim.sequence_id, victim.logical_page);
                    if (page == nullptr || page->record.id != victim) return false;
                    reservation.push_back({ logical, page->record.physical_slot, victim,
                            page->content_version, true });
                } else {
                    reservation.clear();
                    return false;
                }
            }
            return true;
        };

        // Calls arrive after the preceding graph fence. Release only this
        // pager's completed frontier, and only when the new batch will not
        // write that page. Ticket pins on every other page remain untouched.
        if (current_page_index_ < pages_.size()) {
            page_state & frontier = pages_[current_page_index_];
            if (frontier.present && frontier.record.id.sequence_id == sequence_id &&
                    std::find(written_logical_pages.begin(), written_logical_pages.end(),
                        frontier.record.id.logical_page) == written_logical_pages.end() &&
                    !frontier.host_inflight) {
                release_current_pin(nullptr);
                current_page_index_ = UINT32_MAX;
            }
        }

        // The batch preflight must give completed full pages the same
        // maintenance opportunity as begin_write().  A write frontier keeps
        // its page pinned until the graph fence is complete; once the page is
        // full, sealing publishes its host copy and releases that pin so the
        // batch can evict it atomically when the next logical page crosses H.
        // Publish its routing summary at this actual capacity boundary too:
        // an otherwise clean page is not a candidate until both are current.
        if (!build_reservation_plan() && host_) {
            (void) seal_ready_pages(true);
        }

        // A completion may be the only producer that can turn a slot into a
        // clean host-backed victim.  Wait once at this capacity boundary, not
        // once per token or once per attempted row.
        if (!build_reservation_plan() && host_ &&
                host_->async_enabled()) {
            drain_host_completions();
            if (!build_reservation_plan() && host_inflight_pages() != 0) {
                wait_host_completions();
            }
        }

        if (!build_reservation_plan()) {
            bool any_page = false;
            bool all_pinned = true;
            for (const auto & page : pages_) {
                if (!page.present) continue;
                any_page = true;
                all_pinned = all_pinned && page.record.pin_count != 0;
            }
            return any_page && all_pinned
                ? llama_kv_pager_write_status::all_pinned
                : llama_kv_pager_write_status::no_victim;
        }

        // A cached append can legitimately rewrite the page that was just
        // handed to the asynchronous host-seal worker.  Drain ready
        // completions and, only if one of this batch's pages remains in
        // flight, wait for the bounded worker queue once.  Waiting on the
        // batch boundary preserves the authenticated host publication while
        // avoiding the old immediate transaction failure and any per-row
        // polling loop.
        const auto has_inflight_target = [&]() {
            for (const llama_pos position : positions) {
                const uint32_t logical = uint32_t(uint64_t(position) /
                        snapshot_.geometry.page_tokens);
                const auto * page = find_page(sequence_id, logical);
                if (page != nullptr && page->host_inflight) return true;
            }
            return false;
        };
        if (host_ && host_->async_enabled() && has_inflight_target()) {
            drain_host_completions();
            if (has_inflight_target()) {
                wait_host_completions();
            }
        }
        if (has_inflight_target()) {
            return llama_kv_pager_write_status::pending_copy;
        }

        tickets.reserve(positions.size());
        for (const llama_pos position : positions) {
            llama_kv_pager_write_ticket ticket;
            const uint32_t logical = uint32_t(uint64_t(position) /
                    snapshot_.geometry.page_tokens);
            const bool is_new = std::find(new_logical_pages.begin(),
                    new_logical_pages.end(), logical) != new_logical_pages.end() &&
                    find_page(sequence_id, logical) == nullptr;
            const auto planned = is_new ? std::find_if(reservation.begin(), reservation.end(),
                    [logical](const planned_page_slot & entry) {
                        return entry.logical_page == logical;
                    }) : reservation.end();
            if (is_new && planned == reservation.end()) {
                for (auto it = tickets.rbegin(); it != tickets.rend(); ++it) (void) cancel_write(*it);
                tickets.clear();
                return llama_kv_pager_write_status::transaction;
            }
            const auto status = is_new
                ? begin_write_planned(sequence_id, sequence_generation, position, ticket,
                        planned->slot, planned->has_victim ? &planned->victim : nullptr,
                        planned->victim_content_version)
                : begin_write(sequence_id, sequence_generation, position, ticket);
            if (status != llama_kv_pager_write_status::ok) {
                for (auto it = tickets.rbegin(); it != tickets.rend(); ++it) {
                    (void) cancel_write(*it);
                }
                tickets.clear();
                return status;
            }
            tickets.push_back(ticket);
        }
    } catch (...) {
        for (auto it = tickets.rbegin(); it != tickets.rend(); ++it) {
            (void) cancel_write(*it);
        }
        tickets.clear();
        return llama_kv_pager_write_status::transaction;
    }
    return llama_kv_pager_write_status::ok;
}

llama_kv_pager_write_status llama_kv_pager::begin_restore_page(
        const llama_kv_page_id & identity, llama_pos position,
        llama_kv_pager_write_ticket & ticket) noexcept {
    if (identity.sequence_id < 0 || identity.position_begin < 0 ||
            identity.position_end <= identity.position_begin ||
            position < identity.position_begin || position >= identity.position_end ||
            snapshot_.geometry.page_tokens == 0 ||
            uint64_t(identity.position_begin) / snapshot_.geometry.page_tokens != identity.logical_page ||
            uint64_t(identity.position_end) > snapshot_.geometry.context_tokens) {
        return llama_kv_pager_write_status::invalid_position;
    }
    const auto status = begin_write(identity.sequence_id,
            identity.sequence_generation, position, ticket);
    if (status != llama_kv_pager_write_status::ok) {
        return status;
    }
    page_state * page = find_page(identity.sequence_id, identity.logical_page);
    if (page == nullptr || page->record.physical_slot != ticket.physical_slot) {
        (void) cancel_write(ticket);
        return llama_kv_pager_write_status::transaction;
    }
    const uint32_t physical_slot = page->record.physical_slot;
    page->record.id = identity;
    page->record.physical_slot = physical_slot;
    if (publish_page(*page) != llama_kv_pager_write_status::ok) {
        (void) cancel_write(ticket);
        return llama_kv_pager_write_status::transaction;
    }
    ticket.sequence_id = identity.sequence_id;
    ticket.sequence_generation = identity.sequence_generation;
    ticket.logical_page = identity.logical_page;
    ticket.page_generation = identity.page_generation;
    return llama_kv_pager_write_status::ok;
}

llama_kv_pager_write_status llama_kv_pager::complete_write(
        const llama_kv_pager_write_ticket & ticket, uint32_t completed_segments,
        bool graph_succeeded) noexcept {
    if (!snapshot_.initialized || snapshot_.physical_page_count == 0) {
        return llama_kv_pager_write_status::disabled;
    }
    page_state * page = find_page(ticket.sequence_id, ticket.logical_page);
    if (page == nullptr || page->record.physical_slot != ticket.physical_slot ||
        page->record.id.page_generation != ticket.page_generation ||
        page->record.id.sequence_generation != ticket.sequence_generation ||
        ticket.position < page->record.id.position_begin ||
        uint64_t(ticket.position) >= snapshot_.geometry.context_tokens) {
        return llama_kv_pager_write_status::stale_generation;
    }
    if (!graph_succeeded) {
        return cancel_write(ticket);
    }

    page->completed_segments = std::max(page->completed_segments, completed_segments);
    if (page->record.pin_count != 0) {
        page->record.pin_count--;
    }
    const bool full = !page->valid_rows.empty() && std::all_of(
            page->valid_rows.begin(), page->valid_rows.end(), [](uint8_t value) { return value != 0; });
    const uint64_t expected = uint64_t(snapshot_.geometry.attention_layers) * 2;
    page->record.state = full && page->completed_segments >= expected
        ? llama_kv_page_state::gpu_dirty : llama_kv_page_state::filling_gpu;
    page->record.host_valid = false;
    page->record.dirty = true;
    // The partial page is the write frontier. Keep it pinned until a later page takes over.
    const bool is_current = current_page_index_ < pages_.size() &&
        &pages_[current_page_index_] == page;
    const auto active_turn = turn_states_.find(ticket.sequence_id);
    if (active_turn != turn_states_.end() &&
            active_turn->second.phase == llama_kv_pager_turn_phase::generating) {
        page->owner = page_owner::current_turn_generation;
        page->owner_turn_id = active_turn->second.turn_id;
    } else if (page->owner != page_owner::frozen_history) {
        page->owner = page_owner::prior_turn_history;
        page->owner_turn_id = 0;
    }
    if (full || !is_current) {
        queue_maintenance(*page);
    }
    if (!full && is_current) {
        // A partial page is the write frontier and remains protected until a
        // later page takes over or the post-graph fence releases it.
        page->record.pin_count = std::max(page->record.pin_count, 1u);
    }
    return publish_page(*page);
}

llama_kv_pager_write_status llama_kv_pager::cancel_write(
        const llama_kv_pager_write_ticket & ticket) noexcept {
    if (!snapshot_.initialized || snapshot_.physical_page_count == 0) {
        return llama_kv_pager_write_status::disabled;
    }
    page_state * page = find_page(ticket.sequence_id, ticket.logical_page);
    if (page == nullptr || page->record.physical_slot != ticket.physical_slot ||
        page->record.id.page_generation != ticket.page_generation ||
        page->record.id.sequence_generation != ticket.sequence_generation) {
        return llama_kv_pager_write_status::stale_generation;
    }
    if (page->summary_content_version != 0 || routing_summaries_.contains(page->record.id)) {
        if (!invalidate_routing_summaries({ page->record.id })) {
            return llama_kv_pager_write_status::transaction;
        }
    }
    if (page->record.pin_count != 0) {
        page->record.pin_count--;
    }
    const uint32_t offset = uint32_t(uint64_t(ticket.position) % snapshot_.geometry.page_tokens);
    if (!ticket.row_was_valid && offset < page->valid_rows.size()) {
        page->valid_rows[offset] = 0;
    }
    const bool any = std::any_of(page->valid_rows.begin(), page->valid_rows.end(),
            [](uint8_t value) { return value != 0; });
    if (ticket.page_created && !any) {
        return erase_page(*page);
    }
    if (ticket.content_version_before != 0) {
        page->content_version = ticket.content_version_before;
    }
    page->host_content_version = 0;
    page->summary_content_version = 0;
    uint32_t end_row = 0;
    for (uint32_t i = 0; i < page->valid_rows.size(); ++i) {
        if (page->valid_rows[i]) end_row = i + 1;
    }
    page->record.id.position_end = page->record.id.position_begin + llama_pos(end_row);
    const bool full = page->valid_rows.size() == snapshot_.geometry.page_tokens &&
        std::all_of(page->valid_rows.begin(), page->valid_rows.end(),
                    [](uint8_t value) { return value != 0; });
    page->record.state = full
        ? llama_kv_page_state::gpu_dirty : llama_kv_page_state::filling_gpu;
    page->record.dirty = true;
    const auto active_turn = turn_states_.find(ticket.sequence_id);
    if (active_turn != turn_states_.end() &&
            active_turn->second.phase == llama_kv_pager_turn_phase::generating) {
        page->owner = page_owner::current_turn_generation;
        page->owner_turn_id = active_turn->second.turn_id;
    } else if (page->owner != page_owner::frozen_history) {
        page->owner = page_owner::prior_turn_history;
        page->owner_turn_id = 0;
    }
    page->generation_queued = false;
    queue_maintenance(*page);
    return publish_page(*page);
}

bool llama_kv_pager::physical_row(
        int32_t sequence_id, llama_pos position, uint32_t & row) const noexcept {
    row = UINT32_MAX;
    if (!snapshot_.initialized || snapshot_.physical_page_count == 0 ||
        snapshot_.geometry.page_tokens == 0 || position < 0 ||
        uint64_t(position) >= snapshot_.geometry.context_tokens) return false;
    const uint32_t logical = uint32_t(uint64_t(position) / snapshot_.geometry.page_tokens);
    const uint32_t offset = uint32_t(uint64_t(position) % snapshot_.geometry.page_tokens);
    const page_state * page = find_page(sequence_id, logical);
    if (page == nullptr || offset >= page->valid_rows.size() || !page->valid_rows[offset] ||
        page->record.physical_slot == UINT32_MAX ||
        page->record.physical_slot >= snapshot_.physical_page_count) return false;
    const uint64_t physical = uint64_t(page->record.physical_slot) *
            snapshot_.geometry.page_tokens + offset;
    if (physical > UINT32_MAX || physical >= snapshot_.physical_rows) return false;
    row = uint32_t(physical);
    return true;
}

static bool pager_row_layer_valid(
        const llama_kv_pager_geometry & geometry, uint32_t attention_layer) noexcept {
    if (attention_layer == UINT32_MAX) return true;
    const auto & ids = geometry.model_layer_ids;
    if (ids.empty()) return attention_layer < geometry.attention_layers;
    // Dense decoders have ordinal == model layer ID. Hybrid decoders may
    // interleave recurrent layers, so retain the explicit ID check.
    return (attention_layer < ids.size() && ids[attention_layer] == attention_layer) ||
            std::find(ids.begin(), ids.end(), attention_layer) != ids.end();
}

bool llama_kv_pager::physical_row(
        int32_t sequence_id, llama_pos position, uint32_t attention_layer,
        uint32_t & row) const noexcept {
    if (!pager_row_layer_valid(snapshot_.geometry, attention_layer)) {
        row = UINT32_MAX;
        return false;
    }
    return physical_row(sequence_id, position, row);
}

bool llama_kv_pager::physical_row(
        const llama_kv_pager_write_ticket & ticket, uint32_t attention_layer,
        uint32_t & row) const noexcept {
    row = UINT32_MAX;
    if (!snapshot_.initialized || snapshot_.physical_page_count == 0 ||
        ticket.sequence_id < 0 || ticket.sequence_generation == 0 ||
        ticket.page_generation == 0 || ticket.position < 0 ||
        snapshot_.geometry.page_tokens == 0 ||
        uint64_t(ticket.position) >= snapshot_.geometry.context_tokens ||
        ticket.physical_slot >= snapshot_.physical_page_count) {
        return false;
    }

    const uint64_t logical64 = uint64_t(ticket.position) /
            snapshot_.geometry.page_tokens;
    const uint32_t offset = uint32_t(uint64_t(ticket.position) %
            snapshot_.geometry.page_tokens);
    if (logical64 > UINT32_MAX || ticket.logical_page != uint32_t(logical64) ||
        offset >= snapshot_.geometry.page_tokens) {
        return false;
    }

    const uint64_t expected_row = uint64_t(ticket.physical_slot) *
            snapshot_.geometry.page_tokens + offset;
    if (expected_row > UINT32_MAX || expected_row >= snapshot_.physical_rows ||
        ticket.physical_row != uint32_t(expected_row)) {
        return false;
    }

    // Every layer validates the same ticket for K and V. Resolve its slot
    // directly, then authenticate both the logical owner and the generation
    // so a recycled slot cannot authorize a stale write.
    if (!pager_row_layer_valid(snapshot_.geometry, attention_layer) ||
        ticket.physical_slot >= slot_pages_.size()) {
        return false;
    }
    const int32_t index = slot_pages_[ticket.physical_slot];
    if (index < 0 || size_t(index) >= pages_.size()) return false;
    const auto & page = pages_[size_t(index)];
    if (!page.present || page.record.physical_slot != ticket.physical_slot ||
        page.record.id.sequence_id != ticket.sequence_id ||
        page.record.id.logical_page != ticket.logical_page ||
        page.record.id.sequence_generation != ticket.sequence_generation ||
        page.record.id.page_generation != ticket.page_generation ||
        offset >= page.valid_rows.size() || !page.valid_rows[offset]) {
        return false;
    }

    const auto published = residency_.snapshot();
    const auto & records = published.pages();
    const auto matches = [&](const llama_kv_page_record & record) {
        return record.physical_slot == ticket.physical_slot &&
            record.id == page.record.id &&
            record.state != llama_kv_page_state::absent &&
            record.state != llama_kv_page_state::invalid &&
            record.valid_length > offset;
    };
    // An unfragmented table follows slot order. After eviction, search
    // newest first since replacement pages are appended to the snapshot.
    const bool slot_match = ticket.physical_slot < records.size() && matches(records[ticket.physical_slot]);
    if (!slot_match && std::none_of(records.rbegin(), records.rend(), matches)) {
        return false;
    }

    row = uint32_t(expected_row);
    return true;
}

llama_kv_pager_write_status llama_kv_pager::mutate(
        const llama_kv_pager_mutation & mutation) noexcept {
    if (!snapshot_.initialized || snapshot_.physical_page_count == 0) {
        return llama_kv_pager_write_status::disabled;
    }
    try {
        if (mutation.expected_epoch != 0 &&
            mutation.expected_epoch != residency_.snapshot().epoch()) {
            return llama_kv_pager_write_status::stale_generation;
        }
        const auto selected = [&](const page_state & page, int32_t sequence) {
            return page.present && (sequence < 0 || page.record.id.sequence_id == sequence) &&
                (mutation.sequence_generation == 0 ||
                 page.record.id.sequence_generation == mutation.sequence_generation);
        };
        const llama_pos begin = mutation.position_begin;
        const llama_pos end = mutation.position_end > begin
            ? mutation.position_end : std::numeric_limits<llama_pos>::max();
        const auto overlaps = [&](const page_state & page) {
            return page.record.id.position_end > begin && page.record.id.position_begin < end;
        };

        // Complete affected captures before taking the transaction snapshot.
        // Taking `next` first resurrected stale host_inflight/pin state after
        // wait_host_completions() had retired it in pages_. This applies to
        // turn rewinds, clear/keep and copy/shift as well as suffix removal;
        // none may release a capture pin or reuse its source slot early.
        const auto affects_capture = [&](const page_state & page) {
            if (!page.present) return false;
            switch (mutation.kind) {
                case llama_kv_pager_mutation_kind::clear: return true;
                case llama_kv_pager_mutation_kind::keep:
                    return page.record.id.sequence_id != mutation.sequence_id;
                default:
                    return selected(page, mutation.sequence_id) && overlaps(page);
            }
        };
        if (host_ && host_->async_enabled()) {
            drain_host_completions();
            const auto has_inflight_target = [&]() {
                for (const auto & page : pages_) {
                    if (page.host_inflight && affects_capture(page)) {
                        return true;
                    }
                }
                return false;
            };
            if (has_inflight_target()) {
                wait_host_completions();
            }
            if (has_inflight_target()) return llama_kv_pager_write_status::pending_copy;
        }
        auto next = pages_;
        auto next_slots = slot_pages_;
        uint32_t next_current = current_page_index_;
        uint64_t next_generation = mutation_generation_;
        std::vector<llama_kv_page_id> query_frontier_pin_releases;

        if (mutation.release_sequence_pins) {
            for (auto & page : next) {
                if (!page.present ||
                        (mutation.sequence_id >= 0 &&
                         page.record.id.sequence_id != mutation.sequence_id)) {
                    continue;
                }
                // A transient rollback releases turn/write pins, not an
                // unrelated asynchronous capture's source lease. Keep that
                // lease until completion instead of globally fencing host
                // transfers at every speculative rollback.
                if (page.host_inflight) continue;
                page.record.pin_count = 0;
                if (page.record.state == llama_kv_page_state::filling_gpu &&
                        page.valid_rows.size() == snapshot_.geometry.page_tokens &&
                        std::all_of(page.valid_rows.begin(), page.valid_rows.end(),
                                    [](uint8_t value) { return value != 0; })) {
                    page.record.state = llama_kv_page_state::gpu_dirty;
                }
                page.maintenance_pending = true;
            }
        }
        const auto reject_pinned = [&](const auto & predicate) {
            for (const auto & page : next) {
                if (page.present && page.record.pin_count != 0 && predicate(page)) {
                    return true;
                }
            }
            return false;
        };
        if (mutation.kind == llama_kv_pager_mutation_kind::clear) {
            if (reject_pinned([](const page_state &) { return true; })) {
                return llama_kv_pager_write_status::all_pinned;
            }
            for (auto & page : next) page = {};
            std::fill(next_slots.begin(), next_slots.end(), -1);
            next_current = UINT32_MAX;
        } else if (mutation.kind == llama_kv_pager_mutation_kind::keep) {
            if (reject_pinned([&](const page_state & page) {
                    return page.record.id.sequence_id != mutation.sequence_id;
                })) {
                return llama_kv_pager_write_status::all_pinned;
            }
            for (auto & page : next) {
                if (page.present && page.record.id.sequence_id != mutation.sequence_id) {
                    next_slots[page.record.physical_slot] = -1;
                    page = {};
                }
            }
            if (next_current < next.size() && !next[next_current].present) next_current = UINT32_MAX;
        } else if (mutation.kind == llama_kv_pager_mutation_kind::copy) {
            if (mutation.destination_sequence_id < 0 || mutation.sequence_id < 0) {
                return llama_kv_pager_write_status::invalid_position;
            }
            if (reject_pinned([&](const page_state & page) {
                    return selected(page, mutation.sequence_id) && overlaps(page);
                })) {
                return llama_kv_pager_write_status::all_pinned;
            }
            for (uint32_t logical = 0; logical < next.size(); ++logical) {
                page_state & source = next[logical];
                if (!selected(source, mutation.sequence_id) ||
                    source.record.id.position_end <= mutation.position_begin ||
                    source.record.id.position_begin >= mutation.position_end) continue;
                if (std::any_of(next.begin(), next.end(), [&](const auto & destination) {
                    return destination.present && destination.record.id.sequence_id == mutation.destination_sequence_id &&
                        destination.record.id.logical_page == logical;
                })) {
                    return llama_kv_pager_write_status::no_victim;
                }
                uint32_t slot = UINT32_MAX;
                for (uint32_t i = 0; i < next_slots.size(); ++i) {
                    if (next_slots[i] < 0) { slot = i; break; }
                }
                if (slot == UINT32_MAX) return llama_kv_pager_write_status::no_victim;
                // One compact page index is sufficient for the supported single-sequence target;
                // a destination already occupying this logical page is a co-tenancy refusal.
                page_state copy = source;
                copy.record.physical_slot = slot;
                copy.record.id.sequence_id = mutation.destination_sequence_id;
                copy.record.id.sequence_generation = mutation.sequence_generation != 0
                    ? mutation.sequence_generation : source.record.id.sequence_generation + 1;
                copy.record.id.page_generation = uint32_t(++next_generation);
                copy.record.pin_count = 0;
                copy.record.host_valid = false;
                copy.record.dirty = true;
                // A copied page starts as ordinary prior history.  It must
                // not inherit generation-ring ownership or an enqueue bit
                // from the source page's turn-local content version.
                copy.owner = page_owner::prior_turn_history;
                copy.owner_turn_id = 0;
                copy.generation_queued = false;
                copy.maintenance_pending = true;
                copy.host_content_version = 0;
                copy.summary_content_version = 0;
                size_t copy_index = 0;
                while (copy_index < next.size() && next[copy_index].present) ++copy_index;
                if (copy_index == next.size()) next.push_back({});
                next[copy_index] = std::move(copy);
                next_slots[slot] = int32_t(copy_index);
            }
        } else {
            if (mutation.sequence_id < 0 &&
                    mutation.kind != llama_kv_pager_mutation_kind::remove &&
                    mutation.kind != llama_kv_pager_mutation_kind::rewind) {
                return llama_kv_pager_write_status::invalid_position;
            }
            const auto committed_history = [&](const page_state & page) {
                for (const auto & entry : turn_states_) {
                    if (entry.second.phase == llama_kv_pager_turn_phase::idle) continue;
                    for (const auto & selected : entry.second.selected_history) {
                        if (selected.identity == page.record.id) return true;
                    }
                }
                return false;
            };
            const auto query_rewindable_frontier = [&](const page_state & page) {
                const auto turn = turn_states_.find(page.record.id.sequence_id);
                return mutation.kind == llama_kv_pager_mutation_kind::remove &&
                    turn != turn_states_.end() &&
                    turn->second.phase == llama_kv_pager_turn_phase::query_replay &&
                    turn->second.turn_id != 0 && turn->second.query_start >= 0 &&
                    mutation.position_begin >= turn->second.query_start &&
                    next_current < next.size() && &page == &next[next_current] &&
                    page.record.state == llama_kv_page_state::filling_gpu &&
                    !page.host_inflight && page.record.pin_count == 1 &&
                    mutation.position_begin >= page.record.id.position_begin &&
                    !committed_history(page);
            };
            if (reject_pinned([&](const page_state & page) {
                    return selected(page, mutation.sequence_id) && overlaps(page) &&
                        !query_rewindable_frontier(page);
            })) {
                return llama_kv_pager_write_status::all_pinned;
            }
            for (auto & page : next) {
                if (!selected(page, mutation.sequence_id)) continue;
                if (!overlaps(page)) continue;
                if (mutation.kind == llama_kv_pager_mutation_kind::shift) {
                    if (mutation.shift % llama_pos(snapshot_.geometry.page_tokens) != 0) {
                        return llama_kv_pager_write_status::invalid_position;
                    }
                    const int64_t new_begin = int64_t(page.record.id.position_begin) + mutation.shift;
                    const int64_t new_end = int64_t(page.record.id.position_end) + mutation.shift;
                    if (new_begin < 0 || new_end > int64_t(snapshot_.geometry.context_tokens) ||
                        new_begin % snapshot_.geometry.page_tokens != 0) {
                        return llama_kv_pager_write_status::invalid_position;
                    }
                    const uint32_t new_logical = uint32_t(new_begin / snapshot_.geometry.page_tokens);
                    if (new_logical >= snapshot_.logical_page_count) {
                        return llama_kv_pager_write_status::invalid_position;
                    }
                    page.record.id.logical_page = new_logical;
                    page.record.id.position_begin = llama_pos(new_begin);
                    page.record.id.position_end = llama_pos(new_end);
                } else {
                    const bool preserve_frontier_identity =
                        query_rewindable_frontier(page);
                    for (uint32_t row = 0; row < page.valid_rows.size(); ++row) {
                        const llama_pos pos = page.record.id.position_begin + llama_pos(row);
                        if (pos >= begin && pos < end) page.valid_rows[row] = 0;
                    }
                    if (preserve_frontier_identity) {
                        query_frontier_pin_releases.push_back(page.record.id);
                    }
                    uint32_t end_row = 0;
                    uint32_t valid_count = 0;
                    for (uint32_t row = 0; row < page.valid_rows.size(); ++row) {
                        if (page.valid_rows[row]) { end_row = row + 1; ++valid_count; }
                    }
                    if (end_row == 0) {
                        next_slots[page.record.physical_slot] = -1;
                        page = {};
                    } else {
                        page.record.id.position_end = page.record.id.position_begin + llama_pos(end_row);
                        const bool full = page.valid_rows.size() == snapshot_.geometry.page_tokens &&
                            std::all_of(page.valid_rows.begin(), page.valid_rows.end(),
                                        [](uint8_t value) { return value != 0; });
                        page.record.state = full
                            ? llama_kv_page_state::gpu_dirty : llama_kv_page_state::filling_gpu;
                        if (!preserve_frontier_identity) {
                            page.record.id.page_generation = uint32_t(++next_generation);
                        }
                        page.record.host_valid = false;
                        page.record.dirty = true;
                        page.maintenance_pending = true;
                        page.content_version = advance_content_version(page.content_version);
                        page.record.content_version = page.content_version;
                        page.record.valid_length = end_row;
                        page.record.contiguous_prefix = valid_count == end_row;
                        // The old FIFO entry names the old page identity and
                        // content version.  Keep it lazily discardable, while
                        // allowing the accepted rollback version to enqueue
                        // exactly once after its seal completes.
                        page.generation_queued = false;
                        page.host_content_version = 0;
                        page.summary_content_version = 0;
                    }
                }
                if (mutation.kind == llama_kv_pager_mutation_kind::shift && page.present) {
                    page.record.id.page_generation = uint32_t(++next_generation);
                    page.record.host_valid = false;
                    page.record.dirty = true;
                    page.generation_queued = false;
                    page.maintenance_pending = true;
                    page.host_content_version = 0;
                    page.summary_content_version = 0;
                }
            }
            if (next_current < next.size() && !next[next_current].present) {
                next_current = UINT32_MAX;
            }
            if (mutation.kind == llama_kv_pager_mutation_kind::shift) {
                std::fill(next_slots.begin(), next_slots.end(), -1);
                for (uint32_t i = 0; i < next.size(); ++i) {
                    if (!next[i].present) continue;
                    for (uint32_t j = i + 1; j < next.size(); ++j) {
                        if (next[j].present && next[j].record.id.logical_page == next[i].record.id.logical_page) {
                            return llama_kv_pager_write_status::no_victim;
                        }
                    }
                    if (next[i].record.id.logical_page >= snapshot_.logical_page_count) return llama_kv_pager_write_status::no_victim;
                    next_slots[next[i].record.physical_slot] = int32_t(i);
                }
            }
        }

        auto tx = residency_.begin();
        const auto old_pages = tx.pages();
        if (mutation.release_sequence_pins) {
            for (const auto & old : old_pages) {
                if ((mutation.sequence_id >= 0 &&
                         old.id.sequence_id != mutation.sequence_id) ||
                        old.pin_count == 0) {
                    continue;
                }
                const auto capturing = std::find_if(next.begin(), next.end(),
                        [&](const page_state & page) {
                    return page.present && page.host_inflight &&
                        page.record.id == old.id;
                });
                if (capturing != next.end()) continue;
                auto released = old;
                released.pin_count = 0;
                if (residency_.update(tx, released) != llama_kv_residency_status::ok) {
                    residency_.rollback(tx);
                    return llama_kv_pager_write_status::transaction;
                }
            }
        }
        // Cold pages outlive their resident records. Retire the same complete
        // identities from the host, the logical inventory and every summary.
        std::vector<llama_kv_page_id> invalidations;
        const auto host_selected = [&](const llama_kv_page_id & id,
                                       int32_t sequence) {
            return (sequence < 0 || id.sequence_id == sequence) &&
                (mutation.sequence_generation == 0 ||
                 id.sequence_generation == mutation.sequence_generation);
        };
        if (host_) {
            // Avoid copying every sealed unit and position on a short rewind.
            const bool ranged = mutation.kind == llama_kv_pager_mutation_kind::remove ||
                mutation.kind == llama_kv_pager_mutation_kind::rewind ||
                mutation.kind == llama_kv_pager_mutation_kind::shift;
            for (const auto & id : host_->page_ids(ranged ? begin : 0,
                    ranged ? end : std::numeric_limits<llama_pos>::max())) {
                bool invalidate = false;
                switch (mutation.kind) {
                    case llama_kv_pager_mutation_kind::clear:
                        invalidate = true;
                        break;
                    case llama_kv_pager_mutation_kind::keep:
                        invalidate = id.sequence_id != mutation.sequence_id;
                        break;
                    case llama_kv_pager_mutation_kind::copy:
                        // A copy overwrites any cold destination page at a
                        // logical page populated by the source.
                        invalidate = id.sequence_id == mutation.destination_sequence_id &&
                            std::any_of(next.begin(), next.end(), [&](const auto & page) {
                                return page.present &&
                                    page.record.id.sequence_id == mutation.destination_sequence_id &&
                                    page.record.id.logical_page == id.logical_page;
                            });
                        break;
                    default:
                        invalidate = host_selected(id, mutation.sequence_id);
                        // Only a resident page has editable row validity. A
                        // partial cut or shift of an immutable cold page would
                        // discard rows still owned by the sequence.
                        if (invalidate && (id.position_begin < begin || id.position_end > end ||
                                mutation.kind == llama_kv_pager_mutation_kind::shift) &&
                                std::none_of(old_pages.begin(), old_pages.end(),
                                    [&](const auto & old) { return old.id == id; })) {
                            residency_.rollback(tx);
                            return llama_kv_pager_write_status::invalid_position;
                        }
                        break;
                }
                if (invalidate) invalidations.push_back(id);
            }
        }
        // Retain records for pages unaffected by this mutation. In particular, the
        // current partial page may remain pinned while another sequence/page is
        // removed or copied. Only changed or removed records are erased.
        for (const auto & page : old_pages) {
            const bool retained = std::any_of(next.begin(), next.end(), [&](const auto & candidate) {
                return candidate.present && candidate.record.id == page.id;
            });
            if (!retained && std::find(invalidations.begin(), invalidations.end(), page.id) == invalidations.end()) {
                invalidations.push_back(page.id);
            }
            const bool query_frontier_removed = std::any_of(
                query_frontier_pin_releases.begin(), query_frontier_pin_releases.end(),
                [&](const auto & id) {
                    return id.session_generation == page.id.session_generation &&
                        id.sequence_id == page.id.sequence_id &&
                        id.sequence_generation == page.id.sequence_generation &&
                        id.logical_page == page.id.logical_page &&
                        id.page_generation == page.id.page_generation;
                });
            if (!retained && query_frontier_removed) {
                auto released_frontier = page;
                released_frontier.pin_count = 0;
                if (residency_.update(tx, released_frontier) !=
                        llama_kv_residency_status::ok) {
                    residency_.rollback(tx);
                    return llama_kv_pager_write_status::transaction;
                }
            }
            const auto erase_status = !retained
                ? residency_.erase(tx, page.id) : llama_kv_residency_status::ok;
            if (erase_status != llama_kv_residency_status::ok) {
                residency_.rollback(tx);
                return llama_kv_pager_write_status::transaction;
            }
        }
        for (const auto & page : next) {
            if (!page.present) continue;
            const bool existed = std::any_of(old_pages.begin(), old_pages.end(), [&](const auto & old) {
                return old.id == page.record.id;
            });
            const auto result = existed
                ? residency_.update(tx, page.record)
                : residency_.replace(tx, page.record);
            if (result != llama_kv_residency_status::ok) {
                residency_.rollback(tx);
                return llama_kv_pager_write_status::transaction;
            }
        }
        // The table shares immutable snapshots. Build the new epoch privately
        // so a failed summary update leaves the live table and backing intact.
        auto next_residency = residency_;
        if (next_residency.publish(tx) != llama_kv_residency_status::ok) {
            residency_.rollback(tx);
            return llama_kv_pager_write_status::transaction;
        }
        if (!invalidate_routing_summaries(invalidations, next_residency.snapshot())) {
            return llama_kv_pager_write_status::transaction;
        }
        residency_ = std::move(next_residency);
        pages_ = std::move(next);
        slot_pages_ = std::move(next_slots);
        current_page_index_ = next_current;
        snapshot_.mutable_page_table_epoch = residency_.snapshot().epoch();
        for (auto & state_entry : turn_states_) {
            state_entry.second.mutable_page_table_epoch = snapshot_.mutable_page_table_epoch;
        }
        for (const auto & id : invalidations) {
            forget_logical_page(id);
            if (host_) (void) host_->invalidate(id);
        }
        for (const auto & page : pages_) {
            if (page.present) remember_logical_page(page.record);
        }
        rebuild_maintenance_queue();
        mutation_generation_ = next_generation + 1;
        return llama_kv_pager_write_status::ok;
    } catch (...) {
        return llama_kv_pager_write_status::overflow;
    }
}
