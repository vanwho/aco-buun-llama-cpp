#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-kv-pager-config.h"
#include "llama-kv-pager.h"
#include "llama-kv-attention-telemetry.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <string>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_memory_recurrent;

class llama_io_read_i;
class llama_io_write_i;

// Bounded snapshot used by the experimental server diagnostics. It contains
// only logical IDs for the submitted selected view; prompts, full page
// identities, attention matrices, and backend handles remain private. A
// disabled context reports enabled=false and leaves the remaining fields at
// their zero values.
struct llama_kv_pager_metrics_snapshot {
    bool enabled = false;
    llama_kv_pager_mode mode = llama_kv_pager_mode::off;
    // All values below are from one point-in-time snapshot. The timestamp is
    // monotonic; epochs identify boundaries across which counter deltas must
    // not be combined.
    uint64_t snapshot_monotonic_us = 0;
    uint64_t request_generation = 0;
    uint64_t slot_generation = 0;
    uint64_t config_generation = 0;
    uint64_t reset_epoch = 0;
    ggml_type target_type_k = GGML_TYPE_COUNT;
    ggml_type target_type_v = GGML_TYPE_COUNT;
    std::string target_backend = "not_configured";
    llama_kv_attention_execution_route route = llama_kv_attention_execution_route::dense;
    const char * route_override = "auto";
    uint64_t table_epoch = 0;
    uint64_t representation_epoch = 0;
    uint64_t shape_epoch = 0;
    uint64_t context_tokens = 0;
    uint64_t page_tokens = 0;
    uint64_t logical_pages = 0;
    std::vector<llama_kv_page_record> page_inventory;
    std::vector<uint64_t> page_summary_content_versions;
    uint64_t physical_page_capacity = 0;
    uint64_t physical_pool_capacity_bytes = 0;
    uint64_t resident_pages = 0;
    uint64_t target_resident_bytes = 0;
    uint64_t target_valid_rows = 0;
    uint64_t target_valid_bytes = 0;
    uint64_t host_pages = 0;
    uint64_t host_valid_rows = 0;
    uint64_t host_valid_bytes = 0;
    uint64_t page_bytes = 0;
    uint64_t page_charge_bytes = 0;
    uint64_t target_bytes = 0;
    uint64_t target_allocated_bytes = 0;
    uint64_t live_allocation_peak_bytes = 0;
    uint64_t host_pageable_bytes = 0;
    uint64_t host_metadata_bytes = 0;
    uint64_t host_pinned_bytes = 0;
    uint64_t usable_device_bytes = 0;
    uint64_t charged_bytes = 0;
    uint64_t reserved_bytes = 0;
    uint64_t headroom_bytes = 0;
    uint64_t weights_bytes = 0;
    uint64_t fixed_context_bytes = 0;
    uint64_t recurrent_state_bytes = 0;
    uint64_t mtp_compute_bytes = 0;
    uint64_t graph_bytes = 0;
    uint64_t device_total_bytes = 0;
    uint64_t device_used_bytes = 0;
    uint64_t device_free_bytes = 0;
    uint64_t turbo4_scratch_bytes = 0;
    uint64_t routing_table_bytes = 0;
    uint64_t staging_bytes = 0;
    uint64_t external_bytes = 0;
    uint64_t mtp_rows = 0;
    uint64_t mtp_bytes = 0;
    uint64_t packed_workspace_bytes = 0;
    uint64_t packed_dequant_bytes = 0;
    uint64_t catalogue_bytes = 0;
    uint64_t attention_pages = 0;
    uint64_t attention_tokens = 0;
    uint64_t transfer_destination_pages = 0;
    uint64_t requested_context_tokens = 0;
    uint64_t resolved_context_tokens = 0;
    uint64_t accepted_target_tokens = 0;
    bool admission_accepted = false;
    const char * admission_refusal = "not_configured";
    ggml_type mtp_type_k = GGML_TYPE_COUNT;
    ggml_type mtp_type_v = GGML_TYPE_COUNT;
    uint64_t host_budget_bytes = 0;
    uint64_t vram_budget_bytes = 0;
    uint64_t router_top_k = 0;
    uint64_t router_refresh_tokens = 0;
    uint64_t pin_recent_tokens = 0;
    uint64_t prefetch_depth = 0;
    uint32_t test_forced_logical_page = UINT32_MAX;
    uint32_t test_forced_physical_slot = UINT32_MAX;
    uint64_t test_forced_page_generation = 0;
    uint64_t test_forced_content_version = 0;
    uint64_t test_forced_host_checksum = 0;
    uint64_t test_forced_device_checksum = 0;
    bool router_explore = false;
    const char * mtp_backend = "not_present";
    llama_kv_residency_transfer_counters transfers;
    llama_kv_residency_transfer_counters h2d_transfers;
    llama_kv_residency_transfer_counters d2h_transfers;
    uint64_t promotion_pages = 0;
    uint64_t eviction_pages = 0;
    uint64_t query_refresh_count = 0;
    uint64_t seal_calls = 0;
    uint64_t diagnostic_seal_us = 0;
    uint64_t diagnostic_seal_boundary_us = 0;
    uint64_t diagnostic_policy_us = 0;
    uint64_t diagnostic_host_enqueue_us = 0;
    uint64_t diagnostic_host_completion_us = 0;
    uint64_t diagnostic_queue_wait_us = 0;
    uint64_t diagnostic_queue_waits = 0;
    uint64_t seal_pages_scanned = 0;
    uint64_t seal_pages_changed = 0;
    uint64_t summary_build_calls = 0;
    uint64_t summary_build_bytes = 0;
    uint64_t summary_read_calls = 0;
    uint64_t summary_read_bytes = 0;
    llama_kv_pager_natural_proof natural_proof;
    llama_kv_pager_selector_trace selector_trace;
    std::array<llama_kv_pager_selector_trace,
        LLAMA_KV_PAGER_SELECTOR_TRACE_HISTORY_CAPACITY> selector_trace_history{};
    uint32_t selector_trace_history_count = 0;
    uint32_t selector_trace_history_next = 0;
    uint64_t host_seal_d2h_calls = 0;
    uint64_t host_seal_d2h_bytes = 0;
    uint64_t host_seal_d2h_async_completions = 0;
    uint64_t host_seal_queued = 0;
    uint64_t host_inflight_pages = 0;
    uint64_t inventory_copy_count = 0;
    uint64_t store_copy_count = 0;
    llama_kv_attention_telemetry_counters attention;
    llama_kv_attention_telemetry_accounting attention_accounting;
    llama_kv_attention_execution_metrics execution;
    llama_kv_pager_rejection_histogram rejection_histogram;
};

// Authenticated immutable sequence-file bytes. The pathname is consumed only
// during prepare; inspection and application use this retained snapshot.
class llama_state_seq_file_snapshot {
public:
    llama_state_seq_file_snapshot() = default;
    llama_state_seq_file_snapshot(const llama_state_seq_file_snapshot &) = delete;
    llama_state_seq_file_snapshot & operator=(const llama_state_seq_file_snapshot &) = delete;
    llama_state_seq_file_snapshot(llama_state_seq_file_snapshot &&) noexcept = default;
    llama_state_seq_file_snapshot & operator=(llama_state_seq_file_snapshot &&) noexcept = default;

    bool copy_packed_token_bytes(std::vector<uint8_t> & output) const noexcept;
    size_t packed_token_size() const noexcept;
    uint32_t token_count() const noexcept;
    bool valid() const noexcept;

private:
    friend struct llama_context;
    friend bool llama_state_seq_file_snapshot_prepare(
            const char *, llama_state_seq_file_snapshot &) noexcept;

    void clear() noexcept;

    uint64_t total_size_ = 0;
    uint32_t token_count_ = 0;
    std::vector<uint8_t> payload_;
};

bool llama_state_seq_file_snapshot_prepare(
        const char * filepath,
        llama_state_seq_file_snapshot & output) noexcept;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;
struct llama_memory_recurrent;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

// DFlash: hidden state buffer for captured layer activations
struct dflash_layer_hidden_buf {
    std::vector<float> data;
    int64_t n_embd = 0;
    int64_t n_tokens = 0;
};

// DFlash: tape recording data for one recurrent layer
struct dflash_tape_layer {
    std::vector<float> k;          // [S_k * H_k * n_tokens] after l2_norm
    std::vector<float> v;          // [S_v * H_v * n_tokens]
    std::vector<float> gate;       // [H_v * n_tokens] pre-exp
    std::vector<float> beta;       // [H_v * n_tokens] pre-sigmoid
    std::vector<float> qkv_mixed;  // [conv_channels * n_tokens * n_seqs] for conv state rebuild
    int64_t S_k = 0, H_k = 0, S_v = 0, H_v = 0;
    int64_t conv_channels = 0;
    int n_tokens = 0;
    // per-seq metadata for multi-seq verify QKV scatter
    int n_seqs = 1;
    llama_seq_id seq_ids[LLAMA_DFLASH_MAX_SLOTS] = {};
};

// GPU-resident tape: persistent tensors that the graph writes into directly (no eval callback sync)
struct dflash_tape_gpu_layer {
    ggml_tensor * k    = nullptr;  // [S_k, H_k, max_tokens]
    ggml_tensor * v    = nullptr;  // [S_v, H_v, max_tokens]
    ggml_tensor * gate = nullptr;  // [1, H_v, max_tokens]
    ggml_tensor * beta = nullptr;  // [1, H_v, max_tokens]
    ggml_tensor * qkv  = nullptr;  // [conv_channels, max_tokens] (conv rebuild staging; null = eval-callback capture)
};

struct dflash_tape_gpu {
    std::vector<dflash_tape_gpu_layer> layers;  // one per recurrent layer
    std::vector<int32_t> layer_ids;             // model layer indices → tape index mapping
    ggml_backend_buffer_t buf = nullptr;
    ggml_context * ctx = nullptr;               // owns the tensor descriptors
    int max_tokens = 0;                         // allocated capacity
    int n_tokens = 0;                           // actual tokens recorded this pass

    // qkv is graph-staged per sequence for this tape. In a multi-sequence
    // ubatch, every participating tape receives its own [channels, tokens] slice.
    bool qkv_staged() const {
        return !layers.empty() && layers[0].qkv != nullptr;
    }

    ~dflash_tape_gpu() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

enum dflash_tape_type {
    DFLASH_TAPE_K    = 0,
    DFLASH_TAPE_V    = 1,
    DFLASH_TAPE_GATE = 2,
    DFLASH_TAPE_BETA = 3,
    DFLASH_TAPE_QKV  = 4,
};

// DDTree: tree attention mask for verification
struct llama_tree_mask {
    bool active = false;
    int n_tree_tokens = 0;         // number of tree tokens (root + nodes)
    std::vector<uint8_t> visibility;  // [n² row-major] true = can attend
};

// DFlash: eval callback data for hidden state capture + tape recording
struct dflash_capture_data {
    // hidden state capture (for drafter conditioning)
    std::vector<int32_t> layer_ids;           // layer indices to capture
    std::vector<std::string> tensor_names;    // pre-formatted "l_out-{id}" names
    std::unordered_map<std::string, size_t> hidden_name_idx; // name → index for O(1) lookup
    // pointer to context's layer_hiddens (outer: per-slot, inner: per-captured-layer)
    std::vector<std::vector<dflash_layer_hidden_buf>> * hiddens;

    // tape recording (for DeltaNet state rollback)
    bool tape_enabled = false;
    // Test-only one-shot fault used to prove exact GPU replay fails closed
    // without consuming the old scratch buffer or running the CPU recurrence.
    bool replay_force_alloc_failure_once = false;
    std::vector<int32_t> recurrent_layer_ids;       // model layer indices that are DeltaNet
    std::unordered_map<std::string, std::pair<int, int>> tape_name_map;  // name → (layer_idx, type)
    std::vector<dflash_tape_layer> tape_layers;     // one per recurrent layer (CPU fallback)
    // GPU-resident tape: graph writes directly to these tensors (no eval callback sync).
    // One entry per slot for multi-slot DFlash (see --dflash-max-slots). For single-slot
    // (default), `tapes` has size 1 and `active_tape_idx` is always 0 — behavior is
    // byte-identical to the pre-multi-slot singleton.
    std::vector<std::unique_ptr<dflash_tape_gpu>> tapes;
    int active_tape_idx = 0;
    // set when the meta-path shard-consistency check rejected the tape (unusual
    // --tensor-split ratios) — capability then reports false instead of re-probing
    bool tape_meta_failed = false;

    // Active ubatch for the in-flight process_ubatch() call. The eval callback
    // reads ubatch->n_seqs_unq / ubatch->seq_id to route hidden-state captures
    // to layer_hiddens[seq] (per-token scatter under multi-seq ubatches).
    // ggml's scheduler serializes callbacks within a graph compute, so this
    // pointer is safe to read without synchronization.
    const llama_ubatch * ubatch = nullptr;

    // Reused scratch for the multi-seq scatter path (avoid per-ubatch alloc).
    std::vector<float> scatter_buf;

    // GPU capture staging: per-captured-layer [n_embd, stage_max_tokens] tensors the
    // graph copies l_out into directly (single-seq whole-batch decodes). While a staged
    // ubatch is in flight the eval callback skips l_out entirely — no graph chop, no
    // device→host gather. stage_n_tokens reports how many tokens the last staged
    // decode captured (0 = staging did not cover the last decode; read the host
    // buffers instead).
    std::vector<ggml_tensor *> stage_tensors;
    ggml_context * stage_ctx = nullptr;
    ggml_backend_buffer_t stage_buf = nullptr;
    int stage_max_tokens = 0;
    bool stage_enabled = false;  // consumer opted in (a D2D route out of staging exists)
    bool stage_active = false;
    int stage_n_tokens = 0;

    // Per-sequence tokens captured by the fixed GPU tape in the last covered
    // ubatch. This includes single-device CUDA, where QKV arrives through the
    // eval callback. Consumers that specifically require device-staged QKV must
    // additionally test dflash_tape_gpu::qkv_staged().
    int tape_stage_n_tokens = 0;
    dflash_tape_gpu * active_tape() const {
        return (active_tape_idx >= 0 && active_tape_idx < (int) tapes.size())
                   ? tapes[active_tape_idx].get()
                   : nullptr;
    }

    // true iff a staged decode fully covers every eval-callback ask (hiddens graph-staged,
    // GPU tape k/v/g/b graph-copied, qkv graph-staged) — the callback can go dormant for
    // this decode. Must mirror the ask-paths in dflash_eval_callback.
    bool eval_callback_dormant() const {
        if (!stage_active) {
            return false;
        }
        if (!tape_enabled) {
            return true;
        }
        dflash_tape_gpu * tg = active_tape();
        return tg && tg->qkv_staged();
    }

    std::vector<dflash_layer_hidden_buf> * slot_hiddens(int slot) const {
        if (!hiddens || slot < 0 || slot >= (int) hiddens->size()) {
            return nullptr;
        }
        return &(*hiddens)[slot];
    }

    std::vector<dflash_layer_hidden_buf> * active_slot_hiddens() const {
        return slot_hiddens(active_tape_idx);
    }

    // persistent GPU buffer for tape replay (avoids per-call alloc/free)
    ggml_backend_buffer_t replay_buf = nullptr;
    size_t replay_buf_size = 0;

    // Preallocated zeros buffer for Q input (avoids per-call allocation and clearing).
    std::vector<float> replay_zeros;

    // async tape replay state (GDN launched, waiting for sync before conv rebuild)
    bool replay_pending = false;
    ggml_backend_t replay_gpu_backend = nullptr;  // meta backend under --split-mode tensor (sync fans out)
    ggml_context * replay_graph_ctx = nullptr;

    // per-device replay resources for the meta (tensor-split) path: graph contexts are
    // per-rollback (freed in tape_replay_sync); the intermediate buffers are persistent
    // grow-only scratch per simple device (same scheme as replay_buf above)
    std::vector<ggml_context *> replay_meta_ctxs;
    std::vector<ggml_backend_buffer_t> replay_meta_bufs;
    std::vector<size_t> replay_meta_buf_sizes;
    int replay_n_accepted = 0;
    int replay_tape_n_tokens = 0; // immutable staged-QKV length for the pending replay
    int32_t replay_cell_idx = -1;
    llama_seq_id replay_seq_id = 0;
    llama_memory_recurrent * replay_mem_recurrent = nullptr;

    ~dflash_capture_data() {
        if (replay_graph_ctx) {
            ggml_free(replay_graph_ctx);
        }
        for (auto * ctx : replay_meta_ctxs) {
            ggml_free(ctx);
        }
        for (auto * buf : replay_meta_bufs) {
            ggml_backend_buffer_free(buf);
        }
        if (replay_buf) {
            ggml_backend_buffer_free(replay_buf);
        }
        if (stage_buf) {
            ggml_backend_buffer_free(stage_buf);
        }
        if (stage_ctx) {
            ggml_free(stage_ctx);
        }
    }
};

struct llama_context_graph_thread_config_cache {
    bool initialized = false;
    int n_threads = 0;
    ggml_threadpool_t threadpool = nullptr;

    bool needs_update(int threads, ggml_threadpool_t pool) const noexcept {
        return !initialized || n_threads != threads || threadpool != pool;
    }
    void record(int threads, ggml_threadpool_t pool) noexcept {
        initialized = true;
        n_threads = threads;
        threadpool = pool;
    }
};

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // Configuration is copied at the construction boundary; no pager resource
    // is allocated until a later live-storage task consumes this owner.
    llama_kv_pager_config kv_pager;
    // Admission-time geometry is retained until init_kv_pager() reconciles it
    // with the allocated cache and graph buffers.
    llama_kv_pager_snapshot kv_pager_plan_;
    bool kv_pager_plan_valid_ = false;

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;
    const llama_kv_attention_telemetry * get_kv_attention_telemetry() const noexcept {
        return kv_attention_telemetry.get();
    }
    // `native_mtp_context` is the separately allocated native draft context,
    // when one is live. The target owns the pager, while the draft owns its MTP
    // allocation and is the authoritative source for its placement and size.
    llama_kv_pager_metrics_snapshot get_kv_pager_metrics(
            const llama_context * native_mtp_context = nullptr,
            uint64_t request_generation = 0,
            uint64_t slot_generation = 0,
            uint64_t config_generation = 0) const noexcept;
    void begin_kv_pager_proof_request() noexcept;
    llama_memory_failure_reason get_last_memory_failure_reason() const noexcept {
        return last_memory_failure_reason_;
    }

    // Internal selected-attention boundary.  Policy supplies immutable
    // metadata; graph construction then carries its epochs and page fence.
    void set_kv_attention_mode(llama_kv_attention_execution_mode mode) noexcept;
    void set_kv_attention_native_mtp(bool enabled) noexcept {
        kv_attention_execution.set_native_mtp_enabled(enabled);
    }
    // The server marks the target batch while native MTP is verifying a
    // proposal. This keeps MTP verification route counts separate from
    // ordinary multi-token prefill without changing the public C API.
    void set_kv_attention_mtp_verification(bool enabled) noexcept {
        kv_attention_mtp_verification_ = enabled;
    }
    // Commit-side notification used by the pager cadence.  Speculative
    // verification calls this only after its rollback owner has committed the
    // accepted frontier; ordinary decode calls it after a successful decode.
    void note_kv_pager_accepted_tokens(uint32_t count) noexcept {
        if (memory && count != 0) {
            memory->note_kv_pager_accepted_tokens(count);
        }
    }
    bool set_kv_pager_request_retention(int32_t sequence_id, int64_t instruction_end,
            const std::vector<std::pair<int64_t, int64_t>> & recent, int64_t query_start, int64_t query_end, int64_t planned_end = -1) {
        return kv_pager.mode != llama_kv_pager_mode::selective || !memory ||
            memory->set_kv_pager_request_retention(sequence_id, instruction_end, recent, query_start, query_end, planned_end);
    }
    void begin_kv_pager_turn(int32_t sequence_id, uint64_t turn_id,
            int64_t query_start, int64_t query_end, int64_t planned_end = -1) noexcept {
        if (memory) memory->begin_kv_pager_turn(
                sequence_id, turn_id, query_start, query_end,
                kv_pager.mode == llama_kv_pager_mode::selective ? planned_end : -1,
                cparams.kv_attention_tokens, kv_pager.mode == llama_kv_pager_mode::selective);
    }
    bool freeze_kv_pager_history(int32_t sequence_id, uint64_t turn_id,
            uint64_t * frozen_history_generation) noexcept {
        return !memory || memory->freeze_kv_pager_history(
                sequence_id, turn_id, frozen_history_generation);
    }
    bool commit_kv_pager_query(int32_t sequence_id, uint64_t turn_id,
            bool * changed, uint64_t * frozen_history_generation) noexcept {
        return !memory || memory->commit_kv_pager_query(
                sequence_id, turn_id, changed, frozen_history_generation);
    }
    bool set_kv_pager_history_for_test(int32_t sequence_id,
            int64_t query_start,
            const std::vector<llama_kv_pager_selected_history> & history) {
        return memory && memory->set_kv_pager_history_for_test(
                sequence_id, query_start, history);
    }
    bool get_kv_pager_history_for_test(int32_t sequence_id,
            std::vector<llama_kv_pager_selected_history> & history) const {
        return memory && memory->get_kv_pager_history_for_test(sequence_id, history);
    }
    bool get_kv_pager_router_execution_for_test(uint32_t & stage,
            uint32_t & resident_rerank_graphs, uint32_t & cold_reader_graphs,
            uint32_t & reader_events, uint32_t & mass_graphs,
            uint32_t & output_records) const {
        return memory && memory->get_kv_pager_router_execution_for_test(stage,
                resident_rerank_graphs, cold_reader_graphs, reader_events,
                mass_graphs, output_records);
    }
    llama_kv_pager * get_kv_pager_owner_for_test() const noexcept {
        return kv_pager_owner.get();
    }
    void request_graph_reserve_for_test() {
        sched_need_reserve = true;
        sched_reserve();
    }
    int32_t get_kv_pager_turn_phase_for_test(int32_t sequence_id) const {
        return memory ? memory->get_kv_pager_turn_phase_for_test(sequence_id) : -1;
    }
    bool kv_pager_history_matches(int32_t sequence_id, uint64_t turn_id,
            uint64_t frozen_history_generation) const noexcept {
        return !memory || memory->kv_pager_history_matches(
                sequence_id, turn_id, frozen_history_generation);
    }
    void end_kv_pager_turn(int32_t sequence_id, uint64_t turn_id) noexcept {
        if (memory) memory->end_kv_pager_turn(sequence_id, turn_id);
    }
    llama_kv_attention_execution_decision prepare_kv_attention(
            const llama_kv_attention_operator_metadata & metadata,
            llama_kv_attention_execution_phase phase,
            uint64_t representation_epoch,
            uint64_t shape_epoch,
            bool direct_capable,
            const llama_kv_attention_scratch_request & scratch,
            const std::string & direct_reason = {},
            bool dense_capable = false,
            bool packed_capable = false);
    std::string mtp_attention_visibility_snapshot_json() const;
    void complete_kv_attention_graph() noexcept;

    ggml_backend_sched_t get_sched() const;
    ggml_backend_t backend_for_device(
        ggml_backend_dev_t device) const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);
    bool    copy_raw_logits_ith(int32_t i, float * dst);
    void    set_preserve_raw_logits(bool enabled) { preserve_raw_logits = enabled; }

    int32_t * get_logits_argmax();
    const int32_t * get_logits_argmax_ith(int32_t i); // the row's K candidate ids
    int32_t   get_logits_argmax_n();
    int32_t   get_logits_argmax_k();
    float   * get_logits_argmax_probs();
    bool      get_logits_argmax_gpu();

    bool get_dflash_proposal(
            const int32_t ** candidate_ids,
            const float   ** q_rows,
            int32_t * top_k,
            int32_t * n_steps,
            int32_t * n_blocks);
    void set_dflash_proposal_uniforms(
            llama_seq_id seq_id,
            const float * values,
            int32_t n);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);
    bool materialize_embeddings_nextn_host_row(int32_t row);

    // Arrange for the next MTP decode to source hidden rows from another
    // context's device output. The request is consumed by one decode and
    // falls back to the ordinary batch input when tensors are incompatible.
    bool set_embeddings_nextn_device(
            llama_context * source, int32_t source_offset, int32_t destination_offset,
            int32_t n_rows, const llama_pos * expected_positions,
            const llama_seq_id * expected_sequences);
    bool mark_embeddings_nextn_device_consumed(llama_context * consumer);
    void get_embeddings_nextn_transfer_bytes(uint64_t * d2h, uint64_t * h2d) const;
    uint64_t get_embeddings_nextn_device_generation() const;

    float * get_embeddings_layer_inp(uint32_t lid);

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_nextn_layer_offset(int32_t offset);
    bool set_mtp_draft_chain(bool enable);
    void set_mtp_draft_chain_prob(bool need_prob);
    void mtp_draft_chain_seed(llama_token token, const float * h);
    void mtp_draft_chain_record(int32_t i);
    const llama_token * mtp_draft_chain_tokens(const float ** probs);
    void set_causal_attn(bool value);
    void set_warmup(bool value);

    bool set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp, const llama_batch_ext * extended = nullptr);
    int decode(const llama_batch & batch_inp, const llama_batch_ext * extended = nullptr);

    // Internal server seam. 0: ordinary path; 1: history frozen before Q;
    // -1: publication failed (must fail the request, not use mixed history).
    int route_kv_pager_query_early(llama_seq_id seq, uint64_t turn,
            const llama_token * tokens, int32_t count, llama_pos begin,
            size_t * state_bytes = nullptr);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    // dst == nullptr only sizes the blob
    size_t state_seq_get_data_range(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_pos p0, llama_pos p1);
    size_t state_seq_append_data   (llama_seq_id seq_id, const uint8_t * src, size_t size, llama_pos p0, llama_pos p1, llama_pos p_limit);

    // Internal bounded serializer used by exact companion capture. Unlike the
    // contiguous C API this preserves writer-owned cancellation quanta and
    // does not materialize a second complete sequence-state buffer.
    size_t state_seq_write_data_stream(
        llama_io_write_i & io,
        llama_seq_id seq_id,
        llama_state_seq_flags flags);
    // Internal streaming counterpart used by immutable VBR companion chains.
    // The reader supplies the canonical sequence header and bounded tensor
    // chunks, avoiding a second full host image during restore.
    size_t state_seq_read_data_stream(
        llama_io_read_i & io,
        llama_seq_id seq_id,
        llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_apply_file_snapshot(
          llama_seq_id   seq_id,
            const llama_state_seq_file_snapshot & snapshot,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    int64_t perf_get_graph_builds() const { return n_graph_builds; }
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;
    llama_live_memory_breakdown live_memory_breakdown() const;
    void vbr_import_accounting_observed() noexcept;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);
    void publish_kv_attention_telemetry() noexcept;

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    // Choose a synthetic reserve shape that both the configured context and the
    // current physical memory context can represent. Returns zero when unavailable.
    uint32_t effective_reserve_n_seqs(const llama_memory_context_i * mctx) const;
    int graph_slot(const llama_ubatch & ubatch) const;
    llm_graph_result * get_gf_res_prev(int slot);
    void invalidate_graph_results();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // Test-only finite-value localization for a single dense control graph.
    // The callback is installed only when LLAMA_DENSE_TENSOR_DIAGNOSTIC is set.
    static bool dense_tensor_diagnostic_callback(ggml_tensor * t, bool ask, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);
    void init_kv_pager();
    void plan_kv_pager();
    void validate_kv_pager_capability(ggml_type type_k, ggml_type type_v) const;
    uint32_t prefill_ubatch_size(uint32_t requested) const noexcept;
    llama_kv_attention_execution_decision prepare_kv_attention_graph(
            const llama_ubatch & ubatch,
            llama_memory_context_i * mctx,
            llm_graph_type gtype);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    ggml_type pager_target_type_k_ = GGML_TYPE_COUNT;
    ggml_type pager_target_type_v_ = GGML_TYPE_COUNT;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;
    llama_adapter_loras_ordered_ptr loras_ordered;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    std::unique_ptr<llama_kv_pager> kv_pager_owner;
    llama_kv_attention_execution kv_attention_execution;
    // Fresh selected prefill may leave several independent page writes in
    // flight, but never more pages than the admitted physical window. This
    // only relaxes intermediate page-wave fences; API-batch, capacity, and
    // unknown-layout fences remain mandatory.
    bool kv_pager_prefill_fence_coalescing_ = false;
    bool kv_pager_prefill_fence_cached_ = false;
    int32_t kv_pager_prefill_fence_sequence_ = -1;
    llama_pos kv_pager_prefill_fence_last_position_ = -1;
    uint64_t kv_pager_prefill_fence_last_page_ = UINT64_MAX;
    uint32_t kv_pager_prefill_fence_pages_ = 0;
    struct kv_attention_proof_graph {
        uint64_t table_epoch = 0;
        bool mtp_verify = false;
        std::vector<uint32_t> selected_page_ids;
    };
    std::vector<kv_attention_proof_graph> kv_attention_proof_graphs_;
    llama_memory_failure_reason last_memory_failure_reason_ =
            llama_memory_failure_reason::none;
    bool kv_attention_mtp_verification_ = false;
    std::unique_ptr<llama_kv_attention_telemetry> kv_attention_telemetry;
    // Reused bounded host workspaces for the selected attention admission
    // path. They retain capacity across steady-hot decode submissions and are
    // never sized from the logical context length.
    std::vector<uint32_t> kv_attention_selected_pages_scratch_;
    std::vector<uint32_t> kv_attention_query_pages_scratch_;
    std::vector<llama_pos> kv_attention_query_positions_scratch_;
    std::vector<int32_t> kv_attention_rows_scratch_;
    // Keep the first page of the active prompt available to decode graphs.
    // The prefill query position identifies it once; subsequent decode
    // batches must not replace it with only the newest frontier page.
    uint32_t kv_attention_request_page_ = UINT32_MAX;
    uint32_t kv_attention_request_following_page_ = UINT32_MAX;
    bool kv_attention_prefill_active_ = false;
    uint64_t kv_attention_dense_debug_layout_key_ = 0;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    // tracks whether scheduled async compute/transfers have already been synchronized
    bool is_synchronized = true;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;
    size_t sched_max_nodes = 0;
    // prompts of up to moe_cache_prompt_tokens on host EXL3 experts decode in
    // ubatches of moe_cache_prompt_ubatch (0 = no split)
    uint32_t moe_cache_prompt_ubatch = 0;
    uint32_t moe_cache_prompt_tokens = 0;

    bool sched_need_reserve = true;
    bool sched_need_sampler_reserve = false;
    // Largest DFlash cross-attention bucket covered by the current scheduler
    // allocation. Smaller graph shapes can reuse that allocation without
    // rebuilding the scheduler and replacing its host staging buffer.
    int64_t dflash_cross_reserved_bucket = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;
    // One per-context owner for pager D2H/H2D and selector readback. It is
    // deliberately outside the scheduler backend list so the pager worker
    // cannot share a compute stream/allocator owner with graph execution.
    ggml_backend_ptr pager_transfer_backend;
    // Probe reranking has its own stream/event owner and never shares the
    // host-capture transfer backend.
    ggml_backend_ptr pager_ranking_backend;
    // Packed selected-attention destinations outlive graph rebuilds. This is
    // declared after the backends so its buffers are released before them.
    mutable llama_kv_attention_packed_cache kv_attention_packed_cache;

    // `memory` is declared before `backends`, so ordinary member destruction would tear the
    // compute backends down first. Shared-KV reverse registrations must detach earlier.
    struct vbr_shared_scratch_detach_guard {
        llama_memory_i * memory = nullptr;
        ~vbr_shared_scratch_detach_guard();
    } vbr_shared_scratch_detach_guard_;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;
    llama_context *   threadpool_owner = nullptr; // drafter: borrow the target's pools when none attached

    // Backend thread settings persist across graph submissions. Cache the
    // selected pair so repeated microbatches do not reconfigure unchanged
    // backends on the hot path.
    llama_context_graph_thread_config_cache graph_thread_config;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // One graph per sched graph slot (see graph_slot()), so alternating batch shapes each stay built
    // and allocated. gf_res_prev_alloc marks the slots whose graph the sched allocated.
    std::array<llm_graph_result_ptr, GGML_SCHED_MAX_GRAPH_SLOTS> gf_res_prev;
    std::array<bool, GGML_SCHED_MAX_GRAPH_SLOTS> gf_res_prev_alloc = {};
    llm_graph_result * gf_res_prev_active = nullptr;
    llm_graph_result_ptr gf_res_reserve;
    std::unique_ptr<llama_memory_recurrent> routing_prefix_memory;

    struct embeddings_nextn_device_request {
        llama_context * source = nullptr;
        int32_t source_offset = 0;
        int32_t destination_offset = 0;
        int32_t n_rows = 0;
        uint64_t source_generation = 0;
    } embeddings_nextn_device_request;

    // Stable per-decode owner for next-token hidden rows. Graph result tensors
    // are transient and only retain the final microbatch, so decode() copies
    // every microbatch into this bounded device allocation before its graph
    // slot can be reused.
    ggml_context_ptr        embeddings_nextn_device_ctx;
    ggml_backend_buffer_ptr embeddings_nextn_device_buf;
    ggml_tensor *           embeddings_nextn_device_tensor = nullptr;
    ggml_backend_t          embeddings_nextn_device_backend = nullptr;
    ggml_backend_event_t     embeddings_nextn_device_consumed_event = nullptr;
    bool                    embeddings_nextn_device_event_recorded = false;
    int32_t                 embeddings_nextn_device_capacity = 0;
    int32_t                 embeddings_nextn_device_valid_rows = 0;
    uint64_t                embeddings_nextn_device_generation = 0;
    std::vector<llama_pos>  embeddings_nextn_device_positions;
    std::vector<llama_seq_id> embeddings_nextn_device_sequences;
    int32_t                 embeddings_nextn_device_decode_token_offset = 0;
    std::vector<uint8_t>    embeddings_nextn_host_valid;
    std::vector<int32_t>   embeddings_nextn_host_source_rows;
    int32_t                 embeddings_nextn_output_rows = 0;
    uint64_t                embeddings_nextn_d2h_bytes = 0;
    uint64_t                embeddings_nextn_h2d_bytes = 0;

    // one-time Hadamard transform-coverage check on the first built graph
    bool hadamard_verified = false;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once    = false;
    bool warned_logits_all     = false;
    // co-tenancy: this context's device bus ids (presence-marker beat targets)
    std::vector<std::string> vram_marker_busids_;
    bool vram_ledger_tree_owned_ = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
    mutable int64_t n_graph_builds = 0; // monotonic lifetime count of host compute graph builds

    // EXP: LLAMA_DECODE_TRACE=N logs this context's host time per decode phase,
    // averaged over N single-ubatch decodes (see decode())
    enum { DTR_GAP, DTR_SYNC, DTR_PREP, DTR_MEM, DTR_INIT, DTR_APPLY, DTR_REUSE, DTR_BUILD,
           DTR_INPUT, DTR_PREFETCH, DTR_COMPUTE, DTR_OUT, DTR_TAIL,
           DTR_ROWS, DTR_COLD, DTR_SEEN, // LLAMA_PREFETCH_STATS row counts, not times
           DTR_COUNT };
    int     dtr_every = 0;
    int     dtr_n     = 0;
    int     dtr_ubatches = 0;
    int     dtr_builds   = 0;
    int64_t dtr_tokens   = 0;
    int64_t dtr_t = 0;
    int64_t dtr_cur[DTR_COUNT] = {};
    int64_t dtr_win[DTR_COUNT] = {};
    std::vector<std::pair<const char *, int64_t>> dtr_inputs_cur;
    std::vector<std::pair<const char *, int64_t>> dtr_inputs_win;
    void dtr_mark(int phase);
    void dtr_begin();
    void dtr_end(uint32_t n_tokens);

public:
    // --- fork: DFlash / tree speculative decoding ---

    float * get_layer_hidden(int layer_idx);
    int64_t get_layer_hidden_n_tokens(int layer_idx) const;
    int64_t get_layer_hidden_n_embd(int layer_idx) const;
    int32_t get_n_layer_hiddens() const;

    void set_dflash_capture(const int32_t * layer_ids, int32_t n_layers);
    void allocate_capture_stage_gpu();
    void set_capture_stage_enabled(bool enabled);
    // returns tokens staged by the last staged decode (0 = none) and the device
    // pointer of the layer's staging data (shard 0 under --split-mode tensor)
    int32_t dflash_capture_stage_get(int32_t layer_idx, const void ** data);
    void set_dflash_sample_temp(float temp);
    void set_dflash_topk(int k);
    void set_dflash_block_size(int n);
    void set_dflash_n_emit(int n);
    void set_dflash_argmax(bool enable);
    void set_dflash_target_argmax(int32_t k);
    void set_dflash_target_mmq_batch(int32_t n_tokens);
    void set_dflash_fused_inject(bool enable);

    // upstream drafter device-staged capture (this ctx = target): allocate the
    // interleaved [n_embd_enc, T] staging tensor and register the capture layers.
    // The stage lives on a GPU schedulable by both this context (writer) and the
    // drafter (reader) — a drafter pinned via --spec-draft-device cannot schedule
    // tensors on the target's other devices. Returns the stage tensor (opaque) or
    // nullptr when unsupported (CPU-only, tensor-parallel split, no GPU shared
    // with the drafter, or allocation failure). Idempotent.
    ggml_tensor * dflash_draft_stage_init(llama_context * ctx_dft, const int32_t * layer_ids, int32_t n_layers, int64_t n_embd_enc, int32_t n_carry_rows);
    // rows staged by the last decode (0 = host fallback was used)
    int32_t dflash_draft_stage_valid_n() const { return dflash_stage_valid_n; }

    // MTP device-resident hidden-state staging (target -> draft GPU D2D on long prefills)
    bool    mtp_h_stage_init(llama_context * ctx_dft);
    int32_t mtp_h_stage_valid_n() const { return mtp_h_stage_valid_rows; }
    bool    set_mtp_h_feed(llama_context * src_ctx, const llama_mtp_h_override * overrides, int32_t n_overrides);
    // staged injection (this ctx = drafter): bind the target's stage + set rows
    void set_dflash_inject_stage(ggml_tensor * stage);
    void set_dflash_inject_rows(const int32_t * rows, int32_t n);
    // single-graph fused cycle (this ctx = target): carry deferred inject rows out of
    // the stage so they survive the next target decode (D2D; the caller must fence
    // this ctx's capture decode first — process() syncs before its per-seq loop)
    ggml_tensor * dflash_draft_stage_carry_tensor() const { return dflash_stage_carry; }
    bool dflash_draft_stage_carry(int32_t src_row0, int32_t n_rows, int32_t dst_row0, llama_context * ctx_dft = nullptr);
    // (this ctx = drafter): arm/disarm the fused decode for the next graph build
    void set_dflash_oneg_inject(ggml_tensor * carry, int32_t n_inject);
    void set_dflash_n_slots(int n);
    void dspark_f_rnn_seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst);

    void dflash_reset_hidden_capture();
    void dflash_ensure_recurrent_setup();

    void set_tape_recording(bool enable);
    void allocate_tape_gpu(int max_tokens) { allocate_tape_gpu(1, max_tokens); }
    void allocate_tape_gpu(int n_slots, int max_tokens);
    bool tape_replay_meta(ggml_backend_t meta_backend, llama_memory_recurrent * mem_recurrent,
                          int32_t cell_idx, int n_accepted, llama_seq_id seq_id);
    void set_active_dflash_slot(int slot_idx);

    // first GPU/IGPU-typed backend, or nullptr (tensor-split's meta backend is neither)
    ggml_backend_t find_gpu_backend();
    ggml_backend_t find_meta_backend();

    bool tape_replay_available();

    bool tape_replay(llama_seq_id seq_id, int n_accepted);
    bool tape_replay_sync();
    void tape_replay_conv(llama_memory_recurrent * mem_recurrent, int32_t cell_idx, int n_accepted, llama_seq_id seq_id = 0);
    void tape_replay_cpu(llama_memory_recurrent * mem_recurrent, int32_t cell_idx, int n_accepted);

    bool dflash_rollback(llama_seq_id seq_id, llama_seq_id seq_backup, int n_past_before, int n_accepted);
    bool dflash_prepare_branch(llama_seq_id seq_id, llama_seq_id seq_backup, int depth);

    void set_cross_data(const float * data, int64_t n_embd, int64_t n_tokens);
    void set_cross_data_seq(llama_seq_id seq_id, const float * data, int64_t n_embd, int64_t n_tokens);
    void * init_cross_ring_gpu(int n_layers, int n_embd, int ring_size);

    using set_tensor_d2d_fn_t = void (*)(void *, const void *, size_t, size_t);
    void set_cross_data_gpu(llama_seq_id seq_id, const void * d_staging, int cross_len,
                            int n_layers, int n_embd, set_tensor_d2d_fn_t fn_d2d);

    // --- projected cross-KV cache for the DFlash drafter (this ctx = drafter) ---
    // init returns an opaque handle or nullptr when unsupported (non-dflash-draft
    // arch, no CUDA procs, weights not device-resident). project runs the aux
    // fc+wk/wv projection graph over the n_new ring tokens ending at end_slot
    // (exclusive) and scatters the results into the cache. set_cross flips the
    // drafter graph into cache-consumer mode for the next decode.
    void * crosskv_init(void * ring_handle, int ring_size);
    bool   crosskv_project(void * handle, void * ring_handle, int end_slot, int n_new);
    void   crosskv_set_cross(void * handle, llama_seq_id seq_id, int end_slot, int n_real);

    void set_tree_mask(const uint8_t * visibility, int n_tree_tokens);
    void clear_tree_mask();
    void set_tree_parent_ids(const int32_t * parents, int n_tokens);
    void clear_tree_parent_ids();
    void allocate_tree_buffers(int max_tree_tokens);
    void tree_rollback(int commit_n, const int32_t * parents);
    void set_tree_seq0_count(int n) { tree_bufs.n_seq0_tokens = n; }

    // fork data members
    std::vector<int32_t> logits_argmax_buf;
    std::vector<float>   logits_argmax_prob_buf;
    int32_t logits_argmax_count = 0;
    int32_t logits_argmax_k = 1;
    // whether the last argmax/top-K tail ran on a GPU backend (only the GPU kernels
    // implement the extended ids + log-probs layout; the CPU kernel does not)
    bool logits_argmax_gpu = false;

    // On-demand raw logits readback for VBR exact-frontier capture when host logits
    // transfer was skipped by GPU target-argmax or backend sampling.
    // raw_logits_host_row_valid tracks host logits.data validity per logical output
    // row (swapped alongside logits.data in output_reorder()).
    // When preserve_raw_logits is enabled, multi-ubatch decodes enqueue a
    // backend-ordered async D2H copy of prior ubatches' device-only raw logits
    // before tape invalidation or graph reuse.
    bool                 preserve_raw_logits   = false;
    std::vector<uint8_t> raw_logits_host_row_valid;
    ggml_tensor        * raw_logits_tensor     = nullptr;
    ggml_backend_t       raw_logits_backend    = nullptr;
    int64_t              raw_logits_row_base   = 0;
    int64_t              raw_logits_n_outputs  = 0;
    std::vector<int32_t> raw_logits_dev_row;

    std::vector<int32_t> dflash_candidate_ids_buf;
    std::vector<float>   dflash_q_rows_buf;
    int32_t dflash_proposal_top_k   = 0;
    int32_t dflash_proposal_n_steps = 0;
    int32_t dflash_proposal_n_blocks = 0;

    void clear_dflash_proposal();
    void extract_dflash_proposal(const llm_graph_result * res);

    // upstream drafter device-staged capture (target ctx)
    ggml_context_ptr           dflash_stage_ctx;
    ggml_backend_buffer_ptr    dflash_stage_buf;
    int32_t                    dflash_stage_valid_n = 0;
    // the stage as the drafter sees it: the stage itself, or under tensor split its
    // replica on the drafter's device
    ggml_tensor *              dflash_stage_dft     = nullptr;

    // phase-C carry: deferred-inject row storage (drafter-side, like dflash_stage_dft)
    ggml_tensor *              dflash_stage_carry   = nullptr;
    ggml_backend_t             dflash_stage_writer  = nullptr; // simple backend writing dflash_stage_dft (incl. meta replica)
    ggml_backend_event_t       dflash_carry_event   = nullptr;

    // Inkling-2 DSpark persistent per-sequence f_rnn state (drafter ctx)
    ggml_context_ptr           dspark_f_rnn_ctx;
    ggml_backend_buffer_ptr    dspark_f_rnn_buf;

    // greedy MTP draft chain stages + pinned token history
    ggml_context_ptr           mtp_chain_ctx;
    ggml_backend_buffer_ptr    mtp_chain_buf;
    ggml_backend_buffer_ptr    mtp_chain_hist_buf;
    ggml_backend_t             mtp_chain_backend = nullptr;
    ggml_tensor *              mtp_chain_tok     = nullptr; // owned stages, bound to cparams while enabled
    ggml_tensor *              mtp_chain_h       = nullptr;
    ggml_tensor *              mtp_chain_p       = nullptr;
    ggml_tensor *              mtp_chain_e       = nullptr;
    ggml_tensor *              mtp_chain_embd    = nullptr;
    bool                       mtp_chain_need_prob = true;
    static constexpr int32_t   mtp_chain_hist_max = 64; // history: tokens, then as many probs

    // MTP device-resident t_h_nextn staging (target ctx) + device-resident D2D feed (draft ctx)
    ggml_context_ptr           mtp_h_stage_ctx;
    ggml_backend_buffer_ptr    mtp_h_stage_buf;
    ggml_tensor *              mtp_h_stage             = nullptr; // F32 [n_embd_out, n_batch]
    ggml_backend_t             mtp_h_stage_backend     = nullptr;
    int32_t                    mtp_h_stage_valid_rows  = 0;
    bool                       mtp_h_stage_host_synced = true;
    void                       ensure_embd_nextn_host(int32_t n_rows_override = -1);

    ggml_context_ptr           mtp_h_feed_ctx;
    ggml_backend_buffer_ptr    mtp_h_feed_buf_owner;
    ggml_tensor *              mtp_h_feed_buf          = nullptr; // F32 [n_embd_out, n_ubatch] on CUDA
    ggml_backend_t             mtp_h_feed_backend      = nullptr;
    ggml_backend_event_t       mtp_h_feed_done_event   = nullptr;
    bool                       ensure_mtp_h_feed_buf(ggml_backend_dev_t dev);

    struct mtp_h_feed_state {
        llama_context *                   src_ctx = nullptr;
        std::vector<llama_mtp_h_override> overrides;
    } mtp_h_feed;

    std::vector<std::vector<dflash_layer_hidden_buf>> layer_hiddens;
    std::unique_ptr<dflash_capture_data> dflash_capture;

    // aux projection graph state for the projected cross-KV cache (drafter ctx)
    struct dflash_crosskv_proj * crosskv_proj = nullptr;

    llama_tree_mask tree_mask;

    struct {
        bool active = false;
        bool disabled = false;
        int n_seq0_tokens = 0;
        int n_tokens = 0;
        std::vector<int32_t> parent_ids_cpu;
        ggml_backend_buffer_t buffer = nullptr;
        ggml_context * ggml_ctx = nullptr;
        ggml_tensor * parent_ids_gpu = nullptr;
        std::vector<ggml_tensor *> ssm_intermediates;
        int max_tree_tokens = 0;
    } tree_bufs;
};
