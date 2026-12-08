#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-memory-recurrent.h"

#include <memory>
#include <optional>
#include <vector>

//
// llama_memory_hybrid
//

// utilizes instances of llama_memory_recurrent and llama_kv_cache to
//   support models where each layer may be either attention-based or recurrent

// The opt-in applies only to the QSA target's ordinary CPU index and archive buffers.
bool llama_qsa_lazy_host_backing();

class llama_memory_hybrid : public llama_memory_i {
public:
    // Owns the single VBR operation for a hybrid mutation.  The recurrent child is fixed GPU
    // state, but it must remain inside the same lifetime as the attention and optional companion
    // cache mutations so a failed child cannot publish a newer attention generation alone.
    class mutation_scope {
    public:
        mutation_scope(
                llama_memory_hybrid * mem,
                vbr_operation_kind kind,
                vbr_operation_class operation_class,
                llama_seq_id seq_id,
                llama_pos p0,
                llama_pos p1,
                llama_kv_cache * companion = nullptr);
        mutation_scope(
                llama_memory_hybrid * mem,
                vbr_operation_binding binding,
                llama_kv_cache * companion = nullptr);
        ~mutation_scope();

        mutation_scope(const mutation_scope &) = delete;
        mutation_scope & operator=(const mutation_scope &) = delete;

        void adopt_composite(int32_t declared);
        void finish(bool ok);

    private:
        void adopt(llama_kv_cache * cache);
        void release();

        llama_memory_hybrid * mem = nullptr;
        llama_kv_cache * companion = nullptr;
        std::optional<vbr_scoped_operation> operation;
        std::shared_ptr<llama_kv_cache::vbr_composite_outcome> composite;
        bool adopted = false;
        bool refused = false;
        bool finished = false;
        int exceptions_at_entry = 0;
    };

    llama_memory_hybrid(
        const llama_model & model,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn = nullptr,
    const layer_filter_cb & filter_recr = nullptr,
    const llama_memory_vbr_params & vbr = {},
    const struct llama_kv_pager_snapshot * pager_plan = nullptr,
    bool host_attention = false);

    ~llama_memory_hybrid() = default;

    void set_kv_pager(llama_kv_pager * pager) override {
        mem_attn->set_kv_pager(pager);
    }

    void set_kv_attention_telemetry(
            llama_kv_attention_telemetry * telemetry) override {
        mem_attn->set_kv_attention_telemetry(telemetry);
    }

    void capture_kv_routing_query(
            ggml_tensor * tensor, int layer,
            const llama_ubatch & ubatch) override {
        mem_attn->capture_kv_routing_query(tensor, layer, ubatch);
    }

    void seal_kv_pager_pages() override {
        mem_attn->seal_kv_pager_pages();
    }
    void apply_kv_pager_policy() noexcept override {
        mem_attn->apply_kv_pager_policy();
    }
    void note_kv_pager_accepted_tokens(uint32_t count) override {
        mem_attn->note_kv_pager_accepted_tokens(count);
    }
    bool set_kv_pager_request_retention(int32_t sequence_id, int64_t instruction_end,
            const std::vector<std::pair<int64_t, int64_t>> & recent, int64_t query_start, int64_t query_end, int64_t planned_end = -1) override {
        return mem_attn->set_kv_pager_request_retention(sequence_id, instruction_end, recent, query_start, query_end, planned_end);
    }
    void begin_kv_pager_turn(int32_t sequence_id, uint64_t turn_id,
            int64_t query_start, int64_t query_end, int64_t planned_end = -1,
            uint32_t attention_tokens = 0, bool verify_view = false) override {
        mem_attn->begin_kv_pager_turn(sequence_id, turn_id, query_start, query_end, planned_end, attention_tokens, verify_view);
    }
    bool kv_pager_full_attention(int32_t sequence_id) const noexcept override {
        return mem_attn->kv_pager_full_attention(sequence_id);
    }
    void note_kv_pager_attention(int32_t sequence_id, const std::vector<uint32_t> & selected,
            int64_t first, int64_t last) override {
        mem_attn->note_kv_pager_attention(sequence_id, selected, first, last);
    }
    bool freeze_kv_pager_history(int32_t sequence_id, uint64_t turn_id,
            uint64_t * frozen_history_generation) override {
        return mem_attn->freeze_kv_pager_history(
                sequence_id, turn_id, frozen_history_generation);
    }
    bool commit_kv_pager_query(int32_t sequence_id, uint64_t turn_id,
            bool * changed, uint64_t * frozen_history_generation) override {
        return mem_attn->commit_kv_pager_query(
                sequence_id, turn_id, changed, frozen_history_generation);
    }
    bool kv_pager_history_matches(int32_t sequence_id, uint64_t turn_id,
            uint64_t frozen_history_generation) const override {
        return mem_attn->kv_pager_history_matches(
                sequence_id, turn_id, frozen_history_generation);
    }
    bool set_kv_pager_history_for_test(int32_t sequence_id,
            int64_t query_start,
            const std::vector<llama_kv_pager_selected_history> & history) override {
        return mem_attn->set_kv_pager_history_for_test(
                sequence_id, query_start, history);
    }
    bool get_kv_pager_history_for_test(int32_t sequence_id,
            std::vector<llama_kv_pager_selected_history> & history) const override {
        return mem_attn->get_kv_pager_history_for_test(sequence_id, history);
    }
    bool get_kv_pager_router_execution_for_test(uint32_t & stage,
            uint32_t & resident_rerank_graphs, uint32_t & cold_reader_graphs,
            uint32_t & reader_events, uint32_t & mass_graphs,
            uint32_t & output_records) const override {
        return mem_attn->get_kv_pager_router_execution_for_test(stage,
                resident_rerank_graphs, cold_reader_graphs, reader_events,
                mass_graphs, output_records);
    }
    int32_t get_kv_pager_turn_phase_for_test(int32_t sequence_id) const override {
        return mem_attn->get_kv_pager_turn_phase_for_test(sequence_id);
    }
    void end_kv_pager_turn(int32_t sequence_id, uint64_t turn_id) override {
        mem_attn->end_kv_pager_turn(sequence_id, turn_id);
    }

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;
    bool can_seq_rm_partial() const override {
        return mem_attn->can_seq_rm_partial() && mem_recr->can_seq_rm_partial();
    }
    uint32_t seq_id_limit() const override {
        return std::min(mem_attn->seq_id_limit(), mem_recr->seq_id_limit());
    }

    double kv_bpv() const override { return mem_attn->kv_bpv(); }

    llama_memory_vbr_representation_identity
    vbr_representation_identity() const override {
        return mem_attn->vbr_representation_identity();
    }

    // recurrent state has no VBR controller and clears with rm-all; the attn cache answers
    llama_memory_vbr_state_data_v2 memory_vbr_state_v2(
            llama_seq_id seq_id, uint32_t n_tokens_extra) const override {
        return mem_attn->memory_vbr_state_v2(seq_id, n_tokens_extra);
    }

    bool vbr_accumulate_exclusive_cells(
            uint32_t * counts, size_t size) const override {
        return mem_attn->vbr_accumulate_exclusive_cells(counts, size);
    }
    bool vbr_capture_readiness_cells(
            uint64_t logical_growth,
            uint64_t & committed,
            uint64_t & projected,
            uint64_t & capacity) const override {
        return mem_attn->vbr_capture_readiness_cells(
            logical_growth, committed, projected, capacity);
    }

    bool vbr_operation_armed() const override {
        return mem_attn->vbr_operation_armed();
    }
    bool vbr_retier_freeze_begin(const char * owner, vbr_operation_id operation_id) override {
        return mem_attn->vbr_retier_freeze_begin(owner, operation_id);
    }
    void vbr_retier_freeze_end(const char * owner, vbr_operation_id operation_id) override {
        mem_attn->vbr_retier_freeze_end(owner, operation_id);
    }
    bool vbr_commit_submitted() override {
        return mem_attn->vbr_commit_submitted();
    }
    void vbr_decode_ops_finish(bool ok) override {
        mem_attn->vbr_decode_ops_finish(ok);
    }
    void vbr_adopt_operation(vbr_operation_id operation_id) override {
        mem_attn->vbr_adopt_operation(operation_id);
    }
    void vbr_release_adopted() override {
        mem_attn->vbr_release_adopted();
    }
    llama_memory_vbr_preflight_data vbr_retier_preflight(
            uint32_t n_tokens_extra,
            std::vector<llama_memory_vbr_physical_growth> * physical = nullptr) const override {
        return mem_attn->vbr_retier_preflight(n_tokens_extra, physical);
    }

    double memory_vbr_floor_bits_per_token(ggml_type entry_k, ggml_type entry_v, double floor_bpv) override {
        return mem_attn->memory_vbr_floor_bits_per_token(entry_k, entry_v, floor_bpv);
    }

    double memory_vbr_entry_bits_per_token(ggml_type entry_k, ggml_type entry_v) override {
        return mem_attn->memory_vbr_entry_bits_per_token(entry_k, entry_v);
    }

    double memory_vbr_scratch_bytes_per_token(ggml_type entry_k, ggml_type entry_v, double floor_bpv) override {
        return mem_attn->memory_vbr_scratch_bytes_per_token(entry_k, entry_v, floor_bpv);
    }

    // recurrent state has no deferred maintenance; the attn cache breathes
    void breathe() override { mem_attn->breathe(); }

    void vbr_cotenancy_accum(uint64_t & d, uint32_t & g, uint64_t & o, uint64_t & p) const override {
        mem_attn->vbr_cotenancy_accum(d, g, o, p);
    }

    bool vbr_ledger_tree_active() const override {
        return mem_attn->vbr_ledger_tree_active();
    }
    void vbr_hard_seal_guard_set(vbr_hard_seal_guard guard) override {
        mem_attn->vbr_hard_seal_guard_set(std::move(guard));
    }
    bool vbr_hard_seal_blocked_take(bool decode_failed) override {
        return mem_attn->vbr_hard_seal_blocked_take(decode_failed);
    }
    void vbr_hard_seal_evidence_take(
            std::vector<vbr_hard_seal_subject> & out) override {
        mem_attn->vbr_hard_seal_evidence_take(out);
    }

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    bool seq_rm_attn(llama_seq_id seq_id,                            llama_pos p0, llama_pos p1) override;
    bool seq_rm_transient(llama_seq_id seq_id,                       llama_pos p0, llama_pos p1) override;
    bool seq_rm_attn_transient(llama_seq_id seq_id,                  llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    bool try_seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    bool try_share_attn_prefix(llama_seq_id src, llama_seq_id dst, llama_pos n_tokens) override {
        return mem_attn->try_share_attn_prefix(src, dst, n_tokens);
    }
    bool can_share_attn_prefix(llama_seq_id src, llama_seq_id dst, llama_pos n_tokens) const override {
        return mem_attn->can_share_attn_prefix(src, dst, n_tokens);
    }
    bool can_share_attn_prefix_rows(llama_seq_id src, llama_seq_id dst,
            llama_pos next_pos, const std::vector<llama_pos> & rows) const override {
        return mem_attn->can_share_attn_prefix_rows(src, dst, next_pos, rows);
    }
    bool try_share_attn_prefix_rows(llama_seq_id src, llama_seq_id dst,
            llama_pos next_pos, const std::vector<llama_pos> & rows) override {
        return mem_attn->try_share_attn_prefix_rows(src, dst, next_pos, rows);
    }
    bool try_seq_cp_transient(
            llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown_vbr_managed() const override;
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown_fixed() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    void state_write_range (llama_io_write_i & io, llama_seq_id seq_id, llama_pos p0, llama_pos p1) const override;
    void state_append_range(llama_io_read_i  & io, llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos p_limit) override;

    //
    // llama_memory_hybrid specific API
    //

    bool copy_sequence(llama_seq_id seq_id_src, llama_seq_id seq_id_dst,
            llama_pos p0, llama_pos p1, bool transient);

    llama_kv_cache * get_mem_attn() const;
    llama_memory_recurrent * get_mem_recr() const;

    void set_force_split_seq(bool v) override { force_split_seq = v; }

private:
    const llama_hparams & hparams;

    const std::unique_ptr<llama_kv_cache> mem_attn;
    const std::unique_ptr<llama_memory_recurrent> mem_recr;

    bool force_split_seq = false;
};

class llama_memory_hybrid_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // init failure
    explicit llama_memory_hybrid_context(
            llama_memory_status status,
            llama_memory_failure_reason reason = llama_memory_failure_reason::none);

    // init full
    explicit llama_memory_hybrid_context(llama_memory_hybrid * mem);

    // init update
    explicit llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize);

    // init success
    llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_context() = default;

    bool next()  override;
    bool apply() override;
    void finish(bool graph_succeeded) override;

    llama_memory_status  get_status() const override;
    llama_memory_failure_reason get_failure_reason() const noexcept override {
        return failure_reason;
    }
    const llama_ubatch & get_ubatch() const override;

    uint32_t get_max_graph_seqs() const override;
    ggml_tensor * build_kv_page_select(
            ggml_context * ctx, ggml_tensor * q, int layer,
            const llama_ubatch & ubatch, uint32_t query_row,
            ggml_tensor ** probe_capture = nullptr) const override;
    bool set_kv_page_select_inputs(
            ggml_tensor * bounds, ggml_tensor * metadata,
            ggml_tensor * membership, ggml_tensor * query, int layer,
            const llama_ubatch & ubatch) const override;
    bool set_kv_query_accumulate_inputs(
            ggml_tensor * accumulator, const llama_ubatch & ubatch) const override;
    bool set_kv_query_probe_inputs(
            ggml_tensor * probes, const llama_ubatch & ubatch) const override;
    bool can_reuse_kv_query_capture(
            const ggml_tensor * accumulator, const llama_ubatch & ubatch,
            llama_seq_id sequence_id, bool final_batch) const override;
    bool can_reuse_kv_page_select(
            const ggml_tensor * bounds, int layer,
            const llama_ubatch & ubatch) const override;
    void note_kv_page_select_gate(
            llama_kv_pager_selector_gate gate, const ggml_tensor * q, int layer,
            const llama_ubatch & ubatch, uint32_t query_row) const override;
    void capture_kv_routing_query(
            ggml_tensor * tensor, int layer,
            const llama_ubatch & ubatch) const override;

    // tier epoch of the attention child (the recurrent child has no VBR)
    uint64_t get_vbr_epoch() const override;
    bool reserve_kv_attention_scratch(
            const llama_kv_attention_scratch_request & request) const override;
    uint32_t current_kv_attention_rows() const override;

    // TurboQuant: delegate to the KV cache context
    ggml_tensor * get_turbo_rot_forward() const override;
    ggml_tensor * get_turbo_rot_inverse() const override;

    //
    // llama_memory_hybrid_context
    //

    const llama_kv_cache_context * get_attn() const;
    const llama_memory_recurrent_context * get_recr() const;

protected:
    // Apply the recurrent and attention contexts, optionally inserting a fixed-layout companion
    // before attention publication.  Indexed hybrid memory uses this to keep QSA metadata in the
    // same decode transaction.
    bool apply_atomic(llama_memory_context_i * companion_context, llama_kv_cache * companion_cache);

private:
    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    const llama_memory_context_ptr ctx_recr;
    const llama_memory_context_ptr ctx_attn;

    llama_memory_hybrid * const mem = nullptr;

    const llama_memory_status status;
    llama_memory_failure_reason failure_reason =
            llama_memory_failure_reason::none;
};
