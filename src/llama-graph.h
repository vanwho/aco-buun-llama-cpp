#pragma once

#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-hparams.h"
#include "llama-adapter.h"
#include "llama-kv-attention-op.h"
#include "llama-kv-attention-execution.h"
#include "llama-kv-attention-telemetry.h"

#include <cstdint>
#include <cstdlib>
#include <vector>
#include <memory>
#include <set>
#include <functional>
#include <map>
#include <unordered_map>
#include <tuple>

struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

struct llama_expert_group {
    ggml_tensor * weight;
    ggml_tensor * scale;
    ggml_tensor * input_scale;
    ggml_tensor * ids; // I32 [1, logical experts], local ID or -1
};
using llama_expert_banks = std::map<ggml_tensor *, std::vector<llama_expert_group>>;

// Maps a folded model weight to the activation-side transform applied
// immediately before the matmul: optional sign flip, then the normalized
// blockwise Hadamard rotation.
struct llama_hadamard_transform {
    ggml_tensor * rot;
    ggml_tensor * signs; // nullptr for identity sign mode
    // when perm_rep > 1 the activation arrives with its feature axis in tiled
    // head order [hd, nk, rep] and must be permuted to the grouped order
    // [hd, rep, nk] the fold was computed in, before signs and rotation
    int64_t perm_hd  = 0;
    int64_t perm_nk  = 0;
    int64_t perm_rep = 0;
    // lowbitflash.rot partitions a weight's input axis into unequal blocks.
    // Signs are per weight, while the normalized Hadamard matrices are shared.
    struct segment {
        ggml_tensor * rot;
        ggml_tensor * signs;
        int64_t offset;
    };
    std::vector<segment> segments;
};
using llama_hadamard_rotations = std::unordered_map<const ggml_tensor *, llama_hadamard_transform>;

ggml_tensor * llama_hadamard_segments_apply(ggml_context * ctx, ggml_tensor * input,
                                          const llama_hadamard_transform & transform);

struct llama_cparams;
struct llama_prec_policy;
struct llama_layer;
struct llama_tree_mask;

struct llama_memory_context_i;

class llama_kv_cache_context;
class llama_kv_cache_dsa_context;
class llama_kv_cache_dsa_iswa_context;
class llama_kv_cache_msa_context;
class llama_kv_cache_dsv4_raw_context;
class llama_kv_cache_dsv4_context;
class llama_kv_cache_iswa_context;
class llama_memory_recurrent_context;
class llama_memory_hybrid_context;
class llama_memory_hybrid_iswa_context;
class llama_kv_attention_telemetry;

// certain models (typically multi-modal) can produce different types of graphs
enum llm_graph_type {
    LLM_GRAPH_TYPE_DEFAULT,
    LLM_GRAPH_TYPE_ENCODER,
    LLM_GRAPH_TYPE_DECODER,
    LLM_GRAPH_TYPE_DECODER_MTP,
    // Internal ACO prepass: leading recurrent blocks and first attention Q,
    // with no target attention, K/V writes, upper blocks or output head.
    LLM_GRAPH_TYPE_ROUTING_PREFIX,
};

enum llm_fused_op {
    LLM_FUSED_OP_FLASH_ATTN,
    LLM_FUSED_OP_GDN_AR,
    LLM_FUSED_OP_GDN_CH,
    LLM_FUSED_OP_LIGHTNING_INDEXER,
    LLM_FUSED_OP_DSV4_HC_PRE,
    LLM_FUSED_OP_DSV4_HC_COMB,
    LLM_FUSED_OP_DSV4_HC_POST,
    LLM_FUSED_OP_DSV4_HC_MIX,
};

enum llm_ffn_op_type : int {
    LLM_FFN_NONE = 0,           // sentinel: unset; archs must assign before use
    LLM_FFN_SILU,
    LLM_FFN_GELU,
    LLM_FFN_RELU,
    LLM_FFN_RELU_SQR,
    LLM_FFN_SWIGLU,
    LLM_FFN_GEGLU,
    LLM_FFN_REGLU,
    LLM_FFN_SWIGLU_OAI_MOE,
    LLM_FFN_SITU,           // kimi-k3
};

enum llm_ffn_gate_type {
    LLM_FFN_SEQ,
    LLM_FFN_PAR, // ffn_gate is parallel to ffn_up
};

enum llm_norm_type {
    LLM_NORM,
    LLM_NORM_RMS,
    LLM_NORM_GROUP,
};

// TODO: tmp - need something better to pass the data from the encoder to the decoder
struct llama_cross {
    // the output embeddings from the encoder as a ggml tensor
    // TODO: this needs more work to be correct, for now copy the embeddings data to host memory
    //       ref: https://github.com/ggml-org/llama.cpp/pull/11213#discussion_r1969892524
    //ggml_tensor * t_embd = nullptr;

    int64_t n_embd    = 0;
    int64_t n_enc     = 0;  // may be padded to bucket for graph stability
    int64_t n_enc_real = 0; // actual data length (unpadded)

    // embeddings data copied to host memory (tmp)
    // Single-slot / encoder-decoder path: graph builders read from here directly.
    std::vector<float> v_embd;

    // GPU D2D path: device pointer to interleaved cross data (set by GPU ring interleave)
    const void * v_embd_gpu = nullptr;
    int64_t v_embd_gpu_n_enc_real = 0;
    void (*fn_set_tensor_d2d)(void * d_dst, const void * d_src, size_t offset, size_t size) = nullptr;

    // Projected cross-KV cache (DFlash drafter, single-slot GPU path).
    // When active, the drafter graph reads per-layer projected K (pre-RoPE,
    // post k-norm) and V windows from a GPU side cache instead of re-running
    // dflash_fc + wk/wv over the whole hidden-state ring on every draft call.
    // Any legacy set_cross_data*() call deactivates it (mode exclusivity).
    struct {
        bool    active = false;
        int     n_layer = 0;     // drafter layers
        int64_t k_row = 0;       // floats per token (n_embd_k_gqa)
        int64_t v_row = 0;       // floats per token (n_embd_v_gqa)
        int     ring_size = 0;
        int     read_start = 0;  // ring slot of the oldest window entry
        int     n_real = 0;      // valid window length
        void  * cache = nullptr; // opaque dflash_crosskv cache handle
        // proc: (cache, layer, which 0=K/1=V, start, n_tokens, dev_dst, dst_off_bytes)
        void (*fn_read_window)(void *, int, int, int, int, void *, size_t) = nullptr;
    } ckv;

    // Per-seq cross buffers for DFlash multi-slot.
    // When non-empty, graph builders should pack these into target_hidden per slot
    // instead of reading v_embd. Empty ⇒ fall through to the legacy v_embd path.
    struct seq_cross {
        int64_t n_enc      = 0;  // padded length (graph stability)
        int64_t n_enc_real = 0;  // actual data length
        std::vector<float> v_embd;
        const void * v_embd_gpu = nullptr;
        int64_t v_embd_gpu_n_enc_real = 0;
    };
    std::map<llama_seq_id, seq_cross> v_embd_per_seq;

    // Request-owned DFlash2 selector draws, one row per proposed step. The
    // shared block-diffusion driver refreshes these before each draft decode so graph
    // reuse never reuses stochastic choices across cycles or slots.
    std::map<llama_seq_id, std::vector<float>> dflash_proposal_uniforms;

    // needed to construct the cross-attention mask in the decoder
    std::vector<std::set<llama_seq_id>> seq_ids_enc;
};

struct llm_graph_params;

//
// llm_graph_input
//

class llm_graph_input_i {
public:
    llm_graph_input_i() {
        const char * LLAMA_GRAPH_INPUT_DEBUG = getenv("LLAMA_GRAPH_INPUT_DEBUG");
        debug = LLAMA_GRAPH_INPUT_DEBUG ? atoi(LLAMA_GRAPH_INPUT_DEBUG) : 0;
    }

    virtual ~llm_graph_input_i() = default;

    virtual void set_input(const llama_ubatch * ubatch) = 0;
    virtual void set_input_mtp_handoff(const llama_ubatch * ubatch, int32_t host_hidden_row) {
        GGML_UNUSED(host_hidden_row);
        set_input(ubatch);
    }

    // return true if the resulting input tensors using the provided graph parameters would be
    //   the same as the previous input tensors that we have currently stored in the object
    virtual bool can_reuse(const llm_graph_params & params) {
        // returning false here by default will prevent from reusing the graph if the check
        //   for the input type has not been implemented yet
        GGML_UNUSED(params);
        return false;
    }
protected:
    // env: LLAMA_GRAPH_INPUT_DEBUG
    int debug = 0;
};

using llm_graph_input_ptr = std::unique_ptr<llm_graph_input_i>;

class llm_graph_input_embd : public llm_graph_input_i {
public:
    llm_graph_input_embd(int64_t n_embd) : n_embd(n_embd) {}
    virtual ~llm_graph_input_embd() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * tokens       = nullptr; // I32 [n_batch]
    ggml_tensor * embd         = nullptr; // F32 [n_embd, n_batch]
    ggml_tensor * mixed_tokens = nullptr; // I32 [n_tok_rows], mixed path: ids of the token rows
    ggml_tensor * mixed_slots  = nullptr; // I64 [n_tok_rows], mixed path: batch index of the token rows
    ggml_tensor * mixed_embd   = nullptr; // F32 [n_embd, n_batch], mixed path: embd rows, token rows are overwritten
    ggml_tensor * scale_rows   = nullptr; // F32 [1, n_batch], per-row scale: scale_tok for token rows, 1 for embd rows

    float scale_tok = 1.0f;

    const int64_t n_embd = 0;
};

// upstream drafter staged injection: per-decode row indices into the target's
// device-resident capture stage (data set from cparams.dflash_inject_rows)
class llm_graph_input_dflash_stage_rows : public llm_graph_input_i {
public:
    llm_graph_input_dflash_stage_rows(const llama_cparams & cparams) : inject_rows(cparams.dflash_inject_rows) {}
    virtual ~llm_graph_input_dflash_stage_rows() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * rows = nullptr; // I32 [n_batch]

    std::vector<int32_t> inject_rows;
};

// similar to llm_graph_input_embd but with an additional hidden state input
class llm_graph_input_embd_h : public llm_graph_input_i {
public:
    llm_graph_input_embd_h(int64_t n_embd, ggml_backend_sched_t sched = nullptr) : n_embd(n_embd), sched(sched) {}
    virtual ~llm_graph_input_embd_h() = default;

    void set_input(const llama_ubatch * ubatch) override;
    void set_input_mtp_handoff(const llama_ubatch * ubatch, int32_t host_hidden_row) override;
    void set_hidden_backend(ggml_tensor * tensor);

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * tokens      = nullptr; // I32 [n_batch]
    ggml_tensor * embd        = nullptr; // F32 [n_embd, n_batch]
    ggml_tensor * h           = nullptr; // F32 [n_embd, n_batch]
    ggml_tensor * dev_h_input = nullptr; // persistent device-resident hidden buffer bound at build time

    const int64_t n_embd = 0;
    ggml_backend_sched_t sched = nullptr;
};

class llm_graph_input_pos : public llm_graph_input_i {
public:
    llm_graph_input_pos(uint32_t n_pos_per_embd) : n_pos_per_embd(n_pos_per_embd) {}
    virtual ~llm_graph_input_pos() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * pos = nullptr; // I32 [n_batch]

    // Reused host staging for M-RoPE expansion.  A graph input lives for the
    // lifetime of its graph, so growing this once is sufficient and avoids a
    // temporary allocation on every submission.
    std::vector<llama_pos> pos_data;

    const uint32_t n_pos_per_embd = 1;
};

// temperature tuning, used by llama4
class llm_graph_input_attn_temp : public llm_graph_input_i {
public:
    llm_graph_input_attn_temp(uint32_t n_attn_temp_floor_scale, float f_attn_temp_scale, float f_attn_temp_offset)
        : n_attn_temp_floor_scale(n_attn_temp_floor_scale), f_attn_temp_scale(f_attn_temp_scale), f_attn_temp_offset(f_attn_temp_offset) {}
    virtual ~llm_graph_input_attn_temp() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * attn_scale = nullptr; // F32 [n_batch]

    // Grow-only host staging; the values are refreshed for every submission,
    // but the backing allocation is retained by the graph input.
    std::vector<float> attn_scale_data;

    const uint32_t n_attn_temp_floor_scale;
    const float    f_attn_temp_scale;
    const float    f_attn_temp_offset;
};

class llm_graph_input_pos_bucket : public llm_graph_input_i {
public:
    llm_graph_input_pos_bucket(const llama_hparams & hparams) : hparams(hparams) {}
    virtual ~llm_graph_input_pos_bucket() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * pos_bucket = nullptr; // I32 [n_batch, n_batch]

    const llama_hparams hparams;
};

class llm_graph_input_pos_bucket_kv : public llm_graph_input_i {
public:
    llm_graph_input_pos_bucket_kv(
            const llama_hparams & hparams,
            const llama_kv_cache_context * mctx) : hparams(hparams), mctx(mctx) {}
    virtual ~llm_graph_input_pos_bucket_kv() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * pos_bucket = nullptr; // I32 [n_kv, n_batch]

    const llama_hparams hparams;

    const llama_kv_cache_context * mctx;
};

class llm_graph_input_out_ids : public llm_graph_input_i {
public:
    llm_graph_input_out_ids(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            uint32_t n_outputs) : hparams(hparams), cparams(cparams), n_outputs(n_outputs) {}
    virtual ~llm_graph_input_out_ids() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * out_ids; // I32 [n_outputs]

    const llama_hparams hparams;
    const llama_cparams cparams;

    const uint32_t n_outputs;
};

class llm_graph_input_mean : public llm_graph_input_i {
public:
    llm_graph_input_mean(const llama_cparams & cparams) : cparams(cparams) {}
    virtual ~llm_graph_input_mean() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * mean; // F32 [n_batch, n_batch]

    const llama_cparams cparams;
};

class llm_graph_input_cls : public llm_graph_input_i {
public:
    llm_graph_input_cls(const llama_cparams & cparams, const llm_arch arch) : cparams(cparams), arch(arch) {}
    virtual ~llm_graph_input_cls() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * cls; // I32 [n_batch]

    const llama_cparams cparams;
    const llm_arch arch;
};

class llm_graph_input_rs : public llm_graph_input_i {
public:
    llm_graph_input_rs(const llama_memory_recurrent_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_rs() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * s_copy;  // I32 [n_rs]

    // views of s_copy, computed once per graph
    // and shared across layers which use build_rs
    ggml_tensor * s_copy_main; // I32 [n_seqs]
    ggml_tensor * s_copy_tail; // I32 [n_rs - 1]

    const llama_memory_recurrent_context * mctx;

    // used in view offsets, need to match for valid graph reuse
    uint32_t head;
    int32_t rs_z;
    uint64_t tensor_binding_epoch = 0;

    // set when build_rs_in baked a direct ggml_view_2d of the state slot (the contiguous-identity
    // fast-path) instead of a get_rows gather. On reuse the predicate must still hold, otherwise the
    // frozen view would alias the wrong rows for a remapped ubatch.
    bool view_path = false;
};

class llm_graph_input_cross_embd : public llm_graph_input_i {
public:
    llm_graph_input_cross_embd(
            const llama_cross * cross) : cross(cross) {}
    virtual ~llm_graph_input_cross_embd() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * cross_embd; // F32 [n_embd, n_outputs_enc]

    const llama_cross * cross;
};

class llm_graph_input_attn_no_cache : public llm_graph_input_i {
public:
    llm_graph_input_attn_no_cache(const llama_hparams & hparams, const llama_cparams & cparams) :
        hparams(hparams),
        cparams(cparams) {
    }
    ~llm_graph_input_attn_no_cache() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * get_kq_mask()     const { return self_kq_mask_cnv; }
    ggml_tensor * get_kq_mask_swa() const { return self_kq_mask_swa_cnv; }

    // n_tokens == n_batch
    ggml_tensor * self_kq_mask         = nullptr; // F32/F16 [n_tokens, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_cnv     = nullptr; //         [n_tokens, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_swa     = nullptr; // F32/F16 [n_tokens, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_swa_cnv = nullptr; //         [n_tokens, n_batch/n_stream, 1, n_stream]

    const llama_hparams hparams;
    const llama_cparams cparams;
};

class llm_graph_input_attn_kv : public llm_graph_input_i {
public:
    llm_graph_input_attn_kv(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_context * mctx,
            const llama_tree_mask * tree_mask = nullptr,
            llama_kv_attention_execution_metrics * kv_attention_metrics = nullptr,
            llama_kv_attention_telemetry * kv_attention_telemetry = nullptr) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx),
        tree_mask(tree_mask),
        kv_attention_metrics(kv_attention_metrics),
        kv_attention_telemetry(kv_attention_telemetry) {
    }
    ~llm_graph_input_attn_kv() override;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    // Refresh only the bounded host-side descriptor data when a reused graph
    // sees a new residency/content generation. The tensor shapes and backing
    // addresses are validated by can_reuse before this is called.
    bool refresh_selected_data(
            const llama_kv_attention_operator_metadata & metadata);

    // Rebind the sampled page identities to the snapshot used by this
    // submission. This is required when a captured graph is reused after a
    // page fault or overwrite; graph-owned telemetry metadata must never be
    // published against the snapshot from graph construction.
    void refresh_direct_telemetry(const llama_ubatch * ubatch) noexcept;

    ggml_tensor * get_k_idxs() const { return self_k_idxs; }
    ggml_tensor * get_v_idxs() const { return self_v_idxs; }
    ggml_tensor * get_k_idxs(int32_t il) const;
    ggml_tensor * get_v_idxs(int32_t il) const;

    ggml_tensor * get_kq_mask() const { return self_kq_mask_cnv; }

    ggml_tensor * self_k_idxs = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]
    // A layer-paged cache has one physical row map per full-attention layer.
    // Keep the legacy tensors above for non-paged/reference paths, while the
    // vectors below bind cpy_k/cpy_v to the same layer ordinal used by the
    // attention views.
    std::vector<ggml_tensor *> self_k_idxs_by_layer;
    std::vector<ggml_tensor *> self_v_idxs_by_layer;

    ggml_tensor * self_kq_mask     = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_cnv = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]

    // Selected reference attention gathers only the rows named by the live
    // page view.  The IDs address the ordinary cache's bounded physical view;
    // the immutable metadata retains the native logical positions and table
    // lifetime for the graph.
    bool selected_attention = false;
    bool direct_attention = false;
    bool dense_attention = false;
    bool packed_attention = false;
    bool exact_wave_attention = false;
    uint32_t dense_source_row_begin = UINT32_MAX;
    // Page descriptors, selected row IDs, native positions/masks, and query
    // positions have stable graph-owned storage. Their values are refreshed
    // only when the content generation changes; telemetry state is refreshed
    // at its own cadence.
    bool selected_static_inputs_initialized = false;
    uint64_t selected_content_key = 0;
    ggml_tensor * self_selected_idxs = nullptr; // I32 [selected physical rows]
    // Packed attention has a selected-view, page-aligned, graph-stable row
    // capacity. The compact destination of each current cache row is mutable
    // input data.
    uint32_t packed_row_capacity = 0;
    std::vector<int32_t> selected_rows;
    llama_kv_attention_operator_metadata selected_metadata;

    // One mutable [source row, valid rows] descriptor per selected page.
    // Fixed page-sized destination buckets keep CUDA graph addresses/shapes
    // stable as current rows grow. KV_PACK zeroes invalid rows without ever
    // reading uninitialized canonical tails; no extra per-layer H cache exists.
    uint32_t packed_page_tokens = 0;
    ggml_tensor * packed_pages = nullptr;
    std::vector<int32_t> packed_pages_host;
    std::vector<int32_t> packed_pages_uploaded;
    std::vector<llama_pos> packed_positions;
    std::vector<uint8_t> packed_mask;
    ggml_backend_t packed_backend = nullptr;
    struct packed_layer {
        uint32_t layer_id = 0;
        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        ggml_tensor * source_k = nullptr;
        ggml_tensor * source_v = nullptr;
        uint32_t row_capacity = 0;
    };
    std::vector<packed_layer> packed_layers;
    // One encoded workspace shared between transformer layers. Each layer
    // executes two batched pack nodes, rather than two copies per page.
    ggml_tensor * packed_staging_k = nullptr;
    ggml_tensor * packed_staging_v = nullptr;

    // Direct CUDA paged Turbo4 inputs. The K/V views are created per layer
    // over the pager's persistent physical slot slab; metadata is copied into
    // graph inputs once per submission and remains capture-safe.
    ggml_tensor * direct_storage = nullptr;
    ggml_tensor * direct_k = nullptr;
    ggml_tensor * direct_v = nullptr;
    ggml_tensor * direct_pages = nullptr;
    ggml_tensor * direct_native_positions = nullptr;
    ggml_tensor * direct_native_mask = nullptr;
    ggml_tensor * direct_query_positions = nullptr;
    ggml_tensor * direct_staging_storage = nullptr;
    ggml_tensor * direct_page_mass = nullptr;
    // Direct metadata uploads must use the CUDA backend stream that will
    // consume the graph. The synchronous buffer setter uses
    // cudaStreamPerThread, which is not ordered with the scheduler stream.
    ggml_backend_t direct_backend = nullptr;
    // Explicit diagnostic-only graph-owned F32 storage for partition/page
    // states. Ordinary direct attention leaves this null: no unused arena or
    // per-token observer may alter the production consumer or its memory budget.
    ggml_tensor * direct_split_kv_scratch = nullptr;
    uint32_t direct_split_kv_partition_capacity = 0;
    uint32_t direct_split_kv_page_count = 0;
    uint32_t direct_page_capacity = 0;
    uint32_t direct_row_capacity = 0;
    uint32_t direct_physical_page_count = 0;
    uint32_t direct_active_page_count = 0;
    uint32_t direct_active_row_count = 0;
    uint32_t direct_active_tail_length = 0;
    uint64_t direct_selection_generation = 0;
    bool direct_explicit_native_metadata = false;
    ggml_flash_attn_ext_paged_turbo4_device_control direct_device_control = {};
    bool direct_device_control_uploaded = false;
    ggml_flash_attn_ext_paged_turbo4_device_control direct_device_control_uploaded_value = {};
    std::vector<ggml_flash_attn_ext_paged_turbo4_page> direct_pages_host;
    std::vector<ggml_flash_attn_ext_paged_turbo4_page> direct_pages_uploaded;
    std::vector<ggml_flash_attn_ext_paged_turbo4_row_lookup> direct_row_lookup_host;
    std::vector<ggml_flash_attn_ext_paged_turbo4_row_lookup> direct_row_lookup_uploaded;
    // Device position inputs are GGML_TYPE_I64 even though llama_pos is
    // int32_t. Keep widened staging alive until the asynchronous upload has
    // been consumed; the *_uploaded vectors below are only host cache keys.
    std::vector<int64_t> direct_native_positions_host;
    std::vector<llama_pos> direct_native_positions_uploaded;
    std::vector<uint8_t> direct_native_mask_host;
    std::vector<uint8_t> direct_native_mask_uploaded;
    std::vector<int64_t> direct_query_positions_host;
    std::vector<llama_pos> direct_query_positions_uploaded;
    struct exact_wave_input {
        ggml_tensor * pages = nullptr;
        std::vector<ggml_flash_attn_ext_paged_turbo4_page> pages_host;
        std::vector<ggml_flash_attn_ext_paged_turbo4_row_lookup> row_lookup_host;
        std::vector<uint8_t> host_upload;
        uint32_t active_page_count = 0;
        uint32_t active_row_count = 0;
        uint32_t active_tail_length = 0;
        uint64_t selection_generation = 0;
        ggml_flash_attn_ext_paged_turbo4_device_control device_control = {};
    };
    std::vector<exact_wave_input> exact_waves;
    std::shared_ptr<const llama_kv_attention_exact_graph_plan> exact_graph_plan;
    uint32_t exact_n_rows = 0;
    uint32_t exact_staging_pages = 0;
    std::vector<llama_kv_page_record> direct_telemetry_pages;
    llama_kv_residency_snapshot direct_telemetry_snapshot;
    uint64_t direct_telemetry_token_index = 0;
    bool direct_telemetry_published = false;
    bool direct_telemetry_skipped = false;
    llama_kv_attention_telemetry_drop_reason direct_telemetry_drop_reason =
        llama_kv_attention_telemetry_drop_reason::none;
    std::vector<uint64_t> direct_layer_k_offsets;
    std::vector<uint64_t> direct_layer_v_offsets;
    // Cold waves use a compact layer-major staging slab whose offsets are
    // derived from the bounded staging-page count, not from the resident
    // pager's physical-slot count.
    std::vector<uint64_t> exact_staging_layer_k_offsets;
    std::vector<uint64_t> exact_staging_layer_v_offsets;
    // Pager geometry is indexed by compact attention-layer ordinal, while
    // build_attn() is called with the model layer ID.  Retain the explicit
    // mapping captured with the graph input; hybrid models have gaps and must
    // never use the model ID as a pager offset index.
    std::vector<uint32_t> direct_layer_ids;
    uint64_t direct_bytes_per_slot = 0;

    // note: assumes v_rot^2 == I
    ggml_tensor * self_k_rot = nullptr;
    ggml_tensor * self_v_rot = nullptr;

    // TurboQuant V-mean tap: per-layer GQA-expanded mu_V table [pdim, n_layer], added back
    // once after the inverse WHT (attention weights sum to 1, so the mean re-enters as a
    // constant vector). Loaded from TURBO_VMEAN_SUB; nullptr when the tap is off.
    ggml_tensor * self_vmean = nullptr;
    const std::vector<float> * turbo_vmean_data = nullptr;

    // note: these have to be copies because in order to be able to reuse a graph, its inputs
    //       need to carry these parameters with them. otherwise, they can point to freed
    //       llm_graph_params from a previous batch, causing stack-use-after-return
    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_context * mctx;
    const llama_tree_mask * tree_mask;
    llama_kv_attention_execution_metrics * kv_attention_metrics;
    llama_kv_attention_telemetry * kv_attention_telemetry;
};

// V-less input for the KV cache
// ref: https://github.com/ggml-org/llama.cpp/pull/19067
class llm_graph_input_attn_k : public llm_graph_input_i {
public:
    llm_graph_input_attn_k(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    // like can_reuse, but does not re-bind mctx
    bool can_reuse_impl(const llm_graph_params & params);

    ggml_tensor * get_k_idxs() const { return self_k_idxs; }

    ggml_tensor * get_kq_mask() const { return self_kq_mask_cnv; }

    ggml_tensor * self_k_idxs = nullptr; // I64 [n_batch]

    ggml_tensor * self_kq_mask     = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_cnv = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_context * mctx;
};

class llm_graph_input_attn_k_dsa : public llm_graph_input_i {
public:
    llm_graph_input_attn_k_dsa(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_dsa_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k_dsa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    // like can_reuse, but does not re-bind mctx
    bool can_reuse_impl(const llm_graph_params & params);

    ggml_tensor * get_k_idxs_mla() const { return self_k_idxs_mla; }
    ggml_tensor * get_k_idxs_lid() const { return self_k_idxs_lid; }

    ggml_tensor * get_kq_mask_mla() const { return self_kq_mask_mla_cnv; }
    ggml_tensor * get_kq_mask_lid() const { return self_kq_mask_lid; }

    // A token indexer ranks every physical row, including padding. Selecting
    // all of them is a permutation only when MLA and LID cover the same axes.
    bool selects_all() const {
        return ggml_are_same_shape(self_kq_mask_lid, self_kq_mask_mla) &&
               self_kq_mask_lid->ne[0] <= hparams.indexer_top_k;
    }

    ggml_tensor * self_k_idxs_mla = nullptr; // I64 [n_batch]
    ggml_tensor * self_k_idxs_lid = nullptr; // I64 [n_batch]

    ggml_tensor * self_kq_mask_mla     = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_mla_cnv = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_lid     = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_lid_cnv = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]

    ggml_tensor * self_k_rot_lid = nullptr;

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_dsa_context * mctx;
};

// DSA input (full-attention layers + indexer) with K-only input for the SWA layers
class llm_graph_input_attn_k_dsa_iswa : public llm_graph_input_i {
public:
    llm_graph_input_attn_k_dsa_iswa(
            std::unique_ptr<llm_graph_input_attn_k_dsa> inp_dsa,
            std::unique_ptr<llm_graph_input_attn_k>     inp_swa,
            const llama_kv_cache_dsa_iswa_context *     mctx) :
        inp_dsa(std::move(inp_dsa)),
        inp_swa(std::move(inp_swa)),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k_dsa_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    llm_graph_input_attn_k_dsa * get_dsa() const { return inp_dsa.get(); }
    llm_graph_input_attn_k     * get_swa() const { return inp_swa.get(); }

    std::unique_ptr<llm_graph_input_attn_k_dsa> inp_dsa;
    std::unique_ptr<llm_graph_input_attn_k>     inp_swa;

    const llama_kv_cache_dsa_iswa_context * mctx;
};

// standard K/V attention input against the base cache, plus destination indices for the indexer key cache
class llm_graph_input_attn_kv_msa : public llm_graph_input_attn_kv {
public:
    llm_graph_input_attn_kv_msa(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_msa_context * mctx);
    ~llm_graph_input_attn_kv_msa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * get_k_idxs_idx() const { return self_k_idxs_idx; }

    ggml_tensor * self_k_idxs_idx = nullptr; // I64 [n_batch]

    const llama_kv_cache_msa_context * mctx_msa;
};

class llm_graph_input_attn_kv_iswa : public llm_graph_input_i {
public:
    llm_graph_input_attn_kv_iswa(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_iswa_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_kv_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * get_k_idxs()     const { return self_k_idxs; }
    ggml_tensor * get_v_idxs()     const { return self_v_idxs; }
    ggml_tensor * get_k_idxs_swa() const { return self_k_idxs_swa; }
    ggml_tensor * get_v_idxs_swa() const { return self_v_idxs_swa; }

    ggml_tensor * get_kq_mask()     const { return self_kq_mask_cnv; }
    ggml_tensor * get_kq_mask_swa() const { return self_kq_mask_swa_cnv; }

    ggml_tensor * self_k_idxs     = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs     = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]
    ggml_tensor * self_k_idxs_swa = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs_swa = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]

    ggml_tensor * self_kq_mask         = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_cnv     = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_swa     = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_swa_cnv = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]

    ggml_tensor * self_k_rot = nullptr;
    ggml_tensor * self_v_rot = nullptr;

    ggml_tensor * self_k_rot_swa = nullptr;
    ggml_tensor * self_v_rot_swa = nullptr;

    // TurboQuant V-mean tap (see llm_graph_input_attn_kv::self_vmean)
    ggml_tensor * self_vmean = nullptr;
    const std::vector<float> * turbo_vmean_data = nullptr;

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_iswa_context * mctx;
};

class llm_graph_input_attn_k_iswa : public llm_graph_input_i {
public:
    llm_graph_input_attn_k_iswa(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_iswa_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * get_k_idxs()     const { return self_k_idxs; }
    ggml_tensor * get_k_idxs_swa() const { return self_k_idxs_swa; }

    ggml_tensor * get_kq_mask()     const { return self_kq_mask_cnv; }
    ggml_tensor * get_kq_mask_swa() const { return self_kq_mask_swa_cnv; }

    ggml_tensor * self_k_idxs     = nullptr; // I64 [n_batch]
    ggml_tensor * self_k_idxs_swa = nullptr; // I64 [n_batch]

    ggml_tensor * self_kq_mask         = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_cnv     = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_swa     = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_swa_cnv = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]

    ggml_tensor * self_k_rot = nullptr;
    ggml_tensor * self_k_rot_swa = nullptr;

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_iswa_context * mctx;
};

// DSV4 raw graph inputs are SWA-only, but their mask may be stream-shaped
// so raw K can be concatenated with DSV4 compressed K in one attention op.
class llm_graph_input_dsv4_raw {
public:
    llm_graph_input_dsv4_raw(
            const llama_cparams & cparams,
            const llama_kv_cache_dsv4_raw_context * mctx) :
        cparams(cparams),
        mctx(mctx) {
    }

    void set_input(const llama_ubatch * ubatch);

    ggml_tensor * get_k_idxs() const { return self_k_idxs; }
    ggml_tensor * get_kq_mask() const { return self_kq_mask_cnv; }

    ggml_tensor * self_k_idxs = nullptr; // I64 [n_batch]

    ggml_tensor * self_kq_mask     = nullptr; // F32/F16 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_cnv = nullptr; //         [n_kv, n_batch/n_stream, 1, n_stream]

    ggml_tensor * self_k_rot = nullptr;

    const llama_cparams cparams;

    const llama_kv_cache_dsv4_raw_context * mctx;
};

class llm_graph_input_dsv4 : public llm_graph_input_i {
public:
    struct comp_input {
        ggml_tensor * state_pos        = nullptr; // I32 [n_state]
        ggml_tensor * state_persist_src_idxs = nullptr; // I32 [n_state_persist]
        ggml_tensor * state_persist_dst_idxs = nullptr; // I32 [n_state_persist]
        ggml_tensor * state_restore_src_idxs = nullptr; // I32 [n_state_restore]
        ggml_tensor * state_restore_dst_idxs = nullptr; // I32 [n_state_restore]
        ggml_tensor * state_snapshot_src_idxs = nullptr; // I32 [n_state_snapshot]
        ggml_tensor * state_snapshot_dst_idxs = nullptr; // I32 [n_state_snapshot]
        ggml_tensor * state_read_idxs  = nullptr; // I32 [ratio*n_state_write]
        ggml_tensor * state_write_idxs = nullptr; // I64 [n_state_write]
        ggml_tensor * state_write_pos  = nullptr; // I32 [n_state_write]

        ggml_tensor * kq_mask    = nullptr; // F32 [n_kv, n_batch/n_stream, 1, n_stream]

        ggml_tensor * k_rot      = nullptr;
    };

    llm_graph_input_dsv4(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_dsv4_raw> inp_raw,
            const llama_kv_cache_dsv4_context * mctx) :
        inp_raw(std::move(inp_raw)),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_dsv4() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    llm_graph_input_dsv4_raw * get_raw() const { return inp_raw.get(); }
    const comp_input & get_csa() const { return inp_csa; }
    const comp_input & get_hca() const { return inp_hca; }
    const comp_input & get_lid() const { return inp_lid; }

    std::unique_ptr<llm_graph_input_dsv4_raw> inp_raw;

    comp_input inp_csa;
    comp_input inp_hca;
    comp_input inp_lid;

    const llama_cparams cparams;

    const llama_kv_cache_dsv4_context * mctx;
};

class llm_graph_input_attn_cross : public llm_graph_input_i {
public:
    llm_graph_input_attn_cross(const llama_cross * cross) : cross(cross) {}
    ~llm_graph_input_attn_cross() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * get_kq_mask_cross() const { return cross_kq_mask_cnv; }

    ggml_tensor * cross_kq_mask     = nullptr; // F32/F16 [n_outputs_enc, n_batch, 1, 1]
    ggml_tensor * cross_kq_mask_cnv = nullptr; // F32/F16 [n_outputs_enc, n_batch, 1, 1]

    const llama_cross * cross = nullptr;
};

class llm_graph_input_mem_hybrid : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv> inp_attn,
            std::unique_ptr<llm_graph_input_rs>      inp_rs,
            const llama_memory_hybrid_context *      mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv> inp_attn;
    std::unique_ptr<llm_graph_input_rs>      inp_rs;

    llm_graph_input_attn_kv * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs      * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_context * mctx;
};

class llm_graph_input_mem_hybrid_k : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_k(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_k> inp_attn,
            std::unique_ptr<llm_graph_input_rs>      inp_rs,
            const llama_memory_hybrid_context *      mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_k() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_k> inp_attn;
    std::unique_ptr<llm_graph_input_rs>      inp_rs;

    llm_graph_input_attn_k * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs      * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_context * mctx;
};

class llm_graph_input_mem_hybrid_iswa : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_iswa(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn,
            std::unique_ptr<llm_graph_input_rs>          inp_rs,
            const llama_memory_hybrid_iswa_context *     mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn;
    std::unique_ptr<llm_graph_input_rs>          inp_rs;

    llm_graph_input_attn_kv_iswa * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs           * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_iswa_context * mctx;
};

// hybrid iswa memory with a per-head attention bias that depends on the distance from the query to the cell (Inkling)
class llm_graph_input_mem_hybrid_iswa_rel : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_iswa_rel(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn,
            std::unique_ptr<llm_graph_input_rs>          inp_rs,
            const llama_memory_hybrid_iswa_context *     mctx,
            uint32_t extent,
            uint32_t extent_swa) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        extent(extent),
        extent_swa(extent_swa),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_iswa_rel() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn;
    std::unique_ptr<llm_graph_input_rs>          inp_rs;

    llm_graph_input_attn_kv_iswa * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs           * get_recr() const { return inp_rs.get(); }

    // distance from the token to the cell, extent for the empty, future and more distant cells
    ggml_tensor * self_rel_pos     = nullptr; // I32 [n_kv,     n_batch]
    ggml_tensor * self_rel_pos_swa = nullptr; // I32 [n_kv_swa, n_batch]

    // compact 1D position inputs when masks and rel_pos matrices are generated via GGML_OP_KQ_MASK_POS
    ggml_tensor * self_q_pos     = nullptr; // I32 [n_tokens]
    ggml_tensor * self_k_pos     = nullptr; // I32 [n_kv]
    ggml_tensor * self_k_pos_swa = nullptr; // I32 [n_kv_swa]
    bool          use_pos_op     = false;

    const uint32_t extent;
    const uint32_t extent_swa;

    const llama_cparams cparams;

    const llama_memory_hybrid_iswa_context * mctx;
};

class llm_graph_input_sampling : public llm_graph_input_i {
public:
    llm_graph_input_sampling(std::map<llama_seq_id, llama_sampler *> samplers) :
        samplers(std::move(samplers)) { }
    virtual ~llm_graph_input_sampling() = default;

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    std::map<llama_seq_id, llama_sampler *> samplers;
};

//
// llm_graph_result
//

// these objects deliver the result from the graph build process back to the llama_context
// note that the input tensors created for the graph are referenced here - the goal is to be able to populate their
//   specific data, by calling the set_inputs() method
// along with the input tensors, the object also provides commonly used outputs tensors, such as logits, embeddings, etc.
//   these are used by the llama_context to extact the relevant data, based on the compute parameters

// callback that allows us to apply custom logic to each tensor (e.g. ggml-alloc, offloading, etc.)
using llm_graph_cb = std::function<void(const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il)>;

// Some graph shapes omit optional tensors but still pass them through naming callbacks.
void llm_graph_name_tensor(ggml_tensor * cur, const char * name, int il);

class llm_graph_result;

struct llm_graph_params {
    llm_arch arch = LLM_ARCH_UNKNOWN;

    llama_hparams hparams;
    llama_cparams cparams;

    llama_ubatch ubatch; // note: intentionally make a copy

    llm_graph_type gtype;

    ggml_backend_sched_t sched;
    ggml_backend_t backend_cpu;

    const llama_adapter_cvec          * cvec;
    const llama_adapter_loras_ordered * loras;
    const llama_memory_context_i * mctx;
    const llama_cross            * cross;
    const llama_hadamard_rotations * hadamard_rotations;
    const llama_hadamard_rotations * hadamard_inverses;
    const llama_tree_mask        * tree_mask = nullptr;

    // DDTree: tree-mode SSM buffers (parent_ids + persistent intermediates)
    ggml_tensor * tree_parent_ids = nullptr;
    const std::vector<ggml_tensor *> * tree_ssm_intermediates = nullptr;
    int tree_n_recurrent_layers = 0;

    const llama_prec_policy * prec_policy = nullptr;

    std::map<llama_seq_id, llama_sampler *> samplers;

    static bool samplers_equal(
          const std::map<llama_seq_id, llama_sampler *> & lhs,
          const std::map<llama_seq_id, llama_sampler *> & rhs) {
        if (lhs.size() != rhs.size()) {
            return false;
        }
        for (const auto & [seq_id, sampler] : lhs) {
            auto it = rhs.find(seq_id);
            if (it == rhs.end() || it->second != sampler) {
                return false;
            }
        }
        return true;
    }

    uint32_t n_outputs;

    llm_graph_cb cb;

    llm_graph_result * res;

    // The epoch/content key describe mutable selected-KV data. Layout key is
    // the graph identity; equal layout permits the bounded descriptor inputs
    // to be refreshed without rebuilding or recapturing the graph.
    uint64_t kv_attention_table_epoch = 0;
    uint64_t kv_attention_content_key = 0;
    uint64_t kv_attention_layout_key = 0;
    uint64_t kv_attention_representation_epoch = 0;
    uint64_t kv_attention_shape_epoch = 0;
    llama_kv_attention_execution_route kv_attention_route = llama_kv_attention_execution_route::dense;
    llama_kv_attention_operator_metadata kv_attention_metadata;
    std::shared_ptr<const llama_kv_attention_exact_graph_plan> kv_attention_exact_plan;
    llama_kv_attention_execution_metrics * kv_attention_metrics = nullptr;
    llama_kv_attention_telemetry * kv_attention_telemetry = nullptr;
    llama_kv_attention_packed_cache * kv_attention_packed_cache = nullptr;
    // Full causal coverage omits selector graph nodes. This is an internal
    // proven request property, never an API/user-selectable mode.
    bool kv_full_attention = false;

    // return true if the "other" params would result in a graph with the same topology as with the current params
    //   having the same topology allows us to reuse the graph in some cases
    bool allow_reuse(const llm_graph_params & other) const {
        if (kv_full_attention != other.kv_full_attention) return false;
        // first check the ubatch
        bool can_reuse_ubatch =
            ubatch.equal_seqs() == other.ubatch.equal_seqs() &&
            ubatch.n_tokens     == other.ubatch.n_tokens &&
            ubatch.n_seq_tokens == other.ubatch.n_seq_tokens &&
            ubatch.n_seqs       == other.ubatch.n_seqs &&
            ubatch.n_seqs_unq   == other.ubatch.n_seqs_unq &&
            ubatch.is_mixed()   == other.ubatch.is_mixed() &&
            (
                (!ubatch.token && !other.ubatch.token) ||
                (!ubatch.embd  && !other.ubatch.embd)  ||
                (ubatch.token && other.ubatch.token && ubatch.embd && other.ubatch.embd)
            );

        // when we split the batch using "equal_seqs" we have to verify that the participating sequences are the same
        //   the reason is because the set of attention streams would be different for different sequences
        if (can_reuse_ubatch && ubatch.equal_seqs()) {
            if (!ubatch.data) {
                // if the old ubatch does not own it's data, then we cannot guarantee that it is still alive, and
                //   therefore we cannot perform the sequence id check. normally should never happen
                can_reuse_ubatch = false;
            } else {
                for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                    can_reuse_ubatch &= ubatch.seq_id_unq[s] == other.ubatch.seq_id_unq[s];
                }
            }
        }

        if (!can_reuse_ubatch) {
            return false;
        }

        if (n_outputs != other.n_outputs) {
            return false;
        }

        if (!samplers_equal(samplers, other.samplers)) {
            return false;
        }

        if (samplers.size() > 0) {
            if (!ubatch.data || !other.ubatch.data) {
                return false;
            }

            // check that the outputs are the same for all samplers
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if (ubatch.output[i]    != other.ubatch.output[i] ||
                    ubatch.seq_id[i][0] != other.ubatch.seq_id[i][0]) {
                    return false;
                }
            }
        }

        // TODO: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448035248
        if (cparams.nextn_layer_offset != other.cparams.nextn_layer_offset) {
            return false;
        }

        return
            // a warmup graph routes every expert
            cparams.warmup                  == other.cparams.warmup                  &&
            cparams.embeddings              == other.cparams.embeddings              &&
            cparams.embeddings_nextn        == other.cparams.embeddings_nextn        &&
            cparams.embeddings_nextn_masked == other.cparams.embeddings_nextn_masked &&
            cparams.causal_attn             == other.cparams.causal_attn             &&
            cparams.fused_lid               == other.cparams.fused_lid               &&
            hparams.indexer_top_k           == other.hparams.indexer_top_k           &&
            cparams.n_rs_seq                == other.cparams.n_rs_seq                &&
            cparams.dflash_fused_inject     == other.cparams.dflash_fused_inject     &&
            cparams.dflash_oneg_stage       == other.cparams.dflash_oneg_stage       &&
            cparams.dflash_sample_temp      == other.cparams.dflash_sample_temp      &&
            cparams.dflash_inject_stage     == other.cparams.dflash_inject_stage     &&
            cparams.dflash_oneg_n_inject    == other.cparams.dflash_oneg_n_inject    &&
            cparams.dflash_argmax           == other.cparams.dflash_argmax           &&
            cparams.dflash_topk             == other.cparams.dflash_topk             &&
            cparams.dflash_n_emit           == other.cparams.dflash_n_emit           &&
            cparams.dflash_target_argmax_k  == other.cparams.dflash_target_argmax_k  &&
            cparams.dflash_target_mmq_batch == other.cparams.dflash_target_mmq_batch &&
            cparams.capture_stage           == other.cparams.capture_stage           &&
            cparams.mtp_chain_tok           == other.cparams.mtp_chain_tok           &&
            arch  == other.arch  &&
            gtype == other.gtype &&
            cvec  == other.cvec  &&
            loras == other.loras &&
            cross == other.cross &&
            kv_attention_layout_key == other.kv_attention_layout_key &&
            kv_attention_representation_epoch == other.kv_attention_representation_epoch &&
            kv_attention_shape_epoch == other.kv_attention_shape_epoch &&
            kv_attention_route == other.kv_attention_route &&
            kv_attention_exact_plan.get() == other.kv_attention_exact_plan.get() &&
            kv_attention_telemetry == other.kv_attention_telemetry &&
            hadamard_rotations == other.hadamard_rotations &&
            hadamard_inverses == other.hadamard_inverses &&
            (tree_parent_ids != nullptr) == (other.tree_parent_ids != nullptr);
    }
};

struct llm_graph_fused_node {
    llm_fused_op op;
    ggml_tensor * tensor;
    int il;
};

class llm_graph_result {
public:
    llm_graph_result(int64_t max_nodes);

    virtual ~llm_graph_result() = default;

    ggml_tensor * get_inp_tokens()  const { return t_inp_tokens; }
    ggml_tensor * get_logits()      const { return t_logits; }
    ggml_tensor * get_embd()        const { return t_embd; }
    ggml_tensor * get_embd_pooled() const { return t_embd_pooled; }
    ggml_tensor * get_h_nextn()     const { return t_h_nextn; }

    ggml_tensor * get_layer_inp(int il) const { return t_layer_inp[il]; }

    ggml_cgraph  * get_gf()  const { return gf; }
    ggml_context * get_ctx() const { return ctx_compute.get(); }

    int64_t get_max_nodes() const;

    void reset();

    void set_inputs(const llama_ubatch * ubatch, int32_t mtp_host_hidden_row = -2);
    void set_outputs(const llm_graph_params & params);

    // try to update the existing graph result using the new graph parameters in order to reuse it
    // this can only be done if we determine that the resulting graph using the new graph parameters
    //   would be identical to the existing graph. in that case, we simply have to update the memory
    //   contexts of the input tensors of the graph and we can reuse it for another computation
    // return true if the graph was updated and can be reused
    bool can_reuse(const llm_graph_params & params);

    llm_graph_input_i * add_input(llm_graph_input_ptr input);

    void add_fused_node(llm_graph_fused_node result);

    const std::vector<llm_graph_fused_node> & get_fused_nodes() const { return fused_nodes; }

    void set_params(const llm_graph_params & params);

    // important graph nodes
    ggml_tensor * t_inp_tokens  = nullptr;
    ggml_tensor * t_inp_embd    = nullptr; // [n_embd_inp, n_tokens]
    ggml_tensor * t_logits      = nullptr;
    // Optional I32 token ids for a compact logits domain. Backend samplers
    // preserve these ids while filtering/sampling instead of treating compact
    // row indices as vocabulary ids.
    ggml_tensor * t_logits_candidates = nullptr;
    ggml_tensor * t_logits_argmax = nullptr; // [n_tokens] int32, GPU argmax of logits
    // DFlash2 proposal payload, present only for stochastic selector sampling.
    ggml_tensor * t_dflash_candidate_ids = nullptr; // I32 [K, steps, blocks]
    ggml_tensor * t_dflash_q_rows        = nullptr; // F32 [K, steps, blocks]
    ggml_tensor * t_embd        = nullptr;
    ggml_tensor * t_embd_pooled = nullptr;
    ggml_tensor * t_h_nextn     = nullptr; // [n_embd, n_outputs] hidden state before final output norm

    std::vector<ggml_tensor *> t_layer_inp;

    std::vector<ggml_tensor *> t_sampled;
    std::vector<ggml_tensor *> t_sampled_probs;
    std::vector<ggml_tensor *> t_sampled_logits;
    std::vector<ggml_tensor *> t_candidates;

    // DFlash: captured per-layer hidden states (set by target model graph builder)
    // DFlash hidden state capture moved to eval callback (dflash_eval_callback)

    std::vector<llm_graph_input_ptr> inputs;
    std::vector<llm_graph_fused_node> fused_nodes;

    ggml_context_ptr ctx_compute;

    // memory buffers used to evaluate the model
    std::vector<uint8_t> buf_compute_meta;

    ggml_cgraph * gf;

    int64_t max_nodes;

private:
    // keep a copy of the previous graph parameters
    // we will use this to determine whether the graph can be reused by comparing them with the new parameters
    // note: these are updated after constructing the new graph
    llm_graph_params params;

    // memory context's VBR tier-flip epoch at build; can_reuse fences on it (in-place tier
    // flips rewrite the cache tensors' type/strides under this graph's baked views)
    uint64_t vbr_epoch = 0;
    llama_kv_attention_view::graph_fence kv_attention_fence;

    // env: LLAMA_GRAPH_RESULT_DEBUG
    int debug = 0;
};

// True when every requested output row belongs only to sequences with an
// attached backend sampler. A compact logits tensor is safe only in this case;
// otherwise at least one caller still needs dense raw logits.
bool llm_graph_all_outputs_have_samplers(
        const llama_ubatch & ubatch,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
        bool require_candidate_support = false);

using llm_graph_result_ptr = std::unique_ptr<llm_graph_result>;

//
// llm_graph_context
//

// used in build_rs to properly order writes and avoid unnecessary copies
using llm_graph_get_rows_fn = std::function<ggml_tensor * (ggml_context *, ggml_tensor * states, ggml_tensor * ids)>;

struct llm_graph_qkv {
    ggml_tensor * q; // [n_embd_head, n_head,    n_tokens]
    ggml_tensor * k; // [n_embd_head, n_head_kv, n_tokens]
    ggml_tensor * v; // [n_embd_head, n_head_kv, n_tokens]
};

struct llm_graph_context {
    const llm_graph_type gtype;
    const llm_arch arch;

    const llama_hparams & hparams;
    const llama_cparams & cparams;
    const llama_ubatch  & ubatch;

    const int64_t n_embd;
    const int64_t n_layer;
    const int64_t n_layer_nextn;
    const int64_t n_rot;
    const int64_t n_ctx;       // user-specified context size (can be different from n_ctx_train)
    const int64_t n_head;
    const int64_t n_head_kv;
    const int64_t n_embd_head_k;
    const int64_t n_embd_k_gqa;
    const int64_t n_embd_head_v;
    const int64_t n_embd_v_gqa;
    const int64_t n_expert;
    const int64_t n_expert_used;

    const float freq_base;
    const float freq_scale;
    const float ext_factor;
    const float attn_factor;
    const float beta_fast;
    const float beta_slow;
    const float norm_eps;
    const float norm_rms_eps;

    const int64_t n_tokens;
    const int64_t n_outputs;
    const int32_t n_ctx_orig; // yarn

    const enum llama_pooling_type pooling_type;
    const enum llama_rope_type    rope_type;

    ggml_backend_sched_t sched;

    ggml_backend_t backend_cpu; // TODO: needed by build_attn_mha, figure out a way to remove?

    const llama_adapter_cvec          * cvec;
    const llama_adapter_loras_ordered * loras;
    const llama_memory_context_i * mctx;
    const llama_cross            * cross;
    const llama_hadamard_rotations * hadamard_rotations;
    const llama_hadamard_rotations * hadamard_inverses;
    const llama_tree_mask        * tree_mask;

    // Share only within this graph, with the complete transform in the key.
    using hadamard_input_key = std::tuple<ggml_tensor *, ggml_tensor *, ggml_tensor *, int64_t, int64_t, int64_t>;
    mutable std::map<hadamard_input_key, ggml_tensor *> hadamard_inputs;
    mutable std::map<std::pair<ggml_tensor *, ggml_tensor *>, ggml_tensor *> segmented_inputs;
    // Per-graph scatter results keyed by both the visibility mask and the exact row selection.
    mutable std::map<std::pair<ggml_tensor *, ggml_tensor *>, ggml_tensor *> lid_masks;
    const llama_expert_banks * expert_banks = nullptr;

    // DDTree: tree-mode SSM buffers
    ggml_tensor * tree_parent_ids = nullptr;
    const std::vector<ggml_tensor *> * tree_ssm_intermediates = nullptr;
    int tree_n_recurrent_layers = 0;

    const llama_kv_attention_operator_metadata & kv_attention_metadata;
    const llama_kv_attention_execution_route kv_attention_route;
    const std::shared_ptr<const llama_kv_attention_exact_graph_plan> kv_attention_exact_plan;
    llama_kv_attention_execution_metrics * const kv_attention_metrics;
    llama_kv_attention_telemetry * const kv_attention_telemetry;
    llama_kv_attention_packed_cache * const kv_attention_packed_cache;
    const llama_prec_policy * prec_policy;

    std::map<llama_seq_id, llama_sampler *> samplers;

    const llm_graph_cb & cb_func;

    llm_graph_result * res;

    ggml_context * ctx0 = nullptr;
    ggml_cgraph  * gf   = nullptr;

    llm_graph_context(const llm_graph_params & params);
    virtual ~llm_graph_context() = default;

    void cb(ggml_tensor * cur, const char * name, int il) const;

    // true when the last layer must be narrowed to the output rows before the nextn hidden state is captured
    bool crop_before_nextn(const ggml_tensor * inp_out_ids) const {
        return inp_out_ids != nullptr && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked);
    }

    // true when the nextn hidden state must be narrowed to the output rows after it is captured
    bool crop_after_nextn(const ggml_tensor * inp_out_ids) const {
        return inp_out_ids != nullptr && cparams.embeddings_nextn && !cparams.embeddings_nextn_masked;
    }

    //
    // common
    //

    ggml_tensor * build_cvec(
             ggml_tensor * cur,
                     int   il) const;

    ggml_tensor * build_hadamard_input(ggml_tensor * w, ggml_tensor * cur) const;

    // do mat_mul, while optionally apply lora and per-tensor scale
    ggml_tensor * build_lora_mm(
              ggml_tensor * w,
              ggml_tensor * cur,
              ggml_tensor * w_s = nullptr,
              ggml_tensor * in_s = nullptr,
              ggml_prec     prec = GGML_PREC_DEFAULT) const;

    // FR-Spec draft-vocab head: map logits over d2t's draft rows back to the target vocab
    ggml_tensor * build_d2t_logits(
              ggml_tensor * cur,
              ggml_tensor * d2t,
                  int64_t   n_vocab) const;

    // MTP greedy draft chain tail: write the drafted token, its top-10 confidence and the next
    // hidden row back to the device stages (tok is the argmax, remapped by the caller if needed)
    void build_mtp_chain_out(
              ggml_cgraph * gf,
              ggml_tensor * logits,
              ggml_tensor * tok,
              ggml_tensor * h_next) const;

    // do mat_mul_id, while optionally apply lora and per-expert scale
    ggml_tensor * build_lora_mm_id(
              ggml_tensor * w,   // ggml_tensor * as
              ggml_tensor * cur, // ggml_tensor * b
              ggml_tensor * ids,
              ggml_tensor * w_s = nullptr,
              ggml_tensor * w_in_s = nullptr) const;

    ggml_tensor * build_norm(
             ggml_tensor * cur,
             ggml_tensor * mw,
             ggml_tensor * mb,
           llm_norm_type   type,
                     int   il) const;


    // compute Q, K, V projections with optional bias and reshape
    // supports both fused wqkv and separate wq/wk/wv paths
    llm_graph_qkv build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const;

    // Set reshape to false to return contiguous projections before clamp/reshape.
    llm_graph_qkv build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head_q,
                  int64_t   n_head_q,
                  int64_t   n_embd_head_k,
                  int64_t   n_head_k,
                  int64_t   n_embd_head_v,
                  int64_t   n_head_v,
                      int   il,
                     bool   reshape = true) const;

    ggml_tensor * build_ffn(
             ggml_tensor * cur,
             ggml_tensor * up,
             ggml_tensor * up_b,
             ggml_tensor * up_s,
             ggml_tensor * gate,
             ggml_tensor * gate_b,
             ggml_tensor * gate_s,
             ggml_tensor * down,
             ggml_tensor * down_b,
             ggml_tensor * down_s,
             ggml_tensor * act_scales,
         llm_ffn_op_type   type_op,
       llm_ffn_gate_type   type_gate,
                     int   il,
             ggml_tensor * up_in_s = nullptr,
             ggml_tensor * gate_in_s = nullptr,
             ggml_tensor * down_in_s = nullptr) const;

    // build MoE FFN without bias tensors
    ggml_tensor * build_moe_ffn(
             ggml_tensor * cur,
             ggml_tensor * gate_inp,
             ggml_tensor * up_exps,
             ggml_tensor * gate_exps,
             ggml_tensor * down_exps,
             ggml_tensor * exp_probs_b,
                 int64_t   n_expert,
                 int64_t   n_expert_used,
         llm_ffn_op_type   type_op,
                    bool   norm_w,
                   float   w_scale,
            llama_expert_gating_func_type gating_op,
                     int   il,
             ggml_tensor * probs_in = nullptr,
             ggml_tensor * gate_up_exps = nullptr,
             ggml_tensor * up_exps_s = nullptr,
             ggml_tensor * gate_exps_s = nullptr,
             ggml_tensor * down_exps_s = nullptr,
             ggml_tensor * selected_experts_in = nullptr,
             ggml_tensor * up_exps_in_s = nullptr,
             ggml_tensor * gate_exps_in_s = nullptr,
             ggml_tensor * down_exps_in_s = nullptr) const;

    ggml_tensor * build_moe_ffn(
             ggml_tensor * cur,
             ggml_tensor * gate_inp,
             ggml_tensor * gate_inp_b,
             ggml_tensor * up_exps,
             ggml_tensor * up_exps_b,
             ggml_tensor * gate_exps,
             ggml_tensor * gate_exps_b,
             ggml_tensor * down_exps,
             ggml_tensor * down_exps_b,
             ggml_tensor * exp_probs_b,
                 int64_t   n_expert,
                 int64_t   n_expert_used,
         llm_ffn_op_type   type_op,
                    bool   norm_w,
                   float   w_scale,
            llama_expert_gating_func_type gating_op,
                     int   il,
             ggml_tensor * probs_in = nullptr,
             ggml_tensor * gate_up_exps = nullptr,
             ggml_tensor * gate_up_exps_b = nullptr,
             ggml_tensor * up_exps_s = nullptr,
             ggml_tensor * gate_exps_s = nullptr,
             ggml_tensor * down_exps_s = nullptr,
             ggml_tensor * selected_experts_in = nullptr,
             ggml_tensor * up_exps_in_s = nullptr,
             ggml_tensor * gate_exps_in_s = nullptr,
             ggml_tensor * down_exps_in_s = nullptr) const;

    //
    // inputs
    //

    // tok_scale applies only to token rows, never caller-provided media embeddings.
    ggml_tensor * build_inp_embd(ggml_tensor * tok_embd, float tok_scale = 1.0f, bool tok_bf16 = false) const;
    ggml_tensor * build_get_rows_embd(ggml_tensor * tok_embd, ggml_tensor * tokens) const;
    ggml_tensor * build_inp_pos() const;
    ggml_tensor * build_inp_attn_scale() const;
    ggml_tensor * build_inp_out_ids() const;
    ggml_tensor * build_inp_mean() const;
    ggml_tensor * build_inp_cls() const;

    ggml_tensor * build_inp_cross_embd() const;
    ggml_tensor * build_inp_pos_bucket_enc() const;
    ggml_tensor * build_inp_pos_bucket_dec() const;
    ggml_tensor * build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const;

    //
    // attention
    //

    // Score each key by summing signed, pre-scaled weights times rectified head dots.
    // The model supplies the projections, rotations and visibility bias.
    ggml_tensor * build_lid_score(
            ggml_tensor * q,       // [D, H, T, S]
            ggml_tensor * k,       // [D, 1, N, S]
            ggml_tensor * weights, // [H, T, 1, S]
            ggml_tensor * mask,    // [N, T, 1, S] or broadcast over streams
                    int   il,
                   bool   allow_fused = true) const;

    // Token DSA only. The caller has already written this layer's index keys.
    // A null result means the budget covers every row of the attention mask.
    ggml_tensor * build_dsa_top_k(
            const llm_graph_input_attn_k_dsa * inp,
            ggml_tensor * q,
            ggml_tensor * weights,
                    int   il) const;

    // Scatter unique, stream-local top-k rows, then apply the original visibility mask.
    ggml_tensor * build_lid_mask(ggml_tensor * mask, ggml_tensor * top_k) const;

    ggml_tensor * build_attn_mha(
            ggml_tensor * q,       // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k,       // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v,       // [n_embd_head_v, n_head_v, n_tokens] (v_trans = false)
            ggml_tensor * kq_b,
            ggml_tensor * kq_mask,
            ggml_tensor * sinks,   // [n_head_q]
            ggml_tensor * v_mla,   // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                int64_t   n_kv_max,
            float   kq_scale,
            int   il,
            bool  sparse_mask = false,
            ggml_tensor * bias_idxs = nullptr) const;

    // Restore an attention result from the representation used by the V cache.
    // Turbo V is stored in the rotated domain and must use the Turbo inverse WHT;
    // ordinary quantized V uses the optional upstream Hadamard rotation instead.
    ggml_tensor * build_attn_v_unrotate(
            ggml_tensor * cur,
            ggml_tensor * v,
            ggml_tensor * v_rot,
            ggml_tensor * vmean,
                    int   il) const;

    llm_graph_input_attn_no_cache * build_attn_inp_no_cache() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_no_cache * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_kv * build_attn_inp_kv() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_kv * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v] // TODO: remove
                  float   kq_scale,
                    int   il,
            ggml_tensor * wo_in_s = nullptr,
                   bool   kv_only = false) const;

    llm_graph_input_attn_k  * build_attn_inp_k() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_k * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_k_dsa * build_attn_inp_k_dsa() const;

    llm_graph_input_attn_k_dsa_iswa * build_attn_inp_k_dsa_iswa() const;

    llm_graph_input_attn_kv_msa * build_attn_inp_kv_msa(bool msa_enabled) const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_k_dsa * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
            ggml_tensor * top_k, // [n_indexer_top_k, n_tokens]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_kv_iswa * build_attn_inp_kv_iswa() const;

    llm_graph_input_dsv4 * build_inp_dsv4() const;

    // note: if k_cur or v_cur are not provided, they will not be stored in the memory
    ggml_tensor * build_attn(
            llm_graph_input_attn_kv_iswa * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens] optional
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens] optional
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_k_iswa * build_attn_inp_k_iswa() const;

    // note: if k_cur is not provided, it will not be stored in the memory
    // note: the K cache is used as V (MLA-style attention)
    ggml_tensor * build_attn(
            llm_graph_input_attn_k_iswa * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens] optional
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens] optional
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_cross * build_attn_inp_cross() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_cross * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    //
    // recurrent
    //

    // TODO: move this implementation to llama_memory_recurrent.
    //       this is analogous to llama_kv_cache::cpy_k / cpy_v
    //       when moving, avoid passing `ggml_cgraph` - only pass `ggml_context`. would likely need to split the
    //         implementation in 2 separate methods. the goal is to avoid calling `ggml_build_forward_expand` in
    //         `llama_memory_recurrent`
    ggml_tensor * build_rs(
            ggml_tensor * s,
            ggml_tensor * state_copy,
            ggml_tensor * state_copy_main,
                int32_t   state_size,
                int32_t   n_seqs,
               uint32_t   n_rs,
               uint32_t   rs_head,
               uint32_t   rs_size,
                int32_t   rs_zero,
            const llm_graph_get_rows_fn & get_state_rows = nullptr) const;

    llm_graph_input_rs * build_rs_inp() const;

    ggml_tensor * build_rs(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
                int32_t   state_size,
                int32_t   n_seqs,
            const llm_graph_get_rows_fn & get_state_rows = nullptr) const;

    // Like build_rs, but returns a plain view of the state slot when the gather is a
    // contiguous identity (steady-state recurrent decode), skipping the get_rows copy.
    // Falls back to build_rs whenever a real copy/zero/reorder is required.
    ggml_tensor * build_rs_in(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
                int32_t   state_size,
                int32_t   n_seqs) const;

    void build_conv_state_store(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
            ggml_tensor * conv_x,
                int64_t   n_cols,
                 size_t   offs) const;

    ggml_tensor * build_rwkv_token_shift_load(
        llm_graph_input_rs * inp,
        const llama_ubatch & ubatch,
                       int   il) const;

    ggml_tensor * build_rwkv_token_shift_store(
             ggml_tensor * token_shift,
      const llama_ubatch & ubatch,
                     int   il) const;
    //
    // hybrid
    //

    llm_graph_input_mem_hybrid * build_inp_mem_hybrid(bool native_sparse_mask = false) const;
    llm_graph_input_mem_hybrid_k * build_inp_mem_hybrid_k() const;

    llm_graph_input_mem_hybrid_iswa * build_inp_mem_hybrid_iswa() const;

    // extent, extent_swa: the distance that the bias tables of the full and the SWA layers stop at
    llm_graph_input_mem_hybrid_iswa_rel * build_inp_mem_hybrid_iswa_rel(
            uint32_t extent,
            uint32_t extent_swa) const;

    // bias is indexed by distance (self_rel_pos / self_rel_pos_swa) and added to the KQ mask after KQ scaling
    ggml_tensor * build_attn(
            llm_graph_input_mem_hybrid_iswa_rel * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * bias,  // [extent + 1, n_head_q, n_tokens]
            ggml_tensor * sinks, // [n_head_q]
                  float   kq_scale,
                    int   il) const;

    //
    // pooling
    //

    void build_pooling(
            ggml_tensor * cls,
            ggml_tensor * cls_b,
            ggml_tensor * cls_out,
            ggml_tensor * cls_out_b,
            ggml_tensor * cls_norm) const;

    //
    // sampling (backend sampling)
    //

    void build_sampling() const;

    //
    // dense (out)
    //

    void build_dense_out(
            ggml_tensor * dense_2,
            ggml_tensor * dense_2_b,
            ggml_tensor * dense_3) const;
};

// TODO: better name
int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional);
