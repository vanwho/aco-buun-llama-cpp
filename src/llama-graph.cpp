#include "llama-graph.h"

#include "ggml-turbo-meansub.h"
#include "../ggml/src/ggml-backend-moe-cache.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-routing.h"
#include "llama-batch.h"
#include "llama-context.h"
#include "llama-cparams.h"
#include "llama-sampler.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-kv-attention-telemetry.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"

#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>

llm_graph_input_attn_kv::~llm_graph_input_attn_kv() {
    // Transient packed staging is owned by this graph's ggml context and is
    // reclaimed with the graph after the scheduler completion boundary.
}

#include <cassert>
#include <typeinfo>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <limits>
#include <sstream>

#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

// Page-mass observation uses a different CUDA consumer plus auxiliary scratch.
// It must never silently change a production timing/MTP run just because
// ordinary telemetry was enabled. Opt in explicitly, only for small diagnostics.
static bool diagnostic_page_mass_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("LLAMA_KV_PAGER_DIAGNOSTIC_PAGE_MASS");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

static bool build_paged_row_lookup(
        const std::vector<ggml_flash_attn_ext_paged_turbo4_page> & pages,
        uint32_t active_page_count, uint32_t row_capacity,
        std::vector<ggml_flash_attn_ext_paged_turbo4_row_lookup> & output) {
    const ggml_flash_attn_ext_paged_turbo4_row_lookup invalid = {
        UINT32_MAX, UINT32_MAX };
    try {
        output.assign(row_capacity, invalid);
        if (active_page_count == 0 || active_page_count > pages.size()) {
            return false;
        }
        for (uint32_t page_index = 0; page_index < active_page_count; ++page_index) {
            const auto & page = pages[page_index];
            if (page.row_count == 0 || page.compact_row_begin > row_capacity ||
                    page.row_count > row_capacity - page.compact_row_begin) {
                return false;
            }
            for (uint32_t page_row = 0; page_row < page.row_count; ++page_row) {
                output[page.compact_row_begin + page_row] = { page_index, page_row };
            }
        }
        return true;
    } catch (...) {
        output.clear();
        return false;
    }
}

static bool paged_row_lookup_equal(
        const std::vector<ggml_flash_attn_ext_paged_turbo4_row_lookup> & lhs,
        const std::vector<ggml_flash_attn_ext_paged_turbo4_row_lookup> & rhs) {
    return lhs.size() == rhs.size() && std::equal(lhs.begin(), lhs.end(), rhs.begin(),
        [](const auto & a, const auto & b) {
            return a.page_index == b.page_index && a.page_row == b.page_row;
        });
}

static bool is_dynamic_fp8_bf16_channel_scale(
        const ggml_tensor * weight, const ggml_tensor * scale, const ggml_tensor * input_scale) {
    return weight && scale && input_scale && weight->type == GGML_TYPE_F8_E4M3 &&
        scale->type == GGML_TYPE_BF16 && scale->ne[0] == weight->ne[1] &&
        ggml_nelements(scale) == weight->ne[1] && ggml_is_contiguous(scale) &&
        input_scale->type == GGML_TYPE_I32 && ggml_nelements(input_scale) == 1;
}

// TurboQuant V-mean tap (TorQuant Prop 3.5). The CUDA encode path subtracts per-layer raw V
// means (TURBO_VMEAN_SUB, PFH1 dump, V slab); attention weights sum to 1, so the weighted sum
// of centered V reconstructions equals (output - mu_V) — ONE broadcast add after the graph's
// inverse WHT restores exactness. This builds the GQA-expanded, head-padded host table
// [pdim, n_layer] once; layers with insufficient calibration rows stay zero (no-op).
static const std::vector<float> * turbo_vmean_table(
        const llama_hparams & hparams,
        const std::vector<llama_turbo_meansub_ref> & refs,
        int64_t & pdim_out) {
    struct cache_key {
        std::vector<int64_t> fields;
        bool operator<(const cache_key & other) const { return fields < other.fields; }
    };
    struct cache_entry {
        std::vector<float> tab;
        int64_t pdim = 0;
        int state = 0; // 0 = uninit, 1 = loaded, -1 = absent/failed
    };
    cache_key key;
    key.fields.reserve((size_t) hparams.n_layer_all * 6);
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const llama_turbo_meansub_ref ref = il < refs.size() ? refs[il] : llama_turbo_meansub_ref{};
        key.fields.push_back(ref.model_id);
        key.fields.push_back(ref.layer);
        key.fields.push_back(hparams.n_embd_head_v(il));
        key.fields.push_back(ref.v_head_stride);
        key.fields.push_back(hparams.n_head(il));
        key.fields.push_back(hparams.n_head_kv(il));
    }

    static std::map<cache_key, cache_entry> cache;
    static std::mutex cache_mutex;
    std::lock_guard<std::mutex> lock(cache_mutex);
    cache_entry & entry = cache[key];

    if (entry.state == 0) {
        entry.state = -1;

        // TURBO_VMEAN_SUB is one dense experimental slab. Without it, each logical layer resolves
        // its immutable baked slab independently; a shared-KV drafter can therefore restore the
        // target-owned row while leaving its own local rows tied to the draft model.
        std::vector<float> override_mu; // [override_l * override_c], dead layers = 0
        size_t override_l = 0, override_c = 0;

        if (getenv("TURBO_MEANSUB_OFF")) {   // explicit disable (A/B + opt-out)
            pdim_out = entry.pdim;
            return nullptr;
        }
        const char * path = getenv("TURBO_VMEAN_SUB");
        const bool override_requested = path && path[0];
        if (override_requested) {
            FILE * f = fopen(path, "rb");
            if (!f) {
                fprintf(stderr, "VMEAN tap: cannot open %s\n", path);
            } else {
                int32_t hdr[4] = {0, 0, 0, 0};
                bool ok = fread(hdr, sizeof(int32_t), 4, f) == 4 &&
                        hdr[0] == 0x50464831 && hdr[1] == 2 &&
                        hdr[2] == GGML_TURBO_MEANSUB_MAX_L &&
                        hdr[3] == GGML_TURBO_MEANSUB_MAX_C;
                override_l = ok ? (size_t) hdr[2] : 0;
                override_c = ok ? (size_t) hdr[3] : 0;
                const size_t nk = override_l * override_c;
                std::vector<float>   sums(nk);
                std::vector<int32_t> cnts(2 * override_l);
                // file layout: hdr | sums[2][L][C] | sqs[2][L][C] | cnts[2][L]; V slab = second
                ok = ok && nk > 0 &&
                     fseek(f, (long) (16 + nk * sizeof(float)), SEEK_SET) == 0 &&
                     fread(sums.data(), sizeof(float), nk, f) == nk &&
                     fseek(f, (long) (16 + 4 * nk * sizeof(float)), SEEK_SET) == 0 &&
                     fread(cnts.data(), sizeof(int32_t), 2 * override_l, f) == 2 * override_l;
                fclose(f);
                if (!ok) {
                    fprintf(stderr, "VMEAN tap: bad/short PFH1 file %s\n", path);
                    override_l = override_c = 0;
                } else {
                    override_mu.assign(nk, 0.0f);
                    for (size_t l = 0; l < override_l; l++) {
                        const int32_t c = cnts[override_l + l];   // V slab counts
                        if (c < 100) continue;
                        for (size_t j = 0; j < override_c; j++) {
                            override_mu[l * override_c + j] = sums[l * override_c + j] / c;
                        }
                    }
                }
            }
        }

        int64_t w = 0;
        for (uint32_t il = 0; il < hparams.n_layer_all && il < refs.size(); il++) {
            w = std::max(w, (int64_t) refs[il].v_head_stride * hparams.n_head(il));
        }
        int live = 0;
        if (w > 0) {
            entry.tab.assign((size_t) w * hparams.n_layer_all, 0.0f);
            for (uint32_t il = 0; il < hparams.n_layer_all; il++) {
                const llama_turbo_meansub_ref ref = il < refs.size() ? refs[il] : llama_turbo_meansub_ref{};
                if (ref.layer < 0) continue;

                const float * mu = nullptr;
                size_t max_l = 0, max_c = 0;
                if (override_requested) {
                    if (override_mu.empty()) continue;
                    mu = override_mu.data();
                    max_l = override_l;
                    max_c = override_c;
                } else {
                    int bL = 0, bC = 0, blive = 0;
                    mu = ggml_turbo_meansub_table(ref.model_id, 1, &bL, &bC, &blive);
                    if (!mu || blive <= 0) continue;
                    max_l = (size_t) bL;
                    max_c = (size_t) bC;
                }
                if ((size_t) ref.layer >= max_l) continue;

                const int64_t hd  = hparams.n_embd_head_v(il);
                const int64_t nh  = hparams.n_head(il);
                const int64_t nkv = hparams.n_head_kv(il);
                if (hd <= 0 || nh <= 0 || nkv <= 0 || nh % nkv != 0) continue;
                // Narrower layers (e.g. SWA vs global widths) occupy a prefix of the pdim-wide row.
                // The encoder's mean rows use the cache's V head stride, as do the rows here.
                const int64_t phd = ref.v_head_stride;
                if (phd < hd || (int64_t) max_c < nkv * phd) continue;
                const float * src = mu + (size_t) ref.layer * max_c;
                bool any = false;
                for (int64_t j = 0; j < nkv * phd && !any; j++) {
                    if (src[j] != 0.0f) any = true;
                }
                if (!any) continue;
                live++;
                for (int64_t qh = 0; qh < nh; qh++) {
                    const int64_t kvh = qh / (nh / nkv);
                    for (int64_t d = 0; d < hd; d++) {
                        entry.tab[(size_t) il * w + qh * phd + d] = src[kvh * phd + d];
                    }
                }
            }
        }
        if (live > 0) {
            entry.pdim = w;
            entry.state = 1;
            fprintf(stderr, "VMEAN tap: graph add armed, %d live layers (pdim %lld)\n",
                    live, (long long) w);
        } else {
            fprintf(stderr, "VMEAN tap: no live V layers — add disabled\n");
        }
    }
    pdim_out = entry.pdim;
    return entry.state == 1 ? &entry.tab : nullptr;
}

// turbo KV pads every head to a multiple of 128: crop the attention output back to the model's V head width
static ggml_tensor * crop_padded_attn_heads(ggml_context * ctx, ggml_tensor * cur, int64_t n_head, int64_t head_v) {
    const int64_t head_out = cur->ne[0] / n_head;
    if (head_out <= head_v) {
        return cur;
    }
    const int64_t n_tok = cur->ne[1];
    cur = ggml_reshape_3d(ctx, cur, head_out, n_head, n_tok);
    cur = ggml_view_3d(ctx, cur, head_v, n_head, n_tok, cur->nb[1], cur->nb[2], 0);
    return ggml_cont_2d(ctx, cur, head_v * n_head, n_tok);
}

static bool turbo_ragged_v_rotated_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char * e = getenv("TURBO_RAGGED_V_ROTATED");
        enabled = (e && atoi(e) != 0) ? 1 : 0;
    }
    return enabled != 0;
}

// Fill the self_vmean input tensor. MUST be called from EVERY set_input path that owns an
// attention input — including the mem-hybrid wrappers, which forward aux fields manually
// and do NOT call the inner attention input's set_input.
static void turbo_vmean_fill(ggml_tensor * t, const std::vector<float> * data) {
    if (!t || !t->buffer || !data) {
        return;
    }
    GGML_ASSERT(ggml_backend_buffer_is_host(t->buffer));
    memcpy(t->data, data->data(), ggml_nbytes(t));
}

static std::vector<llama_turbo_meansub_ref> turbo_vmean_refs(
        const llama_hparams & hparams,
        const llama_kv_cache_context * mctx) {
    std::vector<llama_turbo_meansub_ref> refs(hparams.n_layer_all);
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        refs[il] = mctx->get_turbo_meansub_ref(il);
    }
    return refs;
}

static std::vector<llama_turbo_meansub_ref> turbo_vmean_refs(
        const llama_hparams & hparams,
        const llama_kv_cache_iswa_context * mctx) {
    std::vector<llama_turbo_meansub_ref> refs(hparams.n_layer_all);
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        refs[il] = mctx->get_base()->get_turbo_meansub_ref(il);
        if (refs[il].layer < 0) {
            refs[il] = mctx->get_swa()->get_turbo_meansub_ref(il);
        }
    }
    return refs;
}

// dedup helpers

static ggml_tensor * build_attn_inp_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        uint32_t selected_n_kv = 0) {
    const auto n_kv     = selected_n_kv != 0 ? selected_n_kv : mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    // flash attention requires an f16 mask
    const auto type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool can_reuse_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        uint32_t selected_n_kv = 0) {
    const auto n_kv     = selected_n_kv != 0 ? selected_n_kv : mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

// impl

static bool graph_input_allocated(const ggml_tensor * tensor) {
    return tensor != nullptr && tensor->buffer != nullptr;
}

void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    if (ubatch->token && graph_input_allocated(tokens)) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    }

    if (ubatch->embd && graph_input_allocated(embd) && !ubatch->is_mixed()) {
        GGML_ASSERT(n_embd == embd->ne[0]);

        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }

    if (ubatch->is_mixed() && embd) {
        GGML_ASSERT(mixed_tokens && mixed_slots && mixed_embd && "mixed token/embd ubatch is not supported here");

        std::vector<int32_t> ids;
        std::vector<int64_t> slots;
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            if (!ubatch->type[i]) {
                ids.push_back(ubatch->token[i]);
                slots.push_back(i);
            }
        }
        GGML_ASSERT((int64_t) ids.size() == mixed_tokens->ne[0]);
        GGML_ASSERT(n_embd == mixed_embd->ne[0]);

        ggml_backend_tensor_set(mixed_tokens, ids.data(),    0, ggml_nbytes(mixed_tokens));
        ggml_backend_tensor_set(mixed_slots,  slots.data(),  0, ggml_nbytes(mixed_slots));
        ggml_backend_tensor_set(mixed_embd,   ubatch->embd,  0, ggml_nbytes(mixed_embd));
    }

    if (scale_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        std::vector<float> data(n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[i]);
            data[i] = is_embd ? 1.0f : scale_tok;
        }
        ggml_backend_tensor_set(scale_rows, data.data(), 0, ggml_nbytes(scale_rows));
    }
}

// number of token rows of the mixed path, a non-mixed ubatch is sized for the worst case
static int64_t llm_graph_n_tok_rows(const llama_ubatch & ubatch) {
    if (!ubatch.is_mixed()) {
        return ubatch.n_tokens;
    }
    int64_t n = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        n += !ubatch.type[i];
    }
    return n;
}

bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token) || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)  || (embd   &&   embd->ne[1] == params.ubatch.n_tokens);
    res &= (!mixed_tokens) || mixed_tokens->ne[0] == llm_graph_n_tok_rows(params.ubatch);
    res &= (!mixed_embd)   || mixed_embd->ne[1]   == params.ubatch.n_tokens;
    res &= (!scale_rows) || scale_rows->ne[1] == params.ubatch.n_tokens;

    return res;
}

bool llm_graph_input_dflash_stage_rows::can_reuse(const llm_graph_params & params) {
    inject_rows = params.cparams.dflash_inject_rows;

    // fused single-graph cycles gather a fixed n_inject rows; standalone injects
    // gather one row per ubatch token
    const int64_t n_expected = params.cparams.dflash_oneg_n_inject > 0
        ? params.cparams.dflash_oneg_n_inject
        : (int64_t) params.ubatch.n_tokens;
    return rows && rows->ne[0] == n_expected;
}

void llm_graph_input_dflash_stage_rows::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(rows);
    GGML_ASSERT((int64_t) inject_rows.size() == rows->ne[0] &&
            "dflash staged inject: row count mismatch (llama_set_dflash_inject_rows before decode)");
    GGML_UNUSED(ubatch);

    ggml_backend_tensor_set(rows, inject_rows.data(), 0,
            rows->ne[0] * ggml_element_size(rows));
}

void llm_graph_input_embd_h::set_input(const llama_ubatch * ubatch) {
    set_input_mtp_handoff(ubatch, -2);
}

void llm_graph_input_embd_h::set_hidden_backend(ggml_tensor * tensor) {
    if (sched == nullptr || tensor == nullptr) {
        return;
    }
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        ggml_backend_dev_t device = backend != nullptr ? ggml_backend_get_device(backend) : nullptr;
        if (device != nullptr && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            // Keep the MTP hidden input on the same device as native GPU MTP
            // compute so the target-owned rows can be copied directly into it.
            ggml_backend_sched_set_tensor_backend(sched, tensor, backend);
            return;
        }
    }
}

void llm_graph_input_embd_h::set_input_mtp_handoff(
        const llama_ubatch * ubatch, int32_t host_hidden_row) {
    ASSERT_EMBD_OR_TOKEN(*ubatch);
    const int64_t n_tokens = ubatch->n_tokens;

    if (ubatch->token && graph_input_allocated(tokens)) {
        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    } else if (ubatch->embd && graph_input_allocated(embd)) {
        // note: mtmd embedding input goes through here
        GGML_ASSERT(ubatch->embd);
        GGML_ASSERT(n_embd == embd->ne[0]);

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(h));
    }

    // TODO: extend llama_ubatch to differentiate between token embeddings and hidden states
    //       for now, we assume that the hidden state is always provided as an embedding
    //       ref: https://github.com/ggml-org/llama.cpp/pull/23643
    if (ubatch->embd && graph_input_allocated(h) && host_hidden_row == -2) {
        GGML_ASSERT(n_embd == h->ne[0]);

        ggml_backend_tensor_set(h, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(h));
    } else if (ubatch->embd && graph_input_allocated(h) && host_hidden_row >= 0) {
        GGML_ASSERT(n_embd == h->ne[0] && host_hidden_row < n_tokens);
        const size_t row_bytes = (size_t) n_embd * ggml_element_size(h);
        ggml_backend_tensor_set(h,
                ubatch->embd + (size_t) host_hidden_row * n_embd,
                (size_t) host_hidden_row * row_bytes, row_bytes);
    }
}

bool llm_graph_input_embd_h::can_reuse(const llm_graph_params & params) {
    bool res = true;

    const ggml_tensor * expected_dev_h = params.ubatch.embd == nullptr ? params.cparams.mtp_h_dev_input : nullptr;
    res &= (dev_h_input == expected_dev_h);
    res &= (!params.ubatch.token) || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)  || (embd   && embd->ne[1]   == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)  || (h      && h->ne[1]      == params.ubatch.n_tokens);
    res &= (!h || h->ne[1] == params.ubatch.n_tokens);
    res &= (dev_h_input == nullptr) || (embd && embd->ne[1] == params.ubatch.n_tokens);

    return res;
}

void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && graph_input_allocated(pos)) {
        const int64_t n_tokens = ubatch->n_tokens;

        if (ubatch->token && n_pos_per_embd == 4) {
            // in case we're using M-RoPE with text tokens, convert the 1D positions to 4D
            // the 3 first dims are the same, and 4th dim is all 0
            pos_data.resize(size_t(n_tokens) * n_pos_per_embd);
            // copy the first dimension
            for (int i = 0; i < n_tokens; ++i) {
                pos_data[               i] = ubatch->pos[i];
                pos_data[    n_tokens + i] = ubatch->pos[i];
                pos_data[2 * n_tokens + i] = ubatch->pos[i];
                pos_data[3 * n_tokens + i] = 0; // 4th dim is 0
            }
            ggml_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size()*ggml_element_size(pos));
        } else {
            ggml_backend_tensor_set(pos, ubatch->pos, 0,
                    n_tokens*n_pos_per_embd*ggml_element_size(pos));
        }
    }
}

bool llm_graph_input_pos::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= pos->ne[0] == params.ubatch.n_tokens*n_pos_per_embd;

    return res;
}

void llm_graph_input_attn_temp::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && graph_input_allocated(attn_scale)) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(f_attn_temp_scale != 0.0f);
        GGML_ASSERT(n_attn_temp_floor_scale != 0);

        attn_scale_data.resize(n_tokens);
        for (int i = 0; i < n_tokens; ++i) {
            const float pos = ubatch->pos[i];
            attn_scale_data[i] = std::log(
                std::floor((pos + f_attn_temp_offset) / n_attn_temp_floor_scale) + 1.0
            ) * f_attn_temp_scale + 1.0;
        }

        ggml_backend_tensor_set(attn_scale, attn_scale_data.data(), 0, n_tokens*ggml_element_size(attn_scale));
    }
}

void llm_graph_input_pos_bucket::set_input(const llama_ubatch * ubatch) {
    if (graph_input_allocated(pos_bucket)) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host(pos_bucket->buffer));
        GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

        int32_t * data = (int32_t *) pos_bucket->data;

        for (int j = 0; j < n_tokens; ++j) {
            for (int i = 0; i < n_tokens; ++i) {
                data[j*n_tokens + i] = llama_relative_position_bucket(ubatch->pos[i], ubatch->pos[j], hparams.n_rel_attn_bkts, true);
            }
        }
    }
}

void llm_graph_input_pos_bucket_kv::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        mctx->set_input_pos_bucket(pos_bucket, ubatch);
    }
}

void llm_graph_input_out_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(out_ids);

    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(out_ids->buffer));
    int32_t * data = (int32_t *) out_ids->data;

    if (n_outputs == n_tokens) {
        for (int i = 0; i < n_tokens; ++i) {
            data[i] = i;
        }

        return;
    }

    GGML_ASSERT(ubatch->output);

    int n_outputs = 0;

    for (int i = 0; i < n_tokens; ++i) {
        if (ubatch->output[i]) {
            data[n_outputs++] = i;
        }
    }
}

bool llm_graph_input_out_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= n_outputs == params.n_outputs;

    return res;
}

void llm_graph_input_mean::set_input(const llama_ubatch * ubatch) {
    if (cparams.embeddings   &&
       (cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK )) {

        const int64_t n_tokens     = ubatch->n_tokens;
        const int64_t n_seq_tokens = ubatch->n_seq_tokens;
        const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

        GGML_ASSERT(mean);
        GGML_ASSERT(ggml_backend_buffer_is_host(mean->buffer));

        float * data = (float *) mean->data;
        memset(mean->data, 0, n_tokens*n_seqs_unq*ggml_element_size(mean));

        std::vector<uint64_t> sums(n_seqs_unq, 0);
        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                sums[seq_idx] += ubatch->n_seq_tokens;
            }
        }

        std::vector<float> div(n_seqs_unq, 0.0f);
        for (int s = 0; s < n_seqs_unq; ++s) {
            const uint64_t sum = sums[s];
            if (sum > 0) {
                div[s] = 1.0f/float(sum);
            }
        }

        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                for (int j = 0; j < n_seq_tokens; ++j) {
                    data[seq_idx*n_tokens + i + j] = div[seq_idx];
                }
            }
        }
    }
}

void llm_graph_input_cls::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens     = ubatch->n_tokens;
    const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

    if (cparams.embeddings && (
        cparams.pooling_type == LLAMA_POOLING_TYPE_CLS  ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_LAST
    )) {
        GGML_ASSERT(cls);
        GGML_ASSERT(ggml_backend_buffer_is_host(cls->buffer));

        uint32_t * data = (uint32_t *) cls->data;
        memset(cls->data, 0, n_seqs_unq*ggml_element_size(cls));

        std::vector<int> target_pos(n_seqs_unq, -1);
        std::vector<int> target_row(n_seqs_unq, -1);

        const bool last = (
             cparams.pooling_type == LLAMA_POOLING_TYPE_LAST ||
            (cparams.pooling_type == LLAMA_POOLING_TYPE_RANK && cparams.causal_attn)
        );

        for (int i = 0; i < n_tokens; ++i) {
            const llama_pos pos = ubatch->pos[i];

            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                if (
                    (target_pos[seq_idx] == -1) ||
                    ( last && pos >= target_pos[seq_idx]) ||
                    (!last && pos <  target_pos[seq_idx])
                ) {
                    target_pos[seq_idx] = pos;
                    target_row[seq_idx] = i;
                }
            }
        }

        for (int s = 0; s < n_seqs_unq; ++s) {
            if (target_row[s] >= 0) {
                data[s] = target_row[s];
            }
        }
    }
}

void llm_graph_input_rs::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    const int64_t n_rs = mctx->get_n_rs();

    // s_copy may be unallocated (no buffer) when build_rs_in replaced every get_rows with a
    // direct view — there is then no index tensor to fill.
    if (s_copy && s_copy->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(s_copy->buffer));
        int32_t * data = (int32_t *) s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->s_copy(i);
        }
    }
}

static bool can_reuse_rs(
        const llm_graph_input_rs * inp_rs,
        const llama_memory_recurrent_context * mctx_r,
        const llama_ubatch & ubatch) {
    bool res = true;

    res &= inp_rs->s_copy->ne[0] == mctx_r->get_n_rs();
    res &= inp_rs->s_copy_main->ne[0] == ubatch.n_seqs;
    res &= inp_rs->head == mctx_r->get_head();
    res &= inp_rs->rs_z == mctx_r->get_rs_z();
    res &= inp_rs->tensor_binding_epoch == mctx_r->get_tensor_binding_epoch();

    // If this graph baked a direct state view (build_rs_in fast-path), it is only valid to reuse
    // while the new ubatch is still a contiguous-identity gather; otherwise the frozen view would
    // read the wrong (remapped) state rows. head/rs_z above don't catch a pure src0 reorder.
    if (inp_rs->view_path) {
        res &= mctx_r->states_are_contiguous_identity(ubatch.n_seqs);
    }

    return res;
}

bool llm_graph_input_rs::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_recurrent_context *>(params.mctx);

    this->mctx = mctx;

    return can_reuse_rs(this, mctx, params.ubatch);
}

void llm_graph_input_cross_embd::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (cross_embd && !cross->v_embd.empty()) {
        assert(cross_embd->type == GGML_TYPE_F32);

        ggml_backend_tensor_set(cross_embd, cross->v_embd.data(), 0, ggml_nbytes(cross_embd));
    }
}

template <typename T>
static void print_mask(const T * data, int64_t n_tokens, int64_t n_kv, int64_t n_swa, llama_swa_type swa_type) {
    LLAMA_LOG_DEBUG("%s: === Attention mask ===\n", __func__);
    const char * swa_type_str = "unknown";

    switch (swa_type) {
        case LLAMA_SWA_TYPE_NONE:      swa_type_str = "LLAMA_SWA_TYPE_NONE"; break;
        case LLAMA_SWA_TYPE_STANDARD:  swa_type_str = "LLAMA_SWA_TYPE_STANDARD"; break;
        case LLAMA_SWA_TYPE_CHUNKED:   swa_type_str = "LLAMA_SWA_TYPE_CHUNKED"; break;
        case LLAMA_SWA_TYPE_SYMMETRIC: swa_type_str = "LLAMA_SWA_TYPE_SYMMETRIC"; break;
    };

    LLAMA_LOG_DEBUG("%s: n_swa : %d, n_kv: %d, swa_type: %s\n", __func__, (int)n_swa, (int)n_kv, swa_type_str);
    LLAMA_LOG_DEBUG("%s: '0' = can attend, '∞' = masked\n", __func__);
    LLAMA_LOG_DEBUG("%s: Rows = query tokens, Columns = key/value tokens\n\n", __func__);

    LLAMA_LOG_DEBUG("    ");
    for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
        LLAMA_LOG_DEBUG("%2d", j);
    }
    LLAMA_LOG_DEBUG("\n");

    for (int i = 0; i < std::min((int64_t)20, n_tokens); ++i) {
        LLAMA_LOG_DEBUG(" %2d ", i);
        for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
            float val = llama_cast<float>(data[i * n_kv + j]);
            if (val == -INFINITY) {
                LLAMA_LOG_DEBUG(" ∞");
            } else {
                LLAMA_LOG_DEBUG(" 0");
            }
        }
        LLAMA_LOG_DEBUG("\n");
    }
}

void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    const int64_t n_kv     = ubatch->n_tokens;
    const int64_t n_tokens = ubatch->n_tokens;

    const auto fill_mask = [&](auto * data, int64_t ne, int n_swa, llama_swa_type swa_type) {
        using T = std::remove_reference_t<decltype(*data)>;
        std::fill(data, data + ne, llama_cast<T>(-INFINITY));

        for (int i1 = 0; i1 < n_tokens; ++i1) {
            const llama_seq_id s1 = ubatch->seq_id[i1][0];
            const llama_pos    p1 = ubatch->pos[i1];

            const uint64_t idst = i1*n_kv;

            for (int i0 = 0; i0 < n_tokens; ++i0) {
                const llama_seq_id s0 = ubatch->seq_id[i0][0];
                const llama_pos p0    = ubatch->pos[i0];

                // mask different sequences
                if (s0 != s1) {
                    continue;
                }

                // mask future tokens
                if (cparams.causal_attn && p0 > p1) {
                    continue;
                }

                // apply SWA if any
                if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                    continue;
                }

                data[idst + i0] = llama_cast<T>(hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f);
            }
        }

        if (debug) {
            print_mask(data, n_tokens, n_kv, n_swa, swa_type);
        }
    };

    GGML_ASSERT(self_kq_mask);
    GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask->buffer));
    if (self_kq_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) self_kq_mask->data, ggml_nelements(self_kq_mask), 0, LLAMA_SWA_TYPE_NONE);
    } else {
        fill_mask((float       *) self_kq_mask->data, ggml_nelements(self_kq_mask), 0, LLAMA_SWA_TYPE_NONE);
    }

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        GGML_ASSERT(self_kq_mask_swa);
        GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask_swa->buffer));
        if (self_kq_mask_swa->type == GGML_TYPE_F16) {
            fill_mask((ggml_fp16_t *) self_kq_mask_swa->data, ggml_nelements(self_kq_mask_swa), hparams.n_swa, hparams.swa_type);
        } else {
            fill_mask((float       *) self_kq_mask_swa->data, ggml_nelements(self_kq_mask_swa), hparams.n_swa, hparams.swa_type);
        }
    }
}

void llm_graph_input_attn_kv::set_input(const llama_ubatch * ubatch) {
    const char * profile_env = std::getenv("LLAMA_HOTPATH_PROFILE");
    const bool profile = profile_env != nullptr && std::strcmp(profile_env, "1") == 0;
    if (self_k_idxs_by_layer.empty()) {
        if (graph_input_allocated(self_k_idxs)) {
            mctx->set_input_k_idxs(self_k_idxs, ubatch);
        }
        if (graph_input_allocated(self_v_idxs)) {
            mctx->set_input_v_idxs(self_v_idxs, ubatch);
        }
    } else {
        const auto & layer_ids = direct_layer_ids;
        GGML_ASSERT(layer_ids.size() == self_k_idxs_by_layer.size());
        GGML_ASSERT(layer_ids.size() == self_v_idxs_by_layer.size());
        for (size_t ordinal = 0; ordinal < layer_ids.size(); ++ordinal) {
            if (graph_input_allocated(self_k_idxs_by_layer[ordinal])) {
                mctx->set_input_k_idxs(self_k_idxs_by_layer[ordinal], ubatch, layer_ids[ordinal]);
            }
            if (graph_input_allocated(self_v_idxs_by_layer[ordinal])) {
                mctx->set_input_v_idxs(self_v_idxs_by_layer[ordinal], ubatch, layer_ids[ordinal]);
            }
        }
    }

    const bool initialize_selected = selected_attention && !selected_static_inputs_initialized;
    const bool content_changed = selected_attention && !exact_wave_attention &&
        selected_content_key != selected_metadata.graph_content_key();
    const bool update_selected = initialize_selected || content_changed;
    const int64_t selected_input_start = update_selected && kv_attention_metrics
        ? ggml_time_us() : 0;
    const auto set_direct_tensor = [&](ggml_tensor * tensor, const void * data,
                                       size_t offset, size_t size) {
        if (!graph_input_allocated(tensor)) {
            return;
        }
        if (direct_backend != nullptr) {
            ggml_backend_tensor_set_async(direct_backend, tensor, data, offset, size);
        } else {
            ggml_backend_tensor_set(tensor, data, offset, size);
        }
    };

    if (selected_attention) {
        if (direct_attention && kv_attention_telemetry != nullptr) {
            direct_telemetry_published = false;
            direct_telemetry_skipped = false;
            direct_telemetry_drop_reason = llama_kv_attention_telemetry_drop_reason::none;
            direct_telemetry_token_index = ubatch->pos != nullptr
                ? uint64_t(std::max<llama_pos>(0, ubatch->pos[0])) : 0;
        }
        if (exact_wave_attention) {
            direct_telemetry_published = false;
            if (direct_explicit_native_metadata && !direct_native_positions_host.empty()) {
                set_direct_tensor(direct_native_positions,
                        direct_native_positions_host.data(), 0,
                        direct_native_positions_host.size() * sizeof(direct_native_positions_host[0]));
                set_direct_tensor(direct_native_mask, direct_native_mask_host.data(), 0,
                        direct_native_mask_host.size());
            }
            if (ubatch->pos != nullptr) {
                direct_query_positions_host.resize(ubatch->n_tokens);
                for (uint32_t token = 0; token < ubatch->n_tokens; ++token) {
                    direct_query_positions_host[token] = ubatch->pos0(token);
                }
                set_direct_tensor(direct_query_positions, direct_query_positions_host.data(), 0,
                        direct_query_positions_host.size() * sizeof(direct_query_positions_host[0]));
            }
            for (auto & wave : exact_waves) {
                wave.device_control.active_page_count = wave.active_page_count;
                wave.device_control.active_row_count = wave.active_row_count;
                wave.device_control.active_tail_length = wave.active_tail_length;
                wave.device_control.page_capacity = uint32_t(wave.pages_host.size());
                wave.device_control.row_capacity = wave.active_row_count;
                wave.device_control.selection_generation = wave.selection_generation;
                set_direct_tensor(wave.pages, &wave.device_control, 0,
                        sizeof(wave.device_control));
                set_direct_tensor(wave.pages, wave.pages_host.data(),
                        sizeof(wave.device_control),
                        wave.pages_host.size() * sizeof(wave.pages_host[0]));
                set_direct_tensor(wave.pages, wave.row_lookup_host.data(),
                        sizeof(wave.device_control) +
                            wave.pages_host.size() * sizeof(wave.pages_host[0]),
                        wave.row_lookup_host.size() * sizeof(wave.row_lookup_host[0]));
            }
        } else if (direct_attention) {
            direct_telemetry_published = false;
            direct_telemetry_skipped = false;
            direct_device_control.active_page_count = direct_active_page_count;
            direct_device_control.active_row_count = direct_active_row_count;
            direct_device_control.active_tail_length = direct_active_tail_length;
            direct_device_control.page_capacity = direct_page_capacity;
            direct_device_control.row_capacity = direct_row_capacity;
            direct_device_control.selection_generation = direct_selection_generation;
            if (!direct_device_control_uploaded) {
                set_direct_tensor(direct_pages, &direct_device_control, 0,
                        sizeof(direct_device_control));
                direct_device_control_uploaded = true;
                direct_device_control_uploaded_value = direct_device_control;
            } else {
                // Keep the tiny control descriptor ordered with the graph,
                // but avoid rewriting it when only telemetry or an unchanged
                // selection is replayed.
                if (std::memcmp(&direct_device_control,
                        &direct_device_control_uploaded_value,
                        sizeof(direct_device_control)) != 0) {
                    set_direct_tensor(direct_pages, &direct_device_control, 0,
                            sizeof(direct_device_control));
                    direct_device_control_uploaded_value = direct_device_control;
                }
            }
            if (update_selected) {
                // The page table's shape and device address are graph-static,
                // while residency changes usually touch only a small number
                // of descriptors. Patch changed runs in place so a stable
                // graph does not pay for a full table upload on every fault.
                auto page_equal = [](const auto & a, const auto & b) {
                    return a.logical_page == b.logical_page &&
                        a.source_physical_slot == b.source_physical_slot &&
                        a.compact_row_begin == b.compact_row_begin &&
                        a.row_count == b.row_count &&
                        a.native_position_begin == b.native_position_begin;
                };
                if (direct_pages_uploaded.size() != direct_pages_host.size()) {
                    set_direct_tensor(direct_pages, direct_pages_host.data(),
                            sizeof(ggml_flash_attn_ext_paged_turbo4_device_control),
                            direct_pages_host.size() * sizeof(direct_pages_host[0]));
                } else {
                    size_t begin = 0;
                    while (begin < direct_pages_host.size()) {
                        while (begin < direct_pages_host.size() &&
                               page_equal(direct_pages_host[begin], direct_pages_uploaded[begin])) {
                            ++begin;
                        }
                        const size_t run_begin = begin;
                        while (begin < direct_pages_host.size() &&
                               !page_equal(direct_pages_host[begin], direct_pages_uploaded[begin])) {
                            ++begin;
                        }
                        if (run_begin != begin) {
                            set_direct_tensor(direct_pages,
                                    direct_pages_host.data() + run_begin,
                                    sizeof(ggml_flash_attn_ext_paged_turbo4_device_control) +
                                        run_begin * sizeof(direct_pages_host[0]),
                                    (begin - run_begin) * sizeof(direct_pages_host[0]));
                        }
                    }
                }
                direct_pages_uploaded = direct_pages_host;
            }
            if (update_selected && !paged_row_lookup_equal(
                    direct_row_lookup_uploaded, direct_row_lookup_host)) {
                set_direct_tensor(direct_pages, direct_row_lookup_host.data(),
                        sizeof(ggml_flash_attn_ext_paged_turbo4_device_control) +
                            direct_page_capacity * sizeof(direct_pages_host[0]),
                        direct_row_lookup_host.size() * sizeof(direct_row_lookup_host[0]));
                direct_row_lookup_uploaded = direct_row_lookup_host;
            }
            // Query positions are mutable input values even when the selected
            // pages and their content generation did not change.  Upload only
            // this small Q-shaped vector on the ordinary causal route; native
            // row positions are derived in the kernel from page_start + row.
            const auto & queries = selected_metadata.query_positions();
            if (direct_query_positions_uploaded != queries) {
                // llama_pos is I32, but the paged CUDA consumer reads I64.
                // Uploading the original vector concatenated pairs of
                // positions and left the second half of the device input
                // unwritten, breaking causal masks and MTP verification.
                direct_query_positions_host.assign(queries.begin(), queries.end());
                set_direct_tensor(direct_query_positions, direct_query_positions_host.data(), 0,
                        direct_query_positions_host.size() * sizeof(direct_query_positions_host[0]));
                direct_query_positions_uploaded = queries;
            }
            if (direct_explicit_native_metadata) {
                const auto & positions = selected_metadata.native_positions();
                const auto & valid = selected_metadata.native_mask();
                if (direct_native_positions_uploaded != positions) {
                    direct_native_positions_host.assign(positions.begin(), positions.end());
                    set_direct_tensor(direct_native_positions, direct_native_positions_host.data(), 0,
                            direct_native_positions_host.size() * sizeof(direct_native_positions_host[0]));
                    direct_native_positions_uploaded = positions;
                }
                if (direct_native_mask_uploaded != valid) {
                    set_direct_tensor(direct_native_mask, valid.data(), 0, valid.size());
                    direct_native_mask_uploaded = valid;
                }
            }
            refresh_direct_telemetry(ubatch);
            if (diagnostic_page_mass_enabled() && direct_page_mass == nullptr && kv_attention_telemetry != nullptr &&
                       kv_attention_telemetry->mode() != llama_kv_attention_telemetry_mode::off &&
                       ubatch->pos != nullptr &&
                       !kv_attention_telemetry->cadence_due(uint64_t(
                           std::max<llama_pos>(0, ubatch->pos[0])))) {
                direct_telemetry_skipped = true;
            }
        } else if (dense_attention) {
            // The dense selected route is a no-copy typed view over the
            // persistent contiguous Turbo4 slab. It has no row-ID or page
            // descriptor input to refresh; falling through to the reference
            // gather assertion would incorrectly reject a large B graph.
        } else if (packed_attention) {
            // Descriptors are graph inputs, not per-page executable copy
            // shapes. Tail growth and physical remaps update a few bytes on
            // the consumer stream without reconstructing the transformer graph.
            if (packed_pages_uploaded != packed_pages_host) {
                ggml_backend_tensor_set_async(packed_backend, packed_pages,
                        packed_pages_host.data(), 0,
                        packed_pages_host.size() * sizeof(packed_pages_host[0]));
                packed_pages_uploaded = packed_pages_host;
            }
        } else {
            if (graph_input_allocated(self_selected_idxs)) {
                GGML_ASSERT(selected_rows.size() == size_t(self_selected_idxs->ne[0]));
            }
            if (update_selected && graph_input_allocated(self_selected_idxs)) {
                ggml_backend_tensor_set(self_selected_idxs, selected_rows.data(), 0,
                        selected_rows.size() * sizeof(selected_rows[0]));
            }
        }
    }

    if (selected_input_start != 0 && kv_attention_metrics != nullptr) {
        kv_attention_metrics->record_descriptor_prepare_us(uint64_t(
                std::max<int64_t>(0, ggml_time_us() - selected_input_start)));
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    // (e.g. DFlash's KV-injection pass)
    if (self_kq_mask && self_kq_mask->buffer) {
        if (!selected_attention) {
            mctx->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
        } else if (!direct_attention) {
            GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask->buffer));
            const auto & positions = packed_attention ? packed_positions : selected_metadata.native_positions();
            const auto & valid = packed_attention ? packed_mask : selected_metadata.native_mask();
            const auto & queries = selected_metadata.query_positions();
            const uint32_t n_kv = uint32_t(self_kq_mask->ne[0]);
            const uint32_t n_queries = uint32_t(queries.size());
            GGML_ASSERT(self_kq_mask->ne[0] == n_kv);
            GGML_ASSERT(self_kq_mask->ne[1] == n_queries);

            auto fill = [&](auto * data) {
                using T = std::remove_reference_t<decltype(*data)>;
                for (uint32_t query = 0; query < n_queries; ++query) {
                    for (uint32_t row = 0; row < n_kv; ++row) {
                        const float value = llama_kv_attention_selected_mask_value(
                                row, positions, valid, queries[query],
                                cparams.causal_attn, hparams.use_alibi);
                        data[size_t(query) * n_kv + row] = llama_cast<T>(value);
                    }
                }
            };
            // A selected-dense view can have the same consecutive causal rows
            // as ordinary GPU attention. Do not pay a scalar native-position
            // lookup for every Q x KV cell in that common prefill case. Sparse
            // selections, partial-page holes and ALiBi retain the exact oracle.
            if (llama_kv_attention_fill_contiguous_selected_mask(self_kq_mask,
                    positions, valid, queries, cparams.causal_attn, hparams.use_alibi)) {
                // The entire mask, including admitted-capacity padding, is set.
            } else if (self_kq_mask->type == GGML_TYPE_F16) {
                fill((ggml_fp16_t *) self_kq_mask->data);
            } else {
                fill((float *) self_kq_mask->data);
            }
        }
    }

    if (selected_attention && !exact_wave_attention && update_selected) {
        selected_content_key = selected_metadata.graph_content_key();
    }

    if (initialize_selected) {
        selected_static_inputs_initialized = true;
    }

    // DDTree: overwrite the tree×tree block of the attention mask with the visibility matrix
    // Sets BOTH allow (0) and block (-inf) to fully override seq_id-based masking
    if (tree_mask && tree_mask->active && graph_input_allocated(self_kq_mask) &&
            graph_input_allocated(self_k_idxs)) {
        GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask->buffer));

        float   * mask_data = (float *)   self_kq_mask->data;
        int64_t * k_idxs    = (int64_t *) self_k_idxs->data;

        const int n = tree_mask->n_tree_tokens;
        const int64_t n_kv = self_kq_mask->ne[0];

        GGML_ASSERT((int) ubatch->n_tokens == n);

        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                float val = tree_mask->visibility[i * n + j] ? 0.0f : -INFINITY;
                mask_data[i * n_kv + k_idxs[j]] = val;
            }
        }
    }

    if (self_k_rot && self_k_rot->buffer) {
        mctx->set_input_k_rot(self_k_rot);
    }

    if (self_v_rot && self_v_rot->buffer) {
        mctx->set_input_v_rot(self_v_rot);
    }

    turbo_vmean_fill(self_vmean, turbo_vmean_data);
}

ggml_tensor * llm_graph_input_attn_kv::get_k_idxs(int32_t il) const {
    if (self_k_idxs_by_layer.empty()) {
        return self_k_idxs;
    }
    const auto it = std::find(direct_layer_ids.begin(), direct_layer_ids.end(), uint32_t(il));
    return it == direct_layer_ids.end()
        ? nullptr : self_k_idxs_by_layer[size_t(it - direct_layer_ids.begin())];
}

ggml_tensor * llm_graph_input_attn_kv::get_v_idxs(int32_t il) const {
    if (self_v_idxs_by_layer.empty()) {
        return self_v_idxs;
    }
    const auto it = std::find(direct_layer_ids.begin(), direct_layer_ids.end(), uint32_t(il));
    return it == direct_layer_ids.end()
        ? nullptr : self_v_idxs_by_layer[size_t(it - direct_layer_ids.begin())];
}

void llm_graph_input_attn_kv::refresh_direct_telemetry(
        const llama_ubatch * ubatch) noexcept {
    if (!direct_attention || !diagnostic_page_mass_enabled() || direct_page_mass == nullptr ||
        kv_attention_telemetry == nullptr || mctx == nullptr) {
        // Ordinary telemetry does not own a page-mass observer. In particular,
        // do not copy the full logical residency catalogue on every token just
        // to discard it during publish_kv_attention_telemetry().
        return;
    }
    direct_telemetry_pages.clear();
    direct_telemetry_snapshot = {};
    direct_telemetry_drop_reason = llama_kv_attention_telemetry_drop_reason::none;
    const auto * pager = mctx->get_kv_pager();
    if (pager == nullptr || ubatch == nullptr || ubatch->n_seq_id == nullptr ||
        ubatch->seq_id == nullptr || ubatch->n_seq_id[0] == 0 ||
        ubatch->seq_id[0] == nullptr) {
        direct_telemetry_drop_reason = llama_kv_attention_telemetry_drop_reason::no_metadata;
        return;
    }
    const llama_seq_id sequence_id = ubatch->seq_id[0][0];
    if (sequence_id < 0) {
        direct_telemetry_drop_reason = llama_kv_attention_telemetry_drop_reason::no_metadata;
        return;
    }
    try {
        const auto snapshot = pager->residency(sequence_id);
        if (snapshot.epoch() == 0) {
            direct_telemetry_drop_reason = llama_kv_attention_telemetry_drop_reason::stale_snapshot;
            return;
        }
        direct_telemetry_snapshot = snapshot;
        if (kv_attention_telemetry->reconcile(snapshot) !=
                llama_kv_attention_telemetry_status::ok) {
            direct_telemetry_drop_reason = llama_kv_attention_telemetry_drop_reason::stale_snapshot;
            return;
        }
        std::vector<llama_kv_page_record> pages;
        const auto append_page = [&](uint32_t logical_page, uint32_t physical_slot) {
            const auto it = std::find_if(snapshot.pages().begin(), snapshot.pages().end(),
                    [&](const auto & record) {
                return record.id.logical_page == logical_page &&
                    record.physical_slot == physical_slot;
            });
            if (it == snapshot.pages().end()) {
                return false;
            }
            pages.push_back(*it);
            return true;
        };
        pages.reserve(direct_active_page_count);
        for (uint32_t page_index = 0; page_index < direct_active_page_count; ++page_index) {
            const auto & view_page = direct_pages_host[page_index];
            if (!append_page(view_page.logical_page, view_page.source_physical_slot)) {
                direct_telemetry_drop_reason = llama_kv_attention_telemetry_drop_reason::stale_identity;
                return;
            }
        }
        direct_telemetry_pages = std::move(pages);
    } catch (...) {
        direct_telemetry_pages.clear();
        direct_telemetry_snapshot = {};
        direct_telemetry_drop_reason = llama_kv_attention_telemetry_drop_reason::no_metadata;
    }
}

bool llm_graph_input_attn_kv::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;
    const char * profile_env = std::getenv("LLAMA_HOTPATH_PROFILE");
    const bool profile = profile_env != nullptr && std::strcmp(profile_env, "1") == 0;
    bool reason_recorded = false;
    const auto record_rebuild_reason = [&](llama_kv_attention_graph_rebuild_reason reason) {
        if (!profile || kv_attention_metrics == nullptr) return;
        kv_attention_metrics->record_graph_rebuild_reason_if_profiled(reason, profile_env);
        reason_recorded = true;
    };

    const bool ubatch_shape_changed = self_k_idxs->ne[0] != params.ubatch.n_tokens;
    if (ubatch_shape_changed) {
        record_rebuild_reason(llama_kv_attention_graph_rebuild_reason::ubatch_shape);
    }
    res &= !ubatch_shape_changed;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    const bool exact_wave = params.kv_attention_exact_plan != nullptr;
    const bool selected = exact_wave ||
        params.kv_attention_route == llama_kv_attention_execution_route::selected_reference ||
        params.kv_attention_route == llama_kv_attention_execution_route::selected_dense ||
        params.kv_attention_route == llama_kv_attention_execution_route::selected_packed ||
        params.kv_attention_route == llama_kv_attention_execution_route::selected_direct ||
        params.kv_attention_route == llama_kv_attention_execution_route::exact_direct;
    const bool dense = params.kv_attention_route == llama_kv_attention_execution_route::selected_dense;
    const bool packed = params.kv_attention_route == llama_kv_attention_execution_route::selected_packed;
    const bool direct = exact_wave ||
        params.kv_attention_route == llama_kv_attention_execution_route::selected_direct ||
        params.kv_attention_route == llama_kv_attention_execution_route::exact_direct;
    res &= selected_attention == selected;
    res &= direct_attention == direct;
    res &= dense_attention == dense;
    res &= packed_attention == packed;
    if (exact_wave) {
        res &= exact_wave_attention && exact_graph_plan == params.kv_attention_exact_plan;
        res &= !exact_waves.empty() && direct_staging_storage != nullptr;
        res &= exact_n_rows != 0;
        return res;
    }

    if (selected && !exact_wave) {
        const auto & metadata = params.kv_attention_metadata;
        if (!metadata.valid() || !metadata.enabled()) {
            return false;
        }
        if (packed && metadata.graph_layout_key() != selected_metadata.graph_layout_key()) {
            record_rebuild_reason(llama_kv_attention_graph_rebuild_reason::row_capacity);
            return false;
        }
        if (packed) {
            const auto * pager = mctx->get_kv_pager();
            if (pager == nullptr) {
                return false;
            }
            const uint32_t page_tokens = pager->snapshot().geometry.page_tokens;
            // Keep the owner at the selected-view bucket. It may grow as the
            // selected compact extent grows, but must not reserve every H row
            // in every layer for a sparse selection.
            if (llama_kv_attention_packed_row_capacity(metadata, page_tokens,
                    0) != packed_row_capacity) {
                record_rebuild_reason(llama_kv_attention_graph_rebuild_reason::row_capacity);
                return false;
            }
        }
        if (dense && metadata.graph_physical_key() !=
                selected_metadata.graph_physical_key()) {
            record_rebuild_reason(llama_kv_attention_graph_rebuild_reason::physical_key);
            return false;
        }
        if (metadata.graph_content_key() != selected_content_key &&
                !refresh_selected_data(metadata)) {
            record_rebuild_reason(llama_kv_attention_graph_rebuild_reason::content_key);
            return false;
        }
        selected_metadata = metadata;
    }

    if (!direct && self_kq_mask != nullptr) {
        res &= can_reuse_kq_mask(self_kq_mask, mctx, params.ubatch, params.cparams,
                selected ? (packed ? packed_row_capacity
                                   : (dense ? uint32_t(GGML_PAD(params.kv_attention_metadata.get_n_kv(),
                                               VBR_GENERATION_PAGE_CELLS))
                                            : params.kv_attention_metadata.get_n_kv())) : 0);
    } else if (!direct && params.tree_mask && params.tree_mask->active) {
        return false;
    }
    if (selected && !direct && !dense && !packed) {
        res &= self_selected_idxs != nullptr;
        res &= self_selected_idxs->ne[0] == params.kv_attention_metadata.get_n_kv();
    }
    if (dense) {
        res &= dense_source_row_begin != UINT32_MAX;
    }
    if (packed) {
        res &= !packed_layers.empty() && packed_pages != nullptr &&
            packed_staging_k != nullptr && packed_staging_v != nullptr;
        for (const auto & layer : packed_layers) {
            res &= layer.k != nullptr && layer.v != nullptr &&
                layer.source_k != nullptr && layer.source_v != nullptr;
            res &= layer.row_capacity != 0;
            res &= layer.k->view_src == packed_staging_k &&
                layer.v->view_src == packed_staging_v;
            res &= layer.k->ne[2] == int64_t(layer.row_capacity);
            res &= layer.v->ne[2] == int64_t(layer.row_capacity);
            res &= packed_staging_k->ne[2] == int64_t(layer.row_capacity) &&
                packed_staging_v->ne[2] == int64_t(layer.row_capacity);
            res &= layer.row_capacity == packed_row_capacity;
        }
        // Packed selective attention has one mature packed FA consumer. Its
        // page-mass observer is intentionally not part of the production
        // graph; telemetry remains available on the explicit direct route.
        res &= direct_page_mass == nullptr;
    }
    if (direct) {
        res &= direct_pages != nullptr && direct_native_positions != nullptr &&
            direct_native_mask != nullptr && direct_query_positions != nullptr;
        const bool diagnostic_scratch = diagnostic_page_mass_enabled() && direct_page_capacity <= 64 &&
            params.ubatch.n_seq_tokens == 1 && params.kv_attention_telemetry != nullptr &&
            params.kv_attention_telemetry->mode() != llama_kv_attention_telemetry_mode::off;
        res &= (direct_split_kv_scratch != nullptr) == diagnostic_scratch;
        res &= direct_page_capacity >= params.kv_attention_metadata.page_table().size();
        res &= direct_row_capacity >= params.kv_attention_metadata.get_n_kv();
        res &= direct_pages->ne[0] == int64_t(
                sizeof(ggml_flash_attn_ext_paged_turbo4_device_control) +
                direct_page_capacity * sizeof(ggml_flash_attn_ext_paged_turbo4_page) +
                direct_row_capacity * sizeof(ggml_flash_attn_ext_paged_turbo4_row_lookup));
        res &= direct_row_lookup_host.size() == direct_row_capacity;
        res &= direct_native_positions->ne[0] == direct_row_capacity;
        res &= direct_native_mask->ne[0] == direct_row_capacity;
        res &= direct_query_positions->ne[0] == int64_t(
                params.kv_attention_metadata.query_positions().size());
        const uint32_t telemetry_ordinal = params.kv_attention_telemetry != nullptr
            ? params.kv_attention_telemetry->layer_index() : UINT32_MAX;
        const bool telemetry_layer_valid = telemetry_ordinal < direct_layer_ids.size();
        const uint32_t telemetry_model_layer = telemetry_layer_valid
            ? direct_layer_ids[telemetry_ordinal] : UINT32_MAX;
        const bool telemetry_enabled = params.kv_attention_telemetry != nullptr &&
            diagnostic_scratch &&
            params.kv_attention_telemetry->mode() != llama_kv_attention_telemetry_mode::off &&
            params.ubatch.n_seq_tokens == 1 &&
            telemetry_layer_valid &&
            params.kv_attention_telemetry->head_begin() < uint32_t(
                hparams.n_head(telemetry_model_layer)) &&
            params.kv_attention_telemetry->cadence_due(params.ubatch.pos != nullptr
                ? uint64_t(std::max<llama_pos>(0, params.ubatch.pos0(0))) : 0);
        res &= (direct_page_mass != nullptr) == telemetry_enabled;
    }

    if (!res && !reason_recorded) {
        record_rebuild_reason(llama_kv_attention_graph_rebuild_reason::other);
    }
    return res;
}

bool llm_graph_input_attn_kv::refresh_selected_data(
        const llama_kv_attention_operator_metadata & metadata) {
    struct hotpath_timer {
        llama_kv_attention_execution_metrics * metrics;
        std::chrono::steady_clock::time_point start;
        bool active;
        ~hotpath_timer() {
            if (!active || metrics == nullptr) return;
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - start).count();
            metrics->record_hotpath_time(metrics->selected_refresh_us,
                    uint64_t(std::max<int64_t>(0, elapsed)));
        }
    } timer { kv_attention_metrics, std::chrono::steady_clock::now(),
        std::getenv("LLAMA_HOTPATH_PROFILE") != nullptr &&
        std::strcmp(std::getenv("LLAMA_HOTPATH_PROFILE"), "1") == 0 };
    if (!selected_attention || exact_wave_attention || !metadata.valid()) {
        return false;
    }

    if (direct_attention) {
        const auto & pages = metadata.page_table();
        if (direct_pages == nullptr || direct_native_positions == nullptr ||
                direct_native_mask == nullptr || direct_query_positions == nullptr ||
                direct_page_capacity < pages.size() || direct_row_capacity < metadata.get_n_kv() ||
                direct_pages_host.size() != direct_page_capacity) {
            return false;
        }
        direct_active_page_count = uint32_t(pages.size());
        direct_active_row_count = metadata.get_n_kv();
        direct_active_tail_length = pages.empty() ? 0 : pages.back().row_count;
        direct_selection_generation = metadata.graph_content_key();
        const ggml_flash_attn_ext_paged_turbo4_page invalid_page = {
            UINT32_MAX, UINT32_MAX, 0, 0, -1 };
        std::fill(direct_pages_host.begin(), direct_pages_host.end(), invalid_page);
        for (size_t i = 0; i < pages.size(); ++i) {
            const auto & page = pages[i];
            direct_pages_host[i] = {
                page.logical_page, page.source_physical_slot,
                page.compact_row_begin, page.row_count,
                page.native_position_begin };
        }
        if (!build_paged_row_lookup(direct_pages_host,
                direct_active_page_count, direct_row_capacity,
                direct_row_lookup_host)) {
            return false;
        }
        return direct_pages->ne[0] == int64_t(
                    sizeof(ggml_flash_attn_ext_paged_turbo4_device_control) +
                    direct_page_capacity * sizeof(ggml_flash_attn_ext_paged_turbo4_page) +
                    direct_row_capacity * sizeof(ggml_flash_attn_ext_paged_turbo4_row_lookup)) &&
            direct_row_capacity == uint32_t(direct_native_positions->ne[0]) &&
            direct_row_capacity == uint32_t(direct_native_mask->ne[0]) &&
            metadata.query_positions().size() == size_t(direct_query_positions->ne[0]);
    }

    if (dense_attention) {
        const auto * pager = mctx->get_kv_pager();
        if (pager == nullptr) {
            return false;
        }
        const auto eligibility = llama_kv_attention_dense_view_check(
                metadata, pager->snapshot().physical_page_count);
        return eligibility.eligible && eligibility.source_row_begin == dense_source_row_begin;
    }

    if (packed_attention) {
        if (packed_staging_k == nullptr || packed_staging_v == nullptr || packed_pages == nullptr ||
                metadata.graph_layout_key() != selected_metadata.graph_layout_key() ||
                llama_kv_attention_packed_row_capacity(metadata, packed_page_tokens) != packed_row_capacity ||
                packed_layers.empty()) return false;
        return llama_kv_attention_packed_page_layout(metadata, packed_page_tokens,
                uint64_t(packed_layers.front().source_k->ne[2]), packed_pages_host,
                packed_positions, packed_mask);
    }

    if (self_selected_idxs == nullptr ||
            metadata.get_n_kv() != uint32_t(self_selected_idxs->ne[0])) {
        return false;
    }
    selected_rows.clear();
    if (!mctx->selected_attention_rows(metadata.native_positions(), selected_rows)) {
        return false;
    }
    return selected_rows.size() == size_t(self_selected_idxs->ne[0]);
}

void llm_graph_input_attn_k::set_input(const llama_ubatch * ubatch) {
    if (graph_input_allocated(self_k_idxs)) {
        mctx->set_input_k_idxs(self_k_idxs, ubatch);
    }

    if (graph_input_allocated(self_kq_mask)) {
        mctx->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
    }
}

bool llm_graph_input_attn_k::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_kq_mask(self_kq_mask, mctx, params.ubatch, params.cparams);

    return res;
}

llm_graph_input_attn_kv_msa::llm_graph_input_attn_kv_msa(
        const llama_hparams & hparams,
        const llama_cparams & cparams,
        const llama_kv_cache_msa_context * mctx) :
    llm_graph_input_attn_kv(hparams, cparams, mctx->get_base()),
    mctx_msa(mctx) {
}

void llm_graph_input_attn_kv_msa::set_input(const llama_ubatch * ubatch) {
    llm_graph_input_attn_kv::set_input(ubatch);

    if (graph_input_allocated(self_k_idxs_idx)) {
        mctx_msa->get_idx()->set_input_k_idxs(self_k_idxs_idx, ubatch);
    }
}

bool llm_graph_input_attn_kv_msa::can_reuse(const llm_graph_params & params) {
    mctx_msa = static_cast<const llama_kv_cache_msa_context *>(params.mctx);

    // the parent class operates on the base cache context
    this->mctx = mctx_msa->get_base();

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    if (self_k_idxs_idx) {
        res &= self_k_idxs_idx->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(self_kq_mask, this->mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa::set_input(const llama_ubatch * ubatch) {
    mctx->get_mla()->set_input_k_idxs(self_k_idxs_mla, ubatch);

    mctx->get_mla()->set_input_kq_mask(self_kq_mask_mla, ubatch, cparams.causal_attn);

    mctx->get_lid()->set_input_k_idxs(self_k_idxs_lid, ubatch);

    // All-row graphs still write index keys but have no score-mask consumer.
    if (graph_input_allocated(self_kq_mask_lid)) {
        mctx->get_lid()->set_input_kq_mask(self_kq_mask_lid, ubatch, cparams.causal_attn);
    }

    // left unallocated when the indexer does not use the rotation
    if (self_k_rot_lid && self_k_rot_lid->buffer) {
        mctx->get_lid()->set_input_k_rot(self_k_rot_lid);
    }
}

bool llm_graph_input_attn_k_dsa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k_dsa::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs_mla->ne[0] == params.ubatch.n_tokens;
    res &= self_k_idxs_lid->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_kq_mask(self_kq_mask_mla, mctx->get_mla(), params.ubatch, params.cparams);
    res &= can_reuse_kq_mask(self_kq_mask_lid, mctx->get_lid(), params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa_iswa::set_input(const llama_ubatch * ubatch) {
    inp_dsa->set_input(ubatch);
    inp_swa->set_input(ubatch);
}

bool llm_graph_input_attn_k_dsa_iswa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx);

    inp_dsa->mctx = mctx->get_dsa();
    inp_swa->mctx = mctx->get_swa();

    bool res = true;

    res &= inp_dsa->can_reuse_impl(params);
    res &= inp_swa->can_reuse_impl(params);

    return res;
}

void llm_graph_input_attn_kv_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
        if (self_v_idxs) {
            mctx->get_base()->set_input_v_idxs(self_v_idxs, ubatch);
        }
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    if (self_kq_mask && self_kq_mask->buffer) {
        mctx->get_base()->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
        if (self_v_idxs_swa) {
            mctx->get_swa()->set_input_v_idxs(self_v_idxs_swa, ubatch);
        }
    }

    if (self_kq_mask_swa && self_kq_mask_swa->buffer) {
        mctx->get_swa()->set_input_kq_mask(self_kq_mask_swa, ubatch, cparams.causal_attn);
    }

    if (self_k_rot && self_k_rot->buffer) {
        mctx->get_base()->set_input_k_rot(self_k_rot);
    }

    if (self_v_rot && self_v_rot->buffer) {
        mctx->get_base()->set_input_v_rot(self_v_rot);
    }

    if (self_k_rot_swa && self_k_rot_swa->buffer) {
        mctx->get_swa()->set_input_k_rot(self_k_rot_swa);
    }

    if (self_v_rot_swa && self_v_rot_swa->buffer) {
        mctx->get_swa()->set_input_v_rot(self_v_rot_swa);
    }

    turbo_vmean_fill(self_vmean, turbo_vmean_data);
}

bool llm_graph_input_attn_kv_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_kq_mask && self_kq_mask->buffer) {
        res &= can_reuse_kq_mask(self_kq_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_kq_mask_swa && self_kq_mask_swa->buffer) {
        res &= can_reuse_kq_mask(self_kq_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

void llm_graph_input_attn_k_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    if (self_kq_mask && self_kq_mask->buffer) {
        mctx->get_base()->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
    }

    if (self_kq_mask_swa && self_kq_mask_swa->buffer) {
        mctx->get_swa()->set_input_kq_mask(self_kq_mask_swa, ubatch, cparams.causal_attn);
    }

    if (self_k_rot && self_k_rot->buffer) {
        mctx->get_base()->set_input_k_rot(self_k_rot);
    }

    if (self_k_rot_swa && self_k_rot_swa->buffer) {
        mctx->get_swa()->set_input_k_rot(self_k_rot_swa);
    }
}

bool llm_graph_input_attn_k_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    if (self_kq_mask && self_kq_mask->buffer) {
        res &= can_reuse_kq_mask(self_kq_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
    }

    if (self_kq_mask_swa && self_kq_mask_swa->buffer) {
        res &= can_reuse_kq_mask(self_kq_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

static void dsv4_set_i64(ggml_tensor * dst, const std::vector<int64_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_i32(ggml_tensor * dst, const std::vector<int32_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_kq_mask(
        ggml_tensor * dst,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);
    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);
    GGML_ASSERT(dst->ne[0] == plan.n_kv);
    GGML_ASSERT(dst->ne[1] == (int64_t) n_tokens/n_stream);
    GGML_ASSERT(dst->ne[2] == 1);
    GGML_ASSERT(dst->ne[3] == n_stream);
    GGML_ASSERT((int64_t) plan.n_visible.size() == (int64_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    if (dst->type == GGML_TYPE_F32) {
        float * data = (float *) dst->data;

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? 0.0f : -INFINITY;
            }
        }
    } else if (dst->type == GGML_TYPE_F16) {
        ggml_fp16_t * data = (ggml_fp16_t *) dst->data;
        const ggml_fp16_t fp16_ninf = llama_cast<ggml_fp16_t>(-INFINITY);
        const ggml_fp16_t fp16_zero = llama_cast<ggml_fp16_t>(0.0f);

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? fp16_zero : fp16_ninf;
            }
        }
    }
}

static ggml_tensor * dsv4_build_raw_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);

    const auto type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool dsv4_can_reuse_raw_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static std::string dsv4_plan_positions(const std::vector<int32_t> & values) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            ss << ", ";
        }
        ss << values[i];
    }
    ss << "]";
    return ss.str();
}

static bool dsv4_compress_debug() {
    static const bool debug = []() {
        const char * env = getenv("LLAMA_DSV4_COMPRESS_DEBUG");
        return env && atoi(env) > 0;
    }();

    return debug;
}

static void dsv4_set_comp_inputs(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        bool debug,
        uint32_t n_tokens,
        int64_t n_stream) {
    dsv4_set_i32(inp.state_pos, plan.state_pos);
    dsv4_set_i32(inp.state_persist_src_idxs, plan.state_persist_src_idxs);
    dsv4_set_i32(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs);
    dsv4_set_i32(inp.state_restore_src_idxs, plan.state_restore_src_idxs);
    dsv4_set_i32(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs);
    dsv4_set_i32(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs);
    dsv4_set_i32(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs);
    dsv4_set_i32(inp.state_read_idxs, plan.state_read_idxs);
    dsv4_set_i64(inp.state_write_idxs, plan.state_write_idxs);
    dsv4_set_i32(inp.state_write_pos, plan.state_write_pos);
    dsv4_set_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    if (debug || dsv4_compress_debug()) {
        LLAMA_LOG_INFO("%s: %s n_tokens=%u, n_stream=%d, state_persist_dst=%s, state_write_pos=%s\n",
                __func__, name, n_tokens, (int) n_stream,
                dsv4_plan_positions(plan.state_persist_dst_idxs).c_str(),
                dsv4_plan_positions(plan.state_write_pos).c_str());
    }
}

// EXP: LLAMA_REUSE_TRACE=1 logs why a graph could not be reused
static bool reuse_trace() {
    static const bool on = []() {
        const char * env = getenv("LLAMA_REUSE_TRACE");
        return env && atoi(env) > 0;
    }();
    return on;
}

static bool dsv4_can_reuse_tensor_1d(ggml_tensor * t, int64_t ne0) {
    return (t == nullptr && ne0 == 0) || (t != nullptr && t->ne[0] == ne0);
}

static bool dsv4_can_reuse_kq_mask(
        ggml_tensor * t,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (plan.n_kv == 0) {
        return t == nullptr;
    }

    GGML_ASSERT(n_stream > 0);

    return t != nullptr &&
           t->ne[0] == plan.n_kv &&
           t->ne[1] == (int64_t) n_tokens/n_stream &&
           t->ne[2] == 1 &&
           t->ne[3] == n_stream;
}

static bool dsv4_can_reuse_comp_input(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    bool res = true;
    res &= dsv4_can_reuse_tensor_1d(inp.state_pos, plan.state_pos.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_src_idxs, plan.state_persist_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_src_idxs, plan.state_restore_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_read_idxs, plan.state_read_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_idxs, plan.state_write_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_pos, plan.state_write_pos.size());
    res &= dsv4_can_reuse_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    return res;
}

static ggml_tensor * dsv4_build_input_1d(
        ggml_context * ctx,
        ggml_type type,
        int64_t ne0,
        const std::string & name) {
    if (ne0 == 0) {
        return nullptr;
    }

    ggml_tensor * res = ggml_new_tensor_1d(ctx, type, ne0);
    ggml_set_input(res);
    ggml_set_name(res, name.c_str());

    return res;
}

static void dsv4_build_comp_inputs(
        ggml_context * ctx,
        llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        const llama_cparams & cparams,
        int64_t n_stream) {
    inp.state_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_pos.size(), std::string("dsv4_") + name + "_state_pos");
    inp.state_persist_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_src_idxs.size(), std::string("dsv4_") + name + "_state_persist_src_idxs");
    inp.state_persist_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_dst_idxs.size(), std::string("dsv4_") + name + "_state_persist_dst_idxs");
    inp.state_restore_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_src_idxs.size(), std::string("dsv4_") + name + "_state_restore_src_idxs");
    inp.state_restore_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_dst_idxs.size(), std::string("dsv4_") + name + "_state_restore_dst_idxs");
    inp.state_snapshot_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_src_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_src_idxs");
    inp.state_snapshot_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_dst_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_dst_idxs");
    inp.state_read_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_read_idxs.size(), std::string("dsv4_") + name + "_state_read_idxs");
    inp.state_write_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I64, plan.state_write_idxs.size(), std::string("dsv4_") + name + "_state_write_idxs");
    inp.state_write_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_write_pos.size(), std::string("dsv4_") + name + "_state_write_pos");

    if (plan.n_kv > 0) {
        const int64_t n_tokens = (int64_t) plan.n_visible.size();

        GGML_ASSERT(n_stream > 0);
        GGML_ASSERT(n_tokens%n_stream == 0);

        inp.kq_mask = ggml_new_tensor_4d(ctx, (strcmp(name, "lid") != 0 && cparams.flash_attn) || (strcmp(name, "lid") == 0 && cparams.fused_lid) ? GGML_TYPE_F16 : GGML_TYPE_F32, plan.n_kv, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp.kq_mask);
        ggml_set_name(inp.kq_mask, (std::string("dsv4_") + name + "_kq_mask").c_str());
    }
}

void llm_graph_input_dsv4_raw::set_input(const llama_ubatch * ubatch) {
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs);
    }

    if (self_kq_mask && self_kq_mask->buffer) {
        mctx->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
    }

    if (self_k_rot) {
        mctx->set_input_k_rot(self_k_rot);
    }
}

void llm_graph_input_dsv4::set_input(const llama_ubatch * ubatch) {
    const auto & plan_csa = mctx->get_csa_plan(*ubatch);
    const auto & plan_hca = mctx->get_hca_plan(*ubatch);
    const auto & plan_lid = mctx->get_lid_plan(*ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    inp_raw->mctx = mctx->get_raw();
    inp_raw->set_input(ubatch);

    dsv4_set_comp_inputs(inp_csa, plan_csa, "csa", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_hca, plan_hca, "hca", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_lid, plan_lid, "lid", debug > 0, ubatch->n_tokens, n_stream);

    if (inp_csa.k_rot && inp_csa.k_rot->buffer) {
        mctx->get_csa()->set_input_k_rot(inp_csa.k_rot);
    }

    if (inp_hca.k_rot && inp_hca.k_rot->buffer) {
        mctx->get_hca()->set_input_k_rot(inp_hca.k_rot);
    }

    if (inp_lid.k_rot && inp_lid.k_rot->buffer) {
        mctx->get_lid()->set_input_k_rot(inp_lid.k_rot);
    }
}

bool llm_graph_input_dsv4::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);

    this->mctx = mctx;
    inp_raw->mctx = mctx->get_raw();

    bool res = true;

    const auto & plan_csa = mctx->get_csa_plan(params.ubatch);
    const auto & plan_hca = mctx->get_hca_plan(params.ubatch);
    const auto & plan_lid = mctx->get_lid_plan(params.ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    const auto * raw_ctx = mctx->get_raw();
    inp_raw->mctx = raw_ctx;

    if (inp_raw->self_k_idxs && inp_raw->self_k_idxs->buffer) {
        res &= inp_raw->self_k_idxs->ne[0] == raw_ctx->get_n_write();
    }
    if (inp_raw->self_kq_mask && inp_raw->self_kq_mask->buffer) {
        res &= dsv4_can_reuse_raw_kq_mask(inp_raw->self_kq_mask, raw_ctx, params.ubatch, n_stream);
    }

    const bool raw_ok = res;
    const bool csa_ok = dsv4_can_reuse_comp_input(inp_csa, plan_csa, params.ubatch.n_tokens, n_stream);
    const bool hca_ok = dsv4_can_reuse_comp_input(inp_hca, plan_hca, params.ubatch.n_tokens, n_stream);
    const bool lid_ok = dsv4_can_reuse_comp_input(inp_lid, plan_lid, params.ubatch.n_tokens, n_stream);
    res = raw_ok && csa_ok && hca_ok && lid_ok;

    if (!res && reuse_trace()) {
        const auto sz = [](const llm_graph_input_dsv4::comp_input & inp, const llama_kv_cache_dsv4_context::comp_plan & plan) {
            const auto ne = [](ggml_tensor * t) { return t ? (long long) t->ne[0] : 0LL; };
            char buf[512];
            snprintf(buf, sizeof(buf), "pos %lld/%zu pers %lld/%zu rest %lld/%zu snap %lld/%zu read %lld/%zu write %lld/%zu wpos %lld/%zu kv %lld/%lld",
                    ne(inp.state_pos), plan.state_pos.size(),
                    ne(inp.state_persist_src_idxs), plan.state_persist_src_idxs.size(),
                    ne(inp.state_restore_src_idxs), plan.state_restore_src_idxs.size(),
                    ne(inp.state_snapshot_src_idxs), plan.state_snapshot_src_idxs.size(),
                    ne(inp.state_read_idxs), plan.state_read_idxs.size(),
                    ne(inp.state_write_idxs), plan.state_write_idxs.size(),
                    ne(inp.state_write_pos), plan.state_write_pos.size(),
                    ne(inp.kq_mask), (long long) plan.n_kv);
            return std::string(buf);
        };
        LLAMA_LOG_WARN("reuse-trace dsv4 n_tokens=%u pos0=%d raw=%d csa=%d hca=%d lid=%d\n", params.ubatch.n_tokens,
                params.ubatch.pos ? params.ubatch.pos[0] : -1, raw_ok, csa_ok, hca_ok, lid_ok);
        if (!raw_ok) {
            LLAMA_LOG_WARN("reuse-trace   raw idxs %lld/%u mask %lld/%u\n",
                    inp_raw->self_k_idxs ? (long long) inp_raw->self_k_idxs->ne[0] : -1LL, raw_ctx->get_n_write(),
                    inp_raw->self_kq_mask ? (long long) inp_raw->self_kq_mask->ne[0] : -1LL, (unsigned) raw_ctx->get_n_kv());
        }
        if (!csa_ok) { LLAMA_LOG_WARN("reuse-trace   csa %s\n", sz(inp_csa, plan_csa).c_str()); }
        if (!hca_ok) { LLAMA_LOG_WARN("reuse-trace   hca %s\n", sz(inp_hca, plan_hca).c_str()); }
        if (!lid_ok) { LLAMA_LOG_WARN("reuse-trace   lid %s\n", sz(inp_lid, plan_lid).c_str()); }
    }

    return res;
}

void llm_graph_input_attn_cross::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(cross_kq_mask);

    const int64_t n_enc    = cross_kq_mask->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(cross_kq_mask->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    const auto fill_mask = [&](auto * data) {
        using T = std::remove_reference_t<decltype(*data)>;
        for (int i = 0; i < n_tokens; ++i) {
            GGML_ASSERT(!cross->seq_ids_enc.empty() && "llama_encode must be called first");
            for (int j = 0; j < n_enc; ++j) {
                float f = -INFINITY;

                for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                    const llama_seq_id seq_id = ubatch->seq_id[i][s];

                    if (cross->seq_ids_enc[j].find(seq_id) != cross->seq_ids_enc[j].end()) {
                        f = 0.0f;
                    }
                }

                data[i*n_enc + j] = llama_cast<T>(f);
            }
        }
    };

    if (cross_kq_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) cross_kq_mask->data);
    } else {
        fill_mask((float *) cross_kq_mask->data);
    }
}

void llm_graph_input_mem_hybrid::set_input(const llama_ubatch * ubatch) {
    // Keep the attention child as the single owner of selected-row IDs and
    // native-position masking.  Hybrid Qwen forwards this input explicitly
    // and otherwise bypasses the child input object's set_input().
    inp_attn->mctx = mctx->get_attn();
    inp_attn->set_input(ubatch);

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy && inp_rs->s_copy->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }
}

bool llm_graph_input_mem_hybrid::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;
    // Run the same full attention validation and refresh path used by the
    // non-hybrid graph. In particular, the child sees the attention context,
    // not the hybrid wrapper, and owns selected content/capacity checks.
    llm_graph_params attention_params = params;
    attention_params.mctx = mctx->get_attn();
    const bool attention_reusable = inp_attn->can_reuse(attention_params);
    // Use the recurrent child's complete reuse policy too. Shape/head alone
    // do not authenticate a decode-only direct state view after src0 remaps;
    // the child checks identity gathers and refreshes its context binding.
    llm_graph_params recurrent_params = params;
    recurrent_params.mctx = mctx->get_recr();
    const bool recurrent_reusable = inp_rs->can_reuse(recurrent_params);

    if (attention_reusable && !recurrent_reusable &&
            inp_attn->kv_attention_metrics != nullptr) {
        const char * profile_env = std::getenv("LLAMA_HOTPATH_PROFILE");
        if (profile_env != nullptr && std::strcmp(profile_env, "1") == 0) {
            inp_attn->kv_attention_metrics->record_graph_rebuild_reason_if_profiled(
                    llama_kv_attention_graph_rebuild_reason::other, profile_env);
        }
    }
    return attention_reusable && recurrent_reusable;
}

// TODO: Hybrid input classes are a bit redundant.
// Instead of creating a hybrid input, the graph can simply create 2 separate inputs.
// Refactoring is required in the future.
void llm_graph_input_mem_hybrid_k::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);

    mctx->get_attn()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy && inp_rs->s_copy->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }
}

bool llm_graph_input_mem_hybrid_k::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_kq_mask(inp_attn->self_kq_mask, mctx->get_attn(), params.ubatch, params.cparams);

    res &= can_reuse_rs(inp_rs.get(), mctx->get_recr(), params.ubatch);

    return res;
}

void llm_graph_input_mem_hybrid_iswa::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    if (inp_attn->self_kq_mask && inp_attn->self_kq_mask->buffer) {
        attn_ctx->get_base()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);
    }

    if (inp_attn->self_kq_mask_swa && inp_attn->self_kq_mask_swa->buffer) {
        attn_ctx->get_swa()->set_input_kq_mask(inp_attn->self_kq_mask_swa, ubatch, cparams.causal_attn);
    }

    if (inp_attn->self_k_rot) {
        attn_ctx->get_base()->set_input_k_rot(inp_attn->self_k_rot);
    }

    if (inp_attn->self_v_rot) {
        attn_ctx->get_base()->set_input_v_rot(inp_attn->self_v_rot);
    }

    if (inp_attn->self_k_rot_swa) {
        attn_ctx->get_swa()->set_input_k_rot(inp_attn->self_k_rot_swa);
    }

    if (inp_attn->self_v_rot_swa) {
        attn_ctx->get_swa()->set_input_v_rot(inp_attn->self_v_rot_swa);
    }

    turbo_vmean_fill(inp_attn->self_vmean, inp_attn->turbo_vmean_data);

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy && inp_rs->s_copy->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }
}

bool llm_graph_input_mem_hybrid_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    res &= can_reuse_kq_mask(inp_attn->self_kq_mask, attn_ctx->get_base(), params.ubatch, params.cparams);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    res &= can_reuse_kq_mask(inp_attn->self_kq_mask_swa, attn_ctx->get_swa(), params.ubatch, params.cparams);

    res &= can_reuse_rs(inp_rs.get(), mctx->get_recr(), params.ubatch);

    return res;
}

static bool can_use_kq_mask_pos_op(
        const llama_ubatch  & ubatch,
        const llama_cparams & cparams,
        const llama_hparams & hparams,
        uint32_t              extent,
        uint32_t              extent_swa) {
    if (ubatch.n_tokens < 4 || !cparams.causal_attn || hparams.use_alibi || ubatch.is_pos_2d()) {
        return false;
    }
    if (extent > (uint32_t) INT32_MAX || extent_swa > (uint32_t) INT32_MAX || hparams.n_swa > (uint32_t) INT32_MAX) {
        return false;
    }
    const int64_t n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;
    if (n_stream != 1 || ubatch.n_seqs_unq != 1 || !ubatch.seq_id) {
        return false;
    }
    if (!ubatch.equal_seqs()) {
        const llama_seq_id s0 = ubatch.seq_id[0][0];
        for (uint32_t i = 1; i < ubatch.n_tokens; ++i) {
            if (ubatch.seq_id[i][0] != s0) {
                return false;
            }
        }
    }
    switch (hparams.swa_type) {
        case LLAMA_SWA_TYPE_NONE:
        case LLAMA_SWA_TYPE_STANDARD:
        case LLAMA_SWA_TYPE_CHUNKED:
        case LLAMA_SWA_TYPE_SYMMETRIC:
            return true;
        default:
            return false;
    }
}

void llm_graph_input_mem_hybrid_iswa_rel::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);
    }

    if (use_pos_op) {
        const llama_seq_id seq_id = ubatch->seq_id[0][0];
        if (self_q_pos && self_q_pos->buffer) {
            static_assert(sizeof(llama_pos) == sizeof(int32_t), "llama_pos must be 32-bit");
            if (ggml_backend_buffer_is_host(self_q_pos->buffer)) {
                memcpy(self_q_pos->data, ubatch->pos, ubatch->n_tokens * sizeof(int32_t));
            } else {
                ggml_backend_tensor_set(self_q_pos, ubatch->pos, 0, ubatch->n_tokens * sizeof(int32_t));
            }
        }
        if (self_k_pos && self_k_pos->buffer) {
            attn_ctx->get_base()->set_input_k_pos(self_k_pos, seq_id);
        }
        if (self_k_pos_swa && self_k_pos_swa->buffer) {
            attn_ctx->get_swa()->set_input_k_pos(self_k_pos_swa, seq_id);
        }
    } else {
        if (inp_attn->self_kq_mask && inp_attn->self_kq_mask->buffer) {
            attn_ctx->get_base()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);
        }

        if (self_rel_pos && self_rel_pos->buffer) {
            attn_ctx->get_base()->set_input_relative_pos(self_rel_pos, ubatch, extent);
        }

        if (inp_attn->self_kq_mask_swa && inp_attn->self_kq_mask_swa->buffer) {
            attn_ctx->get_swa()->set_input_kq_mask(inp_attn->self_kq_mask_swa, ubatch, cparams.causal_attn);
        }

        if (self_rel_pos_swa && self_rel_pos_swa->buffer) {
            attn_ctx->get_swa()->set_input_relative_pos(self_rel_pos_swa, ubatch, extent_swa);
        }
    }

    if (inp_attn->self_k_rot && inp_attn->self_k_rot->buffer) {
        attn_ctx->get_base()->set_input_k_rot(inp_attn->self_k_rot);
    }

    if (inp_attn->self_v_rot && inp_attn->self_v_rot->buffer) {
        attn_ctx->get_base()->set_input_v_rot(inp_attn->self_v_rot);
    }

    if (inp_attn->self_k_rot_swa && inp_attn->self_k_rot_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_rot(inp_attn->self_k_rot_swa);
    }

    if (inp_attn->self_v_rot_swa && inp_attn->self_v_rot_swa->buffer) {
        attn_ctx->get_swa()->set_input_v_rot(inp_attn->self_v_rot_swa);
    }

    turbo_vmean_fill(inp_attn->self_vmean, inp_attn->turbo_vmean_data);

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy && inp_rs->s_copy->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }
}

bool llm_graph_input_mem_hybrid_iswa_rel::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(inp_attn->self_kq_mask, attn_ctx->get_base(), params.ubatch, params.cparams);

    res &= self_rel_pos->ne[0] == attn_ctx->get_base()->get_n_kv();
    res &= self_rel_pos->ne[1] == params.ubatch.n_tokens;

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(inp_attn->self_kq_mask_swa, attn_ctx->get_swa(), params.ubatch, params.cparams);

    res &= self_rel_pos_swa->ne[0] == attn_ctx->get_swa()->get_n_kv();
    res &= self_rel_pos_swa->ne[1] == params.ubatch.n_tokens;

    res &= can_reuse_rs(inp_rs.get(), mctx->get_recr(), params.ubatch);

    res &= (use_pos_op == can_use_kq_mask_pos_op(params.ubatch, params.cparams, params.hparams, extent, extent_swa));
    if (use_pos_op) {
        res &= self_q_pos && self_q_pos->ne[0] == params.ubatch.n_tokens;
        res &= self_k_pos && self_k_pos->ne[0] == attn_ctx->get_base()->get_n_kv();
        res &= self_k_pos_swa && self_k_pos_swa->ne[0] == attn_ctx->get_swa()->get_n_kv();
    }

    return res;
}

void llm_graph_input_sampling::set_input(const llama_ubatch * ubatch) {
    // set the inputs only for the active samplers in the current ubatch
    std::unordered_set<llama_seq_id> active_samplers;
    for (uint32_t i = 0; i < ubatch->n_tokens; i++) {
        if (ubatch->output[i]) {
            llama_seq_id seq_id = ubatch->seq_id[i][0];
            active_samplers.insert(seq_id);
        }
    }

    for (auto seq_id : active_samplers) {
        if (samplers.find(seq_id) == samplers.end()) {
            continue;
        }

        auto & sampler = samplers[seq_id];

        if (sampler->iface->backend_set_input) {
            sampler->iface->backend_set_input(sampler);
        }
    }
}

bool llm_graph_input_sampling::can_reuse(const llm_graph_params & params) {
    if (samplers.size() != params.samplers.size()) {
        return false;
    }

    for (const auto & [seq_id, sampler] : params.samplers) {
        if (samplers[seq_id] != sampler) {
            return false;
        }
    }

    return true;
}

//
// llm_graph_result
//

llm_graph_result::llm_graph_result(int64_t max_nodes) : max_nodes(max_nodes) {
    reset();

    const char * LLAMA_GRAPH_RESULT_DEBUG = getenv("LLAMA_GRAPH_RESULT_DEBUG");
    debug = LLAMA_GRAPH_RESULT_DEBUG ? atoi(LLAMA_GRAPH_RESULT_DEBUG) : 0;
}

int64_t llm_graph_result::get_max_nodes() const {
    return max_nodes;
}

void llm_graph_result::reset() {
    kv_attention_fence.release();
    t_inp_tokens        = nullptr;
    t_inp_embd          = nullptr;
    t_logits            = nullptr;
    t_logits_candidates = nullptr;
    t_logits_argmax     = nullptr;
    t_dflash_candidate_ids = nullptr;
    t_dflash_q_rows        = nullptr;
    t_embd              = nullptr;
    t_embd_pooled       = nullptr;
    t_h_nextn       = nullptr;

    t_layer_inp.resize(LLAMA_MAX_LAYERS + 1);
    std::fill(t_layer_inp.begin(), t_layer_inp.end(), nullptr);

    t_sampled.clear();
    t_sampled_probs.clear();
    t_sampled_logits.clear();
    t_candidates.clear();

    params = {};

    inputs.clear();
    fused_nodes.clear();

    buf_compute_meta.resize(ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false));

    ggml_init_params params = {
        /*.mem_size   =*/ buf_compute_meta.size(),
        /*.mem_buffer =*/ buf_compute_meta.data(),
        /*.no_alloc   =*/ true,
    };

    ctx_compute.reset(ggml_init(params));

    gf = ggml_new_graph_custom(ctx_compute.get(), max_nodes, false);
}

bool llm_graph_all_outputs_have_samplers(
        const llama_ubatch & ubatch,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
        bool require_candidate_support) {
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (!ubatch.output[i]) {
            continue;
        }

        const int32_t n_seq_id = ubatch.n_seq_id ? ubatch.n_seq_id[i] : 1;
        for (int32_t j = 0; j < n_seq_id; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id ? ubatch.seq_id[i][j] : 0;
            const auto sampler = samplers.find(seq_id);
            if (sampler == samplers.end() ||
                    (require_candidate_support &&
                     !llama_sampler_chain_supports_candidates(sampler->second))) {
                return false;
            }
        }
    }

    return true;
}

void llm_graph_result::set_inputs(const llama_ubatch * ubatch, int32_t mtp_host_hidden_row) {
    for (auto & input : inputs) {
        input->set_input_mtp_handoff(ubatch, mtp_host_hidden_row);
    }
}

void llm_graph_result::set_outputs(const llm_graph_params & params) {
    if (t_logits != nullptr) {
        ggml_set_output(t_logits);
    }
    if (t_logits_argmax != nullptr) {
        ggml_set_output(t_logits_argmax);
    }
    if (t_dflash_candidate_ids != nullptr) {
        ggml_set_output(t_dflash_candidate_ids);
    }
    if (t_dflash_q_rows != nullptr) {
        ggml_set_output(t_dflash_q_rows);
    }
    if (t_embd != nullptr) {
        ggml_set_output(t_embd);
    }
    if (t_embd_pooled != nullptr) {
        ggml_set_output(t_embd_pooled);
    }
    if (t_h_nextn != nullptr) {
        ggml_set_output(t_h_nextn);
    }
    {
        const auto & embeddings_layer_inp = params.cparams.embeddings_layer_inp;
        for (size_t il = 0; il < embeddings_layer_inp.size(); ++il) {
            if (embeddings_layer_inp[il]) {
                GGML_ASSERT(t_layer_inp[il] != nullptr && "layer input tensor is null");
                ggml_set_output(t_layer_inp[il]);
            }
        }

        // upstream drafter device-staged capture: copy each captured layer's input into
        // the persistent stage tensor with an interleaved (strided) layout — the
        // interleave happens inside these D2D copies. The host output above is kept as
        // the fallback for batches the stage cannot cover (multi-ubatch prefill).
        ggml_tensor * stage = params.cparams.dflash_draft_stage;
        if (stage != nullptr) {
            const auto  & layers   = params.cparams.dflash_draft_stage_layers;
            const int64_t n_layers = (int64_t) layers.size();
            const int64_t n_embd   = stage->ne[0] / n_layers;
            for (int64_t k = 0; k < n_layers; ++k) {
                ggml_tensor * src = t_layer_inp[layers[k]];
                if (!src || src->ne[1] > stage->ne[1]) {
                    continue;
                }
                ggml_tensor * dst = ggml_view_2d(ctx_compute.get(), stage,
                        n_embd, src->ne[1], stage->nb[1], (size_t) k * n_embd * stage->nb[0]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx_compute.get(), src, dst));
            }
        }
    }
    for (auto * tensor : t_sampled) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
    for (auto * tensor : t_sampled_probs) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
    for (auto * tensor : t_sampled_logits) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
    for (auto * tensor : t_candidates) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
    // DFlash hidden state capture moved to eval callback (no graph outputs needed)
}

bool llm_graph_result::can_reuse(const llm_graph_params & params) {
    if (!this->params.allow_reuse(params)) {
        if (reuse_trace()) {
            LLAMA_LOG_WARN("reuse-trace params n_tokens %u/%u n_seq_tokens %u/%u n_outputs %d/%d\n",
                    this->params.ubatch.n_tokens, params.ubatch.n_tokens,
                    this->params.ubatch.n_seq_tokens, params.ubatch.n_seq_tokens,
                    (int) this->params.n_outputs, (int) params.n_outputs);
        }
        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: cannot reuse graph due to incompatible graph parameters\n", __func__);
        }

        return false;
    }

    // in-place VBR tier flips rewrite the cache tensors' type/strides under this graph's baked
    // K/V views and set_rows dst with no shape change any input can see (e.g. a mid-decode
    // promote or a free-VRAM-clamp degrade wave). One fence here covers every input class.
    if (params.mctx != nullptr && vbr_epoch != params.mctx->get_vbr_epoch()) {
        if (reuse_trace()) {
            LLAMA_LOG_WARN("reuse-trace vbr epoch\n");
        }
        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: cannot reuse graph due to a VBR tier flip\n", __func__);
        }

        return false;
    }

    if (debug > 1) {
        LLAMA_LOG_DEBUG("%s: checking compatibility of %d inputs:\n", __func__, (int) inputs.size());
    }

    bool res = true;

    for (auto & input : inputs) {
        const bool cur = input->can_reuse(params);

        if (!cur && reuse_trace()) {
            LLAMA_LOG_WARN("reuse-trace input %s n_tokens=%u\n", typeid(*input).name(), params.ubatch.n_tokens);
        }

        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: can_reuse = %d\n", "placeholder", cur);
        }

        res = res && cur;
    }

    if (debug > 0) {
        LLAMA_LOG_DEBUG("%s: can reuse graph = %d\n", __func__, res);
    }

    return res;
}

llm_graph_input_i * llm_graph_result::add_input(llm_graph_input_ptr input) {
    inputs.emplace_back(std::move(input));
    return inputs.back().get();
}

void llm_graph_result::add_fused_node(llm_graph_fused_node result) {
    fused_nodes.push_back(result);
}

void llm_graph_result::set_params(const llm_graph_params & params) {
    kv_attention_fence.release();
    this->params = params;

    if (params.kv_attention_metadata.enabled()) {
        kv_attention_fence = params.kv_attention_metadata.acquire_graph_fence();
    }

    vbr_epoch = params.mctx != nullptr ? params.mctx->get_vbr_epoch() : 0;
}

//
// llm_graph_context
//

llm_graph_context::llm_graph_context(const llm_graph_params & params) :
    gtype            (params.gtype),
    arch             (params.arch),
    hparams          (params.hparams),
    cparams          (params.cparams),
    ubatch           (params.ubatch),
    n_embd           (hparams.n_embd),
    n_layer          (hparams.n_layer()),
    n_layer_nextn    (hparams.n_layer_nextn),
    n_rot            (hparams.n_rot()),
    n_ctx            (cparams.n_ctx),
    n_head           (hparams.n_head()),
    n_head_kv        (hparams.n_head_kv()),
    n_embd_head_k    (hparams.n_embd_head_k()),
    n_embd_k_gqa     (hparams.n_embd_k_gqa()),
    n_embd_head_v    (hparams.n_embd_head_v()),
    n_embd_v_gqa     (hparams.n_embd_v_gqa()),
    n_expert         (hparams.n_expert),
    n_expert_used    (cparams.warmup ? hparams.n_expert : hparams.n_expert_used()),
    freq_base        (cparams.rope_freq_base),
    freq_scale       (cparams.rope_freq_scale),
    ext_factor       (cparams.yarn_ext_factor),
    attn_factor      (cparams.yarn_attn_factor),
    beta_fast        (cparams.yarn_beta_fast),
    beta_slow        (cparams.yarn_beta_slow),
    norm_eps         (hparams.f_norm_eps),
    norm_rms_eps     (hparams.f_norm_rms_eps),
    n_tokens         (ubatch.n_tokens),
    n_outputs        (params.n_outputs),
    n_ctx_orig       (cparams.n_ctx_orig_yarn),
    pooling_type     (cparams.pooling_type),
    rope_type        (hparams.rope_type),
    sched            (params.sched),
    backend_cpu      (params.backend_cpu),
    cvec             (params.cvec),
    loras            (params.loras),
    mctx             (params.mctx),
    cross            (params.cross),
    hadamard_rotations(params.hadamard_rotations),
    hadamard_inverses (params.hadamard_inverses),
    tree_mask        (params.tree_mask),
    tree_parent_ids           (params.tree_parent_ids),
    tree_ssm_intermediates    (params.tree_ssm_intermediates),
    tree_n_recurrent_layers   (params.tree_n_recurrent_layers),
    kv_attention_metadata(params.kv_attention_metadata),
    kv_attention_route(params.kv_attention_route),
    kv_attention_exact_plan(params.kv_attention_exact_plan),
    kv_attention_metrics(params.kv_attention_metrics),
    kv_attention_telemetry(params.kv_attention_telemetry),
    kv_attention_packed_cache(params.kv_attention_packed_cache),
    prec_policy      (params.prec_policy),
    samplers         (params.samplers),
    cb_func          (params.cb),
    res              (params.res),
    ctx0             (res->get_ctx()),
    gf               (res->get_gf()) {
        res->set_params(params);
    }

namespace {

bool graph_selector_trace_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LLAMA_KV_PAGER_SELECTOR_TRACE");
        return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

// The selector's Q is part of the model graph, while its catalogue and
// generation sidebands are mutable boundary inputs. Keep the latter in the
// normal graph-input lifecycle so graph reuse never leaves a pointer to a
// temporary llama_memory_context.
// Graph reuse must preserve both the accumulator's sequence owner and whether
// this batch closes the user span. Otherwise an equal-sized final ubatch can
// reuse an intermediate capture graph and never produce a selector result.
static bool routing_query_batch_matches(const llama_memory_context_i * mctx,
        const ggml_tensor * accumulator, const llama_ubatch & ubatch,
        llama_seq_id sequence_id, bool final_batch) {
    if (mctx == nullptr || accumulator == nullptr || accumulator->src[0] == nullptr ||
            accumulator->src[1] == nullptr || accumulator->op != GGML_OP_KV_QUERY_ACCUMULATE ||
            ubatch.n_tokens == 0 || ubatch.n_pos == 0 || ubatch.pos == nullptr ||
            ubatch.n_seqs_unq != 1 || ubatch.seq_id == nullptr || ubatch.n_seq_id == nullptr ||
            ubatch.n_seq_id[0] != 1 || ubatch.seq_id[0] == nullptr ||
            ubatch.seq_id[0][0] != sequence_id ||
            uint64_t(accumulator->src[0]->ne[2]) != ubatch.n_tokens ||
            size_t(ubatch.n_tokens - 1) > std::numeric_limits<size_t>::max() / ubatch.n_pos) return false;
    return mctx->can_reuse_kv_query_capture(accumulator, ubatch, sequence_id, final_batch);
}

// The selector's Q is part of the model graph, while its catalogue and
// generation sidebands are mutable boundary inputs. Keep the latter in the
// normal graph-input lifecycle so graph reuse never leaves a pointer to a
// temporary llama_memory_context.
class llm_graph_input_kv_page_select final : public llm_graph_input_i {
public:
    llm_graph_input_kv_page_select(
            const llama_memory_context_i * mctx,
            ggml_tensor * bounds,
            ggml_tensor * metadata,
            ggml_tensor * membership,
            ggml_tensor * query,
            ggml_tensor * selected,
            int layer, llama_seq_id sequence_id) :
        mctx_(mctx), bounds_(bounds), metadata_(metadata),
        membership_(membership), query_(query), selected_(selected), layer_(layer), sequence_id_(sequence_id) {
    }

    void set_input(const llama_ubatch * ubatch) override {
        const bool probe = selected_ != nullptr && selected_->op == GGML_OP_KV_PAGE_RANK;
        const auto * query_op = selected_ != nullptr
            ? (probe ? selected_->src[5] : selected_->src[0]) : nullptr;
        const bool accumulate = query_op != nullptr && query_op->op == GGML_OP_KV_QUERY_ACCUMULATE;
        const bool query_shape = query_op != nullptr && query_op->src[0] != nullptr &&
                query_op->src[0]->ne[2] > 0 && query_op->src[0]->ne[3] == 1 &&
                uint64_t(query_op->src[0]->ne[2]) == (ubatch != nullptr ? ubatch->n_tokens : 0);
        const bool query_inputs_ready = probe
            ? mctx_ != nullptr && ubatch != nullptr &&
                mctx_->set_kv_query_probe_inputs(const_cast<ggml_tensor *>(query_op), *ubatch)
            : accumulate && mctx_ != nullptr && ubatch != nullptr &&
                mctx_->set_kv_query_accumulate_inputs(const_cast<ggml_tensor *>(query_op), *ubatch);
        if (mctx_ == nullptr || ubatch == nullptr || selected_ == nullptr ||
                !query_shape || !query_inputs_ready ||
                !mctx_->set_kv_page_select_inputs(
                    bounds_, metadata_, membership_, query_, layer_, *ubatch)) {
            if (graph_selector_trace_enabled() && mctx_ != nullptr && ubatch != nullptr) {
                mctx_->note_kv_page_select_gate(
                    llama_kv_pager_selector_gate::sideband_inputs_rejected,
                    selected_ != nullptr ? selected_->src[0] : nullptr,
                    layer_, *ubatch, ubatch->n_tokens > 0 ? ubatch->n_tokens - 1 : 0);
            }
            // A selector is advisory. The owner keeps the previous valid
            // selection when a boundary cannot refresh its sideband inputs.
            return;
        }
        // Graph reuse skips llm_graph_context::cb(), which is where the
        // selector output is first registered with the pager. Re-register it
        // here after its generation/epoch sidebands have been refreshed so a
        // completed current-Q result can reach the next policy boundary.
        if (graph_selector_trace_enabled()) {
            mctx_->note_kv_page_select_gate(llama_kv_pager_selector_gate::capture_called,
                    selected_->src[0], layer_, *ubatch, ubatch->n_tokens - 1);
        }
        mctx_->capture_kv_routing_query(selected_, layer_, *ubatch);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx_ = params.mctx;
        const bool probe = selected_ != nullptr && selected_->op == GGML_OP_KV_PAGE_RANK;
        const auto * query_op = selected_ != nullptr
            ? (probe ? selected_->src[5] : selected_->src[0]) : nullptr;
        const bool supported_query = query_op != nullptr &&
                (query_op->op == GGML_OP_KV_QUERY_ACCUMULATE ||
                 query_op->op == GGML_OP_KV_QUERY_PROBES);
        const bool valid = params.ubatch.n_tokens > 0 && selected_ != nullptr && selected_->src[0] != nullptr &&
                supported_query && query_op->src[0] != nullptr && query_op->src[0]->ne[2] > 0 &&
                query_op->src[0]->ne[3] == 1 &&
                uint64_t(query_op->src[0]->ne[2]) == params.ubatch.n_tokens &&
                params.ubatch.n_pos != 0 && params.ubatch.pos != nullptr &&
                size_t(params.ubatch.n_tokens - 1) <=
                    std::numeric_limits<size_t>::max() / params.ubatch.n_pos &&
                mctx_ != nullptr &&
                (probe ? mctx_->can_reuse_kv_query_capture(
                    query_op, params.ubatch, sequence_id_, true)
                 : routing_query_batch_matches(
                    mctx_, query_op, params.ubatch, sequence_id_, true)) &&
                mctx_->can_reuse_kv_page_select(bounds_, layer_, params.ubatch);
        if (!valid && graph_selector_trace_enabled() && mctx_ != nullptr) {
            mctx_->note_kv_page_select_gate(
                llama_kv_pager_selector_gate::graph_input_rejected_reuse,
                selected_ != nullptr ? selected_->src[0] : nullptr,
                layer_, params.ubatch,
                params.ubatch.n_tokens > 0 ? params.ubatch.n_tokens - 1 : 0);
        }
        return valid;
    }

private:
    const llama_memory_context_i * mctx_ = nullptr;
    ggml_tensor * bounds_ = nullptr;
    ggml_tensor * metadata_ = nullptr;
    ggml_tensor * membership_ = nullptr;
    ggml_tensor * query_ = nullptr;
    ggml_tensor * selected_ = nullptr;
    int layer_ = -1;
    llama_seq_id sequence_id_ = -1;
};

class llm_graph_input_kv_query_accumulate final : public llm_graph_input_i {
public:
    llm_graph_input_kv_query_accumulate(
            const llama_memory_context_i * mctx, ggml_tensor * accumulator, llama_seq_id sequence_id) :
        mctx_(mctx), accumulator_(accumulator), sequence_id_(sequence_id) {}

    void set_input(const llama_ubatch * ubatch) override {
        if (mctx_ != nullptr && ubatch != nullptr) {
            mctx_->set_kv_query_accumulate_inputs(accumulator_, *ubatch);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx_ = params.mctx;
        // set_input refreshes positions and generation every execution after
        // allocation. A stable intermediate shape need not rebuild the graph.
        return routing_query_batch_matches(mctx_, accumulator_, params.ubatch, sequence_id_, false);
    }

private:
    const llama_memory_context_i * mctx_ = nullptr;
    ggml_tensor * accumulator_ = nullptr;
    llama_seq_id sequence_id_ = -1;
};

class llm_graph_input_kv_query_probes final : public llm_graph_input_i {
public:
    llm_graph_input_kv_query_probes(
            const llama_memory_context_i * mctx, ggml_tensor * probes) :
        mctx_(mctx), probes_(probes) {}

    void set_input(const llama_ubatch * ubatch) override {
        if (mctx_ != nullptr && ubatch != nullptr) {
            mctx_->set_kv_query_probe_inputs(probes_, *ubatch);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx_ = params.mctx;
        if (mctx_ == nullptr || probes_ == nullptr || params.ubatch.n_seqs_unq != 1 ||
                params.ubatch.seq_id == nullptr || params.ubatch.seq_id[0] == nullptr) return false;
        return mctx_->can_reuse_kv_query_capture(probes_, params.ubatch,
                params.ubatch.seq_id[0][0], false);
    }

private:
    const llama_memory_context_i * mctx_ = nullptr;
    ggml_tensor * probes_ = nullptr;
};

} // namespace

void llm_graph_context::cb(ggml_tensor * cur, const char * name, int il) const {
    if (cb_func) {
        cb_func(ubatch, cur, name, il);
    }

    // Selector diagnostics concern Qcur_routing only. Recording a mismatch
    // for every unrelated model tensor adds work and overwrites useful gates.
    if (graph_selector_trace_enabled() && mctx != nullptr && name != nullptr && strcmp(name, "Qcur_routing") != 0) {
        mctx->note_kv_page_select_gate(
            llama_kv_pager_selector_gate::callback_name_mismatch,
            cur, il, ubatch, ubatch.n_tokens > 0 ? ubatch.n_tokens - 1 : 0);
    }
    if (name != nullptr && strcmp(name, "Qcur_routing") == 0) {
        // This callback is reached from build_attn_mha before its head/query
        // permutation. A configured memory owner may therefore attach one
        // selector node to the actual post-RoPE Q dependency without copying
        // Q to the host. Expand the result explicitly so it cannot be
        // optimized out.
        if (mctx == nullptr) return;
        const auto query_gate = cur == nullptr
            ? llama_kv_pager_selector_gate::invalid_query_shape
            : llama_kv_pager_selector_q_shape_gate(cur->ne[3] == 1 ? 3 : 4,
                    cur->ne[0], cur->ne[1],
                    cur->ne[2], cur->ne[3], ubatch.n_tokens);
        if (graph_selector_trace_enabled()) {
            std::fprintf(stderr, "selector graph callback layer=%d tensor=%s shape=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] tokens=%u gate=%u mctx=%d\n",
                    il, cur != nullptr ? cur->name : "null",
                    cur != nullptr ? cur->ne[0] : 0, cur != nullptr ? cur->ne[1] : 0,
                    cur != nullptr ? cur->ne[2] : 0, cur != nullptr ? cur->ne[3] : 0,
                    ubatch.n_tokens, uint32_t(query_gate), mctx != nullptr);
        }
        if (query_gate != llama_kv_pager_selector_gate::callback_matched) {
            mctx->note_kv_page_select_gate(
                query_gate,
                cur, il, ubatch, 0);
            return;
        }
        if (ubatch.n_pos == 0 || ubatch.pos == nullptr ||
                size_t(ubatch.n_tokens - 1) >
                    std::numeric_limits<size_t>::max() / ubatch.n_pos) {
            mctx->note_kv_page_select_gate(
                llama_kv_pager_selector_gate::invalid_positions,
                cur, il, ubatch, 0);
            return;
        }
        const uint32_t query_row = uint32_t(cur->ne[2] - 1);
        if (graph_selector_trace_enabled()) {
            mctx->note_kv_page_select_gate(llama_kv_pager_selector_gate::callback_matched,
                    cur, il, ubatch, query_row);
        }
        ggml_tensor * probe_capture = nullptr;
        ggml_tensor * selected = mctx->build_kv_page_select(
                ctx0, cur, il, ubatch, query_row, &probe_capture);
        if (graph_selector_trace_enabled()) {
            std::fprintf(stderr, "selector graph capture layer=%d probe=%d selected=%d\n",
                    il, probe_capture != nullptr,
                    selected != nullptr ? int(selected->op) : -1);
        }
        if (probe_capture != nullptr) {
            // Keep the query capture's generation/position sideband in the
            // graph-input lifecycle even when the selector also owns it.
            // Its can_reuse() deliberately rejects a final-user graph, so a
            // CUDA graph captured for an earlier query cannot retain a stale
            // probe control tensor across the final-user transition.
            res->add_input(std::make_unique<llm_graph_input_kv_query_probes>(
                    mctx, probe_capture));
            ggml_set_output(probe_capture);
            ggml_build_forward_expand(gf, probe_capture);
        }
        if (selected != nullptr) {
            if (selected->op == GGML_OP_KV_QUERY_ACCUMULATE) {
                res->add_input(std::make_unique<llm_graph_input_kv_query_accumulate>(
                        mctx, selected, ubatch.seq_id[0][0]));
                ggml_set_output(selected);
                ggml_build_forward_expand(gf, selected);
                return;
            }
            // The selector is consumed after the scheduler fence by the
            // pager's mailbox producer.  Expanding it makes the node run,
            // but does not keep its compact ID buffer alive after the last
            // graph consumer; without an output flag the allocator may
            // recycle it before the pager reads the completed Q sample.
            ggml_set_output(selected);
            ggml_build_forward_expand(gf, selected);
            // Do not upload or capture sidebands during graph construction.
            // Their buffers are allocated later; set_input is the sole owner
            // of uploads and registration on both first dispatch and reuse.
            mctx->capture_kv_routing_query(selected, il, ubatch);
            res->add_input(std::make_unique<llm_graph_input_kv_page_select>(
                    mctx, selected->src[1]->src[2], selected->src[2], selected->src[3],
                    selected->src[4], selected, il, ubatch.seq_id[0][0]));
        }
    }

    // DFlash GPU capture staging: embed a copy of this captured layer's output into
    // its staging tensor. This replaces the eval-callback capture for staged ubatches
    // — the callback would otherwise chop the graph at every captured layer (a full
    // all-device sync each under --split-mode tensor) and gather the data to host.
    // Generic here in cb() so every architecture that names "l_out" gets it.
    if (cparams.capture_stage && il >= 0 && strcmp(name, "l_out") == 0) {
        const auto & layers = cparams.dflash_capture_layers;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (layers[i] == il) {
                ggml_tensor * st = cparams.capture_stage[i];
                if (cur->ne[1] <= st->ne[1]) {
                    ggml_tensor * dst = ggml_view_2d(ctx0, st, st->ne[0], cur->ne[1], st->nb[1], 0);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, cur, dst));
                }
                break;
            }
        }
    }
}



ggml_tensor * llm_graph_context::build_cvec(
         ggml_tensor * cur,
                 int   il) const {
    return cvec->apply_to(ctx0, cur, il);
}

// Contract: W_rot = W blockdiag(D H), so the activation must be blockdiag(H D) x.
// Keep each segment explicit so existing CPU/GPU Hadamard dispatch remains usable.
ggml_tensor * llama_hadamard_segments_apply(ggml_context * ctx, ggml_tensor * input,
                                          const llama_hadamard_transform & transform) {
    GGML_ASSERT(!transform.segments.empty());
    const auto & last = transform.segments.back();
    GGML_ASSERT(last.offset + last.rot->ne[0] == input->ne[0]);
    ggml_tensor * flat = ggml_is_contiguous(input)
        ? ggml_reshape_2d(ctx, input, input->ne[0], ggml_nrows(input))
        : ggml_cont_2d(ctx, input, input->ne[0], ggml_nrows(input));
    ggml_tensor * result = nullptr;
    for (const auto & segment : transform.segments) {
        const int64_t width = segment.rot->ne[0];
        ggml_tensor * part = ggml_view_2d(ctx, flat, width, flat->ne[1], flat->nb[1],
                                        segment.offset * flat->nb[0]);
        part = ggml_mul(ctx, part, segment.signs);
        part = ggml_mul_mat(ctx, segment.rot, part);
        ggml_mul_mat_set_hint(part, GGML_HINT_SRC0_IS_HADAMARD);
        result = result ? ggml_concat(ctx, result, part, 0) : part;
    }
    return ggml_reshape_4d(ctx, result, input->ne[0], input->ne[1], input->ne[2], input->ne[3]);
}

ggml_tensor * llm_graph_context::build_hadamard_input(ggml_tensor * w, ggml_tensor * cur) const {
    if (!hadamard_rotations || hadamard_rotations->empty()) {
        return cur;
    }
    const auto it = hadamard_rotations->find(w);
    if (it == hadamard_rotations->end()) {
        return cur;
    }
    const auto & t = it->second;
    if (!t.segments.empty()) {
        const auto key = std::make_pair(cur, w);
        const auto cached = segmented_inputs.find(key);
        if (cached != segmented_inputs.end()) {
            return cached->second;
        }
        auto * rotated = llama_hadamard_segments_apply(ctx0, cur, t);
        segmented_inputs.emplace(key, rotated);
        return rotated;
    }
    const hadamard_input_key key { cur, t.rot, t.signs, t.perm_hd, t.perm_nk, t.perm_rep };
    const auto cached = hadamard_inputs.find(key);
    if (cached != hadamard_inputs.end()) {
        return cached->second;
    }
    if (t.perm_rep > 1) {
        // Tiled [hd, nk, rep] -> grouped [hd, rep, nk] feature order.
        cur = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);
        const int64_t ne1 = cur->ne[1], ne2 = cur->ne[2], ne3 = cur->ne[3];
        cur = ggml_reshape_4d(ctx0, cur, t.perm_hd, t.perm_nk, t.perm_rep, ne1*ne2*ne3);
        cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 0, 2, 1, 3));
        cur = ggml_reshape_4d(ctx0, cur, t.perm_hd*t.perm_nk*t.perm_rep, ne1, ne2, ne3);
    }
    if (t.signs) {
        cur = ggml_mul(ctx0, cur, t.signs);
    }
    cur = llama_mul_mat_hadamard(ctx0, cur, t.rot);
    hadamard_inputs.emplace(key, cur);
    return cur;
}

ggml_tensor * llm_graph_context::build_lora_mm(
          ggml_tensor * w,
          ggml_tensor * cur,
          ggml_tensor * w_s,
          ggml_tensor * in_s,
          ggml_prec     prec) const {
    ggml_tensor * cur_mm = build_hadamard_input(w, cur);

    ggml_tensor * res = ggml_mul_mat(ctx0, w, cur_mm);

    if (prec != GGML_PREC_DEFAULT) {
        ggml_prec_set_acc(res, prec);
    }

    if (in_s) {
        const bool fp8_scale = w->type == GGML_TYPE_F8_E4M3 &&
            (in_s->type == GGML_TYPE_F32 || in_s->type == GGML_TYPE_I32 || in_s->type == GGML_TYPE_I16);
        const bool i8_scale = w->type == GGML_TYPE_I8 &&
            (in_s->type == GGML_TYPE_F32 || in_s->type == GGML_TYPE_I32 || in_s->type == GGML_TYPE_I64);
        const bool i4_scale = w->type == GGML_TYPE_Q4_A32 &&
            (in_s->type == GGML_TYPE_F32 || in_s->type == GGML_TYPE_I32 || in_s->type == GGML_TYPE_I16);
        const bool mxfp4_scale = w->type == GGML_TYPE_MXFP4 && in_s->type == GGML_TYPE_I32;
        const bool exl3_signs = ggml_type_is_exl3(w->type) &&
            in_s->type == GGML_TYPE_F16 && ggml_nelements(in_s) == w->ne[0]*w->ne[2];
        if (!exl3_signs && ((!fp8_scale && !i8_scale && !i4_scale && !mxfp4_scale) ||
            ggml_nelements(in_s) != 1)) {
            throw std::runtime_error(format(
                "unsupported static activation scale '%s' for weight '%s'", in_s->name, w->name));
        }
        // Static compressed-tensors W8A8 quantizes the activation before the
        // dot product. Keep the scalar as an explicit MUL_MAT source so the
        // backend cannot mistake it for a post-matmul output scale.
        res->src[3] = in_s;
    }

    if (prec_policy) {
        prec_policy->apply(res);
    }

    if (w->type == GGML_TYPE_NVFP4 && prec == GGML_PREC_DEFAULT) {
        ggml_prec_set_acc(res, GGML_PREC_BF16);
    }

    if (w_s) {
        const bool fp8_group_scale = w->type == GGML_TYPE_F8_E4M3 &&
            w_s->type == GGML_TYPE_BF16 && w_s->ne[1] > 1;
        const bool bnb_scale = (w->type == GGML_TYPE_BNB_NF4 || w->type == GGML_TYPE_BNB_FP4) &&
            w_s->type == GGML_TYPE_I8;
        const bool gptq_ao_scale = w->type == GGML_TYPE_GPTQ_AO && w_s->type == GGML_TYPE_I8;
        const bool quanto_w4a16 = w->type == GGML_TYPE_Q4_1 && w_s->type == GGML_TYPE_I8 &&
            ggml_nelements(w_s) == 1;
        const bool w8a16_scale = w->type == GGML_TYPE_I8 && w_s->type == GGML_TYPE_I8 &&
            w_s->ne[0] >= static_cast<int64_t>(sizeof(ggml_w8a16_scale_header));
        const bool exl3_scale = ggml_type_is_exl3(w->type) &&
            w_s->type == GGML_TYPE_F16 && ggml_nelements(w_s) == w->ne[1]*w->ne[2];
        if ((w->type == GGML_TYPE_F8_E4M3 &&
             (w_s->type == GGML_TYPE_F32 || w_s->type == GGML_TYPE_I8 || fp8_group_scale ||
              is_dynamic_fp8_bf16_channel_scale(w, w_s, in_s))) ||
            (w->type == GGML_TYPE_I8 &&
             (w_s->type == GGML_TYPE_F32 || w_s->type == GGML_TYPE_F16 || w_s->type == GGML_TYPE_BF16)) ||
            bnb_scale || gptq_ao_scale || quanto_w4a16 || w8a16_scale || exl3_scale) {
            // A 128x128 FP8 block scale participates inside the dot-product and
            // INT8's per-token activation scale also participates inside the
            // dot-product. Keep either contract as an explicit third MUL_MAT
            // source for scale-aware backends.
            res->src[2] = w_s;
        } else {
            res = ggml_mul(ctx0, res, w_s);
        }
    }

    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float adapter_scale = lora.second;
        const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

        ggml_tensor * ab_cur = ggml_mul_mat(
                ctx0, lw->b,
                ggml_mul_mat(ctx0, lw->a, cur)
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

void llm_graph_context::build_mtp_chain_out(
          ggml_cgraph * gf,
          ggml_tensor * logits,
          ggml_tensor * tok,
          ggml_tensor * h_next) const {
    // the draft's own inputs are ancestors of every copy, so overwriting the stages is safe
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, tok, cparams.mtp_chain_tok));

    if (cparams.mtp_chain_p != nullptr) {
        // confidence as the step-by-step drafter's top-10 sampler reports it
        const int64_t n_vocab_head = logits->ne[0];
        const int64_t n_cand       = std::min<int64_t>(10, n_vocab_head);
        ggml_tensor * cand = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, logits, 1, n_vocab_head), ggml_top_k(ctx0, logits, n_cand));
        cand = ggml_soft_max(ctx0, ggml_reshape_2d(ctx0, cand, n_cand, 1));
        ggml_tensor * p = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, cand, 1, n_cand), ggml_argmax(ctx0, cand));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, p, cparams.mtp_chain_p));
    }
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, h_next, cparams.mtp_chain_h));
}

ggml_tensor * llm_graph_context::build_d2t_logits(
          ggml_tensor * cur,
          ggml_tensor * d2t,
              int64_t   n_vocab) const {
    // Scatter the compressed logits back into a full-vocab-shaped tensor (rest
    // filled -inf) so downstream verify/sampling code never has to know the draft
    // scored a reduced vocab. Same pattern as eagle3.cpp's d2t handling.
    const int64_t n_draft_vocab = cur->ne[0];
    const int64_t n_outputs     = cur->ne[1];

    GGML_ASSERT(d2t->ne[0] == n_draft_vocab);

    if (d2t->type == GGML_TYPE_I32 && !samplers.empty() &&
            llm_graph_all_outputs_have_samplers(ubatch, samplers, true)) {
        // Backend samplers already support an explicit candidate-id domain.
        // Keep the logits compact and let filtering map only its winners to
        // target token ids, avoiding a full-vocab fill/scatter and scan.
        res->t_logits_candidates = d2t;
        return cur;
    }
    // Raw-logits consumers, mixed backend/CPU batches, and legacy I64
    // mappings retain the exact dense representation.
    ggml_tensor * logits = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_outputs), -INFINITY);
    cur = ggml_set_rows(ctx0, logits,
            ggml_reshape_3d(ctx0, cur, 1,             n_draft_vocab, n_outputs),
            ggml_reshape_3d(ctx0, d2t, n_draft_vocab, 1,             1));
    cur = ggml_reshape_2d(ctx0, cur, n_vocab, n_outputs);
    cb(cur, "result_output_d2t", -1);
    return cur;
}

ggml_tensor * llm_graph_context::build_lora_mm_id(
          ggml_tensor * w,   // ggml_tensor * as
          ggml_tensor * cur, // ggml_tensor * b
          ggml_tensor * ids,
          ggml_tensor * w_s,
          ggml_tensor * w_in_s) const {
    if (expert_banks) {
        const auto bank = expert_banks->find(w);
        if (bank != expert_banks->end()) {
            if (loras && !loras->empty()) {
                throw std::runtime_error("LoRA on mixed-precision expert banks is not supported");
            }
            auto * flat_ids = ggml_reshape_1d(ctx0, ggml_is_contiguous(ids) ? ids : ggml_cont(ctx0, ids), ggml_nelements(ids));
            ggml_tensor * result = nullptr;
            for (const auto & group : bank->second) {
                auto * local_ids = ggml_get_rows(ctx0, group.ids, flat_ids);
                local_ids = ggml_reshape_2d(ctx0, local_ids, ids->ne[0], ids->ne[1]);
                auto * part = ggml_mul_mat_id(ctx0, group.weight, cur, local_ids);
                part->src[3] = group.scale;
                part->src[4] = group.input_scale;
                ggml_mul_mat_id_set_expert_window(part, 0, group.weight->ne[2]);
                if (prec_policy) prec_policy->apply(part);
                result = result ? ggml_add(ctx0, result, part) : part;
            }
            return result;
        }
    }
    ggml_tensor * cur_mm = build_hadamard_input(w, cur);

    ggml_tensor * res = ggml_mul_mat_id(ctx0, w, cur_mm, ids);

    if (ggml_type_is_exl3(w->type)) {
        // EXL3 experts: per-expert output scales (svh, F16 [n, n_expert]) and input signs
        // (suh, F16 [k, n_expert]) ride on the op as src[3] / src[4]; the executor applies them.
        GGML_ASSERT(w_s && w_s->type == GGML_TYPE_F16 && w_s->ne[0] == w->ne[1] && w_s->ne[1] == w->ne[2]);
        GGML_ASSERT(w_in_s && w_in_s->type == GGML_TYPE_F16 && w_in_s->ne[0] == w->ne[0] && w_in_s->ne[1] == w->ne[2]);
        res->src[3] = w_s;
        res->src[4] = w_in_s;
        w_s = nullptr;
    }

    if (prec_policy) {
        prec_policy->apply(res);
    }

    if (w->type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(res, GGML_PREC_BF16);
    }

    if (w_s) {
        const int64_t n_expert = w_s->ne[0];
        const int64_t n_tokens = cur->ne[2];
        ggml_tensor * s = ggml_reshape_3d(ctx0, w_s, 1, n_expert, 1);
        s = ggml_repeat_4d(ctx0, s, 1, n_expert, n_tokens, 1);
        s = ggml_get_rows(ctx0, s, ids);
        res = ggml_mul(ctx0, res, s);
    }
    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float alpha = lora.first->alpha;
        const float rank  = (float) lw->b->ne[0];
        const float scale = alpha ? lora.second * alpha / rank : lora.second;

        ggml_tensor * ab_cur = ggml_mul_mat_id(
                ctx0, lw->b,
                ggml_mul_mat_id(ctx0, lw->a, cur, ids),
                ids
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

ggml_tensor * llm_graph_context::build_norm(
         ggml_tensor * cur,
         ggml_tensor * mw,
         ggml_tensor * mb,
       llm_norm_type   type,
                 int   il) const {
    switch (type) {
        case LLM_NORM:       cur = ggml_norm    (ctx0, cur, hparams.f_norm_eps);     break;
        case LLM_NORM_RMS:   cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps); break;
        case LLM_NORM_GROUP:
            {
                cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]);
                cur = ggml_group_norm(ctx0, cur, hparams.n_norm_groups, hparams.f_norm_group_eps);
                cur = ggml_reshape_2d(ctx0, cur, cur->ne[0],    cur->ne[2]);
            } break;
    }

    if (mw || mb) {
        cb(cur, "norm", il);
    }

    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        if (mb) {
            cb(cur, "norm_w", il);
        }
    }

    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
    }

    return cur;
}


llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const {
    return build_qkv(layer, cur,
            n_embd_head, n_head,
            n_embd_head, n_head_kv,
            n_embd_head, n_head_kv,
            il);
}

llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head_q,
                  int64_t   n_head_q,
                  int64_t   n_embd_head_k,
                  int64_t   n_head_k,
                  int64_t   n_embd_head_v,
                  int64_t   n_head_v,
                      int   il,
                     bool   reshape) const {
    const int64_t n_embd_q = n_embd_head_q * n_head_q;
    const int64_t n_embd_k = n_embd_head_k * n_head_k;

    ggml_tensor * Qcur, * Kcur, * Vcur;

    if (layer.wqkv) {
        // fused QKV path
        ggml_tensor * qkv = build_lora_mm(layer.wqkv, cur, layer.wqkv_s, layer.wqkv_in_s);
        cb(qkv, "wqkv", il);
        if (layer.wqkv_b) {
            qkv = ggml_add(ctx0, qkv, layer.wqkv_b);
            cb(qkv, "wqkv_b", il);
        } else if (layer.wq_b && layer.wk_b && layer.wv_b) {
            // Fused weights may coexist with separate Q/K/V biases in legacy or custom GGUFs.
            ggml_tensor * qkv_b = ggml_concat(ctx0, ggml_concat(ctx0, layer.wq_b, layer.wk_b, 0), layer.wv_b, 0);
            qkv = ggml_add(ctx0, qkv, qkv_b);
            cb(qkv, "wqkv_b", il);
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            qkv = ggml_clamp(ctx0, qkv, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(qkv, "wqkv_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_view_3d(ctx0, qkv, n_embd_head_q, n_head_q, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_q), qkv->nb[1], 0);
            Kcur = ggml_view_3d(ctx0, qkv, n_embd_head_k, n_head_k, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_k), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_3d(ctx0, qkv, n_embd_head_v, n_head_v, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_v), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        } else {
            Qcur = ggml_view_2d(ctx0, qkv, n_embd_q, n_tokens, qkv->nb[1], 0);
            Kcur = ggml_view_2d(ctx0, qkv, n_embd_k, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_2d(ctx0, qkv, n_embd_head_v * n_head_v, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        }
        if (!reshape) {
            Qcur = ggml_cont(ctx0, Qcur);
            Kcur = ggml_cont(ctx0, Kcur);
            Vcur = ggml_cont(ctx0, Vcur);
        }
    } else {
        // separate Q/K/V path
        Qcur = build_lora_mm(layer.wq, cur, layer.wq_s, layer.wq_in_s);
        if (reshape) {
            cb(Qcur, "Qcur", il);
        }
        if (layer.wq_b) {
            Qcur = ggml_add(ctx0, Qcur, layer.wq_b);
            if (reshape) {
                cb(Qcur, "Qcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Qcur = ggml_clamp(ctx0, Qcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Qcur, "Qcur_clamped", il);
        }
        Kcur = build_lora_mm(layer.wk, cur, layer.wk_s, layer.wk_in_s);
        if (reshape) {
            cb(Kcur, "Kcur", il);
        }
        if (layer.wk_b) {
            Kcur = ggml_add(ctx0, Kcur, layer.wk_b);
            if (reshape) {
                cb(Kcur, "Kcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Kcur = ggml_clamp(ctx0, Kcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Kcur, "Kcur_clamped", il);
        }
        Vcur = build_lora_mm(layer.wv, cur, layer.wv_s, layer.wv_in_s);
        if (reshape) {
            cb(Vcur, "Vcur", il);
        }
        if (layer.wv_b) {
            Vcur = ggml_add(ctx0, Vcur, layer.wv_b);
            if (reshape) {
                cb(Vcur, "Vcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Vcur = ggml_clamp(ctx0, Vcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Vcur, "Vcur_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_q, n_head_q, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k, n_head_k, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head_v, n_head_v, n_tokens);
        }
    }

    if (reshape) {
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
    }

    return { Qcur, Kcur, Vcur };
}


ggml_tensor * llm_graph_context::build_ffn(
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
         ggml_tensor * up_in_s,
         ggml_tensor * gate_in_s,
         ggml_tensor * down_in_s) const {
    // NVFP4 support is currently restricted to
    // 1) LORA absence (*_s would be applied after LORA residual, which is incorrect)
    // 2) bias absense (*_s would be applied after bias addition, which is incorrect)
    // TODO: disambiguate LLM-architectural scales (which use *_s) from NVFP4 scale_2 (which also uses *_s currently)
    auto has_lora = [this](ggml_tensor * w) {
        if (!w) {
            return false;
        }
        for (const auto & lora : *loras) {
            if (lora.first->get_weight(w) != nullptr) {
                return true;
            }
        }
        return false;
    };

    GGML_ASSERT(!up_s   || !up_b   || !up   || up->type   != GGML_TYPE_NVFP4);
    GGML_ASSERT(!gate_s || !gate_b || !gate || gate->type != GGML_TYPE_NVFP4);
    GGML_ASSERT(!down_s || !down_b || !down || down->type != GGML_TYPE_NVFP4);
    GGML_ASSERT(!up_s   || !up   || up->type   != GGML_TYPE_NVFP4 || !has_lora(up));
    GGML_ASSERT(!gate_s || !gate || gate->type != GGML_TYPE_NVFP4 || !has_lora(gate));
    GGML_ASSERT(!down_s || !down || down->type != GGML_TYPE_NVFP4 || !has_lora(down));

    const auto is_dot_product_scale = [&has_lora](ggml_tensor * weight, ggml_tensor * scale,
            ggml_tensor * input_scale, ggml_tensor * bias) {
        return weight && scale &&
            ((weight->type == GGML_TYPE_F8_E4M3 &&
              (scale->type == GGML_TYPE_F32 || scale->type == GGML_TYPE_I8 ||
               // Preserve the existing post-bias/adapter scale ordering.
               (is_dynamic_fp8_bf16_channel_scale(weight, scale, input_scale) && !bias && !has_lora(weight)))) ||
             (weight->type == GGML_TYPE_I8 &&
              (scale->type == GGML_TYPE_F32 || scale->type == GGML_TYPE_F16 ||
               scale->type == GGML_TYPE_BF16 ||
               (scale->type == GGML_TYPE_I8 && scale->ne[0] >=
                    static_cast<int64_t>(sizeof(ggml_w8a16_scale_header))))) ||
             ((weight->type == GGML_TYPE_BNB_NF4 || weight->type == GGML_TYPE_BNB_FP4) &&
              scale->type == GGML_TYPE_I8) ||
             (weight->type == GGML_TYPE_GPTQ_AO && scale->type == GGML_TYPE_I8) ||
             (ggml_type_is_exl3(weight->type) &&
              scale->type == GGML_TYPE_F16) ||
             (weight->type == GGML_TYPE_Q4_1 && scale->type == GGML_TYPE_I8 &&
              ggml_nelements(scale) == 1));
    };

    const bool up_dot_scale   = is_dot_product_scale(up, up_s, up_in_s, up_b);
    const bool gate_dot_scale = is_dot_product_scale(gate, gate_s, gate_in_s, gate_b);
    const bool down_dot_scale = is_dot_product_scale(down, down_s, down_in_s, down_b);

    ggml_tensor * tmp = up ? build_lora_mm(up, cur, up_dot_scale ? up_s : nullptr, up_in_s) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (up_s && !up_dot_scale) {
        tmp = ggml_mul(ctx0, tmp, up_s);
        cb(tmp, "ffn_up_s", il);
    }

    if (gate) {
        switch (type_gate) {
            case LLM_FFN_SEQ:
                {
                    cur = build_lora_mm(gate, tmp, gate_dot_scale ? gate_s : nullptr, gate_in_s);
                    cb(cur, "ffn_gate", il);
                } break;
            case LLM_FFN_PAR:
                {
                    cur = build_lora_mm(gate, cur, gate_dot_scale ? gate_s : nullptr, gate_in_s);
                    cb(cur, "ffn_gate", il);
                } break;
        }

        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }

        if (gate_s && !gate_dot_scale) {
            cur = ggml_mul(ctx0, cur, gate_s);
            cb(cur, "ffn_gate_s", il);
        }

    } else {
        cur = tmp;
    }

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate && type_gate == LLM_FFN_PAR) {
                if (il >= 0) {
                    const float limit = hparams.swiglu_clamp_shexp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0)) {
                            cur = ggml_swiglu_clamp(ctx0, cur, tmp, limit);
                        } else {
                            tmp = ggml_clamp(ctx0, tmp, -limit, limit);
                            cb(tmp, "ffn_up_clamped", il);
                            ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                            cb(gate_act, "ffn_silu", il);
                            gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                            cb(gate_act, "ffn_silu_clamped", il);
                            cur = ggml_mul(ctx0, gate_act, tmp);
                        }
                        cb(cur, "ffn_swiglu_limited", il);
                        type_gate = LLM_FFN_SEQ;
                        break;
                    }
                }

                cur = ggml_swiglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_swiglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case LLM_FFN_GELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_gelu", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_RELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_reglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_reglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);

                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_sqr(relu)", il);
            } break;
        case LLM_FFN_SWIGLU:
            {
                cur = ggml_swiglu(ctx0, cur);
                cb(cur, "ffn_swiglu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI_MOE:
            if (gate && type_gate == LLM_FFN_PAR) {
                // same alpha/limit constants as gpt-oss
                const float alpha = 1.702f;
                const float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx0, cur, tmp, alpha, limit);
                cb(cur, "ffn_swiglu_oai", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                GGML_ABORT("LLM_FFN_SWIGLU_OAI_MOE requires a parallel gate");
            } break;
        case LLM_FFN_GEGLU:
            {
                cur = ggml_geglu(ctx0, cur);
                cb(cur, "ffn_geglu", il);
            } break;
        case LLM_FFN_REGLU:
            {
                cur = ggml_reglu(ctx0, cur);
                cb(cur, "ffn_reglu", il);
            } break;
        case LLM_FFN_SITU:
            GGML_ABORT("not yet supported");
        default:
            GGML_ABORT("fatal error");
    }

    if (gate && type_gate == LLM_FFN_PAR) {
        cur = ggml_mul(ctx0, cur, tmp);
        cb(cur, "ffn_gate_par", il);
    }

    if (down) {
    cur = build_lora_mm(down, cur, down_dot_scale ? down_s : nullptr, down_in_s);
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE || arch == LLM_ARCH_JAIS2) {
            // GLM4, GLM4_MOE, and JAIS2 seem to have numerical issues with half-precision accumulators
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
        }
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }

    if (down_s && !down_dot_scale) {
        cur = ggml_mul(ctx0, cur, down_s);
        cb(cur, "ffn_down_s", il);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_moe_ffn(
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
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * up_exps_s,
         ggml_tensor * gate_exps_s,
         ggml_tensor * down_exps_s,
         ggml_tensor * selected_experts_in,
         ggml_tensor * up_exps_in_s,
         ggml_tensor * gate_exps_in_s,
         ggml_tensor * down_exps_in_s) const {
    return build_moe_ffn(
        cur,
        gate_inp,  /* gate_inp_b  */ nullptr,
        up_exps,   /* up_exps_b   */ nullptr,
        gate_exps, /* gate_exps_b */ nullptr,
        down_exps, /* down_exps_b */ nullptr,
        exp_probs_b,
        n_expert,
        n_expert_used,
        type_op,
        norm_w,
        w_scale,
        gating_op,
        il,
        probs_in,
        gate_up_exps,
        /* gate_up_exps_b */ nullptr,
        up_exps_s,
        gate_exps_s,
        down_exps_s,
        selected_experts_in,
        up_exps_in_s,
        gate_exps_in_s,
        down_exps_in_s
    );
}

ggml_tensor * llm_graph_context::build_moe_ffn(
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
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * gate_up_exps_b,
         ggml_tensor * up_exps_s,
         ggml_tensor * gate_exps_s,
         ggml_tensor * down_exps_s,
         ggml_tensor * selected_experts_in,
         ggml_tensor * up_exps_in_s,
         ggml_tensor * gate_exps_in_s,
         ggml_tensor * down_exps_in_s) const {
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4; // for llama4, we apply the sigmoid-ed weights before the FFN

    ggml_tensor * logits = nullptr;

    if (probs_in == nullptr) {
        const ggml_prec router_prec =
            (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS || hparams.expert_router_f32)
                ? GGML_PREC_F32 : GGML_PREC_DEFAULT;
        logits = build_lora_mm(gate_inp, cur, nullptr, nullptr, router_prec); // [n_expert, n_tokens]
        cb(logits, "ffn_moe_logits", il);
    } else {
        logits = probs_in;
    }

    if (gate_inp_b) {
        logits = ggml_add(ctx0, logits, gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);
    }

    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
            {
                probs = ggml_soft_max(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:
            {
                probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
            {
                probs = logits; // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:
            {
                probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, logits)); // [n_expert, n_tokens]
            } break;
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);

    // add experts selection bias - introduced in DeepSeek V3
    // leave probs unbiased as it's later used to get expert weights
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, probs, exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // llama4 doesn't have exp_probs_b, and sigmoid is only used after top_k
    // see: https://github.com/meta-llama/llama-models/blob/699a02993512fb36936b1b0741e13c06790bcf98/models/llama4/moe.py#L183-L198
    if (arch == LLM_ARCH_LLAMA4) {
        selection_probs = logits;
    }

    if (arch == LLM_ARCH_GROVEMOE) {
        selection_probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // select top n_group_used expert groups
    // https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/modeling_deepseek.py#L440-L457
    if (hparams.n_expert_groups > 1 && n_tokens > 0) {
        const int64_t n_exp_per_group = n_expert / hparams.n_expert_groups;

        // organize experts into n_expert_groups
        ggml_tensor * selection_groups = ggml_reshape_3d(ctx0, selection_probs, n_exp_per_group, hparams.n_expert_groups, n_tokens); // [n_exp_per_group, n_expert_groups, n_tokens]

        ggml_tensor * group_scores = ggml_argsort_top_k(ctx0, selection_groups, 2); // [2, n_expert_groups, n_tokens]
        group_scores = ggml_get_rows(ctx0, ggml_reshape_4d(ctx0, selection_groups, 1, selection_groups->ne[0], selection_groups->ne[1], selection_groups->ne[2]), group_scores); // [1, 2, n_expert_groups, n_tokens]

        // get top n_group_used expert groups
        group_scores = ggml_sum_rows(ctx0, ggml_reshape_3d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2], group_scores->ne[3])); // [1, n_expert_groups, n_tokens]
        group_scores = ggml_reshape_2d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2]); // [n_expert_groups, n_tokens]

        ggml_tensor * expert_groups = ggml_argsort_top_k(ctx0, group_scores, hparams.n_group_used); // [n_group_used, n_tokens]
        cb(expert_groups, "ffn_moe_group_topk", il);

        // mask out the other groups
        selection_probs = ggml_get_rows(ctx0, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
        selection_probs = ggml_set_rows(ctx0, ggml_fill(ctx0, selection_groups, -INFINITY), selection_probs, expert_groups); // [n_exp_per_group, n_expert_groups, n_tokens]
        selection_probs = ggml_reshape_2d(ctx0, selection_probs, n_expert, n_tokens); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_masked", il);
    }

    // select experts
    ggml_tensor * selected_experts = selected_experts_in;
    if (selected_experts == nullptr) {
        selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        cb(selected_experts->src[0], "ffn_moe_argsort", il);
    }
    cb(selected_experts, "ffn_moe_topk", il);

    if (arch == LLM_ARCH_GROVEMOE && n_expert != hparams.n_expert) {
        // TODO: Use scalar div instead when/if implemented
        ggml_tensor * f_sel = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
        selected_experts = ggml_cast(ctx0, ggml_scale(ctx0, f_sel, 1.0f / float(hparams.n_group_experts)), GGML_TYPE_I32);
        probs = ggml_reshape_3d(ctx0, probs, 1, hparams.n_expert, n_tokens);
    } else {
        probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
    }

    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts); // [1, n_expert_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);


    if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        weights = ggml_soft_max(ctx0, weights); // [n_expert_used, n_tokens]
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_weights_softmax", il);
    }

    if (norm_w) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);

        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights); // [1, n_tokens]
        cb(weights_sum, "ffn_moe_weights_sum", il);

        if (arch == LLM_ARCH_DEEPSEEK41) {
            // model.py Gate.forward: weights / (sum + 1e-20); the sum can fall below the F16 clamp below
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, 1e-20f);
        } else if (hparams.expert_weights_norm_eps > 0.0f) {
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, hparams.expert_weights_norm_eps);
        } else {
            // Avoid division by zero, clamp to smallest number representable by F16
            weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        }
        cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

        weights = ggml_div(ctx0, weights, weights_sum); // [n_expert_used, n_tokens]
        cb(weights, "ffn_moe_weights_norm", il);

        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    }
    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }

    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);

    // Keep top-k and weight normalization adjacent for backend fusion, then
    // pack the narrow routing view before expert offload downloads it. This
    // uses the ordinary CONT operation rather than backend-specific transfers.
    if (llama_moe_ids_need_compaction(selected_experts, n_tokens,
            ggml_backend_sched_has_moe_cache(sched), { up_exps, gate_exps, down_exps, gate_up_exps })) {
        selected_experts = ggml_cont(ctx0, selected_experts);
        cb(selected_experts, "ffn_moe_topk_cont", il);
    }

    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);

    if (weight_before_ffn) {
        // repeat cur to [n_embd, n_expert_used, n_tokens]
        ggml_tensor * repeated = ggml_repeat_4d(ctx0, cur, n_embd, n_expert_used, n_tokens, 1);
        cur = ggml_mul(ctx0, repeated, weights);
        cb(cur, "ffn_moe_weighted", il);
    }

    ggml_tensor * up = nullptr;
    ggml_tensor * experts = nullptr;

    if (gate_up_exps) {
        // merged gate_up path: one mul_mat_id, then split into gate and up views
        ggml_tensor * gate_up = build_lora_mm_id(gate_up_exps, cur, selected_experts, up_exps_s, up_exps_in_s); // [n_ff*2, n_expert_used, n_tokens]
        cb(gate_up, "ffn_moe_gate_up", il);

        if (up_exps_s) {
            cb(gate_up, "ffn_moe_gate_up_scaled", il);
        }

        if (gate_up_exps_b) {
            gate_up = ggml_add_id(ctx0, gate_up, gate_up_exps_b, selected_experts);
            cb(gate_up, "ffn_moe_gate_up_biased", il);
        }

        const int64_t n_ff = gate_up->ne[0] / 2;
        cur = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], 0);
        cb(cur, "ffn_moe_gate", il);
        up  = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
        cb(up, "ffn_moe_up", il);
    } else {
        // separate gate and up path
        up = build_lora_mm_id(up_exps, cur, selected_experts, up_exps_s, up_exps_in_s); // [n_ff, n_expert_used, n_tokens]
        cb(up, "ffn_moe_up", il);

        if (up_exps_s) {
            cb(up, "ffn_moe_up_scaled", il);
        }

        if (up_exps_b) {
            up = ggml_add_id(ctx0, up, up_exps_b, selected_experts);
            cb(up, "ffn_moe_up_biased", il);
        }

        if (gate_exps) {
            cur = build_lora_mm_id(gate_exps, cur, selected_experts, gate_exps_s, gate_exps_in_s); // [n_ff, n_expert_used, n_tokens]
            cb(cur, "ffn_moe_gate", il);
        } else {
            cur = up;
        }

        if (gate_exps_s) {
            cb(cur, "ffn_moe_gate_scaled", il);
        }

        if (gate_exps_b) {
            cur = ggml_add_id(ctx0, cur, gate_exps_b, selected_experts);
            cb(cur, "ffn_moe_gate_biased", il);
        }
    }

    const bool has_gate = gate_exps || gate_up_exps;

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate_exps) {
                if (il >= 0) {
                    const float limit = hparams.swiglu_clamp_exp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        if (arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0) || arch == LLM_ARCH_HY_V4) {
                            cur = ggml_swiglu_clamp(ctx0, cur, up, limit);
                        } else {
                            up = ggml_clamp(ctx0, up, -limit, limit);
                            cb(up, "ffn_moe_up_clamped", il);
                            ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                            cb(gate_act, "ffn_moe_silu", il);
                            gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                            cb(gate_act, "ffn_moe_silu_clamped", il);
                            cur = ggml_mul(ctx0, gate_act, up);
                        }
                        cb(cur, "ffn_moe_swiglu_limited", il);
                        break;
                    }
                }
            }

            if (has_gate) {
                cur = ggml_swiglu_split(ctx0, cur, up);
                cb(cur, "ffn_moe_swiglu", il);
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_moe_silu", il);
            } break;
        case LLM_FFN_SITU:
            {
                // situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
                GGML_ASSERT(has_gate);
                const float beta = hparams.situ_beta;
                const float lb   = hparams.situ_linear_beta;

                // Keep separate up projection ahead of the SITU chain so backends can fuse SITU cleanly.
                if (!gate_up_exps) {
                    ggml_build_forward_expand(gf, up);
                }

                ggml_tensor * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/beta)), beta);
                act = ggml_mul(ctx0, act, ggml_sigmoid(ctx0, cur));
                if (lb > 0.0f) {
                    up = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up, 1.0f/lb)), lb);
                }
                cur = ggml_mul(ctx0, act, up);
                cb(cur, "ffn_moe_situ", il);
            } break;
        case LLM_FFN_GELU:
            if (has_gate) {
                cur = ggml_geglu_split(ctx0, cur, up);
                cb(cur, "ffn_moe_geglu", il);
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_moe_gelu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI_MOE:
            {
                // TODO: move to hparams?
                constexpr float alpha = 1.702f;
                constexpr float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx0, cur, up, alpha, limit);
                cb(cur, "ffn_moe_swiglu_oai", il);
            } break;
        case LLM_FFN_RELU:
            if (has_gate) {
                cur = ggml_reglu_split(ctx0, cur, up);
                cb(cur, "ffn_moe_reglu", il);
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_moe_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            if (has_gate) {
                // TODO: add support for gated squared relu
                GGML_ABORT("fatal error: gated squared relu not implemented");
            } else {
                cur = ggml_relu(ctx0, cur);
                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_moe_relu_sqr", il);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    experts = build_lora_mm_id(down_exps, cur, selected_experts, down_exps_s, down_exps_in_s); // [n_embd, n_expert_used, n_tokens]
    if (arch == LLM_ARCH_MISTRAL4) {
        // src1 can exceed F16 range.
        ggml_prec_set_src(experts, GGML_PREC_F32, 1);
    }
    cb(experts, "ffn_moe_down", il);

    if (down_exps_s) {
        cb(experts, "ffn_moe_down_scaled", il);
    }

    if (down_exps_b) {
        experts = ggml_add_id(ctx0, experts, down_exps_b, selected_experts);
        cb(experts, "ffn_moe_down_biased", il);
    }

    if (!weight_before_ffn) {
        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
    }

    ggml_build_forward_expand(gf, experts);

    ggml_tensor * cur_experts[LLAMA_MAX_EXPERTS] = { nullptr };

    assert(n_expert_used > 0);

    // Bound the add chain by this layer's routing count, even during warmup.
    // ref: https://github.com/ggml-org/llama.cpp/pull/14753
    const uint32_t n_expert_used_il = hparams.n_expert_used(il);
    // order the views before the adds
    for (uint32_t i = 0; i < n_expert_used_il; ++i) {
        cur_experts[i] = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1]);

        ggml_build_forward_expand(gf, cur_experts[i]);
    }

    // aggregate experts
    ggml_tensor * moe_out = cur_experts[0];

    for (uint32_t i = 1; i < n_expert_used_il; ++i) {
        moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);

        ggml_build_forward_expand(gf, moe_out);
    }

    if (n_expert_used_il == 1) {
        // avoid returning a non-contiguous tensor
        moe_out = ggml_cont(ctx0, moe_out);
    }

    cb(moe_out, "ffn_moe_out", il);

    return moe_out;
}

// Restore Hadamard-latent embedding rows to the primal basis after lookup.
// Shared drafters also use this path, including their noise-token views.
ggml_tensor * llm_graph_context::build_get_rows_embd(ggml_tensor * tok_embd, ggml_tensor * tokens) const {
    ggml_tensor * cur = ggml_get_rows(ctx0, tok_embd, tokens);
    if (hadamard_inverses) {
        const auto it = hadamard_inverses->find(tok_embd);
        if (it != hadamard_inverses->end()) {
            cur = llama_mul_mat_hadamard(ctx0, cur, it->second.rot);
            if (it->second.signs) {
                cur = ggml_mul(ctx0, cur, it->second.signs);
            }
        }
    }
    return cur;
}

// input embeddings with optional lora
ggml_tensor * llm_graph_context::build_inp_embd(ggml_tensor * tok_embd, float tok_scale, bool tok_bf16) const {
    const int64_t n_embd_inp = hparams.n_embd_inp();
    const int64_t n_embd     = hparams.n_embd;

    assert(n_embd_inp >= n_embd);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
    cb(inp->tokens, "inp_tokens", -1);
    ggml_set_input(inp->tokens);
    res->t_inp_tokens = inp->tokens;

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
    cb(inp->embd, "inp_embd", -1);
    ggml_set_input(inp->embd);

    // Share the fork's native latent-basis restoration in both text and mixed
    // branches; each select branch still owns independent graph inputs.
    auto build_tok = [&](ggml_tensor * ids) {
        ggml_tensor * cur = build_get_rows_embd(tok_embd, ids);

        // apply lora for embedding tokens if needed
        for (const auto & lora : *loras) {
            llama_adapter_lora_weight * lw = lora.first->get_weight(tok_embd);
            if (lw == nullptr) {
                continue;
            }

            const float adapter_scale = lora.second;
            const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

            ggml_tensor * inpL_delta = ggml_scale(ctx0, ggml_mul_mat(
                        ctx0, lw->b, // non-transposed lora_b
                        ggml_get_rows(ctx0, lw->a, ids)
                        ), scale);

            cur = ggml_add(ctx0, cur, inpL_delta);
        }

        if (tok_bf16) {
            // Gemma token embeddings preserve training-time BF16 rounding.
            // Keep this in the token branch so raw media rows are untouched.
            cur = ggml_cast(ctx0, cur, GGML_TYPE_BF16);
            cur = ggml_scale(ctx0, cur, tok_scale);
            cur = ggml_cast(ctx0, cur, GGML_TYPE_F32);
        }
        if (n_embd_inp != n_embd) {
            cur = ggml_pad(ctx0, cur, hparams.n_embd_inp() - n_embd, 0, 0, 0);
        }

        return cur;
    };

    // select one of the 3 inputs, based on the batch contents
    // ref: https://github.com/ggml-org/llama.cpp/pull/18550
    std::array<ggml_tensor *, 3> inps = {};

    // token embeddings path (ubatch.token != nullptr)
    inps[0] = build_tok(inp->tokens);

    // vector embeddings path (ubatch.embd != nullptr)
    inps[1] = inp->embd;

    // mixed path (ubatch.is_mixed()): set_rows the token rows into a copy of the embd rows, with its own inputs as select branches must not share tensors
    // TODO: use inp->tokens and inp->embd once ggml_build_forward_select allows it
    const bool has_mixed = llm_arch_supports_mixed_batch(arch) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;
    if (has_mixed) {
        const int64_t n_tok_rows = llm_graph_n_tok_rows(ubatch);

        inp->mixed_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tok_rows);
        cb(inp->mixed_tokens, "inp_mixed_tokens", -1);
        ggml_set_input(inp->mixed_tokens);

        inp->mixed_slots = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tok_rows);
        cb(inp->mixed_slots, "inp_mixed_slots", -1);
        ggml_set_input(inp->mixed_slots);

        inp->mixed_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->mixed_embd, "inp_mixed_embd", -1);
        ggml_set_input(inp->mixed_embd);

        // note: set_rows writes into its destination, so it gets a copy of the input
        inps[2] = ggml_set_rows(ctx0, ggml_dup(ctx0, inp->mixed_embd), build_tok(inp->mixed_tokens), inp->mixed_slots);
    }

    assert(ggml_are_same_shape (inps[0], inps[1]));
    assert(ggml_are_same_stride(inps[0], inps[1]));

    const int idx = ubatch.is_mixed() ? 2 : ubatch.token ? 0 : 1;

    ggml_tensor * cur = ggml_build_forward_select(gf, inps.data(), has_mixed ? 3 : 2, idx);

    if (n_embd_inp != n_embd) {
        cur = ggml_view_2d(ctx0, cur, n_embd, n_tokens, cur->nb[1], 0);
    }

    res->t_inp_embd = cur;

    // NOTE: For deepstack models, only apply scale to token inputs (ie text-only input).
    //  Raw embeddings are assumed to be multimodal inputs that should not be scaled.
    const bool scale_tok_only = hparams.f_embedding_scale != 0.0f && hparams.n_deepstack_layers > 0;

    // For Granite architecture
    if (hparams.f_embedding_scale != 0.0f && !scale_tok_only) {
        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_scale(ctx0, cur, hparams.f_embedding_scale);
    }

    // scale the token rows only, applied after the select so that the graph is the same for any batch contents
    inp->scale_tok = (tok_bf16 ? 1.0f : tok_scale)*(scale_tok_only ? hparams.f_embedding_scale : 1.0f);
    if (inp->scale_tok != 1.0f) {
        inp->scale_rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, ubatch.n_tokens);
        cb(inp->scale_rows, "inp_scale_rows", -1);
        ggml_set_input(inp->scale_rows);

        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_mul(ctx0, cur, inp->scale_rows);
    }

    cb(cur, "embd", -1);

    res->add_input(std::move(inp));

    // make sure the produced embeddings are immediately materialized in the ggml graph
    // ref: https://github.com/ggml-org/llama.cpp/pull/18599
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos() const {
    auto inp = std::make_unique<llm_graph_input_pos>(hparams.n_pos_per_embd());

    auto & cur = inp->pos;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t)n_tokens*hparams.n_pos_per_embd());
    ggml_set_input(cur);
    cb(cur, "inp_pos", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_attn_scale() const {
    auto inp = std::make_unique<llm_graph_input_attn_temp>(hparams.n_attn_temp_floor_scale, hparams.f_attn_temp_scale, hparams.f_attn_temp_offset);

    auto & cur = inp->attn_scale;

    // this need to be 1x1xN for broadcasting
    cur = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
    ggml_set_input(cur);
    cb(cur, "inp_attn_scale", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_out_ids() const {
    // note: when all tokens are output, we could skip this optimization to spare the ggml_get_rows() calls,
    //       but this would make the graph topology depend on the number of output tokens, which can interfere with
    //       features that require constant topology such as pipeline parallelism
    //       ref: https://github.com/ggml-org/llama.cpp/pull/14275#issuecomment-2987424471
    //if (n_outputs < n_tokens) {
    //    return nullptr;
    //}

    auto inp = std::make_unique<llm_graph_input_out_ids>(hparams, cparams, n_outputs);

    auto & cur = inp->out_ids;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
    ggml_set_input(cur);
    ggml_set_name(cur, "out_ids");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_mean() const {
    auto inp = std::make_unique<llm_graph_input_mean>(cparams);

    auto & cur = inp->mean;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, ubatch.n_seqs_unq);
    ggml_set_input(cur);
    ggml_set_name(cur, "mean");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cls() const {
    auto inp = std::make_unique<llm_graph_input_cls>(cparams, arch);

    auto & cur = inp->cls;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_seqs_unq);
    ggml_set_input(cur);
    ggml_set_name(cur, "cls");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cross_embd() const {
    auto inp = std::make_unique<llm_graph_input_cross_embd>(cross);

    auto & cur = inp->cross_embd;

    // if we have the output embeddings from the encoder, use them directly
    // TODO: needs more work to be correct, for now just use the tensor shape
    //if (cross->t_embd) {
    //    cur = ggml_view_tensor(ctx0, cross->t_embd);

    //    return cur;
    //}

    const auto n_embd = !cross->v_embd.empty() ? cross->n_embd : hparams.n_embd_inp();
    const auto n_enc  = !cross->v_embd.empty() ? cross->n_enc  : hparams.n_ctx_train;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_enc);
    ggml_set_input(cur);
    ggml_set_name(cur, "cross_embd");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_enc() const {
    auto inp = std::make_unique<llm_graph_input_pos_bucket>(hparams);

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tokens, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "pos_bucket_enc");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_dec() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_pos_bucket_kv>(hparams, mctx_cur);

    const auto n_kv = mctx_cur->get_n_kv();

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "pos_bucket_dec");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const {
    ggml_tensor * pos_bucket_1d = ggml_reshape_1d(ctx0, pos_bucket, pos_bucket->ne[0] * pos_bucket->ne[1]);
    cb(pos_bucket_1d, "pos_bucket_1d", -1);

    ggml_tensor * pos_bias = ggml_get_rows(ctx0, attn_rel_b, pos_bucket_1d);

    pos_bias = ggml_reshape_3d(ctx0, pos_bias, pos_bias->ne[0], pos_bucket->ne[0], pos_bucket->ne[1]);
    pos_bias = ggml_permute   (ctx0, pos_bias, 2, 0, 1, 3);
    pos_bias = ggml_cont      (ctx0, pos_bias);

    cb(pos_bias, "pos_bias", -1);

    return pos_bias;
}

ggml_tensor * llm_graph_context::build_lid_score(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * weights,
        ggml_tensor * mask,
                int   il,
               bool   allow_fused) const {
    GGML_ASSERT(q->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32);
    GGML_ASSERT(mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32);
    GGML_ASSERT(q->ne[0] == k->ne[0] && k->ne[1] == 1 && q->ne[3] == k->ne[3]);
    GGML_ASSERT(weights->ne[0] == q->ne[1] && weights->ne[1] == q->ne[2] &&
                weights->ne[2] == 1 && weights->ne[3] == q->ne[3]);
    GGML_ASSERT(mask->ne[0] == k->ne[2] && mask->ne[1] == q->ne[2] &&
                mask->ne[2] == 1 && mask->ne[3] > 0 && q->ne[3] % mask->ne[3] == 0);

    if (allow_fused && cparams.fused_lid && mask->type == GGML_TYPE_F16) {
        ggml_tensor * score = ggml_lightning_indexer(ctx0, q, k, weights, mask);
        res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score, il});
        return score;
    }

    // [N, T, H, S] -> [H, T, N, S] for ReLU and reduction. Weighting
    // must follow ReLU because learned head weights can be negative.
    ggml_tensor * kq = ggml_mul_mat(ctx0, ggml_permute(ctx0, k, 0, 2, 1, 3),
                                         ggml_permute(ctx0, q, 0, 2, 1, 3));
    kq = ggml_cont(ctx0, ggml_permute(ctx0, kq, 2, 1, 0, 3));
    cb(kq, "indexer_kq", il);
    ggml_tensor * score = ggml_sum_rows(ctx0, ggml_mul(ctx0, ggml_relu(ctx0, kq), weights));
    score = ggml_cont(ctx0, ggml_permute(ctx0, score, 2, 1, 0, 3));
    return ggml_add(ctx0, score, mask->type == GGML_TYPE_F32 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F32));
}

ggml_tensor * llm_graph_context::build_dsa_top_k(
        const llm_graph_input_attn_k_dsa * inp,
        ggml_tensor * q,
        ggml_tensor * weights,
                int   il) const {
    if (inp->selects_all()) {
        // Leave the query and weight projections disconnected. The key write
        // was expanded separately for later batches that exceed the budget.
        return nullptr;
    }

    ggml_tensor * k = inp->mctx->get_lid()->get_k(ctx0, il);
    const int64_t n_stream = k->ne[3];
    GGML_ASSERT(n_stream > 0 && n_tokens % n_stream == 0);
    GGML_ASSERT(q->ne[2] == n_tokens && weights->ne[1] == n_tokens);
    const int64_t n_tps = n_tokens / n_stream;
    q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], n_tps, n_stream,
            q->nb[1], q->nb[2], q->nb[2]*n_tps, 0);
    weights = ggml_view_4d(ctx0, weights, weights->ne[0], n_tps, 1, n_stream,
            weights->nb[1], weights->nb[1]*n_tps, weights->nb[1]*n_tps, 0);

    // Scale the small weight tensor before scoring the entire key history.
    weights = ggml_scale(ctx0, weights, 1.0f / sqrtf(float(q->ne[0]*q->ne[1])));
    cb(weights, "indexer_weights", il);
    ggml_tensor * score = build_lid_score(q, k, weights, inp->get_kq_mask_lid(), il);
    cb(score, "indexer_score", il);

    const int64_t count = std::min<int64_t>(score->ne[0], hparams.indexer_top_k);
    GGML_ASSERT(count > 0 && count <= INT32_MAX);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, int(count));
    cb(top_k, "top_k", il);
    return top_k;
}

ggml_tensor * llm_graph_context::build_lid_mask(ggml_tensor * mask, ggml_tensor * top_k) const {
    const auto key = std::make_pair(mask, top_k);
    const auto it = lid_masks.find(key);
    if (it != lid_masks.end()) {
        return it->second;
    }

    const int64_t n_kv = mask->ne[0];
    const int64_t n_tps = mask->ne[1];
    const int64_t n_stream = mask->ne[3];
    const int64_t count = top_k->ne[0];
    GGML_ASSERT(mask->ne[2] == 1 && top_k->type == GGML_TYPE_I32 && count > 0 && count <= n_kv);
    GGML_ASSERT(top_k->ne[1] == n_tps && top_k->ne[2] == 1 && top_k->ne[3] == n_stream);

    // SET_ROWS addresses axis 1. Keep the token and stream axes distinct.
    ggml_tensor * ids = ggml_reshape_3d(ctx0, top_k, count, n_tps, n_stream);
    ggml_tensor * selected = ggml_fill(ctx0, mask, -INFINITY);
    selected = ggml_reshape_4d(ctx0, selected, 1, n_kv, n_tps, n_stream);

    // The mask supplies only a shape for this out-of-place fill. A fresh leaf
    // for every indexer would retain its storage for the entire graph.
    ggml_tensor * zeros = ggml_fill(ctx0, ggml_view_1d(ctx0, mask, ggml_nelements(top_k), 0), 0.0f);
    zeros = ggml_reshape_4d(ctx0, zeros, 1, count, n_tps, n_stream);
    selected = ggml_set_rows(ctx0, selected, zeros, ids);
    selected = ggml_reshape_4d(ctx0, selected, n_kv, n_tps, 1, n_stream);
    selected = ggml_add(ctx0, selected, mask);
    lid_masks.emplace(key, selected);
    return selected;
}

ggml_tensor * llm_graph_context::build_attn_mha(
         ggml_tensor * q,
         ggml_tensor * k,
         ggml_tensor * v,
         ggml_tensor * kq_b,
         ggml_tensor * kq_mask,
         ggml_tensor * sinks,
         ggml_tensor * v_mla,
             int64_t   n_kv_max,
               float   kq_scale,
                 int   il,
                bool   sparse_mask,
         ggml_tensor * bias_idxs) const {
    // q is still [D, n_head_q, n_query] here. The selector contract is before
    // the attention-specific permutation below, and row zero is the causal
    // boundary for a multi-token microbatch.
    cb(q, "Qcur_routing", il);

    const bool v_trans = v->nb[1] > v->nb[2];

    // a turbo K cache zero-pads each head to a multiple of 128
    if (q->ne[0] < k->ne[0]) {
        q = ggml_pad(ctx0, q, k->ne[0] - q->ne[0], 0, 0, 0);
    }

    // split the batch into streams if needed
    const auto n_stream = k->ne[3];

    // the stream dim steps over one stream's worth of dim-2 (tokens): (ne[2]/n_stream) rows of stride nb[2].
    // q->nb[3]/n_stream only equals that for a contiguous q; nope-only MLA (glm5-next) passes a permuted
    // q_absorbed where nb[3] != ne[2]*nb[2], so using nb[3] read another head's queries for streams s >= 1.
    q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream, q->nb[1], q->nb[2], q->nb[2]*(q->ne[2]/n_stream), 0);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);

    // TODO: TurboQuant pre-rotate-queries optimization (WIP — PPL 23.5 vs 6.19 target)
    // The graph-side rotation approach works mechanically (ggml_mul_mat rotates correctly)
    // but gives 4x worse PPL than dequant-side rotation for unknown reasons.
    // Keeping dequant inverse rotation for now until this is resolved.
    // See: docs/turbo-speed-investigation.md for full debugging history

    ggml_tensor * cur;

    const bool use_flash_attn = cparams.flash_attn && (!kq_b || bias_idxs);
    if (use_flash_attn) {
        GGML_ASSERT(!kq_b || bias_idxs);

        if (v_trans) {
            v = ggml_transpose(ctx0, v);
        }

        // this can happen when KV cache is not used (e.g. an embedding model with non-causal attn)
        if (k->type == GGML_TYPE_F32) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        }

        if (v->type == GGML_TYPE_F32) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        }

        cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                                  hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN, cur, il});

        ggml_flash_attn_ext_set_bias(cur, kq_b, bias_idxs);
        ggml_flash_attn_ext_set_sinks(cur, sinks);
        GGML_ASSERT(n_kv_max >= 0 && n_kv_max <= INT32_MAX);
        ggml_flash_attn_ext_set_n_kv_max(cur, static_cast<int32_t>(n_kv_max));
        ggml_flash_attn_ext_set_prec (cur, GGML_PREC_F32);
        ggml_flash_attn_ext_set_sparse_mask(cur, sparse_mask);

        if (v_mla) {
            // turbo V decodes in the FWHT domain (see build_attn_v_unrotate): restore the latent before
            // the up-projection, which an output-side unrotate would come after. cur is the fresh FA output.
            if (ggml_is_turbo_kv_type(v->type) && cur->ne[0] % 128 == 0) {
                cur = ggml_turbo_wht(ctx0, cur, 1); // 1 = inverse
            }
#if 0
            // v_mla can be applied as a matrix-vector multiplication with broadcasting across dimension 3 == n_tokens.
            // However, the code is optimized for dimensions 0 and 1 being large, so this is inefficient.
            cur = ggml_reshape_4d(ctx0, cur, v_mla->ne[0], 1, n_head, n_tokens);
            cur = ggml_mul_mat(ctx0, v_mla, cur);
#else
            // It's preferable to do the calculation as a matrix-matrix multiplication with n_tokens in dimension 1.
            // The permutations are noops and only change how the tensor data is interpreted.
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_mul_mat(ctx0, v_mla, cur);
            cb(cur, "fattn_mla", il);
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_cont(ctx0, cur); // Needed because ggml_reshape_2d expects contiguous inputs.
#endif
        }

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
    } else {
        if (kq_b && bias_idxs) {
            // convert the indexed bias to dense and add to kq_mask (matching FA bias scaling)
            ggml_tensor * bias_table = ggml_cont(ctx0, ggml_permute(ctx0, kq_b, 1, 0, 2, 3));
            ggml_tensor * bias_dense = ggml_get_rows(ctx0, bias_table, bias_idxs);
            bias_dense = ggml_reshape_4d(ctx0, bias_dense, q->ne[2], bias_idxs->ne[0], q->ne[1], n_stream);
            bias_dense = ggml_permute(ctx0, bias_dense, 2, 0, 1, 3);
            bias_dense = ggml_cast(ctx0, bias_dense, kq_mask->type);
            cb(bias_dense, "kq_bias", il);
            kq_mask = ggml_add(ctx0, bias_dense, kq_mask);
            cb(kq_mask, "kq_mask_bias", il);
        }

        ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);
        cb(kq, "kq", il);

        // note: this op tends to require high floating point range
        //       while for some models F16 is enough, for others it is not, so we default to F32 here
        ggml_mul_mat_set_prec(kq, GGML_PREC_F32);

        if (arch == LLM_ARCH_GROK) {
            // need to do the following:
            // multiply by attn_output_multiplier
            // and then :
            // kq = 30 * tanh(kq / 30)
            // before the softmax below

            kq = ggml_tanh(ctx0, ggml_scale(ctx0, kq, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping));
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled", il);
        }

        if (hparams.attn_soft_cap) {
            kq = ggml_scale(ctx0, kq, 1.0f / hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_1", il);
            kq = ggml_tanh (ctx0, kq);
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_2", il);
        }

        if (kq_b && !bias_idxs) {
            kq = ggml_add(ctx0, kq, kq_b);
            cb(kq, "kq_plus_kq_b", il);
        }

        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
        ggml_soft_max_add_sinks(kq, sinks);
        cb(kq, "kq_soft_max", il);

        if (!v_trans) {
            // note: avoid this branch
            v = ggml_cont(ctx0, ggml_transpose(ctx0, v));
            cb(v, "v_cont", il);
        }

        ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);
        cb(kqv, "kqv", il);

        // for MLA with the absorption optimization, we need to "decompress" from MQA back to MHA
        if (v_mla) {
            kqv = ggml_mul_mat(ctx0, v_mla, kqv);
            cb(kqv, "kqv_mla", il);
        }

        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);

        // recombine streams
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);

        if (!cparams.offload_kqv) {
            // all nodes between the KV store and the attention output are run on the CPU
            ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        }
    }

    // TODO: TurboQuant V inverse rotation (WIP — part of pre-rotate-queries optimization)
    // See comment above for status

    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_attn_v_unrotate(
        ggml_tensor * cur,
        ggml_tensor * v,
        ggml_tensor * v_rot,
        ggml_tensor * vmean,
                int   il) const {
    // TurboQuant V un-rotation at graph level (CUDA graph compatible).
    // Ragged V can opt into the same contract while using an F16 cache by writing rotated-domain V.
    const bool turbo_v_rotated = ggml_is_turbo_kv_type(v->type);
    const bool ragged_v_rotated = v->type == GGML_TYPE_F16 && turbo_ragged_v_rotated_enabled();
    if (turbo_v_rotated || ragged_v_rotated) {
        if (cur->ne[0] % 128 == 0) {
            cur = ggml_cont(ctx0, cur);  // force copy to break potential aliasing
            cur = ggml_turbo_wht(ctx0, cur, 1);  // 1 = inverse

            // V-mean tap: restore mu_V once (weights sum to 1 -> mean re-enters as a constant).
            // View this layer's prefix of the pdim-wide mu row: narrower layers must still restore
            // or encode-side subtraction leaves V shifted by -mu. TURBO8_0 is tap-gated, so its
            // encoder did not subtract the mean and there is nothing to restore.
            if (v->type != GGML_TYPE_TURBO8_0 && vmean && vmean->ne[0] >= cur->ne[0]) {
                ggml_tensor * mu = ggml_view_2d(ctx0, vmean, cur->ne[0], 1,
                        vmean->nb[1], (size_t) il * vmean->nb[1]);
                cur = ggml_add(ctx0, cur, mu);
            }
        }
    } else if (v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
    }

    return cur;
}

llm_graph_input_attn_no_cache * llm_graph_context::build_attn_inp_no_cache() const {
    auto inp = std::make_unique<llm_graph_input_attn_no_cache>(hparams, cparams);

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // note: there is no KV cache, so the number of KV values is equal to the number of tokens in the batch
    inp->self_kq_mask = ggml_new_tensor_4d(ctx0, type_mask, n_tokens, n_tokens, 1, 1);
    ggml_set_input(inp->self_kq_mask);
    cb(inp->self_kq_mask, "self_kq_mask", -1);

    inp->self_kq_mask_cnv = inp->self_kq_mask;

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        inp->self_kq_mask_swa = ggml_new_tensor_4d(ctx0, type_mask, n_tokens, n_tokens, 1, 1);
        ggml_set_input(inp->self_kq_mask_swa);

        inp->self_kq_mask_swa_cnv = inp->self_kq_mask_swa;
    } else {
        inp->self_kq_mask_swa     = nullptr;
        inp->self_kq_mask_swa_cnv = nullptr;
    }

    return (llm_graph_input_attn_no_cache *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_no_cache * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    GGML_UNUSED(n_tokens);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->get_kq_mask_swa() : inp->get_kq_mask();

    // [TAG_NO_CACHE_PAD]
    // TODO: if ubatch.equal_seqs() == true, we can split the three tensors below into ubatch.n_seqs_unq streams
    //       but it might not be worth it: https://github.com/ggml-org/llama.cpp/pull/15636
    //assert(!ubatch.equal_seqs() || (k_cur->ne[3] == 1 && k_cur->ne[3] == ubatch.n_seqs_unq));

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_kv> build_attn_inp_kv_impl(
           ggml_context * ctx0,
    ggml_backend_sched_t sched,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur,
    const llama_tree_mask * tree_mask = nullptr,
    const llama_kv_attention_operator_metadata * selected_metadata = nullptr,
    bool direct_attention = false,
    std::shared_ptr<const llama_kv_attention_exact_graph_plan> exact_graph_plan = nullptr,
    llama_kv_attention_execution_metrics * kv_attention_metrics = nullptr,
    llama_kv_attention_telemetry * kv_attention_telemetry = nullptr,
    bool dense_attention = false,
    bool packed_attention = false,
    llama_kv_attention_packed_cache * packed_cache = nullptr,
    bool native_sparse_mask = false) {

    struct packed_graph_build_guard {
        const llama_kv_cache_context * mctx;
        bool committed = false;

        ~packed_graph_build_guard() {
            if (committed) {
                return;
            }
            if (mctx != nullptr) {
                const_cast<llama_kv_cache_context *>(mctx)->finish(false);
            }
        }
    } build_guard { mctx_cur };
    GGML_UNUSED(packed_cache);

    auto inp = std::make_unique<llm_graph_input_attn_kv>(hparams, cparams, mctx_cur,
            tree_mask, kv_attention_metrics, kv_attention_telemetry);

    if (selected_metadata != nullptr && selected_metadata->enabled()) {
        inp->selected_attention = true;
        inp->direct_attention = direct_attention;
        inp->dense_attention = dense_attention;
        inp->packed_attention = packed_attention;
        inp->selected_metadata = *selected_metadata;
        if (dense_attention && packed_attention) {
            throw std::runtime_error("selected attention cannot be both dense and packed");
        }
        if (dense_attention) {
            const auto * pager = mctx_cur->get_kv_pager();
            if (pager == nullptr) {
                throw std::runtime_error("dense selected attention has no pager geometry");
            }
            const auto eligibility = llama_kv_attention_dense_view_check(
                    *selected_metadata, pager->snapshot().physical_page_count);
            if (!eligibility.eligible) {
                throw std::runtime_error(std::string("dense selected attention is ineligible: ") +
                        eligibility.reason);
            }
            inp->dense_source_row_begin = eligibility.source_row_begin;
        }
        if (!direct_attention && !dense_attention && !packed_attention &&
                !mctx_cur->selected_attention_rows(
                    selected_metadata->native_positions(), inp->selected_rows)) {
            throw std::runtime_error("selected KV attention rows are not available");
        }
        if (!direct_attention && !dense_attention && !packed_attention) {
            inp->self_selected_idxs = ggml_new_tensor_1d(
                    ctx0, GGML_TYPE_I32, selected_metadata->get_n_kv());
            ggml_set_input(inp->self_selected_idxs);
            ggml_set_name(inp->self_selected_idxs, "kv_selected_row_ids");
        } else if (packed_attention) {
            const auto * pager = mctx_cur->get_kv_pager();
            if (pager == nullptr) {
                throw std::runtime_error("packed selected attention has no pager");
            }
            const auto & packed_pages = selected_metadata->page_table();
            if (packed_pages.empty()) {
                throw std::runtime_error("packed selected attention has no selected pages");
            }
            const auto pager_snapshot = pager->snapshot();
            const uint32_t page_tokens = pager_snapshot.geometry.page_tokens;
            if (page_tokens == 0) {
                throw std::runtime_error("packed selected attention has invalid page geometry");
            }
            // Allocate only the selected compact extent. These graph-owned
            // tensors are staging for one layer at a time; graph liveness
            // allows their storage to be reused by later layer consumers.
            const uint32_t packed_row_capacity = llama_kv_attention_packed_row_capacity(
                    *selected_metadata, page_tokens);
            if (packed_row_capacity == 0 ||
                    packed_row_capacity > pager_snapshot.physical_rows) {
                throw std::runtime_error("packed selected attention row capacity overflows");
            }
            inp->packed_row_capacity = uint32_t(packed_row_capacity);
            inp->packed_page_tokens = page_tokens;
            if (!llama_kv_attention_packed_page_layout(*selected_metadata, page_tokens,
                    pager_snapshot.physical_rows, inp->packed_pages_host,
                    inp->packed_positions, inp->packed_mask)) {
                throw std::runtime_error("packed selected page layout is invalid");
            }
            const auto storage_device = pager->residency_storage_tensor() != nullptr
                ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(
                    pager->residency_storage_tensor()->buffer)) : nullptr;
            ggml_backend_t packed_backend = nullptr;
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                ggml_backend_t candidate = ggml_backend_sched_get_backend(sched, i);
                if (candidate && ggml_backend_get_device(candidate) == storage_device) {
                    packed_backend = candidate;
                    break;
                }
            }
            if (packed_backend == nullptr) {
                throw std::runtime_error("packed selected attention backend is unavailable");
            }
            inp->packed_backend = packed_backend;
            inp->packed_pages = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 2, packed_pages.size());
            ggml_set_input(inp->packed_pages);
            ggml_set_name(inp->packed_pages, "kv_packed_pages");
            ggml_backend_sched_set_tensor_backend(sched, inp->packed_pages, packed_backend);
            const auto layer_ids = mctx_cur->get_layer_ids();
            ggml_tensor * first_source_k = mctx_cur->get_k(ctx0, int32_t(layer_ids.front()));
            ggml_tensor * first_source_v = mctx_cur->get_v(ctx0, int32_t(layer_ids.front()));
            if (first_source_k == nullptr || first_source_v == nullptr ||
                    first_source_k->type != GGML_TYPE_TURBO4_0 ||
                    first_source_v->type != GGML_TYPE_TURBO4_0 ||
                    first_source_k->ne[3] != 1 || first_source_v->ne[3] != 1 ||
                    first_source_k->ne[2] < int64_t(packed_row_capacity) ||
                    first_source_v->ne[2] < int64_t(packed_row_capacity)) {
                throw std::runtime_error("packed selected attention has invalid cache views");
            }
            inp->packed_staging_k = ggml_new_tensor_4d(ctx0, first_source_k->type,
                    first_source_k->ne[0], first_source_k->ne[1], packed_row_capacity, 1);
            inp->packed_staging_v = ggml_new_tensor_4d(ctx0, first_source_v->type,
                    first_source_v->ne[0], first_source_v->ne[1], packed_row_capacity, 1);
            if (inp->packed_staging_k == nullptr || inp->packed_staging_v == nullptr) {
                throw std::runtime_error("packed selected attention shared staging allocation failed");
            }
            ggml_set_name(inp->packed_staging_k, "kv_packed_staging_k");
            ggml_set_name(inp->packed_staging_v, "kv_packed_staging_v");
            ggml_backend_sched_set_tensor_backend(sched, inp->packed_staging_k, packed_backend);
            ggml_backend_sched_set_tensor_backend(sched, inp->packed_staging_v, packed_backend);
            for (const uint32_t layer_id : layer_ids) {
                ggml_tensor * source_k = mctx_cur->get_k(ctx0, int32_t(layer_id));
                ggml_tensor * source_v = mctx_cur->get_v(ctx0, int32_t(layer_id));
                if (source_k == nullptr || source_v == nullptr ||
                        source_k->type != GGML_TYPE_TURBO4_0 ||
                        source_v->type != GGML_TYPE_TURBO4_0 ||
                        source_k->ne[3] != 1 || source_v->ne[3] != 1 ||
                        source_k->ne[2] < int64_t(packed_row_capacity) ||
                        source_v->ne[2] < int64_t(packed_row_capacity)) {
                    throw std::runtime_error("packed selected attention has invalid cache views");
                }
                llm_graph_input_attn_kv::packed_layer layer;
                layer.layer_id = layer_id;
                layer.row_capacity = uint32_t(packed_row_capacity);
                layer.source_k = source_k;
                layer.source_v = source_v;
                // Each layer has a distinct view node for its copy operations,
                // while all views alias the same graph-owned staging slab.
                // The transformer graph orders layer N+1's K/V producers
                // after layer N's attention consumes these bytes.
                layer.k = ggml_view_4d(ctx0, inp->packed_staging_k,
                        inp->packed_staging_k->ne[0], inp->packed_staging_k->ne[1],
                        packed_row_capacity, 1, inp->packed_staging_k->nb[1],
                        inp->packed_staging_k->nb[2], inp->packed_staging_k->nb[3], 0);
                layer.v = ggml_view_4d(ctx0, inp->packed_staging_v,
                        inp->packed_staging_v->ne[0], inp->packed_staging_v->ne[1],
                        packed_row_capacity, 1, inp->packed_staging_v->nb[1],
                        inp->packed_staging_v->nb[2], inp->packed_staging_v->nb[3], 0);
                if (layer.k == nullptr || layer.v == nullptr) {
                    throw std::runtime_error("packed selected attention staging tensor allocation failed");
                }
                ggml_set_name(layer.k, source_k->name);
                ggml_set_name(layer.v, source_v->name);
                // KV_PACK writes every bucket, zeroing invalid rows on-device.
                // Unlike copying a full canonical page, this never consumes
                // stale/NaN tail bytes following a promotion or slot reuse.
                if (kv_attention_metrics != nullptr) {
                    const uint64_t staging_bytes = uint64_t(ggml_nbytes(layer.k)) +
                        uint64_t(ggml_nbytes(layer.v));
                    kv_attention_metrics->packed_storage_bytes = std::max(
                            kv_attention_metrics->packed_storage_bytes, staging_bytes);
                }
                inp->packed_layers.push_back(std::move(layer));
            }

        } else {
            const auto * pager = mctx_cur->get_kv_pager();
            if (pager == nullptr || pager->residency_storage_tensor() == nullptr) {
                throw std::runtime_error("direct paged attention has no physical storage");
            }
            inp->direct_storage = pager->residency_storage_tensor();
            inp->direct_bytes_per_slot = pager->residency_bytes_per_slot();
            const auto & geometry = pager->snapshot().geometry;
            inp->direct_layer_k_offsets = geometry.layer_k_offsets;
            inp->direct_layer_v_offsets = geometry.layer_v_offsets;
            inp->direct_layer_ids = geometry.model_layer_ids;
            const auto cache_layer_ids = mctx_cur->get_layer_ids();
            if (inp->direct_layer_ids != cache_layer_ids) {
                throw std::runtime_error("direct paged attention layer ordinal map disagrees with cache");
            }
            bool duplicate_layer_id = false;
            for (size_t i = 0; i < inp->direct_layer_ids.size() && !duplicate_layer_id; ++i) {
                duplicate_layer_id = std::find(inp->direct_layer_ids.begin(),
                        inp->direct_layer_ids.begin() + i, inp->direct_layer_ids[i]) !=
                        inp->direct_layer_ids.begin() + i;
            }
            if (inp->direct_bytes_per_slot == 0 ||
                inp->direct_layer_k_offsets.empty() ||
                inp->direct_layer_k_offsets.size() != inp->direct_layer_v_offsets.size() ||
                inp->direct_layer_k_offsets.size() != geometry.layer_k_page_bytes.size() ||
                inp->direct_layer_k_offsets.size() != geometry.layer_v_page_bytes.size() ||
                inp->direct_layer_ids.size() != inp->direct_layer_k_offsets.size() ||
                duplicate_layer_id) {
                throw std::runtime_error("direct paged attention has incomplete slot geometry");
            }
            // Device descriptors track the admitted resident map, not the
            // logical context length. Maps may change in place while their
            // active count remains within this reusable bound.
            const uint64_t page_capacity64 = pager->snapshot().physical_page_count;
            const uint64_t row_capacity64 = page_capacity64 *
                pager->snapshot().geometry.page_tokens;
            if (page_capacity64 < selected_metadata->page_table().size() ||
                    page_capacity64 == 0 || page_capacity64 > UINT32_MAX ||
                    row_capacity64 > UINT32_MAX) {
                throw std::runtime_error("direct paged attention capacity overflows");
            }
            inp->direct_page_capacity = uint32_t(page_capacity64);
            inp->direct_row_capacity = uint32_t(row_capacity64);
            inp->direct_physical_page_count = pager->snapshot().physical_page_count;
            if (inp->direct_physical_page_count == 0) {
                throw std::runtime_error("direct paged attention has no physical page capacity");
            }
            inp->direct_active_page_count = uint32_t(selected_metadata->page_table().size());
            inp->direct_active_row_count = selected_metadata->get_n_kv();
            inp->direct_active_tail_length = selected_metadata->page_table().back().row_count;
            inp->direct_selection_generation = selected_metadata->graph_content_key();
            inp->direct_explicit_native_metadata = false;
            inp->direct_pages_host.resize(inp->direct_page_capacity, {
                    UINT32_MAX, UINT32_MAX, 0, 0, -1 });
            size_t page_index = 0;
            for (const auto & page : selected_metadata->page_table()) {
                inp->direct_pages_host[page_index++] = {
                        page.logical_page, page.source_physical_slot,
                        page.compact_row_begin, page.row_count,
                        page.native_position_begin };
            }
            if (!build_paged_row_lookup(inp->direct_pages_host,
                    inp->direct_active_page_count, inp->direct_row_capacity,
                    inp->direct_row_lookup_host)) {
                throw std::runtime_error("direct paged attention row lookup geometry is invalid");
            }
            inp->direct_pages = ggml_new_tensor_1d(ctx0, GGML_TYPE_I8,
                    int64_t(sizeof(ggml_flash_attn_ext_paged_turbo4_device_control) +
                        inp->direct_page_capacity * sizeof(inp->direct_pages_host[0]) +
                        inp->direct_row_capacity * sizeof(inp->direct_row_lookup_host[0])));
            inp->direct_native_positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64,
                    inp->direct_row_capacity);
            inp->direct_native_mask = ggml_new_tensor_1d(ctx0, GGML_TYPE_I8,
                    inp->direct_row_capacity);
            inp->direct_query_positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64,
                    selected_metadata->query_positions().size());
            ggml_set_input(inp->direct_pages);
            ggml_set_input(inp->direct_native_positions);
            ggml_set_input(inp->direct_native_mask);
            ggml_set_input(inp->direct_query_positions);
            ggml_set_name(inp->direct_pages, "kv_direct_page_table");
            ggml_set_name(inp->direct_native_positions, "kv_direct_native_positions");
            ggml_set_name(inp->direct_native_mask, "kv_direct_native_mask");
            ggml_set_name(inp->direct_query_positions, "kv_direct_query_positions");

            // Graph inputs normally default to the CPU scheduler backend.
            // These four arrays are dereferenced by the CUDA kernel, so bind
            // them to the same device as the persistent pager slab up front;
            // otherwise a host input would be passed as a device pointer.
            const auto storage_device = ggml_backend_buft_get_device(
                    ggml_backend_buffer_get_type(inp->direct_storage->buffer));
            ggml_backend_t direct_backend = nullptr;
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                ggml_backend_t candidate = ggml_backend_sched_get_backend(sched, i);
                if (candidate && ggml_backend_get_device(candidate) == storage_device) {
                    direct_backend = candidate;
                    break;
                }
            }
            if (direct_backend == nullptr) {
                throw std::runtime_error("direct paged attention CUDA backend is unavailable");
            }
            inp->direct_backend = direct_backend;
            ggml_backend_sched_set_tensor_backend(sched, inp->direct_pages, direct_backend);
            ggml_backend_sched_set_tensor_backend(sched, inp->direct_native_positions, direct_backend);
            ggml_backend_sched_set_tensor_backend(sched, inp->direct_native_mask, direct_backend);
            ggml_backend_sched_set_tensor_backend(sched, inp->direct_query_positions, direct_backend);

            // Allocate the diagnostic arena ONLY when its consumer can run.
            // Ordinary direct/MMA attention has no page-mass sidecar and must
            // not reserve unused O(queries * heads * pages) device scratch.
            if (diagnostic_page_mass_enabled() && inp->direct_page_capacity <= 64 &&
                    ubatch.n_seq_tokens == 1 && kv_attention_telemetry != nullptr &&
                    kv_attention_telemetry->mode() != llama_kv_attention_telemetry_mode::off) {
            // Reserve a bounded flat scratch arena once per reusable graph.
            // The CUDA dispatcher chooses the active partition count at
            // submission time; the arena is sized from the selected rows and
            // resolved logical page span, not from a server-specific SM
            // count.  The page-state suffix is used only when telemetry is
            // enabled, but keeping it in the same input preserves the graph
            // key while cadence changes.
            const uint32_t split_queries = uint32_t(selected_metadata->n_query_tokens());
            const uint32_t split_pages = inp->direct_page_capacity;
            uint32_t split_heads = uint32_t(std::max<int64_t>(1, hparams.n_head()));
            for (const uint32_t layer_id : inp->direct_layer_ids) {
                split_heads = std::max(split_heads, uint32_t(hparams.n_head(layer_id)));
            }
            // Keep the direct production graph on its single-partition
            // cooperative kernel until the split/merge path has an
            // independent long-prefill proof. The direct page table remains
            // the selected view; this bounds the fallback without creating a
            // packed owner or changing route selection.
            const uint32_t split_capacity = 1;
            const uint64_t state_values = uint64_t(split_capacity) * split_queries * split_heads *
                (2 + selected_metadata->head_dim_v());
            const uint64_t page_values = uint64_t(split_capacity) * split_queries * split_heads *
                split_pages * 2;
            if (split_pages == 0 || state_values > uint64_t(INT64_MAX) - page_values) {
                throw std::runtime_error("split-KV scratch geometry overflows");
            }
            inp->direct_split_kv_partition_capacity = split_capacity;
            inp->direct_split_kv_page_count = split_pages;
            inp->direct_split_kv_scratch = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32,
                    int64_t(state_values + page_values));
            ggml_set_input(inp->direct_split_kv_scratch);
            ggml_set_name(inp->direct_split_kv_scratch, "kv_direct_split_kv_scratch");
            ggml_backend_sched_set_tensor_backend(sched, inp->direct_split_kv_scratch, direct_backend);
            }

            // The CUDA reduction writes one F32 vector per query head. Keep a
            // single configured layer and the resolved logical-page bound so
            // device storage scales with L, never with K/V or an attention
            // matrix. The host only reads this page-level tensor after the
            // scheduler fence.
            const uint32_t telemetry_ordinal = kv_attention_telemetry != nullptr
                ? kv_attention_telemetry->layer_index() : UINT32_MAX;
            const bool telemetry_layer_valid = telemetry_ordinal < inp->direct_layer_ids.size();
            const uint32_t telemetry_model_layer = telemetry_layer_valid
                ? inp->direct_layer_ids[telemetry_ordinal] : UINT32_MAX;
            if (diagnostic_page_mass_enabled() && inp->direct_page_capacity <= 64 &&
                kv_attention_telemetry != nullptr &&
                kv_attention_telemetry->mode() != llama_kv_attention_telemetry_mode::off &&
                ubatch.n_seq_tokens == 1 &&
                telemetry_layer_valid &&
                kv_attention_telemetry->head_begin() < uint32_t(
                    hparams.n_head(telemetry_model_layer))) {
                const uint32_t telemetry_head_total = uint32_t(
                    hparams.n_head(telemetry_model_layer));
                const uint32_t available_heads = telemetry_head_total -
                    kv_attention_telemetry->head_begin();
                const uint32_t requested_heads = kv_attention_telemetry->head_count();
                const uint32_t sampled_heads = requested_heads == 0
                    ? available_heads : std::min(requested_heads, available_heads);
                const uint64_t telemetry_token_index = ubatch.pos != nullptr
                    ? uint64_t(std::max<llama_pos>(0, ubatch.pos[0])) : 0;
                if (diagnostic_page_mass_enabled() && sampled_heads != 0 &&
                        pager->snapshot().logical_page_count != 0 &&
                    kv_attention_telemetry->cadence_due(telemetry_token_index)) {
                    const llama_seq_id sequence_id = ubatch.n_seq_id != nullptr &&
                        ubatch.n_seq_id[0] != 0 && ubatch.seq_id != nullptr &&
                        ubatch.seq_id[0] != nullptr ? ubatch.seq_id[0][0] : -1;
                    if (sequence_id >= 0) {
                        inp->direct_telemetry_snapshot = pager->residency(sequence_id);
                        if (inp->direct_telemetry_snapshot.epoch() != 0 &&
                            kv_attention_telemetry->reconcile(inp->direct_telemetry_snapshot) ==
                                llama_kv_attention_telemetry_status::ok) {
                            inp->direct_telemetry_pages.reserve(inp->direct_active_page_count);
                            bool complete = true;
                            for (uint32_t page_index = 0;
                                 page_index < inp->direct_active_page_count; ++page_index) {
                                const auto & view_page = inp->direct_pages_host[page_index];
                                const auto it = std::find_if(
                                    inp->direct_telemetry_snapshot.pages().begin(),
                                    inp->direct_telemetry_snapshot.pages().end(),
                                    [&](const auto & record) {
                                        return record.id.logical_page == view_page.logical_page &&
                                            record.physical_slot == view_page.source_physical_slot;
                                    });
                                if (it == inp->direct_telemetry_snapshot.pages().end()) {
                                    complete = false;
                                    break;
                                }
                                inp->direct_telemetry_pages.push_back(*it);
                            }
                            if (complete) {
                                inp->direct_page_mass = ggml_new_tensor_3d(
                                    ctx0, GGML_TYPE_F32,
                                    pager->snapshot().logical_page_count, telemetry_head_total,
                                    selected_metadata->n_query_tokens());
                                ggml_set_input(inp->direct_page_mass);
                                // The CUDA operator writes this auxiliary tensor as a
                                // side effect. Mark it as an output so the graph
                                // allocator keeps its buffer alive until the host
                                // publication boundary instead of reusing it for a
                                // later node.
                                ggml_set_output(inp->direct_page_mass);
                                ggml_set_name(inp->direct_page_mass, "kv_direct_page_mass");
                                ggml_backend_sched_set_tensor_backend(
                                    sched, inp->direct_page_mass, direct_backend);
                                inp->direct_telemetry_token_index = telemetry_token_index;
                            }
                        }
                    }
                } else if (sampled_heads != 0 &&
                           !kv_attention_telemetry->cadence_due(telemetry_token_index)) {
                    inp->direct_telemetry_skipped = true;
                }
            }
        }
    }

    if (exact_graph_plan != nullptr && exact_graph_plan->coverage != nullptr) {
        if (selected_metadata != nullptr) {
            throw std::runtime_error("exact page-wave graph cannot share selected metadata");
        }
        const auto * pager = mctx_cur->get_kv_pager();
        if (pager == nullptr || pager->residency_storage_tensor() == nullptr ||
            exact_graph_plan->page_bytes == 0 || exact_graph_plan->page_tokens == 0) {
            throw std::runtime_error("exact page-wave graph has no pager staging boundary");
        }
        inp->selected_attention = true;
        inp->direct_attention = true;
        inp->exact_wave_attention = true;
        inp->exact_graph_plan = exact_graph_plan;
        inp->direct_storage = pager->residency_storage_tensor();
        inp->direct_bytes_per_slot = pager->residency_bytes_per_slot();
        const auto & geometry = pager->snapshot().geometry;
        inp->direct_layer_k_offsets = geometry.layer_k_offsets;
        inp->direct_layer_v_offsets = geometry.layer_v_offsets;
        inp->direct_layer_ids = geometry.model_layer_ids;
        if (inp->direct_layer_k_offsets.size() != geometry.attention_layers ||
            inp->direct_layer_v_offsets.size() != geometry.attention_layers ||
            inp->direct_layer_ids.size() != geometry.attention_layers ||
            geometry.layer_k_page_bytes.size() != geometry.attention_layers ||
            geometry.layer_v_page_bytes.size() != geometry.attention_layers) {
            throw std::runtime_error("exact page-wave graph has incomplete layer geometry");
        }

        const uint32_t staging_pages = std::max<uint64_t>(1,
                exact_graph_plan->coverage->ledger().peak_staging_pages);
        inp->exact_staging_layer_k_offsets.resize(geometry.layer_k_page_bytes.size());
        inp->exact_staging_layer_v_offsets.resize(geometry.layer_v_page_bytes.size());
        uint64_t staging_bytes = 0;
        for (size_t layer = 0; layer < geometry.layer_k_page_bytes.size(); ++layer) {
            const uint64_t k_bytes = geometry.layer_k_page_bytes[layer];
            const uint64_t v_bytes = geometry.layer_v_page_bytes[layer];
            if (k_bytes == 0 || v_bytes == 0 ||
                staging_bytes > std::numeric_limits<uint64_t>::max() -
                    uint64_t(staging_pages) * k_bytes) {
                throw std::runtime_error("exact page-wave staging K geometry overflows");
            }
            inp->exact_staging_layer_k_offsets[layer] = staging_bytes;
            staging_bytes += uint64_t(staging_pages) * k_bytes;
            if (staging_bytes > std::numeric_limits<uint64_t>::max() -
                    uint64_t(staging_pages) * v_bytes) {
                throw std::runtime_error("exact page-wave staging V geometry overflows");
            }
            inp->exact_staging_layer_v_offsets[layer] = staging_bytes;
            staging_bytes += uint64_t(staging_pages) * v_bytes;
        }
        if (staging_bytes != uint64_t(staging_pages) * exact_graph_plan->page_bytes) {
            throw std::runtime_error("exact page-wave staging geometry is inconsistent");
        }
        if (staging_bytes == 0 || staging_bytes > uint64_t(std::numeric_limits<int64_t>::max())) {
            throw std::runtime_error("exact page-wave staging window overflows");
        }
        inp->exact_staging_pages = staging_pages;
        inp->direct_staging_storage = ggml_new_tensor_1d(ctx0, GGML_TYPE_I8,
                int64_t(staging_bytes));
        if (inp->direct_staging_storage == nullptr) {
            throw std::runtime_error("failed to create exact page-wave staging slab");
        }
        ggml_set_input(inp->direct_staging_storage);

        const auto storage_device = ggml_backend_buft_get_device(
                ggml_backend_buffer_get_type(inp->direct_storage->buffer));
        ggml_backend_t direct_backend = nullptr;
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            ggml_backend_t candidate = ggml_backend_sched_get_backend(sched, i);
            if (candidate && ggml_backend_get_device(candidate) == storage_device) {
                direct_backend = candidate;
                break;
            }
        }
        if (direct_backend == nullptr) {
            throw std::runtime_error("exact page-wave CUDA backend is unavailable");
        }
        ggml_backend_sched_set_tensor_backend(sched, inp->direct_staging_storage, direct_backend);

        // Build one compact logical-row array in the immutable plan order.
        // Every descriptor points into this array; tails and causal positions
        // are retained explicitly instead of inferred from physical slots.
        std::vector<llama_kv_page_record> records = pager->exact_page_records(
                exact_graph_plan->sequence_id);
        std::vector<const llama_kv_page_record *> by_logical(
                exact_graph_plan->coverage->logical_page_count(), nullptr);
        for (const auto & record : records) {
            if (record.id.logical_page < by_logical.size()) {
                by_logical[record.id.logical_page] = &record;
            }
        }
        std::vector<llama_pos> exact_positions;
        for (const auto & wave : exact_graph_plan->coverage->waves()) {
            for (const auto & page : wave.pages) {
                if (page.logical_page >= by_logical.size() || by_logical[page.logical_page] == nullptr) {
                    throw std::runtime_error("exact page-wave record disappeared during graph build");
                }
                for (uint32_t row = 0; row < page.valid_tokens; ++row) {
                    if (page.native_position_begin >
                            std::numeric_limits<llama_pos>::max() - llama_pos(row)) {
                        throw std::runtime_error("exact page-wave native position overflow");
                    }
                    exact_positions.push_back(page.native_position_begin + llama_pos(row));
                }
            }
        }
        if (exact_positions.empty() || exact_positions.size() > UINT32_MAX) {
            throw std::runtime_error("exact page-wave graph has no bounded logical rows");
        }
        inp->exact_n_rows = uint32_t(exact_positions.size());
        inp->direct_native_positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64,
                exact_positions.size());
        inp->direct_native_mask = ggml_new_tensor_1d(ctx0, GGML_TYPE_I8,
                exact_positions.size());
        inp->direct_query_positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64,
                ubatch.n_tokens);
        ggml_set_input(inp->direct_native_positions);
        ggml_set_input(inp->direct_native_mask);
        ggml_set_input(inp->direct_query_positions);
        ggml_backend_sched_set_tensor_backend(sched, inp->direct_native_positions, direct_backend);
        ggml_backend_sched_set_tensor_backend(sched, inp->direct_native_mask, direct_backend);
        ggml_backend_sched_set_tensor_backend(sched, inp->direct_query_positions, direct_backend);
        inp->direct_native_positions_host.assign(exact_positions.begin(), exact_positions.end());
        inp->direct_native_mask_host.assign(inp->exact_n_rows, 1);
        inp->direct_query_positions_host.reserve(ubatch.n_tokens);
        for (uint32_t token = 0; token < ubatch.n_tokens; ++token) {
            inp->direct_query_positions_host.push_back(ubatch.pos0(token));
        }

        uint32_t total_compact_row_begin = 0;
        for (const auto & wave : exact_graph_plan->coverage->waves()) {
            llm_graph_input_attn_kv::exact_wave_input wave_input;
            wave_input.active_page_count = uint32_t(wave.pages.size());
            wave_input.active_tail_length = wave.pages.empty() ? 0 : wave.pages.back().valid_tokens;
            wave_input.selection_generation = exact_graph_plan->coverage->ledger().logical_page_count;
            wave_input.pages_host.resize(wave.pages.size(), {
                    UINT32_MAX, UINT32_MAX, 0, 0, -1 });
            uint32_t compact_row_begin = 0;
            const bool cold = wave.contains_cold_pages;
            for (size_t page_index = 0; page_index < wave.pages.size(); ++page_index) {
                const auto & page = wave.pages[page_index];
                uint32_t source_slot = page.physical_slot;
                if (cold) source_slot = uint32_t(page_index);
                wave_input.pages_host[page_index] = { page.logical_page, source_slot,
                        compact_row_begin, page.valid_tokens, page.native_position_begin };
                compact_row_begin += page.valid_tokens;
            }
            wave_input.active_row_count = compact_row_begin;
            if (!build_paged_row_lookup(wave_input.pages_host,
                    wave_input.active_page_count, inp->exact_n_rows,
                    wave_input.row_lookup_host)) {
                throw std::runtime_error("exact page-wave row lookup geometry is invalid");
            }
            total_compact_row_begin += compact_row_begin;
            if (cold) {
                wave_input.host_upload.assign(size_t(staging_bytes), 0);
                const auto & host_pages = pager->host_catalog() != nullptr
                    ? pager->host_catalog()->pages() : std::vector<vbr_selected_page_host_view>{};
                for (size_t page_index = 0; page_index < wave.pages.size(); ++page_index) {
                    const auto & page = wave.pages[page_index];
                    const llama_kv_page_record * record = by_logical[page.logical_page];
                    const auto host = std::find_if(host_pages.begin(), host_pages.end(),
                            [&](const auto & value) { return value.page.identity == record->id; });
                    if (host == host_pages.end()) {
                        throw std::runtime_error("exact cold page has no canonical host payload");
                    }
                    for (const auto & unit : host->page.units) {
                        if (unit.layer >= geometry.layer_k_page_bytes.size() || !unit.bytes ||
                            unit.valid_rows == 0 || unit.row_bytes == 0 ||
                            unit.bytes->size() != uint64_t(unit.valid_rows) * unit.row_bytes) {
                            throw std::runtime_error("exact cold page has invalid host unit");
                        }
                        const bool value = unit.side == vbr_artifact_side::value;
                        const uint64_t layer_offset = value
                            ? inp->exact_staging_layer_v_offsets[unit.layer]
                            : inp->exact_staging_layer_k_offsets[unit.layer];
                        const uint64_t layer_bytes = value
                            ? geometry.layer_v_page_bytes[unit.layer]
                            : geometry.layer_k_page_bytes[unit.layer];
                        const uint64_t page_offset = uint64_t(page_index) *
                            (value ? geometry.layer_v_page_bytes[unit.layer]
                                   : geometry.layer_k_page_bytes[unit.layer]);
                        if (page_index >= staging_pages || unit.bytes->size() > layer_bytes ||
                            layer_offset > wave_input.host_upload.size() ||
                            page_offset > wave_input.host_upload.size() - layer_offset ||
                            unit.bytes->size() > wave_input.host_upload.size() -
                                layer_offset - page_offset) {
                            throw std::runtime_error("exact cold page host unit exceeds staging window");
                        }
                        if (!unit.bytes->read(0, wave_input.host_upload.data() + page_offset + layer_offset,
                                size_t(unit.bytes->size()))) {
                            throw std::runtime_error("exact cold page host read failed");
                        }
                    }
                }
            }
            wave_input.pages = ggml_new_tensor_1d(ctx0, GGML_TYPE_I8,
                    int64_t(sizeof(ggml_flash_attn_ext_paged_turbo4_device_control) +
                        wave_input.pages_host.size() * sizeof(wave_input.pages_host[0]) +
                        wave_input.row_lookup_host.size() * sizeof(wave_input.row_lookup_host[0])));
            ggml_set_input(wave_input.pages);
            ggml_backend_sched_set_tensor_backend(sched, wave_input.pages, direct_backend);
            inp->exact_waves.push_back(std::move(wave_input));
        }
        if (kv_attention_metrics != nullptr) {
            auto ledger = exact_graph_plan->coverage->ledger();
            ledger.pages_visited = 0;
            for (const auto & wave : exact_graph_plan->coverage->waves()) {
                ledger.pages_visited += wave.pages.size();
            }
            ledger.valid_tokens = total_compact_row_begin;
            kv_attention_metrics->record_exact_ledger(ledger);
        }
    }

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->build_input_v_idxs(ctx0, ubatch);

        // The pager's physical row map is layer-scoped. Build all maps once
        // in deterministic cache-layer order so each cpy node and its later
        // attention load use the same layer ordinal. Legacy caches retain the
        // single input tensors and avoid the additional graph inputs.
        if (mctx_cur->get_kv_pager() != nullptr) {
            inp->direct_layer_ids = mctx_cur->get_layer_ids();
            inp->self_k_idxs_by_layer.reserve(inp->direct_layer_ids.size());
            inp->self_v_idxs_by_layer.reserve(inp->direct_layer_ids.size());
            for (const uint32_t layer_id : inp->direct_layer_ids) {
                inp->self_k_idxs_by_layer.push_back(
                        mctx_cur->build_input_k_idxs(ctx0, ubatch, layer_id));
                inp->self_v_idxs_by_layer.push_back(
                        mctx_cur->build_input_v_idxs(ctx0, ubatch, layer_id));
            }
            // Per-layer direct cache maps share the pager slab backend.
            if (inp->direct_backend != nullptr) {
                for (ggml_tensor * tensor : inp->self_k_idxs_by_layer) {
                    ggml_backend_sched_set_tensor_backend(sched, tensor, inp->direct_backend);
                }
                for (ggml_tensor * tensor : inp->self_v_idxs_by_layer) {
                    ggml_backend_sched_set_tensor_backend(sched, tensor, inp->direct_backend);
                }
            }
        }

        if (!inp->direct_attention && !native_sparse_mask) {
            inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams,
                    inp->selected_attention
                        ? (inp->packed_attention ? inp->packed_row_capacity
                                                  : (inp->dense_attention
                                                      ? uint32_t(GGML_PAD(selected_metadata->get_n_kv(),
                                                              VBR_GENERATION_PAGE_CELLS))
                                                      : selected_metadata->get_n_kv()))
                        : 0);
        }
        inp->self_kq_mask_cnv = inp->self_kq_mask;
    }

    inp->self_k_rot = mctx_cur->build_input_k_rot(ctx0);
    inp->self_v_rot = mctx_cur->build_input_v_rot(ctx0);
    const auto meansub_refs = turbo_vmean_refs(hparams, mctx_cur);

    {
        int64_t vm_pdim = 0;
        inp->turbo_vmean_data = turbo_vmean_table(hparams, meansub_refs, vm_pdim);
        if (inp->turbo_vmean_data) {
            inp->self_vmean = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, vm_pdim, hparams.n_layer_all);
            ggml_set_input(inp->self_vmean);
        }
    }

    build_guard.committed = true;
    return inp;
}

llm_graph_input_attn_kv * llm_graph_context::build_attn_inp_kv() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_kv_impl(ctx0, sched, ubatch, hparams, cparams, mctx_cur, tree_mask,
            (kv_attention_route == llama_kv_attention_execution_route::selected_reference ||
             kv_attention_route == llama_kv_attention_execution_route::selected_dense ||
             kv_attention_route == llama_kv_attention_execution_route::selected_packed ||
             kv_attention_route == llama_kv_attention_execution_route::selected_direct ||
             kv_attention_route == llama_kv_attention_execution_route::exact_direct)
                ? &kv_attention_metadata : nullptr,
            kv_attention_route == llama_kv_attention_execution_route::selected_direct ||
            kv_attention_route == llama_kv_attention_execution_route::exact_direct,
            kv_attention_exact_plan,
            kv_attention_metrics, kv_attention_telemetry,
            kv_attention_route == llama_kv_attention_execution_route::selected_dense,
            kv_attention_route == llama_kv_attention_execution_route::selected_packed,
            kv_attention_packed_cache);

    return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla, // TODO: remove
            float     kq_scale,
            int       il,
        ggml_tensor * wo_in_s,
               bool   kv_only) const {
    GGML_ASSERT(v_mla == nullptr);

    if (inp->self_k_rot) {
        if (!kv_only) {
            q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot);
        }
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot);
    }

    if (inp->self_v_rot) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    if (!kv_only) {
        ggml_build_forward_expand(gf, q_cur);
    }
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;
    ggml_tensor * cache_k_write = nullptr;
    ggml_tensor * cache_v_write = nullptr;
    ggml_tensor * packed_k_ready = nullptr;
    ggml_tensor * packed_v_ready = nullptr;

    // store to KV cache
    if (!cparams.training) {
      {
        ggml_tensor * k_idxs = inp->get_k_idxs(il);
        ggml_tensor * v_idxs = inp->get_v_idxs(il);
        if (k_idxs == nullptr || v_idxs == nullptr) {
            throw std::runtime_error("layer-paged KV row map is unavailable");
        }

        cache_k_write = mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il);
        cache_v_write = mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il);
        ggml_build_forward_expand(gf, cache_k_write);
        ggml_build_forward_expand(gf, cache_v_write);
    }

    if (inp->packed_attention) {
        for (const auto & layer : inp->packed_layers) {
            if (layer.layer_id != uint32_t(il)) continue;
            if (cache_k_write == nullptr || cache_v_write == nullptr || inp->packed_pages == nullptr) {
                throw std::runtime_error("packed selected attention cache writes are unavailable");
            }
            // Preserve the SET_ROWS -> pack -> attention dependency. Reading
            // raw canonical views here can race current-row writes on CUDA.
            const auto updated_view = [&](ggml_tensor * updated, ggml_tensor * source) {
                const auto * updated_owner = updated->view_src ? updated->view_src : updated;
                const auto * source_owner = source->view_src ? source->view_src : source;
                if (updated_owner != source_owner || updated->type != source->type ||
                        updated->view_offs != source->view_offs ||
                        ggml_nbytes(source) > ggml_nbytes(updated)) {
                    throw std::runtime_error("packed selected source disagrees with cache-write owner/base");
                }
                return ggml_view_4d(ctx0, updated, source->ne[0], source->ne[1],
                        source->ne[2], source->ne[3], source->nb[1], source->nb[2], source->nb[3], 0);
            };
            packed_k_ready = ggml_kv_pack(ctx0,
                    updated_view(cache_k_write, layer.source_k), layer.k,
                    inp->packed_pages, int32_t(inp->packed_page_tokens));
            packed_v_ready = ggml_kv_pack(ctx0,
                    updated_view(cache_v_write, layer.source_v), layer.v,
                    inp->packed_pages, int32_t(inp->packed_page_tokens));
            ggml_build_forward_expand(gf, packed_k_ready);
            ggml_build_forward_expand(gf, packed_v_ready);
            break;
        }
      }
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k;
    ggml_tensor * v;

    if (cparams.training) {
        GGML_ASSERT(mctx_cur->get_n_kv() == n_tokens);

        k = k_cur;
        v = v_cur;
    } else {
        k = mctx_cur->get_k(ctx0, il);
        v = mctx_cur->get_v(ctx0, il);
    }

    if (kv_only) {
        return nullptr;
    }

    ggml_tensor * kq_mask = inp->get_kq_mask();

    ggml_tensor * v_for_unrotate = v;

    cb(k, "Ksource", il);
    cb(v, "Vsource", il);
    cb(kq_mask, "attn_inp_kq_mask", il);

    if (inp->dense_attention) {
        const auto * pager = mctx_cur->get_kv_pager();
        const auto eligibility = pager != nullptr
            ? llama_kv_attention_dense_view_check(inp->selected_metadata,
                pager->snapshot().physical_page_count)
            : llama_kv_attention_dense_view_eligibility{};
        if (!eligibility.eligible || eligibility.source_row_begin != inp->dense_source_row_begin ||
                k->type != inp->selected_metadata.type_k() ||
                v->type != inp->selected_metadata.type_v() ||
                k->ne[3] != 1 || v->ne[3] != 1 ||
                k->nb[2] != ggml_row_size(k->type, k->ne[0]) * size_t(k->ne[1]) ||
                v->nb[2] != ggml_row_size(v->type, v->ne[0]) * size_t(v->ne[1])) {
            throw std::runtime_error("selected dense view lost contiguous row eligibility");
        }
        // Keep the mature CUDA FA tile contract: K/V and mask extents must
        // include the already-owned final page. Padding is always -INFINITY
        // in set_input's native-position mask; no copy/allocation is needed.
        k = ggml_view_4d(ctx0, k, k->ne[0], k->ne[1], eligibility.padded_row_count, 1,
                k->nb[1], k->nb[2], k->nb[3],
                uint64_t(eligibility.source_row_begin) * k->nb[2]);
        v = ggml_view_4d(ctx0, v, v->ne[0], v->ne[1], eligibility.padded_row_count, 1,
                v->nb[1], v->nb[2], v->nb[3],
                uint64_t(eligibility.source_row_begin) * v->nb[2]);
        v_for_unrotate = v;
    } else if (inp->packed_attention) {
        const auto layer_it = std::find_if(inp->packed_layers.begin(), inp->packed_layers.end(),
                [&](const auto & layer) { return layer.layer_id == uint32_t(il); });
        if (layer_it == inp->packed_layers.end()) {
            throw std::runtime_error("selected packed attention layer is unavailable");
        }
        // Consume the pack results, not raw aliases of their destinations:
        // SET_ROWS -> KV_PACK -> attention must be explicit graph edges.
        if (packed_k_ready == nullptr || packed_v_ready == nullptr) {
            throw std::runtime_error("selected packed attention results are unavailable");
        }
        k = packed_k_ready;
        v = packed_v_ready;
        // Mask and data use identical page buckets, including partial pages.
        k = ggml_view_4d(ctx0, k, k->ne[0], k->ne[1],
                inp->packed_row_capacity, 1,
                k->nb[1], k->nb[2], k->nb[3], 0);
        v = ggml_view_4d(ctx0, v, v->ne[0], v->ne[1],
                inp->packed_row_capacity, 1,
                v->nb[1], v->nb[2], v->nb[3], 0);
        v_for_unrotate = v;
    }

    ggml_tensor * cur = nullptr;

    if (inp->exact_wave_attention) {
        GGML_ASSERT(inp->direct_staging_storage != nullptr);
        const auto * pager = inp->mctx->get_kv_pager();
        if (pager == nullptr || inp->exact_waves.empty()) {
            throw std::runtime_error("exact page-wave graph has no wave inputs");
        }
        if (il < 0) {
            throw std::runtime_error("exact page-wave attention received a negative layer id");
        }
        const auto layer_it = std::find(inp->direct_layer_ids.begin(),
                inp->direct_layer_ids.end(), uint32_t(il));
        if (layer_it == inp->direct_layer_ids.end()) {
            throw std::runtime_error("exact page-wave layer is not a cache attention layer");
        }
        const size_t layer_ordinal = size_t(layer_it - inp->direct_layer_ids.begin());
        if (layer_ordinal >= inp->direct_layer_k_offsets.size() ||
            layer_ordinal >= inp->direct_layer_v_offsets.size() ||
            layer_ordinal >= inp->exact_staging_layer_k_offsets.size() ||
            layer_ordinal >= inp->exact_staging_layer_v_offsets.size()) {
            throw std::runtime_error("exact page-wave layer mapping is out of range");
        }
        GGML_ASSERT(k->type == GGML_TYPE_TURBO4_0 && v->type == GGML_TYPE_TURBO4_0);
        ggml_tensor * q_direct = q_cur->type == GGML_TYPE_F32
            ? q_cur : ggml_cast(ctx0, q_cur, GGML_TYPE_F32);
        ggml_tensor * previous_state = nullptr;
        ggml_tensor * final_output = nullptr;
        const auto & geometry = pager->snapshot().geometry;
        for (size_t wave_index = 0; wave_index < inp->exact_waves.size(); ++wave_index) {
            auto & wave = inp->exact_waves[wave_index];
            const bool cold = inp->exact_graph_plan->coverage->waves()[wave_index].contains_cold_pages;
            ggml_tensor * storage = cold ? inp->direct_staging_storage : inp->direct_storage;
            const uint64_t k_offset = cold ? inp->exact_staging_layer_k_offsets[layer_ordinal]
                                           : inp->direct_layer_k_offsets[layer_ordinal];
            const uint64_t v_offset = cold ? inp->exact_staging_layer_v_offsets[layer_ordinal]
                                           : inp->direct_layer_v_offsets[layer_ordinal];
            ggml_tensor * k_raw = ggml_view_1d(ctx0, storage, 1, k_offset);
            ggml_tensor * v_raw = ggml_view_1d(ctx0, storage, 1, v_offset);
            if (k_raw == nullptr || v_raw == nullptr) {
                throw std::runtime_error("exact page-wave storage view failed");
            }
            k_raw->nb[1] = k->nb[2];
            k_raw->nb[2] = k->nb[1];
            // Both shared resident storage and cold-wave staging store this
            // layer's physical pages contiguously.
            k_raw->nb[3] = geometry.layer_k_page_bytes[layer_ordinal];
            v_raw->nb[1] = v->nb[2];
            v_raw->nb[2] = v->nb[1];
            v_raw->nb[3] = geometry.layer_v_page_bytes[layer_ordinal];

            ggml_flash_attn_ext_paged_turbo4_params wave_params = {};
            wave_params.head_dim_k = uint32_t(n_embd_head_k);
            wave_params.head_dim_v = uint32_t(n_embd_head_v);
            wave_params.n_head_kv = uint32_t(n_head_kv);
            wave_params.scale = kq_scale;
            wave_params.causal = true;
            wave_params.partial_state = previous_state;
            wave_params.partial_state_accumulate = previous_state != nullptr;
            wave_params.partial_state_output = wave_index + 1 < inp->exact_waves.size();
            wave_params.page_capacity = uint32_t(wave.pages_host.size());
            wave_params.physical_page_count = cold
                ? inp->exact_staging_pages
                : pager->snapshot().physical_page_count;
            // The shared position input is graph-sized for the complete
            // exact plan.  The device active-row count still limits this
            // wave's traversal and keeps the padded suffix invalid.
            wave_params.row_capacity = inp->exact_n_rows;
            wave_params.active_page_count_host = &wave.active_page_count;
            wave_params.active_row_count_host = &wave.active_row_count;
            wave_params.explicit_native_metadata = false;
            if (cold && !wave.host_upload.empty()) {
                wave_params.host_upload = wave.host_upload.data();
                wave_params.host_upload_bytes = wave.host_upload.size();
            }
            ggml_tensor * current = ggml_flash_attn_ext_paged_turbo4(
                    ctx0, q_direct, k_raw, v_raw, storage, wave.pages,
                    inp->direct_native_positions, inp->direct_native_mask,
                    inp->direct_query_positions, &wave_params,
                    wave.pages_host.data());
            ggml_build_forward_expand(gf, current);
            previous_state = wave_params.partial_state_output ? current : nullptr;
            final_output = current;
        }
        GGML_ASSERT(final_output != nullptr);
        cur = ggml_reshape_2d(ctx0, final_output,
                final_output->ne[0] * final_output->ne[1],
                final_output->ne[2] * final_output->ne[3]);
        cb(cur, "kqv_out_exact_wave", il);
    } else if (inp->direct_attention) {
        GGML_ASSERT(inp->direct_storage != nullptr);
        // Direct paged attention does not enter build_attn_mha(), where the
        // selector normally captures the current post-RoPE query. Preserve
        // that graph-registration boundary for the direct CUDA consumer.
        cb(q_cur, "Qcur_routing", il);
        const auto * pager = inp->mctx->get_kv_pager();
        if (pager == nullptr) {
            throw std::runtime_error("direct paged attention has no pager geometry");
        }
        if (il < 0) {
            throw std::runtime_error("direct paged attention received a negative model layer id");
        }
        const auto layer_it = std::find(inp->direct_layer_ids.begin(),
                inp->direct_layer_ids.end(), uint32_t(il));
        if (layer_it == inp->direct_layer_ids.end()) {
            throw std::runtime_error("direct paged attention model layer is not a cache attention layer");
        }
        const size_t layer_ordinal = size_t(layer_it - inp->direct_layer_ids.begin());
        if (layer_ordinal >= inp->direct_layer_k_offsets.size() ||
            layer_ordinal >= inp->direct_layer_v_offsets.size()) {
            throw std::runtime_error("direct paged attention layer mapping is out of range");
        }
        const auto & geometry = pager->snapshot().geometry;
        if (layer_ordinal >= geometry.layer_k_page_bytes.size() ||
            layer_ordinal >= geometry.layer_v_page_bytes.size()) {
            throw std::runtime_error("direct paged attention layer page stride is unavailable");
        }
        GGML_ASSERT(v->type == GGML_TYPE_TURBO4_0 && k->type == GGML_TYPE_TURBO4_0);

            // Each layer owns contiguous physical pages in its K/V slab runs.
            // nb[3] indexes a physical slot within this layer, so it must use
            // this layer's page size rather than the aggregate all-layer slot size.
            ggml_tensor * k_raw = ggml_view_1d(ctx0, inp->direct_storage, 1,
                    inp->direct_layer_k_offsets[layer_ordinal]);
        ggml_tensor * v_raw = ggml_view_1d(ctx0, inp->direct_storage, 1,
                inp->direct_layer_v_offsets[layer_ordinal]);
            GGML_ASSERT(k_raw && v_raw);
            k_raw->nb[1] = k->nb[2];
            k_raw->nb[2] = k->nb[1];
            k_raw->nb[3] = geometry.layer_k_page_bytes[layer_ordinal];
            v_raw->nb[1] = v->nb[2];
            v_raw->nb[2] = v->nb[1];
            v_raw->nb[3] = geometry.layer_v_page_bytes[layer_ordinal];

        ggml_tensor * q_direct = q_cur->type == GGML_TYPE_F32
            ? q_cur : ggml_cast(ctx0, q_cur, GGML_TYPE_F32);
        ggml_tensor * telemetry_page_mass =
            diagnostic_page_mass_enabled() && inp->direct_page_capacity <= 64 &&
            inp->selected_metadata.n_query_tokens() == 1 &&
            inp->kv_attention_telemetry != nullptr &&
            inp->kv_attention_telemetry->mode() != llama_kv_attention_telemetry_mode::off &&
            inp->kv_attention_telemetry->layer_index() < inp->direct_layer_ids.size() &&
            uint32_t(il) == inp->direct_layer_ids[inp->kv_attention_telemetry->layer_index()]
                ? inp->direct_page_mass : nullptr;
        ggml_flash_attn_ext_paged_turbo4_params direct_params = {};
        direct_params.head_dim_k = inp->selected_metadata.head_dim_k();
        direct_params.head_dim_v = inp->selected_metadata.head_dim_v();
        direct_params.n_head_kv = inp->selected_metadata.n_head_kv();
        direct_params.scale = kq_scale;
        direct_params.causal = true;
        direct_params.page_mass = telemetry_page_mass;
        // Keep the bounded scratch arena attached to the ordinary direct
        // nodes at the small geometry used by the long-run continuation
        // proof.  At full L, however, the cooperative consumer's page-state
        // shared-memory footprint scales with query_tokens * page_capacity;
        // attaching it to a long prefill can exceed CUDA's dynamic shared
        // memory limit before the request is submitted.  The full-L graph
        // therefore retains the fused MMA path used by the occupied-frontier
        // measurement, while small page tables keep the 89-01 continuation
        // parity path.
        // Ordinary single-query decode does not need a split reduction, and
        // attaching scratch forces the cooperative consumer. Keep scratch
        // only for the telemetry layer, which consumes page-mass output.
        direct_params.split_kv_scratch = telemetry_page_mass != nullptr
            ? inp->direct_split_kv_scratch : nullptr;
        direct_params.split_kv_partition_capacity = telemetry_page_mass != nullptr
            ? inp->direct_split_kv_partition_capacity : 0;
        direct_params.split_kv_page_count = telemetry_page_mass != nullptr
            ? inp->direct_split_kv_page_count : 0;
        direct_params.page_capacity = inp->direct_page_capacity;
        direct_params.row_capacity = inp->direct_row_capacity;
        direct_params.physical_page_count = inp->direct_physical_page_count;
        direct_params.active_page_count_host = &inp->direct_active_page_count;
        direct_params.active_row_count_host = &inp->direct_active_row_count;
        direct_params.explicit_native_metadata = inp->direct_explicit_native_metadata;
        ggml_tensor * direct = ggml_flash_attn_ext_paged_turbo4(
                ctx0, q_direct, k_raw, v_raw, inp->direct_storage,
                inp->direct_pages, inp->direct_native_positions,
                inp->direct_native_mask, inp->direct_query_positions,
                &direct_params, inp->direct_pages_host.data());
        ggml_build_forward_expand(gf, direct);
        cur = ggml_reshape_2d(ctx0, direct,
                direct->ne[0] * direct->ne[1], direct->ne[2] * direct->ne[3]);
        cb(cur, "kqv_out_direct", il);
    } else if (inp->selected_attention && !inp->dense_attention && !inp->packed_attention) {
        // This generic gather/dequant/MHA graph is the selected_reference
        // correctness oracle. It is deliberately retained for explicit
        // parity diagnostics, but automatic production paging must not reach
        // it: route admission must choose a GPU-native dense, direct Turbo4,
        // or bounded packed consumer, or refuse the unsupported shape.
        GGML_ASSERT(inp->self_selected_idxs != nullptr);
        GGML_ASSERT(v->nb[1] <= v->nb[2] &&
                "selected reference requires non-transposed Turbo4 V");

        const int64_t selected_rows = inp->self_selected_idxs->ne[0];
        auto build_selected_rows = [&](ggml_tensor * source, const char * name) {
            GGML_ASSERT(source->ne[3] == 1);
            ggml_tensor * flat = ggml_reshape_2d(
                    ctx0, source, source->ne[0] * source->ne[1],
                    source->ne[2] * source->ne[3]);
            ggml_tensor * gathered = ggml_get_rows(ctx0, flat, inp->self_selected_idxs);
            ggml_tensor * compact = ggml_reshape_3d(
                    ctx0, gathered, source->ne[0], source->ne[1], selected_rows);
            cb(compact, name, il);
            return compact;
        };

        k = build_selected_rows(k, "kv_selected_k");
        // GET_ROWS dequantizes Turbo4 K to F32 coefficients, but those
        // coefficients are still in the cache's forward-FWHT domain.  The
        // ordinary MHA reference has no Turbo provenance and therefore does
        // not rotate Q on its behalf.  Restore K to the original domain once,
        // matching the dense Turbo FA decoder.  The CUDA FA path also applies
        // the calibrated InnerQ inverse channel scale as part of its fused
        // decode; the generic graph WHT is the canonical transform here and
        // the scale must remain identity unless a graph-visible calibration
        // tensor is supplied by that backend.
        if (ggml_is_turbo_kv_type(mctx_cur->type_k())) {
            k = ggml_turbo_wht(ctx0, ggml_cont(ctx0, k), 1);
        }
        v = build_selected_rows(v, "kv_selected_v");
    }

    // TurboQuant Q pre-rotation is handled inline in CUDA FA kernels:
    // - Vec kernel: shared memory FWHT (fattn-vec.cuh)
    // - Prefill MMA: separate Q rotation kernel (fattn.cu)

    if (!inp->direct_attention) {
        cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, 0, kq_scale, il);
        cb(cur, "kqv_out", il);
    }

    cur = build_attn_v_unrotate(cur, v_for_unrotate, inp->self_v_rot,
            cparams.training ? nullptr : inp->self_vmean, il);
    if (!inp->direct_attention) {
        cur = crop_padded_attn_heads(ctx0, cur, q->ne[1], hparams.n_embd_head_v(il));
    }

    if (wo) {
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE || arch == LLM_ARCH_JAIS2) {
            // GLM4, GLM4_MOE, and JAIS2 seem to have numerical issues with half-precision accumulators
            cur = build_lora_mm(wo, cur);
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
            if (wo_s) {
                cur = ggml_mul(ctx0, cur, wo_s);
            }
        } else {
            cur = build_lora_mm(wo, cur, wo_s, wo_in_s);
        }
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k> build_attn_inp_k_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);

        inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams);
        inp->self_kq_mask_cnv = inp->self_kq_mask;
    }

    return inp;
}

llm_graph_input_attn_k * llm_graph_context::build_attn_inp_k() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = inp->get_kq_mask();

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    cb(k, "Ksource", il);
    cb(v, "Vsource", il);
    cb(kq_mask, "attn_inp_kq_mask", il);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE) {
            // GLM4 and GLM4_MOE seem to have numerical issues with half-precision accumulators
            cur = build_lora_mm(wo, cur);
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
            if (wo_s) {
                cur = ggml_mul(ctx0, cur, wo_s);
            }
        } else {
            cur = build_lora_mm(wo, cur, wo_s);
        }
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_dsa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
        ggml_tensor * top_k,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx->get_mla();

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs_mla();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    GGML_ASSERT(top_k || inp->selects_all());
    ggml_tensor * mask = inp->get_kq_mask_mla();
    if (top_k) {
        mask = build_lid_mask(mask, top_k);
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, mask, sinks, v_mla, top_k ? top_k->ne[0] : 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa : inp->self_k_rot;
    auto * v_rot = is_swa ? inp->self_v_rot_swa : inp->self_v_rot;

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }
    if (v_rot) {
        if (v_cur) {
            v_cur = llama_mul_mat_hadamard(ctx0, v_cur, v_rot);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    const auto * mctx_iswa = inp->mctx;

    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    // whole seq fits into batch in training mode
    const bool use_kv_cur = cparams.training && k_cur && v_cur;
    if (use_kv_cur) {
        GGML_ASSERT(mctx_cur->get_n_kv() == n_tokens);
    }

    const bool store_kv = !use_kv_cur || hparams.n_layer_kv_from_start >= 0;

    // optionally store to KV cache
    if (store_kv && k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    if (store_kv && v_cur) {
        const auto & v_idxs = is_swa ? inp->get_v_idxs_swa() : inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    const auto & kq_mask = is_swa ? inp->get_kq_mask_swa() : inp->get_kq_mask();

    ggml_tensor * q = q_cur;
    ggml_tensor * k = use_kv_cur ? k_cur : mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = use_kv_cur ? v_cur : mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    // with v_mla, build_attn_mha already restored a turbo V ahead of the up-projection
    if (!v_mla || !ggml_is_turbo_kv_type(v->type)) {
        cur = build_attn_v_unrotate(cur, v, v_rot, use_kv_cur ? nullptr : inp->self_vmean, il);
    }
    cur = crop_padded_attn_heads(ctx0, cur, q->ne[1], hparams.n_embd_head_v(il));

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa : inp->self_k_rot;

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    // optionally store to KV cache
    if (k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = is_swa ? inp->get_kq_mask_swa() : inp->get_kq_mask();

    // MLA-style attention: the cached K is used as V
    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (k_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, k_rot);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

llm_graph_input_attn_cross * llm_graph_context::build_attn_inp_cross() const {
    auto inp = std::make_unique<llm_graph_input_attn_cross>(cross);

    const int32_t n_enc = !cross->v_embd.empty() ? cross->n_enc : hparams.n_ctx_train;

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    inp->cross_kq_mask = ggml_new_tensor_4d(ctx0, type_mask, n_enc, n_tokens, 1, 1);
    ggml_set_input(inp->cross_kq_mask);

    inp->cross_kq_mask_cnv = inp->cross_kq_mask;

    return (llm_graph_input_attn_cross *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_cross * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const auto & kq_mask = inp->get_kq_mask_cross();

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k_dsa> build_attn_inp_k_dsa_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_dsa_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs_mla = mctx_cur->get_mla()->build_input_k_idxs(ctx0, ubatch);

        inp->self_kq_mask_mla = build_attn_inp_kq_mask(ctx0, mctx_cur->get_mla(), ubatch, cparams);
        inp->self_kq_mask_mla_cnv = inp->self_kq_mask_mla;
    }

    {
        inp->self_k_idxs_lid = mctx_cur->get_lid()->build_input_k_idxs(ctx0, ubatch);

        // ensure that mask type matches fused lightning indexer use (requires f16 mask)
        auto cparams_copy = cparams;
        cparams_copy.flash_attn = cparams.fused_lid;

        inp->self_kq_mask_lid = build_attn_inp_kq_mask(ctx0, mctx_cur->get_lid(), ubatch, cparams_copy);
        inp->self_kq_mask_lid_cnv = inp->self_kq_mask_lid;

        inp->self_k_rot_lid = mctx_cur->get_lid()->build_input_k_rot(ctx0);
    }

    return inp;
}

llm_graph_input_attn_k_dsa * llm_graph_context::build_attn_inp_k_dsa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_context *>(mctx);

    auto inp = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k_dsa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_dsa_iswa * llm_graph_context::build_attn_inp_k_dsa_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_iswa_context *>(mctx);

    auto inp_dsa = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_dsa());

    // build_attn_inp_k_impl rejects SWA caches, so construct the input directly
    auto inp_swa = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur->get_swa());

    inp_swa->self_k_idxs = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

    inp_swa->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
    inp_swa->self_kq_mask_cnv = inp_swa->self_kq_mask;

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa_iswa>(std::move(inp_dsa), std::move(inp_swa), mctx_cur);

    return (llm_graph_input_attn_k_dsa_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_kv_msa * llm_graph_context::build_attn_inp_kv_msa(bool msa_enabled) const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_msa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_msa>(hparams, cparams, mctx_cur);

    const auto * mctx_base = mctx_cur->get_base();
    const auto * mctx_idx  = mctx_cur->get_idx();

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_base->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_base->build_input_v_idxs(ctx0, ubatch);

        inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_base, ubatch, cparams);
        inp->self_kq_mask_cnv = inp->self_kq_mask;
    }

    inp->self_k_rot = mctx_base->build_input_k_rot(ctx0);
    inp->self_v_rot = mctx_base->build_input_v_rot(ctx0);

    if (msa_enabled) {
        inp->self_k_idxs_idx = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    }

    return (llm_graph_input_attn_kv_msa *) res->add_input(std::move(inp));
}

// TODO: maybe separate the inner implementation into a separate function
//       like with the non-sliding window equivalent
//       once sliding-window hybrid caches are a thing.
llm_graph_input_attn_kv_iswa * llm_graph_context::build_attn_inp_kv_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
        inp->self_kq_mask_cnv = inp->self_kq_mask;
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs_swa = mctx_cur->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp->self_kq_mask_swa = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
        inp->self_kq_mask_swa_cnv = inp->self_kq_mask_swa;
    }

    inp->self_k_rot = mctx_cur->get_base()->build_input_k_rot(ctx0);
    inp->self_v_rot = mctx_cur->get_base()->build_input_v_rot(ctx0);

    inp->self_k_rot_swa = mctx_cur->get_swa()->build_input_k_rot(ctx0);
    inp->self_v_rot_swa = mctx_cur->get_swa()->build_input_v_rot(ctx0);
    const auto meansub_refs = turbo_vmean_refs(hparams, mctx_cur);

    {
        int64_t vm_pdim = 0;
        inp->turbo_vmean_data = turbo_vmean_table(hparams, meansub_refs, vm_pdim);
        if (inp->turbo_vmean_data) {
            inp->self_vmean = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, vm_pdim, hparams.n_layer_all);
            ggml_set_input(inp->self_vmean);
        }
    }

    return (llm_graph_input_attn_kv_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_iswa * llm_graph_context::build_attn_inp_k_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_k_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);

        inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
        inp->self_kq_mask_cnv = inp->self_kq_mask;
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

        inp->self_kq_mask_swa = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
        inp->self_kq_mask_swa_cnv = inp->self_kq_mask_swa;
    }

    inp->self_k_rot = mctx_cur->get_base()->build_input_k_rot(ctx0);

    inp->self_k_rot_swa = mctx_cur->get_swa()->build_input_k_rot(ctx0);

    return (llm_graph_input_attn_k_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_dsv4 * llm_graph_context::build_inp_dsv4() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsv4_context *>(mctx);
    const auto * raw_ctx  = mctx_cur->get_raw();

    auto inp_raw = std::make_unique<llm_graph_input_dsv4_raw>(cparams, raw_ctx);

    const int64_t n_stream = mctx_cur->get_csa_plan(ubatch).n_stream;

    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "DSV4 expects SWA raw cache");

    inp_raw->self_k_idxs = raw_ctx->build_input_k_idxs(ctx0, ubatch);
    inp_raw->self_kq_mask = dsv4_build_raw_kq_mask(ctx0, raw_ctx, ubatch, cparams, n_stream);
    inp_raw->self_kq_mask_cnv = inp_raw->self_kq_mask;

    inp_raw->self_k_rot = raw_ctx->build_input_k_rot(ctx0);
    auto inp = std::make_unique<llm_graph_input_dsv4>(cparams, std::move(inp_raw), mctx_cur);

    dsv4_build_comp_inputs(ctx0, inp->inp_csa, mctx_cur->get_csa_plan(ubatch), "csa", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_hca, mctx_cur->get_hca_plan(ubatch), "hca", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_lid, mctx_cur->get_lid_plan(ubatch), "lid", cparams, n_stream);
    inp->inp_csa.k_rot = mctx_cur->get_csa()->build_input_k_rot(ctx0);
    inp->inp_hca.k_rot = mctx_cur->get_hca()->build_input_k_rot(ctx0);
    inp->inp_lid.k_rot = mctx_cur->get_lid()->build_input_k_rot(ctx0);

    return (llm_graph_input_dsv4 *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        ggml_tensor * s,
        ggml_tensor * state_copy,
        ggml_tensor * state_copy_main,
            int32_t   state_size,
            int32_t   n_seqs,
           uint32_t   n_rs,
           uint32_t   rs_head,
           uint32_t   rs_size,
            int32_t   rs_zero,
        const llm_graph_get_rows_fn & get_state_rows) const {

    GGML_UNUSED(rs_size);
    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);

    // Clear a single state which will then be copied to the other cleared states.
    // Write zeros rather than scaling: 0 * NaN/Inf would preserve a poisoned state across resets.
    // Note that this is a no-op when the view is zero-sized.
    ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
    ggml_build_forward_expand(gf, ggml_fill_inplace(ctx0, state_zero, 0));

    // copy states
    // NOTE: assuming the copy destinations are ALL contained between rs_head and rs_head + n_rs
    // one gather of the states i0..n_rs (ubatch states then extra states), sized by n_rs so the reserve covers every split
    // {state_size, rs_size} -> {state_size, n_rs - i0}
    const int64_t i0 = n_rs - state_copy->ne[0];

    ggml_tensor * states_all = ggml_get_rows(ctx0, states, state_copy);

    ggml_tensor * output_states = get_state_rows ?
        get_state_rows(ctx0, states, state_copy_main) :
        ggml_view_2d(ctx0, states_all, state_size, n_seqs, states_all->nb[1], 0);
    ggml_build_forward_expand(gf, output_states);

    // copy extra states which won't be changed further (between n_seqs and n_rs)
    ggml_tensor * states_extra = ggml_view_2d(ctx0, states_all, state_size, n_rs - n_seqs, states_all->nb[1], (n_seqs - i0)*states_all->nb[1]);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0,
            states_extra,
            ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));

    return output_states;
}

static std::unique_ptr<llm_graph_input_rs> build_rs_inp_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_memory_recurrent_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_rs>(mctx_cur);

    const int64_t n_rs   = mctx_cur->get_n_rs();
    const int64_t n_seqs = ubatch.n_seqs;

    GGML_ASSERT(n_seqs <= n_rs && "recurrent graph sequence count exceeds resident recurrent states");

    inp->s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rs);
    ggml_set_input(inp->s_copy);
    ggml_set_name(inp->s_copy, "rs_s_copy");

    inp->s_copy_main = ggml_view_1d(ctx0, inp->s_copy, n_seqs, 0);
    inp->s_copy_tail = ggml_view_1d(ctx0, inp->s_copy, n_rs - 1, inp->s_copy->nb[0]);

    inp->head = mctx_cur->get_head();
    inp->rs_z = mctx_cur->get_rs_z();
    inp->tensor_binding_epoch = mctx_cur->get_tensor_binding_epoch();

    return inp;
}

llm_graph_input_rs * llm_graph_context::build_rs_inp() const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    auto inp = build_rs_inp_impl(ctx0, ubatch, mctx_cur);

    return (llm_graph_input_rs *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs,
        const llm_graph_get_rows_fn & get_state_rows) const {
    const auto * kv_state = inp->mctx;

    // a custom getter reads the states of the ubatch straight from the cache, so the gather skips the first
    // state: it still holds the n_rs - n_seqs extra states and copies no state of a single sequence ubatch
    ggml_tensor * state_copy = get_state_rows ? inp->s_copy_tail : inp->s_copy;

    return build_rs(s, state_copy, inp->s_copy_main, state_size, n_seqs,
                    kv_state->get_n_rs(), kv_state->get_head(), kv_state->get_size(), kv_state->get_rs_z(),
                    get_state_rows);
}

ggml_tensor * llm_graph_context::build_rs_in(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs) const {
    const auto * kv_state = inp->mctx;

    // Decode-only (#72): the direct view makes the WHOLE state buffer a graph dependency, so on
    // multi-GPU any cross-device split copies the full state tensor per ubatch per layer instead
    // of the small gather (~38% prompt-eval regression measured on a multi-GPU rig; invisible on
    // single-GPU). Prefill keeps the standard get_rows path — the view only ever bought a small
    // gather skip there — while decode keeps the fast-path where CUDA graphs benefit.
    // Batched decode (one token per sequence) is the same class: the gather is an identity over
    // the n_seqs active rows, and the get_rows copy costs ~3 MB per sequence per layer per step.
    if (ubatch.n_tokens == ubatch.n_seqs && kv_state->states_are_contiguous_identity((uint32_t) n_seqs)) {
        // The get_rows would be a contiguous identity gather of rows [head, head + n_seqs):
        // return a view of those rows directly and skip the copy + kernel launch.
        inp->view_path = true;
        ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);
        return ggml_view_2d(ctx0, states, state_size, n_seqs, states->nb[1],
                            (size_t) kv_state->get_head() * states->nb[1]);
    }

    // With no reset or extra-state copies, nothing needs this gather before
    // the recurrent consumer. Let graph traversal place it beside that op so
    // a backend can combine the indexed read with the recurrence. Keep the
    // ordinary schedule for multiple devices, host state and larger batches.
    if (n_seqs == 1 && ubatch.n_tokens > 1 && ubatch.n_tokens <= 16 &&
        kv_state->get_n_rs() == (uint32_t) n_seqs && kv_state->get_rs_z() == -1 &&
        ggml_backend_sched_get_n_backends(sched) == 2 && cparams.offload_kqv &&
        s->buffer != nullptr && !ggml_backend_buffer_is_host(s->buffer)) {
        return ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, s, state_size, s->ne[1]), inp->s_copy_main);
    }

    return build_rs(inp, s, state_size, n_seqs);
}

void llm_graph_context::build_conv_state_store(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
        ggml_tensor * conv_x,
            int64_t   n_cols,
             size_t   offs) const {
    const auto * mctx_cur = inp->mctx;

    const int64_t n        = conv_x->ne[0] - n_cols; // n_seq_tokens
    const int64_t channels = conv_x->ne[1];
    const int64_t n_seqs   = conv_x->ne[2];

    const size_t row_size  = s->nb[1];
    const size_t cell_offs = mctx_cur->get_head()*row_size + offs;

    if (cparams.n_rs_seq == 0) {
        ggml_tensor * last = ggml_view_3d(ctx0, conv_x,
                n_cols, channels, n_seqs,
                conv_x->nb[1], conv_x->nb[2],
                ggml_row_size(conv_x->type, n));

        ggml_tensor * cell = ggml_view_2d(ctx0, s,
                n_cols*channels, n_seqs,
                row_size, cell_offs);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last, cell));
        return;
    }

    // [TAG_RECURRENT_ROLLBACK_SPLITS]
    // this logic assumes that the last (n_rs_seq + 1) tokens of a sequence in a batch are inside
    //   the same ubatch, which `split_equal()` guarantees via its n_keep_tail argument
    // a rollback of k tokens reads slot k, and the memory allows k < n only (see rs_max), so slots from n on are left unwritten
    const int64_t K  = (int64_t) cparams.n_rs_seq + 1;
    const int64_t Kw = std::min(n, K);

    // each conv layer builds its own slot order {K-1, ..., 0}, on the device of the layer, and takes its tail
    // {Kw-1, ..., 0}; the size K never depends on the ubatch, so the reserved graph covers them all
    ggml_tensor * s_slot_rev = ggml_arange(ctx0, 0.0f, (float) K, 1.0f);
    s_slot_rev = ggml_scale_bias(ctx0, s_slot_rev, -1.0f, (float) (K - 1));
    s_slot_rev = ggml_cast(ctx0, s_slot_rev, GGML_TYPE_I32);
    cb(s_slot_rev, "s_slot_rev", -1);

    ggml_tensor * slot_order = ggml_view_1d(ctx0, s_slot_rev, Kw, ggml_row_size(GGML_TYPE_I32, K - Kw));

    // window w starts at column n - (Kw - 1) + w (ascending time) and is rollback slot Kw - 1 - w,
    // consecutive windows start one element apart, so they overlap
    ggml_tensor * windows = ggml_view_4d(ctx0, conv_x,
            n_cols, Kw, channels, n_seqs,
            ggml_element_size(conv_x), conv_x->nb[1], conv_x->nb[2],
            ggml_row_size(conv_x->type, n - (Kw - 1)));

    // [n_cols, slot, channel, seq] view of the cells of this ubatch
    ggml_tensor * slots = ggml_view_4d(ctx0, s,
            n_cols, K, channels, n_seqs,
            (size_t) mctx_cur->get_size()*row_size, ggml_row_size(s->type, n_cols), row_size,
            cell_offs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, slots, windows, slot_order));
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_load(
    llm_graph_input_rs * inp,
    const llama_ubatch & ubatch,
                   int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;

    const int64_t n_seqs  = ubatch.n_seqs;

    ggml_tensor * token_shift_all = mctx_cur->get_r_l(il);

    ggml_tensor * token_shift = build_rs(
            inp, token_shift_all,
            hparams.n_embd_r(), n_seqs);

    token_shift = ggml_reshape_3d(ctx0, token_shift, hparams.n_embd, token_shift_count, n_seqs);

    return token_shift;
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_store(
         ggml_tensor * token_shift,
  const llama_ubatch & ubatch,
                 int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;
    const auto n_embd = hparams.n_embd;

    const int64_t n_seqs = ubatch.n_seqs;

    const auto kv_head = mctx_cur->get_head();

    return ggml_cpy(
        ctx0,
        ggml_view_1d(ctx0, token_shift, n_embd * n_seqs * token_shift_count, 0),
        ggml_view_1d(ctx0, mctx_cur->get_r_l(il), hparams.n_embd_r()*n_seqs, hparams.n_embd_r()*kv_head*ggml_element_size(mctx_cur->get_r_l(il)))
    );
}

llm_graph_input_mem_hybrid * llm_graph_context::build_inp_mem_hybrid(bool native_sparse_mask) const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_kv_impl(ctx0, sched, ubatch, hparams, cparams, mctx_cur->get_attn(), tree_mask,
            (kv_attention_route == llama_kv_attention_execution_route::selected_reference ||
             kv_attention_route == llama_kv_attention_execution_route::selected_dense ||
             kv_attention_route == llama_kv_attention_execution_route::selected_packed ||
             kv_attention_route == llama_kv_attention_execution_route::selected_direct ||
             kv_attention_route == llama_kv_attention_execution_route::exact_direct)
                ? &kv_attention_metadata : nullptr,
            kv_attention_route == llama_kv_attention_execution_route::selected_direct ||
            kv_attention_route == llama_kv_attention_execution_route::exact_direct,
            kv_attention_exact_plan,
            kv_attention_metrics, kv_attention_telemetry,
            kv_attention_route == llama_kv_attention_execution_route::selected_dense,
            kv_attention_route == llama_kv_attention_execution_route::selected_packed,
            kv_attention_packed_cache,
            native_sparse_mask && !hparams.use_alibi && !(tree_mask && tree_mask->active));

    auto inp = std::make_unique<llm_graph_input_mem_hybrid>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_k * llm_graph_context::build_inp_mem_hybrid_k() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_k>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_k *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa * llm_graph_context::build_inp_mem_hybrid_iswa() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, mctx_cur->get_recr());

    // build iswa attention input
    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_kq_mask = build_attn_inp_kq_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
        inp_attn->self_kq_mask_cnv = inp_attn->self_kq_mask;
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_kq_mask_swa = build_attn_inp_kq_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams);
        inp_attn->self_kq_mask_swa_cnv = inp_attn->self_kq_mask_swa;
    }

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa_rel * llm_graph_context::build_inp_mem_hybrid_iswa_rel(
        uint32_t extent,
        uint32_t extent_swa) const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, mctx_cur->get_recr());

    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    const bool use_pos_op = can_use_kq_mask_pos_op(ubatch, cparams, hparams, extent, extent_swa);
    const ggml_type mask_type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * self_q_pos     = nullptr;
    ggml_tensor * self_k_pos     = nullptr;
    ggml_tensor * self_k_pos_swa = nullptr;

    if (use_pos_op) {
        self_q_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(self_q_pos);
        cb(self_q_pos, "self_q_pos", -1);

        self_k_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, attn_ctx->get_base()->get_n_kv());
        ggml_set_input(self_k_pos);
        cb(self_k_pos, "self_k_pos", -1);

        self_k_pos_swa = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, attn_ctx->get_swa()->get_n_kv());
        ggml_set_input(self_k_pos_swa);
        cb(self_k_pos_swa, "self_k_pos_swa", -1);
    }

    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        if (use_pos_op) {
            inp_attn->self_kq_mask = ggml_kq_mask_pos(ctx0, self_k_pos, self_q_pos, mask_type, 0, LLAMA_SWA_TYPE_NONE, 1);
            ggml_set_name(inp_attn->self_kq_mask, "attn_inp_kq_mask");
        } else {
            inp_attn->self_kq_mask = build_attn_inp_kq_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
        }
        inp_attn->self_kq_mask_cnv = inp_attn->self_kq_mask;
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        if (use_pos_op) {
            inp_attn->self_kq_mask_swa = ggml_kq_mask_pos(ctx0, self_k_pos_swa, self_q_pos, mask_type,
                    (int32_t) hparams.n_swa, (int32_t) hparams.swa_type, 1);
            ggml_set_name(inp_attn->self_kq_mask_swa, "attn_inp_kq_mask");
        } else {
            inp_attn->self_kq_mask_swa = build_attn_inp_kq_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams);
        }
        inp_attn->self_kq_mask_swa_cnv = inp_attn->self_kq_mask_swa;
    }

    inp_attn->self_k_rot = attn_ctx->get_base()->build_input_k_rot(ctx0);
    inp_attn->self_v_rot = attn_ctx->get_base()->build_input_v_rot(ctx0);

    inp_attn->self_k_rot_swa = attn_ctx->get_swa()->build_input_k_rot(ctx0);
    inp_attn->self_v_rot_swa = attn_ctx->get_swa()->build_input_v_rot(ctx0);

    const auto meansub_refs = turbo_vmean_refs(hparams, attn_ctx);
    {
        int64_t vm_pdim = 0;
        inp_attn->turbo_vmean_data = turbo_vmean_table(hparams, meansub_refs, vm_pdim);
        if (inp_attn->turbo_vmean_data) {
            inp_attn->self_vmean = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, vm_pdim, hparams.n_layer_all);
            ggml_set_input(inp_attn->self_vmean);
        }
    }

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa_rel>(
            cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur, extent, extent_swa);

    inp->use_pos_op     = use_pos_op;
    inp->self_q_pos     = self_q_pos;
    inp->self_k_pos     = self_k_pos;
    inp->self_k_pos_swa = self_k_pos_swa;

    if (use_pos_op) {
        inp->self_rel_pos = ggml_rel_pos_matrix(ctx0, self_k_pos, self_q_pos, (int32_t) extent);
        cb(inp->self_rel_pos, "self_rel_pos", -1);

        inp->self_rel_pos_swa = ggml_rel_pos_matrix(ctx0, self_k_pos_swa, self_q_pos, (int32_t) extent_swa);
        cb(inp->self_rel_pos_swa, "self_rel_pos_swa", -1);

        // Emit mask and rel_pos ops up front so they never split layer 0's attention fusion chain.
        if (inp->inp_attn->self_kq_mask && attn_ctx->get_base()->get_n_kv() > 0) {
            ggml_build_forward_expand(gf, inp->inp_attn->self_kq_mask);
            ggml_build_forward_expand(gf, inp->self_rel_pos);
        }
        if (inp->inp_attn->self_kq_mask_swa && attn_ctx->get_swa()->get_n_kv() > 0) {
            ggml_build_forward_expand(gf, inp->inp_attn->self_kq_mask_swa);
            ggml_build_forward_expand(gf, inp->self_rel_pos_swa);
        }
    } else {
        inp->self_rel_pos = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_base()->get_n_kv(), n_tokens);
        ggml_set_input(inp->self_rel_pos);
        cb(inp->self_rel_pos, "self_rel_pos", -1);

        inp->self_rel_pos_swa = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_swa()->get_n_kv(), n_tokens);
        ggml_set_input(inp->self_rel_pos_swa);
        cb(inp->self_rel_pos_swa, "self_rel_pos_swa", -1);
    }

    return (llm_graph_input_mem_hybrid_iswa_rel *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_mem_hybrid_iswa_rel * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * bias,
        ggml_tensor * sinks,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);
    auto * attn = inp->get_attn();

    auto * k_rot = is_swa ? attn->self_k_rot_swa : attn->self_k_rot;
    auto * v_rot = is_swa ? attn->self_v_rot_swa : attn->self_v_rot;

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }
    if (v_rot) {
        if (v_cur) {
            v_cur = llama_mul_mat_hadamard(ctx0, v_cur, v_rot);
        }
    }

    ggml_build_forward_expand(gf, q_cur);
    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }
    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    const auto * mctx_iswa = attn->mctx;
    const auto * mctx_cur  = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    const bool use_kv_cur = cparams.training && k_cur && v_cur;
    if (use_kv_cur) {
        GGML_ASSERT(mctx_cur->get_n_kv() == n_tokens);
    }

    const bool store_kv = !use_kv_cur || hparams.n_layer_kv_from_start >= 0;

    if (store_kv && k_cur) {
        const auto & k_idxs = is_swa ? attn->get_k_idxs_swa() : attn->get_k_idxs();
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    if (store_kv && v_cur) {
        const auto & v_idxs = is_swa ? attn->get_v_idxs_swa() : attn->get_v_idxs();
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    const auto & kq_mask = is_swa ? attn->get_kq_mask_swa() : attn->get_kq_mask();
    ggml_tensor * bias_idxs = is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos;

    ggml_tensor * q = q_cur;
    ggml_tensor * k = use_kv_cur ? k_cur : mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = use_kv_cur ? v_cur : mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = build_attn_mha(q, k, v, bias, kq_mask, sinks, nullptr, 0, kq_scale, il, false, bias_idxs);
    cb(cur, "kqv_out", il);

    // V-mean tap assumes attention weights over real V rows sum to 1 (invalid when sinks take probability mass).
    cur = build_attn_v_unrotate(cur, v, v_rot, (use_kv_cur || sinks != nullptr) ? nullptr : attn->self_vmean, il);
    cur = crop_padded_attn_heads(ctx0, cur, q->ne[1], hparams.n_embd_head_v(il));

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }
    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

void llm_graph_context::build_dense_out(
    ggml_tensor * dense_2,
    ggml_tensor * dense_2_b,
    ggml_tensor * dense_3) const {
    if (!cparams.embeddings || !(dense_2 || dense_2_b || dense_3)) {
        return;
    }
    ggml_tensor * cur = res->t_embd_pooled != nullptr ? res->t_embd_pooled : res->t_embd;
    GGML_ASSERT(cur != nullptr && "missing t_embd_pooled/t_embd");

    if (dense_2) {
        cur = ggml_mul_mat(ctx0, dense_2, cur);
    }
    if (dense_2_b) {
        cur = ggml_add(ctx0, cur, dense_2_b);
    }
    if (dense_3) {
        cur = ggml_mul_mat(ctx0, dense_3, cur);
    }
    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;
    ggml_build_forward_expand(gf, cur);
}


void llm_graph_context::build_pooling(
        ggml_tensor * cls,
        ggml_tensor * cls_b,
        ggml_tensor * cls_out,
        ggml_tensor * cls_out_b,
        ggml_tensor * cls_norm) const {
    if (!cparams.embeddings) {
        return;
    }

    ggml_tensor * inp = res->t_embd;

    //// find result_norm tensor for input
    //for (int i = ggml_graph_n_nodes(gf) - 1; i >= 0; --i) {
    //    inp = ggml_graph_node(gf, i);
    //    if (strcmp(inp->name, "result_norm") == 0 || strcmp(inp->name, "result_embd") == 0) {
    //        break;
    //    }

    //    inp = nullptr;
    //}

    GGML_ASSERT(inp != nullptr && "missing result_norm/result_embd tensor");

    ggml_tensor * cur;

    switch (pooling_type) {
        case LLAMA_POOLING_TYPE_NONE:
            {
                cur = inp;
            } break;
        case LLAMA_POOLING_TYPE_MEAN:
            {
                ggml_tensor * inp_mean = build_inp_mean();
                cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
            } break;
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            {
                ggml_tensor * inp_cls = build_inp_cls();
                cur = ggml_get_rows(ctx0, inp, inp_cls);
            } break;
        case LLAMA_POOLING_TYPE_RANK:
            {
                if (hparams.pooling_type_cls == LLAMA_POOLING_TYPE_MEAN) {
                    // modern bert with classifier_pooling = "mean" builds mean first then applies prediction head and classifier
                    // https://github.com/huggingface/transformers/blob/main/src/transformers/models/modernbert/modular_modernbert.py#L1404-1411
                    ggml_tensor * inp_mean = build_inp_mean();
                    cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
                } else {
                    ggml_tensor * inp_cls = build_inp_cls();
                    cur = ggml_get_rows(ctx0, inp, inp_cls);
                }

                // classification head
                // https://github.com/huggingface/transformers/blob/5af7d41e49bbfc8319f462eb45253dcb3863dfb7/src/transformers/models/roberta/modeling_roberta.py#L1566
                if (cls) {
                    cur = ggml_mul_mat(ctx0, cls, cur);
                    if (cls_b) {
                        cur = ggml_add(ctx0, cur, cls_b);
                    }
                    if (arch == LLM_ARCH_MODERN_BERT) {
                        cur = ggml_gelu(ctx0, cur);
                    } else {
                        cur = ggml_tanh(ctx0, cur);
                    }
                    if (cls_norm) {
                        // head norm
                        cur = build_norm(cur, cls_norm, NULL, LLM_NORM, -1);
                    }
                }

                // some models don't have `cls_out`, for example: https://huggingface.co/jinaai/jina-reranker-v1-tiny-en
                // https://huggingface.co/jinaai/jina-reranker-v1-tiny-en/blob/cb5347e43979c3084a890e3f99491952603ae1b7/modeling_bert.py#L884-L896
                // Single layer classification head (direct projection)
                // https://github.com/huggingface/transformers/blob/f4fc42216cd56ab6b68270bf80d811614d8d59e4/src/transformers/models/bert/modeling_bert.py#L1476
                if (cls_out) {
                    cur = ggml_mul_mat(ctx0, cls_out, cur);
                    if (cls_out_b) {
                        cur = ggml_add(ctx0, cur, cls_out_b);
                    }
                }

                // softmax for qwen3 reranker
                if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_QWEN3VL) {
                    cur = ggml_soft_max(ctx0, cur);
                }
            } break;
        default:
            {
                GGML_ABORT("unknown pooling type");
            }
    }

    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;

    ggml_build_forward_expand(gf, cur);
}

void llm_graph_context::build_sampling() const {
    if (samplers.empty() || !res->t_logits) {
        return;
    }

    std::array<ggml_tensor *, 2> outs;
    outs[0] = res->t_logits;

    auto inp_sampling = std::make_unique<llm_graph_input_sampling>(samplers);
    res->add_input(std::move(inp_sampling));

    std::map<llama_seq_id, std::vector<uint32_t>> sampling_rows;
    uint32_t n_rows = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.output[i]) {
            sampling_rows[ubatch.seq_id[i][0]].push_back(n_rows++);
        }
    }

    res->t_sampled.resize(n_rows, nullptr);
    res->t_sampled_probs.resize(n_rows, nullptr);
    res->t_sampled_logits.resize(n_rows, nullptr);
    res->t_candidates.resize(n_rows, nullptr);

    // res->t_logits will contain logits for all tokens that want the logits calculated (logits=1 or output=1)
    GGML_ASSERT(res->t_logits != nullptr && "missing t_logits tensor");
    if (res->t_logits_candidates) {
        GGML_ASSERT(res->t_logits_candidates->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_is_vector(res->t_logits_candidates));
        GGML_ASSERT(res->t_logits_candidates->ne[0] == res->t_logits->ne[0]);
    }

    // add a dummy row to keep the single-output graph static regardless of active samplers
    // multi-output graphs can still vary with the number of output rows
    ggml_tensor * logits_t = ggml_pad(ctx0, res->t_logits, 0, 1, 0, 0);

    for (const auto & entry : samplers) {
        if (entry.second->iface->backend_reset) {
            entry.second->iface->backend_reset(entry.second);
        }
    }

    static const std::vector<uint32_t> dummy_row = { 0 };

    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);

        // inactive samplers always work on the first row
        const bool active = it != sampling_rows.end();
        const auto & rows = active ? it->second : dummy_row;
        const int i_out   = active ? 1          : 0;

        for (uint32_t i = 0; i < rows.size(); ++i) {
            ggml_tensor * logits_seq = ggml_view_1d(ctx0, logits_t, logits_t->ne[0], rows[i] * logits_t->nb[1]);
            ggml_format_name(logits_seq, "logits_seq_%d_%u", seq_id, i);

            struct llama_sampler_data data = {
                /*.logits       =*/ logits_seq,
                /*.probs        =*/ nullptr,
                /*.sampled      =*/ nullptr,
                // Preserve an explicit compact-vocabulary token-id domain (for example
                // Qwen3.5 MTP d2t) while applying the upstream multi-row sampler API.
                /*.candidates   =*/ res->t_logits_candidates,
            };

            assert(sampler->iface->backend_apply);
            sampler->iface->backend_apply(sampler, ctx0, gf, &data);

            if (data.sampled != nullptr) {
                if (active) {
                    res->t_sampled[rows[i]] = data.sampled;
                }
                outs[1] = data.sampled;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.probs != nullptr) {
                if (active) {
                    res->t_sampled_probs[rows[i]] = data.probs;
                }
                outs[1] = data.probs;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.logits != nullptr) {
                if (active) {
                    res->t_sampled_logits[rows[i]] = data.logits;
                }
                outs[1] = data.logits;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.candidates != nullptr) {
                if (active) {
                    res->t_candidates[rows[i]] = data.candidates;
                }
                outs[1] = data.candidates;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }
        }
    }

    // TODO: Call backend_accept after all samplers have been applied.
    /*
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        if (it == sampling_rows.end()) {
            continue;
        }

        for (uint32_t row : it->second) {
            ggml_tensor * selected_token = res->t_sampled[row];
            if (selected_token != nullptr && sampler->iface->backend_accept) {
                sampler->iface->backend_accept(sampler, ctx0, gf, selected_token);
            }
        }
    }
    */
}

int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional) {
    // TODO move to hparams if a T5 variant appears that uses a different value
    const int64_t max_distance = 128;

    if (bidirectional) {
        n_buckets >>= 1;
    }

    const int64_t max_exact = n_buckets >> 1;

    int32_t relative_position = x - y;
    int32_t relative_bucket = 0;

    if (bidirectional) {
        relative_bucket += (relative_position > 0) * n_buckets;
        relative_position = std::abs(relative_position);
    } else {
        relative_position = -std::min<int32_t>(relative_position, 0);
    }

    int32_t relative_position_if_large = floorf(max_exact + logf(1.0 * relative_position / max_exact) * (n_buckets - max_exact) / log(1.0 * max_distance / max_exact));
    relative_position_if_large = std::min<int32_t>(relative_position_if_large, n_buckets - 1);
    relative_bucket += (relative_position < max_exact ? relative_position : relative_position_if_large);

    return relative_bucket;
}
