#include "llama-cpp.h"
#include "llama-kv-pager-config.h"
#include "llama-memory-hybrid-idx.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

std::vector<uint8_t> save_sequence(llama_context * ctx, llama_state_seq_flags flags) {
    const size_t size = llama_state_seq_get_size_ext(ctx, 0, flags);
    GGML_ASSERT(size > 0);
    std::vector<uint8_t> bytes(size);
    GGML_ASSERT(llama_state_seq_get_data_ext(ctx, bytes.data(), bytes.size(), 0, flags) == size);
    return bytes;
}

std::vector<float> decode_next(llama_context * ctx, int32_t n_vocab, llama_token token) {
    GGML_ASSERT(llama_decode(ctx, llama_batch_get_one(&token, 1)) == 0);
    const float * logits = llama_get_logits_ith(ctx, -1);
    GGML_ASSERT(logits != nullptr);
    return {logits, logits + n_vocab};
}

} // namespace

// Run with LLAMA_QWEN4_QSA_MAPPED_ARCHIVE=1 and a Qwen4 fixture from test-llama-archs.
int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <qwen4exp-moe.gguf>\n", argv[0]);
        return 2;
    }

    ggml_backend_load_all();
    auto * device = ggml_backend_dev_by_name("CUDA0");
    GGML_ASSERT(device != nullptr);
    ggml_backend_dev_t devices[] = { device, nullptr };
    const llama_model_kv_override overrides[] = {
        { LLAMA_KV_OVERRIDE_TYPE_INT, "qwen4exp.context_length", {512} },
        { LLAMA_KV_OVERRIDE_TYPE_INT, "qwen4exp.attention.indexer.top_k", {2048} },
        {},
    };
    auto model_params = llama_model_default_params();
    model_params.devices = devices;
    model_params.n_gpu_layers = 999;
    model_params.kv_overrides = overrides;
    llama_model_ptr model(llama_model_load_from_file(argv[1], model_params));
    GGML_ASSERT(model != nullptr);

    llama_kv_pager_config pager;
    pager.mode = llama_kv_pager_mode::selective;
    pager.router = llama_kv_router_mode::qsa;
    pager.hot_pages = {false, 1};
    auto params = llama_context_default_params();
    params.n_ctx = 512;
    params.n_batch = 512;
    params.n_ubatch = 32;
    params.n_threads = 2;
    params.n_threads_batch = 2;
    params.n_seq_max = 1;
    params.type_k = GGML_TYPE_TURBO4_0;
    params.type_v = GGML_TYPE_TURBO4_0;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.kv_pager_config = &pager;
    llama_context_ptr ctx(llama_init_from_model(model.get(), params));
    GGML_ASSERT(ctx != nullptr);

    auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get()));
    GGML_ASSERT(mem != nullptr);
    auto * archive = mem->get_mem_attn();
    auto * mapped_buft = llama_qsa_mapped_buffer_type(device);
    GGML_ASSERT(mapped_buft != nullptr && ggml_backend_buft_is_host(mapped_buft));
    GGML_ASSERT(archive->get_mapped_host_device() == device);
    const auto archive_memory = archive->memory_breakdown();
    GGML_ASSERT(archive_memory.size() == 1 && archive_memory.at(mapped_buft) > 0);
    const char * host_raw = std::getenv("LLAMA_QWEN4_QSA_HOST_RAW");
    const bool expect_host_raw = host_raw != nullptr && host_raw[0] == '1' && host_raw[1] == '\0';
    const auto raw_memory = mem->get_mem_idx()->memory_breakdown();
    GGML_ASSERT(raw_memory.size() == 1 && raw_memory.begin()->second > 0);
    GGML_ASSERT(ggml_backend_buft_is_host(raw_memory.begin()->first) == expect_host_raw);

    // More live rows than the hot ring, with top_k selecting every complete pool.
    std::vector<llama_token> prompt(300);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = 1 + (i*37)%120;
    }
    GGML_ASSERT(llama_decode(ctx.get(), llama_batch_get_one(prompt.data(), prompt.size())) == 0);
    const llama_pos frontier = llama_pos(prompt.size() - 1);
    GGML_ASSERT(llama_memory_seq_pos_max(mem, 0) == frontier);

    const auto host = save_sequence(ctx.get(), 0);
    const auto on_device = save_sequence(ctx.get(), LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    GGML_ASSERT(on_device.size() < host.size());
    auto too_small = on_device;
    GGML_ASSERT(llama_state_seq_get_data_ext(ctx.get(), too_small.data(), too_small.size() - 1, 0,
            LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) == 0);

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const auto reference = decode_next(ctx.get(), n_vocab, 91);
    GGML_ASSERT(llama_memory_seq_pos_max(mem, 0) == frontier + 1);

    std::vector<float> first_restored;
    float max_delta = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        // Clear invalidates the ephemeral hot ring and rolls back the added token.
        llama_memory_clear(mem, true);
        GGML_ASSERT(llama_memory_seq_pos_max(mem, 0) == -1);
        GGML_ASSERT(llama_state_seq_set_data_ext(ctx.get(), on_device.data(), on_device.size(), 0,
                LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) == on_device.size());
        GGML_ASSERT(llama_memory_seq_pos_max(mem, 0) == frontier);
        GGML_ASSERT(save_sequence(ctx.get(), 0) == host);

        auto logits = decode_next(ctx.get(), n_vocab, 91);
        const auto best = [](const std::vector<float> & values) {
            return std::max_element(values.begin(), values.end()) - values.begin();
        };
        GGML_ASSERT(best(logits) == best(reference));
        for (size_t i = 0; i < logits.size(); ++i) {
            GGML_ASSERT(std::isfinite(logits[i]) && std::isfinite(reference[i]));
            max_delta = std::max(max_delta, std::abs(logits[i] - reference[i]));
        }
        // Hot versus restored archive slots may change FA reduction order.
        GGML_ASSERT(max_delta < 1e-4f);
        if (pass == 0) {
            first_restored = std::move(logits);
        } else {
            GGML_ASSERT(logits == first_restored);
        }
    }

    std::printf("mapped QSA checkpoint passed: archive=%zu host state=%zu device metadata=%zu max logit delta=%g\n",
            archive_memory.at(mapped_buft), host.size(), on_device.size(), max_delta);
}
