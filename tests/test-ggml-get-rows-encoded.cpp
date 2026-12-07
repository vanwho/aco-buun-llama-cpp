#include "ggml.h"
#include "ggml-cpu.h"
#include "test-encoded-attention-common.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>

int main() {
    ggml_init_params params = { 4u*1024u*1024u, nullptr, false };
    ggml_context * ctx = ggml_init(params);
    assert(ctx);
    constexpr int64_t dim = 512, n_rows = 9, width = 5, streams = 2, batches = 2;
    ggml_tensor * storage = ggml_new_tensor_4d(ctx, GGML_TYPE_TURBO4_0, dim, n_rows + 2, streams, batches);
    ggml_tensor * src = ggml_view_4d(ctx, storage, dim, n_rows, streams, batches,
        storage->nb[1], storage->nb[2], storage->nb[3], storage->nb[1]);
    ggml_tensor * ids = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, width, streams, batches);
    const int32_t picks[20] = { 8, 2, -1, 0, 9, 1, 8, 1, 4, 3,
                                0, 7, 3, -9, 4, 4, 2, 0, 8, 1 };
    std::memcpy(ids->data, picks, sizeof(picks));
    auto * data = static_cast<uint8_t *>(storage->data);
    for (size_t i = 0; i < ggml_nbytes(storage); ++i) data[i] = uint8_t((i*17 + 3) & 255);
    ggml_tensor * legacy = ggml_get_rows(ctx, src, ids);
    ggml_tensor * out = ggml_get_rows_encoded(ctx, src, ids);
    assert(legacy->type == GGML_TYPE_F32 && out->type == GGML_TYPE_TURBO4_0);
    ggml_tensor * packed = ggml_reshape_4d(ctx, out, 256, 2, width, streams*batches);
    assert(packed->ne[0] == 256 && packed->ne[1] == 2 && packed->ne[2] == width && packed->ne[3] == streams*batches);
    ggml_tensor * k = ggml_permute(ctx, packed, 0, 2, 1, 3);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 256, 1, 16, streams*batches);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, width, 1, 1, streams*batches);
    ggml_tensor * attn = ggml_flash_attn_ext(ctx, q, k, k, mask, 1.0f/16.0f, 0.0f, 0.0f);
    assert(attn->ne[0] == 256 && attn->ne[1] == 16 && attn->ne[2] == 1 && attn->ne[3] == streams*batches);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    assert(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS);
    const size_t row_bytes = ggml_row_size(src->type, dim);
    for (int z = 0; z < batches; ++z) for (int y = 0; y < streams; ++y) for (int x = 0; x < width; ++x) {
        const int row = picks[(z*streams + y)*width + x];
        const uint8_t * actual = (const uint8_t *) out->data + x*out->nb[1] + y*out->nb[2] + z*out->nb[3];
        if (row < 0 || row >= n_rows) {
            for (size_t i = 0; i < row_bytes; ++i) assert(actual[i] == 0);
        } else {
            const uint8_t * expected = (const uint8_t *) src->data + row*src->nb[1] + y*src->nb[2] + z*src->nb[3];
            assert(std::memcmp(actual, expected, row_bytes) == 0);
        }
    }
    ggml_free(ctx);
    ggml_backend_t backend = ggml_backend_cpu_init();
    assert(backend);
    test_encoded_attention(backend);
    ggml_backend_free(backend);
}
