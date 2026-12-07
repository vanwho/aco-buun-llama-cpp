#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-quants.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// Compare query-major encoded GET_ROWS + Flash Attention with an independent
// F32 softmax over CPU-decoded Turbo4. Values are intentionally checked in
// their rotated domain, which is the output contract of Turbo4 attention.
static void test_encoded_attention(ggml_backend_t backend) {
    constexpr int dim = 256, rows = 12, width = 32, queries = 3, heads = 4;
    ggml_init_params params = { 2u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    assert(ctx);
    ggml_tensor * keys = ggml_new_tensor_2d(ctx, GGML_TYPE_TURBO4_0, dim, rows);
    ggml_tensor * values = ggml_new_tensor_2d(ctx, GGML_TYPE_TURBO4_0, dim, rows);
    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width*queries);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, 1, heads, queries);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, width, 1, 1, queries);
    auto make_gather = [&](ggml_tensor * src) {
        ggml_tensor * gathered = ggml_get_rows_encoded(ctx, src, ids);
        gathered = ggml_reshape_4d(ctx, gathered, dim, 1, width, queries);
        return ggml_permute(ctx, gathered, 0, 2, 1, 3);
    };
    ggml_tensor * k = make_gather(keys);
    ggml_tensor * v = make_gather(values);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f/16.0f, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    assert(ggml_backend_supports_op(backend, out));
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    std::vector<float> qdata(size_t(dim)*heads*queries), kdata(size_t(dim)*rows), vdata(kdata.size());
    for (size_t i = 0; i < qdata.size(); ++i) qdata[i] = 0.2f*std::sin(float(i)*0.07f);
    for (size_t i = 0; i < kdata.size(); ++i) {
        kdata[i] = 0.3f*std::sin(float(i)*0.041f);
        vdata[i] = 0.4f*std::cos(float(i)*0.027f);
    }
    const size_t row_bytes = ggml_row_size(GGML_TYPE_TURBO4_0, dim);
    std::vector<uint8_t> kb(row_bytes*rows), vb(row_bytes*rows);
    for (int r = 0; r < rows; ++r) {
        quantize_row_turbo4_0_ref(kdata.data() + r*dim, (block_turbo4_0 *) (kb.data() + r*row_bytes), dim);
        quantize_row_turbo4_0_ref(vdata.data() + r*dim, (block_turbo4_0 *) (vb.data() + r*row_bytes), dim);
    }
    std::vector<int32_t> indices(width*queries, -1);
    std::vector<ggml_fp16_t> masks(width*queries, ggml_fp32_to_fp16(-INFINITY));
    for (int t = 0; t < queries; ++t) for (int i = 0; i < 7; ++i) {
        indices[t*width+i] = (i*3+t*2)%rows;
        masks[t*width+i] = ggml_fp32_to_fp16(0.0f);
    }
    ggml_backend_tensor_set(keys, kb.data(), 0, kb.size());
    ggml_backend_tensor_set(values, vb.data(), 0, vb.size());
    ggml_backend_tensor_set(ids, indices.data(), 0, indices.size()*sizeof(indices[0]));
    ggml_backend_tensor_set(q, qdata.data(), 0, qdata.size()*sizeof(float));
    ggml_backend_tensor_set(mask, masks.data(), 0, masks.size()*sizeof(masks[0]));
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> actual(qdata.size());
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size()*sizeof(float));
    float worst = 0.0f;
    for (int t = 0; t < queries; ++t) for (int h = 0; h < heads; ++h) {
        const float * query = qdata.data() + (t*heads+h)*dim;
        float scores[7], values_dec[7][dim], max_score = -INFINITY;
        for (int i = 0; i < 7; ++i) {
            int r = indices[t*width+i];
            float key[dim];
            dequantize_row_turbo4_0_inv_fwht((const block_turbo4_0 *) (kb.data()+r*row_bytes), key, dim);
            dequantize_row_turbo4_0((const block_turbo4_0 *) (vb.data()+r*row_bytes), values_dec[i], dim);
            float score = 0;
            for (int d = 0; d < dim; ++d) score += query[d]*key[d];
            scores[i] = score/16.0f;
            max_score = std::max(max_score, scores[i]);
        }
        float denom = 0, weights[7];
        for (int i = 0; i < 7; ++i) { weights[i] = std::exp(scores[i] - max_score); denom += weights[i]; }
        for (int d = 0; d < dim; ++d) {
            float expected = 0;
            for (int i = 0; i < 7; ++i) expected += weights[i]*values_dec[i][d]/denom;
            const float got = actual[(t*heads+h)*dim+d];
            assert(std::isfinite(got));
            worst = std::max(worst, std::fabs(got-expected));
        }
    }
    std::printf("encoded gathered attention max error: %.8g\n", worst);
    assert(worst < 3e-3f);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}
