#include "common.cuh"

#define CUDA_GET_ROWS_BLOCK_SIZE 256
#define CUDA_GET_ROWS_BACK_BLOCK_SIZE 256

void get_rows_cuda(
        const void * src0_d, ggml_type src0_type, const int32_t * src1_d, void * dst_d, ggml_type dst_type,
        int64_t ne00, size_t nb01, size_t nb02, size_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12, size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3,
        cudaStream_t stream);

void ggml_cuda_op_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_get_rows_mean4(ggml_backend_cuda_context & ctx,
        const ggml_tensor * gather, ggml_tensor * dst);

void ggml_cuda_op_get_rows_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Pack encoded rows without dequantizing. Inputs are CUDA-accessible (including
// an explicitly mapped pinned-host device alias), and the caller owns their
// lifetime until the stream completes. A dead, negative or out-of-range ID
// produces an all-zero row. The live mask is strictly positive for live rows;
// attention must still mask dead slots, since a zero row can receive weight.
// Output is [query][selection][row_bytes], with caller-provided byte strides.
// Source and output must not overlap. No storage, host synchronization or
// implicit transfer is performed here.
cudaError_t ggml_cuda_gather_encoded_rows(
        const void * source, size_t source_row_stride, uint32_t source_rows,
        const int32_t * ids, size_t ids_query_stride,
        const float * live, size_t live_query_stride,
        void * output, size_t output_query_stride, size_t output_row_stride,
        uint32_t row_bytes, uint32_t width, uint32_t queries, cudaStream_t stream);
