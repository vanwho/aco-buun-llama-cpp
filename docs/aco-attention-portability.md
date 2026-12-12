# ACO attention portability review and implementation plan

Base commit `dd3f10cf0` is the published 1.1.0 release on `main`. This is a
source review. The changes planned here need validation before release.

## What should be shared

Dense selection estimates which historical pages matter. Native sparse models
already specify the rows, pools or blocks that can contribute to each query.
Keep that decision with the model and share the operations that consume it.
MoE changes weight placement independently of the attention layout.

| Attention family | Authoritative selection | Reusable implementation and boundaries |
| --- | --- | --- |
| Qwen35 and Qwen35MoE | Causal GQA pages, protected prefix and recent work, optional probe reranking | Existing hybrid memory passes its pager plan to the attention child. Qwen35 owns the isolated recurrent prefix probe and its server MTP carry contract. |
| Standard Llama, Qwen3 and Qwen3MoE decoders | Ordinary causal GQA with one K/V cache | They call the common attention builder. The plain cache constructor currently drops the pager plan. A width-128 port needs the encoded packed path after eviction. The direct paged CUDA kernel requires width 256. |
| Qwen4EXP | Four-token index pools plus an incomplete tail | Keep global index visibility, archive and hot ring writes, direct encoded selected rows when supported and a single gather fallback. Preserve rollback and the ordinary causal mask for ambiguous input layouts. |
| DeepSeek 3.2, GLM-DSA, Dots3Note, HY-V4 | Token top-k over an index cache, sometimes shared between layers | The same MLA graph builds a dense scatter mask for each layer. The compact latent key also supplies the value view. It needs a dedicated storage adapter before host tiering. |
| GLM5-Next | Learned pooled key gates and signed scores | Can share indexer arithmetic with Qwen4. Preserve model-specific pooling, tail policy, and shared selections. |
| DeepSeek 4 and 4.1 | Compressed history combined with a local window | The bound on visible rows depends on causality. Preserve the compressed memory and window state together. |
| MiniMax M3 | Per-group position blocks and mandatory local blocks | Route through its position-to-cell map. A block number cannot index an arbitrary physical K/V row. |

Query-sensitive min/max bounds motivate conservative rounding on each
subblock. Reranking over a candidate set remains approximate even when the
bounds enclose every decoded component. A trained sparse indexer needs its
original scoring, masks and top-k domain. A second page shortlist in front of
it can lose valid rows. [Quest](https://arxiv.org/abs/2406.10774) ·
[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)

## Work packages

1. **Dense ranking correctness and cost** — `ggml/src/ggml-cpu/ops.cpp`
   and the CUDA page kernels. Initialize both rank partitions to invalid
   records. Emit resident entries at zero and cold entries at the requested
   resident width even if the resident partition is underfilled. Skip
   zero-width partitions before accessing a replacement slot. Round decoded
   extrema outwards to binary16, check short source spans before subtraction,
   and decode a Turbo4 key once for all query heads and probes that consume it.
   Preserve per-channel reduction order, invalidation and chunk merging.
   Check zero and partial partitions, tiny signed values, stale slots and
   chunked GQA against a full-precision oracle in the validation pass.
2. **Rollback and index metadata** — `src/llama-kv-cache.cpp` and
   `src/llama-memory-hybrid-idx.cpp`. Specific-sequence removal scans all
   allocated cells even for a rejected draft suffix. Use the existing
   ordered position index for short ranges, retaining physical mutation
   order and the lowest free head. Keep wildcard and bulk scan behavior.
   Avoid reconstructing full temporary pool metadata when a single compact
   sequence already owns the ordered layout. Check duplicate positions,
   interleaved cells, shared ownership, partial restore and ring wrap.
3. **Native sparse graphs** — `src/llama-graph.*` and sparse model builders.
   Share the fused and portable Lightning Indexer lowering where tensor
   conventions agree. Keep the learned projections and normalization in
   each model. Use the causal mask directly for a proven complete permutation
   and reuse scatter results only for identical mask and selection tensors
   within a graph. Preserve all index writes. Bound compressed attention
   only when the window proof holds. Check signed scores, equal scores,
   multiple streams, shared indexers, padding and non-causal masks.
4. **Dense admission and plain-cache integration** — `src/llama-context.cpp`,
   `src/llama-model.cpp` and pager capability helpers. Use one opt-in model
   profile for admission and execution. Inspect only trunk attention layers.
   Check the actual CUDA device, static Turbo4, Flash Attention, divisible
   uniform GQA, supported widths, pager and probe limits before allocation.
   Pass the plan through ordinary K/V construction. Let complete history
   use its native contiguous view and eligible incomplete history use
   encoded packing. Keep width-256 direct dispatch and exact page waves
   isolated from the width-128 port. Reject incompatible masks, SWA, cache
   sharing, unsupported draft carry and latent layouts. Validate each new
   decoder below and above the hot boundary with deterministic inputs.
5. **Qwen4 and portability integration** — honor indexer backend support,
   preserve a fallback for non-fused execution, and avoid constructing a
   second full mask when the selected rows already encode the full causal
   rule. Recheck all assumptions on graph reuse. Check native, paged and
   MTP outputs at pool boundaries and after rollback before publishing
   accuracy or speed claims.

## Port and validation contract

For a new decoder, identify its memory owner, physical row layout, position
mapping, per-layer K/V geometry and attention modifiers. Verify every cache
write and restore path, including speculative rejection. Opt in only at
the shared admission boundary when the existing storage and graph paths
cover those semantics. A new sparse storage adapter must separately specify
which selection IDs are safe to gather, how to mask padded IDs, which
inputs outlive graph reuse and how a rollback invalidates hot ownership.
Keep a reference route for parity work. Never infer support from a model
name prefix, MoE routing or the presence of indexer metadata alone.

The later validation pass should compare dense all-hot logits to native,
exercise evicted and promoted pages with protected instructions, compare
sparse selected IDs and masked outputs to each model's original graph,
and compare rollback against an independent rebuild. Record prefill for
the latest chunk, decode distributions, acceptance and memory at the same
occupied depths using the [release protocol](../benchmarks/qwen4-35b-a3b/README.md).
Measure transfer volume and graph splits separately before attributing gains.

## Extension to other inference servers

The existing dense controller in `src/llama-kv-policy.cpp` uses only the C++
standard library. Its callers supply page identities, pins and attention
evidence. The CUDA direct sparse consumer in `fattn-mma-turbo.cuh` reads
signed hot or archive rows selected by the model. These are two useful
boundaries that do not require exporting a llama context or a GGML tensor.

6. **Cross-runtime dense policy** — expose the same controller through a
   standalone CMake target in `aco/` and a versioned C interface. Use one
   immutable snapshot per call, fixed-width IDs and host-owned buffers.
   Return ordered targets and victims plus an epoch. Reject malformed or
   stale inputs before publishing outputs. Keep allocation, page lifetime,
   batch scheduling, transfers and the commit fence in the runner. Remove
   repeated linear membership scans and repeated score evaluation in the
   shared policy without changing ties, quotas, reasons or input order.
7. **Native sparse addressing** — share a small C and CUDA compatible row
   reference contract with the live Turbo4 consumer. Provide a host reference
   for resolving selected rows against a generation-checked snapshot. Keep
   padding, duplicates and per-query order. A missing required row must fail
   the operation. Production GPU adapters should form references on the
   original stream with no host copy of the selection. Check ring wrap,
   recycled addresses, signed limits, missed rows and rollback in validation.
8. **Runner adapters** — research vLLM and Basalt separately, map concrete
   allocation and execution hooks, and identify which existing mechanisms
   already implement sparse offload. Compare the SGLang decode path. Document
   proposed adapter stages separately from the code shipped in this fork.
   First compare decisions on captured metadata. Enable physical replacement
   only after verifying ownership, cancellation and rollback on each runner.

The [vLLM HiSparse design](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/hisparse.md)
already separates logical host ownership and GPU leases for sparse models.
[SGLang HiSparse](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hisparse_guide.mdx)
also keeps selected data in GPU buffers with host backing in disaggregated
decode. Reuse those runtimes' physical cache managers. Applying the dense
controller to a learned sparse top-k would change the computation.
