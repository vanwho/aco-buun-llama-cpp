# Porting ACO to vLLM V1

This design targets [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0),
released December 8, 2026 at [4cc0dd4](https://github.com/vllm-project/vllm/commit/4cc0dd4cb95e7cbe783e2532778520cfda95b914).
It covers work package 8 of the [portability plan](aco-attention-portability.md).
The review is source-only. This fork ships no vLLM plugin, server flag or
vLLM benchmark result.

**Start with upstream HiSparse for Qwen4Exp and compatible DeepSeek V3.2
models.** These models choose their own keys. For ordinary causal grouped-query
attention (GQA), start by replaying the dense policy against vLLM traces.
Reducing the live GPU footprint will also require new allocation, transfer
and attention code.

## What the release already does

| Workload | Upstream path | Consequence for ACO |
| --- | --- | --- |
| Repeated prompts | [OffloadingConnector](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/kv_offloading_usage.md#L1-L26) stores completed prefix chunks in CPU memory or other tiers. | Compare prefix reuse separately from the cost of reading history during active decode. |
| Qwen4Exp QSA | [HiSparse](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/hisparse.md#L51-L72) backs main K/V on the host. Compressed keys, raw-key rings and recurrent state stay on device. | Preserve selection, the incomplete group and recurrent checkpoints. Prefix reuse rounds down to a scheduler page. Disaggregated prefill/decode with QSA and HiSparse is unsupported here. |
| Token-level sparse MLA | [DeepSeek V3.2](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/models/deepseek_v32/attention.py#L170-L214) supplies an indexer and top-k buffer. [FlashMLA sparse](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/backends/mla/flashmla_sparse.py#L912-L967) has HiSparse decode and staged prefill paths. | Reuse the device resolver for compatible backends. Preserve the latent and rotary layout. |
| Compressed and windowed models | [V4 and V4.1 use separate backends](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/backends/registry.py#L103-L129). [V4.1](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/models/deepseek_v41/sparse_mla.py#L34-L60) has window-only and ratio 1 or 2 compressed layers. [HiSparse rejects the V4 spec](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/hisparse/layout.py#L61-L74). | Treat these as separate future adapters. Require a verified spec, index domain, window, compressor checkpoint and tile layout for each. |
| Dense GQA | [HiSparse requires both sparse source and indexer specs](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/hisparse/layout.py#L158-L177). | Adding a connector alone leaves normal dense allocation and attention in place. Design a dedicated dense path. |

### Native sparse execution

[HiSparse is experimental](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/hisparse.md#L1-L18). Its scheduler-side
[coordinator](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/hisparse/coordinator.py#L956-L1025) tracks host IDs and spill transactions. The
hybrid KV cache manager (HMA) leases resident and hot GPU blocks. The
[connector](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/hisparse/connector.py#L225-L284) coordinates scheduler and worker roles. The
worker owns pinned memory and a per-cache runtime owns row placement.
[Decode resolves resident pages, hot hits and host misses on device](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/hisparse.md#L154-L174).
Keep that resolution on the original stream. Adding a dense shortlist
before the indexer could remove a row that the trained model would select.

For QSA, let `B` be the indexer token budget and `R` its compression ratio.
The [packed selection](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/models/qwen4_exp/nvidia/qsa_indexer.py#L198-L255) has `B + R - 1` columns of
request-relative token IDs padded with `-1`, then one valid-count column.
[Decode passes only the ID columns to the resolver](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/models/qwen4_exp/nvidia/qsa.py#L557-L615) and
passes the count separately to attention. Preserve both across compaction
and MTP reuse. Retain the [fused or separate main K/V write](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/models/qwen4_exp/nvidia/qsa.py#L1011-L1045).
For MLA, [HiSparseMLAIndexGroup](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/backends/mla/index_group.py#L222-L266) maps logical rows with
request indices and a source block table. Maintain producer/follower
groups exactly as configured. Turning on [IndexCache](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/index_cache.md#L31-L60)
changes which layers compute their own selections and warrants a separate
accuracy comparison.

[Verification shares a union of misses across queries](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/hisparse.md#L168-L174).
It can deduplicate transfers while each query keeps its original order,
mask and multiplicity. [Pure decode prefetch](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/hisparse.md#L230-L248) shares work
across a producer's layers. Mixed batches retain per-layer staging.
Use [the sizing code](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/hisparse/layout.py#L189-L207) and [runtime checks](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/hisparse/runtime.py#L121-L200)
to budget the maximum decode query count times the resolved selection
width, including any tail allowance. Respect the 32,768-slot limit, block
rounding and device shared-memory limit.

Deployment checks for this release include the following.

* Use [HiSparseConnector with host_pool_gib](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/hisparse.md#L28-L41) and HMA. The
  budget is per data-parallel replica. QSA's BLNHC layout copies all local
  heads' K/V per token into private rank pools. Account for replicated
  heads and padding. [MLA can share a host allocation on a node](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/hisparse.md#L97-L102)
  under multiprocessing tensor parallelism.
* Require [platform and model support, full input reservation, no pipeline
  or decode context parallelism and no FULL-only graph mode](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/vllm.py#L2020-L2059).
  Check [backend eligibility](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/backend.py#L350-L365) separately. CUDA supplies
  [CUDAHiSparseBackend](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/hisparse/backend.py#L20-L130). A hardware port needs host
  registration, view setup, transfer and event operations behind
  [the platform hook](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/hisparse.md#L275-L284). ROCm lacks this backend in this release.
* Combine connectors through [MultiConnector](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/vllm.py#L2356-L2364) when needed.
  [Generic offload can restore missing indexer blocks](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/hisparse.md#L185-L196)
  up to the main host prefix. Recompute from the shorter common hit when
  that suffix is unavailable.

## Proposed adapter boundaries

Use the [standalone C API](../aco/include/aco.h) for two independent jobs.

1. Call `aco_plan_dense_v1` on a host-owned snapshot per request generation
   and layer or allocation group. It returns ordered targets, candidate
   victims and the snapshot epoch. The runner must still reserve slots,
   validate owners and publish the replacement. The policy consumes
   summary IDs and evidence. It does not derive them from Q or K.
2. Use `aco_resolve_rows_v1` as an offline oracle on expanded native
   selections. Construct a binding table per request and generation, strip
   QSA's count column and preserve padding and duplicate IDs. Compare the
   identity and bytes of the resolved rows across tiers. vLLM returns
   physical device rows after staging, so raw integers can differ from
   [ACO's signed row references](../ggml/include/aco-row.h). Only use this
   header in a new kernel that understands both banks. Passing a negative
   archive reference to a native kernel can turn real history into padding.
   Fail on a missing or stale required row.

### What can live out of tree

* For a **prefix eviction experiment**, implement the CPU
  [CachePolicy](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_offload/cpu/policies/base.py#L65-L166) via [cache_policy_module_path](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/kv_offloading_usage.md#L233-L259).
  Track insertions and finished request accesses, skip referenced or
  protected chunks and evict exactly the requested count atomically or
  return failure. This API sees cache keys and reuse. It lacks per-query
  attention scores. A custom [OffloadingSpec](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_offload/base.py#L787-L852) can supply a
  manager and transfer worker for a new medium.
* For **attention experiments**, load an idempotent
  [general plugin](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/plugins/__init__.py#L16-L24) in all processes. Register an explicit
  [custom backend](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/backends/registry.py#L360-L425) before selection, implementing the
  metadata builder, implementation and [configuration checks](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/platforms/cuda.py#L462-L491).
  First delegate every all-resident batch to the original implementation.
* For **transport**, load a [V1 connector by module path](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/factory.py#L112-L128).
  Implement the scheduler and worker roles and the
  [all-group completion contract](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py#L101-L128) for HMA. A custom
  [scheduler class](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/scheduler.py#L304-L329) is possible but the interface is private.
  Keep the stock admission and async scheduling path where possible.

## Proposed dense implementation

Start on one CUDA device with ordinary causal GQA, one cache group, a
fixed known KV format, synchronous scheduling and single-token decode.
Initially disable prefix sharing, speculative decoding and graph capture.
These are staging choices for the prototype. Leave native sparse, sliding
window, hybrid state and shared-KV layers on their existing paths.

### 1. Observe scheduling without changing decisions

Instrument [running allocation](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L918-L945) and [waiting admission](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1519-L1577)
after local prefix lookup and external hit resolution.
[KVCacheManager.allocate_slots](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_manager.py#L428-L465) accounts for new and
lookahead positions. Track each scheduler step with a monotonically
increasing epoch. Read [new and cached request updates](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/output.py#L43-L150)
and resolve current group block tables, including resumed requests.
Batch order, physical block ID and Python object identity are all reusable.

Map each logical page to a unique nonzero ID scoped by request incarnation,
group and logical page number. Track content generation and slot ownership
separately. Translate scheduler token positions, hash granularity, group
block size and kernel block stride explicitly. If a group shares one
[block table across layers](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L682-L726), aggregate evidence and pin
requirements for the whole group or budget separate hot tables per layer.
One layer cannot independently free a shared allocation.

Use the last published target for `ACO_PREVIOUS`, mark the active write
and pin shared, protected, in-flight and speculative pages. Feed only
completed evidence into the next snapshot. Replay captures offline first.
For a live experiment, batch compact score summaries into an asynchronous
readback for a later step. The scheduler cannot know the current layer's
query at admission. A policy based on earlier evidence must measure its
lag. Same-query retrieval needs a worker-side device selector.

### 2. Establish attention correctness with all pages on device

[BlockTables](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/block_table.py#L138-L280) prepares read tables and write slot mappings.
Build fixed-capacity read descriptors alongside
[CommonAttentionMetadata](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/backend.py#L410-L439). Preserve `query_start_loc`,
`seq_lens`, effective causal flags and per-row logical positions, even
when compacting a non-contiguous set of pages. Rebuild the request map
after batch reorder. Exclude padding and the unused last-page suffix.
[Metadata can be shared across layers](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/attn_utils.py#L563-L595), so store any
layer-specific selections separately. Keep the write mapping intact.

Compute conservative subblock extrema from the actual decoded keys, update
or invalidate them at every write and rerank candidates on device. Port
the [dense ranking rules](aco-attention-portability.md#work-packages)
to the native layout. For example, [vLLM TurboQuant](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/backends/turboquant_attn.py#L123-L166)
uses a combined per-head slot and [separate update](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/backends/turboquant_attn.py#L497-L524).
Its [key rotation and value quantization](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/quantization/turboquant/config.py#L17-L50) require a
format-specific decoder. Never reinterpret these bytes as GGML Turbo4.

First evaluate every eligible row exactly once. For bounded staging, run
disjoint page partitions and combine partial outputs with compatible
log-sum-exp values using [merge_attn_states](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/ops/merge_attn_states.py#L71-L103). Handle empty
partitions explicitly. Reproduce the backend's scaling, positions, masks
and bias terms. Only enable approximate selected-page attention as a
separate opt-in mode after establishing this reference. Keeping all pages
allocated during this phase saves no GPU cache capacity.

### 3. Add bounded physical residency

Extend the vLLM cache setup for a host source group, GPU write/tail
leases and bounded GPU read slots. Follow the [HiSparse derived layer
pattern](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/hisparse/layout.py#L180-L222) with dedicated dense specs and manager policies.
The [experimental platform builder](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_config_builder.py#L19-L69) controls grouping and
placement. Introduce derived layer entries before [the exact partition
check](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_planning.py#L1019-L1047). The default builder [disallows combining model
grouping with HiSparse](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_planning.py#L1574-L1589). Budget host space for every
backed page and GPU space for pins, staging, transfers and all concurrently
admitted requests. Match startup and runtime [manager admission bounds](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/single_type_kv_cache_manager.py#L3454-L3486).
This needs coordinated runtime or platform changes.

Use [KVConnectorBase_V1](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py#L554-L677) to bind the manager. Report only
contiguous external prefix hits in `get_num_new_matched_tokens`. Observe
allocations in `update_state_after_alloc` and serialize versioned copy
commands in `build_connector_meta` for
[SchedulerOutput.kv_connector_metadata](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/output.py#L252-L306). The
[worker](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/kv_connector.py#L153-L249) binds metadata, calls `start_load_kv` and returns
completion records in `kv_connector_worker_meta`. Use [layer load and save
hooks](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py#L393-L460) to fence consumers and keep copy sources alive. Drain acknowledgements via
`update_connector_output`, including steps with no model forward.

Follow [HiSparse's two spill milestones](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/hisparse.md#L198-L226). Enqueue can allow
device reuse only with proven stream ordering. Publish the host copy after
completion. For a first implementation hold both leases through completion.
Recheck epoch, block generation and references before publishing new reads.
[Unpinning a block](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/block_pool.py#L730-L749) already makes it available for reuse.
A watcher cannot protect a pending DMA read. On pin overflow, failed copy
or stale ownership, discard the plan and retain a complete previous view,
restore the required pages or defer execution. Never use a dense kernel
against a table with holes.

### 4. Handle rollback and concurrent requests

[Allocation caps cache publication at finalized tokens](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_manager.py#L675-L689).
[Async scheduling adds placeholders](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/async_scheduler.py#L18-L55), and
[output processing](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L2518-L2586) corrects rejected positions and
accounts for tokens still in flight. Commit ACO evidence and prefix
visibility only for accepted, completed positions. Keep the verification
union leased until its last reader finishes. Invalidate rejected suffix
bindings, summaries and queued promotions, rebuilding a partially affected
page from its accepted rows. [truncate_computed_blocks](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_manager.py#L865-L875)
only slices a lookup result and cannot roll back physical state.

On [preemption](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L1877-L1915), cancellation or [request finish](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L3312-L3378),
retire the request epoch immediately. Drain outstanding events before
returning leases. Late completions may release their own resources only.
For tensor parallelism, coordinate any group-wide decision across ranks,
charge replicated heads and require completion on all owners before
publication. Preserve graph-stable buffer addresses and refresh values on
each replay when adding graph capture.

## Acceptance criteria for a future port

* Compare all-resident and partitioned dense logits to native attention
  at matched dtype and positions. For approximate decode, report retrieval
  quality and long-context accuracy separately from speed.
* Compare sparse logical selections, valid counts, resolved row contents
  and logits against native execution with and without HiSparse. Include
  QSA tail boundaries, shared-index followers and mixed prefill/decode.
* Compare rejection and resumption against a clean rebuild. Exercise shared
  prefixes, slot reuse, delayed transfers, cancellation and pressure from
  other requests. Require zero missing required rows and stale publications.
* Report occupied context, batch mix, cache format, graph mode, TTFT,
  inter-token latency distributions, throughput, acceptance, GPU and
  pinned-host peaks, transferred bytes, stalls and preemptions. Compare
  stock vLLM, generic prefix offload and eligible HiSparse independently.
