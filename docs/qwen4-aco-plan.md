# Qwen4 ACO on one RTX 4080

The implementation and measured profiles are in the [Qwen4 benchmark guide](qwen4-aco-benchmark.md).
The design record below keeps the original investigation and release criteria.

Ship one reproducible `llama-server` example for Qwen4-35B-A3B with 1,048,576 logical positions, 65,536 persistent GPU-hot target KV rows per attention layer, Turbo4 K and V, and a GPU MTP sidecar. The first release serves one causal text sequence. Every query must see the historical rows selected by Qwen4's native sparse attention, including rows in host RAM. The release evidence is a real prefill from an empty slot, generation with cold reads, and measured latency, memory and quality on the 4080.

## First gate — repair the native control

On the curated checkout at `ffbccad34`, the existing CPU Qwen4 fixture aborts at `GGML_ASSERT(in_attn == in_idx)`. With both recurrent slots occupied, `try_seq_cp(0, 1, 0, -1)` refuses a copy. The next assertion finds different destination membership in attention and the index. The hybrid base returns early on recurrent preflight refusal, while the indexed wrapper removes the destination index on a base failure. This failure occurs with synthetic weights and the pager off. Reproduce it from a fresh build directory.

```sh
cmake -S . -B build-cpu -G Ninja -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-cpu --target test-llama-archs
OMP_NUM_THREADS=2 build-cpu/bin/test-llama-archs -a qwen4exp -b CPU -s 17
```

**Sol** checks the same fixture on the migration parent and pinned Buun, then repairs failure atomicity at the appropriate owner. **Luna** checks the destination snapshot and the next decoded logits after refused normal and transient copies. Cover partial and full ranges, a successful copy after freeing the destination, and failure after a child has changed. Retain the native mirrored-slot invariant in this path. This fix gets its own commit. [Indexed copy implementation](../src/llama-memory-hybrid-idx.cpp) · [Hybrid preflight](../src/llama-memory-hybrid.cpp) · [Existing Qwen4 fixtures](../tests/test-llama-archs.cpp)

Establish two references. Pin Buun `1c48293608f9` for fork compatibility and ggml-org `0a069810e605` for the upstream MTP full-width hidden normalization. Start with the focused public-model port `08ae09ca3` and dependencies. A trial integration of all Buun changes produces conflicts in 23 files. Audit the MTP catch-up guard `85cfd3467`, batch-logit changes `6b8acb979` and `3ebad808f`, and lazy n-gram placement from `17e483fca`. Luna runs identical token IDs, weights, positions and batch splits through both references where their formats overlap. Save target logits, draft hidden states and logits through the second recursive proposal. Use F16 for the independent comparison and native Turbo4 in this fork for subsequent paged comparisons. Derive numerical tolerances from reference runs and check greedy tokens where the top-logit margin exceeds that tolerance. [Buun model port](https://github.com/spiritbuun/buun-llama-cpp/commit/08ae09ca3a0594613db4f271814d0f1f973e603f) · [MTP normalization correction](https://github.com/ggml-org/llama.cpp/pull/33778)

Preserve the migrated feature boundary. The standalone MTP commit `320923588` supports native CPU target KV with `--no-kv-offload --spec-draft-kv-device gpu`. Run its Qwen3.8 test through append, rejection and slot reuse, checking finite target and draft logits. The new Qwen4 profile uses `--cpu-moe` with target attention on CUDA. Keep Qwen3.8 ACO coverage in the regression suite. [Migration source](https://github.com/vanwho/buun-llama-cpp/tree/4d3e2a0579f81a4b3718a429ac34049ca55d6424)

## What the capacity calculation changes

Pin `ggml-org/Qwen4-35B-A3B-GGUF` at `d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e`. The three Q4_K_M target shards total 32.90 GB decimal. Their headers account for 16.88 GiB of routed experts, 10.73 GiB of n-gram weights, and 3.02 GiB of other weights. The matching external Q4_0 MTP artifact is 1.09 GB and has its own indexed attention block. Hash all four files in the run manifest. Confirm lazy n-gram reads and actual weight placement. [Pinned GGUF files](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e)

The trunk has 30 Gated DeltaNet layers and ten QSA layers. Each QSA layer has 16 attention query heads, two 256-wide KV heads and four 128-wide index query heads sharing a key. At native 1M context a query selects up to 512 complete four-token pools plus zero to three visible tail rows. A Turbo4 KV row occupies 528 bytes per layer, or 2,112 bytes per pool. [Model configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) · [Qwen4 graph](../src/models/qwen4exp.cpp)

| Trunk payload across ten QSA layers | 65,536 positions | 1,048,576 positions |
| --- | ---: | ---: |
| Turbo4 K and V | 330 MiB | 5,280 MiB |
| Existing F16 index layout, raw and representative slots | 320 MiB | 5,120 MiB |
| F16 raw keys alone | 160 MiB | 2,560 MiB |
| Compact F16 representatives, one per four tokens | 40 MiB | 640 MiB |

Use a global, compact GPU index. With 160 MiB of hot raw keys, the requested trunk uses **1,130 MiB of VRAM** and **7,350 MiB of cold host payload**. An all-resident Turbo4 KV control with the same compact index and raw-key policy uses **6,080 MiB of trunk VRAM**. Paging buys **4,950 MiB** for experts and scratch at the cost of host transfers. Benchmark both modes with the same expert budget where both fit, then give each its fastest configuration under the same total VRAM limit. Report where they cross over. Start with the conservative raw-key policy. Shrink GPU raw storage to the active build and rollback frontier only after exact replay tests establish how old partial pools are rebuilt.

The sidecar adds roughly 528 MiB of full-length Turbo4 KV and 512 MiB of current-layout index at 1M, before weights and scratch. A compact draft pool would occupy 64 MiB plus its raw working set. Read sidecar geometry **before** admitting target hot rows and experts. Check the external draft's `n_batch = n_ctx`, resolved `n_ubatch`, graph reserve and catch-up allocations independently. Record peak bytes by owner, including full host mirrors, recurrent state, active raw keys, prompt/output buffers and bounded transfer staging. [Server draft initialization](../tools/server/server-context.cpp)

## Implementation order and ownership

Use separate worktrees. Sol owns model, memory and server integration, Terra owns CUDA and transfers, and Luna owns the independent references, tests and reproducible example. During the native repair, Terra can benchmark transfers on captured or synthetic selections and Luna can build the deterministic fixtures. Land the following stages as independently reviewable functional commits.

### 1. Establish resident selection and measure the hardware

**Sol and Terra** implement compact indexing first with all target KV resident. For contiguous text, derive pool IDs and each query's causal end from logical positions. Incrementally publish new keys, retain sequence and generation identity, and handle incomplete pools per query. Reuse the native projection, M-RoPE positions, rotation, scores and tail inclusion. Compute exact top-k on GPU in bounded tiles, and bypass scoring when all eligible pools fit. Apply any tie rule consistently. The current host `set_input_kpool` walks pool arrays and builds masks. The replacement needs bounded host preparation and metadata transfer as well as bounded device scratch. A single dense F16 mask of `[1M, 2048]` occupies 4 GiB. Exercise graph reserve at startup and measure per-token host work. [Index inputs](../src/llama-memory-hybrid-idx.cpp)

**Luna** records per-query, per-layer selections on real text around the 2,048-cell transition and at 8K and 64K. Extend to 256K and near 1M as the reference becomes available. The existing `qsa_selected_idxs` is clamped for a physical gather. Capture logical pool and tail identities before clamping, with their live bits. Record cold fraction, union size, adjacent runs, reuse distance, and overlap across verify queries. Use a separate diagnostic run for traces. The GGML evaluation callback synchronizes execution and can change MoE scheduling. Time clean runs with the production paths active. [Native selection and dispatch](../src/models/qwen4exp.cpp) · [GGML scheduler](../ggml/src/ggml-backend.cpp)

**Terra** confirms actual SM89 attention dispatch, encoded Turbo4 row layout and interconnect bandwidth. The older fast path has F16, head-count and architecture constraints. A materialized F32 gather of 2,051 rows for 256 queries would use **2.00 GiB per layer** for K and V alone. At 1M the current `4 × queries × selected < available KV` dispatch guard already routes that shape away from the narrow gather. Record the actual route, peak scratch and time at each geometry. Anchor correctness to resident F16 and Turbo4 at 8K and 64K before forcing any eviction.

### 2. Prove a cold read end to end

**Sol** adds an explicit proposed `--kv-router qsa` capability under `--kv-pager selective` for indexed hybrid memory. Today the parser accepts `legacy` and `probe-rerank`. Preserve the existing dense meaning of `--kv-pager exact` and the native pager-off control. Reject unsupported placement, multi-sequence or router combinations at admission with an actionable diagnostic. Map each layer's logical rows to its own hot slots. Keep 256-token pages as host backing units and allow transfers of four-token pools. The 12,288-token generation tail is part of the 65,536 hot rows. Bound and report separate scratch in bytes, including prefill staging. Publish KV and index writes before selection can read them. Record the generation of each slot and staging buffer until its GPU consumers finish. A query must recover its own selected set even when adjacent queries share a DMA transfer. [Pager CLI](../common/arg.cpp)

**Terra** builds a simple reference path. Resolve hot hits on GPU. For cold misses, return compact IDs, coalesce host rows into a bounded pinned ring, bulk copy the encoded bytes and signal that layer's attention via CUDA events. Keep an all-hot path free of host synchronization. **Luna** forces early and middle cold selections in an 8K–16K logical fixture with 4K hot rows and a smaller output reserve. Compare fetched bytes, live sets, teacher-forced logits, stable greedy tokens and an appended turn against resident Turbo4. Include slot permutation, eviction while work is in flight, stale completion, cancellation and reset. Require this small end-to-end pass before scaling up or fusing kernels.

### 3. Optimize prefill and decode independently

**Prefill.** Global exact scoring still costs about **1.41 PFLOP of index dot products** across ten layers for a causal 1M prefill, counting a multiply-add as two operations. Locality also determines transfer cost. Under a synthetic independent uniform selection of 512 out of 262,144 pools per query, the expected fraction touched by a batch of size `B` is `1 − (1 − 512/262144)^B`. At 1M, with 495 MiB of cold KV per layer, 128 queries touch about **110 MiB**, 256 about **195 MiB**, and 2,048 about **486 MiB**. These are replay cases. Use real layer traces to select a policy.

**Terra** compares gathering the deduplicated union once per layer and query tile with reading contiguous spans in bounded waves as union density rises. Preserve a compact membership list per query and its causal tail. Measure exposed synchronization, CPU packing, copy runs, bytes and effective bandwidth before choosing the crossover. Merge each wave's online-softmax maximum, denominator and weighted output, including empty waves. Apply the Turbo4 value inverse and mean restoration once after reduction. Verify against the resident path. Reuse the existing partial-state implementation where applicable. Profile 64K, 256K and 512K before the full run. Record cumulative prefill wall time and projected completion time at each milestone. [Paged Turbo4 attention](../ggml/src/ggml-cuda/fattn-paged-turbo4.cuh) · [FlashOffloading prefill and decode study](https://arxiv.org/abs/2611.07542)

**Decode and short MTP verification.** A single all-cold query requests at most **10.33 MiB** of encoded trunk KV across ten QSA layers. Measure the serial waits between layer selection and attention as well as total PCIe bytes. Compare the staged reference with coalesced GPU reads from bounded mapped host slabs on this card if mapping is available. Preserve CUDA graph replay and CPU expert overlap, and benchmark all-hot, random-cold and real-text traces. Select the faster route on the 4080. HiSparse evaluated GPU-managed fetches on H200, B200 and GH200. Those measurements justify an experiment here. [HiSparse](https://arxiv.org/abs/2608.07009) · [CUDA mapped memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#zero-copy)

### 4. Integrate MTP, tune residency and ship

**Sol and Luna** test the independent Q4_0 sidecar with GPU draft KV at depths one and two, alongside MTP off. Verify each target query with its own native selections. Commit only accepted positions across target and draft KV, index representatives, DeltaNet state and n-gram history. Force full acceptance, partial acceptance and full rejection crossing four-token pool and 256-token page boundaries. Compare suffix replay, second proposals, and next logits to a clean run. Honor the recurrent rollback depth and replay from a trusted prefix for older edits. Refuse serialized prefix adoption until all required state can be restored atomically. Measure draft catch-up separately. If the stock sidecar exceeds the peak budget or dominates latency, port the already validated compact path to its single indexed layer.

**Terra** sweeps expert cache off, explicit budgets starting at 4–7 GiB, and automatic fit. Measure actual CPU expert execution, asynchronous admissions, overlap, PCIe traffic and n-gram reads across prefill and decode. Choose the fastest stable allocation under measured prefill, verification and slot-reuse peaks. Start with 512–1,024 MiB of device headroom and report observed minimum free VRAM. Count sustained swap I/O, locked and anonymous memory, and file-backed RSS separately. Schedule an exclusive hardware window for the finalists. The existing Qwen3.8 service already occupied most of this GPU during review.

**Luna** ships the exact SM89 build and loaded library revisions, model hashes, command, smoke request, opt-in long test and machine-readable measurements. Record prompt token IDs, sampling settings, seeds, driver version and PCIe topology. The following is the *planned* command shape. `--kv-router qsa` still requires implementation. The example uses explicit draft types and disables context shifting. Start native with `--kv-pager off`, MTP off, and `-c 65536`, then add each feature after its gate. Verify the n-gram tensor's CPU placement on the pinned build.

```sh
llama-server -m "$MODEL_DIR/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" \
  -md "$MODEL_DIR/mtp-Qwen4-35B-A3B-Q4_0.gguf" \
  -ngl 999 --cpu-moe --moe-cache 4096 -fa on --fit off \
  -c 1048576 -np 1 -b 1024 -ub 128 --no-context-shift \
  -ctk turbo4 -ctv turbo4 -ctkd turbo4 -ctvd turbo4 \
  --spec-type draft-mtp --spec-draft-kv-device gpu --spec-draft-n-max 2 \
  --kv-pager selective --kv-router qsa --kv-page-size 256 --kv-hot-pages 256 \
  --kv-gen-tail 12288 --jinja
```

## Release evidence

| Question | Required evidence |
| --- | --- |
| Is the model attending to the right history? | Forced cold IDs resolve to the original bytes and positions in every layer. Compare resident and paged logits at matched precision. Cover threshold, ties, tail, multi-turn reuse, cutoff, replay and reset. Test early, middle and late facts with distractors on multiple prompts and compare answers to the reference. |
| Does a real 1M request work? | Start with an empty slot and process 1,036,288 actual prompt tokens including template and BOS. Reserve the remaining 12,288 logical positions for generated output and speculative lookahead. Continue with deterministic appends through the last valid position. Assert exact boundary admission and refusal beyond it with context shifting disabled. Log real occupancy, fixed 65,536 persistent hot rows per layer, peak transient bytes, live cold reads and finite output. Repeat a late-context request and check for growing memory or new swap I/O. |
| How fast is the first answer? | Publish time from empty request to first generated token, separate load time, cumulative prefill wall time and tokens/s through 64K, 256K, 512K and the real full run. Report warmed-prefix append separately. A configured window or an extrapolation cannot satisfy the full-run gate. |
| Does paging buy more than the experts cost? | Compare native 64K, compact full-resident KV where it fits, and the 64K-hot profile under matched weights. Record fixed-expert and best-fit runs, cold/warm experts and MTP off/depth one/two. Report accepted output tokens per wall second including verification, per-depth acceptance, peak VRAM, host memory, transfer bytes and waits. Record actual samples and median/range for three independent finalist decode trials. Use hundreds of streamed tokens for p95 inter-token gaps. |

The engineering targets are at least **90% of matched native decode throughput while all hot** and **20 generated tokens/s median near 1M**. Report the fastest correct 64K-hot configuration, the strongest feasible long-context control, their throughput difference, and the dominant measured bottleneck. A speed claim requires the hardware run. Keep functional and performance results individually visible if the target is missed.
