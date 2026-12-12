# Porting ACO to Basalt on an RTX 4080

This is a source review and a proposed adapter. No Basalt code has been
changed or benchmarked. Start with **Qwen4 prompt processing**. Basalt already
fetches the exact blocks that its sparse decoder selects. Prompt processing
can still transfer a whole layer of history for each new chunk.

## Choose a source tree

The [upstream build](https://github.com/jesdga95/basalt/blob/b0a27e8a63626ce747aa0b097f098f16caa9e2b3/cmake/target_arch.cmake#L15-L30) targets compute
capability 12.0 or 12.1. [Ada peer kernels](https://github.com/jesdga95/basalt/blob/b0a27e8a63626ce747aa0b097f098f16caa9e2b3/CMakeLists.txt#L79-L84) cover
a secondary device. For a single RTX 4080 use the
[sm_89 fork by FahadAlAlawi](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/cmake/target_arch.cmake#L18-L32)
at `3e7e06e`. Its [reported development machine](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/README.md#L58-L66)
has a 16 GB RTX 4080. Other Ada ports have narrower scope.
[Adamant](https://github.com/nixcat-dev/adamant/blob/518b3173ff2a01a30571b28a598d2e0c1106872a/README.md#L5-L15) targets Qwen3.8-Flash-Next and
[basalt-ada-sm89](https://github.com/hanifalisohag/basalt-ada-sm89/blob/1a44f789e5efaf8c33fc59ee50e3c7db7884991d/README.md#L11-L22) lists Qwen3.8-27B and Inkling 2
Mini as its Ada paths. Source links below use the RTX40 fork unless marked upstream.

## Qwen4 sparse attention

The [upstream cache design](https://github.com/jesdga95/basalt/blob/b0a27e8a63626ce747aa0b097f098f16caa9e2b3/include/basalt/models/qwen4exp/kernels/kv_stream.hpp#L1-L21) also applies
to the fork. [`KvHostPools`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/include/basalt/models/qwen4exp/kernels/kv_stream.hpp#L29-L49) holds the authoritative
encoded K/V in pinned, device-mapped host memory. The GPU stores a working
set. [`KvStreamMap`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/include/basalt/models/qwen4exp/kernels/kv_stream.hpp#L67-L94) maps logical blocks to slots
at stable device addresses. A separate static ring serves the drafter.

1. **Check the native selections first.**
   [`qsa_step_fill`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/kernels/qsa.cu#L701-L716) sets the active cell count.
   Read only `kStepWidth` entries of each query's `cap`-stride ID list.
   Preserve their order. A [2,048-cell budget](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/include/basalt/models/qwen4exp/kernels/qsa.hpp#L124-L133) with
   four-cell blocks and 2,052 visible cells gives 2,051 active IDs here.
   The [threshold rule](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/kernels/qsa_select.cu#L148-L159) can take part of a block.
   [The buun-llama-cpp Qwen4 graph](../src/models/qwen4exp.cpp) takes 512 complete
   blocks and masks the three unused tail positions in this example. Compare
   each adapter against its own runtime's selected IDs and logits.
2. **Observe existing decode and verify.** In
   [`Verifier::WindowRecorder::qsa`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/decode/verify/record_qsa.cpp#L301-L357),
   follow `qsa_block_topk` through
   [`qsa_kv_resolve`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/decode/layer.cpp#L1113-L1129) or
   `kv_stream_resolve_seg` to attention. The
   [device CLOCK sweep](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/kernels/kv_stream.cu#L132-L213) protects the
   current union of selected blocks. The
   [resolve and copy kernels](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/kernels/kv_stream.cu#L309-L353) run on
   the graph stream. Keep that ordering. Read
   [`kv_stream_counters`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/kernels/kv_stream.cu#L396-L405) at
   request boundaries only. Treat overflow or an unresolved ID as a failed
   run. Never drop a selected cell to fit a smaller cache.
3. **Verify addressing offline.** Feed a completed trace to
   [`aco_resolve_rows_v1`](../aco/include/aco.h) per session and layer.
   For cell `t`, use `b = t / page_size` and `offset = t % page_size`.
   A valid slot yields `hot = page_table[b] * page_size + offset`.
   The host binding is `cold = t`. These are cell ordinals. Basalt still
   applies the [head and page strides](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/include/basalt/models/qwen4exp/kernels/qsa.hpp#L61-L73) to read bytes.
   Exclude in-progress claims (`-2`) and verify reverse ownership before
   accepting a slot. Invalidate bindings on reuse, edits and rollback.
   A production adapter must resolve on device without copying IDs to the CPU.
4. **Try selective staging for prompt chunks.**
   [`Prefill::Run::Chunk::qsa`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/prefill/qsa.cpp#L75-L88) calls
   `kv_stage_from_host` before [scoring and top-k](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/prefill/qsa.cpp#L183-L211).
   Keep the full index visible and preserve the host and resident append
   writes. Group consecutive queries into tiles whose distinct blocks provably
   fit. Fetch each missing block once and keep it resident through the tile's
   last reader. Keep the existing [staged attention](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/prefill/qsa.cpp#L258-L297)
   when coverage is high, capacity is uncertain or the consumer needs an
   identity table. Compare PCIe bytes and chunk latency before choosing a cutoff.

For [two 256-wide KV heads](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/include/basalt/models/qwen4exp/kernels/qsa.hpp#L91-L113) an
[int8 block including scales](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/kernels/kv_stream.cu#L293-L301) costs 4,224 bytes.
At 262,144 cells that is **264 MiB of pinned memory per QSA layer**.
The [streaming plan](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/decode/layer.cpp#L460-L473) enforces a
[20,480-cell floor](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/decode/layer.cpp#L522-L524), or 20.625 MiB of GPU
K/V per such layer. Budget index keys, staging, weights, graph buffers and
concurrent sessions separately. Confirm active streaming and allocated
slots in the [session log](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/load/sessions.cpp#L270-L274). The [CLI guard](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/cli/options.cpp#L135-L144)
rejects `--kv k8v5` with a positive `--kv-resident`.

## Dense Qwen35 and rollback

- **Trace first.** [Session allocation](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/dense/session.cpp#L83-L137)
  and [`KvFar`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/include/basalt/kernels/gqa_attn.hpp#L51-L70) split the
  cache at one position. [`win_attn`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/dense/forward.cpp#L292-L309)
  calls `attn_qk_prepare` and `gqa_decode_attn`.
  [`stage_prefetch` and `stage_far`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/dense/forward.cpp#L482-L513)
  copy the host suffix for prompts. Start with int8 or FP16 under the
  [streaming format checks](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen35/adapter.cpp#L933-L946).
- **Simulate placement.** Call [`aco_plan_dense_v1`](../aco/include/aco.h)
  outside graph capture on immutable, per-layer snapshots. Give logical
  pages stable nonzero IDs, pin writes and speculative readers, and reject
  stale epochs at publication. A variable hot set requires a new page table
  or a gather buffer. `KvFar.at` alone cannot represent it. For exact dense
  attention every visible row must still contribute. Omitting cold rows is
  a separate approximation requiring quality evaluation.
- **Retire speculative work at the correct fence.** For dense sessions,
  [`settle` and `join_commit`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/dense/session.cpp#L1418-L1504)
  determine the accepted span and order recurrent updates. Qwen4 uses
  [`Verifier::stage_commit`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/decode/verify/commit.cpp#L203-L213) and
  [`commit`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/decode/verify/commit.cpp#L242-L278) with a
  [QSA tail and GDN replay graph](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/decode/verify/commit.cpp#L141-L162).
  Wait for [`settle_commit`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/models/qwen4exp/decode/verify/commit.cpp#L64-L80) before
  recycling affected buffers. Invalidate the affected logical bindings on
  [`kv_trim` or `restore_cells`](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/3e7e06e193f64ccbef1e3d0b8e95f8ddef50ba46/src/dense/session.cpp#L1180-L1309). Keep rejected attention
  evidence out of the next plan.

Before deployment compare resident, native streaming and adapted streaming
at each tail length, the first eviction, ring wrap, partial acceptance,
cancellation and restored-prefix reuse. Record selected IDs, logits, acceptance,
misses, host bytes transferred, peak VRAM, prompt time and decode latency
at the same occupied depths. No throughput or fit result follows from these
storage calculations alone.
