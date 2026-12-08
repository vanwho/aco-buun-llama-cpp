# Qwen4 ACO with CUDA-mapped host memory

The mapped profile keeps the 65,536-row Turbo4 hot ring and the global
pooled index on the RTX 4080. It lets CUDA copy selected cold Turbo4 rows
directly from the host archive and update raw F16 index keys in place. The
1M allocation pins 5,280 MiB for the archive and 2,560 MiB for the raw keys.
The startup log shows the actual buffer type for each allocation. When
mapped memory is unavailable, the profile uses ordinary host backing.

On Ampere and newer NVIDIA GPUs, a single causal sequence with 256-wide
Turbo4 K and V and eight query heads per KV head can use direct selected-row
attention. The indexer still ranks the full visible context. Each selected
row is read from the hot ring or the mapped archive during attention, with
no intermediate K/V gathers. Use `-ub 64` to cover both prefill and MTP
verification. Other shapes and ordinary host backing use the encoded
gather. Set `LLAMA_QWEN4_QSA_DIRECT_TURBO4=0` to reproduce the gather control
with mapped backing.

Build this checkout with the [SM89 instructions](qwen4-aco-benchmark.md).
Use the [IQ3_XXS trunk
with IQ4_NL embeddings](qwen4-ista-iq4-ple.md) for the measured placement.
The model has embedded GPU MTP. A draft microbatch limit of 32 reduces its
compute reserve while the target continues to prefill with a 64-token
microbatch. The compact pool update keeps the unchanged prefix after
speculative rollback and rebuilds only the affected suffix.

```sh
LLAMA_QWEN4_COMPACT_INDEX=1 LLAMA_QWEN4_QSA_HOST_RAW=1 LLAMA_QWEN4_QSA_LAZY_HOST=1 \
LLAMA_QWEN4_QSA_MAPPED_ARCHIVE=1 LLAMA_QWEN4_QSA_MAPPED_RAW=1 LLAMA_MTP_UBATCH=32 \
LLAMA_QWEN4_QSA_KPOOL_TAIL=1 \
build-aco/bin/llama-server \
  -m "$MODEL_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" \
  -ngl 999 --n-cpu-moe 11 --moe-cache off --no-repack --fit off \
  -ot 'per_layer_token_embd=CPU,^token_embd\.weight$=CPU' --lazy-mode on \
  -fa on -np 1 -b 1024 -ub 64 --no-context-shift --ctx-checkpoints 0 \
  --cache-ram 0 --no-warmup -c 1048576 --host 127.0.0.1 --port 8080 --metrics \
  -ctk turbo4 -ctv turbo4 -ctkd turbo4 -ctvd turbo4 \
  --spec-type draft-mtp --spec-draft-kv-device gpu --spec-draft-n-max 2 \
  --kv-pager selective --kv-router qsa --kv-page-size 256 \
  --kv-hot-pages 256 --kv-gen-tail 12288 --jinja
```

The fastest 69,632-token run used `--n-cpu-moe 10` and left 42 MiB free at
peak. The launch above uses 11 CPU expert layers to leave more room for
desktop GPU allocations.

## RTX 4080 results

These are individual measurements with the same 69,632-token prompt, 65,536
hot rows, 1,048,576 configured positions and Turbo4 for both caches. Every
run retrieved `ORCHID-47` from position 2,811 after hot-ring eviction. The
warm append measured 128 generated tokens after 20 new input tokens.

| Profile | GPU peak | Prefill | First decode | Warm decode |
|---|---:|---:|---:|---:|
| CPU staging and 11 CPU expert layers | 15,865 MiB | 134.02 tok/s | 2.35 tok/s | 11.38 tok/s |
| Mapped Turbo4 archive and 11 CPU expert layers | 15,827 MiB | 191.96 tok/s | 2.90 tok/s | 10.88 tok/s |
| Mapped archive and raw keys, 10 CPU expert layers, draft ubatch 32 | 15,951 MiB | 599.45 tok/s | 7.79 tok/s | 16.45 tok/s |

The mapped archive alone emitted the same greedy tokens as CPU staging in
both requests and eliminated 44.6 GB of logged packed cold staging. After
the hot ring filled, the last 4,096 prompt tokens ran at 113.29 tok/s with
CPU staging, 218.56 tok/s with the mapped archive, and 345.63 tok/s with the
full tuning. Disk cache warmth varied during startup and early prefill.
The final row combines the raw-index placement, an extra GPU expert layer
and the smaller draft buffer.

With the same 61,440-token all-hot prompt and 11 CPU expert layers, the
resident 64K profile processed 554.90 prompt tok/s and generated 16.45 warm
tok/s. The CPU-staged 1M ACO profile processed 219.57 prompt tok/s and
generated 18.78 warm tok/s with identical output tokens.

## Full-context recall and boundary

The mapped archive and raw-index profile processed all 1,036,288 input
tokens from an empty slot in 2,767.80 seconds at 374.41 tok/s. The request
asked for the code buried at position 891,199 and returned `ORCHID-47`.
The code-shape grammar supplied neither the label nor its digits. The
run used 11 CPU expert layers, 65,536 GPU-hot rows, Turbo4 caches and the
embedded GPU MTP head. Cold-row tracing was off for this timing trial.
Peak device use during the recall was 15,775 MiB with 218 MiB free.

Four follow-ups each reused over 1,036,000 cached tokens, processed 20
new input tokens and generated 256 tokens. They reported 2.31, 2.83, 3.16
and 3.10 tok/s. The last two followed a read of 3,712 MiB of CPU-backed
weights into the filesystem cache. MTP accepted 133–140 proposals per
follow-up. Peak sampled GPU use across the follow-ups was 15,797 MiB and
the server reported zero swap.

The final append reused 1,037,394 cached tokens, processed 11,181 new
tokens and admitted exactly 1,048,575 input tokens. One more input
token returned HTTP 400 with `exceed_context_size_error`.

An eight-second CPU profile during the second warm request attributed
24.45% of sampled on-CPU time to walking the ordered index layout during
speculative rollback.

The repeat with `LLAMA_QWEN4_QSA_KPOOL_TAIL=1` used the same 1,036,288 input
IDs and exact answer check. It returned `ORCHID-47` after 2,887.88 seconds
of prefill at 358.84 tok/s. Three warm requests each evaluated 20 new input
tokens and generated 256 tokens at 2.21, 7.11 and 4.36 tok/s. The last warm
request followed a read of 3,712 MiB of CPU-backed expert and input weights
into the filesystem cache. Disk reads during the warm requests varied.
The ordered-tree walk was absent from the eight-second profile taken during
the second warm request. Peak measured GPU use across this run was
15,820 MiB and the server reported zero swap.

The final append repeated the exact 1,048,575-token boundary and HTTP 400
overflow result. The 20 tok/s near-1M engineering target remains open.

The [retention fixture commands](qwen4-aco-benchmark.md#prompt-and-empty-slot-gate)
reproduce the exact code-only prompt used in this run.

## CUDA regressions

```sh
cmake --build build-aco --parallel 16 --target \
  llama-server test-llama-archs test-qwen4-qsa-mapped-checkpoint test-cuda-fattn-paged-turbo4
build-aco/bin/test-cuda-fattn-paged-turbo4 --selected-tier-rows-graph
LLAMA_TEST_QSA_CUDA=1 LLAMA_TEST_QSA_MAPPED_RAW=1 LLAMA_TEST_QSA_MAPPED_CHECKPOINT=1 \
  LLAMA_QWEN4_QSA_KPOOL_TAIL=1 \
  ctest --test-dir build-aco -R '^test-qwen4-qsa-cuda$' --output-on-failure
```

The direct-attention fixture compares 1, 3 and 64 query tokens against dense
attention over the same selected rows. It covers interleaved two-head KV,
mapped host reads, a 2,051-row selection, masked slots and CUDA graph replay
with updated row references.

The regression checks two selection budgets across hot-ring wrap and slot
reuse. The checkpoint coverage verifies byte-identical restored state and
resumed logits, including mapped raw keys. Full snapshots copy mapped
storage into pageable host memory. Setting
`LLAMA_QWEN4_QSA_KPOOL_VERIFY_TAIL=1` also compares each reused layout with
a full rebuild. An RTX 4080 run checked 369 updates with zero mismatches.
