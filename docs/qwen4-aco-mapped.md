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
The [RTX 4080 comparison](../benchmarks/qwen4-35b-a3b/README.md) records the release launch
profiles, latest-chunk prefill speeds, and decode ranges through 1M.

The compact pool update retains the unchanged prefix after speculative
rollback and rebuilds the affected suffix. Set
`LLAMA_QWEN4_QSA_KPOOL_TAIL=0` to compare with a full layout rebuild.
The mapped profile also retrieved `ORCHID-47` from token position 891,199
in a 1,036,288-token [code-only recall fixture](qwen4-aco-benchmark.md#prompt-and-empty-slot-gate).

## CUDA regressions

```sh
cmake --build build-aco --parallel 16 --target \
  llama-server test-llama-archs test-qwen4-qsa-mapped-checkpoint test-cuda-fattn-paged-turbo4
build-aco/bin/test-cuda-fattn-paged-turbo4 --selected-tier-rows-graph
LLAMA_TEST_QSA_CUDA=1 LLAMA_TEST_QSA_MAPPED_RAW=1 LLAMA_TEST_QSA_MAPPED_CHECKPOINT=1 \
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
