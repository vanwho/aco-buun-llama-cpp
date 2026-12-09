# Qwen4-35B-A3B ACO benchmark on an RTX 4080

ACO 1.1.0 adds support for Qwen4-35B-A3B’s native sparse attention on CUDA. The benchmark compares native GPU KV, ACO with a 64K GPU hot ring, and CPU KV offload. It uses the two-shard IQ3_XXS trunk with IQ4_NL per-layer embeddings and the embedded GPU MTP head. [Model preparation](../../docs/qwen4-ista-iq4-ple.md)

## Support and behavior

- **Sparse selection.** Qwen4 scores visible four-token pools for each query in each sparse attention layer. The measured model selects up to 2,048 rows from complete pools and includes up to three rows from the incomplete tail. Selection covers the logical context, including history that has aged out of the hot ring. [Qwen4 selection](../../src/models/qwen4exp.cpp)
- **Hot and cold KV.** ACO writes Turbo4 K/V to the host archive and the GPU ring. As the ring wraps, its slots hold recent rows while older rows stay available in the archive. The mapped profile keeps pooled index keys on the GPU and raw keys in CUDA-mapped host RAM. Compatible Ampere-and-newer CUDA kernels read selected encoded rows directly from either tier. Other supported shapes or ordinary host backing use an encoded gather. [Mapped archive and attention](../../docs/qwen4-aco-mapped.md)
- **GPU MTP and rollback.** The draft head uses its own GPU Turbo4 K/V allocation. After speculative rollback, the index retains complete pools from the unchanged prefix and rebuilds the affected suffix. Qwen4 uses this path with the native GPU and CPU KV controls as well as ACO when the compact index is enabled. [Rollback implementation](../../src/llama-memory-hybrid-idx.cpp)
- **Supported configuration.** QSA paging requires Qwen4 with four-token pools, one CUDA device, one contiguous causal text sequence, Flash Attention, static Turbo4 target K/V, 256-token pages, explicit hot pages, and a microbatch of at most 128. The benchmark uses a microbatch of 64 for the direct selected-row kernel. [Admission checks](../../src/llama-context.cpp)

`-c 1049600` leaves 1,024 positions after the 1,048,576-token input for output and speculative work. The 65,536 GPU-hot rows are independent of that logical capacity. The 61,440-token checkpoint stays below the hot boundary throughout its 256-token decode trials.

## Measurement

The benchmark used an RTX 4080 with 16 GB of VRAM. The Ryzen 9 7950X3D exposed eight online CPU cores to the benchmark. Each server used six CPU threads for generation and batch work, one sequence, 13 CPU MoE layers, and CPU token embeddings. Models, prompts, and logs were on NVMe. The benchmark scopes used CPU weight 1000 and had swap disabled.

Each mode started in a fresh server with an empty slot and filled the session progressively. The three modes used identical frozen repository-token inputs through 131,072 tokens. ACO and CPU KV offload continued through the same checkpoints to 1,048,576 tokens. Each checkpoint ended with the same reasoning-off Prompt 1, “write a python function that merges two sorted lists into one sorted list, with docstring.” Generated replies were excluded from later inputs. The 61,440-token point plus all 256 output tokens fit within the 65,536-token hot ring.

Prefill measures the server’s prompt-processing time for the latest chunk at each checkpoint. The token count includes the four replayed rows on each append. Decode measures seven cached replays after two warmups. Each scored replay generates 256 new output tokens with greedy sampling, seed 42, and EOS ignored. The decode timer covers the 255 token steps after the first token. The ranges include all seven scored samples.

| Mode | Target state | Target K/V | Allocated context |
| --- | --- | --- | ---: |
| Native GPU KV | Target KV and sparse index on CUDA | Turbo4 | 132,096 |
| ACO | GPU hot ring and pooled index, CUDA-mapped host archive and raw index | Turbo4 | 1,049,600 |
| CPU KV offload | Target KV, sparse index, and recurrent state in system RAM | Q4_0 | 1,049,600 |

All three configurations used Turbo4 draft K/V on CUDA and MTP draft depth two. CPU KV offload kept the same hybrid model-weight placement and GPU draft head. The target cache type is part of the CPU profile. The CPU column comes from a single 1M-capacity run. It replaces the earlier 132,096-position CPU run at every shared checkpoint.

## Prefill and decode

### Latest-chunk prefill (tok/s)

| Occupied input tokens | Chunk tokens | Native GPU KV | ACO | CPU KV offload |
| ---: | ---: | ---: | ---: | ---: |
| 12,288 | 12,288 | 483.54 | 438.81 | 159.27 |
| 30,720 | 18,436 | 493.60 | 503.70 | 163.03 |
| 61,440 | 30,724 | 458.03 | 490.39 | 156.31 |
| 98,304 | 36,868 | 445.76 | 482.86 | 156.50 |
| 131,072 | 32,772 | 382.71 | 438.71 | 149.34 |
| 262,144 | 131,076 | — | 408.15 | 139.67 |
| 524,288 | 262,148 | — | 382.49 | 117.85 |
| 786,432 | 262,148 | — | 369.74 | 99.62 |
| 1,048,576 | 262,148 | — | 352.16 | 88.23 |

### Decode (tok/s, min / median / max)

| Occupied input tokens | Native GPU KV | ACO | CPU KV offload |
| ---: | ---: | ---: | ---: |
| 12,288 | 74.09 / **109.84** / 112.69 | 82.01 / **91.18** / 95.08 | 11.32 / **11.86** / 12.06 |
| 30,720 | 94.31 / **111.46** / 115.70 | 81.53 / **86.25** / 92.19 | 10.42 / **10.95** / 11.54 |
| 61,440 | 94.55 / **109.53** / 121.98 | 86.38 / **88.81** / 95.36 | 10.47 / **10.95** / 11.06 |
| 98,304 | 74.99 / **106.60** / 112.86 | 73.73 / **81.44** / 90.35 | 10.22 / **10.56** / 10.78 |
| 131,072 | 72.91 / **96.38** / 112.11 | 73.70 / **81.37** / 83.36 | 9.47 / **9.85** / 10.34 |
| 262,144 | — | 58.52 / **73.71** / 82.60 | 8.18 / **8.25** / 8.43 |
| 524,288 | — | 58.16 / **65.72** / 69.62 | 6.46 / **6.75** / 6.94 |
| 786,432 | — | 51.84 / **62.72** / 64.71 | 5.07 / **5.49** / 5.68 |
| 1,048,576 | — | 49.26 / **55.51** / 57.87 | 4.35 / **4.70** / 5.09 |

Dashes indicate unmeasured points.

At 131,072 tokens, ACO reached 2.94× the latest-chunk prefill speed and 8.26× the median decode speed of CPU KV offload.

### Peak memory

| Mode | Whole-device VRAM (MiB) | Benchmark cgroup RAM (GiB) |
| --- | ---: | ---: |
| Native GPU KV | 14,861 | 10.65 |
| ACO | 15,262 | 17.74 |
| CPU KV offload | 15,395 | 18.66 |

At 1,048,576 occupied input tokens, the final ACO chunk processed 262,148 tokens in 744.41 seconds. Decode took 4.41 / 4.59 / 5.18 seconds across the seven timed replies, and the GPU draft head accepted 1,115 of 1,328 proposals (83.96%). A separate request on the same live slot stopped at EOS after 532 tokens and produced a complete Python `merge_sorted` function with a docstring. The quality request is separate from the timed samples.

At the same 1M depth, CPU KV offload prefilled the final chunk in 2,971.11 seconds at 88.23 tok/s and decoded at 4.70 tok/s median (50.08 / 54.31 / 58.58 seconds min / median / max). GPU MTP accepted 1,089 of 1,384 proposals (78.68%) in the seven timed replies. ACO reached 11.82× the CPU KV median decode speed.

The 12,288-token native GPU control measured 44.12 tok/s median with eight threads and 108.87 tok/s with six, at the same scheduler weight and with idle polling off. Trials with identical output IDs and identical MTP counters showed the same gap. This is a result for this host and workload.

## Runtime provenance

Native GPU was rerun on release source `63c8597f3981` (`llama-server` SHA-256 prefix `e2310aac7c0e`, `libllama` `8c31e45b8c3a`). The ACO and CPU timings use the retained benchmark build (`llama-server` `b66b22ab9d82`, `libllama` `deb589a084b8`) with experimental persistent index metadata disabled. The release uses the per-batch index metadata path and enables rollback suffix reuse by default.

The release build passed the Qwen4 CPU sparse rollback check against a full layout rebuild, the CUDA selected-row Turbo4 graph checks for 1, 3, and 64 query rows, and the mapped QSA checkpoint checks with both raw-index placements. The release ACO smoke verified the mapped host archive, the 65,536-row hot ring, and CUDA Turbo4 draft K/V with 1,049,600 logical positions allocated. It processed the 12,288-token Prompt 1 fixture and generated 64 tokens, accepting 37 of 50 MTP proposals.

## Launch profiles

Run the commands from the repository root. Set `MODEL_DIR` to the directory containing both benchmark model shards and `TMPDIR` to an NVMe scratch directory. `BIN_DIR` can point at the release build or the retained benchmark runtime. Run one server at a time on the same GPU. The options below preserve the recorded ports, aliases, placements, and timing verbosity. [Build and validation commands](../../docs/qwen4-aco-benchmark.md#cuda-build-for-rtx-4080)

### Common arguments and environment

```bash
: "${MODEL_DIR:?Set MODEL_DIR to the directory containing both GGUF shards}"
: "${TMPDIR:?Set TMPDIR to an NVMe scratch directory}"
BIN_DIR=${BIN_DIR:-"$PWD/build-aco/bin"}
server="$BIN_DIR/llama-server"
export LD_LIBRARY_PATH="$BIN_DIR" TMPDIR
export LLAMA_QWEN4_COMPACT_INDEX=1 LLAMA_MTP_UBATCH=32

unset LLAMA_QWEN4_QSA_HOST_RAW LLAMA_QWEN4_QSA_LAZY_HOST
unset LLAMA_QWEN4_QSA_MAPPED_ARCHIVE LLAMA_QWEN4_QSA_MAPPED_RAW
unset LLAMA_QWEN4_QSA_DIRECT_TURBO4 LLAMA_QWEN4_QSA_COMPACT_METADATA
unset LLAMA_QWEN4_QSA_KPOOL_TAIL LLAMA_QSA_TRACE_COLD

common=(
  -m "$MODEL_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
  -ngl 999 --n-cpu-moe 13 --moe-cache off --no-repack --fit off
  -ot 'per_layer_token_embd=CPU,^token_embd\.weight$=CPU' --lazy-mode on
  -fa on -np 1 -b 1024 -ub 64 -t 6 -tb 6 --poll 0 --poll-batch 0
  --no-context-shift --ctx-checkpoints 0 --cache-ram 0 --no-warmup
  --override-kv qwen4exp.context_length=int:1049600 --yarn-orig-ctx 1048576
  --host 127.0.0.1
)
draft=(
  -ctkd turbo4 -ctvd turbo4 --spec-type draft-mtp
  --spec-draft-kv-device gpu --spec-draft-n-max 2
)
```

### Native GPU KV

```bash
"$server" "${common[@]}" --port 28702 --alias qwen4-release-native-p1 --metrics \
  -ctk turbo4 -ctv turbo4 "${draft[@]}" --jinja -lv 3 -c 132096 --kv-pager off
```

### ACO with a 64K GPU hot ring

```bash
LLAMA_QWEN4_QSA_HOST_RAW=1 LLAMA_QWEN4_QSA_LAZY_HOST=1 \
LLAMA_QWEN4_QSA_MAPPED_ARCHIVE=1 LLAMA_QWEN4_QSA_MAPPED_RAW=1 \
LLAMA_QWEN4_QSA_DIRECT_TURBO4=1 LLAMA_QWEN4_QSA_COMPACT_METADATA=0 \
"$server" "${common[@]}" --port 28692 --alias qwen4-p1-fresh-paired --metrics \
  -ctk turbo4 -ctv turbo4 "${draft[@]}" --jinja -lv 3 -c 1049600 \
  --kv-pager selective --kv-router qsa --kv-page-size 256 \
  --kv-hot-pages 256 --kv-gen-tail 12288
```

### CPU KV offload with GPU MTP

```bash
LLAMA_QWEN4_QSA_COMPACT_METADATA=0 \
"$server" "${common[@]}" --port 28704 --alias qwen4-p1-cpu-target-kv-1m --metrics \
  --no-kv-offload -ctk q4_0 -ctv q4_0 "${draft[@]}" --jinja -lv 3 \
  -c 1049600 --kv-pager off
```

`LLAMA_QWEN4_QSA_COMPACT_METADATA=0` records the setting for the retained benchmark binary. The release build uses per-batch index metadata by default. Check the effective KV, raw index and MTP placement with a separate `-lv 4` startup. Use `-lv 3` for the timed run.

## Replay the benchmark workload

Prepare frozen token IDs from a pinned repository corpus with Prompt 1 at each checkpoint. Render chat turns through `/apply-template` with `chat_template_kwargs.enable_thinking=false`, and tokenize the rendered prompt with `/tokenize` and `parse_special=true`. Preserve the exact IDs of each previous checkpoint when adding a repository chunk and repeating Prompt 1. Close the prior assistant turn with an empty reply. Each checkpoint in the published run is a literal prefix of the 1M fixture.

Send requests to `/completion` with the frozen IDs, `id_slot=0`, `temperature=0`, `seed=42`, `ignore_eos=true`, `stop=[]`, `stream=true`, and `return_tokens=true`.

1. Start with an empty slot. Fill to the first checkpoint with `cache_prompt=false` and `n_predict=1`. Record the server’s `prompt_n`, `prompt_ms`, and `prompt_per_second`.
2. At each later checkpoint, append once using the longer frozen prefix with `cache_prompt=true` and `n_predict=1`. The measured runs reused the previous depth minus four IDs and processed the remainder. Verify `cache_n + prompt_n` equals the new checkpoint depth.
3. At each occupied depth, replay the unchanged prompt with `cache_prompt=true` and `n_predict=256`. Discard two warmups and retain all seven scored replies. Each replay should reuse the depth minus four IDs and generate 256 fresh output IDs. Compute min, median, and max from the server’s `predicted_per_second`.
4. Check answer quality separately with `ignore_eos=false` and enough output reserve to reach EOS. The fixed 256-token timing limit can end inside the function.

The repository stores the aggregate results and fixture checksums. Replaying the literal IDs requires the saved token fixture. The [synthetic recall harness](../../docs/qwen4-aco-benchmark.md#prompt-and-empty-slot-gate) exercises placement and long-context recall with a separate workload.

<details>
<summary>Model and input checksums</summary>

The model files are the local IQ3_XXS and IQ4_NL hybrid described in the [model preparation guide](../../docs/qwen4-ista-iq4-ple.md).

| GGUF shard | SHA-256 |
| --- | --- |
| 1 of 2 | `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` |
| 2 of 2 | `7cac1c77e479dbdfd2d4dfc56ac7fea7832963ea06b588ef0e0e74bcf686c3fb` |

The repository corpus was pinned at `842729e8e7652a6b6c5706383f97be909d0369b2`. The input hashes cover the JSON array of integer token IDs with no spaces or trailing newline, independent of the fixture file’s metadata.

| Occupied input tokens | Token-array SHA-256 |
| ---: | --- |
| 12,288 | `91feb7ff7bfaaf3c8bba778aeb48ccb151a0ee8329c68f4d35e1689a4fa70642` |
| 30,720 | `0e5cc51a6628c000ad0e949427a3dfd78c7ab00bd7d0689a4ad2f9ccf4439a9a` |
| 61,440 | `d3fa83088050622ccf73e04da05fb4b481c03108269747f5f7def880ac65f4d4` |
| 98,304 | `cf24c5c415303a449cad42fbc0e4280b267352bfe6bf3bd4cb4581b50f4d0c69` |
| 131,072 | `e06cd968df200a405c0546e7981005299b937cffc45fa1dbde6bb35594cbed77` |
| 262,144 | `3addb6526afb6e434ccdf36cd9bbf1fba418e4181bb837779edc1db708d04ff4` |
| 524,288 | `afad701b179bd7392369da2d6a0bedab3eebe6ce965473ae1e1271842ca5d302` |
| 786,432 | `8aafd4d0d77e6daa6a24963a43690bace2141d37e48ecadfe815f06be363744b` |
| 1,048,576 | `5e0e6a2b6ffbe3a0931534f6a508bf8ba25206035dbee9d9ea9ca2a38357b04b` |

</details>
