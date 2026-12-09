# Qwen4-35B-A3B on an RTX 4080

ACO 1.1.0 uses Qwen4’s native sparse attention selections to read Turbo4 K/V from a 65,536-token GPU hot ring and CUDA-mapped system RAM. This comparison covers native GPU KV, ACO and CPU KV offload. It uses the same Qwen4-35B-A3B IQ3_XXS trunk with IQ4_NL per-layer embeddings and the embedded GPU MTP head. [Model preparation](qwen4-ista-iq4-ple.md) · [Mapped ACO and CUDA tests](qwen4-aco-mapped.md)

## Measurement

The RTX 4080 has 16 GiB-class VRAM. The Ryzen 9 7950X3D exposed eight online CPU cores to the benchmark. Each server used six CPU threads for generation and batch work, one sequence, 13 CPU MoE layers, and CPU token embeddings. Models, prompts, and logs were on NVMe. The benchmark scopes used CPU weight 1000 and had swap disabled.

Each mode started in a fresh server with an empty slot and filled the session progressively. The three modes used identical frozen repository-token inputs through 131,072 tokens. Each checkpoint ended with the same reasoning-off Prompt 1, “write a python function that merges two sorted lists into one sorted list, with docstring.” Generated replies were excluded from later inputs. The 61,440-token point plus all 256 output tokens fit within the 65,536-token hot ring.

Prefill measures the server’s prompt-processing time for the latest chunk at each checkpoint. The token count includes the four replayed rows on each append. Decode measures seven cached replays after two warmups. Each scored replay generates 256 new output tokens with greedy sampling, seed 42, and EOS ignored. The decode timer covers the 255 token steps after the first token. The ranges include all seven scored samples.

| Mode | Target state | Target K/V | Allocated context |
| --- | --- | --- | ---: |
| Native GPU KV | Target KV and sparse index on CUDA | Turbo4 | 132,096 |
| ACO | GPU hot ring and pooled index, CUDA-mapped host archive and raw index | Turbo4 | 1,049,600 |
| CPU KV offload | Target KV, sparse index, and recurrent state in system RAM | Q4_0 | 132,096 |

All three configurations used Turbo4 draft K/V on CUDA and MTP draft depth two. CPU KV offload kept the same hybrid model-weight placement and GPU draft head. The target cache type is part of the CPU profile.

## Prefill and decode

### Latest-chunk prefill (tok/s)

| Occupied input tokens | Chunk tokens | Native GPU KV | ACO | CPU KV offload |
| ---: | ---: | ---: | ---: | ---: |
| 12,288 | 12,288 | 483.54 | 438.81 | 254.86 |
| 30,720 | 18,436 | 493.60 | 503.70 | 261.62 |
| 61,440 | 30,724 | 458.03 | 490.39 | 252.07 |
| 98,304 | 36,868 | 445.76 | 482.86 | 245.50 |
| 131,072 | 32,772 | 382.71 | 438.71 | 231.32 |
| 262,144 | 131,076 | — | 408.15 | — |
| 524,288 | 262,148 | — | 382.49 | — |
| 786,432 | 262,148 | — | 369.74 | — |
| 1,048,576 | 262,148 | — | 352.16 | — |

### Decode (tok/s, min / median / max)

| Occupied input tokens | Native GPU KV | ACO | CPU KV offload |
| ---: | ---: | ---: | ---: |
| 12,288 | 74.09 / **109.84** / 112.69 | 82.01 / **91.18** / 95.08 | 30.43 / **31.22** / 32.60 |
| 30,720 | 94.31 / **111.46** / 115.70 | 81.53 / **86.25** / 92.19 | 26.82 / **29.05** / 29.95 |
| 61,440 | 94.55 / **109.53** / 121.98 | 86.38 / **88.81** / 95.36 | 24.34 / **26.49** / 27.43 |
| 98,304 | 74.99 / **106.60** / 112.86 | 73.73 / **81.44** / 90.35 | 20.41 / **22.77** / 24.53 |
| 131,072 | 72.91 / **96.38** / 112.11 | 73.70 / **81.37** / 83.36 | 18.22 / **20.87** / 21.04 |
| 262,144 | — | 58.52 / **73.71** / 82.60 | — |
| 524,288 | — | 58.16 / **65.72** / 69.62 | — |
| 786,432 | — | 51.84 / **62.72** / 64.71 | — |
| 1,048,576 | — | 49.26 / **55.51** / 57.87 | — |

Dashes indicate unmeasured points.

At 131,072 tokens, ACO reached 1.90× the latest-chunk prefill speed and 3.90× the median decode speed of CPU KV offload.

### Peak memory

| Mode | Whole-device VRAM (MiB) | Benchmark cgroup RAM (GiB) |
| --- | ---: | ---: |
| Native GPU KV | 14,861 | 10.65 |
| ACO | 15,262 | 17.74 |
| CPU KV offload | 12,861 | 15.40 |

At 1,048,576 occupied input tokens, the final ACO chunk processed 262,148 tokens in 744.41 seconds. Decode took 4.41 / 4.59 / 5.18 seconds across the seven timed replies, and the GPU draft head accepted 1,115 of 1,328 proposals (83.96%). A separate request on the same live slot stopped at EOS after 532 tokens and produced a complete Python `merge_sorted` function with a docstring. The quality request is separate from the timed samples.

The 12,288-token native GPU control measured 44.12 tok/s median with eight threads and 108.87 tok/s with six, at the same scheduler weight and with idle polling off. Trials with identical output IDs and identical MTP counters showed the same gap. This is a result for this host and workload.

## Runtime provenance

Native GPU was rerun on release source `63c8597f3981` (`llama-server` SHA-256 prefix `e2310aac7c0e`, `libllama` `8c31e45b8c3a`). The ACO and CPU timings use the retained benchmark build (`llama-server` `b66b22ab9d82`, `libllama` `deb589a084b8`) with experimental persistent index metadata disabled. The release uses the per-batch index metadata path and enables rollback suffix reuse by default.

The release build passed the Qwen4 CPU sparse rollback check against a full layout rebuild, the CUDA selected-row Turbo4 graph checks for 1, 3, and 64 query rows, and the mapped QSA checkpoint checks with both raw-index placements. The release ACO smoke verified the mapped host archive, the 65,536-row hot ring, and CUDA Turbo4 draft K/V with 1,049,600 logical positions allocated. It processed the 12,288-token Prompt 1 fixture and generated 64 tokens, accepting 37 of 50 MTP proposals.

## Launch profiles

Set `MODEL_DIR` to the directory containing both model shards. Run each profile in a separate server process. The common flags keep the model, draft settings, and decode scheduling consistent across modes.

```bash
server=build-aco/bin/llama-server
common=(
  -m "$MODEL_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
  -ngl 999 --n-cpu-moe 13 --moe-cache off --no-repack --fit off
  -ot 'per_layer_token_embd=CPU,^token_embd\.weight$=CPU' --lazy-mode on
  -fa on -np 1 -b 1024 -ub 64 -t 6 -tb 6 --poll 0 --poll-batch 0
  --no-context-shift --ctx-checkpoints 0 --cache-ram 0 --no-warmup
  --override-kv qwen4exp.context_length=int:1049600 --yarn-orig-ctx 1048576
  --host 127.0.0.1 --port 8080 --metrics --jinja
  -ctkd turbo4 -ctvd turbo4 --spec-type draft-mtp
  --spec-draft-kv-device gpu --spec-draft-n-max 2
)

export LLAMA_QWEN4_COMPACT_INDEX=1 LLAMA_MTP_UBATCH=32

# Native GPU KV
"$server" "${common[@]}" -c 132096 -ctk turbo4 -ctv turbo4 --kv-pager off

# ACO with a 64K GPU hot ring
LLAMA_QWEN4_QSA_HOST_RAW=1 LLAMA_QWEN4_QSA_LAZY_HOST=1 \
LLAMA_QWEN4_QSA_MAPPED_ARCHIVE=1 LLAMA_QWEN4_QSA_MAPPED_RAW=1 \
"$server" "${common[@]}" -c 1049600 -ctk turbo4 -ctv turbo4 \
  --kv-pager selective --kv-router qsa --kv-page-size 256 \
  --kv-hot-pages 256 --kv-gen-tail 12288

# CPU KV offload with GPU MTP
"$server" "${common[@]}" -c 132096 -ctk q4_0 -ctv q4_0 \
  --kv-pager off --no-kv-offload
```
