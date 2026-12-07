# Qwen4 ACO benchmark harness

This harness records reproducible Qwen4-35B-A3B runs. It does not download the
roughly 34 GB of weights, start a server, or submit a million-token request
unless those actions are explicitly requested.

## Artifacts

The target shards and Q4_0 MTP sidecar are pinned to
`ggml-org/Qwen4-35B-A3B-GGUF` revision
`d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e`. Check an existing directory and
write a manifest with SHA256 hashes:

```sh
python3 scripts/qwen4_aco.py artifacts --model-dir /models/qwen4
```

Download is a separate, opt-in action. Check free disk space first; the three
Q4_K_M shards total about 32.90 GB decimal and the sidecar about 1.09 GB.

```sh
df -h /models
python3 scripts/qwen4_aco.py artifacts --model-dir /models/qwen4 --download
```

## Matched server profiles

All profiles use the same target weights, one sequence, CUDA target attention,
CPU MoE and disabled context shifting. The `-mtp` controls add the same MTP
sidecar and depth-two GPU draft KV used by ACO. The ACO profile also adds the
QSA selective pager. The latter requires the runtime integration;
on builds that do not yet accept `--kv-router qsa`, command printing works but
server startup is expected to reject the profile.

```sh
python3 scripts/qwen4_aco.py launch --profile native-64k --model-dir /models/qwen4
python3 scripts/qwen4_aco.py launch --profile native-64k-mtp --model-dir /models/qwen4
python3 scripts/qwen4_aco.py launch --profile resident-1m --model-dir /models/qwen4
python3 scripts/qwen4_aco.py launch --profile resident-1m-mtp --model-dir /models/qwen4
python3 scripts/qwen4_aco.py launch --profile aco-1m --model-dir /models/qwen4
```

Commands are printed for review. Add `--execute` to start one. Run only one
profile at a time on the shared 4080. `native-64k` is the 64K native baseline;
`resident-1m` is the long-context all-resident control; their `-mtp` variants
match draft settings. `aco-1m` is the planned
65,536-hot-row, 1,048,576-context profile. Record actual CLI, build revision,
loaded CUDA library versions, startup log and machine inventory beside each
run. Compare matched weights first, then compare the profiles with and without
MTP to report its separate latency and memory cost.

## Experimental compact resident index

Set `LLAMA_QWEN4_COMPACT_INDEX=1` to try compact F16 index storage with a
single-sequence, ratio-four Qwen4 context. The startup log reports its separate
pooled-key allocation. Each indexed layer retains one raw key per logical KV
row and stores one pooled key per complete four-row group. At 65,536 positions
this uses 16 MiB for raw keys and 4 MiB for representatives per indexed layer,
plus one scratch row. Tensor split requires the native layout.

Compact checkpoints store raw index keys and a layout marker. They restore into
the same compact mode, which rebuilds representatives from the restored raw
keys. Older checkpoints use the native packed layout.

## Prompt and empty-slot gate

Supply a deterministic JSON array of token IDs as `{"tokens": [...]}` or a
whitespace separated list. This avoids tokenizer/version drift and permits an
exact prompt count. The shipped long run uses 1,036,288 prompt IDs, leaving
12,288 positions in the 1,048,576 context for output/lookahead. Create the IDs
from the agreed deterministic long corpus with the exact model tokenizer and
save the prompt corpus identity and file hash with the run. Do not substitute
repeated filler IDs for the quality run.

The benchmark refuses a prompt length mismatch and checks `/slots` before
starting; any busy or nonempty slot aborts. It submits raw token IDs to
`/completion` with prompt caching disabled, greedy sampling, a fixed seed, and
records wall time, completion timings, post-run slots, and `/metrics` output.
It also saves the full response, token-ID file hash, before/after `nvidia-smi`
snapshots, and (when `--server-pid` is supplied) Linux process RSS, peak RSS,
locked memory and swap snapshots. `--startup-log` embeds the server log tail.
The response includes token counts and timing fields.
API key authentication can be supplied with `--api-key` or `LLAMA_API_KEY`.

```sh
python3 scripts/qwen4_aco.py benchmark \
  --url http://127.0.0.1:8080 \
  --tokens artifacts/qwen4-1m-prompt-token-ids.json \
  --profile aco-1m --max-tokens 1 \
  --output artifacts/qwen4-aco-1m.json
```

The first request is intentionally only one generated token. It establishes
real empty-slot prefill, exact occupancy and memory allocation; later append
and decode trials should use a separate harness run once incremental append
semantics and the QSA router are integrated. For the initial smoke, use a
small fixture and override `--expected-tokens`, `--context`, and
`--output-reserve`, for example `--expected-tokens 32 --context 64
--output-reserve 32 --max-tokens 1`. Keep the model server and fixture small
and synthetic for that check.

The response's timings do not expose all allocation owners by themselves.
Keep the server startup log and scrape GPU/host process memory externally for
the hardware run. Preserve allocator startup lines, pager admission and hot
row counts, MTP reservation, peak VRAM, host RSS/locked memory, transfer bytes
and wait time in the run directory. The JSON manifest from `artifacts` hashes
all four GGUF payloads. Do not treat command generation or a synthetic smoke
as evidence for the 1M functional/performance gate.
