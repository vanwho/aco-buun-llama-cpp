# Qwen4 ACO benchmark harness

This harness records reproducible Qwen4-35B-A3B runs. It does not download the
roughly 34 GB of weights, start a server, or submit a million-token request
unless those actions are explicitly requested.

The [RTX 4080 release comparison](../benchmarks/qwen4-35b-a3b/README.md) records the measured
progressive Prompt 1 curves and the three launch profiles.

## CUDA build for RTX 4080

```sh
cmake -S . -B build-aco -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-aco --target llama-server test-llama-archs \
  test-cuda-fattn-paged-turbo4 test-ggml-get-rows-encoded
```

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
CPU MoE and disabled context shifting. The benchmark profiles start without
startup warmup, recurrent prompt checkpoints or serialized prompt-cache reuse. The `-mtp` controls add the same MTP
sidecar and depth-two GPU draft KV used by ACO. `--kv-router qsa` selects the
Qwen4 layer-local router. The target uses a write-through Turbo4 host archive
and a rolling GPU hot ring. At 1M the archive stores 5,280 MiB of target KV and
the 65,536-row ring uses 330 MiB across ten QSA layers. The global GPU index
uses 2,560 MiB of raw keys and 640 MiB of compact pooled keys, before padding.
The draft cache has its own allocation.

```sh
python3 scripts/qwen4_aco.py launch --profile native-64k --model-dir /models/qwen4
python3 scripts/qwen4_aco.py launch --profile native-64k-mtp --model-dir /models/qwen4
python3 scripts/qwen4_aco.py launch --profile resident-1m --model-dir /models/qwen4
python3 scripts/qwen4_aco.py launch --profile resident-1m-mtp --model-dir /models/qwen4
python3 scripts/qwen4_aco.py launch --profile aco-smoke --model-dir /models/qwen4
python3 scripts/qwen4_aco.py launch --profile aco-smoke-mtp --model-dir /models/qwen4
python3 scripts/qwen4_aco.py launch --profile aco-1m-no-mtp --model-dir /models/qwen4
python3 scripts/qwen4_aco.py launch --profile aco-1m --model-dir /models/qwen4
```

Commands are printed for review. Add `--execute` to start one. Run only one
real-model profile at a time on the 4080. `native-64k` is the 64K native baseline.
`resident-1m` is a long-context control for a GPU with enough memory for the
resident KV and index. At the measured RTX 4080 weight placement, those
allocations plus the target CUDA weights alone exceed 16 GiB. The `-mtp`
variants match draft settings. The launcher defaults `LLAMA_QWEN4_COMPACT_INDEX=1`
for the resident controls and sidecar, and honors an explicit environment value. `aco-smoke` uses 1,024 hot rows and 8,192
logical positions. `aco-1m` and `aco-1m-no-mtp` use 65,536 hot rows and
1,048,576 logical positions. Sweep `--moe-cache` and `--ubatch` after the smoke.
The dynamic expert cache targets small batches. For a prefill control at roughly
the same expert budget as `--moe-cache 6144`, try `--n-cpu-moe 31 --moe-cache 2048`
and record the realized placement and minimum free VRAM. Record actual CLI, build revision,
loaded CUDA library versions, startup log and machine inventory beside each
run. Compare matched weights first, then compare the profiles with and without
MTP to report its separate latency and memory cost.

## Experimental compact resident index

Set `LLAMA_QWEN4_COMPACT_INDEX=1` to try compact F16 index storage with a
single-sequence, ratio-four Qwen4 context. QSA paging enables it automatically. The startup log reports the separate
pooled-key allocation. Each indexed layer retains one raw key per logical KV
row and stores one pooled key per complete four-row group. At 65,536 positions
this uses 16 MiB for raw keys and 4 MiB for representatives per indexed layer,
plus one scratch row. Tensor split requires the native layout.

Compact checkpoints store raw index keys and a layout marker. They restore into
the same compact mode, which rebuilds representatives from the restored raw
keys. Older checkpoints use the native packed layout.

With `LLAMA_QWEN4_QSA_HOST_RAW=1`, the paged target stores its raw index keys
in host RAM. This moved 2,560 MiB from CUDA to host at 1M positions on the
4080. The GPU still holds the 640 MiB pooled index and 330 MiB hot Turbo4 ring.
Completed and rebuilt pools send their averaged keys to CUDA for normalization
and RoPE. The draft retains its own GPU index and KV.

```sh
LLAMA_QWEN4_QSA_HOST_RAW=1 python3 scripts/qwen4_aco.py launch \
  --profile aco-1m --model-dir /models/qwen4 --n-cpu-moe 26 \
  --moe-cache 2048 --ubatch 64 --execute
```

This hardware control placed 14 target expert layers on CUDA. It generated
eight tokens with GPU MTP at 1M configured positions. The cold-row parity
regression also passed with host raw-key placement enabled. The draft model
and its KV use CUDA. On the recorded build, its hidden-state handoff during
long prefill fell back to a host copy.

On Linux, `LLAMA_QWEN4_QSA_LAZY_HOST=1` also lets the host archive and any
host raw-key pages acquire physical memory on first use. Full occupancy still
needs memory for all active rows. CUDA cold-row parity and host checkpoint
roundtrips passed with this option enabled.

The separate native CPU target control used the same target and sidecar with
`-ngl 0 -ngld 999 --no-kv-offload --spec-draft-kv-device gpu`. Its startup log
showed target KV on the CPU and Turbo4 draft KV on CUDA. A four-token
completion verified and rejected all three draft proposals.

## Prompt and empty-slot gate

Generate a reproducible synthetic smoke or 1M gate prompt through the loaded
model's native `/tokenize` endpoint:

```sh
python3 scripts/qwen4_aco.py generate-prompt --url http://127.0.0.1:8080 \
  --stage smoke --output artifacts/qwen4-smoke-token-ids.json
python3 scripts/qwen4_aco.py generate-prompt --url http://127.0.0.1:8080 \
  --stage gate --seed 42 --output artifacts/qwen4-1m-token-ids.json
```

`smoke` uses 4,096 IDs; `gate` uses 1,036,288. `synthetic` requires an
explicit `--expected-tokens N`. The generator creates its preamble, filler,
four decoy records, one known answer, and final question with native tokenized
segments, then composes an exact-count ID sequence. It saves matching metadata
in `.meta.json`, including seed, SHA256, fact ID, expected answer, distractors,
and answer/query token offsets. The primary fact is placed near 38% on the
smoke profile so it leaves the 1,024-row hot cache. The gate places it near 86%
of the input so recall exercises a buried item. These prompts are useful for
smoke and retention diagnostics, not quality claims on natural text.

For a concise full-context retention check, add `--code-only-query`. It
replaces only the final query with a native-tokenized cue ending in
`Recovery code: `, while trimming synthetic filler immediately before it to
preserve the exact prompt count and every original evidence/distractor offset.
The seed-17 reproducible gate variant used by the mapped QSA recall example is
generated with:

```sh
python3 scripts/qwen4_aco.py generate-prompt --url http://127.0.0.1:8080 \
  --stage gate --seed 17 --code-only-query \
  --output artifacts/qwen4-1m-code-only-token-ids.json
```

The cue does not contain the expected code. Apply the generic retrieval grammar
and pass the matching metadata to the benchmark; the warm append is optional
and records cache reuse/decode separately in the same artifact:

```sh
python3 scripts/qwen4_aco.py benchmark \
  --url http://127.0.0.1:8080 --tokens artifacts/qwen4-1m-code-only-token-ids.json \
  --prompt-metadata artifacts/qwen4-1m-code-only-token-ids.json.meta.json \
  --context 1048576 --output-reserve 12288 --max-tokens 48 \
  --grammar-file grammars/qwen4-retrieval-code.gbnf --require-answer \
  --warm-append "Additional note: continue the archive review." --warm-max-tokens 128 \
  --output artifacts/qwen4-1m-code-only-recall.json
```

The ordinary 69,632-token prompt produced different greedy continuations in an
A/A repeat on the same stable configuration, including one run that missed the
expected answer. Treat the previously reported successful single-run figures
as measurements of those runs; use the full-context code-only cue plus generic
grammar above when the goal is a concise, reproducible recall check. This
synthetic test is a retention diagnostic, not a natural-text quality claim.

For a real quality run, use natural corpus token IDs generated by the same
native `/tokenize` endpoint, with facts and distractors agreed before testing.
Store the corpus identity and resulting token file hash. The 1M gate uses
1,036,288 prompt IDs, leaving 12,288 positions in the 1,048,576 context for
output/lookahead.

The benchmark checks the configured slot size and prompt length before
starting. A busy or nonempty slot aborts. It submits raw token IDs to
`/completion` with prompt caching disabled, greedy sampling, a fixed seed, and
records wall time, completion timings, post-run slots, and `/metrics` output.
It requires the final server timings to report the full expected prefill with
zero cache reuse, and records the result as `full_prefill_proven`.
It also saves the full response, token-ID file hash, before/after `nvidia-smi`
snapshots, and (when `--server-pid` is supplied) Linux process RSS, peak RSS,
locked memory and swap snapshots. `--startup-log` embeds the server log tail.
The response includes token counts and timing fields.
API key authentication can be supplied with `--api-key` or `LLAMA_API_KEY`.

For streamed decode measurements, add `--stream-latency`. The harness reads
server sent events and records time to first generated token, token-event and
inter-event latencies, p50/p95 token latency, progress events, and server timing
events. TTFT is prompt-to-first-token; p50/p95 report gaps between token events
and exclude TTFT. When one SSE event contains multiple token IDs, those IDs
share its arrival timestamp and the artifact records that timing resolution.
Prompt progress does not count as the first generated token. Resource
sampling is separately opt-in with `--sample-resources --server-pid PID`; it
samples whole-device GPU memory/utilization and that server process's RSS,
high-water RSS, anonymous/file-backed/shared RSS, locked memory, and swap
once per second by default. Set
`--sampler-interval` to adjust the period. The resulting samples and observed
peaks are saved in the run artifact. The sampler is off by default; it adds
subprocess and `/proc` reads while the request runs.

```sh
python3 scripts/qwen4_aco.py benchmark \
  --url http://127.0.0.1:8080 --tokens artifacts/qwen4-decode-token-ids.json \
  --expected-tokens 1036288 --context 1048576 --output-reserve 12288 \
  --max-tokens 256 --stream-latency --sample-resources --server-pid 12345 \
  --output artifacts/qwen4-aco-stream.json
```

```sh
python3 scripts/qwen4_aco.py benchmark \
  --url http://127.0.0.1:8080 \
  --tokens artifacts/qwen4-1m-token-ids.json \
  --prompt-metadata artifacts/qwen4-1m-token-ids.json.meta.json \
  --profile aco-1m --max-tokens 1 \
  --output artifacts/qwen4-aco-1m.json
```

The first request is intentionally only one generated token. It establishes
real empty-slot prefill, exact occupancy and memory allocation. For a small
synthetic smoke, override `--expected-tokens`, `--context`, and
`--output-reserve`, for example `--expected-tokens 32 --context 64
--output-reserve 32 --max-tokens 1`.

The response's timings do not expose all allocation owners by themselves.
Keep the server startup log and scrape GPU/host process memory externally for
the hardware run. Preserve allocator startup lines, pager admission and hot
row counts, MTP reservation, peak VRAM, host RSS/locked memory, transfer bytes
and wait time in the run directory. For the diagnostic cold run, start the
server with `LLAMA_QSA_TRACE_COLD=1` and log verbosity 4. The launcher selects
that verbosity when tracing is enabled. Pass `--startup-log` and
`--require-cold` to the benchmark. The harness reads trace lines added during
that request and records selected host row reads, useful bytes, and packed
staging bytes. Run timing trials with tracing disabled.

To reproduce a warm append/decode measurement, pass `--warm-append TEXT` and
optionally `--warm-max-tokens N` (default 256). The follow-up text is tokenized
through the same server's native `/tokenize` endpoint before the initial
completion. The harness reserves space for the initial output cap, appended
text, and warm output together. It requires the initial response's exact token
IDs and a recognized, idle slot. The live slot's `n_prompt_tokens` determines
how many generated IDs were committed; it may differ by zero or one from the
returned count, allowing the final sampled token to remain uncommitted. If MTP
reports a committed count, it must agree with the live slot. The warm request
reuses that verified prefix with `cache_prompt=true` and streams a fixed
number of output tokens with EOS ignored.
It passes only when the server reports `cache_n` equal to the full measured
prefix, `prompt_n` equal to the appended token count, the same slot, and exact
warm response IDs. Warm response tokens, timings, inter-token latency, request
counts and post-append slot state are recorded under `warm_append` separately
from the cold request. The option requires positive initial output and cannot
be combined with `--append-boundary`; without it, benchmark defaults and request
behavior are unchanged.

```sh
python3 scripts/qwen4_aco.py benchmark \
  --url http://127.0.0.1:8080 --tokens artifacts/qwen4-68k-token-ids.json \
  --expected-tokens 69632 --context 1048576 --output-reserve 12288 \
  --max-tokens 18 --warm-append "Additional note: continue the archive review." \
  --warm-max-tokens 128 --output artifacts/qwen4-68k-warm.json
```

Run controls with the same prompt and sampling settings, then report their
matched timing delta:

```sh
python3 scripts/qwen4_aco.py compare \
  --control artifacts/resident-1m.json \
  --candidate artifacts/qwen4-aco-1m.json \
  --output artifacts/resident-vs-aco.json
```

This verifies token-ID hash, count, context, output limit and seed are equal
before calculating the measured wall-time difference and recording whether
each run proved cold offload.
Pass the generator's `.meta.json` via `--prompt-metadata` to record whether the
completion contains its expected fact answer. Use `--require-answer` on a
retention run with enough output tokens for the full expected answer.

For a concise retrieval response, `grammars/qwen4-retrieval-code.gbnf`
restricts output to an uppercase label followed by a hyphen and digits. It does
not include the expected value, so the model still has to retrieve the code
from the prompt. Attach it as an optional request constraint:

```sh
python3 scripts/qwen4_aco.py benchmark \
  --url http://127.0.0.1:8080 --tokens artifacts/qwen4-1m-token-ids.json \
  --prompt-metadata artifacts/qwen4-1m-token-ids.json.meta.json \
  --grammar-file grammars/qwen4-retrieval-code.gbnf \
  --max-tokens 48 --require-answer --stream-latency \
  --output artifacts/qwen4-aco-1m-recall.json
```

The benchmark sends the GBNF text in `/completion`, and records the resolved
file path and SHA256 of its contents. `compare` requires matching grammar
hashes as well as matching prompt, context, output limit and seed. Runs without
a grammar keep their original request payload and record a null grammar hash.
Apply the same grammar file to both members of a matched comparison.

To check append admission and overflow, use a small fixture first or a fresh
context-sized run. This mode requires `--max-tokens 0` and appends the same
valid token ID through the server's maximum splittable completion prompt
length, which is one position below the configured context. It then submits
one additional input token. `--require-boundary` requires the final admitted
prompt to reuse the prefix and process every appended token, followed by a
context-size response to the overflow.

```sh
python3 scripts/qwen4_aco.py benchmark --url http://127.0.0.1:8080 \
  --tokens artifacts/qwen4-smoke-token-ids.json --expected-tokens 4096 \
  --context 8192 --output-reserve 4096 --max-tokens 0 \
  --append-boundary --require-boundary --output artifacts/append-boundary.json
```

The JSON manifest from `artifacts` hashes
all four GGUF payloads. Do not treat command generation or a synthetic smoke
as evidence for the 1M functional/performance gate.

## RTX 4080 validation

The SM89 CUDA build passed the encoded-row and paged Turbo4 checks. The
following integration test generates a small Qwen4 model, crosses a 256-row
hot boundary at two selection budgets, compares against resident Turbo4, and
requires selected cold rows after eviction and slot reuse.

```sh
LLAMA_TEST_QSA_CUDA=1 ctest --test-dir build-aco \
  -R '^(test-qwen4-qsa-cuda|test-cuda-fattn-paged-turbo4|test-ggml-get-rows-encoded)$' \
  --output-on-failure
```

The pinned Q4_K_M model and Q4_0 sidecar produced these single-run results on
an RTX 4080 with build `77b226cc7`. The host raw-key smoke used build
`c1b52ae12`. The large profile used 65,536 hot rows, 1,048,576 configured
positions, a 6,144 MiB expert cache budget and a 64-token microbatch.

| Request | Actual prompt tokens | Output tokens | Prefill | Decode | Device peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empty slot and 1M allocation | 1 | 8 | 2.47 s | 0.62 tok/s | 15,553 MiB |
| Empty slot beyond the hot boundary | 69,632 | 12 | 513.85 s | 0.93 tok/s | 15,490 MiB |
| Warm append at the same frontier | 1 new, 69,643 reused | 24 | 0.51 s | 3.12 tok/s | — |

The 69,632-token run returned `ORCHID-47` from a fact near position 2,800
and accepted four draft proposals. The starter profile also returned the
expected fact with a 4,096-token prompt and a 1,024-row hot ring. Its trace
confirmed selected rows were gathered from host RAM.

### Full-context diagnostic

Build `c1b52ae12` processed all 1,036,288 input IDs from an empty slot in
14,530.66 seconds at 71.32 tok/s. The run used 65,536 GPU-hot rows, host raw
index keys, 26 CPU expert layers, a 2,048 MiB expert cache, and the external
GPU MTP sidecar. Host traces confirmed selected cold rows were read. The
server generated 24 tokens, accepted seven of 30 draft proposals, and
reported 0.15 tok/s decode. The response reached the token cap while
describing the authoritative record, before it returned the required code.

Device-wide peak use was 15,491 MiB with 502 MiB minimum free. Server peak
RSS was 18.63 GiB and peak swap was 2.32 GiB. This was a traced diagnostic
with host I/O pressure at the decode frontier. It establishes full prefill,
host-backed attention, and generation on the 4080. The expected-answer and
near-1M throughput targets remain open.

A follow-up on the same live slot reused 1,036,311 cached tokens, processed
20 new prompt tokens, then generated 256 tokens at 1.49 tok/s. The observed
median and p95 inter-token gaps were 0.58 s and 1.99 s. MTP accepted 121 of
268 proposals. The subsequent append reached 1,048,575 input tokens and
the server returned HTTP 400 with `exceed_context_size_error` for one
additional input token.

The [mapped CUDA profile](qwen4-aco-mapped.md) records a second full prefill
with the smaller IQ3_XXS trunk and IQ4_NL embedding table. That run returned
the expected code, measured four warm follow-ups and verified the same
context boundary.
