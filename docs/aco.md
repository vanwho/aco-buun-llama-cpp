# ACO — Attention-Aware Context Offloading

ACO lets a dense Qwen3.8-27B model use more context than its target KV cache
can hold in VRAM. It writes new keys and values on the GPU, retains completed
pages in system RAM, and brings relevant history back to VRAM when the
conversation changes. Attention and native multi-token prediction (MTP) stay
on the GPU. Applications send ordinary messages, files as text, and tool results.

[Build](#build) · [Launch a server](#launch) · [Send a request and check the route](#send-a-request-and-check-the-route) · [Option reference](#option-reference) · [Million-token benchmark article](https://github.com/vanwho/buun-llama-cpp/blob/4d3e2a0579f81a4b3718a429ac34049ca55d6424/.wiretail/execution/evidence/publication/aco-article.md)

## Measured performance

Context sizes here use 1K = 1,024 tokens. Occupancy counts tokens already in
the conversation when a benchmark starts.

With a **64K-token hot cache on a 16 GB RTX 4080**, Qwen3.8-27B UD-IQ4_XS
nearly matched all-GPU decode speed on Python generation around 64K occupied
tokens. ACO reached **79.69 tok/s**, all-GPU KV reached **80.70 tok/s**, and
ordinary CPU KV offload reached **17.68 tok/s**. Beyond the 65,536-token hot window, the same prompt reached **74.20 tok/s
with ACO versus 83.85 tok/s all-GPU at 78,848 tokens** with MTP on (88.5%
of all-GPU speed). With MTP off at 100,352 tokens, the pair measured
**37.53 versus 39.54 tok/s** (94.9%). At 256,001 occupied tokens the gap to CPU
KV grew across all three prompts.

| Task at 256,001 occupied tokens | ACO decode (tok/s) | CPU KV decode (tok/s) | Speedup |
|---|---:|---:|---:|
| Generate a Python sorted-list merge | 61.13 | 7.21 | 8.47× |
| Explain `mmap` versus `read` | 48.83 | 5.49 | 8.89× |
| Generate a Bash directory watcher | 55.35 | 6.50 | 8.51× |

These are best-of-three decode rates with reasoning off. Model weights ran on the GPU throughout.
The MTP-on configurations also kept Turbo4 draft KV on the GPU. GPU and ACO used
Turbo4 target KV, and ordinary CPU offload used Q4_0 target KV. The native
256K benchmarks also cover low, medium and xhigh reasoning. [Benchmark curves and data](https://github.com/vanwho/buun-llama-cpp/blob/4d3e2a0579f81a4b3718a429ac34049ca55d6424/.wiretail/execution/evidence/publication/aco-figures/GALLERY.md)

**One million tokens on the same GPU.** UD-IQ3_S weights and 4× YaRN supported
a 1,048,576-token context with the same 64K hot cache. After the conversation
reached **1,026,547 tokens**, peak decode rates were **53.80 tok/s** on Python,
**54.17 tok/s** on the explanation and **46.63 tok/s** on Bash. The corresponding
medians were 50.8, 54.1 and 46.6 tok/s. Each prompt had three measured replies
with reasoning off and up to three MTP draft tokens per step.
[1M results and per-checkpoint measurements](https://github.com/vanwho/buun-llama-cpp/blob/4d3e2a0579f81a4b3718a429ac34049ca55d6424/.wiretail/execution/evidence/iq3s-yarn1m-20261201/README.md)

## Architecture

```mermaid
flowchart LR
    Q[Incoming query] --> S[Rank historical pages]
    S --> H[Selected GPU working set]
    C[Sealed pages in system RAM] -->|promote selected pages| H
    H --> A[CUDA target attention]
    A --> G[Generate and verify tokens]
    M[Full-length GPU MTP draft KV] --> G
```

- **Write and evict.** Each logical page holds 256 token positions. Once a page
  is sealed, a bounded pinned ring transfers its KV to system RAM. After its
  backing and summary are current and outstanding GPU reads finish, the pager
  can reuse the physical GPU slot. The page retains its logical positions and
  contents in RAM.
- **Rank and promote.** At the query boundary, `probe-rerank` uses query probes
  and compact page summaries to shortlist history, then scores candidate keys.
  Selected cold pages return across all target attention layers. The server
  checks sequence, generation and content identity and publishes the mapping
  after the GPU copy completes. A model-backed recall turn moved eight pages
  (33 MiB) in **5.1 ms of measured transfer time**. [File recall and timings](https://github.com/vanwho/buun-llama-cpp/blob/4d3e2a0579f81a4b3718a429ac34049ca55d6424/.wiretail/execution/evidence/NATURAL_FILE_PROMOTION_20261104.md)
- **Generate.** The server freezes selected history through decode and MTP
  verification. For supported shapes CUDA uses contiguous dense Flash Attention,
  a packed selected-page view with Turbo4 Flash Attention, or direct paged
  Turbo4 attention. Selective attention uses the chosen pages, so its outputs
  can differ from dense attention over the entire history. The explicit
  `LLAMA_KV_ATTENTION_ROUTE=reference` override is for implementation diagnostics.
- **Keep the draft in step.** The native MTP cache has its own full-length GPU
  allocation. The target, draft carry, and recurrent state rewind together
  when a changed attention view requires replay. On a live coding request at
  163,744 occupied tokens, the server ranked a cold page first, copied it from
  RAM and used it in the target and draft graphs. The reply generated 1,370
  tokens at **68.41 tok/s**. [Recorded promotion and graph use](https://github.com/vanwho/buun-llama-cpp/blob/4d3e2a0579f81a4b3718a429ac34049ca55d6424/.wiretail/execution/evidence/ACO_ARTICLE_20261111.json)

## Automatic attention reuse

**Chats and tool calls.** The server locates source messages in a separate CPU
render of the chat template, checks that removing its markers reproduces the
original bytes, and feeds the original prompt to the model. Literal role
delimiters inside a file cannot impersonate a new turn. Consecutive tool
results retain the invoking assistant turn and the boundary where the next
assistant response begins. Clients should forward the conversation intact.
Changed file contents are new input even when the file name stays the same.

**Protecting instructions and recent work.** The initial system/developer
instructions and tool definitions remain in GPU attention. After reserving
space for the current query and output, ACO gives a short latest user goal and
recent contiguous resident conversation up to half of the admitted hot pages.
Older pages compete on attention score. The automatic rolling output window
uses one quarter of admitted hot capacity, capped at 16K tokens and reduced
when the instruction prefix needs space. Long replies recycle sealed output
pages. If the protected prefix and required writes cannot fit together, the
server reports a capacity error. In a ten-turn coding-agent check, all ten
file reports were correct through 83,656 occupied tokens and MTP accepted
218 of 224 drafted tokens. [Tool-conversation results](https://github.com/vanwho/buun-llama-cpp/blob/4d3e2a0579f81a4b3718a429ac34049ca55d6424/.wiretail/execution/evidence/ACO_ARTICLE_20261111.json)

**Ingesting new context.** When the entire request, its bounded output and
draft lookahead fit hot and the cached prefix is valid, prefill consumes the
full causal GPU view in one pass. For larger requests ACO tracks the selected
history and rolling query window. A bounded record on the host identifies
which page contents the graph used. Relocating identical history permits
reuse. A changed historical selection or content requires replay from the
query boundary. This check operates at the turn boundary.

With `probe-rerank`, a supported single-sequence Qwen35 hybrid request larger
than one configured batch can prepare history before the main prefill. The
server runs the leading recurrent blocks and first full-attention query
projection on isolated state. Four query probes rank candidate keys in that
layer. The server promotes the chosen page bundles, then runs the full target
prefill under the resulting map. The leading state is about 9.35 MiB for this
model and shares graph scratch. Short recall questions retain the all-layer
scoring path.

## Supported shape and limits

The validated configuration is **Qwen3.8-27B, one CUDA GPU, one causal
sequence, Turbo4 target K/V, and 256-token pages**. Its 16 full-attention
layers have four KV heads and a key/value width of 256. At 4.125 bits per
encoded value, one cross-layer target page uses 4.125 MiB. A 64K hot set
therefore uses about **1.03 GiB of target KV payload**. Full target KV backing
in host RAM is **4.125 GiB at 256K** or **16.5 GiB at 1M**, plus metadata and
runtime buffers. Target backing grows as pages seal.

GPU sizing also includes the model weights, graph and scratch buffers,
recurrent state, transfer staging, and optional full-context draft KV. The
1M IQ3_S configuration allocated about **1,056 MiB for the GPU draft KV** in
addition to the 64K target pool. Selective paging requires GPU target KV, a
single sequence, 256-token pages and compatible target-layer geometry.
Multi-GPU splits, CPU target KV and dynamic VBR conflict with this configuration.

## Build

Configure a CUDA Release build for the local GPU, then build the server.
[CUDA build prerequisites](build.md#cuda)

```bash
cmake -B build-aco -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-aco --target llama-server --parallel 16
```

## Launch

Choose one command and run it from the repository root. Replace the two paths
with your local GGUF and a private text file containing one API key per line.
Both examples use the GGUF's chat template and expose one slot on
`127.0.0.1:8080` under the model name `qwen38-aco`.

### Native 256K context on IQ4_XS

The target has room for 262,144 token positions. Up to 256 pages × 256
tokens = 65,536 positions can be resident on the GPU. The native MTP head
drafts up to two tokens per verification step.

```bash
MODEL=/path/to/Qwen3.8-27B-UD-IQ4_XS.gguf
API_KEY_FILE=/path/to/llama-api-keys

build-aco/bin/llama-server \
  -m "$MODEL" --alias qwen38-aco --host 127.0.0.1 --port 8080 --api-key-file "$API_KEY_FILE" \
  --device CUDA0 -ngl 999 --fit off -fa on -np 1 \
  -c 262144 -b 1024 -ub 256 -t 16 -tb 16 -ctk turbo4 -ctv turbo4 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-kv-device gpu \
  -ctkd turbo4 -ctvd turbo4 \
  --kv-pager selective --kv-router probe-rerank --kv-page-size 256 --kv-hot-pages 256 \
  --kv-pin-recent 0 --no-context-shift --ctx-checkpoints 0 --cache-ram 0 --no-cache-idle-slots
```

### Extended 1M context on IQ3_S

Use the smaller IQ3_S weights and 4× YaRN to serve 1,048,576 positions on the
same card. This profile retains the 64K hot target cache and allows three
draft tokens per step. The recorded run set the server's default reasoning
effort to `low` and explicitly turned reasoning off in every benchmark request.

```bash
MODEL=/path/to/Qwen3.8-27B-UD-IQ3_S.gguf
API_KEY_FILE=/path/to/llama-api-keys

build-aco/bin/llama-server \
  -m "$MODEL" --alias qwen38-aco --host 127.0.0.1 --port 8080 --api-key-file "$API_KEY_FILE" \
  --device CUDA0 -ngl 999 --fit off -fa on -np 1 \
  -c 1048576 --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 262144 \
  -b 1024 -ub 256 -ctk turbo4 -ctv turbo4 \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-kv-device gpu \
  -ctkd turbo4 -ctvd turbo4 \
  --kv-pager selective --kv-router probe-rerank --kv-page-size 256 --kv-hot-pages 256 \
  --kv-pin-recent 0 --kv-safety-headroom auto --reasoning-effort low --reasoning-preserve \
  --no-context-shift --ctx-checkpoints 0 --cache-ram 0 --no-cache-idle-slots
```

### Send a request and check the route

After the server reports that it is listening, run this in another terminal.
The client commands use `curl` and `jq`. Use the same key file as the server.
The request asks the million-token benchmark's second question with greedy
sampling and reasoning off.

```bash
API_KEY_FILE=/path/to/llama-api-keys
API_KEY=$(awk 'NF && !/^#/ {print; exit}' "$API_KEY_FILE")
BASE=http://127.0.0.1:8080

curl -fsS "$BASE/v1/chat/completions" \
  -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen38-aco",
    "messages": [{"role": "user", "content": "explain the difference between mmap and read for loading large files, one paragraph."}],
    "max_tokens": 400, "temperature": 0, "seed": 42,
    "reasoning_effort": "none",
    "chat_template_kwargs": {"enable_thinking": false}
  }' | jq '{reply: .choices[0].message.content, usage, timings}'
```

Omit both `reasoning_effort` and `chat_template_kwargs` to use the server and
template defaults. For a thinking request, set `"reasoning_effort": "medium"`
and remove the `enable_thinking` override. To grow the conversation, send the
previous messages and assistant replies in order, followed by each new turn.

The startup log shows what fit. In the 1M run the `pager preallocation plan`
reported `logical=4096 physical=256 rows=65536` and `mtp_rows=1048576`. The final
`KV pager startup` line reported `admission_accepted=1` and `refusal=none`.
The separate `MTP KV reservation committed` line confirmed 1,048,576 draft
rows on the GPU. The native profile requests 1,024 logical pages and 262,144
draft rows.

After a chat request, inspect the live slot using the same client terminal.
The `/slots` endpoint is enabled by default.

```bash
curl -fsS "$BASE/slots" -H "Authorization: Bearer $API_KEY" |
  jq '.[0].pager_metrics | {
    mode, admission_accepted, admission_refusal,
    context_tokens, page_tokens, page_capacity, accepted_target_tokens,
    route, mtp_backend, mtp_rows, selected_page_count, h2d_useful_bytes,
    prefill_route_counts, decode_route_counts, mtp_verify_route_counts
  }'
```

`context_tokens` is logical capacity. `accepted_target_tokens` is admitted
GPU capacity, equal to `page_capacity × page_tokens`. The live `route` names
the latest execution path, such as `selected dense` for a contiguous resident
prefix or `selected packed` / `selected direct` for suitable page layouts.
The route counters accumulate across requests. A short first chat can fit
entirely in VRAM and show zero host-to-device transfer bytes.

## Option reference

Run `build-aco/bin/llama-server --help` for the switches available in your
build, including their environment-variable names.

### Context, pager and draft

| Option | How to choose it |
|---|---|
| `-c N` | Total logical tokens for the one slot, including conversation and output. Default `0` takes context length from the model. The 1M command explicitly pairs its larger length with 4× YaRN and a native length of 262,144. |
| `--kv-pager MODE` | `off` (default) runs ordinary dense attention. `selective` bounds target KV on the GPU and attends to selected history. `observe` retains dense attention and collects telemetry. `exact` requires complete causal coverage and can reject a request when that coverage cannot be supplied. The measured profiles use `selective`. |
| `--kv-page-size N`, `--kv-hot-pages N\|auto` | Page size is in tokens. The supported runtime requires 256 (the default), even though the CLI parser accepts larger multiples of 256. Hot capacity is in **pages**. `128` caps the GPU target at 32,768 tokens, `256` at 65,536. The default `auto` lets admission size the pool. |
| `--kv-router NAME` | `probe-rerank` shortlists pages from summaries and reranks candidate keys using the query. Select this explicitly for the documented behavior. `legacy` is the default ranking path. |
| `-ctk turbo4 -ctv turbo4` | Select the required target key and value types. Use one GPU, GPU target KV, Flash Attention (`-fa on`) and one server slot (`-np 1`). The commands request all model layers on `CUDA0` and disable automatic layer fitting with `--fit off`. |
| `-b N`, `-ub N\|auto` | Maximum logical prompt batch and physical microbatch, both in tokens. Defaults are 2,048 and `auto` (starts at 512). Both profiles set 1,024/256. A larger microbatch can increase graph memory. The pager limits prefill microbatches to the admitted physical write capacity. |
| `--spec-type draft-mtp`, `--spec-draft-n-max N` | Enable the GGUF's native MTP head and set the maximum proposals per verification step. The default speculation type is `none`. The default maximum is 3. The native 256K comparison used 2 and the 1M run used 3. To run ACO alone, omit all five draft options from either command, or explicitly set `--spec-type none`. |
| `--spec-draft-kv-device gpu`, `-ctkd turbo4 -ctvd turbo4` | The default placement `auto` follows the target. Native MTP with a paged target requires GPU-resident Turbo4 draft K and V. Leave draft context length inherited. An explicit `--ctx-size-draft` that differs from the target is rejected. Reducing draft depth still leaves a full-context draft KV allocation. |

### Memory budgets and admission

| Option | Default and effect |
|---|---|
| `--kv-vram-budget SIZE` | `auto` uses the device and backend limits. An explicit size caps the **total GPU budget** used by admission, including model weights, graph and recurrent buffers, draft KV, other device use and headroom. The remaining bytes determine how many target pages can fit under the hot-page cap. |
| `--kv-safety-headroom SIZE` | Reserves GPU bytes inside that budget. `auto` uses the runtime reserve (normally 192 MiB). A higher value leaves more VRAM free and can reduce admitted pages. |
| `--kv-host-budget SIZE` | Caps pager host backing and transfer staging. `auto` uses available memory reported by the CPU backend. Allow for sealed pages and metadata as the conversation grows. The example's `--cache-ram 0` disables the server's separate prompt cache. ACO still writes sealed KV pages to RAM. |

Sizes accept `auto` or a positive number with a unit such as `256MiB` or
`15GiB`. Page counts and token counts take decimal integers. To try automatic
GPU sizing, replace `--kv-hot-pages 256` with `--kv-hot-pages auto` in
either command. Automatic sizing estimates packed-attention workspace in
advance. With a fixed cap the runtime measures route-specific buffers as
they are allocated, so the two settings can admit different capacities.

On `KV pager admission refused`, compare `non_target_charge_bytes`,
`requested_hot_bytes` and `usable_device_bytes`. If the hot pages exceed
the space left over, reduce the hot-page cap. If fixed charges already
exceed the budget, use lighter weights or disable MTP. A shorter logical
context also reduces full-length draft KV and routing metadata. A
`host_budget` error points to the host backing or staging allowance.

### Turn selection and diagnostics

| Option | Default and effect |
|---|---|
| `--kv-gen-tail TOKENS\|auto` | Reserves a rolling part of the hot set for new query and output. The runtime default uses about one quarter of admitted pages, up to 16,384 tokens, subject to prefix and transfer requirements. A positive token count is rounded up to whole pages. Long outputs can recycle this window. |
| `--kv-retrieval-pages N\|auto` | Budget for historical pages. `auto` uses what is left after the generation reserve. A positive explicit count must fit alongside the generation reserve, with room for required anchors. |
| `--kv-pin-recent TOKENS\|auto` | A fixed count adds a page-rounded recent-history requirement to admission. `auto` and the benchmark's `0` add no fixed requirement. The server still protects chat instructions and eligible recent turns. |
| `--kv-attention-tokens N` | Optional per-layer bound on selective-attention rows, rounded up to pages. Omit for an automatic bound derived from admitted pages. A positive explicit bound must fit the hot pool. |
| `--kv-retrieval turn\|cadence`, `--kv-router-refresh-tokens N` | The default is `turn`. Ordinary chat prepares a selection at the query boundary and holds it through generation. The experimental cadence setting and refresh interval (default 8 accepted tokens) do not switch on mid-reply retrieval in the normal server path. |
| `--kv-hotset-policy`, `--kv-router-top-k`, `--kv-router-explore`, `--kv-prefetch-depth` | Experimental settings reported in startup diagnostics. Defaults are `attention`, `8`, `2` and `2`. The measured probe-rerank path derives its page selection from turn geometry and query scores. Use the generation and retrieval budgets above to change how much history fits. |
| `--kv-telemetry-interval`, `--kv-telemetry-layer`, `--kv-telemetry-head-begin`, `--kv-telemetry-head-count` | Page-mass sampling controls. Defaults sample every 4 tokens, layer 0, starting at head 0, with 0 head count meaning all heads. `--kv-pager-debug` enables extra diagnostics. |
| `--kv-test-force-page N` | Internal test hook for requesting a particular logical page. Leave it unset when measuring automatic selection or recall. |

The launch commands turn off context shift, server context checkpoints and
idle-slot caching to match the long-context setup. Chat clients can still
reuse a matching prefix in the active slot and append new turns.

## Validation

The pager, residency, routing, attention and speculative-state regressions
live in `tests/`. `test-cuda-fattn-paged-turbo4` exercises the CUDA attention
route. For a live recall check, load a source fact, append unrelated content
until its page is cold, then ask for the fact without resending the source.
Record the answer and track the same logical page from host backing through
GPU transfer, mapping publication and target use. A residency snapshot alone
cannot identify which page served an answer.

For speed measurements, append mapped, non-overlapping repository chunks to
one conversation and record occupancy as it grows. Report fresh-token prefill
and decode separately. Identify the model quant, admitted hot pages, target
and draft KV types, batch sizes, MTP depth and reasoning mode alongside the rates.

## Extending model and backend support

The implementation separates three responsibilities.

- `llama_kv_pager` owns logical identity and residency.
  `llama-kv-residency-transaction` orders transfers and map publication.
  `llama_kv_cache` binds that map to target layer tensors.
- `llama-kv-router-job` produces page candidates. Model graphs own query
  capture, recurrent state and checkpoint semantics.
- `llama-kv-attention-execution` describes the logical attention view. The
  graph builds its physical view and the backend executes it. The direct CUDA
  kernel, encoded row copies and key scoring use Buun's Turbo4 representation.

For another dense architecture, establish layer geometry, cache ownership and
replay semantics before enabling it in `llama_context::validate_kv_pager_capability`.
Cover partial pages, graph reuse after a map change, and checkpoint/rollback
with speculation on and off. Hybrid models must also preserve recurrent state.

Qwen3.8-Flash-Next and Qwen3Next require their own integration. Flash-Next's
`qwen4exp` graph already has a sparse indexer, with auxiliary state owned by
`llama_memory_hybrid_idx`. That indexer can supply candidates to the existing
transfer and publication machinery once its sparse row gathers, absolute
positions and index state can follow the same published map.

This implementation and documentation were developed with AI assistance.
