# Experimental ISTA-DASLab Qwen4 profile with IQ4_NL PLE

This profile is a locally assembled hybrid for RAM-backed testing. It uses the
ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS two-shard trunk and replaces the
entire `per_layer_token_embd.weight` tensor in shard 2 with the byte-exact
IQ4_NL tensor from the pinned `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M release.
It is not a vendor-published ISTA-DASLab model, and its quality must not be
reported as the original ISTA checkpoint or the official Q4_K_M model.

## Provenance and checks

The official reference revision is
`d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e`; its local inventory records the
Q4_K_M shard 1 SHA256 as
`3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` and shard
2 as `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634`.
The repack tool verifies both files against `inventory.json` before it writes.

The local source identifies its owner/repository as
[`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF).
The local snapshot is pinned to revision
`44ffdcf79f095f919c39039aec829d7591813fe9`; its source checksum verification
is recorded in `/data/dev/qwen4-aco-models/runs/ista-sha256.log`. When executed,
the tool also records a SHA256 for the source trunk and output shard.

Before writing, `scripts/qwen4_ista_replace_ple.py` checks the source and
official trunk metadata for exact equality of all `qwen4exp.ple.*` fields and
`qwen4exp.embedding_length_per_layer_input`. This includes the PLE layer,
ngram, heads-per-ngram, convolution kernel, head offsets and vocabulary sizes.
The current headers contain no PLE hash-mode/hash-type metadata; the tool
requires the complete PLE metadata key set to agree and reports an empty hash
key list. It also checks the source and official tensor names, logical shapes,
split numbers, split counts, endianness and quantization types. The source
BF16 table is 40,960,917,504 bytes; the pinned IQ4_NL table is 11,520,258,048
bytes, both with shape `[128, 160003584]`.

The tool is validation-only by default. It requires `--execute` to create the
new 11.5 GB shard, refuses existing destinations/manifests, streams the
official tensor with GGUFReader/GGUFWriter, and checks the output tensor SHA256
against the official tensor before publishing. Use a fresh RAM-backed output
directory; do not point it at the existing proven directory.

```sh
python3 scripts/qwen4_ista_replace_ple.py \
  --source-first /data/dev/qwen4-aco-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --source-second /data/dev/qwen4-aco-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  --official-first /data/dev/qwen4-aco-models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --official-second /data/dev/qwen4-aco-models/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf \
  --output /dev/shm/qwen4-aco-ista-iq4-ple-rebuild/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
```

Run once without `--execute` to validate inputs. After scheduling the write,
create the fresh directory and place the original first shard there by symlink;
then repeat with `--execute`:

```sh
mkdir -p /dev/shm/qwen4-aco-ista-iq4-ple-rebuild
ln -s /data/dev/qwen4-aco-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  /dev/shm/qwen4-aco-ista-iq4-ple-rebuild/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
# Repeat the validation command with --execute appended.
```

## RAM-backed launch profile

The local validation used the refresh-candidate server binary
`/data/dev/qwen4-aco-upstream-refresh-cuda/bin/llama-server` from commit
`3565e4bd716e8323c8e6ccc05056d7169f057115`. The baseline CPU archive used its
CPU-staged path; mapped archive work was still under test. Treat the results
below as that historical profile check, not a stable-release comparison.

This was the launch command used for the proven shard at port 28584; point `-m`
to the new directory's shard 1 for a scheduled reproduction:

```sh
/data/dev/qwen4-aco-upstream-refresh-cuda/bin/llama-server \
  -m /dev/shm/qwen4-aco-ista-iq4-ple/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -ngl 999 --n-cpu-moe 11 --moe-cache off --no-repack --fit off \
  -ot 'per_layer_token_embd=CPU' -ot '^token_embd\.weight$=CPU' \
  --lazy-mode on -fa on -np 1 -b 1024 -ub 64 --no-context-shift \
  --ctx-checkpoints 0 --cache-ram 0 --no-warmup -c 1048576 \
  --host 127.0.0.1 --port 28584 --metrics \
  -ctk turbo4 -ctv turbo4 -ctkd turbo4 -ctvd turbo4 \
  --spec-type draft-mtp --spec-draft-kv-device gpu --spec-draft-n-max 2 \
  --kv-pager selective --kv-router qsa --kv-page-size 256 \
  --kv-hot-pages 256 --kv-gen-tail 12288 --jinja -lv 4
```

The 69,632-token cold retrieval run returned `ORCHID-47` and processed the
full prompt in 519.55 seconds (134.02 prompt tokens/s); it generated 18 output
tokens at 2.35 tokens/s. The trace recorded 7,251,817 selected cold rows. Peak
GPU use was 15,865 MiB, minimum free VRAM was 128 MiB, and swap use was zero.
A warm append reused 69,649 tokens, evaluated 20 new tokens, and generated 128
tokens at 11.38 tokens/s. This confirms the current experimental hybrid profile
can retrieve the test fact after cold eviction, but does not establish parity
with the full-precision PLE source or official Q4_K_M model.

These are historical CPU-staged baseline measurements from the GPU refresh
candidate build. A later mapped-archive/raw-index branch was reported at about
640 prefill tokens/s through 60K with ten CPU MoE layers and draft ubatch 32
(target ubatch 64). Keep that separate from the 519.55-second CPU-staged result
above; it is a different implementation and measurement run.
