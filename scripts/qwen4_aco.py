#!/usr/bin/env python3
"""Reproducible Qwen4 ACO artifact, launch, and empty-slot benchmark helper.

This script deliberately does not download artifacts or start a model unless
the corresponding explicit subcommand is requested.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


REPO = "ggml-org/Qwen4-35B-A3B-GGUF"
REVISION = "d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e"
ARTIFACTS = [
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
]
MTP_REPO = REPO
MTP_REVISION = REVISION
MTP_FILE = "mtp-Qwen4-35B-A3B-Q4_0.gguf"
PROMPT_TOKENS = 1_036_288
CONTEXT = 1_048_576
HOT_ROWS = 65_536


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_grammar_file(path: str | None) -> tuple[str | None, str | None, str | None]:
    """Return grammar text, resolved path and content hash, or empty identity."""
    if path is None:
        return None, None, None
    grammar_path = Path(path).expanduser().resolve()
    try:
        raw = grammar_path.read_bytes()
    except OSError as exc:
        raise SystemExit(f"cannot read grammar file {grammar_path}: {exc}") from exc
    if not raw.strip():
        raise SystemExit(f"grammar file is empty: {grammar_path}")
    try:
        grammar = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SystemExit(f"grammar file is not UTF-8: {grammar_path}") from exc
    return grammar, str(grammar_path), hashlib.sha256(raw).hexdigest()


def completion_payload(ids: list[int], max_tokens: int, seed: int,
                       grammar: str | None = None) -> dict:
    payload = {
        "prompt": ids, "n_predict": max_tokens, "temperature": 0,
        "seed": seed, "cache_prompt": False, "return_tokens": True,
    }
    if grammar is not None:
        payload["grammar"] = grammar
    return payload


def accepted_output_prefix(prompt_ids: list[int], response: dict, slots: list) -> tuple[int, list[int], dict]:
    """Resolve the committed response prefix against the slot's live token count."""
    if response.get("stop") is not True or response.get("truncated") is not False:
        raise ValueError("initial completion was not a complete, non-truncated response")
    token_ids = response.get("tokens")
    if not isinstance(token_ids, list) or not token_ids or any(not isinstance(t, int) for t in token_ids):
        raise ValueError("initial completion did not return exact integer response token IDs")
    if response.get("tokens_predicted") != len(token_ids):
        raise ValueError("initial completion token count does not match returned token IDs")
    slot_id = response.get("id_slot")
    if not isinstance(slot_id, int):
        raise ValueError("initial completion did not identify its live slot")
    matching = [slot for slot in slots if slot.get("id") == slot_id]
    if len(matching) != 1:
        raise ValueError(f"completion slot {slot_id} is not uniquely present in /slots")
    slot = matching[0]
    if slot.get("is_processing") is not False:
        raise ValueError(f"completion slot {slot_id} is still processing")
    cached_total = slot.get("n_prompt_tokens")
    if not isinstance(cached_total, int):
        raise ValueError(f"completion slot {slot_id} has no integer n_prompt_tokens")
    accepted_count = cached_total - len(prompt_ids)
    # The final sampled token may not have been committed to the KV cache.
    # No other response token may be silently dropped or inferred.
    if accepted_count not in (len(token_ids), len(token_ids) - 1):
        raise ValueError(
            f"slot contains {accepted_count} response tokens but completion returned {len(token_ids)} IDs; "
            "only the final uncommitted sampled token may be excluded"
        )
    counters = response.get("mtp_request_counters") or {}
    committed = counters.get("committed")
    if committed is not None and committed != accepted_count:
        raise ValueError(f"MTP committed count {committed} disagrees with live slot prefix {accepted_count}")
    return slot_id, token_ids[:accepted_count], slot


def run_warm_append(base: str, api_key: str | None, prompt_ids: list[int], append_text: str,
                    append_ids: list[int], max_tokens: int, seed: int,
                    initial_response: dict, initial_slots: list, context: int,
                    output_reserve: int) -> dict:
    result = {
        "enabled": True, "append_text": append_text, "append_token_ids": append_ids,
        "max_tokens": max_tokens,
    }
    try:
        slot_id, accepted_ids, slot_before = accepted_output_prefix(prompt_ids, initial_response, initial_slots)
        if slot_before.get("n_ctx") != context:
            raise ValueError(f"completion slot {slot_id} changed context size")
        reused_prefix = prompt_ids + accepted_ids
        combined_prompt = reused_prefix + append_ids
        if len(combined_prompt) + max_tokens > context:
            raise ValueError("warm append plus output exceeds configured context")
        if len(accepted_ids) + len(append_ids) + max_tokens > output_reserve:
            raise ValueError("initial output, warm append and warm output exceed the declared output reserve")

        payload = completion_payload(combined_prompt, max_tokens, seed)
        payload.update({"cache_prompt": True, "id_slot": slot_id, "ignore_eos": True})
        response, latency, elapsed = stream_completion(base + "/completion", payload, api_key)
        timings = response.get("timings") or {}
        actual_cache = timings.get("cache_n")
        actual_prompt = timings.get("prompt_n")
        after_slots = http_json(base + "/slots", api_key=api_key)
        warm_slot_matches = [slot for slot in after_slots if slot.get("id") == slot_id] if isinstance(after_slots, list) else []
        warm_tokens = response.get("tokens")
        exact_warm_tokens = (isinstance(warm_tokens, list) and len(warm_tokens) == max_tokens
                             and all(isinstance(t, int) for t in warm_tokens)
                             and response.get("tokens_predicted") == max_tokens)
        checks = {
            "same_slot": response.get("id_slot") == slot_id,
            "not_truncated": response.get("stop") is True and response.get("truncated") is False,
            "exact_warm_token_ids": exact_warm_tokens,
            "cache_reused_measured_prefix": actual_cache == len(reused_prefix),
            "prompt_evaluated_append_only": actual_prompt == len(append_ids),
            "slot_remains_live": len(warm_slot_matches) == 1
                and warm_slot_matches[0].get("is_processing") is False
                and warm_slot_matches[0].get("n_ctx") == context,
        }
        result.update({
            "slot_id": slot_id,
            "slot_before": slot_before,
            "accepted_initial_output_token_ids": accepted_ids,
            "accepted_initial_output_tokens": len(accepted_ids),
            "excluded_uncommitted_final_token": len(accepted_ids) < len(initial_response["tokens"]),
            "reused_prefix_tokens_expected": len(reused_prefix),
            "append_tokens_expected": len(append_ids),
            "combined_prompt_tokens": len(combined_prompt),
            "request_settings": {"n_predict": max_tokens, "temperature": 0, "seed": seed,
                                 "cache_prompt": True, "ignore_eos": True, "stream": True},
            "tokens": warm_tokens,
            "timings": timings,
            "response": response,
            "stream_latency": latency,
            "wall_seconds": elapsed,
            "server_cache_n": actual_cache,
            "server_prompt_n": actual_prompt,
            "slots_after": after_slots,
            "checks": checks,
            "passed": all(checks.values()),
        })
    except (ValueError, RuntimeError, HTTPError, URLError) as exc:
        result.update({"passed": False, "error": str(exc)})
    return result


def comparison_mismatches(control: dict, candidate: dict) -> tuple[list[str], dict]:
    fields = ["prompt_token_ids_sha256", "prompt_tokens_requested", "context_tokens",
              "output_reserve_tokens", "max_tokens", "seed", "grammar_sha256"]
    mismatches = {key: {"control": control.get(key), "candidate": candidate.get(key)}
                  for key in fields if control.get(key) != candidate.get(key)}
    return fields, mismatches


def model_files(directory: Path) -> list[Path]:
    return [directory / name for name in ARTIFACTS] + [directory / MTP_FILE]


def inventory(directory: Path) -> dict:
    result = {"target_repo": REPO, "target_revision": REVISION,
              "mtp_repo": MTP_REPO, "mtp_revision": MTP_REVISION,
              "files": []}
    for path in model_files(directory):
        item = {"name": path.name, "path": str(path), "present": path.is_file()}
        if path.is_file():
            item["bytes"] = path.stat().st_size
            item["sha256"] = sha256(path)
        result["files"].append(item)
    return result


def artifacts(args: argparse.Namespace) -> int:
    directory = Path(args.model_dir).expanduser().resolve()
    if args.download:
        # HF CLI downloads are explicit, pinned for the target, and constrained
        # to the four required payloads.
        directory.mkdir(parents=True, exist_ok=True)
        command = ["hf", "download", REPO, *ARTIFACTS, "--revision", REVISION,
                   "--local-dir", str(directory), "--max-workers", "1"]
        print("Running:", shlex.join(command), file=sys.stderr)
        subprocess.run(command, check=True)
        mtp_command = ["hf", "download", MTP_REPO, MTP_FILE, "--revision", MTP_REVISION,
                       "--local-dir", str(directory), "--max-workers", "1"]
        print("Running:", shlex.join(mtp_command), file=sys.stderr)
        subprocess.run(mtp_command, check=True)
    report = inventory(directory)
    print(json.dumps(report, indent=2))
    missing = [f["name"] for f in report["files"] if not f["present"]]
    return 1 if missing else 0


def launch_args(profile: str, model_dir: Path, binary: str, port: int,
                expert_cache: str = "4096", ubatch: int = 64, n_cpu_moe: int | None = None,
                draft_depth: int = 2) -> list[str]:
    model = str(model_dir / ARTIFACTS[0])
    placement = ["--cpu-moe"] if n_cpu_moe is None else ["--n-cpu-moe", str(n_cpu_moe)]
    common = [binary, "-m", model, "-ngl", "999", *placement, "--moe-cache", expert_cache,
              "--no-repack", "--fit", "off", "-fa", "on", "-np", "1", "-b", "1024", "-ub", str(ubatch),
              "--no-context-shift", "--ctx-checkpoints", "0", "--cache-ram", "0", "--no-warmup",
              "-c", str(CONTEXT), "--host", "127.0.0.1",
              "--port", str(port), "--alias", "qwen4-aco", "--metrics"]
    mtp = ["-md", str(model_dir / MTP_FILE), "-ctkd", "turbo4", "-ctvd", "turbo4",
           "--spec-type", "draft-mtp", "--spec-draft-kv-device", "gpu", "--spec-draft-n-max", str(draft_depth)]
    if profile.startswith("native-64k"):
        common[common.index("-c") + 1] = "65536"
        return common + ["-ctk", "turbo4", "-ctv", "turbo4", *(mtp if profile.endswith("-mtp") else [])]
    if profile.startswith("resident-1m"):
        result = common + ["-ctk", "turbo4", "-ctv", "turbo4"]
        return result + (mtp if profile.endswith("-mtp") else [])
    if profile in ("aco-smoke", "aco-smoke-mtp", "aco-1m", "aco-1m-no-mtp"):
        smoke = profile.startswith("aco-smoke")
        if smoke:
            common[common.index("-c") + 1] = "8192"
        draft = mtp if profile in ("aco-smoke-mtp", "aco-1m") else []
        return common + ["-ctk", "turbo4", "-ctv", "turbo4", *draft,
                         "--kv-pager", "selective", "--kv-router", "qsa",
                         "--kv-page-size", "256", "--kv-hot-pages", "4" if smoke else "256",
                         "--kv-gen-tail", "256" if smoke else "12288", "--jinja"]
    raise ValueError(profile)


def launch(args: argparse.Namespace) -> int:
    argv = launch_args(args.profile, Path(args.model_dir).expanduser().resolve(), args.server, args.port,
                       args.moe_cache, args.ubatch, args.n_cpu_moe, args.draft_depth)
    env = os.environ.copy()
    if args.verbosity is not None:
        argv.extend(["-lv", str(args.verbosity)])
    elif "LLAMA_QSA_TRACE_COLD" in env:
        argv.extend(["-lv", "4"])
    env.setdefault("LLAMA_QWEN4_COMPACT_INDEX", "1")
    settings = [f"{name}={shlex.quote(env[name])}" for name in (
        "LLAMA_QWEN4_COMPACT_INDEX", "LLAMA_QWEN4_QSA_HOST_RAW",
        "LLAMA_QWEN4_QSA_LAZY_HOST", "LLAMA_QSA_TRACE_COLD",
    ) if name in env]
    print(" ".join([*settings, shlex.join(argv)]), flush=True)
    if args.execute:
        os.execvpe(argv[0], argv, env)
    return 0


def read_token_ids(path: Path) -> list[int]:
    raw = path.read_text()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            obj = obj["tokens"]
        if not isinstance(obj, list):
            raise ValueError("JSON prompt must be an array or an object with a 'tokens' array")
        return [int(x) for x in obj]
    except json.JSONDecodeError:
        return [int(x) for x in raw.split()]


def http_json(url: str, payload: dict | None = None, api_key: str | None = None):
    headers = {"Accept": "application/json"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(url, data=data, headers=headers)
    with urlopen(req, timeout=3600) as response:
        return json.loads(response.read())


def gpu_snapshot():
    try:
        raw = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True,
        ).stdout.strip()
        rows = []
        for row in csv.reader(raw.splitlines(), skipinitialspace=True):
            if len(row) == 6:
                try:
                    rows.append({"name": row[0], "driver_version": row[1],
                                 "memory_total_mib": int(row[2]), "memory_used_mib": int(row[3]),
                                 "memory_free_mib": int(row[4]), "utilization_gpu_percent": int(row[5])})
                except ValueError:
                    continue
        return rows
    except (OSError, subprocess.CalledProcessError):
        return None


PROCESS_MEMORY_KEYS = ("VmRSS", "VmHWM", "VmLck", "VmSwap", "RssAnon", "RssFile", "RssShmem")


def process_snapshot(pid: int | None):
    if pid is None:
        return None
    proc = Path(f"/proc/{pid}")
    try:
        status = (proc / "status").read_text(errors="replace")
    except OSError:
        return {"pid": pid, "available": False}
    values = {}
    for line in status.splitlines():
        key, sep, value = line.partition(":")
        if sep and key in PROCESS_MEMORY_KEYS:
            values[key] = value.strip()
    try:
        io = (proc / "io").read_text()
    except OSError:
        io = ""
    for line in io.splitlines():
        key, sep, value = line.partition(":")
        if sep and key in ("read_bytes", "write_bytes"):
            values[key] = int(value)
    return {"pid": pid, "available": True, **values}


def numeric_kib(value) -> int | None:
    match = re.search(r"(\d+)\s*kB", str(value or ""), re.IGNORECASE)
    return int(match.group(1)) if match else None


class ResourceSampler:
    """Optional low-rate sampler for device use and one server process RSS."""

    def __init__(self, pid: int, interval: float):
        self.pid = pid
        self.interval = interval
        self.samples = []
        self.started = None
        self.stop_event = threading.Event()
        self.thread = None

    def _run(self):
        while not self.stop_event.is_set():
            now = time.monotonic()
            self.samples.append({
                "elapsed_seconds": now - self.started,
                "gpu": gpu_snapshot(),
                "server_process": process_snapshot(self.pid),
            })
            self.stop_event.wait(self.interval)

    def start(self):
        self.started = time.monotonic()
        self.thread = threading.Thread(target=self._run, name="qwen4-resource-sampler", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=max(2.0, self.interval * 2))

    def report(self) -> dict:
        gpu_peak = {}
        process_peak = {}
        for sample in self.samples:
            for index, gpu in enumerate(sample.get("gpu") or []):
                peak = gpu_peak.setdefault(index, {"name": gpu["name"], "memory_used_mib_peak": 0,
                                                    "memory_free_mib_min": None, "utilization_gpu_percent_peak": 0})
                peak["memory_used_mib_peak"] = max(peak["memory_used_mib_peak"], gpu["memory_used_mib"])
                free = gpu["memory_free_mib"]
                peak["memory_free_mib_min"] = free if peak["memory_free_mib_min"] is None else min(peak["memory_free_mib_min"], free)
                peak["utilization_gpu_percent_peak"] = max(peak["utilization_gpu_percent_peak"], gpu["utilization_gpu_percent"])
            proc = sample.get("server_process") or {}
            if proc.get("available"):
                for key in PROCESS_MEMORY_KEYS:
                    value_kib = numeric_kib(proc.get(key))
                    if value_kib is not None:
                        process_peak[key + "_peak_kib"] = max(process_peak.get(key + "_peak_kib", 0), value_kib)
        return {"enabled": True, "sample_interval_seconds": self.interval,
                "sample_count": len(self.samples), "gpu_peak": gpu_peak,
                "server_process_peak": {"pid": self.pid, **process_peak},
                "samples": self.samples}


def stream_completion(url: str, payload: dict, api_key: str | None) -> tuple[dict, dict, float]:
    request_payload = dict(payload)
    request_payload.update({"stream": True, "return_progress": True, "timings_per_token": True})
    headers = {"Accept": "text/event-stream", "Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, data=json.dumps(request_payload).encode(), headers=headers)
    started = time.monotonic()
    content_parts = []
    token_ids = []
    token_times = []
    event_intervals = []
    progress_events = []
    event_times = []
    server_timings = []
    final_fields = {}
    last_event_at = None
    first_token_at = None
    data_lines = []

    def consume(data: str):
        nonlocal last_event_at, first_token_at
        if not data or data == "[DONE]":
            return data == "[DONE]"
        try:
            item = json.loads(data)
        except json.JSONDecodeError:
            return False
        if not isinstance(item, dict):
            return False
        if item.get("error"):
            raise RuntimeError(f"completion stream failed: {item['error']}")
        piece = item.get("content")
        progress = item.get("prompt_progress")
        if progress is not None:
            progress_events.append(progress)
            if not piece and not item.get("stop"):
                return False
        now = time.monotonic()
        event_times.append(now - started)
        if last_event_at is not None:
            event_intervals.append(now - last_event_at)
        last_event_at = now
        ids = item.get("tokens")
        if item.get("stop") is True:
            # The final non-OAI completion event contains the full result,
            # unlike preceding incremental events. Prefer it for answer data
            # without counting its tokens a second time in latency metrics.
            if isinstance(piece, str) and piece:
                content_parts[:] = [piece]
            if isinstance(ids, list) and ids:
                token_ids[:] = ids
            if item.get("timings"):
                server_timings.append(item["timings"])
            for name in ("id_slot", "stop", "stop_type", "tokens_evaluated", "tokens_cached",
                         "tokens_predicted", "truncated", "mtp_request_counters"):
                if name in item:
                    final_fields[name] = item[name]
            return False
        if isinstance(piece, str) and piece:
            content_parts.append(piece)
        if isinstance(ids, list):
            token_ids.extend(ids)
            token_count = len(ids) if ids else (1 if piece else 0)
        else:
            token_count = 1 if piece else 0
        if token_count:
            if first_token_at is None:
                first_token_at = now
            token_times.extend([now - started] * token_count)
        if item.get("timings"):
            server_timings.append(item["timings"])
        return False

    with urlopen(request, timeout=3600) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                if consume("\n".join(data_lines)):
                    break
                data_lines.clear()
                continue
            if line.startswith(":"):
                continue  # SSE ping/comment
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        if data_lines:
            consume("\n".join(data_lines))
    ended = time.monotonic()
    token_latency = []
    for previous_at, token_at in zip(token_times, token_times[1:]):
        token_latency.append(token_at - previous_at)
    stats = {
        "enabled": True, "time_to_first_token_seconds": first_token_at - started if first_token_at is not None else None,
        "stream_wall_seconds": ended - started, "token_count": len(token_times),
        "token_ids_received": len(token_ids), "event_count": len(event_times),
        "prompt_progress_events": progress_events,
        "inter_event_latency_seconds": event_intervals,
        "per_token_latency_seconds": token_latency,
        "per_token_latency_p50_seconds": percentile(token_latency, 0.50),
        "per_token_latency_p95_seconds": percentile(token_latency, 0.95),
        "server_timings_events": server_timings,
        "token_event_elapsed_seconds": token_times,
        "latency_resolution": "SSE event arrival; multiple token IDs in one event share a timestamp",
    }
    result = {"content": "".join(content_parts), "tokens": token_ids,
              "tokens_predicted": len(token_times), "streamed": True, **final_fields}
    if server_timings:
        result["timings"] = server_timings[-1]
    return result, stats, ended - started


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int((len(ordered) - 1) * quantile + 0.5)))]


def tokenize_text(base: str, content: str, api_key: str | None, add_special: bool = False) -> list[int]:
    result = http_json(base.rstrip("/") + "/tokenize", {
        "content": content, "add_special": add_special, "parse_special": True,
    }, api_key=api_key)
    return [int(token) for token in result["tokens"]]


def recursive_values(value, wanted: set[str]):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in wanted:
                yield key, child
            yield from recursive_values(child, wanted)
    elif isinstance(value, list):
        for child in value:
            yield from recursive_values(child, wanted)


def read_cold_trace(path: Path, offset: int) -> dict:
    pattern = re.compile(rb"QSA host gather: cold_selected_rows=(\d+) cold_read_bytes=(\d+) cold_packed_bytes=(\d+)")
    rows = read_bytes = packed_bytes = 0
    with path.open("rb") as log:
        log.seek(offset)
        for line in log:
            match = pattern.search(line)
            if match:
                rows += int(match[1])
                read_bytes += int(match[2])
                packed_bytes += int(match[3])
    return {"cold_selected_rows": rows, "cold_read_bytes": read_bytes, "cold_packed_bytes": packed_bytes}


def extract_offload_evidence(slots: list, trace: dict | None = None) -> dict:
    keys = {"mode", "route", "cold_bundle_count", "exact_cold_pages",
            "h2d_useful_bytes", "exact_h2d_useful_bytes", "exact_h2d_aligned_bytes",
            "cold_read_bytes", "promotion_pages"}
    observed = {}
    for key, value in recursive_values(slots, keys):
        observed[key] = value
    def positive(*names):
        for name in names:
            try:
                if float(observed.get(name, 0) or 0) > 0:
                    return True
            except (TypeError, ValueError):
                pass
        return False
    if trace and trace["cold_selected_rows"] > 0:
        observed.update(trace)
    cold = positive("cold_bundle_count", "exact_cold_pages", "cold_selected_rows")
    moved = positive("h2d_useful_bytes", "exact_h2d_useful_bytes", "exact_h2d_aligned_bytes", "cold_read_bytes", "promotion_pages")
    return {"markers": observed, "cold_work_observed": cold,
            "host_to_device_or_promotion_observed": moved,
            "cold_offload_proven": cold and moved}


def build_prompt(tokenize, expected: int, seed: int, fact_fraction: float = 0.86) -> tuple[list[int], dict]:
    """Compose exact token IDs from native-tokenized sections and filler blocks."""
    preamble = tokenize("Long-term archive for the Meridian field study. Preserve exact identifiers.\n", True)
    filler = tokenize(
        " Routine log entry: measurements were checked, the instrument was reset, "
        "and the next observation was filed with its date and location.\n"
    )
    if not filler:
        raise ValueError("native tokenizer returned no filler IDs")
    fact_id = "CASE-7F3"
    fact_value = "ORCHID-47"
    distractors = ["ORCHID-74", "ORCHID-91", "ORCHID-14", "ORCHID-63"]
    anchors = []
    for i, value in enumerate(distractors):
        anchors.append({"kind": "distractor", "text":
            f"Unrelated decoy record {i + 1}: case CASE-{i + 1:02d} listed code {value}.\n"})
    anchors.append({"kind": "fact", "text":
        f"Verified archive entry: {fact_id} has recovery code {fact_value}. This verified entry overrides decoys.\n"})
    query = tokenize(f"Question: what recovery code belongs to {fact_id}? Reply with the code only.\n")
    fractions, anchors = zip(*sorted(zip((0.08, 0.24, 0.43, 0.66, fact_fraction), anchors), key=lambda pair: pair[0]))
    anchor_tokens = [tokenize(item["text"]) for item in anchors]
    content_budget = expected - len(preamble) - len(query) - sum(map(len, anchor_tokens))
    if content_budget < 0:
        raise ValueError(f"expected count {expected} is too small for facts and query")
    desired = [int(content_budget * x) for x in fractions]
    pieces: list[int] = list(preamble)
    cursor = 0
    positions = []
    # Deterministic offset jitter prevents anchor placement from always aligning
    # to the same repeated filler block. It does not alter prompt token count.
    jitter = seed % max(1, len(filler))
    for i, token_ids in enumerate(anchor_tokens):
        target = max(cursor, desired[i] + jitter)
        target = min(content_budget, target)
        gap = target - cursor
        pieces.extend(filler * (gap // len(filler)))
        pieces.extend(filler[:gap % len(filler)])
        cursor = target
        start = len(pieces)
        pieces.extend(token_ids)
        positions.append({"kind": anchors[i]["kind"], "token_start": start,
                          "token_end": start + len(token_ids)})
    trailing = content_budget - cursor
    if trailing < 0:
        raise ValueError("anchor placement exceeded filler budget")
    pieces.extend(filler * (trailing // len(filler)))
    pieces.extend(filler[:trailing % len(filler)])
    query_start = len(pieces)
    pieces.extend(query)
    if len(pieces) != expected:
        raise AssertionError(f"internal exact-count error: {len(pieces)} != {expected}")
    fact_index = next(i for i, item in enumerate(anchors) if item["kind"] == "fact")
    positions[fact_index]["expected_value"] = fact_value
    positions[fact_index]["record_id"] = fact_id
    return pieces, {
        "fact_id": fact_id, "expected_answer": fact_value,
        "distractor_values": distractors, "anchor_positions": positions,
        "query_token_start": query_start, "filler_token_ids": len(filler),
        "preamble_token_ids": len(preamble), "query_token_ids": len(query),
    }


CODE_ONLY_QUERY = (
    "Question: What recovery code belongs to record CASE-7F3 in the verified "
    "archive entry? Return only the code, with no explanation.\nRecovery code: "
)


def replace_with_code_only_query(ids: list[int], facts: dict, query_ids: list[int]) -> tuple[list[int], dict]:
    """Replace the trailing query while retaining exact count and anchor offsets."""
    if not query_ids:
        raise ValueError("native tokenizer returned no code-only query IDs")
    start = int(facts["query_token_start"])
    old_count = int(facts["query_token_ids"])
    if start + old_count != len(ids):
        raise ValueError("source query metadata does not match the prompt suffix")
    anchor_end = max(int(anchor["token_end"]) for anchor in facts["anchor_positions"])
    delta = len(query_ids) - old_count
    updated = dict(facts)
    if delta >= 0:
        new_start = start - delta
        if new_start <= anchor_end:
            raise ValueError("code-only query would overlap a buried fact or distractor")
        result = ids[:new_start] + list(query_ids)
    else:
        needed = -delta
        if start - needed <= anchor_end:
            raise ValueError("not enough safe filler to expand the prompt before its query")
        fill_start = max(anchor_end, start - 32)
        fill = ids[fill_start:start]
        if not fill:
            raise ValueError("no safe filler available to preserve the exact prompt count")
        new_start = start + needed
        result = ids[:start] + (fill * ((needed + len(fill) - 1) // len(fill)))[:needed] + list(query_ids)
    if len(result) != len(ids):
        raise AssertionError(f"query replacement changed token count: {len(result)} != {len(ids)}")
    if result[:anchor_end] != ids[:anchor_end]:
        raise AssertionError("query replacement changed buried evidence or distractors")
    updated.update({"query_token_start": new_start, "query_token_ids": len(query_ids),
                    "completion_contract": "single uppercase-hyphenated code only"})
    return result, updated


def generate_prompt(args: argparse.Namespace) -> int:
    expected = args.expected_tokens
    if expected is None:
        expected = 4096 if args.stage == "smoke" else PROMPT_TOKENS
    if args.stage == "synthetic" and args.expected_tokens is None:
        raise SystemExit("--stage synthetic requires --expected-tokens")
    base = args.url.rstrip("/")
    api_key = args.api_key or os.environ.get("LLAMA_API_KEY")
    fact_fraction = args.fact_fraction if args.fact_fraction is not None else (0.38 if args.stage == "smoke" else 0.86)
    if not 0 < fact_fraction < 1:
        raise SystemExit("--fact-fraction must be strictly between 0 and 1")
    ids, facts = build_prompt(lambda content, add=False: tokenize_text(base, content, api_key, add),
                              expected, args.seed, fact_fraction)
    if args.code_only_query:
        query_ids = tokenize_text(base, CODE_ONLY_QUERY, api_key, add_special=False)
        ids, facts = replace_with_code_only_query(ids, facts, query_ids)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tokens": ids}, separators=(",", ":")) + "\n")
    meta = {
        "stage": args.stage, "prompt_tokens": len(ids), "expected_tokens": expected,
        "tokenizer_url": base, "seed": args.seed, "synthetic_filler": True,
        "known_facts": facts, "token_ids_path": str(out.resolve()),
        "token_ids_sha256": sha256(out),
    }
    meta_path = Path(args.metadata or (str(out) + ".meta.json"))
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"token_ids": str(out), "metadata": str(meta_path),
                      "prompt_tokens": len(ids), "sha256": meta["token_ids_sha256"]}, indent=2))
    return 0


def benchmark(args: argparse.Namespace) -> int:
    ids = read_token_ids(Path(args.tokens))
    grammar, grammar_file, grammar_hash = load_grammar_file(args.grammar_file)
    expected = args.expected_tokens
    if len(ids) != expected:
        raise SystemExit(f"refusing run: prompt has {len(ids)} IDs; required exactly {expected}")
    if expected + args.output_reserve > args.context:
        raise SystemExit("prompt plus reserved output/lookahead exceeds configured context")
    if args.max_tokens > args.output_reserve:
        raise SystemExit("max-tokens exceeds the declared output reserve")
    if args.append_boundary and args.max_tokens != 0:
        raise SystemExit("--append-boundary requires --max-tokens 0 so append starts from a clean prompt frontier")
    if args.append_boundary and (expected + args.output_reserve != args.context or args.output_reserve < 2):
        raise SystemExit("append boundary requires at least two reserved positions filling the rest of the context")
    if args.sample_resources and args.server_pid is None:
        raise SystemExit("--sample-resources requires --server-pid for host memory sampling")
    if args.sample_resources and args.sampler_interval <= 0:
        raise SystemExit("--sampler-interval must be positive")
    prompt_meta = json.loads(Path(args.prompt_metadata).read_text()) if args.prompt_metadata else None
    if prompt_meta and prompt_meta.get("token_ids_sha256") != sha256(Path(args.tokens)):
        raise SystemExit("prompt metadata token hash does not match --tokens file")
    expected_answer = prompt_meta.get("known_facts", {}).get("expected_answer") if prompt_meta else None
    if args.require_answer and not expected_answer:
        raise SystemExit("--require-answer requires prompt metadata with known_facts.expected_answer")
    if args.require_answer and args.max_tokens == 0:
        raise SystemExit("--require-answer needs a positive --max-tokens value")
    base = args.url.rstrip("/")
    key = args.api_key or os.environ.get("LLAMA_API_KEY")
    warm_append_ids = None
    if args.warm_append is not None:
        if args.max_tokens <= 0:
            raise SystemExit("--warm-append requires a positive initial --max-tokens value")
        if args.append_boundary:
            raise SystemExit("--warm-append cannot be combined with --append-boundary")
        if args.warm_max_tokens <= 0:
            raise SystemExit("--warm-max-tokens must be positive")
        warm_append_ids = tokenize_text(base, args.warm_append, key, add_special=False)
        if not warm_append_ids:
            raise SystemExit("--warm-append tokenized to an empty sequence")
        combined_reserve = args.max_tokens + len(warm_append_ids) + args.warm_max_tokens
        if combined_reserve > args.output_reserve:
            raise SystemExit(
                f"initial output + warm append ({len(warm_append_ids)} tokens) + warm output "
                f"requires {combined_reserve} reserved tokens; only {args.output_reserve} available"
            )
    slots = http_json(base + "/slots", api_key=key)
    if not isinstance(slots, list) or not slots:
        raise SystemExit("server returned no slots")
    # Do not silently reuse a live slot; prompt-cache reuse invalidates the
    # empty-slot prefill timing and occupancy claim.
    for slot in slots:
        if slot.get("is_processing") or int(slot.get("n_past", 0) or 0) or int(slot.get("n_prompt_tokens", 0) or 0):
            raise SystemExit(f"slot is not empty: {slot}")
        if slot.get("n_ctx") != args.context:
            raise SystemExit(f"slot context is {slot.get('n_ctx')}; required {args.context}")
    gpu_before = gpu_snapshot()
    process_before = process_snapshot(args.server_pid)
    log_path = Path(args.startup_log) if args.startup_log else None
    log_offset = log_path.stat().st_size if log_path and log_path.is_file() else 0
    sampler = ResourceSampler(args.server_pid, args.sampler_interval) if args.sample_resources else None
    if sampler:
        sampler.start()
    try:
        request_payload = completion_payload(ids, args.max_tokens, args.seed, grammar)
        if args.stream_latency:
            response, stream_latency, elapsed = stream_completion(base + "/completion", request_payload, key)
        else:
            started = time.monotonic()
            response = http_json(base + "/completion", request_payload, api_key=key)
            elapsed = time.monotonic() - started
            stream_latency = None
    finally:
        if sampler:
            sampler.stop()
    after_slots = http_json(base + "/slots", api_key=key)
    response_text = response.get("content") or ""
    answer_matches = (expected_answer.lower() in response_text.lower()) if expected_answer else None
    timings = response.get("timings") or {}
    full_prefill_proven = (
        response.get("stop") is True
        and response.get("truncated") is False
        and response.get("tokens_evaluated") == expected
        and timings.get("cache_n") == 0
        and timings.get("prompt_n") == expected
    )
    metrics = None
    try:
        req = Request(base + "/metrics", headers={"Authorization": f"Bearer {key}"} if key else {})
        with urlopen(req, timeout=30) as resp:
            metrics = resp.read().decode(errors="replace")
    except (HTTPError, URLError):
        pass
    gpu_after = gpu_snapshot()
    process_after = process_snapshot(args.server_pid)
    startup_log = None
    trace = None
    if log_path:
        startup_log = {"path": str(log_path.resolve()), "exists": log_path.is_file()}
        if log_path.is_file():
            trace = read_cold_trace(log_path, log_offset)
            startup_log["text"] = log_path.read_text(errors="replace")[-args.log_tail_chars:]
    warm_append_result = None
    if args.warm_append is not None:
        if not full_prefill_proven:
            warm_append_result = {"enabled": True, "passed": False,
                                  "error": "initial full prefill was not proven; warm append skipped"}
        else:
            warm_append_result = run_warm_append(
                base, key, ids, args.warm_append, warm_append_ids, args.warm_max_tokens,
                args.seed, response, after_slots, args.context, args.output_reserve,
            )
    output = {
        "profile": args.profile, "timestamp_unix": time.time(),
        "url": base, "prompt_token_ids_file": str(Path(args.tokens).resolve()),
        "prompt_token_ids_sha256": sha256(Path(args.tokens)),
        "prompt_tokens_requested": len(ids), "prompt_tokens_required": expected,
        "empty_slot_before_request": True, "context_tokens": args.context,
        "output_reserve_tokens": args.output_reserve,
        "max_tokens": args.max_tokens, "seed": args.seed,
        "grammar_file": grammar_file, "grammar_sha256": grammar_hash,
        "full_prefill_proven": full_prefill_proven,
        "expected_answer": expected_answer, "answer_matches": answer_matches,
        "wall_seconds": elapsed, "response": response,
        "stream_latency": stream_latency,
        "resource_sampling": sampler.report() if sampler else {"enabled": False},
        "slots_after": after_slots, "metrics_text": metrics,
        "offload_evidence": extract_offload_evidence(after_slots, trace),
        "nvidia_smi_before": gpu_before, "nvidia_smi_after": gpu_after,
        "server_process_before": process_before, "server_process_after": process_after,
        "startup_log": startup_log,
    }
    if warm_append_result is not None:
        output["warm_append"] = warm_append_result
    if args.append_boundary and full_prefill_proven:
        # A splittable completion prompt needs one position for prediction.
        boundary_tokens = args.context - 1
        room = boundary_tokens - len(ids)
        append_ids = [ids[-1]] * room
        append_result = {"append_tokens": room, "target_tokens": boundary_tokens}
        try:
            append_result["at_boundary_response"] = http_json(base + "/completion", {
                "prompt": ids + append_ids, "n_predict": 0, "temperature": 0,
                "seed": args.seed, "cache_prompt": True,
            }, api_key=key)
            boundary_response = append_result["at_boundary_response"]
            boundary_timings = boundary_response.get("timings") or {}
            append_result["tokens_reused"] = boundary_timings.get("cache_n")
            append_result["tokens_prefilled"] = boundary_timings.get("prompt_n")
            append_result["tokens_cached"] = boundary_response.get("tokens_cached")
            append_result["tokens_evaluated"] = boundary_response.get("tokens_evaluated")
            append_result["boundary_accepted"] = (
                append_result["tokens_reused"] == len(ids)
                and append_result["tokens_prefilled"] == room
                and append_result["tokens_cached"] == boundary_tokens
                and append_result["tokens_evaluated"] == boundary_tokens
            )
        except HTTPError as exc:
            append_result["boundary_accepted"] = False
            append_result["boundary_http_status"] = exc.code
            append_result["boundary_error"] = exc.read().decode(errors="replace")[:4000]
        overflow_result = {"overflow_tokens": 1, "target_tokens": args.context}
        try:
            overflow_result["response"] = http_json(base + "/completion", {
                "prompt": ids + append_ids + [ids[-1]], "n_predict": 0,
                "temperature": 0, "seed": args.seed, "cache_prompt": True,
            }, api_key=key)
            overflow_result["refused_or_truncated"] = bool(overflow_result["response"].get("truncated"))
        except HTTPError as exc:
            overflow_result["http_status"] = exc.code
            message = exc.read().decode(errors="replace")
            overflow_result["error"] = message[:4000]
            try:
                error = json.loads(message).get("error", {})
            except json.JSONDecodeError:
                error = {}
            overflow_result["refused_or_truncated"] = error.get("type") == "exceed_context_size_error"
        append_result["overflow_check"] = overflow_result
        output["append_boundary"] = append_result
    if args.require_cold and not output["offload_evidence"]["cold_offload_proven"]:
        output["cold_offload_requirement_failed"] = True
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(out), "wall_seconds": elapsed,
                      "usage": response.get("timings", response.get("usage")),
                      "full_prefill_proven": full_prefill_proven,
                      "answer_matches": answer_matches,
                      "offload_evidence": output["offload_evidence"],
                      "append_boundary": output.get("append_boundary")}, indent=2))
    if not full_prefill_proven:
        return 5
    if args.require_cold and not output["offload_evidence"]["cold_offload_proven"]:
        return 2
    if args.require_answer and answer_matches is not True:
        return 4
    if args.append_boundary and args.require_boundary:
        append = output.get("append_boundary", {})
        if not append.get("boundary_accepted") or not append.get("overflow_check", {}).get("refused_or_truncated"):
            return 3
    if args.warm_append is not None and not output.get("warm_append", {}).get("passed"):
        return 6
    return 0


def compare_runs(args: argparse.Namespace) -> int:
    control = json.loads(Path(args.control).read_text())
    candidate = json.loads(Path(args.candidate).read_text())
    fields, mismatches = comparison_mismatches(control, candidate)
    c_wall = float(control.get("wall_seconds", 0) or 0)
    v_wall = float(candidate.get("wall_seconds", 0) or 0)
    comparison = {
        "matched": not mismatches, "matched_fields": fields, "mismatches": mismatches,
        "control_profile": control.get("profile"), "candidate_profile": candidate.get("profile"),
        "control_wall_seconds": c_wall, "candidate_wall_seconds": v_wall,
        "wall_delta_seconds": v_wall - c_wall,
        "candidate_vs_control_percent": ((v_wall / c_wall - 1) * 100) if c_wall else None,
        "control_cold_offload_proven": control.get("offload_evidence", {}).get("cold_offload_proven", False),
        "candidate_cold_offload_proven": candidate.get("offload_evidence", {}).get("cold_offload_proven", False),
        "control_response": control.get("response"), "candidate_response": candidate.get("response"),
        "output_texts_equal": control.get("response", {}).get("content") == candidate.get("response", {}).get("content"),
        "control_answer_matches": control.get("answer_matches"),
        "candidate_answer_matches": candidate.get("answer_matches"),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps({"output": str(out), "matched": comparison["matched"],
                      "wall_delta_seconds": comparison["wall_delta_seconds"],
                      "candidate_vs_control_percent": comparison["candidate_vs_control_percent"]}, indent=2))
    return 0 if comparison["matched"] else 2


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    ap = sub.add_parser("artifacts", help="inventory/check model payloads; download only with --download")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--download", action="store_true")
    ap.set_defaults(func=artifacts)
    lp = sub.add_parser("launch", help="print a matched launch profile; --execute starts it")
    lp.add_argument("--profile", choices=["native-64k", "native-64k-mtp",
                                            "resident-1m", "resident-1m-mtp", "aco-smoke",
                                            "aco-smoke-mtp", "aco-1m-no-mtp", "aco-1m"], required=True)
    lp.add_argument("--model-dir", required=True)
    lp.add_argument("--server", default="build-aco/bin/llama-server")
    lp.add_argument("--port", type=int, default=8080)
    lp.add_argument("--verbosity", type=int, help="server log level; the cold trace defaults to 4")
    lp.add_argument("--moe-cache", default="4096", help="expert cache in MiB, auto, or off")
    lp.add_argument("--n-cpu-moe", type=int, choices=range(41), metavar="0..40",
                    help="keep this many early layers' routed experts on CPU and place the remainder on CUDA")
    lp.add_argument("--ubatch", type=int, choices=range(1, 129), default=64, metavar="1..128")
    lp.add_argument("--draft-depth", type=int, choices=(1, 2), default=2,
                    help="proposal depth for profiles with the external GPU MTP sidecar")
    lp.add_argument("--execute", action="store_true")
    lp.set_defaults(func=launch)
    bp = sub.add_parser("benchmark", help="run a deterministic empty-slot completion from token IDs")
    bp.add_argument("--url", default="http://127.0.0.1:8080")
    bp.add_argument("--tokens", required=True, help="JSON token array or whitespace-separated IDs")
    bp.add_argument("--expected-tokens", type=int, default=PROMPT_TOKENS)
    bp.add_argument("--context", type=int, default=CONTEXT)
    bp.add_argument("--output-reserve", type=int, default=12_288)
    bp.add_argument("--max-tokens", type=int, default=1)
    bp.add_argument("--seed", type=int, default=42)
    bp.add_argument("--profile", default="aco-1m")
    bp.add_argument("--api-key")
    bp.add_argument("--startup-log", help="server log path; its tail is embedded in the run artifact")
    bp.add_argument("--server-pid", type=int, help="server PID for Linux VmRSS/VmHWM/VmLck/VmSwap snapshots")
    bp.add_argument("--stream-latency", action="store_true", help="use SSE and record TTFT plus per-token/inter-event latency")
    bp.add_argument("--sample-resources", action="store_true", help="sample nvidia-smi and server RSS during the request")
    bp.add_argument("--sampler-interval", type=float, default=1.0, help="resource sampling period in seconds (default: 1)")
    bp.add_argument("--prompt-metadata", help="metadata JSON emitted by generate-prompt; enables expected-answer recording")
    bp.add_argument("--grammar-file", help="optional GBNF file constraining completion; its content hash is recorded")
    bp.add_argument("--require-answer", action="store_true", help="fail unless completion contains metadata's expected answer")
    bp.add_argument("--require-cold", action="store_true", help="fail unless slot metrics or QSA tracing show selected cold data")
    bp.add_argument("--append-boundary", action="store_true", help="append to the completion prompt limit, then submit one overflow token")
    bp.add_argument("--require-boundary", action="store_true", help="fail unless the boundary is accepted and overflow is refused/truncated")
    bp.add_argument("--warm-append", help="native-tokenized follow-up text to append after the initial completion")
    bp.add_argument("--warm-max-tokens", type=int, default=256,
                    help="warm append output cap (default: 256; combined with cold output and append in output reserve)")
    bp.add_argument("--log-tail-chars", type=int, default=200_000)
    bp.add_argument("--output", default="artifacts/qwen4-aco-run.json")
    bp.set_defaults(func=benchmark)
    gp = sub.add_parser("generate-prompt", help="generate exact-count token-ID prompt through native /tokenize")
    gp.add_argument("--url", default="http://127.0.0.1:8080")
    gp.add_argument("--stage", choices=["smoke", "gate", "synthetic"], default="smoke")
    gp.add_argument("--expected-tokens", type=int)
    gp.add_argument("--seed", type=int, default=42)
    gp.add_argument("--fact-fraction", type=float, help="relative placement of the expected fact within the prompt")
    gp.add_argument("--code-only-query", action="store_true",
                    help="replace the final question with an exact code-only retrieval cue, preserving all evidence offsets")
    gp.add_argument("--api-key")
    gp.add_argument("--output", default="artifacts/qwen4-prompt-token-ids.json")
    gp.add_argument("--metadata")
    gp.set_defaults(func=generate_prompt)
    cp = sub.add_parser("compare", help="compare runs with a matched prompt and report measured difference")
    cp.add_argument("--control", required=True)
    cp.add_argument("--candidate", required=True)
    cp.add_argument("--output", default="artifacts/qwen4-aco-comparison.json")
    cp.set_defaults(func=compare_runs)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    raise SystemExit(args.func(args))
