#!/usr/bin/env python3
"""Reproducible Qwen4 ACO artifact, launch, and empty-slot benchmark helper.

This script deliberately does not download artifacts or start a model unless
the corresponding explicit subcommand is requested.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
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
        # to the four required payloads. MTP revision is emitted for review.
        directory.mkdir(parents=True, exist_ok=True)
        command = ["hf", "download", REPO, *ARTIFACTS, "--revision", REVISION,
                   "--local-dir", str(directory)]
        print("Running:", shlex.join(command), file=sys.stderr)
        subprocess.run(command, check=True)
        mtp_command = ["hf", "download", MTP_REPO, MTP_FILE, "--revision", MTP_REVISION,
                       "--local-dir", str(directory)]
        print("Running:", shlex.join(mtp_command), file=sys.stderr)
        subprocess.run(mtp_command, check=True)
    report = inventory(directory)
    print(json.dumps(report, indent=2))
    missing = [f["name"] for f in report["files"] if not f["present"]]
    return 1 if missing else 0


def launch_args(profile: str, model_dir: Path, binary: str, port: int) -> list[str]:
    model = str(model_dir / ARTIFACTS[0])
    common = [binary, "-m", model, "-ngl", "999", "--cpu-moe", "--fit", "off",
              "-fa", "on", "-np", "1", "-b", "1024", "-ub", "128",
              "--no-context-shift", "-c", str(CONTEXT), "--host", "127.0.0.1",
              "--port", str(port), "--alias", "qwen4-aco"]
    mtp = ["-md", str(model_dir / MTP_FILE), "-ctkd", "turbo4", "-ctvd", "turbo4",
           "--spec-type", "draft-mtp", "--spec-draft-kv-device", "gpu", "--spec-draft-n-max", "2"]
    if profile.startswith("native-64k"):
        result = common[:common.index("-c")] + ["-c", "65536", "-ctk", "turbo4", "-ctv", "turbo4"]
        return result + (mtp if profile.endswith("-mtp") else [])
    if profile.startswith("resident-1m"):
        result = common + ["-ctk", "turbo4", "-ctv", "turbo4"]
        return result + (mtp if profile.endswith("-mtp") else [])
    if profile == "aco-1m":
        return common + ["-ctk", "turbo4", "-ctv", "turbo4", *mtp,
                         "--kv-pager", "selective", "--kv-router", "qsa",
                         "--kv-page-size", "256", "--kv-hot-pages", "256",
                         "--kv-gen-tail", "12288", "--jinja"]
    raise ValueError(profile)


def launch(args: argparse.Namespace) -> int:
    argv = launch_args(args.profile, Path(args.model_dir).expanduser().resolve(), args.server, args.port)
    print(shlex.join(argv))
    if args.execute:
        return subprocess.call(argv)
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
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True,
        ).stdout.strip().splitlines()
    except (OSError, subprocess.CalledProcessError):
        return None


def process_snapshot(pid: int | None):
    if pid is None:
        return None
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.is_file():
        return {"pid": pid, "available": False}
    keys = ("VmRSS", "VmHWM", "VmLck", "VmSwap")
    values = {}
    for line in status_path.read_text(errors="replace").splitlines():
        key, sep, value = line.partition(":")
        if sep and key in keys:
            values[key] = value.strip()
    return {"pid": pid, "available": True, **values}


def benchmark(args: argparse.Namespace) -> int:
    ids = read_token_ids(Path(args.tokens))
    expected = args.expected_tokens
    if len(ids) != expected:
        raise SystemExit(f"refusing run: prompt has {len(ids)} IDs; required exactly {expected}")
    if expected + args.output_reserve > args.context:
        raise SystemExit("prompt plus reserved output/lookahead exceeds configured context")
    if args.max_tokens > args.output_reserve:
        raise SystemExit("max-tokens exceeds the declared output reserve")
    base = args.url.rstrip("/")
    key = args.api_key or os.environ.get("LLAMA_API_KEY")
    slots = http_json(base + "/slots", api_key=key)
    if not isinstance(slots, list) or not slots:
        raise SystemExit("server returned no slots")
    # Do not silently reuse a live slot; prompt-cache reuse invalidates the
    # empty-slot prefill timing and occupancy claim.
    for slot in slots:
        if slot.get("is_processing") or int(slot.get("n_past", 0) or 0) != 0:
            raise SystemExit(f"slot is not empty: {slot}")
    gpu_before = gpu_snapshot()
    process_before = process_snapshot(args.server_pid)
    started = time.monotonic()
    response = http_json(base + "/completion", {
        "prompt": ids, "n_predict": args.max_tokens, "temperature": 0,
        "seed": args.seed, "cache_prompt": False,
        "stream": False,
    }, api_key=key)
    elapsed = time.monotonic() - started
    after_slots = http_json(base + "/slots", api_key=key)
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
    if args.startup_log:
        log_path = Path(args.startup_log)
        startup_log = {"path": str(log_path.resolve()), "exists": log_path.is_file()}
        if log_path.is_file():
            startup_log["text"] = log_path.read_text(errors="replace")[-args.log_tail_chars:]
    output = {
        "profile": args.profile, "timestamp_unix": time.time(),
        "url": base, "prompt_token_ids_file": str(Path(args.tokens).resolve()),
        "prompt_token_ids_sha256": sha256(Path(args.tokens)),
        "prompt_tokens_requested": len(ids), "prompt_tokens_required": expected,
        "empty_slot_before_request": True, "context_tokens": args.context,
        "output_reserve_tokens": args.output_reserve,
        "max_tokens": args.max_tokens, "seed": args.seed,
        "wall_seconds": elapsed, "response": response,
        "slots_after": after_slots, "metrics_text": metrics,
        "nvidia_smi_before": gpu_before, "nvidia_smi_after": gpu_after,
        "server_process_before": process_before, "server_process_after": process_after,
        "startup_log": startup_log,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(out), "wall_seconds": elapsed,
                      "usage": response.get("timings", response.get("usage"))}, indent=2))
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    ap = sub.add_parser("artifacts", help="inventory/check model payloads; download only with --download")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--download", action="store_true")
    ap.set_defaults(func=artifacts)
    lp = sub.add_parser("launch", help="print a matched launch profile; --execute starts it")
    lp.add_argument("--profile", choices=["native-64k", "native-64k-mtp",
                                            "resident-1m", "resident-1m-mtp", "aco-1m"], required=True)
    lp.add_argument("--model-dir", required=True)
    lp.add_argument("--server", default="build-aco/bin/llama-server")
    lp.add_argument("--port", type=int, default=8080)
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
    bp.add_argument("--log-tail-chars", type=int, default=200_000)
    bp.add_argument("--output", default="artifacts/qwen4-aco-run.json")
    bp.set_defaults(func=benchmark)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    raise SystemExit(args.func(args))
