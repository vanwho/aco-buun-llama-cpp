#!/usr/bin/env python3
"""Opt-in end-to-end CUDA regression for Qwen4 QSA host-backed KV.

Build llama-server, test-llama-archs and test-qwen4-qsa-mapped-checkpoint with CUDA.
Run the existing regression in an exclusive GPU window:
  LLAMA_TEST_QSA_CUDA=1 ctest --test-dir BUILD -R '^test-qwen4-qsa-cuda$' --output-on-failure
Set LLAMA_TEST_QSA_MAPPED_CHECKPOINT=1 as well to test mapped checkpoint restore
with both raw-index placements using the same generated synthetic model.
"""

import argparse
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

COUNTS = (12, 255, 257, 300, 480, 300)


def unused_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(port, endpoint, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{endpoint}", data,
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)


def run_pair(server, model, directory, top_k):
    processes = []
    logs = []
    ports = []
    try:
        for mode in ("off", "selective"):
            port = unused_port()
            ports.append(port)
            log_path = directory / f"top{top_k}-{mode}.log"
            log = log_path.open("w", encoding="utf-8")
            logs.append((log, log_path))
            cmd = [
                str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
                "-ngl", "999", "-fa", "on", "--fit", "off", "-np", "1", "-c", "512",
                "-b", "64", "-ub", "32", "-t", "2", "-tb", "2", "--no-context-shift",
                "-ctk", "turbo4", "-ctv", "turbo4", "--no-warmup", "-lv", "4",
                "--override-kv", f"qwen4exp.context_length=int:512,qwen4exp.attention.indexer.top_k=int:{top_k}",
                "--kv-pager", mode,
            ]
            env = os.environ.copy()
            if mode == "selective":
                cmd += ["--kv-router", "qsa", "--kv-page-size", "256", "--kv-hot-pages", "1"]
                env["LLAMA_QSA_TRACE_COLD"] = "1"
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            processes.append(proc)
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"{mode} server exited with status {proc.returncode}")
                try:
                    if request(port, "health").get("status") == "ok":
                        break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError(f"{mode} server did not become ready")

        for count in COUNTS:
            payload = {
                "prompt": [1 + (i * 37) % 120 for i in range(count)],
                "n_predict": 4, "temperature": 0, "seed": 17,
                "cache_prompt": False, "return_tokens": True, "ignore_eos": True,
            }
            resident, paged = (request(port, "completion", payload) for port in ports)
            for name, result in (("resident", resident), ("qsa", paged)):
                if result.get("id_slot") != 0 or result.get("tokens_evaluated") != count:
                    raise AssertionError(f"top_k={top_k} {name} did not process {count} fresh tokens: {result}")
                if result.get("truncated") or len(result.get("tokens", [])) != 4:
                    raise AssertionError(f"top_k={top_k} {name} returned incomplete output: {result}")
            if resident["tokens"] != paged["tokens"]:
                raise AssertionError(
                    f"top_k={top_k} prompt={count}: resident={resident['tokens']} qsa={paged['tokens']}"
                )
            print(f"top_k={top_k} prompt={count} tokens={paged['tokens']}", flush=True)

        for log, _ in logs:
            log.flush()
        qsa_log = logs[1][1].read_text(encoding="utf-8", errors="replace")
        if not re.search(r"QSA target logical rows=512 hot rows=256\b", qsa_log):
            raise AssertionError("QSA did not report the expected 512 logical / 256 hot rows")
        if sys.platform.startswith("linux") and os.environ.get("LLAMA_QWEN4_QSA_LAZY_HOST") == "1":
            expected_arenas = 2 if os.environ.get("LLAMA_QWEN4_QSA_HOST_RAW") == "1" else 1
            arenas = qsa_log.count("(demand-zero anonymous pages)")
            if arenas != expected_arenas:
                raise AssertionError(f"expected {expected_arenas} demand-zero QSA arenas, got {arenas}")
        if os.environ.get("LLAMA_QWEN4_QSA_MAPPED_RAW") == "1" and not re.search(
                r"QSA raw index backing=CUDA mapped\b", qsa_log):
            raise AssertionError("QSA did not allocate the CUDA mapped raw index")
        selected = [int(n) for n in re.findall(r"QSA host gather: cold_selected_rows=(\d+)", qsa_log)]
        if not selected or max(selected) == 0:
            raise AssertionError(f"top_k={top_k}: no selected cold rows were observed")
        print(f"top_k={top_k} maximum cold rows in one gather={max(selected)}", flush=True)
    except Exception:
        for log, path in logs:
            log.flush()
            print(f"--- {path.name} (last 80 lines) ---", file=sys.stderr)
            print("\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]), file=sys.stderr)
        raise
    finally:
        for proc in processes:
            stop(proc)
        for log, _ in logs:
            log.close()


def run_mapped_checkpoints(checkpoint, model):
    env = os.environ.copy()
    env["LLAMA_QWEN4_QSA_MAPPED_ARCHIVE"] = "1"
    env["LLAMA_QSA_TRACE_COLD"] = "1"
    for host_raw in ("0", "1"):
        env["LLAMA_QWEN4_QSA_HOST_RAW"] = host_raw
        print(f"Mapped QSA checkpoint with host raw index={host_raw}", flush=True)
        result = subprocess.run([str(checkpoint), str(model)], env=env, timeout=120,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode:
            print(result.stdout, file=sys.stderr, end="")
            result.check_returncode()
        if host_raw == "1" and env.get("LLAMA_QWEN4_QSA_MAPPED_RAW") == "1" and not re.search(
                r"QSA raw index backing=CUDA mapped\b", result.stdout):
            raise AssertionError("mapped raw index checkpoint did not exercise mapped allocation")
        reads = re.findall(r"QSA host gather: cold_selected_rows=(\d+) cold_read_bytes=(\d+) cold_packed_bytes=(\d+)",
                           result.stdout)
        if not any(int(rows) > 0 and int(read_bytes) > 0 and int(packed) == 0 for rows, read_bytes, packed in reads):
            raise AssertionError(f"mapped host raw={host_raw}: no direct cold archive read")
        if not re.search(r"finish: allocated 'CPU' buffer", result.stdout):
            raise AssertionError(f"mapped host raw={host_raw}: no pageable CPU checkpoint backing")
        summary = next((line for line in result.stdout.splitlines() if line.startswith("mapped QSA checkpoint passed:")), None)
        if summary is None:
            raise AssertionError(f"mapped host raw={host_raw}: checkpoint completion was not reported")
        print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=pathlib.Path)
    parser.add_argument("--fixture-generator", required=True, type=pathlib.Path)
    parser.add_argument("--checkpoint", type=pathlib.Path)
    args = parser.parse_args()
    if os.environ.get("LLAMA_TEST_QSA_CUDA") != "1":
        print("Set LLAMA_TEST_QSA_CUDA=1 to run this exclusive-GPU regression.")
        return 77
    checkpoints = os.environ.get("LLAMA_TEST_QSA_MAPPED_CHECKPOINT") == "1"
    if checkpoints and args.checkpoint is None:
        parser.error("--checkpoint is required when LLAMA_TEST_QSA_MAPPED_CHECKPOINT=1")
    with tempfile.TemporaryDirectory(prefix="qwen4-qsa-cuda-") as temp:
        directory = pathlib.Path(temp)
        subprocess.run(
            [str(args.fixture_generator), "-a", "qwen4exp", "-b", "CPU", "-s", "17", "-o", str(directory)],
            check=True, stdout=subprocess.DEVNULL, timeout=120,
        )
        model = directory / "qwen4exp-moe.gguf"
        if not model.is_file():
            raise RuntimeError(f"fixture generator did not create {model}")
        for top_k in (2048, 32):
            run_pair(args.server, model, directory, top_k)
        if os.environ.get("LLAMA_TEST_QSA_MAPPED_RAW") == "1":
            saved = {k: os.environ.get(k) for k in (
                "LLAMA_QWEN4_QSA_MAPPED_RAW", "LLAMA_QWEN4_QSA_HOST_RAW", "LLAMA_QWEN4_QSA_LAZY_HOST")}
            try:
                os.environ.update(LLAMA_QWEN4_QSA_MAPPED_RAW="1", LLAMA_QWEN4_QSA_HOST_RAW="1",
                                  LLAMA_QWEN4_QSA_LAZY_HOST="0")
                for top_k in (2048, 32):
                    run_pair(args.server, model, directory, top_k)
            finally:
                for key, value in saved.items():
                    if value is None: os.environ.pop(key, None)
                    else: os.environ[key] = value
        if checkpoints:
            run_mapped_checkpoints(args.checkpoint, model)
            if os.environ.get("LLAMA_TEST_QSA_MAPPED_RAW") == "1":
                saved = os.environ.get("LLAMA_QWEN4_QSA_MAPPED_RAW")
                try:
                    os.environ["LLAMA_QWEN4_QSA_MAPPED_RAW"] = "1"
                    run_mapped_checkpoints(args.checkpoint, model)
                finally:
                    if saved is None: os.environ.pop("LLAMA_QWEN4_QSA_MAPPED_RAW", None)
                    else: os.environ["LLAMA_QWEN4_QSA_MAPPED_RAW"] = saved
    return 0


if __name__ == "__main__":
    sys.exit(main())
