#!/usr/bin/env python3
"""Build an experimental ISTA-DASLab Qwen4 shard with pinned IQ4_NL PLE data.

The default is validation-only. Writing the replacement shard requires
--execute and an output path that does not already exist. The tool copies only
the per_layer_token_embd.weight tensor payload from the official reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
import gguf  # noqa: E402
import numpy as np  # noqa: E402

TENSOR_NAME = "per_layer_token_embd.weight"
PLE_PREFIX = "qwen4exp.ple."
SHARED_PLE_KEYS = {"qwen4exp.embedding_length_per_layer_input"}
OFFICIAL_REPO = "ggml-org/Qwen4-35B-A3B-GGUF"
OFFICIAL_REVISION = "d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e"
SOURCE_OWNER = "ISTA-DASLab"
SOURCE_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
SOURCE_REVISION = "44ffdcf79f095f919c39039aec829d7591813fe9"


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest_array(data: np.ndarray[Any, Any]) -> str:
    view = memoryview(data).cast("B")
    h = hashlib.sha256()
    for offset in range(0, len(view), 8 * 1024 * 1024):
        h.update(view[offset:offset + 8 * 1024 * 1024])
    return h.hexdigest()


def field(reader: gguf.GGUFReader, key: str) -> Any:
    item = reader.fields.get(key)
    return None if item is None else item.contents()


def metadata_value(reader: gguf.GGUFReader, key: str) -> Any:
    value = field(reader, key)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def validate_ple_metadata(source_first: gguf.GGUFReader,
                          official_first: gguf.GGUFReader) -> dict:
    source_arch = field(source_first, "general.architecture")
    official_arch = field(official_first, "general.architecture")
    if source_arch != "qwen4exp" or official_arch != source_arch:
        raise ValueError(f"expected matching qwen4exp architectures, got {source_arch!r}/{official_arch!r}")

    source_keys = {k for k in source_first.fields if k.startswith(PLE_PREFIX) or k in SHARED_PLE_KEYS}
    official_keys = {k for k in official_first.fields if k.startswith(PLE_PREFIX) or k in SHARED_PLE_KEYS}
    if source_keys != official_keys:
        raise ValueError(f"Qwen4 PLE metadata key set differs: source-only={sorted(source_keys-official_keys)}, "
                         f"official-only={sorted(official_keys-source_keys)}")
    mismatches = {
        k: {"source": metadata_value(source_first, k), "official": metadata_value(official_first, k)}
        for k in sorted(source_keys)
        if metadata_value(source_first, k) != metadata_value(official_first, k)
    }
    if mismatches:
        raise ValueError(f"Qwen4 PLE metadata mismatch: {json.dumps(mismatches, sort_keys=True)}")

    # Check hash-related PLE metadata when a format supplies it. Current pinned
    # source/reference headers have no PLE hash-mode key; the complete PLE key
    # set comparison above makes a one-sided key addition a hard mismatch.
    hash_keys = sorted(k for k in source_keys if "hash" in k.lower())
    return {
        "architecture": source_arch,
        "matching_keys": sorted(source_keys),
        "head_count_per_ngram": metadata_value(source_first, PLE_PREFIX + "heads_per_ngram"),
        "ple_head_dim": metadata_value(source_first, "qwen4exp.embedding_length_per_layer_input"),
        "embedding_length_per_layer_input": metadata_value(source_first, "qwen4exp.embedding_length_per_layer_input"),
        "head_offsets": metadata_value(source_first, PLE_PREFIX + "head_offsets"),
        "head_vocab_sizes": metadata_value(source_first, PLE_PREFIX + "head_vocab_sizes"),
        "hash_metadata_keys_checked": hash_keys,
    }


def tensor_named(reader: gguf.GGUFReader, name: str):
    matches = [t for t in reader.tensors if t.name == name]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one tensor {name!r}, found {len(matches)}")
    return matches[0]


def inspect_inputs(source_first_path: Path, source_second_path: Path,
                   official_first_path: Path, official_second_path: Path) -> tuple[dict, Any, Any, dict]:
    readers = [gguf.GGUFReader(str(p)) for p in
               (source_first_path, source_second_path, official_first_path, official_second_path)]
    source_first, source_second, official_first, official_second = readers
    ple_metadata = validate_ple_metadata(source_first, official_first)

    source_split_count = field(source_first, "split.count")
    source_tensor_count = field(source_first, "split.tensors.count")
    if field(source_first, "split.no") != 0 or source_split_count != 2:
        raise ValueError("source trunk must be shard 1 of a two-shard GGUF")
    if field(source_second, "split.no") != 1 or field(source_second, "split.count") != 2:
        raise ValueError("source PLE file must be shard 2 of the two-shard GGUF")
    if field(source_second, "split.tensors.count") != source_tensor_count:
        raise ValueError("source GGUF split tensor counts disagree")

    if field(official_first, "split.no") != 0 or field(official_first, "split.count") != 3:
        raise ValueError("official reference must be the pinned three-shard model")
    if field(official_second, "split.no") != 1 or field(official_second, "split.count") != 3:
        raise ValueError("official tensor reference must be shard 2 of 3")

    source_tensor = tensor_named(source_second, TENSOR_NAME)
    official_tensor = tensor_named(official_second, TENSOR_NAME)
    if len(source_second.tensors) != 1:
        raise ValueError(f"source PLE shard has unexpected extra tensors: {len(source_second.tensors)} total")
    if source_tensor.tensor_type != gguf.GGMLQuantizationType.BF16:
        raise ValueError(f"expected source PLE tensor BF16, got {source_tensor.tensor_type.name}")
    if official_tensor.tensor_type != gguf.GGMLQuantizationType.IQ4_NL:
        raise ValueError(f"expected official PLE tensor IQ4_NL, got {official_tensor.tensor_type.name}")
    source_shape = list(map(int, source_tensor.shape))
    official_shape = list(map(int, official_tensor.shape))
    if source_shape != official_shape:
        raise ValueError(f"source/official PLE shapes differ: {source_shape} != {official_shape}")
    ple_input_dim = metadata_value(source_first, "qwen4exp.embedding_length_per_layer_input")
    if not isinstance(ple_input_dim, int) or source_shape[0] != ple_input_dim:
        raise ValueError(f"PLE input/head dimension mismatch: tensor={source_shape[0]}, metadata={ple_input_dim!r}")
    if source_tensor.n_bytes == official_tensor.n_bytes:
        # The current BF16 source is much larger. This is a guard against a
        # future unexpected same-format input being mistaken for the baseline.
        raise ValueError("source BF16 table unexpectedly has the IQ4_NL byte size")
    if source_second.byte_order != official_second.byte_order or source_second.byte_order != "I":
        raise ValueError("only little-endian source/reference GGUF files are supported")

    source_split_fields = {
        key: (field_obj.contents(), field_obj.types[0])
        for key, field_obj in source_second.fields.items()
        if key.startswith("split.")
    }
    if set(source_split_fields) != {"split.no", "split.count", "split.tensors.count"}:
        raise ValueError(f"unexpected source second-shard metadata: {sorted(source_split_fields)}")

    report = {
        "source_owner": SOURCE_OWNER,
        "source_repo": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "source_trunk": {"path": str(source_first_path.resolve()), "bytes": source_first_path.stat().st_size},
        "source_second_shard": {"path": str(source_second_path.resolve()),
                                 "bytes": source_second_path.stat().st_size,
                                 "tensor_type": source_tensor.tensor_type.name,
                                 "split_count": source_split_count,
                                 "split_tensor_count": source_tensor_count},
        "official_repo": OFFICIAL_REPO,
        "official_revision": OFFICIAL_REVISION,
        "official_first_shard": str(official_first_path.resolve()),
        "official_second_shard": {"path": str(official_second_path.resolve()),
                                    "bytes": official_second_path.stat().st_size},
        "ple_metadata_check": ple_metadata,
        "tensor": {"name": TENSOR_NAME, "shape": source_shape,
                   "source_type": source_tensor.tensor_type.name,
                   "reference_type": official_tensor.tensor_type.name,
                   "source_bytes": source_tensor.n_bytes,
                   "reference_bytes": official_tensor.n_bytes},
    }
    return report, source_tensor, official_tensor, source_split_fields


def official_expected_hash(inventory_path: Path, official_path: Path) -> str:
    inventory = json.loads(inventory_path.read_text())
    if inventory.get("target_repo") != OFFICIAL_REPO or inventory.get("target_revision") != OFFICIAL_REVISION:
        raise ValueError("inventory does not match the pinned official repository revision")
    item = next((f for f in inventory.get("files", []) if f.get("name") == official_path.name), None)
    if not item or not item.get("present") or not item.get("sha256"):
        raise ValueError(f"official shard is missing from inventory or lacks SHA256: {official_path.name}")
    return str(item["sha256"])


def write_replacement(output: Path, official_tensor: Any, source_split_fields: dict) -> None:
    arch = "qwen4exp"
    writer = gguf.GGUFWriter(output, arch)
    # A split shard in the source stores only split metadata. Remove the
    # architecture key GGUFWriter adds for standalone model files.
    writer.remove_key("general.architecture")
    for key, (value, value_type) in source_split_fields.items():
        writer.add_key_value(key, value, value_type)
    # GGUFReader exposes quantized tensor bytes as a read-only uint8 memmap;
    # GGUFWriter's tofile path streams these bytes and keeps RAM bounded.
    writer.add_tensor(TENSOR_NAME, official_tensor.data, raw_dtype=official_tensor.tensor_type)
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def execute_repack(output: Path, official_tensor: Any, source_split_fields: dict,
                   expected_shape: list[int], provenance: dict) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    manifest_path = Path(str(output) + ".manifest.json")
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite existing manifest: {manifest_path}")
    fd, temp_name = tempfile.mkstemp(prefix=output.name + ".tmp-", dir=output.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    temp_manifest = None
    try:
        write_replacement(temp_path, official_tensor, source_split_fields)
        verified = gguf.GGUFReader(str(temp_path))
        output_tensor = tensor_named(verified, TENSOR_NAME)
        if output_tensor.tensor_type != gguf.GGMLQuantizationType.IQ4_NL:
            raise ValueError("written tensor type does not match IQ4_NL reference")
        if list(map(int, output_tensor.shape)) != expected_shape:
            raise ValueError("written tensor shape does not match verified source/reference shape")
        tensor_sha = digest_array(output_tensor.data)
        if tensor_sha != digest_array(official_tensor.data):
            raise ValueError("written PLE tensor bytes differ from pinned official tensor bytes")
        for key in source_split_fields:
            if field(verified, key) != source_split_fields[key][0]:
                raise ValueError(f"written split metadata differs for {key}")
        manifest = {
            **provenance,
            "description": "experimental hybrid: ISTA-DASLab trunk with official pinned IQ4_NL PLE tensor",
            "official_repo": OFFICIAL_REPO,
            "official_reference_revision": OFFICIAL_REVISION,
            "replaced_tensor": TENSOR_NAME,
            "tensor_type": "IQ4_NL",
            "tensor_shape": expected_shape,
            "tensor_sha256": tensor_sha,
            "output_path": str(output.resolve()),
            "output_sha256": digest_file(temp_path),
        }
        with tempfile.NamedTemporaryFile(mode="w", prefix=manifest_path.name + ".tmp-",
                                         dir=output.parent, delete=False) as f:
            temp_manifest = Path(f.name)
            json.dump(manifest, f, indent=2)
            f.write("\n")
        # Hard links refuse existing destinations. If publication of the
        # manifest fails, remove the shard this invocation just published.
        os.link(temp_path, output)
        try:
            os.link(temp_manifest, manifest_path)
        except OSError:
            if output.exists() and output.samefile(temp_path):
                output.unlink()
            raise
        return manifest
    finally:
        temp_path.unlink(missing_ok=True)
        if temp_manifest is not None:
            temp_manifest.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-first", type=Path, required=True, help="ISTA-DASLab two-shard trunk, shard 1")
    p.add_argument("--source-second", type=Path, required=True, help="original BF16 PLE shard 2")
    p.add_argument("--official-first", type=Path, required=True, help="pinned ggml-org model shard 1 for metadata")
    p.add_argument("--official-second", type=Path, required=True, help="pinned ggml-org model shard 2 containing IQ4_NL PLE")
    p.add_argument("--output", type=Path, required=True, help="new sibling path ending -00002-of-00002.gguf")
    p.add_argument("--inventory", type=Path,
                   help="pinned artifacts inventory JSON (default: inventory.json beside the official first shard)")
    p.add_argument("--source-revision", default=SOURCE_REVISION,
                   help="immutable ISTA-DASLab source revision used for the local shard set")
    p.add_argument("--execute", action="store_true", help="write output; without this flag only validate metadata")
    return p


def main() -> int:
    args = build_parser().parse_args()
    source_first = args.source_first.expanduser().resolve()
    source_second = args.source_second.expanduser().resolve()
    official_first = args.official_first.expanduser().resolve()
    official_second = args.official_second.expanduser().resolve()
    output = args.output.expanduser().resolve()
    for path in (source_first, source_second, official_first, official_second):
        if not path.is_file():
            raise SystemExit(f"input file does not exist: {path}")
    if output in {source_first, source_second, official_first, official_second}:
        raise SystemExit("output path must be distinct from every input path")
    expected_output_name = source_first.name.replace("00001-of-00002", "00002-of-00002")
    if output.name != expected_output_name:
        raise SystemExit(f"output must be named {expected_output_name!r} so the GGUF split resolves")

    try:
        report, source_tensor, official_tensor, split_fields = inspect_inputs(
            source_first, source_second, official_first, official_second)
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
    report["source_revision"] = args.source_revision
    report["output_path"] = str(output)
    if output.exists() or Path(str(output) + ".manifest.json").exists():
        raise SystemExit(f"refusing to overwrite existing output or manifest: {output}")

    inventory = args.inventory.expanduser() if args.inventory else official_first.with_name("inventory.json")
    expected_official_sha = official_expected_hash(inventory, official_second)
    expected_official_first_sha = official_expected_hash(inventory, official_first)
    report["official_expected_shard_sha256"] = expected_official_sha
    report["official_expected_first_shard_sha256"] = expected_official_first_sha
    report["action"] = "write" if args.execute else "validate-only"
    if not args.execute:
        print(json.dumps(report, indent=2))
        print("Use --execute to write the replacement shard.", file=sys.stderr)
        return 0

    actual_official_first_sha = digest_file(official_first)
    if actual_official_first_sha != expected_official_first_sha:
        raise SystemExit(f"official first-shard SHA256 mismatch: expected {expected_official_first_sha}, got {actual_official_first_sha}")
    actual_official_sha = digest_file(official_second)
    if actual_official_sha != expected_official_sha:
        raise SystemExit(f"official second-shard SHA256 mismatch: expected {expected_official_sha}, got {actual_official_sha}")
    report["official_actual_first_shard_sha256"] = actual_official_first_sha
    report["official_actual_shard_sha256"] = actual_official_sha
    report["source_trunk_sha256"] = digest_file(source_first)
    result = execute_repack(output, official_tensor, split_fields,
                            list(map(int, source_tensor.shape)), report)
    report["result"] = result
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
