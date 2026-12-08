#!/usr/bin/env python3
"""Tiny offline GGUF test for the optional Qwen4 PLE replacement tool."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
import gguf

SPEC = importlib.util.spec_from_file_location("qwen4_ista_replace_ple", Path(__file__).with_name("qwen4_ista_replace_ple.py"))
module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(module)


PLE_VALUES = {
    "qwen4exp.ple.layers": ([1], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32),
    "qwen4exp.ple.ngram_size": (3, gguf.GGUFValueType.UINT32, None),
    "qwen4exp.ple.heads_per_ngram": (2, gguf.GGUFValueType.UINT32, None),
    "qwen4exp.ple.conv_kernel": (2, gguf.GGUFValueType.UINT32, None),
    "qwen4exp.embedding_length_per_layer_input": (32, gguf.GGUFValueType.UINT32, None),
    "qwen4exp.ple.head_offsets": ([0, 17], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64),
    "qwen4exp.ple.head_vocab_sizes": ([17, 19], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64),
    "qwen4exp.ple.hash_mode": ("fixture", gguf.GGUFValueType.STRING, None),
}


def write_fixture(path: Path, *, split_no: int, split_count: int,
                  split_tensor_count: int, tensor_data: np.ndarray,
                  raw_dtype: gguf.GGMLQuantizationType | None = None,
                  ple_metadata: bool = False) -> None:
    writer = gguf.GGUFWriter(path, "qwen4exp")
    writer.add_uint16("split.no", split_no)
    writer.add_uint16("split.count", split_count)
    writer.add_int32("split.tensors.count", split_tensor_count)
    if ple_metadata:
        for key, (value, vtype, subtype) in PLE_VALUES.items():
            writer.add_key_value(key, value, vtype, subtype)
    if raw_dtype is None:
        writer.add_tensor("fixture.weight", tensor_data)
    else:
        writer.add_tensor(module.TENSOR_NAME, tensor_data, raw_dtype=raw_dtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class Qwen4PleReplacementTest(unittest.TestCase):
    def test_metadata_compatibility_and_exact_payload_copy(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            # Writer stores tensor shape in numpy order; reader exposes GGML order.
            write_fixture(root / "source-first.gguf", split_no=0, split_count=2,
                          split_tensor_count=2, tensor_data=np.array([1.0], dtype=np.float32),
                          ple_metadata=True)
            write_fixture(root / "source-second.gguf", split_no=1, split_count=2,
                          split_tensor_count=2, tensor_data=np.full((64, 32), 11, dtype=np.uint16),
                          raw_dtype=gguf.GGMLQuantizationType.BF16)
            write_fixture(root / "official-first.gguf", split_no=0, split_count=3,
                          split_tensor_count=2, tensor_data=np.array([2.0], dtype=np.float32),
                          ple_metadata=True)
            byte_shape = (64, 18)  # reversed GGUF shape [32,64], IQ4_NL block bytes
            official_data = np.arange(np.prod(byte_shape), dtype=np.uint8).reshape(byte_shape)
            write_fixture(root / "official-second.gguf", split_no=1, split_count=3,
                          split_tensor_count=2, tensor_data=official_data,
                          raw_dtype=gguf.GGMLQuantizationType.IQ4_NL)

            report, source_tensor, official_tensor, split_fields = module.inspect_inputs(
                root / "source-first.gguf", root / "source-second.gguf",
                root / "official-first.gguf", root / "official-second.gguf")
            self.assertEqual(report["ple_metadata_check"]["hash_metadata_keys_checked"],
                             ["qwen4exp.ple.hash_mode"])
            self.assertEqual(report["tensor"]["shape"], [32, 64])
            output = root / "replacement.gguf"
            result = module.execute_repack(output, official_tensor, split_fields,
                                           list(map(int, source_tensor.shape)), report)
            copied = gguf.GGUFReader(str(output))
            tensor = module.tensor_named(copied, module.TENSOR_NAME)
            self.assertEqual(tensor.tensor_type, gguf.GGMLQuantizationType.IQ4_NL)
            self.assertEqual(list(map(int, tensor.shape)), [32, 64])
            self.assertEqual(module.digest_array(tensor.data), module.digest_array(official_tensor.data))
            self.assertEqual(result["tensor_sha256"], module.digest_array(official_tensor.data))

            interrupted = root / "interrupted.gguf"
            original_link = module.os.link

            def refuse_manifest(src, dst):
                if dst.name.endswith(".manifest.json"):
                    raise PermissionError("fixture refused manifest publication")
                original_link(src, dst)

            with patch.object(module.os, "link", side_effect=refuse_manifest):
                with self.assertRaises(PermissionError):
                    module.execute_repack(interrupted, official_tensor, split_fields, [32, 64], report)
            self.assertEqual(list(root.glob("interrupted.gguf*")), [])

    def test_metadata_mismatch_is_rejected(self):
        class R:
            def __init__(self):
                self.fields = {
                    "general.architecture": None,
                    "qwen4exp.ple.head_offsets": None,
                    "qwen4exp.ple.head_vocab_sizes": None,
                    "qwen4exp.ple.heads_per_ngram": None,
                    "qwen4exp.embedding_length_per_layer_input": None,
                }
        class F:
            def contents(self): return "qwen4exp"
        class ArrayF:
            def __init__(self, value): self.value = value
            def contents(self): return self.value
        a, b = R(), R()
        a.fields["general.architecture"] = F(); b.fields["general.architecture"] = F()
        for key, value in (("qwen4exp.ple.head_offsets", [0, 17]),
                           ("qwen4exp.ple.head_vocab_sizes", [17, 19]),
                           ("qwen4exp.ple.heads_per_ngram", 2),
                           ("qwen4exp.embedding_length_per_layer_input", 8)):
            a.fields[key] = ArrayF(value); b.fields[key] = ArrayF(value)
        b.fields["qwen4exp.ple.head_offsets"] = ArrayF([0, 18])
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            module.validate_ple_metadata(a, b)

    def test_destination_must_be_new(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "already.gguf"
            output.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                module.execute_repack(output, None, {}, [], {})
            self.assertEqual(output.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
