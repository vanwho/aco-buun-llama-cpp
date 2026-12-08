#!/usr/bin/env python3
"""Offline unit checks for optional completion grammar handling."""

import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest


MODULE_PATH = Path(__file__).with_name("qwen4_aco.py")
SPEC = importlib.util.spec_from_file_location("qwen4_aco", MODULE_PATH)
qwen4_aco = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(qwen4_aco)


class GrammarBenchmarkTest(unittest.TestCase):
    def test_default_payload_is_unchanged(self):
        self.assertEqual(qwen4_aco.completion_payload([1, 2], 1, 42), {
            "prompt": [1, 2], "n_predict": 1, "temperature": 0,
            "seed": 42, "cache_prompt": False, "return_tokens": True,
        })

    def test_grammar_is_sent_and_hashed_by_content(self):
        text = 'root ::= code\ncode ::= [A-Z]+ "-" [0-9]+\n'
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "code.gbnf"
            path.write_text(text)
            grammar, resolved, digest = qwen4_aco.load_grammar_file(str(path))
        self.assertEqual(grammar, text)
        self.assertEqual(resolved, str(path.resolve()))
        self.assertEqual(digest, hashlib.sha256(text.encode()).hexdigest())
        payload = qwen4_aco.completion_payload([1], 48, 17, grammar)
        self.assertEqual(payload["grammar"], text)

    def test_compare_rejects_different_grammar_content(self):
        base = {
            "prompt_token_ids_sha256": "same", "prompt_tokens_requested": 100,
            "context_tokens": 128, "output_reserve_tokens": 28,
            "max_tokens": 24, "seed": 17,
        }
        control = {**base, "grammar_sha256": "abc"}
        candidate = {**base, "grammar_sha256": "def"}
        fields, mismatches = qwen4_aco.comparison_mismatches(control, candidate)
        self.assertIn("grammar_sha256", fields)
        self.assertEqual(mismatches["grammar_sha256"], {"control": "abc", "candidate": "def"})

    def test_absent_grammar_remains_matched(self):
        fields, mismatches = qwen4_aco.comparison_mismatches({"seed": 42}, {"seed": 42})
        self.assertIn("grammar_sha256", fields)
        self.assertEqual(mismatches, {})


if __name__ == "__main__":
    unittest.main()
