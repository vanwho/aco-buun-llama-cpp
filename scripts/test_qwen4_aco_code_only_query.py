#!/usr/bin/env python3
"""Offline checks for exact-count code-only Qwen4 retention prompts."""

import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location("qwen4_aco", Path(__file__).with_name("qwen4_aco.py"))
qwen4_aco = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(qwen4_aco)


class CodeOnlyQueryTest(unittest.TestCase):
    def test_replace_preserves_exact_length_and_all_anchor_offsets(self):
        ids = list(range(100))
        facts = {
            "query_token_start": 90,
            "query_token_ids": 10,
            "anchor_positions": [{"kind": "fact", "token_start": 60, "token_end": 65}],
        }
        replacement, metadata = qwen4_aco.replace_with_code_only_query(ids, facts, [900 + i for i in range(14)])
        self.assertEqual(len(replacement), len(ids))
        self.assertEqual(replacement[:76], ids[:76])
        self.assertEqual(replacement[86:], list(range(900, 914)))
        self.assertEqual(metadata["anchor_positions"], facts["anchor_positions"])
        self.assertEqual(metadata["query_token_start"], 86)
        self.assertEqual(metadata["query_token_ids"], 14)
        self.assertEqual(metadata["completion_contract"], "single uppercase-hyphenated code only")

    def test_rejects_replacement_that_reaches_evidence(self):
        ids = list(range(20))
        facts = {"query_token_start": 16, "query_token_ids": 4,
                 "anchor_positions": [{"token_start": 10, "token_end": 15}]}
        with self.assertRaisesRegex(ValueError, "overlap a buried"):
            qwen4_aco.replace_with_code_only_query(ids, facts, list(range(10)))

    def test_cli_option_is_opt_in(self):
        defaults = qwen4_aco.parser().parse_args(["generate-prompt"])
        self.assertFalse(defaults.code_only_query)
        enabled = qwen4_aco.parser().parse_args(["generate-prompt", "--code-only-query"])
        self.assertTrue(enabled.code_only_query)


if __name__ == "__main__":
    unittest.main()
