#!/usr/bin/env python3
"""Offline checks for Qwen4 warm-append prefix validation and streamed capture."""

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("qwen4_aco", Path(__file__).with_name("qwen4_aco.py"))
qwen4_aco = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(qwen4_aco)


class WarmAppendTest(unittest.TestCase):
    def test_exact_live_prefix_and_streamed_warm_counters(self):
        prompt = [1, 2]
        initial = {
            "tokens": [3, 4], "tokens_predicted": 2, "id_slot": 7,
            "stop": True, "truncated": False,
            "mtp_request_counters": {"committed": 1},
        }
        live_before = [{"id": 7, "is_processing": False, "n_prompt_tokens": 3, "n_ctx": 64}]
        slot_id, accepted, slot = qwen4_aco.accepted_output_prefix(prompt, initial, live_before)
        self.assertEqual((slot_id, accepted), (7, [3]))
        self.assertEqual(slot, live_before[0])

        warm_response = {
            "content": "ok", "tokens": [20, 21], "tokens_predicted": 2,
            "id_slot": 7, "stop": True, "truncated": False,
            "timings": {"cache_n": 3, "prompt_n": 2, "predicted_n": 2},
        }
        live_after = [{"id": 7, "is_processing": False, "n_prompt_tokens": 6, "n_ctx": 64}]

        def fake_stream(url, payload, api_key):
            self.assertEqual(url, "http://mock/completion")
            self.assertEqual(payload["prompt"], [1, 2, 3, 9, 10])
            self.assertTrue(payload["cache_prompt"])
            self.assertTrue(payload["ignore_eos"])
            self.assertEqual(payload["id_slot"], 7)
            self.assertEqual(payload["n_predict"], 2)
            return warm_response, {"enabled": True, "token_count": 2, "per_token_latency_p95_seconds": 0.1}, 0.25

        with patch.object(qwen4_aco, "stream_completion", side_effect=fake_stream), \
             patch.object(qwen4_aco, "http_json", return_value=live_after):
            result = qwen4_aco.run_warm_append(
                "http://mock", None, prompt, "later", [9, 10], 2, 42,
                initial, live_before, 64, 32,
            )
        self.assertTrue(result["passed"])
        self.assertTrue(result["excluded_uncommitted_final_token"])
        self.assertEqual(result["server_cache_n"], 3)
        self.assertEqual(result["server_prompt_n"], 2)
        self.assertEqual(result["tokens"], [20, 21])
        self.assertEqual(result["timings"]["predicted_n"], 2)
        self.assertEqual(result["response"]["tokens"], [20, 21])
        self.assertEqual(result["stream_latency"]["token_count"], 2)

    def test_rejects_more_than_one_uncommitted_response_token(self):
        response = {
            "tokens": [3, 4, 5], "tokens_predicted": 3, "id_slot": 7,
            "stop": True, "truncated": False,
        }
        slots = [{"id": 7, "is_processing": False, "n_prompt_tokens": 3}]
        with self.assertRaisesRegex(ValueError, "only the final uncommitted"):
            qwen4_aco.accepted_output_prefix([1, 2], response, slots)

    def test_rejects_unrecognized_slot(self):
        response = {
            "tokens": [3], "tokens_predicted": 1, "id_slot": 8,
            "stop": True, "truncated": False,
        }
        with self.assertRaisesRegex(ValueError, "not uniquely present"):
            qwen4_aco.accepted_output_prefix([1, 2], response,
                                            [{"id": 7, "n_prompt_tokens": 3}])

    def test_warm_max_tokens_default(self):
        args = qwen4_aco.parser().parse_args([
            "benchmark", "--tokens", "tokens.json", "--warm-append", "follow up",
        ])
        self.assertEqual(args.warm_max_tokens, 256)


if __name__ == "__main__":
    unittest.main()
