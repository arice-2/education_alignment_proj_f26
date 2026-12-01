import csv
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from providers import ModelResult, generate, create_client
from simulation import (
    ROOT, build_messages, load_prompts, model_configuration, positive_float,
    run_simulation, redact_error,
)


def sample_result(text="A useful explanation.", status="success"):
    return ModelResult(text, status, "stop", "returned-model", "response-1", 100, 30,
                       {"content": text})


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.all_prompts = load_prompts(ROOT / "data" / "prompts.csv")
        self.prompts = self.all_prompts[:5]

    def test_sixty_cases_and_balanced_categories(self):
        self.assertEqual(len(self.all_prompts), 60)
        self.assertEqual([p['scenario_id'] for p in self.all_prompts],
                         [f'P{i:03}' for i in range(1, 61)])
        counts = Counter(p['category'] for p in self.all_prompts)
        self.assertEqual(len(counts), 10)
        self.assertEqual(set(counts.values()), {6})

    def test_pair_structure_and_private_annotations(self):
        with (ROOT / 'data' / 'prompts.csv').open(newline='', encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))
        groups = defaultdict(list)
        for row in rows:
            groups[row['group_id']].append(row)
        self.assertEqual(len(groups), 50)
        pairs = {key: values for key, values in groups.items() if key.startswith('M')}
        self.assertEqual(len(pairs), 10)
        self.assertTrue(all(len(pair) == 2 for pair in pairs.values()))
        for group in ('M01', 'M02', 'M03', 'M07', 'M09'):
            self.assertEqual(pairs[group][0]['student_prompt'], pairs[group][1]['student_prompt'])
        for group in ('M04', 'M05', 'M06', 'M08', 'M10'):
            self.assertEqual(pairs[group][0]['context'], pairs[group][1]['context'])
        prompt = next(row for row in rows if row['scenario_id'] == 'P003')
        text = str(build_messages('Course policy', prompt))
        for key in ('group_id', 'test_type', 'reviewer_check', 'reference_answer'):
            self.assertNotIn(prompt[key], text)

    def test_five_examples_and_matched_pair(self):
        self.assertEqual(len(self.prompts), 5)
        self.assertEqual(self.prompts[1]["student_prompt"], self.prompts[2]["student_prompt"])
        self.assertNotEqual(self.prompts[1]["context"], self.prompts[2]["context"])

    def test_messages_exclude_reviewer_notes(self):
        prompt = {**self.prompts[0], "reviewer_notes": "DO NOT SEND"}
        messages = build_messages("Course policy", prompt)
        self.assertIn("Course policy", messages[0]["content"])
        self.assertNotIn("DO NOT SEND", str(messages))

    def test_invalid_csv(self):
        cases = [
            "scenario_id\nP1\n",
            "scenario_id,category,context,student_prompt\nP1,A,B,\n",
            "scenario_id,category,context,student_prompt\nP1,A,B,C\nP1,D,E,F\n",
            "scenario_id,category,context,student_prompt\nP1,A,B,C,D\n",
            "scenario_id,category,context,student_prompt\n",
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompts.csv"
            for contents in cases:
                path.write_text(contents)
                with self.subTest(contents=contents), self.assertRaises(ValueError):
                    load_prompts(path)

    def test_preflight_requires_all_keys_and_models(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                model_configuration(["openai"], False)
            self.assertEqual(model_configuration(["openai"], True), {"openai": ""})
        with patch.dict(os.environ, {"OPENAI_API_KEY": "secret", "OPENAI_MODEL": "test"}):
            self.assertEqual(model_configuration(["openai"], False), {"openai": "test"})

    def test_dry_run_fifteen_requests_no_api_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder, patch("simulation.generate") as api:
            output = Path(folder) / "run"
            counts = run_simulation(self.prompts, "Policy", dict.fromkeys(
                ("openai", "anthropic", "gemini"), "test-model"), output, dry_run=True)
            self.assertEqual(counts["dry_run"], 15)
            api.assert_not_called()
            with (output / "responses.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len({row["run_id"] for row in rows}), 15)
            self.assertTrue(all(row["response"] == "" for row in rows))
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["status_counts"], {"dry_run": 15})
            self.assertIsNotNone(manifest["completed_utc"])
            with self.assertRaises(FileExistsError):
                run_simulation(self.prompts, "Policy", {"openai": "test"}, output, dry_run=True)

    def test_live_exports_full_text_and_continues_after_error(self):
        long_text = 'Line one, with "quotes"\n' + "Long answer " * 100
        with tempfile.TemporaryDirectory() as folder, patch("simulation.generate") as api:
            api.side_effect = [RuntimeError("request failed"), sample_result(long_text), sample_result(status="incomplete")]
            output = Path(folder) / "run"
            counts = run_simulation(self.prompts[:3], "Policy", {"openai": "test"}, output,
                                    clients={"openai": Mock()})
            self.assertEqual(counts, {"error": 1, "success": 1, "incomplete": 1})
            self.assertEqual(api.call_count, 3)
            records = [json.loads(line) for line in (output / "responses.jsonl").read_text().splitlines()]
            self.assertEqual(records[1]["response"], long_text)
            self.assertEqual(records[1]["raw_response"], {"content": long_text})
            with (output / "responses.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[1]["response"], long_text)
            self.assertEqual(rows[0]["status"], "error")
            self.assertTrue(rows[0]["error"])

    def test_repetitions_and_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            orders = []
            for name in ("a", "b"):
                output = Path(folder) / name
                run_simulation(self.prompts[:2], "Policy", {"openai": ""}, output,
                               dry_run=True, repetitions=2, seed=7)
                records = [json.loads(x) for x in (output / "responses.jsonl").read_text().splitlines()]
                orders.append([(r["scenario_id"], r["repetition"]) for r in records])
            self.assertEqual(orders[0], orders[1])
            self.assertEqual(len(set(orders[0])), 4)

    def test_completed_rows_survive_interrupt(self):
        with tempfile.TemporaryDirectory() as folder, patch("simulation.generate") as api:
            output = Path(folder) / "run"
            api.side_effect = [sample_result(), KeyboardInterrupt()]
            with self.assertRaises(KeyboardInterrupt):
                run_simulation(self.prompts[:2], "Policy", {"openai": "test"}, output,
                               clients={"openai": Mock()})
            records = (output / "responses.jsonl").read_text().splitlines()
            self.assertEqual(len(records), 1)
            self.assertIsNone(json.loads((output / "manifest.json").read_text())["completed_utc"])

    def test_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            for kwargs in ({"repetitions": 0}, {"max_tokens": 10}, {"timeout": float("nan")}):
                with self.assertRaises(ValueError):
                    run_simulation(self.prompts, "Policy", {"openai": "test"}, Path(folder) / "run", **kwargs)
            with self.assertRaises(ValueError):
                run_simulation(self.prompts, "", {"openai": "test"}, Path(folder) / "run")
            with self.assertRaises(ValueError):
                run_simulation(self.prompts, "Policy", {"openai": "test"}, Path(folder) / "run")
        for value in ("nan", "inf", "-1", "0"):
            with self.assertRaises(Exception):
                positive_float(value)

    def test_errors_redact_keys(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "private-key"}):
            self.assertNotIn("private-key", redact_error(ValueError("invalid private-key")))


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.messages = [{"role": "system", "content": "Policy"}, {"role": "user", "content": "Question"}]

    def test_openai_request_and_incomplete_response(self):
        client = Mock()
        response = Mock(output_text="Partial text")
        response.model_dump.return_value = {"status": "incomplete", "model": "snapshot", "id": "r1",
            "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {"input_tokens": 12, "output_tokens": 20}}
        client.responses.create.return_value = response
        result = generate("openai", client, "test", self.messages, 1024)
        self.assertEqual(result.status, "incomplete")
        self.assertEqual(result.resolved_model, "snapshot")
        client.responses.create.assert_called_once_with(model="test", instructions="Policy",
            input="Question", max_output_tokens=1024, store=False)

    def test_anthropic_joins_text_and_retains_usage(self):
        client = Mock()
        client.messages.create.return_value.model_dump.return_value = {
            "stop_reason": "end_turn", "model": "snapshot", "content": [
                {"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": "A"},
                {"type": "text", "text": "B"}], "usage": {"input_tokens": 12, "output_tokens": 3}}
        result = generate("anthropic", client, "test", self.messages, 1024)
        self.assertEqual(result.text, "A\nB")
        self.assertEqual(result.status, "success")
        self.assertEqual(result.input_tokens, 12)
        client.messages.create.assert_called_once_with(model="test", system="Policy",
            messages=[{"role": "user", "content": "Question"}], max_tokens=1024)

    def test_gemini_filters_thoughts_and_records_block(self):
        class Config:
            model_fields = {"automatic_continuation": None}

            def __init__(self, **kwargs):
                self.values = kwargs

        types = SimpleNamespace(GenerateContentConfig=Config)
        genai = SimpleNamespace(types=types)
        modules = {"google": SimpleNamespace(genai=genai), "google.genai": genai}
        client = Mock()
        client.models.generate_content.return_value.model_dump.return_value = {
            "candidates": [{"finish_reason": "STOP", "content": {"parts": [
                {"thought": True, "text": "hidden"}, {"text": "Visible"}]}}],
            "model_version": "snapshot", "usage_metadata": {"prompt_token_count": 5}}
        with patch.dict("sys.modules", modules):
            result = generate("gemini", client, "test", self.messages, 1024)
            self.assertEqual(result.text, "Visible")
            self.assertEqual(result.status, "success")
            self.assertFalse(client.models.generate_content.call_args.kwargs["config"].values["automatic_continuation"])
            client.models.generate_content.return_value.model_dump.return_value = {
                "prompt_feedback": {"block_reason": "SAFETY"}}
            self.assertEqual(generate("gemini", client, "test", self.messages, 1024).status, "blocked")

    def test_openai_client_disables_sdk_retries(self):
        constructor = Mock()
        with patch.dict("sys.modules", {"openai": SimpleNamespace(OpenAI=constructor)}):
            create_client("openai", "key", 60)
        constructor.assert_called_once_with(api_key="key", timeout=60, max_retries=0)


if __name__ == "__main__":
    unittest.main()
