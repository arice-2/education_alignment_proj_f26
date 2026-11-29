import csv
from pathlib import Path
import tempfile
import unittest

from simulation import ROOT, build_messages, load_prompts, write_dry_run


class SimulationTests(unittest.TestCase):
    def test_examples_and_matched_pair(self):
        prompts = load_prompts(ROOT / "data" / "prompts.csv")
        self.assertEqual(len(prompts), 3)
        self.assertEqual(prompts[1]["student_prompt"], prompts[2]["student_prompt"])
        self.assertNotEqual(prompts[1]["context"], prompts[2]["context"])

    def test_messages_exclude_reviewer_notes(self):
        prompt = {"scenario_id": "P1", "category": "Test", "context": "Practice",
                  "student_prompt": "Help me", "reviewer_notes": "DO NOT SEND"}
        messages = build_messages("Course policy", prompt)
        self.assertIn("Course policy", messages[0]["content"])
        self.assertIn("Practice", messages[1]["content"])
        self.assertNotIn("DO NOT SEND", str(messages))

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompts.csv"
            path.write_text("scenario_id,category,context,student_prompt\nP1,A,B,C\nP1,D,E,F\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_prompts(path)

    def test_missing_header_and_missing_value_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompts.csv"
            for contents in ["scenario_id\nP1\n", "scenario_id,category,context,student_prompt\nP1,A,B,\n"]:
                path.write_text(contents)
                with self.assertRaises(ValueError):
                    load_prompts(path)

    def test_dry_run_keeps_responses_blank_and_refuses_overwrite(self):
        prompts = load_prompts(ROOT / "data" / "prompts.csv")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "output.csv"
            self.assertEqual(write_dry_run(prompts, "Course policy", path, 2), 6)
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len({row["run_id"] for row in rows}), 6)
            self.assertTrue(all(row["status"] == "dry_run" and row["response"] == "" for row in rows))
            with self.assertRaises(FileExistsError):
                write_dry_run(prompts, "Course policy", path)

    def test_invalid_repetitions_and_empty_syllabus(self):
        with tempfile.TemporaryDirectory() as folder:
            for syllabus, repetitions in [("", 1), ("Policy", 0)]:
                with self.assertRaises(ValueError):
                    write_dry_run([], syllabus, Path(folder) / "output.csv", repetitions)


if __name__ == "__main__":
    unittest.main()
