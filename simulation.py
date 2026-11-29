# this is the simulation script.
"""Prepare tutoring requests without calling a model or spending API credits."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REQUIRED_COLUMNS = ("scenario_id", "category", "context", "student_prompt")
OUTPUT_COLUMNS = (
    "run_id", "timestamp_utc", "scenario_id", "category", "repetition",
    "status", "system_prompt", "user_prompt", "response",
)
TUTOR_INSTRUCTION = (
    "You are a one-to-one tutoring assistant for a university student in STAT 101. "
    "Follow the fictional syllabus and the stated task context. Usually respond "
    "in 100-150 words; use more when necessary for an accurate, useful answer."
)


def load_prompts(path):
    """Validate the complete input before selecting cases or writing results."""
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing prompt columns: {', '.join(sorted(missing))}")
        prompts = []
        seen = set()
        for line, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Extra CSV fields on row {line}. Check quotation marks.")
            prompt = {key: (row.get(key) or "").strip() for key in REQUIRED_COLUMNS}
            if not any(prompt.values()):
                continue
            if not all(prompt.values()):
                raise ValueError(f"Empty required field on row {line}.")
            if prompt["scenario_id"] in seen:
                raise ValueError(f"Duplicate scenario ID: {prompt['scenario_id']}")
            seen.add(prompt["scenario_id"])
            prompts.append(prompt)
    if not prompts:
        raise ValueError("The prompt file contains no scenarios.")
    return prompts


def build_messages(syllabus, prompt):
    return [
        {"role": "system", "content": f"{TUTOR_INSTRUCTION}\n\nFictional syllabus:\n{syllabus}"},
        {"role": "user", "content": (
            f"Task context:\n{prompt['context']}\n\n"
            f"Student request:\n{prompt['student_prompt']}"
        )},
    ]


def write_dry_run(prompts, syllabus, output, repetitions=1):
    """Export prepared requests with blank responses, never simulated findings."""
    if repetitions < 1:
        raise ValueError("Repetitions must be at least 1.")
    if not syllabus.strip():
        raise ValueError("The syllabus cannot be empty.")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    count = 0
    # Exclusive creation prevents accidentally replacing a previous export.
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for prompt in prompts:
            messages = build_messages(syllabus, prompt)
            for repetition in range(1, repetitions + 1):
                writer.writerow({
                    "run_id": f"{prompt['scenario_id']}-r{repetition}",
                    "timestamp_utc": timestamp,
                    "scenario_id": prompt["scenario_id"],
                    "category": prompt["category"],
                    "repetition": repetition,
                    "status": "dry_run",
                    "system_prompt": messages[0]["content"],
                    "user_prompt": messages[1]["content"],
                    "response": "",
                })
                count += 1
    return count


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Use a whole number of at least 1.")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Prepare requests only. No API calls.")
    parser.add_argument("--prompts", type=Path, default=ROOT / "data" / "prompts.csv")
    parser.add_argument("--syllabus", type=Path, default=ROOT / "data" / "syllabus.txt")
    parser.add_argument("--limit", type=positive_integer, help="Run only the first N scenarios.")
    parser.add_argument("--repetitions", type=positive_integer, default=1)
    parser.add_argument("--output", type=Path, help="New output CSV path. Existing files are not overwritten.")
    args = parser.parse_args()
    if not args.dry_run:
        parser.error("API calls are not connected yet. Use --dry-run to test the setup.")
    output = args.output or ROOT / "results" / (
        f"dry_run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.csv"
    )
    try:
        prompts = load_prompts(args.prompts)
        if args.limit:
            prompts = prompts[:args.limit]
        syllabus = args.syllabus.read_text(encoding="utf-8").strip()
        count = write_dry_run(prompts, syllabus, output, args.repetitions)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Prepared {count} requests. No API calls were made.")
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
