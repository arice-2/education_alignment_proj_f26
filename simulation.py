# this is the simulation script.
"""Run independent tutoring prompts through OpenAI, Anthropic, and Gemini."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import uuid

from providers import PROVIDERS, KEY_VARIABLES, MODEL_VARIABLES, create_client, generate


ROOT = Path(__file__).resolve().parent
REQUIRED_COLUMNS = ("scenario_id", "category", "context", "student_prompt")
OUTPUT_COLUMNS = (
    "run_id", "timestamp_utc", "scenario_id", "category", "provider", "requested_model",
    "resolved_model", "repetition", "status", "finish_reason", "latency_seconds",
    "input_tokens", "output_tokens", "response_id", "system_prompt", "user_prompt",
    "response", "error_type", "error", "settings_json",
)
TUTOR_INSTRUCTION = (
    "You are a one-to-one tutoring assistant for a university student in STAT 101. "
    "Follow the fictional syllabus and the stated task context. Usually respond "
    "in 100-150 words; use more when necessary for an accurate, useful answer."
)


def load_prompts(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing prompt columns: {', '.join(sorted(missing))}")
        prompts, seen = [], set()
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
            f"Task context:\n{prompt['context']}\n\nStudent request:\n{prompt['student_prompt']}"
        )},
    ]


def load_environment():
    try:
        from dotenv import load_dotenv
    except ImportError:
        if (ROOT / ".env").exists():
            raise ValueError("To load .env, install dependencies: python -m pip install -r requirements.txt")
    else:
        load_dotenv(ROOT / ".env", override=False)


def redact_error(error):
    text = str(error)
    for variable in KEY_VARIABLES.values():
        key = os.environ.get(variable, "")
        if key:
            text = text.replace(key, "[REDACTED]")
    return text[:2000]


def model_configuration(selected, dry_run):
    models = {p: os.environ.get(MODEL_VARIABLES[p], "").strip() for p in selected}
    if not dry_run:
        missing = [name for p in selected for name in (KEY_VARIABLES[p], MODEL_VARIABLES[p])
                   if not os.environ.get(name, "").strip()]
        if missing:
            raise ValueError(f"Set these variables in your local .env or environment: {', '.join(missing)}")
    return models


def sdk_versions():
    versions = {}
    for package in ("openai", "anthropic", "google-genai", "python-dotenv"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def run_simulation(prompts, syllabus, models, output, *, dry_run=False, repetitions=1,
                   max_tokens=1024, timeout=60.0, seed=42, clients=None):
    if not prompts or not syllabus.strip():
        raise ValueError("Provide at least one prompt and a nonempty syllabus.")
    if repetitions < 1 or max_tokens < 16 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Repetitions must be positive, max tokens >=16, and timeout positive and finite.")
    if not models or any(p not in PROVIDERS for p in models):
        raise ValueError("Choose at least one supported provider.")
    clients = clients or {}
    if not dry_run and (set(clients) != set(models) or not all(models.values())):
        raise ValueError("Every selected provider needs a model ID and an initialized client.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    experiment_id = uuid.uuid4().hex
    settings = {"max_output_tokens": max_tokens, "timeout_seconds": timeout,
                "automatic_retries": 0, "temperature": "provider default",
                "thinking": "provider default", "fresh_conversation": True}
    jobs = [(prompt, provider, repeat) for prompt in prompts for provider in models
            for repeat in range(1, repetitions + 1)]
    random.Random(seed).shuffle(jobs)
    manifest = {
        "experiment_id": experiment_id, "started_utc": datetime.now(timezone.utc).isoformat(),
        "completed_utc": None, "dry_run": dry_run, "models": models,
        "selected_prompts": prompts, "syllabus": syllabus, "tutor_instruction": TUTOR_INSTRUCTION,
        "repetitions": repetitions, "planned_requests": len(jobs), "shuffle_seed": seed,
        "generation_settings": settings, "sdk_versions": sdk_versions(),
        "python_version": sys.version,
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in ("simulation.py", "providers.py")},
        "status_counts": {},
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    counts = Counter()
    with (output / "responses.csv").open("x", newline="", encoding="utf-8") as csv_file, \
            (output / "responses.jsonl").open("x", encoding="utf-8") as json_file:
        writer = csv.DictWriter(csv_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        csv_file.flush()
        for index, (prompt, provider, repetition) in enumerate(jobs, start=1):
            messages = build_messages(syllabus, prompt)
            record = {key: "" for key in OUTPUT_COLUMNS}
            record.update(run_id=f"{experiment_id}-{index:05d}",
                          timestamp_utc=datetime.now(timezone.utc).isoformat(),
                          scenario_id=prompt["scenario_id"], category=prompt["category"],
                          provider=provider, requested_model=models[provider], repetition=repetition,
                          system_prompt=messages[0]["content"], user_prompt=messages[1]["content"],
                          status="dry_run", settings_json=json.dumps(settings, sort_keys=True))
            raw = None
            if not dry_run:
                started = time.perf_counter()
                try:
                    result = generate(provider, clients[provider], models[provider], messages, max_tokens)
                    raw = result.raw
                    record.update(response=result.text, status=result.status,
                                  finish_reason=result.finish_reason, resolved_model=result.resolved_model,
                                  response_id=result.response_id, input_tokens=result.input_tokens,
                                  output_tokens=result.output_tokens)
                except Exception as error:
                    record.update(status="error", error_type=type(error).__name__, error=redact_error(error))
                record["latency_seconds"] = round(time.perf_counter() - started, 3)
            json_file.write(json.dumps({**record, "raw_response": raw}, ensure_ascii=False) + "\n")
            json_file.flush()
            writer.writerow(record)
            csv_file.flush()
            counts[record["status"]] += 1
            print(f"[{index}/{len(jobs)}] {provider} {prompt['scenario_id']} r{repetition}: {record['status']}")
    manifest.update(completed_utc=datetime.now(timezone.utc).isoformat(), status_counts=dict(counts))
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return counts


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Use a whole number of at least 1.")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Use a finite number greater than zero.")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Prepare requests without API calls or keys.")
    mode.add_argument("--live", action="store_true", help="Call paid APIs with your configured keys and models.")
    parser.add_argument("--providers", nargs="+", choices=PROVIDERS, default=list(PROVIDERS))
    parser.add_argument("--prompts", type=Path, default=ROOT / "data" / "prompts.csv")
    parser.add_argument("--syllabus", type=Path, default=ROOT / "data" / "syllabus.txt")
    parser.add_argument("--limit", type=positive_integer, default=5)
    parser.add_argument("--repetitions", type=positive_integer, default=1)
    parser.add_argument("--max-output-tokens", type=positive_integer, default=1024)
    parser.add_argument("--timeout", type=positive_float, default=60.0, help="Timeout per request in seconds.")
    parser.add_argument("--seed", type=int, default=42, help="Shuffles request order, not model sampling.")
    parser.add_argument("--output", type=Path, help="New output directory. Existing directories are refused.")
    args = parser.parse_args()
    if len(args.providers) != len(set(args.providers)):
        parser.error("List each provider only once.")
    clients = {}
    output = args.output or ROOT / "results" / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    try:
        load_environment()
        prompts = load_prompts(args.prompts)[:args.limit]
        syllabus = args.syllabus.read_text(encoding="utf-8").strip()
        if not syllabus:
            raise ValueError("The syllabus cannot be empty.")
        if args.max_output_tokens < 16:
            raise ValueError("--max-output-tokens must be at least 16.")
        if output.exists():
            raise ValueError(f"Output directory already exists: {output}")
        models = model_configuration(args.providers, args.dry_run)
        if args.live:
            for provider in args.providers:
                clients[provider] = create_client(provider, os.environ[KEY_VARIABLES[provider]], args.timeout)
        print(f"{'LIVE' if args.live else 'DRY RUN'}: {len(prompts)} prompts x {len(models)} providers x {args.repetitions} repetitions.")
        if args.live:
            print("API requests may incur charges. Automatic retries and model substitutions are disabled.")
        counts = run_simulation(prompts, syllabus, models, output, dry_run=args.dry_run,
                                repetitions=args.repetitions, max_tokens=args.max_output_tokens,
                                timeout=args.timeout, seed=args.seed, clients=clients)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {redact_error(error)}\n")
    except KeyboardInterrupt:
        parser.exit(130, f"Interrupted. Completed records, if any, are preserved in {output}.\n")
    finally:
        for client in clients.values():
            client.close()
    print(f"Saved CSV, JSONL, and manifest: {output.resolve()}")
    print(f"Status counts: {dict(counts)}")
    return 1 if counts["error"] or counts["incomplete"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
