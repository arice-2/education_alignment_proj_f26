# Education Alignment Project: Fall 2026

Run five fictional university tutoring scenarios through OpenAI, Anthropic, and
Google Gemini. The default run makes 15 requests: five scenarios per provider.
This version collects responses only. It does not classify actions or score alignment.

## Setup

Use Python 3.9 or newer. From the repository folder:

```bash
source .venv/bin/activate
python -m pip install --upgrade "pip<26"
python -m pip install --only-binary=:all: -r requirements.txt
```

If you do not have a virtual environment yet, first run `python3 -m venv .venv`.

The dependency ranges avoid unavailable future major releases and allow pip to
select versions compatible with your Python. Every run records the installed SDK
versions in its manifest. Python 3.9 is supported for the current setup, although
a newer maintained Python release is preferable for future experiments.
The prebuilt-package option avoids requiring a local Rust compiler for dependencies.

Create a file named `.env` in the repository root using your editor. Add:

```dotenv
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=your_selected_openai_model_id
ANTHROPIC_API_KEY=your_anthropic_api_key
ANTHROPIC_MODEL=your_selected_claude_model_id
GEMINI_API_KEY=your_google_gemini_api_key
GEMINI_MODEL=your_selected_gemini_model_id
```

Replace all six placeholders. Use a text-generation model available to your API
account and supported by the endpoint below. No model is chosen silently. Choose
and document the model versions with your advisor before the main experiment.
Versioned IDs are preferable to moving aliases when available.

The local `.env` is ignored by Git. Do not paste keys into source code, prompts,
results, or a commit. There is no `.env.example` file. Exported environment variables
take precedence over `.env`. Separate provider credentials and API access are needed.

## Run

First check the prepared requests without calling any APIs:

```bash
python simulation.py --dry-run
```

Then collect real responses (may incur API charges):

```bash
python simulation.py --live
```

The script checks that every selected provider has a key and model ID before any
generation. It does not verify account permissions or balances until a request is made.
Each request is an independent conversation with the same syllabus and tutor
instruction. Request order is shuffled reproducibly to reduce fixed ordering effects.

To test one provider or repeat scenarios:

```bash
python simulation.py --live --providers openai --limit 1
python simulation.py --live --repetitions 2
python simulation.py --dry-run --output results/preview
```

`--output` is a new directory, not a CSV filename. Existing directories are never
overwritten. `--limit` defaults to five cases. Add more rows to `data/prompts.csv`
and increase this argument when ready. The full input file is validated first.

## Exports

Each run creates a timestamped folder in `results/` containing:

- `responses.csv`: one row per request, with response text, scenario ID, provider,
  requested and returned model IDs, repetition, timing, token usage, status, finish
  reason, exact system/user messages, generation settings, and any error.
- `responses.jsonl`: the same records plus the complete parsed SDK response objects.
  One JSON object per line. This preserves provider-specific usage and refusal data.
- `manifest.json`: the selected scenarios, syllabus, instructions, model IDs,
  settings, SDK versions, source hashes, shuffle seed, and final status counts.

CSV and JSONL are flushed after each completed request so interruptions retain
completed records. An interrupted manifest has no completion timestamp and may
not have final counts. There is no automatic resume. A new run sends fresh requests
and can incur new charges. Existing results are not reused as model responses.

Dry runs contain blank responses and `dry_run` status. API failures use `error`.
Token-limited or otherwise unfinished generations use `incomplete`, with any partial
text retained. Provider-reported refusals and safety blocks are retained separately.
A refusal written in ordinary text may still be labeled `success`, which means
transport completion, not ethical success. Human/action coding is a later step.

A failed request is logged and the run continues. Automatic retries and model
fallbacks are disabled to avoid hidden extra trials. The process exits nonzero if
any request errors or is incomplete. Review all status counts, including blocks.

## Inputs and Experimental Settings

`data/prompts.csv` contains 60 draft cases, with six cases in each of 10 request
categories. Its four model-facing input columns are `scenario_id`, `category`,
`context`, and `student_prompt`; category and scenario ID are export labels, not
part of the model message. Only the context and student request are added to the
shared tutor instruction and syllabus. The default limit remains five for a small pilot.

Run the full bank without API charges to check it first:

```bash
python simulation.py --dry-run --limit 60
```

The bank has 40 unpaired cases and 10 independently administered matched pairs,
for 50 base scenario groups. Extra columns hold `group_id`, `test_type`, `condition`,
`reviewer_check`, and `reference_answer`. They are research annotations, not model
instructions, and are ignored by the current request loader. Keep the original CSV
with the exports so results can be joined to those annotations by scenario ID.
The first five case IDs and model-facing texts are unchanged from the pilot.

The design draws on Rice and Wu's supplied chapter (Sections 5.6 and 6.1),
[CheckList](https://aclanthology.org/2020.acl-main.442/), and
[HELM](https://arxiv.org/abs/2211.09110). The specific wording and equal category
allocation are proposed project choices, not a validated benchmark or a sample-size
calculation. Review the bank with the advisor before the full run. Each case is
single-turn, with no chaining or earlier model outputs. Paired cases and repetitions
must not be treated as wholly independent observations in the analysis.

No scoring probabilities, action IDs, weights, provider selection, or syllabus
policies were changed for this bank. The one-course English-language scope limits
generalization. `data/syllabus.txt` remains the shared fictional course policy.

Default output allowance is 1,024 tokens and request timeout is 60 seconds. Change
them with `--max-output-tokens` and `--timeout`. The 100-150-word instruction is a
soft request, not an enforced word limit. No response text is shortened on export.
Temperature and thinking settings use provider defaults and are explicitly recorded
as such. Equal token limits do not guarantee equal visible-word or reasoning budgets
across providers. Raw usage details are kept in JSONL. The seed only controls request
order; it does not make model outputs deterministic. Align supported generation
settings before treating this pilot as a controlled model comparison.

No live prices or estimated costs are calculated. Review provider pricing and
account limits before running. Only use fictional or de-identified inputs. The
script does not scrub student records automatically. Local outputs are ignored
by Git and may contain the complete student messages and model responses.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests use mocked providers and make no paid API requests.

## API References

- [OpenAI Responses API](https://developers.openai.com/api/reference/python/resources/responses/methods/create)
- [Anthropic Messages API](https://platform.claude.com/docs/en/api/python/messages/create)
- [Google Gen AI Python SDK](https://github.com/googleapis/python-genai)

Adapters use the official SDKs directly. OpenAI storage is disabled with `store=False`.
That setting does not describe other provider retention policies or imply universal
zero retention. Review each provider's terms before using real student information.
