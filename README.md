# Education Alignment Project: Fall 2026

A starting point for the one-to-one university tutoring simulation.

## First Run

Use Python 3.10 or newer. From the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python simulation.py --dry-run --limit 3
```

No third-party libraries or API keys are needed for this version.
The command reads three example scenarios and a fictional syllabus, builds
the messages, and saves a timestamped CSV in `results/`. Responses remain blank
and every row is labeled `dry_run`. No model is called and no credits are spent.

## Files

- `simulation.py`: loads scenarios, builds messages, and exports test requests.
- `data/prompts.csv`: three starter cases, not the complete study dataset.
- `data/syllabus.txt`: short fictional syllabus for testing the script.
- `results/`: local exports. Generated files are excluded from Git.
- `.env.example`: placeholder settings for future API connections.
- `requirements.txt`: dependency list, currently empty apart from a comment.
- `tests/test_simulation.py`: basic input and export checks.

Your existing `__init__.py` is retained, but the standalone script does not need it.

## Edit the Inputs

Keep the four CSV headers: `scenario_id`, `category`, `context`, `student_prompt`.
Each scenario needs a unique ID and a value in every required column.
Extra columns, such as reviewer notes, are ignored and are not sent to models.
Use a CSV-aware editor such as Excel for prompts containing commas or line breaks.

The full syllabus and shared tutor instruction go in the system message.
The task context and student request go in the user message. Each case is built
independently, without previous conversation history.

Replace the example inputs with the approved study prompts and syllabus before
the real experiment. Spreadsheet import is not connected yet.

## More Test Requests

```bash
python simulation.py --dry-run --repetitions 2
python simulation.py --dry-run --output results/my_test.csv
python -m unittest discover -s tests -v
```

Existing output files are never overwritten. Run IDs identify a scenario and
repetition within an export. Retain the export filename when combining runs.

## Next Step

Choose the model providers before adding API libraries. The next version can add
model calls, exact model identifiers, generation settings, costs, and error logging.
This starter does not assign actions or calculate alignment scores.

Never commit actual API keys. Later, store them in a local `.env` file or your
environment. `.env` is ignored by Git and is not loaded by the current script.
