Chapter 02 Model Selection Workbench

Small local workbench for Chapter 2 of *LLM Engineering in Action*.

This project helps you turn public leaderboard data into two concrete artifacts:

- a comparison table for candidate models
- a starter model decision record (MDR)

It does not call any provider APIs. You collect public data from leaderboards, model cards, and provider pricing pages, then store that data in local files and generate a repeatable decision draft.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python model_workbench.py
```

Generated files are written to `build/`:

- `build/comparison.md`
- `build/model-decision-record.md`

## Input Files

`scenario.example.json`

- Defines request volume, token assumptions, privacy requirement, context need, cache assumptions, latency ceiling, and whether the team can operate self-hosted GPUs.

`candidates.example.csv`

- Stores one row per model or access mode with quality, latency, price, context, privacy posture, and operational burden.

Replace the example values with your own shortlist from public sources.

## Expected Behavior

The script:

1. Reads the scenario and candidate files.
2. Estimates monthly token cost using the chapter's cost model.
3. Assigns simple latency, cost, and privacy risk buckets.
4. Ranks candidates with a transparent scoring rule.
5. Generates a markdown comparison table and an MDR draft.

## Project Structure

```text
ch2-model-selection-workbench/
|-- model_workbench.py
|-- scenario.example.json
|-- candidates.example.csv
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Troubleshooting

If PowerShell blocks virtual environment activation, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

If the generated ranking looks wrong, inspect the input assumptions first. This project is intentionally simple. It is a decision aid, not an objective benchmark harness.
