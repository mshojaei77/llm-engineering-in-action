Chapter 04 Ticket Triage

Validated support-ticket triage extractor for Chapter 4 of *LLM Engineering in Action*.

This project turns the chapter exercise into a runnable workflow:

- loads a system prompt from Markdown
- wraps customer input in XML-style delimiters
- uses native structured outputs when available
- falls back to prompt-for-JSON mode when needed
- validates the response with Pydantic
- applies one business-rule repair retry
- logs prompt version, model, raw output, validation result, token usage, latency, and retry count

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Then set `OPENAI_API_KEY` in `.env`.

## Configuration

Default `.env` settings:

```text
OPENAI_MODEL=gpt-5.4-nano
TRIAGE_MODE=native
PROMPT_PATH=prompts/ticket_triage.system.md
LOG_PATH=logs/triage_runs.jsonl
MAX_RETRIES=1
```

`TRIAGE_MODE=native`

- Uses `client.responses.parse(...)` with a Pydantic model.
- Best fit when the provider supports native structured outputs.

`TRIAGE_MODE=json_prompt`

- Prompts for JSON and validates locally with Pydantic.
- Useful for providers that do not support native structured outputs.

## Run

Use the chapter sample input:

```bash
python triage_extractor.py
```

Use a custom file:

```bash
python triage_extractor.py --text-file path\\to\\ticket.txt
```

Use direct text:

```bash
python triage_extractor.py --text "I was charged twice and the export page crashes."
```

## Expected Behavior

The script prints a validated JSON object. The exact values may vary by model, but the output should:

- stay inside the schema
- avoid invented IDs or dates
- obey the `urgent => needs_human=true` business rule
- retry once if validation fails

Each run appends one JSON log line to `logs/triage_runs.jsonl`.

## Project Structure

```text
chapter-04-ticket-triage/
|-- triage_extractor.py
|-- prompts/
|   `-- ticket_triage.system.md
|-- sample_inputs/
|   `-- customer_ticket.txt
|-- requirements.txt
|-- .env.example
|-- .gitignore
`-- README.md
```

## Troubleshooting

If PowerShell blocks virtual environment activation, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

If native structured outputs fail on your provider, switch to:

```text
TRIAGE_MODE=json_prompt
```

If the model returns a schema-valid object that still makes a bad business decision, tighten the prompt or add more business-rule checks in code. Schema validation only guarantees shape.
