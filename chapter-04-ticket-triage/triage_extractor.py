from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class TicketTriage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal["billing", "technical", "sales", "other"]
    priority: Literal["low", "medium", "high", "urgent"]
    summary: str = Field(min_length=1, max_length=200)
    needs_human: bool
    missing_fields: list[str] = Field(
        description="Use an empty list when no required information is missing."
    )


@dataclass
class PromptFile:
    metadata: dict[str, str]
    body: str


@dataclass
class AttemptResult:
    ticket: TicketTriage
    raw_output: str
    usage: dict[str, int | None]


class TriageValidationError(ValueError):
    def __init__(
        self,
        message: str,
        raw_output: str = "",
        usage: dict[str, int | None] | None = None,
    ) -> None:
        super().__init__(message)
        self.raw_output = raw_output
        self.usage = usage or {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }


def load_prompt_file(path: Path) -> PromptFile:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return PromptFile(metadata={}, body=text.strip())

    _, _, remainder = text.partition("---\n")
    frontmatter, separator, body = remainder.partition("\n---\n")
    if not separator:
        return PromptFile(metadata={}, body=text.strip())

    metadata: dict[str, str] = {}
    for line in frontmatter.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        metadata[key.strip()] = value.strip()

    return PromptFile(metadata=metadata, body=body.strip())


def build_user_prompt(customer_message: str) -> str:
    return f"""<customer_message>
{escape(customer_message)}
</customer_message>"""


def build_repair_prompt(
    customer_message: str,
    previous_output: str,
    validation_error: str,
) -> str:
    return f"""<customer_message>
{escape(customer_message)}
</customer_message>

<previous_output>
{escape(previous_output)}
</previous_output>

<validation_error>
{escape(validation_error)}
</validation_error>

Return a corrected object that matches the required schema exactly.
Do not repeat the invalid output."""


def validate_business_rules(ticket: TicketTriage) -> TicketTriage:
    if ticket.priority == "urgent" and not ticket.needs_human:
        raise ValueError("Urgent tickets must set needs_human=true.")
    return ticket


def schema_instruction() -> str:
    schema_json = json.dumps(TicketTriage.model_json_schema(), indent=2)
    return (
        "Return only JSON that matches this schema exactly.\n"
        "Do not include markdown or explanatory text.\n"
        f"{schema_json}"
    )


def extract_usage(response: object) -> dict[str, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {"input_tokens": None, "output_tokens": None, "total_tokens": None}

    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def accumulate_usage(
    total_usage: dict[str, int],
    usage: dict[str, int | None],
) -> None:
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        value = usage.get(key)
        if value is not None:
            total_usage[key] += value


def call_native_mode(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float | None,
) -> AttemptResult:
    response = client.responses.parse(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        text_format=TicketTriage,
        **({"temperature": temperature} if temperature is not None else {}),
    )

    usage = extract_usage(response)
    raw_output = getattr(response, "output_text", "")
    ticket = getattr(response, "output_parsed", None)
    if ticket is None:
        raise TriageValidationError(
            "The provider did not return a parsed structured object.",
            raw_output=raw_output,
            usage=usage,
        )

    try:
        ticket = validate_business_rules(ticket)
    except ValueError as exc:
        raise TriageValidationError(str(exc), raw_output=raw_output, usage=usage) from exc

    return AttemptResult(ticket=ticket, raw_output=raw_output, usage=usage)


def call_json_prompt_mode(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float | None,
) -> AttemptResult:
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": f"{system_prompt}\n\n{schema_instruction()}",
            },
            {"role": "user", "content": user_prompt},
        ],
        **({"temperature": temperature} if temperature is not None else {}),
    )

    usage = extract_usage(response)
    raw_output = getattr(response, "output_text", "")
    try:
        ticket = TicketTriage.model_validate_json(raw_output)
        ticket = validate_business_rules(ticket)
    except (ValidationError, ValueError) as exc:
        raise TriageValidationError(str(exc), raw_output=raw_output, usage=usage) from exc

    return AttemptResult(ticket=ticket, raw_output=raw_output, usage=usage)


def run_attempt(
    client: OpenAI,
    mode: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float | None,
) -> AttemptResult:
    if mode == "native":
        return call_native_mode(client, model, system_prompt, user_prompt, temperature)
    if mode == "json_prompt":
        return call_json_prompt_mode(client, model, system_prompt, user_prompt, temperature)
    raise ValueError(f"Unsupported TRIAGE_MODE: {mode}")


def append_log(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validated support-ticket triage extractor.")
    parser.add_argument(
        "--text-file",
        default="sample_inputs/customer_ticket.txt",
        help="Path to a text file containing the customer message.",
    )
    parser.add_argument(
        "--text",
        help="Customer message text. Overrides --text-file when provided.",
    )
    return parser.parse_args()


def read_customer_message(args: argparse.Namespace) -> str:
    if args.text is not None:
        return args.text.strip()
    return Path(args.text_file).read_text(encoding="utf-8").strip()


def main() -> None:
    load_dotenv()
    args = parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY. Check your .env file.")

    base_url = os.getenv("OPENAI_BASE_URL") or None
    model = os.getenv("OPENAI_MODEL", "gpt-5.4-nano")
    temperature = float(os.environ["OPENAI_TEMPERATURE"]) if os.getenv("OPENAI_TEMPERATURE") else None
    timeout_seconds = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "30"))
    mode = os.getenv("TRIAGE_MODE", "native")
    max_retries = int(os.getenv("MAX_RETRIES", "1"))
    prompt_path = Path(os.getenv("PROMPT_PATH", "prompts/ticket_triage.system.md"))
    log_path = Path(os.getenv("LOG_PATH", "logs/triage_runs.jsonl"))

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_seconds)

    prompt_file = load_prompt_file(prompt_path)
    prompt_name = prompt_file.metadata.get("prompt_name", prompt_path.stem)
    prompt_version = prompt_file.metadata.get("prompt_version", "unknown")
    system_prompt = prompt_file.body

    customer_message = read_customer_message(args)
    user_prompt = build_user_prompt(customer_message)
    total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    raw_output = ""
    validation_result = "failed"
    retries_used = 0
    error_message: str | None = None
    start = time.perf_counter()

    for attempt in range(max_retries + 1):
        try:
            result = run_attempt(
                client=client,
                mode=mode,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
            )
            accumulate_usage(total_usage, result.usage)
            raw_output = result.raw_output
            validation_result = "passed"
            print(result.ticket.model_dump_json(indent=2))
            break
        except TriageValidationError as exc:
            accumulate_usage(total_usage, exc.usage)
            raw_output = exc.raw_output
            error_message = str(exc)
            if attempt >= max_retries:
                print(f"Validation failed after {retries_used} retries: {error_message}")
                break

            retries_used += 1
            user_prompt = build_repair_prompt(
                customer_message=customer_message,
                previous_output=raw_output or "<empty>",
                validation_error=error_message,
            )

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    append_log(
        log_path,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prompt_name": prompt_name,
            "prompt_version": prompt_version,
            "mode": mode,
            "model": model,
            "validation_result": validation_result,
            "raw_output": raw_output,
            "token_usage": total_usage,
            "latency_ms": latency_ms,
            "retry_count": retries_used,
            "error": error_message,
        },
    )


if __name__ == "__main__":
    main()
