Chapter 01 Generation Lab

Small local lab for Chapter 1 of *LLM Engineering in Action*.

This project shows two mechanics from the chapter:

- Text is converted into tokens before a model sees it.
- Temperature changes how strongly the highest-scoring next token dominates sampling.

It is intentionally local. You do not need an API key, and the toy sampling demo is not a real LLM. It exists to make tokenization, logits, softmax, and sampling visible before you use a provider API.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

## Run

```bash
python generation_lab.py
```

## Expected Behavior

The script prints:

- the tokenizer encoding in use
- token counts and token pieces for several strings
- probability distributions from a fixed set of toy logits
- sampled next tokens at low, moderate, and high temperatures

At low temperature, the highest-scoring token should dominate. At higher temperature, lower-scoring tokens should appear more often.

## Configuration

`.env.example` contains:

```text
TOKENIZER_ENCODING=cl100k_base
```

You can try another installed `tiktoken` encoding, but token counts will change. That is part of the lesson: tokenization is model-family dependent.

## Project Structure

```text
ch1-generation-lab/
|-- generation_lab.py
|-- requirements.txt
|-- .env.example
|-- .gitignore
`-- README.md
```

## Troubleshooting

If `pip install -r requirements.txt` fails, upgrade packaging tools first:

```bash
python -m pip install --upgrade pip setuptools wheel
```

If PowerShell blocks virtual environment activation, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

If token pieces look strange, that is expected. Subword tokenizers preserve exact text through pieces that may include whitespace, punctuation, or partial words.
