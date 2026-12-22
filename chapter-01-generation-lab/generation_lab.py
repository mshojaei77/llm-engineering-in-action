import math
import os
import random

from dotenv import load_dotenv
import tiktoken


PROMPTS = [
    "The sky is",
    "Explain why long prompts can make LLM applications slower and more expensive.",
    "getCustomerInvoiceById",
    '{"customer_id": "cus_123", "include_invoices": true}',
]

TOY_LOGITS = {
    " blue": 6.0,
    " gray": 4.1,
    " falling": 2.7,
    " expensive": 1.2,
    ".": 0.8,
}


def softmax(logits, temperature):
    if temperature <= 0:
        raise ValueError("temperature must be greater than 0 for sampling")

    scaled = {token: score / temperature for token, score in logits.items()}
    highest = max(scaled.values())
    exp_scores = {token: math.exp(score - highest) for token, score in scaled.items()}
    total = sum(exp_scores.values())
    return {token: score / total for token, score in exp_scores.items()}


def sample_token(probabilities):
    threshold = random.random()
    cumulative = 0.0
    for token, probability in sorted(probabilities.items(), key=lambda item: item[1], reverse=True):
        cumulative += probability
        if threshold <= cumulative:
            return token
    return next(reversed(probabilities))


def show_tokenization(encoding):
    print("TOKENIZATION")
    for text in PROMPTS:
        token_ids = encoding.encode(text)
        pieces = [encoding.decode([token_id]) for token_id in token_ids]
        print(f"\nText: {text}")
        print(f"Token count: {len(token_ids)}")
        print(f"Pieces: {pieces}")


def show_sampling():
    print("\nSAMPLING FROM TOY LOGITS")
    for temperature in [0.2, 0.7, 1.2]:
        probabilities = softmax(TOY_LOGITS, temperature)
        samples = [sample_token(probabilities) for _ in range(12)]

        print(f"\nTemperature: {temperature}")
        for token, probability in sorted(probabilities.items(), key=lambda item: item[1], reverse=True):
            print(f"{token!r}: {probability:.3f}")
        print(f"Samples: {samples}")


def main():
    load_dotenv()
    encoding_name = os.getenv("TOKENIZER_ENCODING", "cl100k_base")
    encoding = tiktoken.get_encoding(encoding_name)

    print(f"Encoding: {encoding_name}")
    show_tokenization(encoding)
    show_sampling()


if __name__ == "__main__":
    main()
