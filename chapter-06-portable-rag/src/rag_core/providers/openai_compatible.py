from __future__ import annotations

from openai import OpenAI


class OpenAICompatibleChatModel:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float | None = None,
        max_tokens: int = 700,
    ) -> None:
        self.client = OpenAI(base_url=base_url, api_key=api_key or "not-needed")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, messages: list[dict[str, str]]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            **({"temperature": self.temperature} if self.temperature is not None else {}),
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ""
