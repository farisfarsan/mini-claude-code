"""Provider-agnostic LLM backend.

The agent loop should not care which company's model it's talking to. This
module defines one small interface — `LLMClient` — and a concrete subclass per
provider. The loop only ever calls `.create()`; swapping providers is a CLI flag.

Both supported providers speak the OpenAI chat-completions wire format (Groq
exposes an OpenAI-compatible endpoint), so the same SDK and the same tool
schemas work for both — the only differences are the base URL, the API key, the
model name, and pricing. A provider that used a different format (e.g. Anthropic)
would translate requests/responses inside its own subclass, leaving the loop
untouched.
"""

import os
from abc import ABC, abstractmethod

from openai import OpenAI


class LLMClient(ABC):
    """Base class wrapping an OpenAI-compatible chat-completions backend."""

    provider = "base"

    def __init__(
        self,
        model: str,
        price_input_per_1m: float,
        price_output_per_1m: float,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.model = model
        self.price_input_per_1m = price_input_per_1m
        self.price_output_per_1m = price_output_per_1m
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def create(self, **kwargs):
        """Forward to chat.completions.create, injecting this provider's model.
        Tool schemas and messages pass straight through unchanged."""
        return self._client.chat.completions.create(model=self.model, **kwargs)

    @abstractmethod
    def describe(self) -> str:
        """Human-readable 'provider · model' label, shown at startup."""


class OpenAIClient(LLMClient):
    provider = "openai"

    def __init__(self):
        super().__init__(
            os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            price_input_per_1m=0.15,
            price_output_per_1m=0.60,
        )

    def describe(self) -> str:
        return f"OpenAI · {self.model}"


class GroqClient(LLMClient):
    provider = "groq"
    BASE_URL = "https://api.groq.com/openai/v1"  # Groq's OpenAI-compatible endpoint

    def __init__(self):
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError(
                "GROQ_API_KEY is not set — add it to your .env to use --provider groq."
            )
        # Default to gpt-oss-120b: it follows the OpenAI tool-call format
        # reliably, whereas some Groq-hosted models emit malformed tool calls.
        # Pricing is approximate; override the model with GROQ_MODEL if needed.
        super().__init__(
            os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            price_input_per_1m=0.15,
            price_output_per_1m=0.75,
            api_key=key,
            base_url=self.BASE_URL,
        )

    def describe(self) -> str:
        return f"Groq · {self.model}"


_PROVIDERS = {"openai": OpenAIClient, "groq": GroqClient}

_active: LLMClient | None = None


def configure(provider: str) -> LLMClient:
    """Pick the active provider (called once at startup from the --provider flag).
    Constructs the client now so missing keys fail fast and clearly."""
    global _active
    cls = _PROVIDERS.get((provider or "openai").lower())
    if cls is None:
        choices = ", ".join(sorted(set(_PROVIDERS)))
        raise ValueError(f"Unknown provider '{provider}'. Choose one of: {choices}.")
    _active = cls()
    return _active


def get() -> LLMClient:
    """Return the active client, defaulting to OpenAI if none was configured."""
    global _active
    if _active is None:
        _active = OpenAIClient()
    return _active
