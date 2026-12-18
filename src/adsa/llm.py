"""Optional LLM narrative enhancer (Gemini / OpenAI) with deterministic fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


def _load_dotenv_if_present() -> None:
    """Load key=value pairs from .env in CWD or project root without extra dependencies."""
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    seen: set[Path] = set()
    for env_path in candidates:
        resolved = env_path.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        for raw_line in resolved.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


@dataclass
class LLMConfig:
    provider: Literal["none", "gemini", "openai"] = "none"
    api_key: str | None = None
    model: str | None = None

    @classmethod
    def from_env(cls) -> "LLMConfig":
        _load_dotenv_if_present()
        if os.getenv("GEMINI_API_KEY"):
            return cls(
                provider="gemini",
                api_key=os.getenv("GEMINI_API_KEY"),
                model=os.getenv("ADSA_GEMINI_MODEL", "gemini-2.5-flash"),
            )
        if os.getenv("OPENAI_API_KEY"):
            return cls(
                provider="openai",
                api_key=os.getenv("OPENAI_API_KEY"),
                model=os.getenv("ADSA_OPENAI_MODEL", "gpt-4o-mini"),
            )
        return cls(provider="none")

    @property
    def is_enabled(self) -> bool:
        return self.provider != "none" and bool(self.api_key)


def generate_llm_text(prompt: str, config: LLMConfig | None, max_tokens: int = 450) -> str | None:
    """Generate concise narrative text via Gemini or OpenAI, returning None on failure or disabled."""
    if config is None or not config.is_enabled:
        return None

    try:
        if config.provider == "gemini":
            from google import genai  # type: ignore

            client = genai.Client(api_key=config.api_key)
            model_name = config.model or "gemini-2.5-flash"
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            text = getattr(resp, "text", None)
            return text.strip() if text else None

        if config.provider == "openai":
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=config.api_key)
            model_name = config.model or "gpt-4o-mini"
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a concise senior data scientist. Stick strictly to the numbers "
                            "and facts provided. Never invent metrics."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=0.2,
            )
            content = resp.choices[0].message.content
            return content.strip() if content else None
    except Exception:
        # Always degrade gracefully to deterministic narrative
        return None

    return None
