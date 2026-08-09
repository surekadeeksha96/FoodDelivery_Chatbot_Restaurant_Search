"""
Thin LLM client wrapper.

Uses the OpenAI-compatible pattern (base_url + api_key) so it's a drop-in
swap for whichever gateway is configured. The API key is always read from
the environment (never hard-coded) -- see config.LLM_API_KEY_ENV_VAR for
which variable name is expected.
"""
import json
import os
from typing import Optional

from openai import OpenAI

from . import config


class LLMClient:
    def __init__(self, model: Optional[str] = None):
        self.model = model or config.LLM_MODEL
        api_key = os.environ.get(config.LLM_API_KEY_ENV_VAR)
        if not api_key:
            raise RuntimeError(
                f"Set the {config.LLM_API_KEY_ENV_VAR} environment variable "
                "before instantiating LLMClient (see .env.example)."
            )
        self._client = OpenAI(base_url=config.LLM_BASE_URL, api_key=api_key)

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict:
        """Call the LLM and parse a JSON object back. Raises on malformed output."""
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
        )
        raw = resp.choices[0].message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(raw)

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()
