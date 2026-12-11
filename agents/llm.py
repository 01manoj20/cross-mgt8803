"""One place for Claude calls: structured output, streaming, and an on-disk cache.

mode "claude" calls the API and saves every answer; mode "cache" replays saved
answers (no key needed) and fails if one is missing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel

from cross.config import RUNS_DIR

CACHE_DIR = RUNS_DIR / "llm_cache" / "agents"


class MissingCache(RuntimeError):
    pass


class LLM:
    def __init__(self, mode: str, model: str):
        assert mode in ("claude", "cache")
        self.mode, self.model = mode, model
        self.client = None
        self.usage = {"calls": 0, "cached": 0, "input_tokens": 0, "output_tokens": 0,
                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}

    def ask(self, kind: str, key_parts: list[str], system: list[dict], content: list[dict],
            schema: type[BaseModel], max_tokens: int = 16000) -> dict:
        key = hashlib.sha256("\x1f".join([self.model, *key_parts]).encode()).hexdigest()[:20]
        path: Path = CACHE_DIR / kind / f"{key}.json"
        if path.exists():
            data = json.loads(path.read_text())
            self.usage["cached"] += 1
            return data["output"]
        if self.mode == "cache":
            raise MissingCache(f"no saved {kind} answer for this input; run once with Claude")
        if self.client is None:
            import anthropic
            self.client = anthropic.Anthropic()
        with self.client.messages.stream(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_format=schema,
        ) as stream:
            msg = stream.get_final_message()
        if msg.stop_reason in ("refusal", "max_tokens") or msg.parsed_output is None:
            raise RuntimeError(f"{kind}: no usable output (stop_reason={msg.stop_reason})")
        u = msg.usage
        usage = {k: getattr(u, k, 0) or 0 for k in
                 ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
        for k, v in usage.items():
            self.usage[k] += v
        self.usage["calls"] += 1
        out = msg.parsed_output.model_dump()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": self.model, "usage": usage, "output": out}, indent=2))
        return out
