"""A minimal OpenAI-compatible chat client (stdlib only), shared by the data generator and the eval."""

import json
import time
import urllib.error
import urllib.request

from datetool import CLOSE, run, with_rule


def no_thinking(base_url: str) -> dict | None:
    """Request fields that turn a reasoning model's thinking off, in the dialect of the provider at base_url."""
    if "api.mistral.ai" in base_url:
        return None  # Mistral's medium and small models do not think; its API refuses unknown fields
    if "openrouter.ai" in base_url or "router.huggingface.co" in base_url:
        return {"reasoning": {"enabled": False}}
    return {"chat_template_kwargs": {"thinking": False}}


def chat(base_url: str, model: str, messages: list[dict], api_key: str, *, seed: int = 0, max_tokens: int = 1024,
         temperature: float = 0.0, retries: int = 8, extra: dict | None = None) -> tuple[str, dict]:
    """(reply text, usage) for one chat completion; retries overload and server errors with backoff.

    `extra` is merged into the request body, e.g. {"chat_template_kwargs": {"thinking": False}}.
    """
    seed_field = "random_seed" if "api.mistral.ai" in base_url else "seed"  # Mistral refuses unknown fields
    fields = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
              seed_field: seed}
    if "api.openai.com" in base_url:  # OpenAI's reasoning models take max_completion_tokens and no temperature
        fields = {"model": model, "messages": messages, "max_completion_tokens": max_tokens, "seed": seed}
    body = json.dumps({**fields, **(extra or {})}).encode()
    req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.load(resp)
                return data["choices"][0]["message"].get("content") or "", data.get("usage") or {}
        except (urllib.error.URLError, TimeoutError) as err:
            if isinstance(err, urllib.error.HTTPError) and err.code < 500 and err.code != 429:
                raise RuntimeError(f"HTTP {err.code}: {err.read()[:300]!r}") from err
            if attempt == retries - 1:
                raise
            time.sleep(min(60, 2 ** attempt))
    raise AssertionError("unreachable")


def chat_with_dates(base_url: str, model: str, messages: list[dict], api_key: str, *, seed: int = 0,
                    max_tokens: int = 1024, temperature: float = 0.0) -> tuple[str, dict]:
    """(reply, usage) where every date call the model writes is run by the date tool before it continues.

    The system prompt gains datetool.RULE, so the model is told the tool exists exactly as in training.

    Each step continues the assistant turn so far (vLLM's continue_final_message) and stops at the closing tag.
    """
    usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def complete(msgs: list[dict], prefix: str) -> str:
        extra = {"stop": [CLOSE]}
        if prefix:
            msgs = msgs + [{"role": "assistant", "content": prefix}]
            extra |= {"continue_final_message": True, "add_generation_prompt": False}
        text, u = chat(base_url, model, msgs, api_key, seed=seed, temperature=temperature,
                       max_tokens=max(64, max_tokens - usage["completion_tokens"]), extra=extra)
        for k in usage:
            usage[k] += u.get(k, 0)
        return text

    reply, calls = run(complete, with_rule(messages))
    usage["date_calls"] = calls
    return reply, usage
