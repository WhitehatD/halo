"""A minimal OpenAI-compatible chat client (stdlib only), shared by the data generator and the eval."""

import json
import time
import urllib.error
import urllib.request

from datetool import (
    CLOSE,
    DateCompletion,
    DateReply,
    run,
    run_with_recovery,
    run_without_dates,
    with_answer_prefix,
    with_rule,
)


def no_thinking(base_url: str) -> dict | None:
    """Request fields that turn a reasoning model's thinking off, in the dialect of the provider at base_url."""
    if "api.mistral.ai" in base_url:
        return None  # Mistral's medium and small models do not think; its API refuses unknown fields
    if "openrouter.ai" in base_url or "router.huggingface.co" in base_url:
        return {"reasoning": {"enabled": False}}
    return {"chat_template_kwargs": {"thinking": False}}


def _chat(base_url: str, model: str, messages: list[dict], api_key: str, *, seed: int, max_tokens: int,
          temperature: float, retries: int = 8, extra: dict | None = None) -> tuple[dict, dict]:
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
            # A 16k-token reply to a long LoCoMo prompt under full batch load can take longer than 5 minutes.
            with urllib.request.urlopen(req, timeout=1800) as resp:
                data = json.load(resp)
                return data["choices"][0], data.get("usage") or {}
        except (urllib.error.URLError, TimeoutError) as err:
            if isinstance(err, urllib.error.HTTPError) and err.code < 500 and err.code != 429:
                raise RuntimeError(f"HTTP {err.code}: {err.read()[:300]!r}") from err
            if attempt == retries - 1:
                raise
            time.sleep(min(60, 2 ** attempt))
    raise AssertionError("unreachable")


def chat(base_url: str, model: str, messages: list[dict], api_key: str, *, seed: int = 0, max_tokens: int = 1024,
         temperature: float = 0.0, retries: int = 8, extra: dict | None = None) -> tuple[str, dict]:
    """Return reply text and usage for one completion, with backoff for overload and server errors."""
    choice, usage = _chat(base_url, model, messages, api_key, seed=seed, max_tokens=max_tokens,
                          temperature=temperature, retries=retries, extra=extra)
    return choice["message"].get("content") or "", usage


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


def _date_completion(base_url: str, model: str, messages: list[dict], api_key: str, *, seed: int, max_tokens: int,
                     temperature: float, context_window: int | None, extra: dict | None = None,
                     prefix: str = "") -> DateCompletion:
    if prefix:
        messages = [*messages, {"role": "assistant", "content": prefix}]
        extra = {**(extra or {}), "continue_final_message": True, "add_generation_prompt": False}
    choice, usage = _chat(base_url, model, messages, api_key, seed=seed, max_tokens=max_tokens,
                          temperature=temperature, extra=extra)
    if context_window is not None and usage["prompt_tokens"] + max_tokens > context_window:
        raise ValueError(f"reader context {context_window} cannot fit the {usage['prompt_tokens']}-token prompt "
                         f"and {max_tokens}-token generation allowance")
    # vLLM reports a stop *token id* when a model ends its turn on an extra end-of-turn token (Gemma's <end_of_turn>,
    # Phi's <|end|>); that is a normal finish. Only a stop *string* (the date tool's closing tag) is a tool event.
    stop_reason = choice.get("stop_reason")
    if not isinstance(stop_reason, str):
        stop_reason = None
    return DateCompletion(choice["message"].get("content") or "", choice["finish_reason"], stop_reason,
                          usage["completion_tokens"])


def chat_without_dates(base_url: str, model: str, messages: list[dict], api_key: str, *, seed: int = 0,
                       max_tokens: int = 1024, temperature: float = 0.0,
                       context_window: int | None = None) -> DateReply:
    """Generate once with unchanged messages, no tool instructions or execution, and no recovery."""
    part = _date_completion(base_url, model, messages, api_key, seed=seed, max_tokens=max_tokens,
                            temperature=temperature, context_window=context_window)
    return run_without_dates(part, max_tokens)


def complete_with_date_prefix(base_url: str, model: str, messages: list[dict], api_key: str, prefix: str, *,
                              seed: int = 0, max_tokens: int = 1024, temperature: float = 0.0,
                              context_window: int | None = None) -> DateCompletion:
    """Generate one native date-tool continuation from an optional assistant prefix."""
    return _date_completion(base_url, model, with_rule(messages), api_key, seed=seed, max_tokens=max_tokens,
                            temperature=temperature, context_window=context_window, prefix=prefix,
                            extra={"stop": [CLOSE], "include_stop_str_in_output": True})


def complete_with_answer_prefix(base_url: str, model: str, messages: list[dict], api_key: str, prefix: str, *,
                                seed: int = 0, max_tokens: int = 1024, temperature: float = 0.0,
                                context_window: int | None = None) -> DateCompletion:
    """Continue a clean assistant prefix with an answer cue and no date-tool stop."""
    return _date_completion(base_url, model, with_rule(messages), api_key, seed=seed, max_tokens=max_tokens,
                            temperature=temperature, context_window=context_window, prefix=with_answer_prefix(prefix))


def chat_with_date_recovery(base_url: str, model: str, messages: list[dict], api_key: str, *, seed: int = 0,
                            max_tokens: int = 1024, temperature: float = 0.0,
                            context_window: int | None = None) -> DateReply:
    """Generate and audit a reader reply with vLLM stop metadata and a tool-free recovery continuation."""
    def complete(prefix: str, budget: int, tools_enabled: bool) -> DateCompletion:
        if tools_enabled:
            return complete_with_date_prefix(base_url, model, messages, api_key, prefix, seed=seed, max_tokens=budget,
                                             temperature=temperature, context_window=context_window)
        return complete_with_answer_prefix(base_url, model, messages, api_key, prefix, seed=seed, max_tokens=budget,
                                           temperature=temperature, context_window=context_window)

    return run_with_recovery(complete, max_tokens)
