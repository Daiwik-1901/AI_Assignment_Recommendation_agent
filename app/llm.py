"""LLM wrapper: Groq primary -> Gemini fallback, returning a parsed JSON dict.

We OWN the JSON contract: we request JSON mode AND extract+repair locally, because
provider JSON flags are best-effort. Raises LLMUnavailable when no provider is
configured or all providers fail, so the router can fall back deterministically.
"""
from __future__ import annotations

import json
import re
import time
from typing import Optional

from . import config

# Wait for a transient (per-minute) 429 up to this long, then retry once.
# Longer waits (per-day quota) fall straight through to the fallback provider.
_MAX_RETRY_WAIT_S = float(getattr(config, "MAX_RETRY_WAIT_S", 6.0))


class LLMUnavailable(Exception):
    pass


# Lightweight call accounting (used by the eval to detect rate-limit fallback).
STATS = {"calls": 0, "ok": 0, "fail": 0}


def _retry_after_seconds(exc: Exception) -> Optional[float]:
    """Parse 'try again in 1m2.5s' / 'in 4.3s' from a rate-limit error."""
    msg = str(exc)
    if "429" not in msg and "rate limit" not in msg.lower():
        return None
    m = re.search(r"try again in\s+(?:(\d+)m)?([\d.]+)s", msg, re.IGNORECASE)
    if not m:
        return None
    minutes = float(m.group(1)) if m.group(1) else 0.0
    return minutes * 60 + float(m.group(2))


_BRACE_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict:
    """Parse the first JSON object in `text`, tolerating prose/markdown fences."""
    if not text:
        raise ValueError("empty LLM output")
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = re.sub(r"^json\s*", "", text, flags=re.IGNORECASE).strip()
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        pass
    # Balanced-brace scan for the first complete object.
    start = text.find("{")
    if start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return json.loads(text[start:i + 1], strict=False)
    m = _BRACE_RE.search(text)
    if m:
        return json.loads(m.group(0), strict=False)
    raise ValueError("no JSON object found in LLM output")


# --- providers -------------------------------------------------------------

_groq_clients = None
_rr = 0          # round-robin cursor across keys (spreads load)
_gemini_ready = False


def _get_groq_clients():
    global _groq_clients
    if _groq_clients is None:
        from groq import Groq

        _groq_clients = [Groq(api_key=k) for k in config.GROQ_API_KEYS]
    return _groq_clients


def _groq_on(client, system: str, user: str, temperature: float, json_mode: bool,
             model: str) -> str:
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        timeout=config.LLM_TIMEOUT_S,
        **kwargs,
    )
    return resp.choices[0].message.content or ""


def _gemini_raw(system: str, user: str, temperature: float) -> str:
    global _gemini_ready
    if not config.GEMINI_API_KEY:
        raise LLMUnavailable("no GEMINI_API_KEY")
    import google.generativeai as genai

    if not _gemini_ready:
        genai.configure(api_key=config.GEMINI_API_KEY)
        _gemini_ready = True
    model = genai.GenerativeModel(
        config.GEMINI_MODEL,
        system_instruction=system,
        generation_config={
            "temperature": temperature,
            "response_mime_type": "application/json",
        },
    )
    resp = model.generate_content(user)
    return resp.text or ""


def _groq_rotate(system: str, user: str, temperature: float, json_mode: bool,
                 errors: list, model: str) -> str:
    """Try each Groq key once (rotating start). On a rate-limit, fail over to the
    next key immediately; if every key is rate-limited with a short reset, wait the
    shortest reset once and retry. Raises on exhaustion."""
    global _rr
    clients = _get_groq_clients()
    if not clients:
        raise LLMUnavailable("no GROQ key")
    n = len(clients)
    start = _rr % n
    _rr += 1
    shortest_wait = None
    for off in range(n):
        ci = (start + off) % n
        try:
            return _groq_on(clients[ci], system, user, temperature, json_mode, model)
        except Exception as e:
            errors.append(f"groq{ci}:{type(e).__name__}")
            w = _retry_after_seconds(e)
            if w is not None:
                shortest_wait = w if shortest_wait is None else min(shortest_wait, w)
    if shortest_wait is not None and shortest_wait <= _MAX_RETRY_WAIT_S:
        time.sleep(shortest_wait + 0.2)
        return _groq_on(clients[start], system, user, temperature, json_mode, model)
    raise LLMUnavailable("all groq keys exhausted")


def complete_json(system: str, user: str, temperature: float = 0.0,
                  model: Optional[str] = None) -> dict:
    """Rotate across Groq keys, then fall back to Gemini. Return a parsed dict."""
    errors = []
    STATS["calls"] += 1
    model = model or config.GROQ_MODEL
    # Try the requested model across keys; if exhausted, drop to the cheaper model
    # (70b picker -> 8b) before giving up on Groq.
    tried = []
    for m in [model] + ([config.GROQ_MODEL] if model != config.GROQ_MODEL else []):
        if m in tried:
            continue
        tried.append(m)
        try:
            raw = _groq_rotate(system, user, temperature, True, errors, m)
            result = extract_json(raw)
            STATS["ok"] += 1
            return result
        except Exception as e:
            errors.append(f"groq[{m}]:{type(e).__name__}")
    try:
        raw = _gemini_raw(system, user, temperature)
        result = extract_json(raw)
        STATS["ok"] += 1
        return result
    except LLMUnavailable as e:
        errors.append(f"gemini-unavailable:{e}")
    except Exception as e:
        errors.append(f"gemini:{type(e).__name__}:{e}")
    STATS["fail"] += 1
    raise LLMUnavailable("; ".join(errors))


def complete_text(system: str, user: str, temperature: float = 0.4) -> str:
    """Plain-text completion (used by the simulated-user eval, not the service)."""
    errors: list = []
    try:
        return _groq_rotate(system, user, temperature, False, errors, config.GROQ_MODEL)
    except Exception:
        if config.GEMINI_API_KEY:
            return _gemini_raw(system, user, temperature)
        raise LLMUnavailable("; ".join(errors) or "no LLM key")
