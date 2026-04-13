"""Batched LLM price estimation for scraped listings.

Supports two providers:
  - "claude"  -> Anthropic Messages API (api.anthropic.com)
  - "cohere"  -> Cohere v2 Chat API (api.cohere.com)

Each item is sent with a small integer id; the model is asked to return a
JSON array of objects {id, estLow, estHigh, estTypical, rationale} in USD.
Items are batched so we make at most ceil(n / batch_size) calls.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import requests

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
ANTHROPIC_DEFAULT_MODEL = "claude-haiku-4-5-20251001"

COHERE_URL = "https://api.cohere.com/v2/chat"
COHERE_DEFAULT_MODEL = "command-a-03-2025"

SYSTEM_PROMPT = (
    "You are a pricing analyst for government surplus and liquidation auctions "
    "(e.g. GovDeals). You estimate realistic resale value in USD for used/surplus "
    "goods based on short listing descriptions. You always return strictly valid "
    "JSON only — no prose, no markdown fences, no explanation outside JSON. "
    "If the description is too vague to price, still give your best-effort range "
    "and set rationale to 'insufficient detail'."
)

USER_TEMPLATE = (
    "Estimate the fair resale value in USD for each listing below. "
    "Return a JSON array with one object per item, keyed by the provided id, "
    "with this exact schema:\n"
    '[{"id": <int>, "estLow": <number>, "estHigh": <number>, '
    '"estTypical": <number>, "rationale": "<short string, <= 120 chars>"}]\n'
    "Use whole dollars. estLow <= estTypical <= estHigh. "
    "Do not include any keys other than those shown. "
    "Do not wrap the array in an object. Do not add commentary.\n\n"
    "Items:\n{items_json}"
)


@dataclass
class EstimateProgress:
    total: int = 0
    done: int = 0
    batches_done: int = 0
    batches_total: int = 0
    message: str = ""
    errors: int = 0


def _extract_json_array(text: str) -> list[dict[str, Any]]:
    """Find the first top-level JSON array in `text` and parse it."""
    text = text.strip()
    # Strip common markdown fences first.
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Scan for the first balanced [...] block.
        start = text.find("[")
        if start == -1:
            raise
        depth = 0
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    data = json.loads(text[start : i + 1])
                    break
            # else: continue
        else:
            raise
    if isinstance(data, dict):
        for key in ("items", "results", "data", "estimates"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        raise ValueError("LLM response did not contain a JSON array")
    return data


def _call_claude(
    *,
    api_key: str,
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    timeout: int,
) -> str:
    resp = requests.post(
        ANTHROPIC_URL,
        headers={
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        },
        json={
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        },
        timeout=timeout,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Claude API {resp.status_code}: {resp.text[:400]}")
    payload = resp.json()
    parts = payload.get("content") or []
    text_parts = [p.get("text", "") for p in parts if p.get("type") == "text"]
    return "".join(text_parts)


def _call_cohere(
    *,
    api_key: str,
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    timeout: int,
) -> str:
    resp = requests.post(
        COHERE_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "content-type": "application/json",
            "accept": "application/json",
        },
        json={
            "model": model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        },
        timeout=timeout,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Cohere API {resp.status_code}: {resp.text[:400]}")
    payload = resp.json()
    msg = payload.get("message", {})
    content = msg.get("content") or []
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    if isinstance(content, str):
        return content
    return ""


def _default_model(provider: str, override: str | None) -> str:
    if override and override.strip():
        return override.strip()
    if provider == "claude":
        return ANTHROPIC_DEFAULT_MODEL
    if provider == "cohere":
        return COHERE_DEFAULT_MODEL
    raise ValueError(f"Unknown provider: {provider}")


def estimate_prices(
    descriptions: Iterable[str],
    *,
    provider: str,
    api_key: str,
    model: str | None = None,
    batch_size: int = 10,
    max_tokens: int = 1600,
    request_timeout: int = 90,
    pause_seconds: float = 0.3,
    progress_cb: Callable[[EstimateProgress], None] | None = None,
) -> list[dict[str, Any] | None]:
    """Return a list parallel to `descriptions` with estimate dicts or None.

    Each non-None entry has keys: estLow, estHigh, estTypical, rationale.
    """
    provider = provider.lower().strip()
    if provider not in ("claude", "cohere"):
        raise ValueError(f"Unsupported provider: {provider!r}")
    if not api_key or not api_key.strip():
        raise ValueError("API key is required for price estimation")
    chosen_model = _default_model(provider, model)

    descs = list(descriptions)
    results: list[dict[str, Any] | None] = [None] * len(descs)

    progress = EstimateProgress(
        total=len(descs),
        batches_total=max(1, -(-len(descs) // batch_size)),
        message=f"Estimating {len(descs)} prices with {provider} ({chosen_model})",
    )
    if progress_cb:
        progress_cb(progress)

    for batch_index in range(progress.batches_total):
        start = batch_index * batch_size
        end = min(start + batch_size, len(descs))
        batch_items = [
            {"id": i, "description": (descs[i] or "")[:400]}
            for i in range(start, end)
        ]
        user_prompt = USER_TEMPLATE.format(items_json=json.dumps(batch_items, ensure_ascii=False))

        try:
            if provider == "claude":
                raw = _call_claude(
                    api_key=api_key,
                    model=chosen_model,
                    system=SYSTEM_PROMPT,
                    user=user_prompt,
                    max_tokens=max_tokens,
                    timeout=request_timeout,
                )
            else:
                raw = _call_cohere(
                    api_key=api_key,
                    model=chosen_model,
                    system=SYSTEM_PROMPT,
                    user=user_prompt,
                    max_tokens=max_tokens,
                    timeout=request_timeout,
                )
            parsed = _extract_json_array(raw)
            for obj in parsed:
                try:
                    idx = int(obj["id"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not (start <= idx < end):
                    continue
                try:
                    results[idx] = {
                        "estLow": float(obj.get("estLow", 0) or 0),
                        "estHigh": float(obj.get("estHigh", 0) or 0),
                        "estTypical": float(obj.get("estTypical", 0) or 0),
                        "rationale": str(obj.get("rationale", ""))[:240],
                    }
                except (TypeError, ValueError):
                    results[idx] = None
        except Exception as exc:  # noqa: BLE001
            progress.errors += 1
            progress.message = f"Batch {batch_index + 1} failed: {exc}"

        progress.batches_done = batch_index + 1
        progress.done = end
        if not progress.message.startswith("Batch"):
            progress.message = (
                f"Priced {end}/{len(descs)} items "
                f"(batch {progress.batches_done}/{progress.batches_total})"
            )
        if progress_cb:
            progress_cb(progress)

        if batch_index + 1 < progress.batches_total:
            time.sleep(pause_seconds)

    return results
