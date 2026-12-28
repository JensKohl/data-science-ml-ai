"""
llm.py -- Modellanbieterunabhaengiger OpenAI-kompatibler HTTP-Client (0 externe Bibliotheken).
Funktioniert identisch mit:
  - Ollama (lokal auf MacBook Air / Windows / Linux, inkl. num_ctx-Option)
  - LM Studio (lokal)
  - Mistral, Google Gemini, OpenAI (Cloud-API)
  - Offline-Mock-Modus (LLM_PROVIDER=mock) fuer sofortige Tests ohne API-Key
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def load_env(path: str | Path | None = None) -> None:
    candidates = [Path(path)] if path is not None else [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent / ".env",
    ]
    for env_path in candidates:
        if not env_path.exists():
            continue
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
        break


def get_settings() -> tuple[str, str, str, int, int | None]:
    load_env()
    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if provider == "mock":
        return "mock", os.environ.get("LLM_MODEL", "offline-mock-v1"), "", 30, None

    base_url = os.environ.get("LLM_BASE_URL", "").rstrip("/")
    model = os.environ.get("LLM_MODEL", "")
    api_key = os.environ.get("LLM_API_KEY", "not-needed")
    timeout_raw = os.environ.get("LLM_TIMEOUT", "180").strip()
    timeout = int(timeout_raw) if timeout_raw.isdigit() and int(timeout_raw) > 0 else 180
    num_ctx_raw = os.environ.get("LLM_NUM_CTX", "").strip()
    num_ctx = int(num_ctx_raw) if num_ctx_raw.isdigit() else None

    if not base_url or not model:
        raise SystemExit(
            "Fehlende Konfiguration: Kopieren Sie `env.example` nach `.env` "
            "oder starten Sie mit `--mock` fuer den kostenlosen Offline-Test."
        )
    return base_url, model, api_key, timeout, num_ctx


def _clean_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                entry["tool_calls"] = m["tool_calls"]
            cleaned.append(entry)
        elif role == "tool":
            cleaned.append(
                {
                    "role": "tool",
                    "tool_call_id": m.get("tool_call_id", "call_0"),
                    "content": m.get("content", ""),
                }
            )
        else:
            cleaned.append({"role": role, "content": m.get("content", "")})
    return cleaned


def chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    model: str | None = None,
    temperature: float = 0.2,
    mock_handler: Any = None,
) -> dict[str, Any]:
    base_url, default_model, api_key, timeout, num_ctx = get_settings()
    if base_url == "mock":
        if mock_handler is None:
            return {
                "role": "assistant",
                "content": "[Mock-Modus aktiv, kein spezifischer Mock-Handler uebergeben.]",
                "_usage": {"prompt_tokens": 250, "completion_tokens": 30},
            }
        return mock_handler(messages, tools)

    body: dict[str, Any] = {
        "model": model or default_model,
        "messages": _clean_messages(messages),
        "temperature": temperature,
    }
    if tools:
        body["tools"] = [{"type": "function", "function": t} for t in tools]
    # Bei Ollama (Port 11434) als options.num_ctx mitgesendet; serverseitig dennoch OLLAMA_CONTEXT_LENGTH=32768 setzen
    if num_ctx and "11434" in base_url:
        body["options"] = {"num_ctx": num_ctx}

    request = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )

    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = data["choices"][0]
            msg = choice["message"]
            msg["_usage"] = data.get("usage", {})
            msg["_finish_reason"] = choice.get("finish_reason")
            return msg
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            if e.code in (429, 500, 502, 503) and attempt < 3:
                wait = 4 * (attempt + 1)
                print(f"  [HTTP {e.code} -- warte {wait}s und versuche erneut]")
                time.sleep(wait)
                continue
            raise SystemExit(f"LLM-Anfrage fehlgeschlagen (HTTP {e.code}):\n{detail}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            reason = getattr(e, "reason", str(e))
            raise SystemExit(
                f"LLM-Server nicht erreichbar oder Zeitueberschreitung ({reason}). "
                f"Laeuft Ollama/LM Studio, stimmt LLM_BASE_URL oder sollte LLM_TIMEOUT erhoeht werden?"
            ) from None

    raise SystemExit("LLM-Anfrage nach mehreren Versuchen fehlgeschlagen.")
