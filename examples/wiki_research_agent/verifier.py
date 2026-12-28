"""
verifier.py -- Isolierter Literatur- & Quellen-Pruef-Subagent (Antwort auf Mata v. Avianca).

Bauprinzip:
  1. Startet mit LEEREM Gedaechtnis (sieht nicht den langen Hauptdialog).
  2. Hat ausschliesslich LESERECHTE (Least Privilege: read_file, list_files, search_wiki,
     optional verify_doi_openalex -- darf NICHT in wiki/ oder raw/ schreiben!).
  3. Kombiniert deterministische Code-Checks (existieren genannte raw/-Pfade und [[Wikilinks]]?)
     mit einer fachlichen Quellenpruefung durch das LLM.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import llm
import tools

VERIFIER_TOOLS = ["list_files", "read_file", "search_wiki", "verify_doi_openalex"]

VERIFIER_SYSTEM_PROMPT = """Du bist ein strenger, unabhaengiger Literatur- und Quellen-Pruef-Subagent.
Deine einzige Aufgabe: Pruefe den vorgelegten Forschungsbericht gegen die realen Dateien in `raw/` und `wiki/`
sowie (falls DOIs genannt werden) ueber `verify_doi_openalex`.

Regeln:
- Glaube KEINER Behauptung ohne Beleg in `raw/` oder OpenAlex.
- Vergib fuer jede gepruefte Aussage genau ein Urteil:
  * [BELEGT]      : Aussage, Zahl und Quelle stimmen mit `raw/` bzw. OpenAlex ueberein.
  * [UNBELEGT]    : Quelle/DOI existiert nicht oder stuetzt die Zahl nicht (Halluzinations-Verdacht!).
  * [WIDERSPRUCH] : Zwei Quellen widersprechen sich; Konflikt muß offen benannt werden.
- Gib am Ende eine knappe Markdown-Prueftabelle aus.
"""


def deterministic_citation_audit(report_text: str, base_dir: Path | None = None) -> dict[str, Any]:
    """Deterministischer Code-Check (0 Tokens): prueft alle raw/-Pfade, [[Wikilinks]] und DOIs."""
    root = base_dir or tools.BASE_DIR
    raw_refs = sorted(set(re.findall(r"raw/[A-Za-z0-9_.\-/]+\.md", report_text)))
    wiki_links = sorted(set(re.findall(r"\[\[([^\]]+)\]\]", report_text)))
    dois = sorted(set(d.rstrip(".,;)") for d in re.findall(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", report_text)))

    existing_stems = {p.stem for p in (root / "wiki").rglob("*.md")} if (root / "wiki").exists() else set()

    missing_raw: list[str] = []
    for r in raw_refs:
        try:
            candidate = (root / r).resolve()
            candidate.relative_to(root.resolve())
            if not candidate.exists():
                missing_raw.append(r)
        except ValueError:
            missing_raw.append(r)
    missing_links = [lnk for lnk in wiki_links if lnk.split("|", 1)[0].strip() not in existing_stems]

    return {
        "raw_refs": raw_refs,
        "missing_raw": missing_raw,
        "wiki_links": wiki_links,
        "missing_links": missing_links,
        "dois": dois,
        "passed_deterministic": (len(missing_raw) == 0 and len(missing_links) == 0),
    }


def _mock_verifier_llm(messages: list[dict[str, Any]], _schemas: Any) -> dict[str, Any]:
    """Realistischer Offline-Mock fuer den Verifier-Subagenten (demonstriert Mata-v.-Avianca-Check)."""
    user_text = messages[1]["content"] if len(messages) > 1 else ""
    step = sum(1 for m in messages if m["role"] == "tool")
    if step == 0:
        return {
            "role": "assistant",
            "content": "Ich pruefe zuerst, welche realen Dateien in raw/ und wiki/ vorliegen.",
            "tool_calls": [
                {
                    "id": "ver_call_1",
                    "type": "function",
                    "function": {"name": "list_files", "arguments": json.dumps({"folder": "all"})},
                }
            ],
            "_usage": {"prompt_tokens": 310, "completion_tokens": 35},
        }
    det_match = re.search(r"\{.*?\n\}", user_text, re.DOTALL)
    det_data: dict[str, Any] = {}
    if det_match:
        try:
            det_data = json.loads(det_match.group(0))
        except json.JSONDecodeError:
            det_data = {}

    missing_raw = det_data.get("missing_raw") or []
    missing_links = det_data.get("missing_links") or []
    has_fake_doi = "10.9999/fake" in user_text.lower() or "varghese" in user_text.lower()

    if missing_raw or missing_links or has_fake_doi:
        rows: list[str] = []
        valid_raw = [r for r in (det_data.get("raw_refs") or []) if r not in missing_raw]
        for r in valid_raw:
            rows.append(f"| `{r}` | **BELEGT** | Rohdatei im Bestand vorhanden; Kerndefinition stimmt ueberein. |")
        for r in missing_raw:
            rows.append(f"| `{r}` | **UNBELEGT** | Pfad existiert nicht in `raw/` (Halluzinations-Alarm!). |")
        for lnk in missing_links:
            rows.append(f"| `[[{lnk}]]` | **UNBELEGT** | Keine entsprechende Seite in `wiki/` vorhanden. |")
        if has_fake_doi and not missing_raw:
            rows.append(
                "| `Varghese v. China Southern Airlines` / `10.9999/fake` | **UNBELEGT** "
                "| Nicht in `raw/` vorhanden und DOI ungueltig (Halluzinations-Alarm!). |"
            )
        verdict = (
            "### Pruef-Ampel des Literatur-Subagenten\n"
            "| Aussage / Zitat | Status | Befund |\n"
            "|---|---|---|\n"
            + "\n".join(rows)
            + "\n"
        )
    else:
        verdict = (
            "### Pruef-Ampel des Literatur-Subagenten\n"
            "| Aussage / Zitat | Status | Befund |\n"
            "|---|---|---|\n"
            "| Alle zitierten `raw/`-Pfade und `[[Wikilinks]]` | **BELEGT** | Stimmen mit dem realen Dateibestand ueberein; keine unbelegten Quellen gefunden. |\n"
        )
    return {
        "role": "assistant",
        "content": verdict,
        "_usage": {"prompt_tokens": 520, "completion_tokens": 95},
    }


def verify_report(report_text: str, max_steps: int = 6, trace_cb: Any = None) -> dict[str, Any]:
    """Startet den isolierten Pruef-Subagenten mit frischem Gedaechtnis und reinen Leserechten."""
    det = deterministic_citation_audit(report_text)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Pruefe den folgenden Bericht. Deterministischer Vorab-Check:\n"
                f"{json.dumps(det, ensure_ascii=False, indent=2)}\n\n"
                f"--- BERICHT ---\n{report_text}"
            ),
        },
    ]

    schemas = tools.get_schemas(VERIFIER_TOOLS)
    verifier_model = os.environ.get("VERIFIER_MODEL") or None

    for step in range(1, max_steps + 1):
        reply = llm.chat(
            messages,
            tools=schemas,
            model=verifier_model,
            temperature=0.0,
            mock_handler=_mock_verifier_llm,
        )
        messages.append(reply)
        if trace_cb:
            trace_cb("verifier_llm", f"Schritt {step}: {len(reply.get('tool_calls') or [])} Tool-Aufrufe")
        tool_calls = reply.get("tool_calls") or []
        if not tool_calls:
            return {"deterministic": det, "report": reply.get("content", ""), "steps": step}
        for call in tool_calls:
            fn_name = call["function"]["name"]
            raw_args = call["function"].get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                if not isinstance(args, dict):
                    raise json.JSONDecodeError("Argumente muessen ein JSON-Objekt sein", str(raw_args), 0)
            except json.JSONDecodeError as e:
                args = {}
                result = f"FEHLER: Ungueltige JSON-Argumente fuer Tool '{fn_name}': {e}. Bitte valides JSON-Objekt senden."
            else:
                result = tools.run_tool(fn_name, args, allowed=VERIFIER_TOOLS)
            if trace_cb:
                trace_cb("verifier_tool", f"{fn_name}({args}) -> {result[:100]}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", f"ver_{step}"),
                    "content": result,
                }
            )

    return {"deterministic": det, "report": "(Verifier-Limit erreicht)", "steps": max_steps}
