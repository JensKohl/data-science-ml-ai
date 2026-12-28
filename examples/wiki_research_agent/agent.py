"""
agent.py -- Karpathy AGENTS.md-LLM-Wiki + Research-Agent + Literatur-Pruef-Subagent.

Aufrufbeispiele (mit uv):
  uv run agent.py --mock research "Wie reduzieren ReAct-Agenten Halluzinationen?"
  uv run agent.py --mock query "Wie haengen Halluzinationen und Grounding zusammen?"
  uv run agent.py --mock lint
  uv run agent.py research "Prompt Injection in LLM Agents"
  uv run agent.py ingest meine_notiz.md
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import llm
import tools
import verifier

BASE_DIR = Path(__file__).resolve().parent
TRACES_DIR = BASE_DIR / "traces"
SCHEMA_PATH = BASE_DIR / "AGENTS.md"

MAIN_TOOLS = [
    "search_openalex",
    "search_arxiv",
    "search_wikipedia",
    "save_raw_source",
    "list_files",
    "read_file",
    "write_wiki_file",
    "append_log",
    "search_wiki",
    "check_wiki_graph",
]


def init_starter_wiki() -> None:
    """Legt beim allerersten Start eine kleine Beispiel-Wissensbasis (VL 11) an."""
    raw_dir = BASE_DIR / "raw"
    wiki_dir = BASE_DIR / "wiki"
    if (wiki_dir / "index.md").exists():
        return
    (raw_dir).mkdir(parents=True, exist_ok=True)
    for sub in ("sources", "concepts", "entities", "answers"):
        (wiki_dir / sub).mkdir(parents=True, exist_ok=True)

    (raw_dir / "kalai2025_hallucinations.md").write_text(
        "# Kalai, Nachum, Vempala & Zhang (2025): Why Language Models Hallucinate\n"
        "DOI: 10.48550/arXiv.2509.04664\n\n"
        "Kernaussage: Halluzinationen entstehen statistisch unvermeidbar durch das Pre-Training-Ziel "
        "(Next-Token Prediction) und werden durch binaere Benchmarks verstaerkt, die Raten belohnen "
        "und ehrliche Enthaltung ('Ich weiss es nicht') bestrafen.\n",
        encoding="utf-8",
    )
    (wiki_dir / "sources" / "kalai2025_hallucinations.md").write_text(
        "# Quelle: Kalai et al. (2025) -- Why Language Models Hallucinate\n"
        "- Rohdatei: `raw/kalai2025_hallucinations.md`\n"
        "- Kernkonzepte: [[halluzinationen]], [[grounding]]\n\n"
        "Halluzinationen sind kein blosses Bug-Problem, sondern eine Folge statistischer "
        "Wahrscheinlichkeits-Vorhersage und falscher Benchmark-Anreize.\n",
        encoding="utf-8",
    )
    (wiki_dir / "concepts" / "halluzinationen.md").write_text(
        "# Konzept: Halluzinationen in Sprachmodellen\n\n"
        "Plausibel klingende, aber faktisch unbelegte Ausgaben. Laut [[kalai2025_hallucinations]] "
        "(`raw/kalai2025_hallucinations.md`) treten sie selbst bei Temperatur T=0 auf.\n\n"
        "## Gegenmassnahmen\n"
        "- Externes [[grounding]] ueber kuratierte Markdown-Dateien oder Hybrid-RAG.\n"
        "- Unabhaengige Quellenpruefung (siehe Vorlesung 12).\n",
        encoding="utf-8",
    )
    (wiki_dir / "concepts" / "grounding.md").write_text(
        "# Konzept: Grounding & Wissensanbindung\n\n"
        "Grounding verankert Antworten an pruefbaren Quellen statt am unsicheren Modellgedaechtnis "
        "und reduziert [[halluzinationen]] drastisch.\n",
        encoding="utf-8",
    )
    (wiki_dir / "index.md").write_text(
        "# Wiki-Katalog (`index.md`)\n\n"
        "## Quellen (`wiki/sources/`)\n"
        "- [[kalai2025_hallucinations]] -- Kalai et al. (2025): Statistische Ursache von Halluzinationen (`raw/kalai2025_hallucinations.md`)\n\n"
        "## Konzepte (`wiki/concepts/`)\n"
        "- [[halluzinationen]] -- Definition, Ursache bei T=0 und Gegenmassnahmen\n"
        "- [[grounding]] -- Verankerung von LLM-Antworten an externen Quellen\n\n"
        "## Entitaeten (`wiki/entities/`)\n"
        "*(noch keine Eintraege)*\n\n"
        "## Gespeicherte Antworten (`wiki/answers/`)\n"
        "*(noch keine Eintraege)*\n",
        encoding="utf-8",
    )
    (wiki_dir / "log.md").write_text(
        "# Wiki-Protokoll (`log.md`)\n\n"
        "## [2026-12-01] ingest | Initiale Starter-Wissensbasis (VL 11)\n"
        "- Angelegt: `wiki/sources/kalai2025_hallucinations.md`, `wiki/concepts/halluzinationen.md`, `wiki/concepts/grounding.md`\n",
        encoding="utf-8",
    )


def _mock_main_llm(mode: str) -> Any:
    """Deterministischer Offline-Mock fuer alle 4 Befehle (demonstriert echte Tool-Ketten!)."""

    def handler(messages: list[dict[str, Any]], _schemas: Any) -> dict[str, Any]:
        tool_steps = sum(1 for m in messages if m["role"] == "tool")

        if mode == "research":
            if tool_steps == 0:
                return {
                    "role": "assistant",
                    "content": "Ich lese zuerst index.md, um bestehende Wiki-Seiten fuer spaetere Verknuepfungen zu kennen.",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps({"path": "wiki/index.md"})},
                        }
                    ],
                    "_usage": {"prompt_tokens": 580, "completion_tokens": 40},
                }
            if tool_steps == 1:
                return {
                    "role": "assistant",
                    "content": "Ich recherchiere passende wissenschaftliche Primarquellen ueber OpenAlex (gekapselt als UNTRUSTED_TEXT).",
                    "tool_calls": [
                        {
                            "id": "c1b",
                            "type": "function",
                            "function": {
                                "name": "search_openalex",
                                "arguments": json.dumps({"query": "ReAct Synergizing Reasoning and Acting", "limit": 2}),
                            },
                        }
                    ],
                    "_usage": {"prompt_tokens": 700, "completion_tokens": 45},
                }
            if tool_steps == 2:
                raw_content = (
                    "# Yao et al. (2023): ReAct -- Synergizing Reasoning and Acting in Language Models\n"
                    "DOI: 10.48550/arXiv.2210.03629 (arXiv Okt. 2022 / ICLR 2023)\n\n"
                    "Kernaussage: Durch das Verzahnen von Denk-Schritten (Thought), gezielten Werkzeug-Aufrufen "
                    "(Action) und realem Umwelt-Feedback (Observation) sinkt die Halluzinationsrate auf "
                    "HotpotQA im Vergleich zu reinem Chain-of-Thought drastisch.\n"
                )
                return {
                    "role": "assistant",
                    "content": "Ich speichere die gefundene Primarquelle unveraenderlich in raw/yao2022_react.md.",
                    "tool_calls": [
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {
                                "name": "save_raw_source",
                                "arguments": json.dumps({"filename": "yao2022_react.md", "content": raw_content}),
                            },
                        }
                    ],
                    "_usage": {"prompt_tokens": 820, "completion_tokens": 95},
                }
            if tool_steps == 3:
                src_md = (
                    "# Quelle: Yao et al. (2023) -- ReAct\n"
                    "- Rohdatei: `raw/yao2022_react.md`\n"
                    "- DOI: `10.48550/arXiv.2210.03629`\n"
                    "- Verknuepfte Konzepte: [[react-loop]], [[halluzinationen]], [[grounding]]\n\n"
                    "ReAct kombiniert Reasoning (Thought) mit externen Tool-Aktionen (Action) und Beobachtung "
                    "(Observation) und senkt dadurch Fakten-Halluzinationen.\n"
                )
                react_md = (
                    "# Konzept: ReAct-Schleife (Reason + Act)\n\n"
                    "Nach [[yao2022_react]] (`raw/yao2022_react.md`) wechselt ein Agent iterativ zwischen "
                    "Denken, Handeln und Beobachten. Das externe Feedback wirkt als dynamisches [[grounding]] "
                    "gegen [[halluzinationen]].\n"
                )
                updated_hallu = (
                    "# Konzept: Halluzinationen in Sprachmodellen\n\n"
                    "Plausibel klingende, aber faktisch unbelegte Ausgaben. Laut [[kalai2025_hallucinations]] "
                    "(`raw/kalai2025_hallucinations.md`) treten sie selbst bei Temperatur T=0 auf.\n\n"
                    "## Gegenmassnahmen\n"
                    "- Externes [[grounding]] ueber kuratierte Markdown-Dateien oder Hybrid-RAG.\n"
                    "- **NEU aktualisiert:** Iteratives Umwelt-Feedback ueber die [[react-loop]] "
                    "(siehe [[yao2022_react]], `raw/yao2022_react.md`).\n"
                    "- Unabhaengige Quellenpruefung durch einen isolierten Pruef-Subagenten.\n"
                )
                return {
                    "role": "assistant",
                    "content": "Ich fuehre jetzt den Karpathy-Ingest aus: neue Quellen- und Konzeptseite plus Update der bestehenden halluzinationen.md!",
                    "tool_calls": [
                        {
                            "id": "c3",
                            "type": "function",
                            "function": {
                                "name": "write_wiki_file",
                                "arguments": json.dumps({"path": "wiki/sources/yao2022_react.md", "content": src_md}),
                            },
                        },
                        {
                            "id": "c4",
                            "type": "function",
                            "function": {
                                "name": "write_wiki_file",
                                "arguments": json.dumps({"path": "wiki/concepts/react-loop.md", "content": react_md}),
                            },
                        },
                        {
                            "id": "c5",
                            "type": "function",
                            "function": {
                                "name": "write_wiki_file",
                                "arguments": json.dumps({"path": "wiki/concepts/halluzinationen.md", "content": updated_hallu}),
                            },
                        },
                    ],
                    "_usage": {"prompt_tokens": 1150, "completion_tokens": 260},
                }
            if tool_steps <= 6:
                new_index = (
                    "# Wiki-Katalog (`index.md`)\n\n"
                    "## Quellen (`wiki/sources/`)\n"
                    "- [[kalai2025_hallucinations]] -- Kalai et al. (2025): Statistische Ursache von Halluzinationen (`raw/kalai2025_hallucinations.md`)\n"
                    "- [[yao2022_react]] -- Yao et al. (2023): ReAct-Schleife gegen Halluzinationen (`raw/yao2022_react.md`)\n\n"
                    "## Konzepte (`wiki/concepts/`)\n"
                    "- [[halluzinationen]] -- Definition, Ursache bei T=0 und Gegenmassnahmen (inkl. ReAct)\n"
                    "- [[grounding]] -- Verankerung von LLM-Antworten an externen Quellen\n"
                    "- [[react-loop]] -- Iterative Thought-Action-Observation-Schleife fuer Agenten\n"
                )
                return {
                    "role": "assistant",
                    "content": "Ich aktualisiere index.md und protokolliere das Kaskaden-Update in log.md.",
                    "tool_calls": [
                        {
                            "id": "c6",
                            "type": "function",
                            "function": {"name": "write_wiki_file", "arguments": json.dumps({"path": "wiki/index.md", "content": new_index})},
                        },
                        {
                            "id": "c7",
                            "type": "function",
                            "function": {
                                "name": "append_log",
                                "arguments": json.dumps(
                                    {
                                        "operation": "ingest",
                                        "title": "Yao et al. (2023) ReAct eingepflegt",
                                        "details": "- Neu: wiki/sources/yao2022_react.md, wiki/concepts/react-loop.md\n- Ueberarbeitet & verlinkt: wiki/concepts/halluzinationen.md, wiki/index.md",
                                    }
                                ),
                            },
                        },
                    ],
                    "_usage": {"prompt_tokens": 1480, "completion_tokens": 180},
                }
            return {
                "role": "assistant",
                "content": (
                    "### Forschungsantwort (aus `wiki/` und `raw/`)\n"
                    "ReAct-Agenten reduzieren [[halluzinationen]], indem sie Denkschritte mit echten Werkzeug-Aufrufen "
                    "und Umwelt-Beobachtungen verzahnen (Quelle: [[yao2022_react]], `raw/yao2022_react.md`, "
                    "DOI `10.48550/arXiv.2210.03629`). Das Wiki wurde vollstaendig aktualisiert: Die bestehende "
                    "Konzeptseite [[halluzinationen]] wurde um die [[react-loop]] ergaenzt und neu verlinkt."
                ),
                "_usage": {"prompt_tokens": 1720, "completion_tokens": 110},
            }

        if mode == "lint":
            if tool_steps == 0:
                return {
                    "role": "assistant",
                    "content": "Ich pruefe den Wiki-Graphen deterministisch auf defekte Links und verwaiste Seiten.",
                    "tool_calls": [
                        {"id": "l1", "type": "function", "function": {"name": "check_wiki_graph", "arguments": "{}"}}
                    ],
                    "_usage": {"prompt_tokens": 520, "completion_tokens": 30},
                }
            return {
                "role": "assistant",
                "content": (
                    "### Wiki-Lint-Bericht\n"
                    "- Graph-Pruefung abgeschlossen (`check_wiki_graph`).\n"
                    "- Keine unaufgeloesten Widersprueche gefunden.\n"
                    "- Empfohlene naechste Recherche-Luecken: `wiki/entities/mata-v-avianca.md` und `wiki/concepts/prompt-injection.md` anlegen."
                ),
                "_usage": {"prompt_tokens": 710, "completion_tokens": 70},
            }

        if mode == "ingest":
            user_msg = messages[1]["content"] if len(messages) > 1 else ""
            m_raw = re.search(r"raw/([^\s`]+)", user_msg)
            raw_name = m_raw.group(1) if m_raw else "kalai2025_hallucinations.md"
            if not raw_name.endswith(".md"):
                raw_name += ".md"
            slug = Path(raw_name).stem
            if tool_steps == 0:
                return {
                    "role": "assistant",
                    "content": f"Ich lese zuerst wiki/index.md und die neue Rohquelle raw/{raw_name}.",
                    "tool_calls": [
                        {
                            "id": "i1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps({"path": "wiki/index.md"})},
                        },
                        {
                            "id": "i2",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps({"path": f"raw/{raw_name}"})},
                        },
                    ],
                    "_usage": {"prompt_tokens": 540, "completion_tokens": 45},
                }
            if tool_steps <= 2:
                src_md = (
                    f"# Quelle: {slug}\n"
                    f"- Rohdatei: `raw/{raw_name}`\n"
                    f"- Verknuepfte Konzepte: [[halluzinationen]], [[grounding]]\n\n"
                    f"Zusammenfassung der lokal eingepflegten Rohquelle `raw/{raw_name}`.\n"
                )
                return {
                    "role": "assistant",
                    "content": f"Ich lege wiki/sources/{slug}.md an und protokolliere den Ingest in wiki/log.md.",
                    "tool_calls": [
                        {
                            "id": "i3",
                            "type": "function",
                            "function": {
                                "name": "write_wiki_file",
                                "arguments": json.dumps({"path": f"wiki/sources/{slug}.md", "content": src_md}),
                            },
                        },
                        {
                            "id": "i4",
                            "type": "function",
                            "function": {
                                "name": "append_log",
                                "arguments": json.dumps(
                                    {
                                        "operation": "ingest",
                                        "title": f"Lokale Quelle {raw_name} eingepflegt",
                                        "details": f"- Neu: wiki/sources/{slug}.md (Rohquelle: raw/{raw_name})",
                                    }
                                ),
                            },
                        },
                    ],
                    "_usage": {"prompt_tokens": 920, "completion_tokens": 115},
                }
            return {
                "role": "assistant",
                "content": (
                    f"### Ingest abgeschlossen (`raw/{raw_name}`)\n"
                    f"- Quellenseite angelegt: `wiki/sources/{slug}.md` (verknuepft mit [[halluzinationen]] und [[grounding]]).\n"
                    f"- Protokolleintrag an `wiki/log.md` angehaengt; `raw/{raw_name}` bleibt unveraendert."
                ),
                "_usage": {"prompt_tokens": 1140, "completion_tokens": 75},
            }

        # Default: query
        user_msg = messages[1]["content"] if len(messages) > 1 else ""
        wants_save = "wiki/answers/" in user_msg
        if tool_steps == 0:
            return {
                "role": "assistant",
                "content": "Ich lese zuerst wiki/index.md.",
                "tool_calls": [
                    {
                        "id": "q1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": "wiki/index.md"})},
                    }
                ],
                "_usage": {"prompt_tokens": 520, "completion_tokens": 25},
            }
        if wants_save and tool_steps == 1:
            ans_md = (
                "# Synthese: ReAct und Halluzinationen\n\n"
                "Laut [[kalai2025_hallucinations]] (`raw/kalai2025_hallucinations.md`) treten [[halluzinationen]] "
                "statistisch selbst bei Temperatur T=0 auf. Externes [[grounding]] sowie die iterative "
                "[[react-loop]] ([[yao2022_react]]) und ein isolierter Pruef-Subagent reduzieren das Risiko.\n"
            )
            return {
                "role": "assistant",
                "content": "Ich speichere die Synthese dauerhaft unter wiki/answers/react-halluzinationen.md (Compounding Knowledge).",
                "tool_calls": [
                    {
                        "id": "q2",
                        "type": "function",
                        "function": {
                            "name": "write_wiki_file",
                            "arguments": json.dumps(
                                {"path": "wiki/answers/react-halluzinationen.md", "content": ans_md}
                            ),
                        },
                    }
                ],
                "_usage": {"prompt_tokens": 760, "completion_tokens": 85},
            }
        saved_note = " (Synthese gespeichert in `wiki/answers/react-halluzinationen.md`.)" if wants_save else ""
        return {
            "role": "assistant",
            "content": (
                "Laut `wiki/index.md` und `raw/kalai2025_hallucinations.md` entstehen [[halluzinationen]] "
                f"statistisch selbst bei T=0; externes [[grounding]] und Pruef-Subagenten reduzieren das Risiko.{saved_note}"
            ),
            "_usage": {"prompt_tokens": 810, "completion_tokens": 55},
        }

    return handler


def run_loop(
    messages: list[dict[str, Any]],
    mode: str,
    max_steps: int = 12,
    verbose: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Die eigentliche ReAct-Schleife (mit festem max_steps-Sicherheitslimit)."""
    schemas = tools.get_schemas(MAIN_TOOLS)
    _, active_model, _, _, _ = llm.get_settings()
    trace: list[dict[str, Any]] = []
    total_tokens = 0

    for step in range(1, max_steps + 1):
        reply = llm.chat(messages, tools=schemas, mock_handler=_mock_main_llm(mode))
        messages.append(reply)
        usage = reply.get("_usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        step_tokens = prompt_tokens + completion_tokens
        total_tokens += step_tokens

        tool_calls = reply.get("tool_calls") or []
        finish_reason = reply.get("_finish_reason") or ("tool_calls" if tool_calls else "stop")
        trace.append(
            {
                "step": step,
                "kind": "llm",
                "mode": mode,
                "model": active_model,
                "thought": (reply.get("content") or "")[:200],
                "tool_calls": [c["function"]["name"] for c in tool_calls],
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "tokens": step_tokens,
                "finish_reason": finish_reason,
                "context_messages": len(messages),
            }
        )
        if verbose:
            print(f"[Schritt {step}] LLM -> {len(tool_calls)} Tool(s) | ~{step_tokens} Tokens")
            if reply.get("content"):
                print(f"   Thought: {reply['content'][:160]}")

        if not tool_calls:
            trace.append(
                {
                    "step": step,
                    "kind": "done",
                    "mode": mode,
                    "model": active_model,
                    "finish_reason": finish_reason,
                    "total_tokens": total_tokens,
                }
            )
            return reply.get("content") or "", trace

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
                if os.environ.get("LLM_PROVIDER", "").strip().lower() == "mock" and fn_name == "search_openalex":
                    result = tools.mark_untrusted(
                        "1. ReAct: Synergizing Reasoning and Acting in Language Models (2023) | "
                        "Autoren: Shunyu Yao, Jeffrey Zhao, Dian Yu | DOI: 10.48550/arXiv.2210.03629 | Zitationen: 4200+",
                        "openalex:mock",
                    )
                else:
                    result = tools.run_tool(fn_name, args, allowed=MAIN_TOOLS)
            trace.append(
                {
                    "step": step,
                    "kind": "tool",
                    "mode": mode,
                    "model": active_model,
                    "tool_name": fn_name,
                    "name": fn_name,
                    "args": args,
                    "result_preview": result[:160],
                }
            )
            if verbose:
                print(f"   Tool: {fn_name} -> {result[:120]}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", f"step_{step}"),
                    "content": result,
                }
            )

    trace.append(
        {
            "step": max_steps,
            "kind": "done",
            "mode": mode,
            "model": active_model,
            "finish_reason": "max_steps",
            "total_tokens": total_tokens,
        }
    )
    return "(Abgebrochen: max_steps erreicht.)", trace


def save_trace(mode: str, trace: list[dict[str, Any]]) -> Path:
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = TRACES_DIR / f"{ts}_{mode}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for ev in trace:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Karpathy AGENTS.md-Wiki + Research- & Pruef-Agent")
    parser.add_argument("--mock", action="store_true", help="Offline-Mock-Modus (ohne API-Key / ohne Ollama)")
    parser.add_argument("--no-verify", action="store_true", help="Literatur-Pruef-Subagent ueberspringen")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_res = sub.add_parser("research", help="Online recherchieren, in raw/ ablegen, Wiki per Ingest aktualisieren & pruefen")
    p_res.add_argument("question", help="Forschungsfrage")

    p_ing = sub.add_parser("ingest", help="Lokale Markdown-/Textdatei in raw/ + wiki/ einpflegen (100 %% offline moeglich)")
    p_ing.add_argument("file", help="Pfad zur lokalen Datei")

    p_qry = sub.add_parser("query", help="Frage aus wiki/ beantworten (ohne Vektor-DB)")
    p_qry.add_argument("question", help="Frage an das Wiki")
    p_qry.add_argument("--save-answer", action="store_true", help="Antwort als neue Seite in wiki/answers/ speichern")

    sub.add_parser("lint", help="Wiki auf Widersprueche, defekte [[Wikilinks]] und Orphan Pages pruefen")

    args = parser.parse_args()
    if args.mock:
        os.environ["LLM_PROVIDER"] = "mock"

    init_starter_wiki()
    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    if args.cmd == "research":
        user_prompt = (
            f"Forschungsfrage: {args.question}\n"
            "1. Pruefe zuerst wiki/index.md.\n"
            "2. Suche reale Quellen via search_openalex / search_arxiv / search_wikipedia.\n"
            "3. Speichere jede relevante Rohquelle unveraenderlich mit save_raw_source.\n"
            "4. Fuehre INGEST gemaess AGENTS.md aus (neue sources/-Seite, bestehende concepts/ ueberarbeiten & mit [[Wikilinks]] verknuepfen, index.md & log.md pflegen).\n"
            "5. Beantworte die Forschungsfrage mit exakten Quellenpfaden und DOIs."
        )
    elif args.cmd == "ingest":
        src = Path(args.file)
        if not src.exists():
            sys.exit(f"Datei nicht gefunden: {src}")
        raw_content = src.read_text(encoding="utf-8")
        tools.save_raw_source(src.name, raw_content)
        user_prompt = (
            f"Die neue Rohquelle `raw/{src.name}` wurde abgelegt. "
            "Fuehre jetzt vollstaendiges INGEST gemaess AGENTS.md aus."
        )
    elif args.cmd == "query":
        save_hint = " Speichere die Synthese zudem unter wiki/answers/." if args.save_answer else ""
        user_prompt = f"Beantworte per QUERY gemaess AGENTS.md: {args.question}{save_hint}"
    else:
        user_prompt = "Fuehre jetzt vollstaendiges LINT gemaess AGENTS.md aus."

    messages = [
        {"role": "system", "content": schema},
        {"role": "user", "content": user_prompt},
    ]

    answer, trace = run_loop(messages, mode=args.cmd)
    print("\n================ ANTWORT ================\n")
    print(answer)

    if args.cmd in ("research", "query") and not args.no_verify:
        print("\n=== ISOLIERTER LITERATUR-PRUEF-SUBAGENT ===\n")
        ver = verifier.verify_report(
            answer,
            trace_cb=lambda k, t: trace.append({"kind": k, "mode": args.cmd, "text": t}),
        )
        print(ver["report"])
        ver_status = "BELEGT" if (ver["deterministic"]["passed_deterministic"] and "UNBELEGT" not in ver["report"]) else "UNBELEGT"
        trace.append(
            {
                "kind": "verifier_done",
                "mode": args.cmd,
                "verifier": {
                    "status": ver_status,
                    "passed_deterministic": ver["deterministic"]["passed_deterministic"],
                    "raw_refs": ver["deterministic"]["raw_refs"],
                    "missing_raw": ver["deterministic"]["missing_raw"],
                    "missing_links": ver["deterministic"]["missing_links"],
                    "dois": ver["deterministic"]["dois"],
                    "steps": ver["steps"],
                },
            }
        )

    trace_path = save_trace(args.cmd, trace)
    print(f"\nTrace gespeichert unter: {trace_path.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
