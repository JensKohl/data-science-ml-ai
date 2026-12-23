#!/usr/bin/env python3
"""
Erzeugt alle technischen SVG-Diagramme fuer Vorlesung 12 (Agentic AI) mit grosser,
hoersaaltauglicher Typografie und synchronisiert sie in:
  - assets/diagrams/
  - web/public/diagrams/
  - slides/public/diagrams/

Diagramme:
  1.  12-teneriffa-read-vs-write.drawio.svg
  2.  12-workflow-vs-agent.drawio.svg
  3.  12-agent-anatomie-xi.drawio.svg
  4.  12-react-sequenz-ablauf.drawio.svg
  5.  12-karpathy-llm-wiki.drawio.svg
  6.  12-multi-agent-muster.drawio.svg
  7.  12-lethal-trifecta-guardrails.drawio.svg
  8.  12-rsi-landkarte-und-loops.drawio.svg
  9.  12-huyen-stack-3schichten.drawio.svg
  10. 12-huyen-step1.drawio.svg .. 12-huyen-step8.drawio.svg (8 progressive Aufbau-Grafiken!)
  11. 12-career-coach-architektur.drawio.svg
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[3]
DEST_DIRS = [
    ROOT / "assets" / "diagrams",
    ROOT / "web" / "public" / "diagrams",
    ROOT / "slides" / "public" / "diagrams",
]

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', 'SFMono-Regular', Menlo, Consolas, monospace"

C = {
    "bg": "#ffffff",
    "ink": "#0f172a",
    "muted": "#475569",
    "petrol": "#0f5c6e",
    "petrol_bg": "#e8f3f6",
    "petrol_bd": "#7db8c6",
    "teal": "#1a7a6d",
    "teal_bg": "#e7f5f2",
    "teal_bd": "#7ac2b6",
    "amber": "#b8732a",
    "amber_bg": "#fdf3e7",
    "amber_bd": "#e5b57e",
    "slate": "#334155",
    "slate_bg": "#f1f5f9",
    "slate_bd": "#cbd5e1",
    "red": "#b91c1c",
    "red_bg": "#fef2f2",
    "red_bd": "#f5a5a5",
    "violet": "#5b4b8a",
    "violet_bg": "#f2effa",
    "violet_bd": "#b6a9db",
    "white": "#ffffff",
}


def svg_header(w: int, h: int, title: str) -> str:
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{escape(title)}">
  <defs>
    <style>
      text {{ font-family: {FONT}; }}
      .mono {{ font-family: {MONO}; }}
    </style>
    <marker id="arr-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C["slate"]}"/>
    </marker>
    <marker id="arr-petrol" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C["petrol"]}"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C["teal"]}"/>
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C["amber"]}"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C["red"]}"/>
    </marker>
    <marker id="arr-violet" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C["violet"]}"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="{C["bg"]}"/>
'''


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str, rx: int = 10, sw: float = 1.8, dash: str = "") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>\n'


def text_lines(
    x: float,
    y: float,
    lines: list[str],
    size: float = 13.5,
    weight: str = "400",
    fill: str = C["ink"],
    anchor: str = "start",
    lh: float = 19.0,
    cls: str = "",
) -> str:
    c_attr = f' class="{cls}"' if cls else ""
    out = []
    for idx, line in enumerate(lines):
        out.append(
            f'  <text x="{x}" y="{y + idx * lh:.1f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}"{c_attr}>{escape(line)}</text>\n'
        )
    return "".join(out)


def badge(x: float, y: float, w: float, h: float, label: str, fill: str, text_fill: str = "#ffffff", size: float = 12.5) -> str:
    return (
        f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h/2:.1f}" fill="{fill}"/>\n'
        f'  <text x="{x + w/2:.1f}" y="{y + h/2 + size*0.35:.1f}" font-size="{size}" font-weight="700" '
        f'fill="{text_fill}" text-anchor="middle">{escape(label)}</text>\n'
    )


def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "slate", sw: float = 2.2, dash: str = "", both: bool = False) -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    ms = f' marker-start="url(#arr-{color})"' if both else ""
    return f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{C[color]}" stroke-width="{sw}"{da}{ms} marker-end="url(#arr-{color})"/>\n'


def path_arrow(d: str, color: str = "slate", sw: float = 2.2, dash: str = "") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <path d="{d}" fill="none" stroke="{C[color]}" stroke-width="{sw}"{da} marker-end="url(#arr-{color})"/>\n'


def save_svg(name: str, content: str) -> None:
    for d in DEST_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(content, encoding="utf-8")
    print(f"Generated {name}")


# ==============================================================================
# 1. Teneriffa-Flug-Dialog: Read-Only-Suche vs. echte Write-Aktion
# ==============================================================================
def make_teneriffa() -> str:
    w, h = 1040, 395
    s = svg_header(w, h, "Grenzen klassischer Chatbots: Teneriffa-Flug-Dialog (Read-only vs. Write-Aktion)")
    s += text_lines(520, 30, ["Alltagsbeweis: Warum ein klassischer Chatbot suchen, aber nicht handeln kann"], 17, "700", C["ink"], "middle")

    # Left: Chat window mockup
    s += rect(24, 52, 560, 320, C["slate_bg"], C["slate_bd"], 12, 1.8)
    s += rect(24, 52, 560, 38, C["slate"], C["slate"], 12, 1.0)
    s += rect(24, 78, 560, 12, C["slate"], C["slate"], 0, 0)
    s += text_lines(44, 76, ["Chatbot-Dialog (klassisches LLM + reine Flugsuche)"], 13.5, "700", C["white"])

    # User bubble
    s += rect(280, 108, 286, 44, C["petrol"], C["petrol"], 16, 1.0)
    s += text_lines(423, 135, ["„Buch einen Flug nach Teneriffa!“"], 14.5, "700", C["white"], "middle")

    # Assistant bubble
    s += rect(42, 168, 524, 188, C["white"], C["slate_bd"], 12, 1.5)
    s += badge(58, 180, 165, 24, "READ-ONLY SUCHE", C["teal"], C["white"], 11.5)
    s += badge(234, 180, 200, 24, "KEINE WRITE-AKTION", C["red"], C["white"], 11.5)
    s += text_lines(58, 226, [
        "„Ich kann keine Flüge direkt für dich buchen, habe dir",
        "aber passende Verbindungen München → Teneriffa gesucht:",
        "• Günstigste Verbindung: Vueling ab 182 € (1 Stopp)",
        "• Direktflug: TUI fly ab 248 € (ca. 5 Std.)",
        "• Komfort-Direktflug: Condor ab 477 €",
        "Alle Details findest du über den externen Buchungslink.“",
    ], 13.5, "400", C["ink"], lh=21.0)

    # Right: Contrast cards
    s += rect(612, 52, 404, 148, C["teal_bg"], C["teal_bd"], 12, 2.0)
    s += badge(630, 66, 225, 26, "1. READ-ONLY (Heute Standard)", C["teal"], C["white"], 12.0)
    s += text_lines(630, 114, [
        "• Informationen abrufen (Web, Flugdaten, PDFs)",
        "• Texte formulieren, vergleichen, vorschlagen",
        "• Risiko gering: verändert nichts in der Außenwelt",
    ], 13.5, "500", C["ink"], lh=23.0)

    s += rect(612, 220, 404, 152, C["amber_bg"], C["amber_bd"], 12, 2.0)
    s += badge(630, 234, 245, 26, "2. WRITE-AKTION (Echter Agent)", C["amber"], C["white"], 12.0)
    s += text_lines(630, 282, [
        "• Buchung auslösen, bezahlen, E-Mail senden",
        "• Kalender & Datenbanken dauerhaft verändern",
        "• Braucht: Tools, Berechtigungen, Guardrails &",
        "  menschliche Freigabe (Human-in-the-Loop)!",
    ], 13.5, "500", C["ink"], lh=22.0)

    s += arrow(584, 195, 610, 130, "teal", 2.2)
    s += arrow(584, 285, 610, 295, "amber", 2.2)
    s += "</svg>\n"
    return s


# ==============================================================================
# 2. Workflows vs. Echte Agenten (Anthropic 2024 + Claude Code 101 Loop)
# ==============================================================================
def make_workflow_vs_agent() -> str:
    w, h = 1040, 420
    s = svg_header(w, h, "Workflows vs. echte Agenten und die Agentic Loop mit menschlichem Eingriff")
    s += text_lines(520, 30, ["Wann reicht ein Workflow, und wann braucht man einen echten Agenten?"], 17, "700", C["ink"], "middle")

    # Left box: Deterministic Workflow
    s += rect(24, 52, 460, 344, C["petrol_bg"], C["petrol_bd"], 12, 2.0)
    s += badge(42, 66, 250, 26, "A) DETERMINISTISCHER WORKFLOW", C["petrol"], C["white"], 12.0)
    s += text_lines(42, 114, ["Der Code legt die Schrittfolge fest (LLMs als möglicher Baustein):"], 13.0, "600", C["petrol"])

    # 3 steps
    for i, (lbl, x) in enumerate([("1. Extrahieren", 42), ("2. Prüfen", 190), ("3. Formatieren", 338)]):
        s += rect(x, 136, 128, 52, C["white"], C["petrol_bd"], 8, 1.8)
        s += text_lines(x + 64, 167, [lbl], 13.5, "700", C["ink"], "middle")
        if i < 2:
            s += arrow(x + 128, 162, x + 148, 162, "petrol", 2.0)

    s += text_lines(42, 222, [
        "Stärken:",
        "• Vorhersagbar, schnell, günstig und leicht testbar",
        "• Ideal für stabile, bekannte Abläufe (z. B. Rechnungen)",
        "",
        "Grenze:",
        "• Scheitert bei offenen, unvorhersehbaren Aufgaben, deren",
        "  Schrittzahl und Werkzeugwahl vorher nicht feststehen.",
    ], 13.2, "400", C["ink"], lh=21.5)

    # Right box: True Autonomous Agent (Claude Code 101 Loop)
    s += rect(512, 52, 504, 344, C["teal_bg"], C["teal_bd"], 12, 2.0)
    s += badge(530, 66, 270, 26, "B) ECHTER AGENT (AGENTIC LOOP)", C["teal"], C["white"], 12.0)
    s += text_lines(530, 114, ["Das LLM steuert selbst Schleife, Werkzeuge & Abbruch:"], 13.5, "600", C["teal"])

    # Inner loop frame (Claude Code 101 style)
    s += rect(530, 132, 468, 118, C["white"], C["teal"], 10, 2.0, dash="6,4")
    s += text_lines(544, 150, ["Agentic Loop (bis Ziel erreicht oder max_steps)"], 12.0, "700", C["teal"])

    boxes = [("1. Kontext sammeln", 544), ("2. Handeln (Tools)", 698), ("3. Prüfen (Verify)", 852)]
    for i, (lbl, bx) in enumerate(boxes):
        s += rect(bx, 164, 134, 44, C["petrol_bg"], C["petrol_bd"], 8, 1.6)
        s += text_lines(bx + 67, 191, [lbl], 12.5, "700", C["ink"], "middle")
        if i < 2:
            s += arrow(bx + 134, 186, bx + 154, 186, "petrol", 2.0)

    # Loop-back arrow inside box
    s += path_arrow("M 919 208 L 919 234 L 611 234 L 611 209", "teal", 2.0)
    s += text_lines(765, 229, ["wiederholen bei Fehlern / offenen Fragen"], 11.5, "600", C["teal"], "middle")

    # Orange human steering box below loop (from Claude Code 101!)
    s += rect(615, 272, 300, 44, C["amber_bg"], C["amber"], 10, 2.0)
    s += text_lines(765, 290, ["Mensch greift ein, lenkt oder ergänzt Kontext"], 12.5, "700", C["amber"], "middle")
    s += text_lines(765, 308, ["(Human-in-the-Loop während der Laufzeit)"], 11.5, "500", C["muted"], "middle")
    s += arrow(765, 272, 765, 252, "amber", 2.4)

    s += text_lines(530, 344, [
        "Goldene Regel (Anthropic 2024): Starten Sie immer mit dem",
        "einfachsten Workflow, nutzen Sie Agenten erst bei echtem Bedarf!",
    ], 13.0, "600", C["ink"], lh=19.5)
    s += "</svg>\n"
    return s


# ==============================================================================
# 3. Anatomie eines Agenten nach Xi et al. (2025) inkl. Embodiment
# ==============================================================================
def make_anatomie_xi() -> str:
    w, h = 1040, 490
    s = svg_header(w, h, "Struktur eines LLM-basierten Agenten nach Xi et al. (2025) mit moderner Rollen- und Sicherheits-Schicht")
    s += text_lines(520, 30, ["Anatomie eines LLM-Agenten (nach Xi et al., 2025 · ergänzt um Rollen- & Rechte-Schicht)"], 16.5, "700", C["ink"], "middle")

    # Outer Environment band
    s += rect(24, 52, 992, 416, C["slate_bg"], C["slate_bd"], 14, 1.8)
    s += text_lines(44, 76, ["UMWELT (Environment): Nutzer, Dateien, APIs, Web, Datenbanken, physische Welt"], 13.0, "700", C["muted"])

    # Inputs (Left)
    s += rect(42, 120, 212, 152, C["petrol_bg"], C["petrol"], 10, 2.0)
    s += badge(58, 132, 180, 24, "PERCEPTION / INPUTS", C["petrol"], C["white"], 11.5)
    s += text_lines(58, 178, [
        "• Text, Code, Dokumente",
        "• Bilder, Audio, Video",
        "• Kontext (Zeit, Ort, Rolle)",
        "• Auftragsrahmen & Ziel",
    ], 12.6, "500", C["ink"], lh=21.5)

    # Agent Core / Brain (Center-Left)
    s += rect(286, 102, 246, 188, C["teal_bg"], C["teal"], 12, 2.5)
    s += badge(314, 114, 190, 26, "AGENT CORE (GEHIRN)", C["teal"], C["white"], 12.0)
    s += text_lines(409, 160, [
        "Large Language Model",
        "+ Steuerungsschleife",
    ], 14.2, "700", C["ink"], "middle", lh=20.0)
    s += text_lines(304, 208, [
        "• Intent-Erkennung",
        "• Tool-Auswahl & Aufruf",
        "• Abbruch-Kriterium (max_steps)",
        "• Strukturierte Ausgaben",
    ], 12.6, "500", C["ink"], lh=20.0)

    # Cross-cutting Roles, Permissions & Guardrails gate (modern addition!)
    s += rect(42, 308, 490, 56, C["red_bg"], C["red"], 10, 2.0, dash="6,3")
    s += badge(56, 318, 242, 22, "ROLLEN-, RECHTE- & GUARDRAILS", C["red"], C["white"], 10.8)
    s += text_lines(308, 333, ["(Praxis-Ergänzung zu Xi et al.)"], 11.4, "600", C["red"])
    s += text_lines(56, 354, ["Auth · Least Privilege (Rechte) · Input-/Output-Check · Human-in-the-Loop"], 11.2, "600", C["ink"])

    # Right 3 cognitive modules: Memory, Knowledge Base, Planning & Reasoning
    mods = [
        ("MEMORY (Gedächtnis)", ["Short-Term: laufende Dialog-Historie & Tool-Feedback", "Long-Term: Sessions, Dateien, DB (CoALA 4 Typen)"], 94, C["violet_bg"], C["violet"], C["violet"]),
        ("KNOWLEDGE BASE (Wissen)", ["Fachdokumente, Datenbanken & Skills (*.md),", "Karpathy-LLM-Wiki, Ontologien und RAG-Indizes"], 204, C["petrol_bg"], C["petrol"], C["petrol"]),
        ("PLANNING & REASONING", ["Aufgabenzerlegung (CoT), ReAct-Schleife,", "Reflexion, Fehlerkorrektur und dynamische Planung"], 314, C["amber_bg"], C["amber"], C["amber"]),
    ]
    for title_m, lines_m, ym, bg_m, bd_m, col_m in mods:
        s += rect(586, ym, 408, 92, bg_m, bd_m, 10, 2.0)
        s += text_lines(604, ym + 26, [title_m], 13.5, "700", col_m)
        s += text_lines(604, ym + 51, lines_m, 12.8, "400", C["ink"], lh=20.0)
        s += arrow(532, 196, 584, ym + 46, "slate", 2.0, both=True)

    # Bottom 3 Action / Output boxes
    acts = [
        ("TEXTUAL OUTPUT", "Antwort, Bericht, HTML", 42, C["white"], C["slate"]),
        ("TOOLS (Werkzeuge)", "Dateien, Web-APIs, Code", 214, C["amber_bg"], C["amber"]),
        ("EMBODIMENT", "Roboter / UI / Umwelt", 386, C["violet_bg"], C["violet"]),
    ]
    for t_a, sub_a, xa, bga, bda in acts:
        s += rect(xa, 392, 160, 58, bga, bda, 10, 1.8)
        s += text_lines(xa + 80, 416, [t_a], 12.2, "700", bda, "middle")
        s += text_lines(xa + 80, 436, [sub_a], 11.8, "400", C["muted"], "middle")

    # Right bottom note box: Observability & Evals
    s += rect(586, 418, 408, 34, C["white"], C["slate_bd"], 8, 1.5)
    s += text_lines(790, 439, ["Querschnitt: Observability (Traces), MCP/A2A & Evals"], 12.2, "600", C["slate"], "middle")

    # Arrows
    s += arrow(254, 196, 284, 196, "petrol", 2.4)
    s += arrow(409, 290, 409, 306, "red", 2.2)
    s += arrow(148, 272, 148, 306, "red", 1.8, dash="4,3")
    s += arrow(122, 364, 122, 390, "slate", 2.0)
    s += arrow(294, 364, 294, 390, "amber", 2.2)
    s += arrow(466, 364, 466, 390, "violet", 2.0)

    s += "</svg>\n"
    return s


# ==============================================================================
# 4. 11-Schritte-UML-Sequenzdiagramm: Wie alles zusammenspielt (Original Folie 15)
# ==============================================================================
def make_react_sequenz() -> str:
    w, h = 1040, 540
    s = svg_header(w, h, "11-Schritte-Sequenzdiagramm: Zusammenspiel von Input, Core, Memory und Tools")
    s += text_lines(520, 28, ["Wie alles zusammenspielt: Der vollständige Ablauf einer Agenten-Anfrage"], 16.5, "700", C["ink"], "middle")

    cols = [
        ("Nutzer", 80, C["slate"]),
        ("Input & Guardrail", 252, C["petrol"]),
        ("Core (LLM + Loop)", 492, C["teal"]),
        ("Memory & Wiki", 738, C["violet"]),
        ("Tool-Sandbox", 944, C["amber"]),
    ]
    top_y, bot_y = 48, 518
    for lbl, cx, col in cols:
        s += rect(cx - 72, top_y, 144, 36, col, col, 8, 1.5)
        s += text_lines(cx, top_y + 23, [lbl], 12.8, "700", C["white"], "middle")
        s += f'  <line x1="{cx}" y1="{top_y + 36}" x2="{cx}" y2="{bot_y}" stroke="{C["slate_bd"]}" stroke-width="2" stroke-dasharray="6,5"/>\n'

    # Step 1: User -> Input & Guardrail
    s += arrow(80, 108, 242, 108, "petrol", 2.0)
    s += text_lines(161, 101, ["1. Anfrage (Text, Datei)"], 12.3, "600", C["ink"], "middle")

    # Step 2: Self-call on Input & Guardrail (clean UML self-loop!)
    s += rect(244, 108, 16, 66, C["petrol_bg"], C["petrol"], 3, 1.5)
    s += path_arrow("M 260 122 L 292 122 L 292 146 L 262 146", "petrol", 1.8)
    s += text_lines(300, 138, ["2. Input-Guardrail, Rollen-/Rechte-Check & Kontext-Aufbau"], 12.0, "600", C["petrol"])

    # Step 3: Input & Guardrail -> Core (clearly below Step 2!)
    s += arrow(260, 174, 482, 174, "petrol", 2.0)
    s += text_lines(371, 167, ["3. Initialisierter Agent-Prompt"], 12.3, "600", C["ink"], "middle")

    # Core activation bar inside loop (drawn BEFORE loop frame & badge so nothing cuts the pill!)
    s += rect(484, 174, 16, 316, C["teal_bg"], C["teal"], 3, 1.5)

    # Loop frame (Steps 4-10)
    s += rect(408, 192, 608, 276, "none", C["teal"], 10, 2.2, dash="8,4")
    s += badge(512, 198, 344, 24, "LOOP: Bis Ziel erreicht oder max_steps erreicht", C["teal"], C["white"], 11.5)

    # Step 4 & 5: Core <-> Memory & Wiki
    s += arrow(500, 242, 728, 242, "violet", 2.0)
    s += text_lines(614, 235, ["4. Kontext-, Skill- & Wiki-Abruf"], 12.2, "600", C["ink"], "middle")
    s += rect(730, 242, 16, 30, C["violet_bg"], C["violet"], 3, 1.5)
    s += arrow(730, 272, 502, 272, "violet", 2.0, dash="5,4")
    s += text_lines(614, 265, ["5. Relevante Infos & Historie"], 12.0, "500", C["muted"], "middle")

    # Step 6: Self-call THINK on Core
    s += path_arrow("M 500 294 L 534 294 L 534 316 L 502 316", "teal", 1.8)
    s += text_lines(544, 309, ["6. THINK: Plan erstellen / nächstes Tool wählen (LLM)"], 12.2, "700", C["teal"])

    # Step 7: ACT Core -> Tool-Sandbox
    s += arrow(500, 344, 934, 344, "amber", 2.2)
    s += text_lines(717, 337, ["7. ACT: Tool-Call (Rechteprüfung & Parameter-Validierung)"], 12.2, "600", C["ink"], "middle")

    # Step 8: Self-call Sandbox Execution
    s += rect(936, 344, 16, 58, C["amber_bg"], C["amber"], 3, 1.5)
    s += path_arrow("M 952 358 L 984 358 L 984 384 L 954 384", "amber", 1.8)
    s += rect(690, 360, 240, 24, C["white"], C["amber_bd"], 5, 1.0)
    s += text_lines(810, 376, ["8. Sandbox (safe_path / Freigabe)"], 11.8, "600", C["amber"], "middle")

    # Step 9: OBSERVE Tool-Sandbox -> Core
    s += arrow(936, 402, 502, 402, "amber", 2.2, dash="5,4")
    s += text_lines(717, 418, ["9. OBSERVE: Ergebnis / Fehler als <<<UNTRUSTED_TEXT>>>"], 12.2, "600", C["ink"], "middle")

    # Step 10: Self-call REFLECT on Core
    s += path_arrow("M 500 434 L 534 434 L 534 456 L 502 456", "teal", 1.8)
    s += text_lines(544, 449, ["10. REFLECT: Ziel erreicht, Retry oder nächster Schritt?"], 12.2, "700", C["teal"])

    # Step 11: Final answer + Output-Guardrail + Trace
    s += arrow(484, 496, 82, 496, "teal", 2.5)
    s += text_lines(283, 488, ["11. Output-Guardrail (Format, Fakten) → Finale Antwort + Trace"], 12.6, "700", C["teal"], "middle")

    s += "</svg>\n"
    return s


# ==============================================================================
# 5. Karpathys AGENTS.md-LLM-Wiki + Research- & Pruef-Subagent
# ==============================================================================
def make_karpathy_wiki() -> str:
    w, h = 1040, 445
    s = svg_header(w, h, "Karpathys AGENTS.md-LLM-Wiki mit Ingest, Query, Lint und Pruef-Subagent")
    s += text_lines(520, 28, ["Karpathys LLM-Wiki + Research- & Literatur-Prüf-Agent (Case Study A)"], 16.5, "700", C["ink"], "middle")

    # Column 1: Sources / Online Research + raw/
    s += rect(22, 54, 240, 150, C["petrol_bg"], C["petrol"], 10, 2.0)
    s += badge(36, 66, 212, 24, "1. RECHERCHE (0 API-Keys)", C["petrol"], C["white"], 11.5)
    s += text_lines(36, 112, [
        "• OpenAlex (Papers + DOIs)",
        "• arXiv (aktuelle Preprints)",
        "• Wikipedia & eigene Notizen",
        "• Web-Text als UNTRUSTED",
    ], 13.0, "500", C["ink"], lh=21.5)

    s += rect(22, 238, 240, 184, C["slate_bg"], C["slate"], 10, 2.2)
    s += badge(36, 250, 212, 24, "SCHICHT 1: ./raw/ (FIX)", C["slate"], C["white"], 11.5)
    s += text_lines(36, 294, [
        "Unveränderliche Rohquellen:",
        "• kalai2025_hallucinations.md",
        "• yao2022_react.md",
        "• eigene_vorlesungsnotiz.md",
    ], 12.5, "500", C["ink"], lh=21.0)
    s += text_lines(36, 398, ["Regel: Nie ändern/löschen!"], 12.5, "700", C["red"])

    s += arrow(142, 204, 142, 236, "petrol", 2.3)

    # Column 2: AGENTS.md Schema + 3 Operations
    s += rect(296, 54, 224, 368, C["amber_bg"], C["amber"], 10, 2.2)
    s += badge(310, 66, 196, 24, "SCHICHT 3: AGENTS.md", C["amber"], C["white"], 11.5)
    s += text_lines(310, 110, ["Schema & 3 Operationen:"], 13.0, "700", C["amber"])

    ops = [
        ("INGEST (Kaskade)", ["• sources/ neu anlegen", "• concepts/ überarbeiten", "• [[Wikilinks]] vernetzen", "• ## Widersprüche pflegen"], 124),
        ("QUERY (Ohne Vektor-DB)", ["• Erst index.md lesen", "• [[Wikilinks]] folgen", "• Synthese → answers/"], 234),
        ("LINT (Gesundheitscheck)", ["• Defekte Links & Orphans", "• Konflikte & Lücken"], 330),
    ]
    for ot, ol, oy in ops:
        oh = 96 if len(ol) == 4 else (82 if len(ol) == 3 else 76)
        s += rect(310, oy, 196, oh, C["white"], C["amber_bd"], 8, 1.6)
        s += text_lines(320, oy + 20, [ot], 12.5, "700", C["ink"])
        s += text_lines(320, oy + 38, ol, 11.8, "400", C["muted"], lh=16.5)

    # Column 3: ./wiki/ (LLM-maintained knowledge graph)
    s += rect(554, 54, 244, 368, C["teal_bg"], C["teal"], 10, 2.2)
    s += badge(568, 66, 216, 24, "SCHICHT 2: ./wiki/ (AKTIV)", C["teal"], C["white"], 11.5)
    wiki_boxes = [
        ("index.md & log.md", "Katalog (1 Zeile/Seite) + Chronik", 104, C["white"], C["teal"]),
        ("sources/*.md", "1 Zusammenfassung pro raw/-Datei", 168, C["white"], C["teal_bd"]),
        ("concepts/*.md", "Aktiv überarbeitet + [[Wikilinks]]", 232, C["white"], C["teal_bd"]),
        ("entities/*.md", "Personen, Modelle, Rechtsfälle", 296, C["white"], C["teal_bd"]),
        ("answers/*.md", "Gespeicherte Synthesen (Wiki)", 360, C["white"], C["teal_bd"]),
    ]
    for wt, wsub, wy, wbg, wbd in wiki_boxes:
        s += rect(568, wy, 216, 52, wbg, wbd, 8, 1.6)
        s += text_lines(580, wy + 22, [wt], 13.0, "700", C["ink"], cls="mono")
        s += text_lines(580, wy + 40, [wsub], 11.5, "400", C["muted"])

    # Column 4: Isolated Verifier Subagent
    s += rect(828, 54, 190, 368, C["violet_bg"], C["violet"], 10, 2.2)
    s += badge(840, 66, 166, 24, "PRÜF-SUBAGENT", C["violet"], C["white"], 11.5)
    s += text_lines(840, 112, [
        "Isolierter 2. Agent:",
        "• Leeres Gedächtnis",
        "• Nur Leserechte!",
        "  (Least Privilege)",
    ], 12.8, "600", C["ink"], lh=21.0)
    s += rect(840, 206, 166, 98, C["white"], C["violet_bd"], 8, 1.6)
    s += text_lines(850, 228, ["Prüft jede Quelle:"], 12.5, "700", C["violet"])
    s += text_lines(850, 248, [
        "• Existiert raw/-Pfad?",
        "• Stimmt OpenAlex-DOI?",
        "• Kein Mata-v.-Avianca!",
    ], 11.8, "500", C["ink"], lh=18.5)
    s += rect(840, 322, 166, 86, C["white"], C["slate_bd"], 8, 1.6)
    s += text_lines(850, 344, ["Prüf-Ampel:"], 12.5, "700", C["ink"])
    s += text_lines(850, 364, ["[BELEGT]"], 12.0, "700", C["teal"], cls="mono")
    s += text_lines(850, 381, ["[UNBELEGT]"], 12.0, "700", C["red"], cls="mono")
    s += text_lines(850, 398, ["[WIDERSPRUCH]"], 12.0, "700", C["amber"], cls="mono")

    # Connecting arrows
    s += arrow(262, 310, 294, 310, "slate", 2.2)
    s += arrow(520, 175, 552, 175, "amber", 2.4)
    s += arrow(552, 275, 520, 275, "teal", 2.2)
    s += arrow(798, 220, 826, 220, "violet", 2.4)

    s += "</svg>\n"
    return s


# ==============================================================================
# 6. Multi-Agenten-Muster (nach Yang et al. 2024: Kontrollfluss vs. Datenfluss!)
# ==============================================================================
def make_multi_agent() -> str:
    w, h = 1040, 415
    s = svg_header(w, h, "Multi-Agenten-Architekturen nach Yang et al. (2024)")
    s += text_lines(520, 28, ["Multi-Agenten-Muster: Arbeitsteilung, Kontext-Isolation & Datenfluß"], 16.5, "700", C["ink"], "middle")

    # Panel A: Orchestrator-Worker (Career Coach)
    s += rect(20, 52, 318, 340, C["petrol_bg"], C["petrol_bd"], 12, 1.9)
    s += badge(36, 66, 286, 24, "1. HIERARCHISCH (ORCHESTRATOR)", C["petrol"], C["white"], 11.5)
    s += rect(108, 108, 142, 42, C["petrol"], C["petrol"], 8, 1.0)
    s += text_lines(179, 134, ["Hauptagent"], 13.5, "700", C["white"], "middle")
    s += rect(36, 198, 130, 52, C["white"], C["petrol_bd"], 8, 1.6)
    s += text_lines(101, 220, ["Sub-Agent A"], 13.0, "700", C["ink"], "middle")
    s += text_lines(101, 238, ["(Job-Suche)"], 11.8, "400", C["muted"], "middle")
    s += rect(190, 198, 132, 52, C["white"], C["petrol_bd"], 8, 1.6)
    s += text_lines(256, 220, ["Sub-Agent B"], 13.0, "700", C["ink"], "middle")
    s += text_lines(256, 238, ["(Quellen-Prüfer)"], 11.8, "400", C["muted"], "middle")
    s += arrow(150, 150, 108, 196, "petrol", 2.0, both=True)
    s += arrow(208, 150, 250, 196, "petrol", 2.0, both=True)
    s += text_lines(36, 278, [
        "• Hauptagent delegiert Teilaufgaben",
        "• Jeder Sub-Agent startet mit leerem",
        "  Gedächtnis & minimalen Rechten",
        "• Nur kompakte Zusammenfassung",
        "  geht zurück (spart Kontext!)",
    ], 12.8, "500", C["ink"], lh=20.0)

    # Panel B: Control flow vs direct data flow (Yang et al. 2024)
    s += rect(360, 52, 320, 340, C["teal_bg"], C["teal_bd"], 12, 1.9)
    s += badge(376, 66, 288, 24, "2. KONTROLL- VS. DATENFLUSS", C["teal"], C["white"], 11.5)
    s += rect(452, 106, 136, 36, C["teal"], C["teal"], 8, 1.0)
    s += text_lines(520, 129, ["Orchestrator"], 13.0, "700", C["white"], "middle")
    s += rect(472, 174, 96, 36, C["amber_bg"], C["amber"], 18, 1.8)
    s += text_lines(520, 197, ["Nutzer"], 13.0, "700", C["amber"], "middle")
    s += rect(374, 234, 132, 42, C["white"], C["teal_bd"], 8, 1.6)
    s += text_lines(440, 260, ["Navigation-Agent"], 12.5, "700", C["ink"], "middle")
    s += rect(534, 234, 132, 42, C["white"], C["teal_bd"], 8, 1.6)
    s += text_lines(600, 260, ["Ticket-Agent"], 12.5, "700", C["ink"], "middle")
    # Control dashed, Data solid
    s += arrow(462, 142, 420, 232, "teal", 1.8, dash="5,4")
    s += arrow(578, 142, 620, 232, "teal", 1.8, dash="5,4")
    s += arrow(488, 210, 456, 232, "amber", 2.2, both=True)
    s += arrow(552, 210, 584, 232, "amber", 2.2, both=True)
    s += text_lines(376, 300, [
        "• Gestrichelt: Kontrolle via Orchestrator",
        "• Durchgezogen: Sensible Daten (Ort,",
        "  Zahlung) fließen direkt zw. Nutzer",
        "  & Spezial-Agent (Datenschutz!)",
    ], 12.8, "500", C["ink"], lh=20.0)

    # Panel C: Pipeline / Critic-Verifier
    s += rect(702, 52, 318, 340, C["violet_bg"], C["violet_bd"], 12, 1.9)
    s += badge(718, 66, 286, 24, "3. PIPELINE & REVIEW-PRÜFER", C["violet"], C["white"], 11.5)
    p_boxes = [("1. Suche", 714), ("2. Autor", 815), ("3. Prüfer", 916)]
    for i, (pl, px) in enumerate(p_boxes):
        fill_p = C["violet"] if i == 2 else C["white"]
        tf_p = C["white"] if i == 2 else C["ink"]
        s += rect(px, 128, 90, 50, fill_p, C["violet"], 8, 1.8)
        s += text_lines(px + 45, 158, [pl], 12.2, "700", tf_p, "middle")
        if i < 2:
            s += arrow(px + 90, 153, px + 99, 153, "violet", 2.0)
    # Feedback arrow from C back to B
    s += path_arrow("M 961 178 L 961 218 L 860 218 L 860 180", "red", 2.0, dash="5,3")
    s += text_lines(908, 236, ["Korrektur bei unbelegten Zitaten"], 11.8, "700", C["red"], "middle")

    s += text_lines(718, 278, [
        "• Feste Qualitätsstufen nacheinander",
        "• Unabhängiger Prüf-Agent kennt die",
        "  Denkfehler des Autors nicht",
        "• Direktes Muster hinter unserem",
        "  Literatur-Prüf-Subagenten!",
    ], 12.8, "500", C["ink"], lh=20.0)

    s += "</svg>\n"
    return s


# ==============================================================================
# 7. Lethal Trifecta (Willison 2025) & Defence-in-Depth Guardrails
# ==============================================================================
def make_lethal_trifecta() -> str:
    w, h = 1040, 425
    s = svg_header(w, h, "Das Lethal Trifecta der Agenten-Sicherheit und Defence-in-Depth Guardrails")
    s += text_lines(520, 28, ["Agenten-Sicherheit: Das „Lethal Trifecta“ und mehrschichtige Schutzschichten"], 16.5, "700", C["ink"], "middle")

    # Left: Lethal Trifecta Venn
    s += rect(20, 52, 466, 352, C["red_bg"], C["red_bd"], 12, 2.0)
    s += badge(36, 66, 330, 24, "DAS „LETHAL TRIFECTA“ (WILLISON 2025)", C["red"], C["white"], 11.5)

    # 3 translucent circles
    s += f'  <circle cx="190" cy="205" r="88" fill="{C["petrol"]}" fill-opacity="0.16" stroke="{C["petrol"]}" stroke-width="2.2"/>\n'
    s += f'  <circle cx="316" cy="205" r="88" fill="{C["amber"]}" fill-opacity="0.18" stroke="{C["amber"]}" stroke-width="2.2"/>\n'
    s += f'  <circle cx="253" cy="296" r="84" fill="{C["red"]}" fill-opacity="0.18" stroke="{C["red"]}" stroke-width="2.2"/>\n'

    s += text_lines(152, 185, ["1. Zugriff auf", "private Daten", "(CV, E-Mails, DB)"], 12.2, "700", C["petrol"], "middle", lh=16.5)
    s += text_lines(354, 185, ["2. Unvertrauens-", "würdiger Inhalt", "(Web, Jobtexte)"], 12.2, "700", C["amber"], "middle", lh=16.5)
    s += text_lines(253, 334, ["3. Aktion / Exfiltration nach außen", "(Write-Tools, E-Mail, HTTP-POST)"], 12.2, "700", C["red"], "middle", lh=16.5)

    # Center warning pill
    s += rect(202, 224, 102, 42, C["red"], C["white"], 8, 2.0)
    s += text_lines(253, 242, ["KRITISCH!"], 12.0, "700", C["white"], "middle")
    s += text_lines(253, 258, ["Datenabfluß"], 11.0, "600", C["white"], "middle")

    # Right: Defence in Depth (5 layers)
    s += rect(512, 52, 508, 352, C["teal_bg"], C["teal_bd"], 12, 2.0)
    s += badge(528, 66, 360, 24, "DEFENCE IN DEPTH: 5 SCHUTZSCHICHTEN", C["teal"], C["white"], 11.5)
    s += text_lines(528, 108, ["Ein Prompt ist nur eine Bitte: erst Code erzwingt Garantien:"], 13.0, "600", C["teal"])

    layers = [
        ("Schicht 1: Prompt-Regeln", "00_GUARDRAILS.md / AGENTS.md (Verbote & Rollen)", C["petrol"]),
        ("Schicht 2: Untrusted-Marking", "<<<UNTRUSTED_TEXT>>> + Injection-Muster-Scan", C["amber"]),
        ("Schicht 3: Sandbox & Least Privilege", "safe_path() + erlaubte Tool-Liste im Code erzwungen", C["teal"]),
        ("Schicht 4: Deterministischer Code-Check", "validate_arguments(), verify_grounding(), max_steps", C["violet"]),
        ("Schicht 5: Human-in-the-Loop", "Menschliche Freigabe vor kritischen Write-Aktionen", C["slate"]),
    ]
    for idx, (lt, ld, lcol) in enumerate(layers):
        ly = 124 + idx * 54
        s += rect(528, ly, 476, 46, C["white"], lcol, 8, 1.8)
        s += rect(528, ly, 10, 46, lcol, lcol, 3, 0)
        s += text_lines(548, ly + 19, [lt], 13.0, "700", lcol)
        s += text_lines(548, ly + 37, [ld], 12.2, "400", C["muted"])

    s += "</svg>\n"
    return s


# ==============================================================================
# 8. RSI Landkarte: Schmidhuber-Linie -> Ebene 1 (VL 12) vs. Ebene 2 (VL 13)
# ==============================================================================
def make_rsi_landkarte() -> str:
    w, h = 1040, 435
    s = svg_header(w, h, "Recursive Self-Improvement (RSI): Historie und 2-Ebenen-Landkarte")
    s += text_lines(520, 28, ["Recursive Self-Improvement (RSI): Von Schmidhuber (1987) zu modernen LLM-Loops"], 16.5, "700", C["ink"], "middle")

    # Top Timeline bar (Schmidhuber lineage)
    s += rect(22, 50, 996, 78, C["slate_bg"], C["slate_bd"], 10, 1.6)
    s += text_lines(38, 72, ["HISTORISCHE WURZELN (Primärquellen):"], 12.0, "700", C["slate"])
    milestones = [
        ("1950", "Turing", "Child Machine", 36),
        ("1964/65", "Solomonoff / Good", "Induktion / Explosion", 196),
        ("1983", "Lenat", "EURISKO (Heuristiken)", 382),
        ("1987–2013", "Schmidhuber", "Meta-Evol., Gödel M., PowerPlay", 576),
        ("2019", "Clune", "AI-GAs (3 Säulen)", 844),
    ]
    for yr, auth, desc, mx in milestones:
        s += text_lines(mx, 94, [f"{yr}: {auth}"], 12.2, "700", C["petrol"])
        s += text_lines(mx, 113, [desc], 11.5, "400", C["muted"])

    # Left: Level 1 (Inference-Time / Harness Self-Improvement: VL 12)
    s += rect(22, 148, 530, 268, C["teal_bg"], C["teal"], 12, 2.2)
    s += badge(38, 162, 395, 26, "EBENE 1: INFERENCE-TIME / HARNESS (FOKUS VL 12)", C["teal"], C["white"], 11.5)
    s += text_lines(38, 208, ["Modellgewichte θ bleiben EINGEFROREN! Verbessert wird das Umfeld:"], 13.0, "700", C["ink"])

    # Mini loop diagram
    loop1 = [("Kandidat\n(Skill/Code)", 38), ("Determinist.\nEvaluator", 172), ("Auswahl &\nMutation", 306), ("Besseres\nUmfeld", 436)]
    for i, (ll, lx) in enumerate(loop1):
        s += rect(lx, 224, 104, 48, C["white"], C["teal_bd"], 8, 1.6)
        s += text_lines(lx + 52, 244, ll.split("\n"), 11.8, "700", C["ink"], "middle", lh=15.5)
        if i < 3:
            s += arrow(lx + 104, 248, lx + 132, 248, "teal", 1.8)

    s += text_lines(38, 294, [
        "• Reflexion (2023): Fehlerdiagnose im Gedächtnis speichern",
        "• TextGrad (Nature 2025) & GEPA (2026): Prompt-/Pipeline-Optim.",
        "• Darwin Gödel Machine (2025): Empirische Benchmarks statt Beweis",
        "• AlphaEvolve (2025) & Karpathys autoresearch (val_bpb): Code-Evol.",
        "  Voraussetzung: schneller, rauscharmer, schreibgeschützter Prüfer!",
    ], 12.1, "500", C["ink"], lh=20.0)

    # Right: Level 2 (Weight-Level RSI: Bridge to VL 13)
    s += rect(574, 148, 444, 268, C["violet_bg"], C["violet"], 12, 2.2)
    s += badge(590, 162, 360, 26, "EBENE 2: WEIGHT-LEVEL RSI (BRÜCKE VL 13)", C["violet"], C["white"], 11.5)
    s += text_lines(590, 208, ["Modell aktualisiert seine EIGENEN GEWICHTE θ:"], 13.0, "700", C["ink"])

    # Concrete Math Example box (3 + 4 * 2 from Dr. Kohl's VL13 Slide 40!)
    s += rect(590, 224, 412, 114, C["white"], C["violet_bd"], 8, 1.8)
    s += text_lines(604, 244, ["STaR / RLVR am Mathebeispiel: „Löse 3 + 4 · 2“"], 12.8, "700", C["violet"])
    s += text_lines(604, 266, [
        "1. Generieren: Versuch A: (3+4)·2 = 14  |  Versuch B: 3+(4·2) = 11",
        "2. Verifier filtert: Versuch A verworfen (falsch), Versuch B behalten!",
        "3. Training: Gewichte θ auf eigenen richtigen Denkketten updaten",
    ], 11.8, "500", C["ink"], lh=19.0)
    s += text_lines(604, 326, ["→ Nächste Generation löst schwerere Aufgaben treffsicherer!"], 11.8, "700", C["teal"])

    s += text_lines(590, 360, [
        "• Vollständige Herleitung in Vorlesung 13: RLHF (PPO),",
        "  DPO, STaR, GRPO/RLVR (DeepSeek-R1) & harte Grenzen",
        "  (Reward Hacking & Model Collapse, Shumailov et al. 2024).",
    ], 12.3, "500", C["ink"], lh=18.5)

    s += "</svg>\n"
    return s


# ==============================================================================
# 9. Chip Huyens 3-Schichten-AI-Engineering-Stack (Huyen 2024/2025, S. 38)
# ==============================================================================
def make_huyen_3layers() -> str:
    w, h = 1040, 380
    s = svg_header(w, h, "Die 3 Schichten des AI-Engineering-Stacks nach Chip Huyen")
    s += text_lines(520, 30, ["Der 3-Schichten-AI-Engineering-Stack (nach Chip Huyen, 2025)"], 17, "700", C["ink"], "middle")

    rows = [
        ("Application Development", "Anwendungsebene (Fokus VL 11 & 12)", ["• AI-Benutzeroberfläche & Agenten-Schleife", "• Prompt Engineering & Context Construction (Wiki / RAG)", "• Guardrails, Tool-Anbindung & automatisierte Evals"], 64, C["petrol"], C["petrol_bg"], C["petrol_bd"]),
        ("Model Development", "Modellebene (Fokus VL 07–10 & 13)", ["• Modellarchitektur, Pre- & Post-Training (SFT, RLHF, DPO)", "• Dataset Engineering & Fine-Tuning", "• Inferenz-Optimierung (Quantisierung, KV-Cache, Evaluation)"], 168, C["amber"], C["amber_bg"], C["amber_bd"]),
        ("Infrastructure", "Infrastruktur- & Betriebsebene (Cloud / MLOps)", ["• Rechenleistung (GPUs / Apple Silicon / Cloud-Cluster)", "• Datenmanagement, Vektor-/SQL-Datenbanken & Caching", "• Model Serving, Gateways, Monitoring & OpenTelemetry"], 272, C["slate"], C["slate_bg"], C["slate_bd"]),
    ]
    for title_r, sub_r, bullets, ry, col_r, bg_r, bd_r in rows:
        s += rect(30, ry, 340, 86, col_r, col_r, 10, 1.5)
        s += text_lines(200, ry + 38, [title_r], 16.0, "700", C["white"], "middle")
        s += text_lines(200, ry + 62, [sub_r], 12.5, "500", "#e2e8f0", "middle")

        s += rect(390, ry, 620, 86, bg_r, bd_r, 10, 1.8)
        s += text_lines(412, ry + 26, bullets, 13.5, "500", C["ink"], lh=22.0)

    s += "</svg>\n"
    return s


# ==============================================================================
# 10. Chip Huyens 8-Stufen-Produktions-Architektur (8 progressive SVGs!)
#     Stufe 1 -> 8: Exakt die echten Komponenten inkl. 2 Caches & Read-only vs. Write!
# ==============================================================================
STEP_META = {
    1: ("Stufe 1: Einfachste Architektur", "Anfrage geht direkt an das LLM, noch ohne Kontext, Schutz oder Monitoring"),
    2: ("Stufe 2: Kontext-Erweiterung (RAG / Wiki / Daten)", "Exakte & semantische Suche bindet aktuelle Dokumente, Datenbanken und Historie an"),
    3: ("Stufe 3: Input- & Output-Guardrails", "Schutzfilter prüfen Eingaben (PII, Prompt Injection) und Ausgaben (Format, Sicherheit)"),
    4: ("Stufe 4: Model Gateway & Routing", "Einheitlicher Zugriff, Zugriffskontrolle, Intent-Router wählt günstiges vs. starkes Modell"),
    5: ("Stufe 5: Zwei-Stufen-Caching (Response + Retrieval)", "Exact & Semantic Cache senken Latenz und Token-Kosten, verlangen aber Zugriffsschutz!"),
    6: ("Stufe 6: Agentische Fähigkeiten (Read-only vs. Write!)", "ReAct-Schleife mit strikter Trennung: Read-only vor Input-Guardrails, Write erst hinter Output-Guardrails"),
    7: ("Stufe 7: Monitoring, Logging & Observability", "Logs, Traces (OpenTelemetry) & Metriken überwachen Latenz, Kosten, Fehler und Guardrail-Treffer"),
    8: ("Stufe 8: User-Feedback & Data Flywheel", "Explizites & implizites Nutzerfeedback speist Evals, Prompts und kontinuierliche Verbesserung"),
}


def make_huyen_step(step: int) -> str:
    w, h = 1040, 440
    title_s, sub_s = STEP_META[step]
    s = svg_header(w, h, f"Skalierbare Agentic-AI-Architektur nach Chip Huyen -- {title_s}")

    # Header bar
    s += badge(24, 16, 124, 28, f"STUFE {step} / 8", C["petrol"], C["white"], 13.0)
    s += text_lines(164, 36, [title_s], 16.5, "700", C["ink"])
    s += text_lines(24, 64, [sub_s], 13.0, "500", C["muted"])

    def sty(active_from: int, default_bg: str, default_bd: str, default_col: str) -> tuple[str, str, str, float]:
        if step == active_from:
            return (C["amber_bg"], C["amber"], C["amber"], 2.8)  # Highlight newly added step!
        return (default_bg, default_bd, default_col, 1.8)

    # User circle (always visible)
    s += f'  <circle cx="64" cy="242" r="32" fill="{C["slate_bg"]}" stroke="{C["slate"]}" stroke-width="2.2"/>\n'
    s += text_lines(64, 247, ["Nutzer"], 13.5, "700", C["ink"], "middle")

    # Step 5: Response Cache (between User and pipeline)
    if step >= 5:
        bg, bd, col, sw = sty(5, C["petrol_bg"], C["petrol"], C["petrol"])
        s += rect(122, 214, 92, 56, bg, bd, 10, sw)
        s += text_lines(168, 238, ["Response-"], 12.2, "700", col, "middle")
        s += text_lines(168, 255, ["Cache"], 12.2, "700", col, "middle")
        s += arrow(96, 242, 120, 242, "slate", 2.0)
        # Cached hit shortcut back to user
        s += path_arrow("M 168 214 L 168 174 L 64 174 L 64 208", "teal", 1.8, dash="5,4")
        s += text_lines(116, 167, ["Cache-Hit"], 11.0, "700", C["teal"], "middle")
    else:
        pass

    # Step 2: Context Construction + Databases
    if step >= 2:
        bg, bd, col, sw = sty(2, C["petrol_bg"], C["petrol"], C["petrol"])
        s += rect(256, 86, 224, 68, bg, bd, 10, sw)
        s += text_lines(368, 112, ["Context Construction"], 13.5, "700", col, "middle")
        s += text_lines(368, 132, ["RAG, Wiki, Historie, Query-Rewrite"], 11.5, "400", C["muted"], "middle")

        # Databases
        s += rect(516, 206, 198, 72, bg, bd, 10, sw)
        s += text_lines(615, 232, ["Datenbanken & Wissen"], 13.0, "700", col, "middle")
        s += text_lines(615, 251, ["SQL, Dokumente, Wiki,"], 11.5, "400", C["muted"], "middle")
        s += text_lines(615, 267, ["Historie, Vektor-DB"], 11.5, "400", C["muted"], "middle")

        # Step 5: Retrieval Cache
        if step >= 5:
            cbg, cbd, ccol, csw = sty(5, C["petrol_bg"], C["petrol"], C["petrol"])
            s += rect(366, 178, 112, 42, cbg, cbd, 8, csw)
            s += text_lines(422, 204, ["Retrieval-Cache"], 11.8, "700", ccol, "middle")
            s += path_arrow("M 516 226 L 496 226 L 496 199 L 480 199", "slate", 1.8)
            s += arrow(422, 178, 422, 156, "slate", 1.8)
        else:
            s += path_arrow("M 516 228 L 422 228 L 422 156", "slate", 2.0)

        # User/Cache -> Context Construction
        start_x = 214 if step >= 5 else 96
        s += path_arrow(f"M {start_x} 242 L 234 242 L 234 120 L 254 120", "slate", 2.2)

    # Step 3: Input Guardrails
    if step >= 3:
        bg, bd, col, sw = sty(3, C["teal_bg"], C["teal"], C["teal"])
        s += rect(520, 86, 196, 68, bg, bd, 10, sw)
        s += text_lines(618, 112, ["Input-Guardrails"], 13.5, "700", col, "middle")
        s += text_lines(618, 132, ["PII-Schutz, Prompt Injection"], 11.5, "400", C["muted"], "middle")
        s += arrow(480, 120, 518, 120, "slate", 2.2)

    # Right: LLM (Step 1-3) -> Model Gateway & Routing (Step 4+)
    if step < 4:
        bg, bd, col, sw = sty(1, C["petrol_bg"], C["petrol"], C["petrol"])
        s += rect(776, 140, 232, 146, bg, bd, 12, sw)
        s += text_lines(892, 198, ["LLM"], 19.0, "700", col, "middle")
        s += text_lines(892, 224, ["Text-Generierung"], 13.0, "500", C["muted"], "middle")
        if step == 1:
            s += arrow(96, 225, 774, 225, "petrol", 2.4)
            s += text_lines(435, 214, ["Anfrage (Prompt)"], 13.0, "600", C["petrol"], "middle")
            s += arrow(774, 260, 96, 260, "teal", 2.4)
            s += text_lines(435, 280, ["Antwort (Text)"], 13.0, "600", C["teal"], "middle")
        elif step == 2:
            s += path_arrow("M 480 120 L 892 120 L 892 138", "slate", 2.2)
            s += path_arrow("M 892 286 L 892 344 L 64 344 L 64 276", "teal", 2.2)
            s += text_lines(460, 336, ["Finale Antwort"], 12.5, "700", C["teal"], "middle")
        elif step == 3:
            s += path_arrow("M 716 120 L 892 120 L 892 138", "slate", 2.2)
    else:
        bg, bd, col, sw = sty(4, C["violet_bg"], C["violet"], C["violet"])
        s += rect(762, 108, 250, 186, bg, bd, 12, sw)
        s += text_lines(887, 134, ["Model Gateway"], 14.5, "700", col, "middle")
        s += text_lines(887, 152, ["Zugriffskontrolle, Limits, API"], 11.2, "400", C["muted"], "middle")
        for idx, (ml, my) in enumerate([("Intent-Routing (Klein vs. Groß)", 164), ("LLM-Generierung", 206), ("Scoring / Ranking", 248)]):
            s += rect(778, my, 218, 34, C["white"], bd, 7, 1.4)
            s += text_lines(887, my + 22, [ml], 12.0, "600", C["ink"], "middle")
        s += path_arrow("M 716 120 L 744 120 L 744 180 L 760 180", "slate", 2.2)

    # Step 3+: Output Guardrails
    if step >= 3:
        bg, bd, col, sw = sty(3, C["teal_bg"], C["teal"], C["teal"])
        s += rect(566, 312, 232, 68, bg, bd, 10, sw)
        s += text_lines(682, 336, ["Output-Guardrails"], 13.5, "700", col, "middle")
        s += text_lines(682, 356, ["Format, Fakten, Sicherheit, Mensch"], 11.5, "400", C["muted"], "middle")
        s += path_arrow("M 887 294 L 887 346 L 800 346", "slate", 2.2)
        # Output Guardrails -> User
        s += path_arrow("M 566 356 L 64 356 L 64 276", "teal", 2.2)
        s += text_lines(220, 372, ["Geprüfte finale Antwort"], 12.2, "700", C["teal"], "middle")
        if step >= 5:
            # Also populate Response Cache
            s += path_arrow("M 168 356 L 168 272", "slate", 1.8)

    # Step 6+: Agentic Capabilities (Read-only vs Write actions + ReAct feedback loop!)
    if step >= 6:
        rbg, rbd, rcol, rsw = sty(6, C["petrol_bg"], C["petrol"], C["petrol"])
        s += rect(266, 232, 214, 58, rbg, rbd, 10, rsw)
        s += text_lines(373, 255, ["Read-only Actions"], 12.8, "700", rcol, "middle")
        s += text_lines(373, 273, ["Websuche, SQL-Read, Dateien"], 11.2, "400", C["muted"], "middle")
        s += arrow(373, 232, 392, 222, "petrol", 1.8)

        # Write actions strictly BEHIND Output Guardrails (red/amber security highlight!)
        wbg = C["red_bg"] if step == 6 else C["amber_bg"]
        wbd = C["red"] if step == 6 else C["amber"]
        wsw = 2.8 if step == 6 else 2.0
        s += rect(288, 304, 216, 44, wbg, wbd, 10, wsw)
        s += text_lines(396, 323, ["WRITE ACTIONS (Kritisch!)"], 12.2, "700", wbd, "middle")
        s += text_lines(396, 339, ["Buchung, E-Mail, DB-Update"], 11.2, "500", C["ink"], "middle")
        s += path_arrow("M 566 338 L 506 338", "red", 2.2)

        # Agentic feedback loop back to Context Construction
        s += path_arrow("M 530 356 L 530 388 L 244 388 L 244 134 L 254 134", "amber", 2.2, dash="6,3")
        s += text_lines(388, 383, ["ReAct-Rückführung (nächster Schritt)"], 11.5, "700", C["amber"], "middle")

    # Step 7+: Observability / Monitoring / OpenTelemetry banner
    if step >= 7:
        obg, obd, ocol, osw = sty(7, C["slate_bg"], C["slate"], C["slate"])
        s += rect(24, 396, 616, 34, obg, obd, 8, osw)
        s += text_lines(332, 418, ["Observability & Monitoring: Logs, OpenTelemetry Traces/Spans, Kosten- & Fehler-Metriken"], 12.2, "700", ocol, "middle")

    # Step 8: User Feedback & Data Flywheel
    if step >= 8:
        fbg, fbd, fcol, fsw = sty(8, C["amber_bg"], C["amber"], C["amber"])
        s += rect(658, 396, 354, 34, fbg, fbd, 8, fsw)
        s += text_lines(835, 418, ["User-Feedback (Explizit/Implizit) → Data Flywheel"], 12.2, "700", fcol, "middle")
        s += arrow(64, 276, 64, 394, "amber", 1.8, dash="4,3")

    s += "</svg>\n"
    return s


# ==============================================================================
# 11. Career Coach Architektur (Mapping auf Xi et al. + 6 Kernmodule)
# ==============================================================================
def make_career_coach() -> str:
    w, h = 1040, 445
    s = svg_header(w, h, "Architektur des Career-Coach-Agenten (UseCase_LLMAgent_Teaching)")
    s += text_lines(520, 28, ["Case Study B: Architektur des Career Coach (UseCase_LLMAgent_Teaching)"], 16.5, "700", C["ink"], "middle")

    # Top: Student + UI
    s += rect(350, 48, 340, 48, C["slate"], C["slate"], 10, 1.5)
    s += text_lines(520, 70, ["Studierende  ↔  Interface (ui.py / Terminal)"], 13.5, "700", C["white"], "middle")
    s += text_lines(520, 88, ["Tabs: Agent Log · What the LLM sees · Guardrails"], 11.5, "400", "#cbd5e1", "middle")

    # Left: Skills & Guardrails
    s += rect(24, 128, 250, 144, C["amber_bg"], C["amber"], 10, 2.0)
    s += badge(38, 140, 222, 24, "SKILLS & REGELN (skills/*.md)", C["amber"], C["white"], 11.2)
    s += text_lines(38, 184, [
        "• 00_GUARDRAILS.md (immer)",
        "• 9 Skills on-demand via",
        "  load_skill() (Progressive",
        "  Disclosure: z. B. match_jobs)",
    ], 12.5, "500", C["ink"], lh=20.5)

    # Center: Agent Core
    s += rect(316, 128, 408, 144, C["teal_bg"], C["teal"], 12, 2.4)
    s += badge(360, 140, 320, 26, "AGENT CORE (agent.py + llm.py)", C["teal"], C["white"], 12.0)
    s += text_lines(520, 188, ["run_loop(): THINK → DECIDE → ACT → OBSERVE"], 13.5, "700", C["ink"], "middle")
    s += text_lines(334, 214, [
        "• Kurzzeitgedächtnis = Nachrichtenliste (zustandsloses LLM!)",
        "• llm.py: OpenAI-kompatibel (Mistral, Gemini, Ollama lokal)",
        "• Limits: max_steps = 25, Kontextlimit & trace() Protokoll",
    ], 12.2, "500", C["ink"], lh=19.5)

    # Right: Guardrails & Evals
    s += rect(766, 128, 250, 144, C["red_bg"], C["red"], 10, 2.0)
    s += badge(780, 140, 222, 24, "SICHERHEIT & QUALITÄT", C["red"], C["white"], 11.2)
    s += text_lines(780, 184, [
        "• guardrails.py: mark_untrusted",
        "  & verify_grounding()",
        "• tests/evals.py: 9 Fälle",
        "  (--runs 5, --selftest, CI)",
    ], 12.5, "500", C["ink"], lh=20.5)

    # Bottom row: Tools, Sub-Agent, Data/World
    s += rect(24, 312, 320, 112, C["petrol_bg"], C["petrol"], 10, 2.0)
    s += badge(38, 324, 210, 24, "TOOLS (tools.py)", C["petrol"], C["white"], 11.5)
    s += text_lines(38, 368, [
        "• @tool + validate_arguments()",
        "• safe_path() Sandbox (nur data/)",
        "• render_resume_html, ask_user",
    ], 12.5, "500", C["ink"], lh=19.5)

    s += rect(376, 312, 300, 112, C["violet_bg"], C["violet"], 10, 2.0)
    s += badge(390, 324, 245, 24, "SUB-AGENT (subagents.py)", C["violet"], C["white"], 11.5)
    s += text_lines(390, 368, [
        "• Zweite Schleife, leeres Gedächtnis",
        "• Nur 7 von 13 Tools (Least Privilege)",
        "• Gibt nur Kurz-Tabelle zurück",
    ], 12.5, "500", C["ink"], lh=19.5)

    s += rect(708, 312, 308, 112, C["slate_bg"], C["slate"], 10, 2.0)
    s += badge(722, 324, 260, 24, "MEMORY (data/) & UMWELT", C["slate"], C["white"], 11.5)
    s += text_lines(722, 368, [
        "• master_cv.md, jobs/, output/*.html",
        "• sessions/ & traces/*.jsonl",
        "• Arbeitsagentur-API (live)",
    ], 12.5, "500", C["ink"], lh=19.5)

    # Arrows
    s += arrow(520, 96, 520, 126, "slate", 2.2, both=True)
    s += arrow(274, 200, 324, 200, "amber", 2.2)
    s += arrow(714, 200, 764, 200, "red", 2.2, both=True)
    s += arrow(410, 272, 230, 310, "petrol", 2.2, both=True)
    s += arrow(520, 272, 520, 310, "violet", 2.2, both=True)
    s += arrow(676, 368, 706, 368, "slate", 2.0, both=True)
    s += path_arrow("M 344 388 L 360 388 L 360 434 L 860 434 L 860 426", "slate", 1.8)

    s += "</svg>\n"
    return s


def main() -> None:
    save_svg("12-teneriffa-read-vs-write.drawio.svg", make_teneriffa())
    save_svg("12-workflow-vs-agent.drawio.svg", make_workflow_vs_agent())
    save_svg("12-agent-anatomie-xi.drawio.svg", make_anatomie_xi())
    save_svg("12-react-sequenz-ablauf.drawio.svg", make_react_sequenz())
    save_svg("12-karpathy-llm-wiki.drawio.svg", make_karpathy_wiki())
    save_svg("12-multi-agent-muster.drawio.svg", make_multi_agent())
    save_svg("12-lethal-trifecta-guardrails.drawio.svg", make_lethal_trifecta())
    save_svg("12-rsi-landkarte-und-loops.drawio.svg", make_rsi_landkarte())
    save_svg("12-huyen-stack-3schichten.drawio.svg", make_huyen_3layers())
    for step in range(1, 9):
        save_svg(f"12-huyen-step{step}.drawio.svg", make_huyen_step(step))
    save_svg("12-career-coach-architektur.drawio.svg", make_career_coach())


if __name__ == "__main__":
    main()
