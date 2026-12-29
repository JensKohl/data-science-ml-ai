#!/usr/bin/env python3
"""
Erzeugt alle 7 technischen SVG-Diagramme fuer Vorlesung 13 (Reinforcement Learning)
und den Kurs-Abschluss (DE & EN ueber --lang de|en|all) mit grosser, hoersaaltauglicher
Typografie, echten SVG-Subscripts (<tspan baseline-shift="sub">), echtem haengendem
Einzug ueber x-Offsets (keine fuehrenden Leerzeichen), ohne Quellenangaben im Bild,
striktem Rot-Protokoll und synchronisiert sie in:
  - assets/diagrams/{,en/}
  - web/public/diagrams/{,en/}
  - slides/public/diagrams/{,en/}
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[3]
BASE_DEST_DIRS = [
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
    "sky": "#1e3a5f",
    "sky_bg": "#dbeafe",
    "sky_bd": "#60a5fa",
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

_SCRIPT_RE = re.compile(r"([_^])\{([^}]+)\}")


def render_math_text(s: str) -> str:
    """Konvertiert _{...} und ^{...} in saubere SVG-<tspan>-Tief-/Hochstellungen."""
    parts: list[str] = []
    pos = 0
    for m in _SCRIPT_RE.finditer(s):
        if m.start() > pos:
            parts.append(escape(s[pos : m.start()]))
        kind, inner = m.group(1), escape(m.group(2))
        shift = "sub" if kind == "_" else "super"
        parts.append(f'<tspan baseline-shift="{shift}" font-size="72%">{inner}</tspan>')
        pos = m.end()
    if pos < len(s):
        parts.append(escape(s[pos:]))
    return "".join(parts)


def svg_header(w: int, h: int, title: str) -> str:
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{escape(title)}">
  <defs>
    <style>
      text {{ font-family: {FONT}; }}
      .mono {{ font-family: {MONO}; }}
    </style>
    <marker id="arr-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C['slate']}"/>
    </marker>
    <marker id="arr-petrol" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C['petrol']}"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C['teal']}"/>
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C['amber']}"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C['red']}"/>
    </marker>
    <marker id="arr-violet" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C['violet']}"/>
    </marker>
    <marker id="arr-sky" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C['sky']}"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="{C['bg']}"/>
'''


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str, rx: int = 10, sw: float = 1.8, dash: str = "") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>\n'


def txt(x: float, y: float, s: str, size: float = 14, weight: str = "500", fill: str = C["ink"], anchor: str = "start", cls: str = "") -> str:
    c = f' class="{cls}"' if cls else ""
    return f'  <text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{c}>{render_math_text(s)}</text>\n'


def multiline(x: float, y: float, lines: list[str], size: float = 13.5, lh: float = 19, weight: str = "500", fill: str = C["ink"], anchor: str = "start", cls: str = "") -> str:
    out = ""
    for i, line in enumerate(lines):
        out += txt(x, y + i * lh, line, size=size, weight=weight, fill=fill, anchor=anchor, cls=cls)
    return out


def bullet_list(
    x: float,
    y: float,
    items: list[list[str]],
    size: float = 13.0,
    lh: float = 19.5,
    item_gap: float = 3.0,
    indent: float = 13.0,
    weight: str = "500",
    fill: str = C["slate"],
    bullet_fill: str | None = None,
) -> str:
    """Rendert Aufzaehlungen mit echtem haengendem Einzug ueber x-Offset (nie fuehrende Leerzeichen)."""
    out = ""
    cy = y
    bf = bullet_fill or fill
    for lines in items:
        out += txt(x, cy, "•", size=size, weight="700", fill=bf)
        for j, line in enumerate(lines):
            out += txt(x + indent, cy + j * lh, line, size=size, weight=weight, fill=fill)
        cy += len(lines) * lh + item_gap
    return out


def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "slate", sw: float = 2.2, dash: str = "") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{C[color]}" stroke-width="{sw}"{da} marker-end="url(#arr-{color})"/>\n'


def path_arrow(d: str, color: str = "slate", sw: float = 2.2, dash: str = "") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <path d="{d}" fill="none" stroke="{C[color]}" stroke-width="{sw}"{da} marker-end="url(#arr-{color})"/>\n'


def badge(x: float, y: float, w: float, h: float, label: str, fill: str, fg: str = C["white"], size: float = 12) -> str:
    return (
        f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h/2:.1f}" fill="{fill}"/>\n'
        + txt(x + w / 2, y + h * 0.69, label, size=size, weight="700", fill=fg, anchor="middle")
    )


def save_svg(filename: str, content: str, lang: str = "de") -> None:
    for base in BASE_DEST_DIRS:
        d = base / "en" if lang == "en" else base
        d.mkdir(parents=True, exist_ok=True)
        (d / filename).write_text(content, encoding="utf-8")
    prefix = "en/" if lang == "en" else ""
    print(f"Wrote {prefix}{filename}")


# ---------------------------------------------------------------------------
# 1. Die drei ML-Paradigmen im Vergleich
# ---------------------------------------------------------------------------
def build_ml_paradigmen(lang: str = "de") -> str:
    en = lang == "en"
    w, h = 1120, 440
    s = svg_header(
        w,
        h,
        "Comparison of the three major Machine Learning paradigms"
        if en
        else "Die drei Paradigmen des Machine Learning im Vergleich",
    )
    s += txt(
        560,
        34,
        "The Three Major Paradigms of Machine Learning"
        if en
        else "Die drei großen Paradigmen des Machine Learning",
        size=20,
        weight="700",
        anchor="middle",
    )
    s += txt(
        560,
        56,
        "Lecture 13 completes the circle with the third paradigm: learning from interaction and reward"
        if en
        else "Vorlesung 13 schließt den Kreis mit dem dritten Paradigma: Lernen durch Interaktion und Belohnung",
        size=13.5,
        fill=C["muted"],
        anchor="middle",
    )

    if en:
        cols = [
            {
                "x": 28, "title": "1. Unsupervised Learning", "badge": "Lec 03",
                "bg": C["slate_bg"], "bd": C["slate_bd"], "accent": C["slate"],
                "ziel": "Discover hidden structure",
                "daten": "Inputs X only (no labels y)",
                "feedback": "No teacher, no reward",
                "bsp": "K-Means, Isolation Forest, Embeddings",
                "komp": "Compresses data into clusters / vectors",
            },
            {
                "x": 384, "title": "2. Supervised Learning", "badge": "Lec 04–08",
                "bg": C["sky_bg"], "bd": C["sky_bd"], "accent": C["sky"],
                "ziel": "Predict mapping X → y",
                "daten": "Fixed pairs (X, y) with ground truth",
                "feedback": "Immediate error per example (loss)",
                "bsp": "Regression, XGBoost, MLP, CNN",
                "komp": "Compresses examples into a predictor",
            },
            {
                "x": 740, "title": "3. Reinforcement Learning", "badge": "Lec 13",
                "bg": C["petrol_bg"], "bd": C["petrol"], "accent": C["petrol"],
                "ziel": "Maximize long-term reward",
                "daten": "Sequences from own interaction",
                "feedback": "Delayed reward (often only at the end)",
                "bsp": "Q-Learning, PPO, AlphaZero, RLVR/GRPO",
                "komp": "Compresses episodes into a policy π",
            },
        ]
        row_labels = ("Goal:", "Data Source:", "Feedback:", "Methods:", "Compression:")
    else:
        cols = [
            {
                "x": 28, "title": "1. Unüberwachtes Lernen", "badge": "VL 03",
                "bg": C["slate_bg"], "bd": C["slate_bd"], "accent": C["slate"],
                "ziel": "Verborgene Strukturen finden",
                "daten": "Nur Eingaben X (ohne Labels y)",
                "feedback": "Kein Lehrer, keine Belohnung",
                "bsp": "K-Means, Isolation Forest, Embeddings",
                "komp": "Komprimiert Daten in Cluster / Vektoren",
            },
            {
                "x": 384, "title": "2. Überwachtes Lernen", "badge": "VL 04–08",
                "bg": C["sky_bg"], "bd": C["sky_bd"], "accent": C["sky"],
                "ziel": "Abbildung X → y vorhersagen",
                "daten": "Feste Paare (X, y) mit Musterlösung",
                "feedback": "Sofortiger Fehler pro Beispiel (Loss)",
                "bsp": "Regression, XGBoost, MLP, CNN",
                "komp": "Komprimiert Beispiele in Vorhersagefunktion",
            },
            {
                "x": 740, "title": "3. Reinforcement Learning", "badge": "VL 13",
                "bg": C["petrol_bg"], "bd": C["petrol"], "accent": C["petrol"],
                "ziel": "Langfristige Belohnung maximieren",
                "daten": "Sequenzen aus eigener Interaktion",
                "feedback": "Verzögerter Reward (oft erst am Ende)",
                "bsp": "Q-Learning, PPO, AlphaZero, RLVR/GRPO",
                "komp": "Komprimiert Episoden in Strategie (Policy π)",
            },
        ]
        row_labels = ("Ziel:", "Datenbasis:", "Rückmeldung:", "Verfahren:", "Kompression:")

    for c in cols:
        x = c["x"]
        sw = 2.8 if "13" in c["badge"] else 1.8
        s += rect(x, 76, 352, 342, c["bg"], c["bd"], rx=12, sw=sw)
        s += rect(x, 76, 352, 46, c["accent"], c["accent"], rx=12, sw=1)
        s += f'  <rect x="{x}" y="106" width="352" height="16" fill="{c["accent"]}"/>\n'
        s += txt(x + 16, 105, c["title"], size=16, weight="700", fill=C["white"])
        bw = 82 if en else 76
        s += badge(x + 352 - bw - 12, 87, bw, 24, c["badge"], C["white"], fg=c["accent"], size=11.5)

        vals = (c["ziel"], c["daten"], c["feedback"], c["bsp"], c["komp"])
        ry = 148
        for k, v in zip(row_labels, vals):
            s += rect(x + 14, ry - 18, 324, 46, C["white"], c["bd"], rx=8, sw=1.1)
            s += txt(x + 24, ry - 1, k, size=12, weight="700", fill=c["accent"])
            s += txt(x + 24, ry + 18, v, size=13, weight="500", fill=C["ink"])
            ry += 54

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 2. Die RL-Grundschleife (echter haengender Einzug + saubere Pfeil-Abstaende)
# ---------------------------------------------------------------------------
def build_rl_schleife(lang: str = "de") -> str:
    en = lang == "en"
    w, h = 1120, 490
    s = svg_header(
        w,
        h,
        "Reinforcement Learning loop: agent, environment, state, action, and reward"
        if en
        else "Reinforcement-Learning-Grundschleife: Agent, Umwelt, Zustand, Aktion und Belohnung",
    )
    s += txt(
        560,
        34,
        "The Core Loop of Reinforcement Learning" if en else "Die Grundschleife des Reinforcement Learning",
        size=20,
        weight="700",
        anchor="middle",
    )
    s += txt(
        560,
        56,
        "The agent's own actions change the environment and all future training data"
        if en
        else "Eigene Aktionen verändern die Umwelt und damit alle künftigen Trainingsdaten",
        size=13.5,
        fill=C["muted"],
        anchor="middle",
    )

    # Arrows behind nodes
    s += path_arrow("M 414 148 C 506 86, 614 86, 706 148", color="petrol", sw=3.0)
    s += path_arrow("M 706 232 C 614 252, 506 252, 414 232", color="amber", sw=2.6, dash="6,4")
    s += path_arrow("M 706 266 C 614 342, 506 342, 414 266", color="teal", sw=3.0)

    # Agent box
    s += rect(54, 122, 360, 174, C["petrol_bg"], C["petrol"], rx=14, sw=2.5)
    s += badge(74, 138, 118, 26, "AGENT", C["petrol"], size=12.5)
    s += txt(
        74,
        190,
        "Decides via Policy π" if en else "Entscheidet nach Strategie (Policy π)",
        size=15,
        weight="700",
        fill=C["ink"],
    )
    s += bullet_list(
        74,
        218,
        [
            ["Often starts without knowing rules"],
            ["Selects action A_{t} in state S_{t}"],
            ["Updates weights θ from experience"],
        ]
        if en
        else [
            ["Kennt Startregeln oft nicht im Voraus"],
            ["Wählt Aktion A_{t} im Zustand S_{t}"],
            ["Paßt Gewichte θ aus Erfahrung an"],
        ],
        size=13,
        lh=19,
        item_gap=4,
        fill=C["slate"],
        bullet_fill=C["petrol"],
    )

    # Environment box
    s += rect(706, 122, 360, 174, C["teal_bg"], C["teal"], rx=14, sw=2.5)
    s += badge(726, 138, 146 if en else 178, 26, "ENVIRONMENT" if en else "UMWELT (ENVIRONMENT)", C["teal"], size=12)
    s += txt(726, 190, "Reacts to action A_{t}" if en else "Reagiert auf Aktion A_{t}", size=15, weight="700", fill=C["ink"])
    s += bullet_list(
        726,
        218,
        [
            ["Game world, simulator, robot, or", "Python verifier (for LLMs / RLVR)"],
            ["Returns new state S_{t+1} & R_{t+1}"],
        ]
        if en
        else [
            ["Spielwelt, Simulator, Roboter oder", "Python-Verifier (bei LLMs / RLVR)"],
            ["Liefert neuen Zustand S_{t+1} & R_{t+1}"],
        ],
        size=13,
        lh=19,
        item_gap=6,
        fill=C["slate"],
        bullet_fill=C["teal"],
    )

    # Edge label pills
    s += rect(452, 84, 216, 44, C["white"], C["petrol_bd"], rx=8, sw=1.5)
    s += txt(560, 103, "Action A_{t}" if en else "Aktion A_{t}", size=14.5, weight="700", fill=C["petrol"], anchor="middle")
    s += txt(
        560,
        121,
        "e.g., jump, steer, next token" if en else "z. B. Springen, Lenken, Token",
        size=12,
        fill=C["muted"],
        anchor="middle",
    )

    s += rect(446, 224, 228, 36, C["amber_bg"], C["amber_bd"], rx=8, sw=1.5)
    s += txt(
        560,
        247,
        "Reward R_{t+1}" if en else "Belohnung (Reward) R_{t+1}",
        size=13.5,
        weight="700",
        fill=C["amber"],
        anchor="middle",
    )

    s += rect(438, 298, 244, 44, C["white"], C["teal_bd"], rx=8, sw=1.5)
    s += txt(
        560,
        317,
        "New State S_{t+1}" if en else "Neuer Zustand (State) S_{t+1}",
        size=14,
        weight="700",
        fill=C["teal"],
        anchor="middle",
    )
    s += txt(
        560,
        335,
        "pixels, sensor readings, text context" if en else "Pixelbild, Sensorwerte, Textkontext",
        size=11.8,
        fill=C["muted"],
        anchor="middle",
    )

    # Bottom contrast bar
    s += rect(54, 366, 1012, 104, C["slate_bg"], C["slate_bd"], rx=10, sw=1.5)
    s += txt(
        74,
        390,
        "Three Key Differences from Supervised Learning (Lectures 04–08):"
        if en
        else "Drei Kernunterschiede zum Überwachten Lernen (VL 04–08):",
        size=13.5,
        weight="700",
        fill=C["ink"],
    )

    diffs = (
        [
            (74, "1. No fixed dataset", "Own actions shape all future data."),
            (412, "2. Delayed feedback", "Impact often shows many steps later."),
            (750, "3. Long-term goal G_{t}", "Maximizes discounted total return."),
        ]
        if en
        else [
            (74, "1. Kein fertiger Datensatz", "Eigene Aktionen steuern alle künftigen Daten."),
            (412, "2. Verzögertes Feedback", "Wirkung zeigt sich oft erst viele Schritte später."),
            (750, "3. Langfristiges Ziel G_{t}", "Maximiert die diskontierte Gesamtsumme."),
        ]
    )
    for dx, head, body in diffs:
        s += rect(dx, 402, 296, 54, C["white"], C["slate_bd"], rx=8, sw=1.1)
        s += txt(dx + 12, 422, head, size=12.5, weight="700", fill=C["petrol"])
        s += txt(dx + 12, 443, body, size=11.8, fill=C["slate"])

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 3. Taxonomie der RL-Verfahren
# ---------------------------------------------------------------------------
def build_rl_taxonomie(lang: str = "de") -> str:
    en = lang == "en"
    w, h = 1120, 488
    s = svg_header(
        w,
        h,
        "Taxonomy of the four major families of Reinforcement Learning"
        if en
        else "Taxonomie der vier großen Familien des Reinforcement Learning",
    )
    s += txt(
        560,
        34,
        "Overview: The Four Major Families of Reinforcement Learning"
        if en
        else "Überblick: Die vier großen Familien des Reinforcement Learning",
        size=20,
        weight="700",
        anchor="middle",
    )
    s += txt(
        560,
        56,
        "Organized by internal structure learned: what exactly does the agent learn?"
        if en
        else "Einordnung nach der gelernten internen Struktur: Was genau lernt der Agent?",
        size=13.5,
        fill=C["muted"],
        anchor="middle",
    )

    # Connector arrows behind cards
    s += arrow(345, 200, 385, 200, color="petrol", sw=2.4)
    s += arrow(775, 200, 735, 200, color="petrol", sw=2.4)
    s += arrow(560, 314, 560, 344, color="violet", sw=2.2, dash="5,4")

    # Card 1: Value-based
    s += rect(28, 84, 317, 230, C["sky_bg"], C["sky_bd"], rx=12, sw=2.0)
    s += badge(44, 98, 148, 24, "1. VALUE-BASED", C["sky"], size=11.5)
    s += txt(44, 146, "Learns action value Q(s, a)" if en else "Lernt Wert Q(s, a) je Aktion", size=15, weight="700")
    s += bullet_list(
        44,
        172,
        [
            ["Policy follows via argmax Q"],
            ["Ideal for discrete actions (buttons)"],
            ["Hard for continuous steering angles"],
            ["Classics: Q-Learning, SARSA, DQN"],
            ["Practice: Atari games, gridworlds"],
        ]
        if en
        else [
            ["Politik indirekt über argmax Q"],
            ["Ideal für diskrete Aktionen (Knöpfe)"],
            ["Schwierig bei stetigem Lenkwinkel"],
            ["Klassiker: Q-Learning, SARSA, DQN"],
            ["Praxis: Atari-Spiele, Gridworlds"],
        ],
        size=12.6,
        lh=19,
        item_gap=6,
        fill=C["slate"],
        bullet_fill=C["sky"],
    )

    # Card 2: Actor-Critic
    s += rect(385, 84, 350, 230, C["petrol_bg"], C["petrol"], rx=12, sw=2.6)
    s += badge(401, 98, 224, 24, "2. ACTOR-CRITIC (STANDARD)", C["petrol"], size=11.5)
    s += txt(
        401,
        146,
        "Combines Policy & State Value" if en else "Kombiniert Politik & State Value",
        size=15,
        weight="700",
    )
    s += bullet_list(
        401,
        172,
        [
            ["Actor learns policy π_{θ} directly"],
            ["Critic estimates state value V(s)", "→ lower gradient variance"],
            ["Classics: A2C/A3C, SAC, PPO"],
            ["Practice: Sonic 2, robotics, RLHF"],
        ]
        if en
        else [
            ["Actor lernt Strategie π_{θ} direkt"],
            ["Critic schätzt State Value V(s)", "→ geringere Gradienten-Varianz"],
            ["Klassiker: A2C/A3C, SAC, PPO"],
            ["Praxis: Sonic 2, Robotik, RLHF"],
        ],
        size=12.6,
        lh=19,
        item_gap=6,
        fill=C["ink"],
        bullet_fill=C["petrol"],
    )

    # Card 3: Policy-based
    s += rect(775, 84, 317, 230, C["teal_bg"], C["teal_bd"], rx=12, sw=2.0)
    s += badge(791, 98, 152, 24, "3. POLICY-BASED", C["teal"], size=11.5)
    s += txt(791, 146, "Learns policy π_{θ} directly" if en else "Lernt Strategie π_{θ} direkt", size=15, weight="700")
    s += bullet_list(
        791,
        172,
        [
            ["Optimizes expected return directly"],
            ["Continuous & stochastic actions"],
            ["High variance without a critic"],
            ["Classics: REINFORCE, GRPO"],
            ["Practice: control, LLM RLVR"],
        ]
        if en
        else [
            ["Optimiert erwartete Rückkehr direkt"],
            ["Stetige & stochastische Aktionen"],
            ["Ohne Critic oft hohe Varianz"],
            ["Klassiker: REINFORCE, GRPO"],
            ["Praxis: Steuerung, LLM-RLVR"],
        ],
        size=12.6,
        lh=19,
        item_gap=6,
        fill=C["slate"],
        bullet_fill=C["teal"],
    )

    # Card 4: Model-based
    s += rect(116, 344, 888, 126, C["violet_bg"], C["violet_bd"], rx=12, sw=2.0)
    s += badge(136, 358, 248, 24, "4. MODEL-BASED / PLANNING" if en else "4. MODEL-BASED / PLANUNG", C["violet"], size=11.5)
    s += txt(
        400,
        375,
        "Learns (or knows) an internal world model of the environment"
        if en
        else "Lernt (oder kennt) ein internes Weltmodell der Umgebung",
        size=14.5,
        weight="700",
        fill=C["ink"],
    )
    s += bullet_list(
        136,
        404,
        [
            ["Advantage: lookahead tree search (MCTS) and high data efficiency via planning before acting"],
            ["Risk: errors in the learned world model corrupt planning (Model Exploitation)"],
            ["Milestones: Differentiable world models, AlphaGo / AlphaZero (known rules), MuZero (learned model)"],
        ]
        if en
        else [
            ["Vorteil: Vorausschauende Baumsuche (MCTS) und hohe Dateneffizienz durch Planung vor dem Zug"],
            ["Risiko: Fehler im gelernten Weltmodell verfälschen die Planung (Model Exploitation)"],
            ["Meilensteine: Differenzierbare Weltmodelle, AlphaGo / AlphaZero (bekannte Regeln), MuZero (gelerntes Modell)"],
        ],
        size=12.6,
        lh=19,
        item_gap=4,
        fill=C["slate"],
        bullet_fill=C["violet"],
    )

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 4. Schematischer Ablauf CNN + PPO bei Sonic 2
# ---------------------------------------------------------------------------
def build_sonic2_cnn_ppo(lang: str = "de") -> str:
    en = lang == "en"
    w, h = 1150, 560
    s = svg_header(
        w,
        h,
        "Schematic CNN and PPO pipeline in Sonic the Hedgehog 2"
        if en
        else "Schematischer Ablauf von CNN und PPO bei Sonic the Hedgehog 2",
    )
    s += txt(
        575,
        28,
        "Case Study I: CNN + PPO Architecture in Sonic the Hedgehog 2"
        if en
        else "Case Study I: Architektur von CNN + PPO bei Sonic the Hedgehog 2",
        size=19.5,
        weight="700",
        anchor="middle",
    )
    s += txt(
        575,
        50,
        "Connects Computer Vision (Lecture 08) with Actor-Critic PPO via the central Rollout Buffer"
        if en
        else "Verbindet Computer Vision (VL 08) mit Actor-Critic-PPO über den zentralen Rollout-Buffer",
        size=13,
        fill=C["muted"],
        anchor="middle",
    )

    # Phase 1 container
    s += rect(56, 82, 1070, 182, C["slate_bg"], C["slate_bd"], rx=12, sw=1.5)
    s += badge(
        72,
        92,
        232 if en else 260,
        23,
        "PHASE 1: PLAY & COLLECT" if en else "PHASE 1: SPIELEN & SAMMELN",
        C["petrol"],
        size=11.2,
    )

    # Rollout Buffer container
    s += rect(56, 278, 1070, 86, C["amber_bg"], C["amber"], rx=12, sw=2.2)
    s += badge(
        72,
        288,
        448 if en else 505,
        22,
        "ROLLOUT BUFFER (STORED PER STEP AND PER ENVIRONMENT)"
        if en
        else "ROLLOUT-BUFFER (SPEICHERT JE SPIELSCHRITT UND JE ENVIRONMENT)",
        C["amber"],
        size=10.8,
    )

    # Phase 2 container
    s += rect(56, 380, 1070, 158, C["violet_bg"], C["violet_bd"], rx=12, sw=1.5)
    s += badge(
        72,
        390,
        336 if en else 345,
        23,
        "PHASE 2: LEARN FROM THE ROLLOUT BUFFER" if en else "PHASE 2: LERNEN AUS DEM ROLLOUT-BUFFER",
        C["violet"],
        size=11.2,
    )

    # Arrows Phase 1
    s += arrow(266, 188, 294, 188, color="petrol", sw=2.4)
    s += arrow(494, 188, 530, 160, color="petrol", sw=2.2)
    s += arrow(494, 188, 530, 220, color="teal", sw=2.2)
    s += arrow(746, 160, 784, 178, color="petrol", sw=2.2)
    s += arrow(746, 220, 784, 204, color="teal", sw=2.0, dash="4,3")

    # Vertical transfer
    s += arrow(948, 252, 948, 278, color="amber", sw=2.6)
    s += arrow(948, 364, 948, 422, color="violet", sw=2.6)

    # Phase 2 flow
    s += arrow(784, 472, 746, 472, color="violet", sw=2.4)
    s += arrow(418, 472, 378, 472, color="violet", sw=2.4)

    # Box 1.1: Frame Stack
    s += rect(72, 128, 194, 122, C["white"], C["sky_bd"], rx=10, sw=1.8)
    s += txt(169, 150, "4 Stacked RGB Frames" if en else "4 gestapelte RGB-Frames", size=13, weight="700", fill=C["sky"], anchor="middle")
    s += multiline(
        169,
        172,
        [
            "84 × 84 × 3 (×4 = 12 ch.)",
            "FrameSkip = 3",
            "Makes motion, speed",
            "& obstacles visible",
        ]
        if en
        else [
            "84 × 84 × 3 (×4 = 12 Kanäle)",
            "FrameSkip = 3",
            "Macht Bewegung, Tempo",
            "& Hindernisse sichtbar",
        ],
        size=11.6,
        lh=17,
        fill=C["slate"],
        anchor="middle",
    )

    # Box 1.2: NatureCNN
    s += rect(294, 128, 200, 122, C["petrol_bg"], C["petrol"], rx=10, sw=2.0)
    s += txt(394, 150, "NatureCNN (Lec 08)" if en else "NatureCNN (VL 08)", size=13.8, weight="700", fill=C["petrol"], anchor="middle")
    s += multiline(
        394,
        172,
        [
            "3× Conv2d + ReLU",
            "Compresses pixels into",
            "enemies, rings, ramps",
            "& loop geometry",
        ]
        if en
        else [
            "3× Conv2d + ReLU",
            "Komprimiert Pixel auf",
            "Gegner, Ringe, Rampen",
            "& Looping-Struktur",
        ],
        size=11.8,
        lh=17,
        fill=C["ink"],
        anchor="middle",
    )

    # Box 1.3a: Actor
    s += rect(530, 128, 216, 58, C["white"], C["petrol"], rx=9, sw=2.0)
    s += txt(638, 149, "Actor Head (Policy π_{θ})" if en else "Actor-Kopf (Policy π_{θ})", size=13, weight="700", fill=C["petrol"], anchor="middle")
    s += txt(
        638,
        169,
        "Picks from 10 actions (e.g., Spin Dash)" if en else "Wählt aus 10 Aktionen (z. B. Spin Dash)",
        size=11.0 if en else 11.2,
        fill=C["slate"],
        anchor="middle",
    )

    # Box 1.3b: Critic
    s += rect(530, 192, 216, 58, C["white"], C["teal"], rx=9, sw=2.0)
    s += txt(638, 213, "Critic Head (State Value)" if en else "Critic-Kopf (State Value)", size=13, weight="700", fill=C["teal"], anchor="middle")
    s += txt(
        638,
        233,
        "Estimates expected return V(S_{t})" if en else "Schätzt Gesamtnutzen V(S_{t})",
        size=11.2,
        fill=C["slate"],
        anchor="middle",
    )

    # Box 1.4: Environment + V18 Reward
    s += rect(784, 128, 326, 122, C["teal_bg"], C["teal"], rx=10, sw=2.0)
    s += txt(947, 150, "Sonic 2 Environment (8 parallel)" if en else "Sonic-2-Umwelt (8 parallel)", size=13.8, weight="700", fill=C["teal"], anchor="middle")
    s += bullet_list(
        800,
        172,
        [
            ["Executes action A_{t} in the emulator"],
            ["Returns next frame S_{t+1} & game state"],
            ["Computes V18 reward r_{t} (progress,", "speed, anti-farming, rings, goal)"],
        ]
        if en
        else [
            ["Führt Aktion A_{t} im Emulator aus"],
            ["Liefert neues Bild S_{t+1} & Spielstatus"],
            ["Berechnet V18-Reward r_{t} (Fortschritt,", "Tempo, Anti-Farming, Ringe, Ziel)"],
        ],
        size=11.6,
        lh=16.5,
        item_gap=3.0,
        indent=11.0,
        fill=C["ink"],
        bullet_fill=C["teal"],
    )

    # Feedback arrow Phase 2 -> NatureCNN
    s += path_arrow("M 72 472 L 26 472 L 26 67 L 394 67 L 394 126", color="violet", sw=2.5, dash="6,4")
    s += rect(8, 302, 36, 36, C["white"], C["violet_bd"], rx=7, sw=1.4)
    s += txt(26, 325, "Δθ", size=12.5, weight="700", fill=C["violet"], anchor="middle")

    # Rollout Buffer 6 Field Pills
    buf_fields = (
        [
            ("1. State S_{t}", "4 RGB frames"),
            ("2. Action A_{t}", "chosen move"),
            ("3. Log-Prob", "log π_{θ}(A_{t}|S_{t})"),
            ("4. Reward r_{t}", "V18 step reward"),
            ("5. State Value", "V(S_{t}) from Critic"),
            ("6. Done Flag", "episode ended?"),
        ]
        if en
        else [
            ("1. Zustand S_{t}", "4 RGB-Frames"),
            ("2. Aktion A_{t}", "gewählter Zug"),
            ("3. Log-Wahrsch.", "log π_{θ}(A_{t}|S_{t})"),
            ("4. Reward r_{t}", "V18-Schrittwert"),
            ("5. State Value", "V(S_{t}) vom Critic"),
            ("6. Done-Flag", "Episode beendet?"),
        ]
    )
    bx = 72
    bw = 165
    gap = 9
    for title_f, sub_f in buf_fields:
        s += rect(bx, 316, bw, 40, C["white"], C["amber_bd"], rx=7, sw=1.3)
        s += txt(bx + bw / 2, 333, title_f, size=11.8, weight="700", fill=C["amber"], anchor="middle")
        s += txt(bx + bw / 2, 349, sub_f, size=11, fill=C["slate"], anchor="middle")
        bx += bw + gap

    # Phase 2 Box 2.1 (right): GAE Advantage
    s += rect(784, 422, 326, 102, C["white"], C["violet"], rx=10, sw=1.8)
    s += txt(947, 444, "1. Compute Advantage (GAE)" if en else "1. Vorteil berechnen (GAE)", size=13.5, weight="700", fill=C["violet"], anchor="middle")
    s += multiline(
        947,
        467,
        [
            "Was action A_{t} better or worse",
            "than the expected state value V(S_{t})?",
            "Â_{t} > 0 → reinforce · Â_{t} < 0 → damp",
        ]
        if en
        else [
            "War Aktion A_{t} besser oder schlechter",
            "als der erwartete State Value V(S_{t})?",
            "Â_{t} > 0 → verstärken · Â_{t} < 0 → dämpfen",
        ],
        size=11.8,
        lh=18,
        fill=C["slate"],
        anchor="middle",
    )

    # Phase 2 Box 2.2 (middle): PPO Clipping
    s += rect(418, 422, 328, 102, C["white"], C["violet"], rx=10, sw=2.0)
    s += txt(582, 444, "2. PPO Clipping (ε = 0.2)" if en else "2. PPO-Clipping (ε = 0,2)", size=13.5, weight="700", fill=C["violet"], anchor="middle")
    s += multiline(
        582,
        467,
        [
            "Compares new vs. old log-probs",
            "Caps policy jump to ±20%",
            "Entropy bonus keeps exploration active",
        ]
        if en
        else [
            "Vergleicht neue vs. alte Log-Wahrsch.",
            "Begrenzt Politik-Sprung auf ±20 %",
            "Entropie-Bonus hält Exploration aktiv",
        ],
        size=11.8,
        lh=18,
        fill=C["ink"],
        anchor="middle",
    )

    # Phase 2 Box 2.3 (left): Weight Update
    s += rect(72, 422, 306, 102, C["white"], C["violet"], rx=10, sw=2.2)
    s += txt(225, 444, "3. Network Update (4 Epochs)" if en else "3. Netz-Update (4 Epochen)", size=13.5, weight="700", fill=C["violet"], anchor="middle")
    s += multiline(
        225,
        467,
        [
            "Updates NatureCNN, Actor & Critic",
            "via mini-batch backprop (Δθ)",
            "→ back to Phase 1 for new rollouts",
        ]
        if en
        else [
            "Aktualisiert NatureCNN, Actor & Critic",
            "per Mini-Batch-Backpropagation (Δθ)",
            "→ zurück in Phase 1 für neue Rollouts",
        ],
        size=11.8,
        lh=18,
        fill=C["ink"],
        anchor="middle",
    )

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 5. Vier Wege: RL fuer Large Language Models
# ---------------------------------------------------------------------------
def build_llm_rl_uebersicht(lang: str = "de") -> str:
    en = lang == "en"
    w, h = 1140, 495
    s = svg_header(
        w,
        h,
        "Four families of Reinforcement Learning for Large Language Models"
        if en
        else "Vier Familien von Reinforcement Learning für Large Language Models",
    )
    s += txt(
        570,
        34,
        "Weight-Level Self-Improvement: Four Ways to Train LLMs with Feedback"
        if en
        else "Weight-Level Self-Improvement: Vier Wege, LLMs mit Feedback zu trainieren",
        size=19.5,
        weight="700",
        anchor="middle",
    )
    s += txt(
        570,
        56,
        "From soft human preferences (RLHF/DPO) to hard verifiable rewards (STaR/GRPO)"
        if en
        else "Von weichen menschlichen Präferenzen (RLHF/DPO) bis zu harten, verifizierbaren Belohnungen (STaR/GRPO)",
        size=13.2,
        fill=C["muted"],
        anchor="middle",
    )

    if en:
        cards = [
            {
                "x": 24, "num": "1. RLHF (PPO)", "tag": "Preference ranking + Online RL",
                "accent": C["sky"], "bg": C["sky_bg"], "bd": C["sky_bd"],
                "quelle": "Learned Reward Model",
                "wie": ["Humans rank responses,", "reward model learns score,", "PPO + KL brake optimizes"],
                "stark": ["Style, helpfulness,", "safety & tone"],
                "risiko": ["Heavy setup (4 models) &", "Reward-Model Hacking"],
            },
            {
                "x": 298, "num": "2. DPO", "tag": "Direct pair optimization (offline)",
                "accent": C["teal"], "bg": C["teal_bg"], "bd": C["teal_bd"],
                "quelle": "Fixed pairs (y_{w} > y_{l})",
                "wie": ["No reward model needed!", "Winner more likely,", "loser less likely"],
                "stark": ["Simple, stable, and", "low GPU memory"],
                "risiko": ["Strictly offline on a", "static dataset"],
            },
            {
                "x": 572, "num": "3. STaR", "tag": "Iterative SFT bootstrapping",
                "accent": C["violet"], "bg": C["violet_bg"], "bd": C["violet_bd"],
                "quelle": "Own verified solutions",
                "wie": ["Generate reasoning paths,", "discard wrong ones, and", "fine-tune on correct ones"],
                "stark": ["Simple self-", "bootstrapping (SFT loop)"],
                "risiko": ["Discards failed tries", "(no negative signal)"],
            },
            {
                "x": 846, "num": "4. GRPO / RLVR", "tag": "Group RL + hard verifier",
                "accent": C["petrol"], "bg": C["petrol_bg"], "bd": C["petrol"],
                "quelle": "Hard verifier (code/math)",
                "wie": ["Sample group of G tries,", "relative advantage, no critic,", "Online RL + KL brake"],
                "stark": ["Reasoning, self-correction", "& Test-Time Compute"],
                "risiko": ["Requires objectively", "verifiable tasks"],
            },
        ]
        lbl_signal, lbl_mech, lbl_str, lbl_risk = ("Reward Signal:", "Core Mechanism:", "Strength:", "Limit / Risk:")
    else:
        cards = [
            {
                "x": 24, "num": "1. RLHF (PPO)", "tag": "Präferenz-Ranking + Online-RL",
                "accent": C["sky"], "bg": C["sky_bg"], "bd": C["sky_bd"],
                "quelle": "Gelerntes Reward-Modell",
                "wie": ["Mensch rankt Antworten,", "Reward-Modell lernt Score,", "PPO + KL-Bremse optimiert"],
                "stark": ["Stil, Hilfsbereitschaft,", "Sicherheit & Tonalität"],
                "risiko": ["Aufwendig (4 Modelle) &", "Reward-Modell-Hacking"],
            },
            {
                "x": 298, "num": "2. DPO", "tag": "Direkte Paar-Optimierung (offline)",
                "accent": C["teal"], "bg": C["teal_bg"], "bd": C["teal_bd"],
                "quelle": "Feste Paare (y_{w} > y_{l})",
                "wie": ["Kein Reward-Modell nötig!", "Gewinner wahrscheinlicher,", "Verlierer unwahrscheinlicher"],
                "stark": ["Einfach, stabil und", "wenig GPU-Speicher"],
                "risiko": ["Rein offline auf", "statischem Datensatz"],
            },
            {
                "x": 572, "num": "3. STaR", "tag": "Iteratives SFT-Bootstrapping",
                "accent": C["violet"], "bg": C["violet_bg"], "bd": C["violet_bd"],
                "quelle": "Eigene geprüfte Treffer",
                "wie": ["Lösungswege generieren,", "falsche verwerfen, auf", "richtigen nachtrainieren"],
                "stark": ["Einfaches Selbst-", "Bootstrapping (SFT-Loop)"],
                "risiko": ["Wirft Fehlversuche weg", "(kein Negativ-Signal)"],
            },
            {
                "x": 846, "num": "4. GRPO / RLVR", "tag": "Gruppen-RL + harter Verifier",
                "accent": C["petrol"], "bg": C["petrol_bg"], "bd": C["petrol"],
                "quelle": "Harter Verifier (Code/Mathe)",
                "wie": ["Gruppe G Antworten samplen,", "relativer Vorteil ohne Critic,", "Online-RL + KL-Bremse"],
                "stark": ["Reasoning, Selbstkorrektur", "& Test-Time Compute"],
                "risiko": ["Braucht objektiv prüfbare", "Aufgaben (Verifier)"],
            },
        ]
        lbl_signal, lbl_mech, lbl_str, lbl_risk = ("Belohnungssignal:", "Kernmechanismus:", "Stärke:", "Grenze / Risiko:")

    for c in cards:
        x = c["x"]
        sw = 2.6 if "GRPO" in c["num"] else 1.8
        s += rect(x, 78, 262, 396, c["bg"], c["bd"], rx=12, sw=sw)
        s += rect(x, 78, 262, 56, c["accent"], c["accent"], rx=12, sw=1)
        s += f'  <rect x="{x}" y="118" width="262" height="16" fill="{c["accent"]}"/>\n'
        s += txt(x + 14, 104, c["num"], size=16.5, weight="700", fill=C["white"])
        s += txt(x + 14, 124, c["tag"], size=11.3, weight="500", fill="#e2e8f0")

        s += rect(x + 12, 146, 238, 48, C["white"], c["bd"], rx=8, sw=1.1)
        s += txt(x + 22, 164, lbl_signal, size=11.5, weight="700", fill=c["accent"])
        s += txt(x + 22, 184, c["quelle"], size=13, weight="600", fill=C["ink"])

        s += rect(x + 12, 204, 238, 90, C["white"], c["bd"], rx=8, sw=1.1)
        s += txt(x + 22, 222, lbl_mech, size=11.5, weight="700", fill=c["accent"])
        s += multiline(x + 22, 241, c["wie"], size=12.4, lh=18, fill=C["slate"])

        s += rect(x + 12, 304, 238, 72, C["white"], C["teal_bd"], rx=8, sw=1.2)
        s += txt(x + 22, 322, lbl_str, size=11.5, weight="700", fill=C["teal"])
        s += multiline(x + 22, 342, c["stark"], size=12.4, lh=18, weight="600", fill=C["ink"])

        s += rect(x + 12, 386, 238, 74, C["red_bg"], C["red_bd"], rx=8, sw=1.3)
        s += txt(x + 22, 404, lbl_risk, size=11.5, weight="700", fill=C["red"])
        s += multiline(x + 22, 424, c["risiko"], size=12.2, lh=18, weight="600", fill=C["red"])

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 6. GRPO & RLVR ohne Critic-Netz
# ---------------------------------------------------------------------------
def build_grpo_rlvr(lang: str = "de") -> str:
    en = lang == "en"
    w, h = 1140, 445
    s = svg_header(
        w,
        h,
        "Workflow of GRPO and RLVR with a deterministic verifier and no critic network"
        if en
        else "Ablauf von GRPO und RLVR mit deterministischem Verifier ohne Critic-Netz",
    )
    s += txt(
        570,
        34,
        "GRPO + RLVR: How Reasoning Models Learn Without a Critic Network"
        if en
        else "GRPO + RLVR: Wie Reasoning-Modelle ohne Critic-Netz lernen",
        size=20,
        weight="700",
        anchor="middle",
    )
    s += txt(
        570,
        56,
        "Relative group advantage from a deterministic verifier instead of a second neural critic network"
        if en
        else "Relativer Gruppenvorteil aus deterministischem Verifier statt eines zweiten neuronalen Critic-Netzes",
        size=13.2,
        fill=C["muted"],
        anchor="middle",
    )

    # Arrows behind nodes
    s += arrow(228, 220, 266, 220, color="petrol", sw=2.4)
    cand_ys = [(122, 162, "red"), (188, 200, "teal"), (254, 238, "red"), (320, 276, "teal")]
    for cy, ty, col in cand_ys:
        s += arrow(452, 220, 494, cy, color="slate", sw=1.8)
        s += arrow(742, cy, 780, ty, color=col, sw=1.9)
    s += path_arrow("M 950 330 L 950 392 L 359 392 L 359 312", color="violet", sw=2.4, dash="6,4")

    # Step 1: Prompt
    s += rect(24, 152, 204, 136, C["sky_bg"], C["sky_bd"], rx=12, sw=2.0)
    s += badge(40, 166, 92 if en else 102, 22, "1. TASK" if en else "1. AUFGABE", C["sky"], size=11)
    s += txt(40, 212, "Compute:" if en else "Berechne:", size=13.5, weight="700")
    s += txt(40, 236, "3 + 4 * 2", size=15.5, weight="700", fill=C["sky"], cls="mono")
    s += txt(40, 264, "(or Text → JSON)" if en else "(oder Text → JSON)", size=12, fill=C["muted"])

    # Step 2: Policy samples G=4
    s += rect(266, 132, 186, 178, C["petrol_bg"], C["petrol"], rx=12, sw=2.4)
    s += badge(282, 146, 146, 22, "2. POLICY π_{θ}", C["petrol"], size=11)
    s += txt(359, 194, "Language Model (LLM)" if en else "Sprachmodell (LLM)", size=14.0 if en else 14.2, weight="700", anchor="middle")
    s += multiline(
        359,
        220,
        [
            "Samples G = 4",
            "candidate answers",
            "at temperature T",
            "(exploration!)",
        ]
        if en
        else [
            "Erzeugt G = 4",
            "Antwort-Versuche",
            "mit Temperatur T",
            "(Exploration!)",
        ],
        size=12.5,
        lh=19,
        fill=C["slate"],
        anchor="middle",
    )

    # Step 3: 4 Candidates + Deterministic Verifier (RLVR)
    cands = (
        [
            (94, 'o_{1}: "(3+4)*2 = 14"', "r_{1} = 0.0", "A_{1} = −1.0", False),
            (160, 'o_{2}: "4*2=8, +3 → 11"', "r_{2} = 1.0", "A_{2} = +1.0", True),
            (226, 'o_{3}: "Result: 14"', "r_{3} = 0.0", "A_{3} = −1.0", False),
            (292, 'o_{4}: "<answer>11</answer>"', "r_{4} = 1.0", "A_{4} = +1.0", True),
        ]
        if en
        else [
            (94, "o_{1}: „(3+4)*2 = 14“", "r_{1} = 0,0", "A_{1} = −1,0", False),
            (160, "o_{2}: „4*2=8, +3 → 11“", "r_{2} = 1,0", "A_{2} = +1,0", True),
            (226, "o_{3}: „Ergebnis: 14“", "r_{3} = 0,0", "A_{3} = −1,0", False),
            (292, "o_{4}: „<answer>11</answer>“", "r_{4} = 1,0", "A_{4} = +1,0", True),
        ]
    )
    ver_prefix = "RLVR Verifier" if en else "RLVR-Prüfer"
    for y, text_c, rew, adv, ok in cands:
        bg = C["teal_bg"] if ok else C["red_bg"]
        bd = C["teal"] if ok else C["red_bd"]
        fg = C["teal"] if ok else C["red"]
        s += rect(494, y, 248, 54, bg, bd, rx=9, sw=1.8)
        s += txt(506, y + 22, text_c, size=12.4, weight="700", fill=C["ink"])
        s += txt(506, y + 42, f"{ver_prefix}: {rew} | {adv}" if en else f"{ver_prefix}: {rew}  |  {adv}", size=10.8 if en else 11.6, weight="700", fill=fg, cls="mono")

    # Step 4: GRPO Update + KL
    s += rect(782, 112, 336, 218, C["violet_bg"], C["violet"], rx=12, sw=2.2)
    s += badge(
        798,
        126,
        228 if en else 232,
        22,
        "3. GRPO UPDATE (NO CRITIC)" if en else "3. GRPO-UPDATE OHNE CRITIC",
        C["violet"],
        size=11,
    )
    s += bullet_list(
        798,
        170,
        [
            ["Group mean μ_{r} = 0.5 · std σ_{r} = 0.5"],
            ["Relative advantage: A_{i} = (r_{i} − μ_{r}) / σ_{r}"],
            ["Correct tries (A_{i} > 0): reinforce tokens"],
            ["Wrong tries (A_{i} < 0): suppress tokens"],
            ["KL penalty toward frozen base", "model π_{ref} prevents language drift"],
        ]
        if en
        else [
            ["Gruppenmittel μ_{r} = 0,5 · Streuung σ_{r} = 0,5"],
            ["Relativer Vorteil: A_{i} = (r_{i} − μ_{r}) / σ_{r}"],
            ["Treffer (A_{i} > 0): Tokens verstärken"],
            ["Fehler (A_{i} < 0): Tokens abschwächen"],
            ["KL-Strafe gegen eingefrorenes Basis-", "modell π_{ref} verhindert Sprachverfall"],
        ],
        size=12.2,
        lh=19,
        item_gap=6,
        indent=12.0,
        fill=C["ink"],
        bullet_fill=C["violet"],
    )

    # Bottom feedback label
    s += rect(464, 372, 352, 38, C["white"], C["violet_bd"], rx=8, sw=1.4)
    s += txt(
        640,
        396,
        "Weight Update Δθ (Level-2 RSI!)" if en else "Gewichts-Update Δθ (Ebene-2-RSI!)",
        size=13,
        weight="700",
        fill=C["violet"],
        anchor="middle",
    )

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 7. Grosser Kurs-Abschluss: Die gesamte 13-Wochen-ML-Landkarte in 4 Teilen
# ---------------------------------------------------------------------------
def build_kurs_gesamtbild(lang: str = "de") -> str:
    en = lang == "en"
    w, h = 1240, 488
    s = svg_header(
        w,
        h,
        "Overview of the 13-week course: four parts under the core thesis compression to generalization"
        if en
        else "Das Gesamtbild des 13-Wochen-Kurses: Vier Teile unter der Kernthese Kompression zu Generalisierung",
    )
    s += txt(
        620,
        32,
        "13 Weeks of Machine Learning & AI: The Entire Map at a Glance"
        if en
        else "13 Wochen Machine Learning & KI: Die gesamte Landkarte auf einen Blick",
        size=20,
        weight="700",
        anchor="middle",
    )

    # Core thesis banner
    s += rect(24, 48, 1192, 42, C["petrol"], C["petrol"], rx=10, sw=1)
    s += txt(
        620,
        74,
        "Guiding Thread: ML compresses patterns in data so they generalize to unseen cases; every method is a distinct trade-off."
        if en
        else "Roter Faden: ML komprimiert Muster in Daten so, daß sie auf unbekannte Fälle generalisieren; jedes Verfahren ist ein eigener Kompromiß.",
        size=13.5,
        weight="700",
        fill=C["white"],
        anchor="middle",
    )

    # Arrows between Parts
    for ax in (306, 610, 914):
        s += arrow(ax, 238, ax + 22, 238, color="slate", sw=2.4)

    if en:
        parts = [
            {
                "x": 24, "title": "Part I · Lec 01–03", "sub": "Data & Patterns",
                "accent": C["slate"], "bg": C["slate_bg"], "bd": C["slate_bd"],
                "entries": [
                    ("Lec 01:", ["AI/ML taxonomy, cloud &", "real cases (Instagram/YouTube)"]),
                    ("Lec 02:", ["Data Science, EDA, charts", "& correlation vs. causation"]),
                    ("Lec 03:", ["Unsupervised Learning (K-Means,", "Isolation Forest & embeddings)"]),
                ],
                "risk": "Dirty data, confounders, mismatched scales",
            },
            {
                "x": 328, "title": "Part II · Lec 04–06", "sub": "Classical ML & Evaluation",
                "accent": C["sky"], "bg": C["sky_bg"], "bd": C["sky_bd"],
                "entries": [
                    ("Lec 04:", ["Regression, loss function,", "Gradient Descent, Ridge & Lasso"]),
                    ("Lec 05:", ["Classification, decision trees,", "Random Forest & XGBoost"]),
                    ("Lec 06:", ["Evaluation, CV, Bayes base rate,", "error costs & data leakage"]),
                ],
                "risk": "Overfitting, data leakage, base-rate fallacy",
            },
            {
                "x": 632, "title": "Part III · Lec 07–09", "sub": "Deep Learning & Ethics",
                "accent": C["teal"], "bg": C["teal_bg"], "bd": C["teal_bd"],
                "entries": [
                    ("Lec 07:", ["Neural nets (MLPs), backprop,", "PyTorch, Dropout & AdamW"]),
                    ("Lec 08:", ["Computer Vision, CNNs,", "augmentation & Transfer Learning"]),
                    ("Lec 09:", ["Explainable AI (SHAP, Grad-CAM),", "bias, fairness & EU AI Act"]),
                ],
                "risk": "Black box, shortcuts & proxy bias",
            },
            {
                "x": 936, "title": "Part IV · Lec 10–13", "sub": "GenAI, Agents & RL",
                "accent": C["petrol"], "bg": C["petrol_bg"], "bd": C["petrol"],
                "entries": [
                    ("Lec 10:", ["Transformers, Self-Attention &", "Qwen3 deep dive (live)"]),
                    ("Lec 11:", ["Prompting, RAG, hallucinations", "& image diffusion"]),
                    ("Lec 12:", ["Agents, self-hosting, guardrails"]),
                    ("Lec 13:", ["RL, Sonic 2, RLVR/GRPO & RSI"]),
                ],
                "risk": "Hallucination, injection & Reward Hacking",
            },
        ]
        risk_lbl = "Typical Pitfalls:"
        app_head = "Toolkits, Case Studies & Outlook (Appendices A–F):"
        app_body = "A Python & uv  ·  B Mathematics  ·  C Time Series  ·  D Term Project (planned)  ·  E1 Titanic  ·  E2 Productionalizing Agents  ·  F Research Frontiers"
    else:
        parts = [
            {
                "x": 24, "title": "Teil I · VL 01–03", "sub": "Daten & Muster",
                "accent": C["slate"], "bg": C["slate_bg"], "bd": C["slate_bd"],
                "entries": [
                    ("VL 01:", ["KI/ML-Taxonomie, Cloud &", "Praxisbeispiele (Instagram/YouTube)"]),
                    ("VL 02:", ["Data Science, EDA, Visualisierung", "& Korrelation vs. Kausalität"]),
                    ("VL 03:", ["Unsupervised Learning (K-Means,", "Isolation Forest & Embeddings)"]),
                ],
                "risk": "Datenmüll, Confounder, verschiedene Skalen",
            },
            {
                "x": 328, "title": "Teil II · VL 04–06", "sub": "Klassisches ML & Prüfen",
                "accent": C["sky"], "bg": C["sky_bg"], "bd": C["sky_bd"],
                "entries": [
                    ("VL 04:", ["Regression, Verlustfunktion,", "Gradient Descent, Ridge & Lasso"]),
                    ("VL 05:", ["Klassifikation, Entscheidungs-", "bäume, Random Forest & XGBoost"]),
                    ("VL 06:", ["Evaluation, CV, Bayes-Basisrate,", "Fehlerkosten & Data Leakage"]),
                ],
                "risk": "Overfitting, Data Leakage, Prävalenz-Falle",
            },
            {
                "x": 632, "title": "Teil III · VL 07–09", "sub": "Deep Learning & Verantwortung",
                "accent": C["teal"], "bg": C["teal_bg"], "bd": C["teal_bd"],
                "entries": [
                    ("VL 07:", ["Neuronale Netze (MLPs), Backprop,", "PyTorch, Dropout & AdamW"]),
                    ("VL 08:", ["Computer Vision, CNNs,", "Augmentation & Transfer Learning"]),
                    ("VL 09:", ["Explainable AI (SHAP, Grad-CAM),", "Bias, Fairness & EU AI Act"]),
                ],
                "risk": "Black Box, Shortcuts & Proxy-Bias",
            },
            {
                "x": 936, "title": "Teil IV · VL 10–13", "sub": "GenAI, Agenten & RL",
                "accent": C["petrol"], "bg": C["petrol_bg"], "bd": C["petrol"],
                "entries": [
                    ("VL 10:", ["Transformer, Self-Attention &", "Qwen3 Deep Dive (live)"]),
                    ("VL 11:", ["Prompting, RAG, Halluzinationen", "& Bild-Diffusion"]),
                    ("VL 12:", ["Agenten, Self-Hosting, Guardrails"]),
                    ("VL 13:", ["RL, Sonic 2, RLVR/GRPO & RSI"]),
                ],
                "risk": "Halluzination, Injection & Reward Hacking",
            },
        ]
        risk_lbl = "Typische Fehlerfallen:"
        app_head = "Werkzeugkästen, Fallbeispiele & Ausblick (Anhänge A–F):"
        app_body = "A Python & uv  ·  B Mathematik  ·  C Zeitreihen  ·  D Projektarbeit (geplant)  ·  E1 Titanic  ·  E2 Agenten in Produktion  ·  F Zukunftsthemen"

    for p in parts:
        x = p["x"]
        sw = 2.6 if "IV" in p["title"] else 1.8
        s += rect(x, 106, 282, 294, p["bg"], p["bd"], rx=12, sw=sw)
        s += rect(x, 106, 282, 52, p["accent"], p["accent"], rx=12, sw=1)
        s += f'  <rect x="{x}" y="142" width="282" height="16" fill="{p["accent"]}"/>\n'
        s += txt(x + 14, 129, p["title"], size=12.8, weight="700", fill="#e2e8f0")
        sub_sz = 14.3 if len(p["sub"]) > 24 else 15.5
        s += txt(x + 14, 149, p["sub"], size=sub_sz, weight="700", fill=C["white"])

        s += rect(x + 10, 168, 262, 162, C["white"], p["bd"], rx=8, sw=1.1)
        cy = 188
        lh = 18.5
        gap = 8.0 if len(p["entries"]) == 3 else 5.5
        text_x = x + 64 if en else x + 60
        for label, lines in p["entries"]:
            s += txt(x + 18, cy, label, size=11.5, weight="700", fill=p["accent"])
            for j, line in enumerate(lines):
                s += txt(text_x, cy + j * lh, line, size=11.1 if en else 11.4, weight="500", fill=C["ink"])
            cy += len(lines) * lh + gap

        s += rect(x + 10, 338, 262, 52, C["red_bg"], C["red_bd"], rx=8, sw=1.2)
        s += txt(x + 18, 356, risk_lbl, size=11, weight="700", fill=C["red"])
        s += txt(x + 18, 377, p["risk"], size=10.6, weight="600", fill=C["red"])

    # Bottom Foundation Bar
    s += rect(24, 416, 1192, 56, C["violet_bg"], C["violet_bd"], rx=10, sw=1.6)
    s += txt(44, 439, app_head, size=13.2, weight="700", fill=C["violet"])
    s += txt(44, 460, app_body, size=12.4, fill=C["ink"])

    s += "</svg>\n"
    return s


def generate_for_lang(lang: str) -> None:
    save_svg("13-ml-paradigmen.drawio.svg", build_ml_paradigmen(lang), lang)
    save_svg("13-rl-schleife.drawio.svg", build_rl_schleife(lang), lang)
    save_svg("13-rl-taxonomie.drawio.svg", build_rl_taxonomie(lang), lang)
    save_svg("13-sonic2-cnn-ppo.drawio.svg", build_sonic2_cnn_ppo(lang), lang)
    save_svg("13-llm-rl-uebersicht.drawio.svg", build_llm_rl_uebersicht(lang), lang)
    save_svg("13-grpo-rlvr.drawio.svg", build_grpo_rlvr(lang), lang)
    save_svg("13-kurs-gesamtbild.drawio.svg", build_kurs_gesamtbild(lang), lang)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Lecture 13 SVG diagrams (de|en|all).")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]
    for lang in langs:
        generate_for_lang(lang)


if __name__ == "__main__":
    main()
