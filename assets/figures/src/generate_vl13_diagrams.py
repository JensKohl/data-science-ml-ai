#!/usr/bin/env python3
"""
Erzeugt alle 7 technischen SVG-Diagramme fuer Vorlesung 13 (Reinforcement Learning)
und den Kurs-Abschluss mit grosser, hoersaaltauglicher Typografie, echten SVG-Subscripts
(<tspan baseline-shift="sub">), striktem Rot-Protokoll (Rot ausschliesslich fuer Fehler,
Risiken, Warnungen oder Engpaesse) und synchronisiert sie in:
  - assets/diagrams/
  - web/public/diagrams/
  - slides/public/diagrams/
"""

from __future__ import annotations

import re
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


def save_svg(filename: str, content: str) -> None:
    for d in DEST_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        (d / filename).write_text(content, encoding="utf-8")
    print(f"Wrote {filename}")


# ---------------------------------------------------------------------------
# 1. Die drei ML-Paradigmen im Vergleich
# ---------------------------------------------------------------------------
def build_ml_paradigmen() -> str:
    w, h = 1120, 440
    s = svg_header(w, h, "Die drei Paradigmen des Machine Learning im Vergleich")
    s += txt(560, 34, "Die drei großen Paradigmen des Machine Learning", size=20, weight="700", anchor="middle")
    s += txt(560, 56, "Vorlesung 13 schließt den Kreis mit dem dritten Paradigma: Lernen durch Interaktion und Belohnung", size=13.5, fill=C["muted"], anchor="middle")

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

    for c in cols:
        x = c["x"]
        sw = 2.8 if "13" in c["badge"] else 1.8
        s += rect(x, 76, 352, 342, c["bg"], c["bd"], rx=12, sw=sw)
        s += rect(x, 76, 352, 46, c["accent"], c["accent"], rx=12, sw=1)
        s += f'  <rect x="{x}" y="106" width="352" height="16" fill="{c["accent"]}"/>\n'
        s += txt(x + 16, 105, c["title"], size=16, weight="700", fill=C["white"])
        bw = 76
        s += badge(x + 352 - bw - 12, 87, bw, 24, c["badge"], C["white"], fg=c["accent"], size=11.5)

        rows = [
            ("Ziel:", c["ziel"]),
            ("Datenbasis:", c["daten"]),
            ("Rückmeldung:", c["feedback"]),
            ("Verfahren:", c["bsp"]),
            ("Kompression:", c["komp"]),
        ]
        ry = 148
        for k, v in rows:
            s += rect(x + 14, ry - 18, 324, 46, C["white"], c["bd"], rx=8, sw=1.1)
            s += txt(x + 24, ry - 1, k, size=12, weight="700", fill=c["accent"])
            s += txt(x + 24, ry + 18, v, size=13, weight="500", fill=C["ink"])
            ry += 54

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 2. Die RL-Grundschleife (saubere SVG-Subscripts + umgebrochene Fußbox)
# ---------------------------------------------------------------------------
def build_rl_schleife() -> str:
    w, h = 1120, 475
    s = svg_header(w, h, "Reinforcement-Learning-Grundschleife: Agent, Umwelt, Zustand, Aktion und Belohnung")
    s += txt(560, 34, "Die Grundschleife des Reinforcement Learning", size=20, weight="700", anchor="middle")
    s += txt(560, 56, "Eigene Aktionen verändern die Umwelt und damit alle künftigen Trainingsdaten", size=13.5, fill=C["muted"], anchor="middle")

    # Arrows behind nodes
    s += path_arrow("M 420 155 C 510 92, 610 92, 700 155", color="petrol", sw=3.0)
    s += path_arrow("M 700 245 C 610 315, 510 315, 420 245", color="teal", sw=3.0)
    s += path_arrow("M 700 225 C 610 270, 510 270, 420 225", color="amber", sw=2.6, dash="6,4")

    # Agent box
    s += rect(60, 125, 360, 160, C["petrol_bg"], C["petrol"], rx=14, sw=2.5)
    s += badge(80, 140, 118, 26, "AGENT", C["petrol"], size=12.5)
    s += txt(80, 192, "Entscheidet nach Strategie (Policy π)", size=15, weight="700", fill=C["ink"])
    s += multiline(80, 218, [
        "• Kennt Startregeln oft nicht im Voraus",
        "• Wählt Aktion A_{t} im Zustand S_{t}",
        "• Paßt Gewichte θ aus Erfahrung an",
    ], size=13, lh=20, fill=C["slate"])

    # Environment box
    s += rect(700, 125, 360, 160, C["teal_bg"], C["teal"], rx=14, sw=2.5)
    s += badge(720, 140, 175, 26, "UMWELT (ENVIRONMENT)", C["teal"], size=12)
    s += txt(720, 192, "Reagiert auf Aktion A_{t}", size=15, weight="700", fill=C["ink"])
    s += multiline(720, 218, [
        "• Spielwelt, Simulator, Roboter oder",
        "  Python-Verifier (bei LLMs / RLVR)",
        "• Liefert neuen Zustand S_{t+1} & R_{t+1}",
    ], size=13, lh=20, fill=C["slate"])

    # Edge label pills
    s += rect(452, 86, 216, 44, C["white"], C["petrol_bd"], rx=8, sw=1.5)
    s += txt(560, 105, "Aktion A_{t}", size=14.5, weight="700", fill=C["petrol"], anchor="middle")
    s += txt(560, 123, "z. B. Springen, Lenken, Token", size=12, fill=C["muted"], anchor="middle")

    s += rect(448, 232, 224, 38, C["amber_bg"], C["amber_bd"], rx=8, sw=1.4)
    s += txt(560, 256, "Belohnung (Reward) R_{t+1}", size=13.5, weight="700", fill=C["amber"], anchor="middle")

    s += rect(440, 286, 240, 44, C["white"], C["teal_bd"], rx=8, sw=1.5)
    s += txt(560, 305, "Neuer Zustand (State) S_{t+1}", size=14, weight="700", fill=C["teal"], anchor="middle")
    s += txt(560, 323, "Pixelbild, Sensorwerte, Textkontext", size=11.8, fill=C["muted"], anchor="middle")

    # Bottom contrast bar (sauber auf 3 Spalten verteilt -> garantiert kein Überlauf!)
    s += rect(60, 352, 1000, 104, C["slate_bg"], C["slate_bd"], rx=10, sw=1.5)
    s += txt(80, 376, "Drei Kernunterschiede zum Überwachten Lernen (VL 04–08):", size=13.5, weight="700", fill=C["ink"])

    diffs = [
        (80, "1. Kein fertiger Datensatz", "Eigene Aktionen steuern alle künftigen Daten."),
        (414, "2. Verzögertes Feedback", "Wirkung zeigt sich oft erst viele Schritte später."),
        (748, "3. Langfristiges Ziel G_{t}", "Maximiert die diskontierte Gesamtsumme."),
    ]
    for dx, head, body in diffs:
        s += rect(dx, 388, 294, 54, C["white"], C["slate_bd"], rx=8, sw=1.1)
        s += txt(dx + 12, 408, head, size=12.5, weight="700", fill=C["petrol"])
        s += txt(dx + 12, 429, body, size=11.8, fill=C["slate"])

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 3. Taxonomie der RL-Verfahren (Eigene Darstellung nach Silver 2015)
# ---------------------------------------------------------------------------
def build_rl_taxonomie() -> str:
    w, h = 1120, 460
    s = svg_header(w, h, "Taxonomie der Reinforcement-Learning-Verfahren nach Silver")
    s += txt(560, 34, "Überblick: Die vier großen Familien des Reinforcement Learning", size=20, weight="700", anchor="middle")
    s += txt(560, 56, "Eigene Darstellung nach David Silver (UCL / DeepMind): Was genau lernt der Agent?", size=13.5, fill=C["muted"], anchor="middle")

    # Connector arrows behind cards
    s += arrow(345, 195, 385, 195, color="petrol", sw=2.4)
    s += arrow(775, 195, 735, 195, color="petrol", sw=2.4)
    s += arrow(560, 305, 560, 336, color="violet", sw=2.2, dash="5,4")

    # Card 1: Value-based
    s += rect(28, 86, 317, 218, C["sky_bg"], C["sky_bd"], rx=12, sw=2.0)
    s += badge(44, 100, 148, 24, "1. VALUE-BASED", C["sky"], size=11.5)
    s += txt(44, 148, "Lernt Wert Q(s, a) je Aktion", size=15, weight="700")
    s += multiline(44, 174, [
        "• Politik ergibt sich indirekt: argmax Q",
        "• Ideal für diskrete Aktionen (Knöpfe)",
        "• Schwierig bei stetigem Lenkwinkel",
        "• Klassiker: Q-Learning, SARSA, DQN",
        "• Praxis: Atari-Spiele, Gridworlds",
    ], size=12.8, lh=21, fill=C["slate"])

    # Card 2: Actor-Critic (Center bridge!)
    s += rect(385, 86, 350, 218, C["petrol_bg"], C["petrol"], rx=12, sw=2.6)
    s += badge(401, 100, 224, 24, "2. ACTOR-CRITIC (STANDARD)", C["petrol"], size=11.5)
    s += txt(401, 148, "Kombiniert Politik & State Value", size=15, weight="700")
    s += multiline(401, 174, [
        "• Actor lernt Policy π_{θ} direkt",
        "• Critic schätzt State Value V(s) →",
        "  geringere Gradienten-Varianz!",
        "• Klassiker: A2C, SAC, PPO (Clipping)",
        "• Praxis: Sonic 2, Robotik, RLHF",
    ], size=12.8, lh=21, fill=C["ink"])

    # Card 3: Policy-based
    s += rect(775, 86, 317, 218, C["teal_bg"], C["teal_bd"], rx=12, sw=2.0)
    s += badge(791, 100, 152, 24, "3. POLICY-BASED", C["teal"], size=11.5)
    s += txt(791, 148, "Lernt Strategie π_{θ} direkt", size=15, weight="700")
    s += multiline(791, 174, [
        "• Optimiert erwartete Rückkehr direkt",
        "• Stetige & stochastische Aktionen",
        "• Ohne Critic oft hohe Varianz",
        "• Klassiker: REINFORCE, GRPO (ohne Critic)",
        "• Praxis: Steuerung, LLM-RLVR",
    ], size=12.8, lh=21, fill=C["slate"])

    # Card 4: Model-based (Bottom spanning)
    s += rect(140, 336, 840, 104, C["violet_bg"], C["violet_bd"], rx=12, sw=2.0)
    s += badge(160, 350, 248, 24, "4. MODEL-BASED / PLANUNG", C["violet"], size=11.5)
    s += txt(424, 367, "Lernt (oder kennt) ein internes Weltmodell der Umgebung", size=14.5, weight="700", fill=C["ink"])
    s += multiline(160, 396, [
        "• Vorteil: Vorausschauende Baumsuche (MCTS) & hohe Dateneffizienz   • Risiko: Modellfehler verfälschen jede Planung",
        "• Meilensteine: Schmidhubers World Models (1990), AlphaGo / AlphaZero (bekannte Regeln), MuZero (gelerntes Modell)",
    ], size=12.8, lh=21, fill=C["slate"])

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 4. Schematischer Ablauf CNN + PPO bei Sonic 2 (Full-Width Rollout-Buffer + RGB!)
# ---------------------------------------------------------------------------
def build_sonic2_cnn_ppo() -> str:
    w, h = 1150, 540
    s = svg_header(w, h, "Schematischer Ablauf von CNN und PPO bei Sonic the Hedgehog 2")
    s += txt(575, 30, "Case Study A: Architektur von CNN + PPO bei Sonic the Hedgehog 2", size=19.5, weight="700", anchor="middle")
    s += txt(575, 52, "Verbindet Computer Vision (VL 08) mit Actor-Critic-PPO (JensKohl/Sonic2_ReinforcementLearning)", size=13, fill=C["muted"], anchor="middle")

    # Left return channel arrow (Phase 2 -> Phase 1, behind containers)
    s += path_arrow("M 74 446 L 26 446 L 26 168 L 288 168", color="violet", sw=2.4, dash="6,4")

    # Phase 1 container (top)
    s += rect(52, 68, 1074, 178, C["slate_bg"], C["slate_bd"], rx=12, sw=1.5)
    s += badge(68, 78, 350, 23, "PHASE 1: SPIELEN & ERFAHRUNGEN SAMMELN", C["petrol"], size=11.2)

    # Full-width Rollout-Buffer container (middle!)
    s += rect(52, 260, 1074, 86, C["amber_bg"], C["amber"], rx=12, sw=2.2)
    s += badge(68, 270, 520, 22, "ROLLOUT-BUFFER (SPEICHERT JE SPIELSCHRITT UND JE ENVIRONMENT):", C["amber"], size=10.8)

    # Phase 2 container (bottom)
    s += rect(52, 362, 1074, 158, C["violet_bg"], C["violet_bd"], rx=12, sw=1.5)
    s += badge(68, 372, 345, 23, "PHASE 2: LERNEN AUS DEM ROLLOUT-BUFFER", C["violet"], size=11.2)

    # Arrows Phase 1
    s += arrow(262, 168, 290, 168, color="petrol", sw=2.4)
    s += arrow(490, 168, 526, 140, color="petrol", sw=2.2)
    s += arrow(490, 168, 526, 200, color="teal", sw=2.2)
    s += arrow(742, 140, 782, 158, color="petrol", sw=2.2)
    s += arrow(742, 200, 782, 184, color="teal", sw=2.0, dash="4,3")

    # Vertical transfer: Phase 1 -> Rollout-Buffer -> Phase 2
    s += arrow(948, 234, 948, 260, color="amber", sw=2.6)
    s += arrow(948, 346, 948, 404, color="violet", sw=2.6)

    # Phase 2 flow (R -> L clockwise cycle back to Phase 1)
    s += arrow(782, 454, 742, 454, color="violet", sw=2.4)
    s += arrow(414, 454, 374, 454, color="violet", sw=2.4)

    # Box 1.1: Frame Stack (RGB, FrameSkip=3!)
    s += rect(68, 110, 194, 122, C["white"], C["sky_bd"], rx=10, sw=1.8)
    s += txt(165, 132, "4 gestapelte RGB-Frames", size=13, weight="700", fill=C["sky"], anchor="middle")
    s += multiline(165, 154, [
        "84 × 84 × 3 (×4 = 12 Kanäle)",
        "FrameSkip = 3",
        "Macht Bewegung, Tempo",
        "& Hindernisse sichtbar",
    ], size=11.6, lh=17, fill=C["slate"], anchor="middle")

    # Box 1.2: NatureCNN
    s += rect(290, 110, 200, 122, C["petrol_bg"], C["petrol"], rx=10, sw=2.0)
    s += txt(390, 132, "NatureCNN (VL 08)", size=13.8, weight="700", fill=C["petrol"], anchor="middle")
    s += multiline(390, 154, [
        "3× Conv2d + ReLU",
        "Komprimiert Pixel auf",
        "Gegner, Ringe, Rampen",
        "& Looping-Struktur",
    ], size=11.8, lh=17, fill=C["ink"], anchor="middle")

    # Box 1.3a: Actor
    s += rect(526, 108, 216, 58, C["white"], C["petrol"], rx=9, sw=2.0)
    s += txt(634, 129, "Actor-Kopf (Policy π_{θ})", size=13, weight="700", fill=C["petrol"], anchor="middle")
    s += txt(634, 149, "Wählt aus 10 Aktionen (z. B. Spin Dash)", size=11.2, fill=C["slate"], anchor="middle")

    # Box 1.3b: Critic
    s += rect(526, 174, 216, 58, C["white"], C["teal"], rx=9, sw=2.0)
    s += txt(634, 195, "Critic-Kopf (State Value)", size=13, weight="700", fill=C["teal"], anchor="middle")
    s += txt(634, 215, "Schätzt Gesamtnutzen V(S_{t})", size=11.2, fill=C["slate"], anchor="middle")

    # Box 1.4: Environment + V18 Reward
    s += rect(782, 110, 328, 122, C["teal_bg"], C["teal"], rx=10, sw=2.0)
    s += txt(946, 132, "Sonic-2-Umwelt (8 parallel)", size=13.8, weight="700", fill=C["teal"], anchor="middle")
    s += multiline(946, 154, [
        "• Führt Aktion A_{t} im Emulator aus",
        "• Liefert neues Bild S_{t+1} & Spielstatus",
        "• Berechnet V18-Reward r_{t} (Fortschritt,",
        "  Tempo, Anti-Farming, Ringe, Ziel)",
    ], size=11.8, lh=17, fill=C["ink"], anchor="middle")

    # Full-width Rollout-Buffer 6 Field Pills
    buf_fields = [
        ("1. Zustand S_{t}", "4 RGB-Frames"),
        ("2. Aktion A_{t}", "gewählter Zug"),
        ("3. Log-Wahrsch.", "log π_{θ}(A_{t}|S_{t})"),
        ("4. Reward r_{t}", "V18-Schrittwert"),
        ("5. State Value", "V(S_{t}) vom Critic"),
        ("6. Done-Flag", "Episode beendet?"),
    ]
    bx = 68
    bw = 166
    gap = 9
    for title_f, sub_f in buf_fields:
        s += rect(bx, 298, bw, 40, C["white"], C["amber_bd"], rx=7, sw=1.3)
        s += txt(bx + bw / 2, 315, title_f, size=11.8, weight="700", fill=C["amber"], anchor="middle")
        s += txt(bx + bw / 2, 331, sub_f, size=11, fill=C["slate"], anchor="middle")
        bx += bw + gap

    # Phase 2 Box 2.1 (right): GAE Advantage
    s += rect(782, 404, 328, 102, C["white"], C["violet"], rx=10, sw=1.8)
    s += txt(946, 426, "1. Vorteil berechnen (GAE)", size=13.5, weight="700", fill=C["violet"], anchor="middle")
    s += multiline(946, 449, [
        "War Aktion A_{t} besser oder schlechter",
        "als der erwartete State Value V(S_{t})?",
        "Â_{t} > 0 → verstärken · Â_{t} < 0 → dämpfen",
    ], size=11.8, lh=18, fill=C["slate"], anchor="middle")

    # Phase 2 Box 2.2 (middle): PPO Clipping
    s += rect(414, 404, 328, 102, C["white"], C["violet"], rx=10, sw=2.0)
    s += txt(578, 426, "2. PPO-Clipping (ε = 0,2)", size=13.5, weight="700", fill=C["violet"], anchor="middle")
    s += multiline(578, 449, [
        "Vergleicht neue vs. alte Log-Wahrsch.",
        "Begrenzt Politik-Sprung auf ±20 %",
        "Entropie-Bonus hält Exploration aktiv",
    ], size=11.8, lh=18, fill=C["ink"], anchor="middle")

    # Phase 2 Box 2.3 (left): Weight Update
    s += rect(68, 404, 306, 102, C["white"], C["violet"], rx=10, sw=2.2)
    s += txt(221, 426, "3. Netz-Update (4 Epochen)", size=13.5, weight="700", fill=C["violet"], anchor="middle")
    s += multiline(221, 449, [
        "Aktualisiert NatureCNN, Actor & Critic",
        "per Mini-Batch-Backpropagation (Δθ)",
        "→ zurück in Phase 1 für neue Rollouts",
    ], size=11.8, lh=18, fill=C["ink"], anchor="middle")

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 5. Vier Wege: RL für Large Language Models (umgebrochene Risiko-/Stärke-Boxen!)
# ---------------------------------------------------------------------------
def build_llm_rl_uebersicht() -> str:
    w, h = 1140, 495
    s = svg_header(w, h, "Vier Familien von Reinforcement Learning für Large Language Models")
    s += txt(570, 34, "Weight-Level Self-Improvement: Vier Wege, LLMs mit Feedback zu trainieren", size=19.5, weight="700", anchor="middle")
    s += txt(570, 56, "Von weichen menschlichen Präferenzen (RLHF/DPO) bis zu harten, verifizierbaren Belohnungen (STaR/GRPO)", size=13.2, fill=C["muted"], anchor="middle")

    cards = [
        {
            "x": 24, "num": "1. RLHF (PPO)", "tag": "Ouyang et al. 2022",
            "accent": C["sky"], "bg": C["sky_bg"], "bd": C["sky_bd"],
            "quelle": "Gelerntes Reward-Modell",
            "wie": ["Mensch rankt Antworten,", "Reward-Modell lernt Score,", "PPO + KL-Bremse optimiert"],
            "stark": ["Stil, Hilfsbereitschaft,", "Sicherheit & Tonalität"],
            "risiko": ["Aufwendig (4 Modelle) &", "Reward-Modell-Hacking"],
        },
        {
            "x": 298, "num": "2. DPO", "tag": "Rafailov et al. 2023",
            "accent": C["teal"], "bg": C["teal_bg"], "bd": C["teal_bd"],
            "quelle": "Feste Paare (y_{w} > y_{l})",
            "wie": ["Kein Reward-Modell nötig!", "Gewinner wahrscheinlicher,", "Verlierer unwahrscheinlicher"],
            "stark": ["Einfach, stabil und", "wenig GPU-Speicher"],
            "risiko": ["Rein offline auf", "statischem Datensatz"],
        },
        {
            "x": 572, "num": "3. STaR", "tag": "Zelikman et al. 2022",
            "accent": C["violet"], "bg": C["violet_bg"], "bd": C["violet_bd"],
            "quelle": "Eigene geprüfte Treffer",
            "wie": ["Lösungswege generieren,", "falsche verwerfen, auf", "richtigen nachtrainieren"],
            "stark": ["Einfaches Selbst-", "Bootstrapping (SFT-Loop)"],
            "risiko": ["Wirft Fehlversuche weg", "(kein Negativ-Signal)"],
        },
        {
            "x": 846, "num": "4. GRPO / RLVR", "tag": "Shao 2024 · Guo 2025",
            "accent": C["petrol"], "bg": C["petrol_bg"], "bd": C["petrol"],
            "quelle": "Harter Verifier (Code/Mathe)",
            "wie": ["Gruppe G Antworten samplen,", "relativer Vorteil ohne Critic,", "Online-RL + KL-Bremse"],
            "stark": ["Reasoning, Selbstkorrektur", "& Test-Time Compute"],
            "risiko": ["Braucht objektiv prüfbare", "Aufgaben (Verifier)"],
        },
    ]

    for c in cards:
        x = c["x"]
        sw = 2.6 if "GRPO" in c["num"] else 1.8
        s += rect(x, 78, 262, 396, c["bg"], c["bd"], rx=12, sw=sw)
        s += rect(x, 78, 262, 56, c["accent"], c["accent"], rx=12, sw=1)
        s += f'  <rect x="{x}" y="118" width="262" height="16" fill="{c["accent"]}"/>\n'
        s += txt(x + 14, 104, c["num"], size=16.5, weight="700", fill=C["white"])
        s += txt(x + 14, 124, c["tag"], size=11.5, weight="500", fill="#e2e8f0")

        # Quelle
        s += rect(x + 12, 146, 238, 48, C["white"], c["bd"], rx=8, sw=1.1)
        s += txt(x + 22, 164, "Belohnungssignal:", size=11.5, weight="700", fill=c["accent"])
        s += txt(x + 22, 184, c["quelle"], size=13, weight="600", fill=C["ink"])

        # Mechanismus
        s += rect(x + 12, 204, 238, 90, C["white"], c["bd"], rx=8, sw=1.1)
        s += txt(x + 22, 222, "Kernmechanismus:", size=11.5, weight="700", fill=c["accent"])
        s += multiline(x + 22, 241, c["wie"], size=12.4, lh=18, fill=C["slate"])

        # Staerke (2-zeilig -> kein Überlauf!)
        s += rect(x + 12, 304, 238, 72, C["white"], C["teal_bd"], rx=8, sw=1.2)
        s += txt(x + 22, 322, "Stärke:", size=11.5, weight="700", fill=C["teal"])
        s += multiline(x + 22, 342, c["stark"], size=12.4, lh=18, weight="600", fill=C["ink"])

        # Risiko (strictly red, 2-zeilig -> kein Überlauf!)
        s += rect(x + 12, 386, 238, 74, C["red_bg"], C["red_bd"], rx=8, sw=1.3)
        s += txt(x + 22, 404, "Grenze / Risiko:", size=11.5, weight="700", fill=C["red"])
        s += multiline(x + 22, 424, c["risiko"], size=12.2, lh=18, weight="600", fill=C["red"])

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 6. GRPO & RLVR ohne Critic-Netz (kein LoRA hier, saubere SVG-Subscripts!)
# ---------------------------------------------------------------------------
def build_grpo_rlvr() -> str:
    w, h = 1140, 445
    s = svg_header(w, h, "Ablauf von GRPO und RLVR mit deterministischem Verifier ohne Critic-Netz")
    s += txt(570, 34, "GRPO + RLVR: Wie Reasoning-Modelle ohne Critic-Netz lernen", size=20, weight="700", anchor="middle")
    s += txt(570, 56, "Eigene Darstellung nach Shao et al. (2024) & Guo et al. (2025): Gruppenvorteil statt teurem Critic-Netz", size=13.2, fill=C["muted"], anchor="middle")

    # Arrows behind nodes
    s += arrow(228, 220, 266, 220, color="petrol", sw=2.4)
    for cy in (122, 188, 254, 320):
        s += arrow(452, 220, 494, cy, color="slate", sw=1.8)
        s += arrow(742, cy, 782, 220, color="teal" if cy in (188, 320) else "red", sw=1.8)
    s += path_arrow("M 950 330 L 950 392 L 359 392 L 359 312", color="violet", sw=2.4, dash="6,4")

    # Step 1: Prompt
    s += rect(24, 152, 204, 136, C["sky_bg"], C["sky_bd"], rx=12, sw=2.0)
    s += badge(40, 166, 102, 22, "1. AUFGABE", C["sky"], size=11)
    s += txt(40, 212, "Berechne:", size=13.5, weight="700")
    s += txt(40, 236, "3 + 4 * 2", size=15.5, weight="700", fill=C["sky"], cls="mono")
    s += txt(40, 264, "(oder Text → JSON)", size=12, fill=C["muted"])

    # Step 2: Policy samples G=4 (OHNE LoRA, da LoRA erst in Case Study B folgt!)
    s += rect(266, 132, 186, 178, C["petrol_bg"], C["petrol"], rx=12, sw=2.4)
    s += badge(282, 146, 146, 22, "2. POLICY π_{θ}", C["petrol"], size=11)
    s += txt(359, 194, "Sprachmodell (LLM)", size=14.2, weight="700", anchor="middle")
    s += multiline(359, 220, [
        "Erzeugt G = 4",
        "Antwort-Versuche",
        "mit Temperatur T",
        "(Exploration!)",
    ], size=12.5, lh=19, fill=C["slate"], anchor="middle")

    # Step 3: 4 Candidates + Deterministic Verifier (RLVR)
    cands = [
        (94, "o_{1}: „(3+4)*2 = 14“", "r_{1} = 0,0", "A_{1} = −1,0", False),
        (160, "o_{2}: „4*2=8, +3 → 11“", "r_{2} = 1,0", "A_{2} = +1,0", True),
        (226, "o_{3}: „Ergebnis: 14“", "r_{3} = 0,0", "A_{3} = −1,0", False),
        (292, "o_{4}: „<answer>11</answer>“", "r_{4} = 1,0", "A_{4} = +1,0", True),
    ]
    for y, text_c, rew, adv, ok in cands:
        bg = C["teal_bg"] if ok else C["red_bg"]
        bd = C["teal"] if ok else C["red_bd"]
        fg = C["teal"] if ok else C["red"]
        s += rect(494, y, 248, 54, bg, bd, rx=9, sw=1.8)
        s += txt(506, y + 22, text_c, size=12.4, weight="700", fill=C["ink"])
        s += txt(506, y + 42, f"RLVR-Prüfer: {rew}  |  {adv}", size=11.6, weight="700", fill=fg, cls="mono")

    # Step 4: GRPO Update + KL
    s += rect(782, 112, 336, 218, C["violet_bg"], C["violet"], rx=12, sw=2.2)
    s += badge(798, 126, 232, 22, "3. GRPO-UPDATE OHNE CRITIC", C["violet"], size=11)
    s += multiline(798, 170, [
        "• Gruppenmittel μ_{r} = 0,5 · Streuung σ_{r} = 0,5",
        "• Relativer Vorteil: A_{i} = (r_{i} − μ_{r}) / σ_{r}",
        "• Treffer (A_{i} > 0): Tokens verstärken",
        "• Fehler (A_{i} < 0): Tokens abschwächen",
        "• KL-Strafe gegen eingefrorenes Basis-",
        "  modell π_{ref} verhindert Sprachverfall!",
    ], size=12.3, lh=23, fill=C["ink"])

    # Bottom feedback label
    s += rect(464, 372, 352, 38, C["white"], C["violet_bd"], rx=8, sw=1.4)
    s += txt(640, 396, "Gewichts-Update Δθ (Ebene-2-RSI!)", size=13, weight="700", fill=C["violet"], anchor="middle")

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 7. Großer Kurs-Abschluß: Die gesamte 13-Wochen-ML-Landkarte in 4 Akten
# ---------------------------------------------------------------------------
def build_kurs_gesamtbild() -> str:
    w, h = 1240, 475
    s = svg_header(w, h, "Das Gesamtbild des 13-Wochen-Kurses: Vier Akte unter der Kernthese Kompression zu Generalisierung")
    s += txt(620, 32, "13 Wochen Machine Learning & KI: Die gesamte Landkarte auf einen Blick", size=20, weight="700", anchor="middle")

    # Kernthese Banner
    s += rect(24, 48, 1192, 42, C["petrol"], C["petrol"], rx=10, sw=1)
    s += txt(620, 74, "Roter Faden: ML komprimiert Muster in Daten so, daß sie auf unbekannte Fälle generalisieren; jedes Verfahren ist ein eigener Kompromiß.", size=13.5, weight="700", fill=C["white"], anchor="middle")

    # Arrows between Acts (behind boxes)
    for ax in (306, 610, 914):
        s += arrow(ax, 232, ax + 22, 232, color="slate", sw=2.4)

    acts = [
        {
            "x": 24, "title": "Akt I · VL 01–03", "sub": "Daten & Muster",
            "accent": C["slate"], "bg": C["slate_bg"], "bd": C["slate_bd"],
            "items": [
                "VL 01: KI/ML-Taxonomie, Cloud &",
                "   Praxisbeispiele (Instagram/YouTube)",
                "VL 02: Data Science, EDA, Visualisierung",
                "   & Korrelation vs. Kausalität",
                "VL 03: Unsupervised Learning (K-Means,",
                "   Isolation Forest & Embeddings)",
            ],
            "risk": "Datenmüll, Confounder, verschiedene Skalen",
        },
        {
            "x": 328, "title": "Akt II · VL 04–06", "sub": "Klassisches ML & Prüfen",
            "accent": C["sky"], "bg": C["sky_bg"], "bd": C["sky_bd"],
            "items": [
                "VL 04: Regression, Verlustfunktion,",
                "   Gradient Descent, Ridge & Lasso",
                "VL 05: Klassifikation, Entscheidungs-",
                "   bäume, Random Forest & XGBoost",
                "VL 06: Evaluation, CV, Bayes-Basisrate,",
                "   Fehlerkosten & Data Leakage",
            ],
            "risk": "Overfitting, Data Leakage, Prävalenz-Falle",
        },
        {
            "x": 632, "title": "Akt III · VL 07–09", "sub": "Deep Learning & Ethik",
            "accent": C["teal"], "bg": C["teal_bg"], "bd": C["teal_bd"],
            "items": [
                "VL 07: Neuronale Netze (MLPs), Backprop,",
                "   PyTorch, Dropout & AdamW",
                "VL 08: Computer Vision, CNNs,",
                "   Augmentation & Transfer Learning",
                "VL 09: Explainable AI (SHAP, Grad-CAM),",
                "   Bias, Fairness & EU AI Act",
            ],
            "risk": "Black Box, Shortcuts & Proxy-Bias",
        },
        {
            "x": 936, "title": "Akt IV · VL 10–13", "sub": "GenAI, Agenten & RL",
            "accent": C["petrol"], "bg": C["petrol_bg"], "bd": C["petrol"],
            "items": [
                "VL 10: Transformer, Self-Attention &",
                "   Qwen3 Deep Dive (live)",
                "VL 11: Prompting, RAG, Halluzinationen,",
                "   Self-Hosting & Diffusion",
                "VL 12: Agenten, Guardrails & Evals",
                "VL 13: RL, Sonic 2, RLVR/GRPO & RSI",
            ],
            "risk": "Halluzination, Injection & Reward Hacking",
        },
    ]

    for a in acts:
        x = a["x"]
        sw = 2.6 if "IV" in a["title"] else 1.8
        s += rect(x, 106, 282, 282, a["bg"], a["bd"], rx=12, sw=sw)
        s += rect(x, 106, 282, 52, a["accent"], a["accent"], rx=12, sw=1)
        s += f'  <rect x="{x}" y="142" width="282" height="16" fill="{a["accent"]}"/>\n'
        s += txt(x + 14, 129, a["title"], size=12.8, weight="700", fill="#e2e8f0")
        s += txt(x + 14, 149, a["sub"], size=15.5, weight="700", fill=C["white"])

        s += rect(x + 10, 168, 262, 150, C["white"], a["bd"], rx=8, sw=1.1)
        s += multiline(x + 18, 189, a["items"], size=12.1, lh=21, fill=C["ink"])

        s += rect(x + 10, 326, 262, 52, C["red_bg"], C["red_bd"], rx=8, sw=1.2)
        s += txt(x + 18, 344, "Typische Fehlerfallen:", size=11, weight="700", fill=C["red"])
        s += txt(x + 18, 365, a["risk"], size=10.6, weight="600", fill=C["red"])

    # Bottom Foundation Bar: Anhang A-D
    s += rect(24, 404, 1192, 56, C["violet_bg"], C["violet_bd"], rx=10, sw=1.6)
    s += txt(44, 427, "Praxis- & Methoden-Fundament (Anhänge A–D):", size=13.2, weight="700", fill=C["violet"])
    s += txt(44, 448, "Anhang A: Python, uv & Marimo   ·   Anhang B: Mathematik-Werkzeugkasten   ·   Anhang C: Zeitreihen   ·   Anhang D: Eigenes Semesterprojekt & Praxis-Audit", size=12.6, fill=C["ink"])

    s += "</svg>\n"
    return s


def main() -> None:
    save_svg("13-ml-paradigmen.drawio.svg", build_ml_paradigmen())
    save_svg("13-rl-schleife.drawio.svg", build_rl_schleife())
    save_svg("13-rl-taxonomie.drawio.svg", build_rl_taxonomie())
    save_svg("13-sonic2-cnn-ppo.drawio.svg", build_sonic2_cnn_ppo())
    save_svg("13-llm-rl-uebersicht.drawio.svg", build_llm_rl_uebersicht())
    save_svg("13-grpo-rlvr.drawio.svg", build_grpo_rlvr())
    save_svg("13-kurs-gesamtbild.drawio.svg", build_kurs_gesamtbild())


if __name__ == "__main__":
    main()
