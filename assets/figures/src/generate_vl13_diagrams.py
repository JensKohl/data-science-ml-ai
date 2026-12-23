#!/usr/bin/env python3
"""
Erzeugt alle 7 technischen SVG-Diagramme fuer Vorlesung 13 (Reinforcement Learning)
mit grosser, hoersaaltauglicher Typografie, striktem Rot-Protokoll (Rot ausschliesslich
fuer Fehler, Risiken, Warnungen oder Engpaesse) und synchronisiert sie in:
  - assets/diagrams/
  - web/public/diagrams/
  - slides/public/diagrams/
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
    return f'  <text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{c}>{escape(s)}</text>\n'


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
            "x": 740, "title": "3. Reinforcement Learning", "badge": "VL 13 · HEUTE",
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
        sw = 2.8 if "HEUTE" in c["badge"] else 1.8
        s += rect(x, 76, 352, 342, c["bg"], c["bd"], rx=12, sw=sw)
        s += rect(x, 76, 352, 46, c["accent"], c["accent"], rx=12, sw=1)
        s += f'  <rect x="{x}" y="106" width="352" height="16" fill="{c["accent"]}"/>\n'
        s += txt(x + 16, 105, c["title"], size=16, weight="700", fill=C["white"])
        bw = 104 if "HEUTE" in c["badge"] else 76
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
# 2. Die RL-Grundschleife (korrigierte Notation S_t, A_t, R_{t+1}, S_{t+1})
# ---------------------------------------------------------------------------
def build_rl_schleife() -> str:
    w, h = 1120, 445
    s = svg_header(w, h, "Reinforcement-Learning-Grundschleife: Agent, Umwelt, Zustand, Aktion und Belohnung")
    s += txt(560, 34, "Die Grundschleife des Reinforcement Learning", size=20, weight="700", anchor="middle")
    s += txt(560, 56, "Eigene Aktionen verändern die Umwelt und damit alle künftigen Trainingsdaten", size=13.5, fill=C["muted"], anchor="middle")

    # Arrows behind nodes
    # Top path: Agent -> Environment (Action A_t)
    s += path_arrow("M 420 155 C 510 92, 610 92, 700 155", color="petrol", sw=3.0)
    # Bottom path 1: Environment -> Agent (State S_{t+1})
    s += path_arrow("M 700 245 C 610 315, 510 315, 420 245", color="teal", sw=3.0)
    # Bottom path 2: Environment -> Agent (Reward R_{t+1})
    s += path_arrow("M 700 225 C 610 270, 510 270, 420 225", color="amber", sw=2.6, dash="6,4")

    # Agent box
    s += rect(70, 125, 350, 160, C["petrol_bg"], C["petrol"], rx=14, sw=2.5)
    s += badge(90, 140, 118, 26, "AGENT", C["petrol"], size=12.5)
    s += txt(90, 192, "Entscheidet nach Strategie (Policy π)", size=15, weight="700", fill=C["ink"])
    s += multiline(90, 218, [
        "• Kennt Startregeln oft nicht im Voraus",
        "• Wählt Aktion A_t im Zustand S_t",
        "• Passt Gewichte θ aus Erfahrung an",
    ], size=13, lh=20, fill=C["slate"])

    # Environment box
    s += rect(700, 125, 350, 160, C["teal_bg"], C["teal"], rx=14, sw=2.5)
    s += badge(720, 140, 175, 26, "UMWELT (ENVIRONMENT)", C["teal"], size=12)
    s += txt(720, 192, "Reagiert auf Aktion A_t", size=15, weight="700", fill=C["ink"])
    s += multiline(720, 218, [
        "• Spielwelt, Simulator, Roboter oder",
        "  Python-Verifier (bei LLMs / RLVR)",
        "• Liefert neuen Zustand S_{t+1} & R_{t+1}",
    ], size=13, lh=20, fill=C["slate"])

    # Edge label pills
    s += rect(455, 86, 210, 44, C["white"], C["petrol_bd"], rx=8, sw=1.5)
    s += txt(560, 105, "Aktion A_t", size=14.5, weight="700", fill=C["petrol"], anchor="middle")
    s += txt(560, 123, "z. B. Springen, Lenken, Token", size=12, fill=C["muted"], anchor="middle")

    s += rect(452, 232, 216, 38, C["amber_bg"], C["amber_bd"], rx=8, sw=1.4)
    s += txt(560, 256, "Belohnung (Reward) R_{t+1}", size=13.5, weight="700", fill=C["amber"], anchor="middle")

    s += rect(446, 286, 228, 42, C["white"], C["teal_bd"], rx=8, sw=1.5)
    s += txt(560, 305, "Neuer Zustand (State) S_{t+1}", size=14, weight="700", fill=C["teal"], anchor="middle")
    s += txt(560, 322, "Pixelbild, Sensorwerte, Textkontext", size=11.8, fill=C["muted"], anchor="middle")

    # Bottom contrast bar
    s += rect(70, 352, 980, 72, C["slate_bg"], C["slate_bd"], rx=10, sw=1.5)
    s += txt(90, 377, "Drei Kernunterschiede zum Überwachten Lernen (VL 04–08):", size=13.5, weight="700", fill=C["ink"])
    s += txt(90, 402, "1. Kein fertiger Datensatz: Aktionen steuern künftige Daten.   2. Verzögertes Feedback: Wirkung oft erst viele Schritte später.   3. Ziel: Diskontierte Gesamtsumme G_t.", size=13, fill=C["slate"])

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
    s += txt(401, 148, "Kombiniert Politik & Wertschätzung", size=15, weight="700")
    s += multiline(401, 174, [
        "• Actor lernt Policy π_θ direkt",
        "• Critic schätzt Zustandswert V(s) →",
        "  geringere Gradienten-Varianz!",
        "• Klassiker: A2C, SAC, PPO (Clipping)",
        "• Praxis: Sonic 2, Robotik, RLHF",
    ], size=12.8, lh=21, fill=C["ink"])

    # Card 3: Policy-based
    s += rect(775, 86, 317, 218, C["teal_bg"], C["teal_bd"], rx=12, sw=2.0)
    s += badge(791, 100, 152, 24, "3. POLICY-BASED", C["teal"], size=11.5)
    s += txt(791, 148, "Lernt Strategie π_θ direkt", size=15, weight="700")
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
# 4. Schematischer Ablauf CNN + PPO bei Sonic 2
# ---------------------------------------------------------------------------
def build_sonic2_cnn_ppo() -> str:
    w, h = 1140, 480
    s = svg_header(w, h, "Schematischer Ablauf von CNN und PPO bei Sonic the Hedgehog 2")
    s += txt(570, 32, "Case Study A: Architektur von CNN + PPO bei Sonic the Hedgehog 2", size=19.5, weight="700", anchor="middle")
    s += txt(570, 54, "Verbindet Computer Vision (VL 08) mit Actor-Critic-RL (JensKohl/Sonic2_ReinforcementLearning)", size=13, fill=C["muted"], anchor="middle")

    # Phase 1 container
    s += rect(24, 72, 1092, 198, C["slate_bg"], C["slate_bd"], rx=12, sw=1.5)
    s += badge(40, 84, 345, 24, "PHASE 1: SPIELEN & ERFAHRUNGEN SAMMELN", C["petrol"], size=11.5)

    # Phase 2 container
    s += rect(24, 288, 1092, 174, C["violet_bg"], C["violet_bd"], rx=12, sw=1.5)
    s += badge(40, 300, 345, 24, "PHASE 2: LERNEN AUS DEM ROLLOUT-BUFFER", C["violet"], size=11.5)

    # Arrows Phase 1 (behind boxes)
    s += arrow(222, 182, 260, 182, color="petrol", sw=2.4)
    s += arrow(462, 182, 502, 152, color="petrol", sw=2.2)
    s += arrow(462, 182, 502, 214, color="teal", sw=2.2)
    s += arrow(722, 150, 770, 172, color="petrol", sw=2.2)
    s += arrow(722, 216, 770, 196, color="teal", sw=2.0, dash="4,3")
    # Down from Phase 1 to Buffer
    s += arrow(930, 248, 930, 336, color="amber", sw=2.4)
    # Phase 2 horizontal arrows (right to left flow or left to right)
    s += arrow(768, 386, 720, 386, color="violet", sw=2.4)
    s += arrow(430, 386, 384, 386, color="violet", sw=2.4)
    # Feedback arrow from Update back to CNN/Actor-Critic
    s += path_arrow("M 210 336 L 210 258 L 360 258 L 360 242", color="violet", sw=2.2, dash="5,4")

    # Box 1.1: Frame Stack
    s += rect(40, 122, 182, 120, C["white"], C["sky_bd"], rx=10, sw=1.8)
    s += txt(131, 146, "4 gestapelte Frames", size=13.5, weight="700", fill=C["sky"], anchor="middle")
    s += multiline(131, 170, [
        "84 × 84 × 4 Pixel",
        "(FrameSkip = 4)",
        "Macht Tempo und",
        "Sprungkurve sichtbar",
    ], size=12, lh=17, fill=C["slate"], anchor="middle")

    # Box 1.2: NatureCNN
    s += rect(260, 122, 202, 120, C["petrol_bg"], C["petrol"], rx=10, sw=2.0)
    s += txt(361, 146, "NatureCNN (VL 08)", size=14, weight="700", fill=C["petrol"], anchor="middle")
    s += multiline(361, 170, [
        "3× Conv2d + ReLU",
        "Extrahiert Gegner,",
        "Ringe, Plattformen",
        "& Looping-Struktur",
    ], size=12, lh=17, fill=C["ink"], anchor="middle")

    # Box 1.3a: Actor
    s += rect(502, 118, 220, 62, C["white"], C["petrol"], rx=9, sw=2.0)
    s += txt(612, 140, "Actor-Kopf (Policy π_θ)", size=13.5, weight="700", fill=C["petrol"], anchor="middle")
    s += txt(612, 162, "Wählt aus 10 Aktionen (z. B. Spin Dash)", size=11.5, fill=C["slate"], anchor="middle")

    # Box 1.3b: Critic
    s += rect(502, 188, 220, 62, C["white"], C["teal"], rx=9, sw=2.0)
    s += txt(612, 210, "Critic-Kopf (Wert V(s))", size=13.5, weight="700", fill=C["teal"], anchor="middle")
    s += txt(612, 232, "Schätzt langfristige Gesamtbelohnung", size=11.5, fill=C["slate"], anchor="middle")

    # Box 1.4: Environment + V18 Reward
    s += rect(770, 122, 326, 124, C["teal_bg"], C["teal"], rx=10, sw=2.0)
    s += txt(933, 146, "Sonic-2-Umwelt (8 parallel)", size=14, weight="700", fill=C["teal"], anchor="middle")
    s += multiline(933, 170, [
        "• Führt gewählte Aktion im Emulator aus",
        "• Liefert neues Bild S_{t+1} + Status",
        "• Berechnet V18-Reward r_t (Fortschritt,",
        "  Tempo, Anti-Farming, Ringe, Ziel)",
    ], size=12, lh=17, fill=C["ink"], anchor="middle")

    # Box 2.3 (right): Rollout-Buffer
    s += rect(770, 336, 326, 108, C["amber_bg"], C["amber"], rx=10, sw=2.0)
    s += txt(933, 360, "Rollout-Buffer (Erfahrungsspeicher)", size=13.5, weight="700", fill=C["amber"], anchor="middle")
    s += multiline(933, 384, [
        "Speichert je Schritt: (S_t, A_t, log π,",
        "Reward r_t, Wert V(S_t), Done-Flag)",
        "über 8 parallele Umgebungen",
    ], size=12, lh=18, fill=C["ink"], anchor="middle")

    # Box 2.2 (middle): Advantage GAE
    s += rect(430, 336, 290, 108, C["white"], C["violet"], rx=10, sw=1.8)
    s += txt(575, 360, "Vorteil berechnen (GAE)", size=13.5, weight="700", fill=C["violet"], anchor="middle")
    s += multiline(575, 384, [
        "War Aktion A_t besser oder",
        "schlechter als erwartet?",
        "Â_t > 0 → verstärken, Â_t < 0 → dämpfen",
    ], size=12, lh=18, fill=C["slate"], anchor="middle")

    # Box 2.1 (left): PPO Update with Clipping
    s += rect(40, 336, 344, 108, C["white"], C["violet"], rx=10, sw=2.2)
    s += txt(212, 360, "PPO-Update mit Clipping (ε = 0,2)", size=13.5, weight="700", fill=C["violet"], anchor="middle")
    s += multiline(212, 384, [
        "• Actor: begrenzt Politik-Sprung (±20 %)",
        "• Critic: verbessert Wertvorhersage V(s)",
        "• Entropie-Bonus hält Exploration aktiv",
    ], size=12, lh=18, fill=C["ink"], anchor="middle")

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 5. Vier Wege: RL für Large Language Models (ersetzt Gemini-Whiteboard)
# ---------------------------------------------------------------------------
def build_llm_rl_uebersicht() -> str:
    w, h = 1140, 480
    s = svg_header(w, h, "Vier Familien von Reinforcement Learning für Large Language Models")
    s += txt(570, 34, "Weight-Level Self-Improvement: Vier Wege, LLMs mit Feedback zu trainieren", size=19.5, weight="700", anchor="middle")
    s += txt(570, 56, "Von weichen menschlichen Präferenzen (RLHF/DPO) bis zu harten, verifizierbaren Belohnungen (STaR/GRPO)", size=13.2, fill=C["muted"], anchor="middle")

    cards = [
        {
            "x": 24, "num": "1. RLHF (PPO)", "tag": "Ouyang et al. 2022",
            "accent": C["sky"], "bg": C["sky_bg"], "bd": C["sky_bd"],
            "quelle": "Gelerntes Reward-Modell",
            "wie": ["Mensch rankt Antworten,", "Reward-Modell lernt Score,", "PPO + KL-Bremse optimiert"],
            "stark": "Stil, Hilfsbereitschaft, Sicherheit",
            "risiko": "Aufwendig (4 Modelle) & Reward Hacking",
        },
        {
            "x": 298, "num": "2. DPO", "tag": "Rafailov et al. 2023",
            "accent": C["teal"], "bg": C["teal_bg"], "bd": C["teal_bd"],
            "quelle": "Feste Paare (y_w > y_l)",
            "wie": ["Kein Reward-Modell nötig!", "Gewinner wahrscheinlicher,", "Verlierer unwahrscheinlicher"],
            "stark": "Einfach, stabil, wenig VRAM",
            "risiko": "Rein offline (statischer Datensatz)",
        },
        {
            "x": 572, "num": "3. STaR", "tag": "Zelikman et al. 2022",
            "accent": C["violet"], "bg": C["violet_bg"], "bd": C["violet_bd"],
            "quelle": "Eigene geprüfte Treffer",
            "wie": ["Lösungswege generieren,", "falsche verwerfen, auf", "richtigen nachtrainieren"],
            "stark": "Einfaches Selbst-Bootstrapping",
            "risiko": "Nutzt Negativ-Beispiele kaum aus",
        },
        {
            "x": 846, "num": "4. GRPO / RLVR", "tag": "Shao 2024 · Guo 2025",
            "accent": C["petrol"], "bg": C["petrol_bg"], "bd": C["petrol"],
            "quelle": "Harter Verifier (Code/Mathe)",
            "wie": ["Gruppe G Antworten samplen,", "relativer Vorteil ohne Critic,", "Online-RL + KL-Bremse"],
            "stark": "Reasoning & Test-Time Compute",
            "risiko": "Braucht objektiv prüfbare Aufgaben",
        },
    ]

    for c in cards:
        x = c["x"]
        sw = 2.6 if "GRPO" in c["num"] else 1.8
        s += rect(x, 78, 262, 378, c["bg"], c["bd"], rx=12, sw=sw)
        s += rect(x, 78, 262, 56, c["accent"], c["accent"], rx=12, sw=1)
        s += f'  <rect x="{x}" y="118" width="262" height="16" fill="{c["accent"]}"/>\n'
        s += txt(x + 14, 104, c["num"], size=16.5, weight="700", fill=C["white"])
        s += txt(x + 14, 124, c["tag"], size=11.5, weight="500", fill="#e2e8f0")

        # Quelle
        s += rect(x + 12, 146, 238, 48, C["white"], c["bd"], rx=8, sw=1.1)
        s += txt(x + 22, 164, "Belohnungssignal:", size=11.5, weight="700", fill=c["accent"])
        s += txt(x + 22, 184, c["quelle"], size=13, weight="600", fill=C["ink"])

        # Mechanismus
        s += rect(x + 12, 204, 238, 92, C["white"], c["bd"], rx=8, sw=1.1)
        s += txt(x + 22, 222, "Kernmechanismus:", size=11.5, weight="700", fill=c["accent"])
        s += multiline(x + 22, 242, c["wie"], size=12.5, lh=18, fill=C["slate"])

        # Staerke
        s += rect(x + 12, 306, 238, 60, C["white"], C["teal_bd"], rx=8, sw=1.2)
        s += txt(x + 22, 324, "Stärke:", size=11.5, weight="700", fill=C["teal"])
        s += txt(x + 22, 348, c["stark"], size=12.5, weight="600", fill=C["ink"])

        # Risiko (strictly red!)
        s += rect(x + 12, 376, 238, 66, C["red_bg"], C["red_bd"], rx=8, sw=1.3)
        s += txt(x + 22, 394, "Grenze / Risiko:", size=11.5, weight="700", fill=C["red"])
        s += txt(x + 22, 418, c["risiko"], size=12.2, weight="600", fill=C["red"])

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 6. GRPO & RLVR ohne Critic-Netz (Schritt fuer Schritt)
# ---------------------------------------------------------------------------
def build_grpo_rlvr() -> str:
    w, h = 1140, 440
    s = svg_header(w, h, "Ablauf von GRPO und RLVR mit deterministischem Verifier ohne Critic-Netz")
    s += txt(570, 34, "GRPO + RLVR: Wie Reasoning-Modelle ohne Critic-Netz lernen", size=20, weight="700", anchor="middle")
    s += txt(570, 56, "Eigene Darstellung nach Shao et al. (2024) & Guo et al. (2025): Gruppenvorteil statt teurem Wert-Netz", size=13.2, fill=C["muted"], anchor="middle")

    # Arrows behind nodes
    s += arrow(228, 220, 266, 220, color="petrol", sw=2.4)
    for cy in (122, 188, 254, 320):
        s += arrow(452, 220, 496, cy, color="slate", sw=1.8)
        s += arrow(744, cy, 788, 220, color="teal" if cy in (188, 320) else "red", sw=1.8)
    s += path_arrow("M 950 326 L 950 388 L 358 388 L 358 310", color="violet", sw=2.4, dash="6,4")

    # Step 1: Prompt
    s += rect(24, 152, 204, 136, C["sky_bg"], C["sky_bd"], rx=12, sw=2.0)
    s += badge(40, 166, 102, 22, "1. AUFGABE", C["sky"], size=11)
    s += txt(40, 212, "Berechne:", size=13.5, weight="700")
    s += txt(40, 236, "3 + 4 * 2", size=15.5, weight="700", fill=C["sky"], cls="mono")
    s += txt(40, 264, "(oder Text → JSON)", size=12, fill=C["muted"])

    # Step 2: Policy samples G=4
    s += rect(266, 132, 186, 176, C["petrol_bg"], C["petrol"], rx=12, sw=2.4)
    s += badge(282, 146, 138, 22, "2. POLICY π_θ", C["petrol"], size=11)
    s += txt(359, 194, "LLM (LoRA)", size=15, weight="700", anchor="middle")
    s += multiline(359, 220, [
        "Erzeugt G = 4",
        "Antwort-Versuche",
        "mit Temperatur T",
        "(Exploration!)",
    ], size=12.5, lh=19, fill=C["slate"], anchor="middle")

    # Step 3: 4 Candidates + Deterministic Verifier
    cands = [
        (94, "o₁: „(3+4)*2 = 14“", "r₁ = 0,0", "A₁ = −1,0", False),
        (160, "o₂: „4*2=8, +3 → 11“", "r₂ = 1,0", "A₂ = +1,0", True),
        (226, "o₃: „Ergebnis: 14“", "r₃ = 0,0", "A₃ = −1,0", False),
        (292, "o₄: „<answer>11</answer>“", "r₄ = 1,0", "A₄ = +1,0", True),
    ]
    for y, text_c, rew, adv, ok in cands:
        bg = C["teal_bg"] if ok else C["red_bg"]
        bd = C["teal"] if ok else C["red_bd"]
        fg = C["teal"] if ok else C["red"]
        s += rect(496, y, 248, 54, bg, bd, rx=9, sw=1.8)
        s += txt(508, y + 22, text_c, size=12.5, weight="700", fill=C["ink"])
        s += txt(508, y + 42, f"Verifier: {rew}   |   {adv}", size=12, weight="700", fill=fg, cls="mono")

    # Step 4: GRPO Update + KL
    s += rect(788, 114, 326, 212, C["violet_bg"], C["violet"], rx=12, sw=2.2)
    s += badge(804, 128, 224, 22, "3. GRPO-UPDATE OHNE CRITIC", C["violet"], size=11)
    s += multiline(804, 174, [
        "• Gruppenmittel μ_r = 0,5 · Streuung σ_r = 0,5",
        "• Relativer Vorteil: A_i = (r_i − μ_r) / σ_r",
        "• Treffer (A_i > 0): Tokens verstärken",
        "• Fehler (A_i < 0): Tokens abschwächen",
        "• KL-Strafe gegen eingefrorenes Basis-",
        "  modell π_ref verhindert Sprachverfall!",
    ], size=12.5, lh=22, fill=C["ink"])

    # Bottom feedback label
    s += rect(468, 368, 340, 38, C["white"], C["violet_bd"], rx=8, sw=1.4)
    s += txt(638, 392, "Gewichts-Update Δθ (Ebene-2-RSI!)", size=13, weight="700", fill=C["violet"], anchor="middle")

    s += "</svg>\n"
    return s


# ---------------------------------------------------------------------------
# 7. Großer Kurs-Abschluß: Die gesamte 13-Wochen-ML-Landkarte in 4 Akten
# ---------------------------------------------------------------------------
def build_kurs_gesamtbild() -> str:
    w, h = 1140, 490
    s = svg_header(w, h, "Das Gesamtbild des 13-Wochen-Kurses: Vier Akte unter der Kernthese Kompression zu Generalisierung")
    s += txt(570, 32, "13 Wochen Machine Learning & KI: Die gesamte Landkarte auf einen Blick", size=20, weight="700", anchor="middle")

    # Kernthese Banner
    s += rect(28, 48, 1084, 44, C["petrol"], C["petrol"], rx=10, sw=1)
    s += txt(570, 75, "Roter Faden: ML komprimiert Muster in Daten so, daß sie auf unbekannte Fälle generalisieren; jedes Verfahren ist ein eigener Kompromiß.", size=13.5, weight="700", fill=C["white"], anchor="middle")

    # Arrows between Acts (behind boxes)
    for ax in (284, 558, 832):
        s += arrow(ax, 232, ax + 18, 232, color="slate", sw=2.4)

    acts = [
        {
            "x": 28, "title": "Akt I · VL 01–03", "sub": "Daten & Muster",
            "accent": C["slate"], "bg": C["slate_bg"], "bd": C["slate_bd"],
            "items": [
                "VL 01: KI/ML-Taxonomie,",
                "   Cloud & Instagram/YouTube",
                "VL 02: Data Science, EDA,",
                "   Visualisierung, Korrelation",
                "VL 03: Unsupervised Learning",
                "   K-Means, Anomalien, Embeddings",
            ],
            "risk": "Datenmüll, Confounder, Skalen",
        },
        {
            "x": 302, "title": "Akt II · VL 04–06", "sub": "Klassisches ML & Prüfen",
            "accent": C["sky"], "bg": C["sky_bg"], "bd": C["sky_bd"],
            "items": [
                "VL 04: Regression, Loss,",
                "   Gradient Descent, Ridge/Lasso",
                "VL 05: Klassifikation, Bäume,",
                "   Random Forest & XGBoost",
                "VL 06: Evaluation, CV, Bayes,",
                "   Fehlerkosten & Data Leakage",
            ],
            "risk": "Overfitting, Leakage, Prävalenz",
        },
        {
            "x": 576, "title": "Akt III · VL 07–09", "sub": "Deep Learning & Ethik",
            "accent": C["teal"], "bg": C["teal_bg"], "bd": C["teal_bd"],
            "items": [
                "VL 07: MLPs, Backprop,",
                "   PyTorch, Dropout & AdamW",
                "VL 08: Computer Vision, CNNs,",
                "   Augmentation, Transfer Learning",
                "VL 09: XAI (SHAP, Grad-CAM),",
                "   Bias, Fairness & EU AI Act",
            ],
            "risk": "Black Box, Shortcuts, Proxy-Bias",
        },
        {
            "x": 850, "title": "Akt IV · VL 10–13", "sub": "GenAI, Agenten & RL",
            "accent": C["petrol"], "bg": C["petrol_bg"], "bd": C["petrol"],
            "items": [
                "VL 10: Transformer, Attention",
                "   & Qwen3-Röntgenblick",
                "VL 11: Prompting, RAG,",
                "   Halluzinationen & Diffusion",
                "VL 12: Agenten, Guardrails, Evals",
                "VL 13: RL, Sonic 2, RLVR & RSI",
            ],
            "risk": "Halluzination, Injection, Reward Hack",
        },
    ]

    for a in acts:
        x = a["x"]
        sw = 2.6 if "IV" in a["title"] else 1.8
        s += rect(x, 108, 256, 286, a["bg"], a["bd"], rx=12, sw=sw)
        s += rect(x, 108, 256, 54, a["accent"], a["accent"], rx=12, sw=1)
        s += f'  <rect x="{x}" y="146" width="256" height="16" fill="{a["accent"]}"/>\n'
        s += txt(x + 14, 132, a["title"], size=13, weight="700", fill="#e2e8f0")
        s += txt(x + 14, 152, a["sub"], size=15.5, weight="700", fill=C["white"])

        s += rect(x + 10, 172, 236, 152, C["white"], a["bd"], rx=8, sw=1.1)
        s += multiline(x + 18, 193, a["items"], size=12, lh=21, fill=C["ink"])

        s += rect(x + 10, 332, 236, 52, C["red_bg"], C["red_bd"], rx=8, sw=1.2)
        s += txt(x + 18, 350, "Typische Fehlerfallen:", size=11, weight="700", fill=C["red"])
        s += txt(x + 18, 370, a["risk"], size=11.8, weight="600", fill=C["red"])

    # Bottom Foundation Bar: Anhang A-D
    s += rect(28, 412, 1084, 62, C["violet_bg"], C["violet_bd"], rx=10, sw=1.6)
    s += txt(48, 437, "Praxis- & Methoden-Fundament (Anhänge A–D):", size=13.5, weight="700", fill=C["violet"])
    s += txt(48, 460, "Anhang A: Python, uv & Marimo   ·   Anhang B: Mathematik-Werkzeugkasten   ·   Anhang C: Zeitreihen   ·   Anhang D: Eigenes Semesterprojekt & Praxis-Audit", size=12.8, fill=C["ink"])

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
