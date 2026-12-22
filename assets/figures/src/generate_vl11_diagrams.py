#!/usr/bin/env python3
"""
Erzeugt die 5 technischen SVG-Diagramme fuer Vorlesung 11 und synchronisiert sie in:
  - assets/diagrams/
  - web/public/diagrams/
  - slides/public/diagrams/

Farbpalette (kurskonsistent):
  - Petrol / Hauptakzent: #0f5c6e (hell: #e6f2f5)
  - Teal / Loesung / Aktiv: #1a7a6d (hell: #e6f5f2)
  - Amber / Kontrast / Signal: #b8732a (hell: #fdf3e7)
  - Slate / Neutral: #334155 (hell: #f1f5f9, Rand: #cbd5e1)
  - Rot / Warnung / Risiko: #b91c1c (hell: #fef2f2, Rand: #fca5a5)
"""

from __future__ import annotations

import shutil
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[3]
DEST_DIRS = [
    ROOT / "assets" / "diagrams",
    ROOT / "web" / "public" / "diagrams",
    ROOT / "slides" / "public" / "diagrams",
]

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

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
}


def svg_header(w: int, h: int, title: str) -> str:
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{escape(title)}">
  <defs>
    <style>
      text {{ font-family: {FONT}; fill: {C["ink"]}; }}
      .title {{ font-size: 19px; font-weight: 700; fill: {C["ink"]}; }}
      .sub {{ font-size: 12.5px; fill: {C["muted"]}; }}
      .h3 {{ font-size: 13.5px; font-weight: 700; }}
      .body {{ font-size: 11.5px; fill: {C["ink"]}; }}
      .small {{ font-size: 10.5px; fill: {C["muted"]}; }}
      .badge {{ font-size: 10.5px; font-weight: 700; }}
    </style>
    <marker id="arr-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C["slate"]}"/>
    </marker>
    <marker id="arr-petrol" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C["petrol"]}"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C["teal"]}"/>
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C["amber"]}"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{C["red"]}"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="{C["bg"]}"/>
'''


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str, rx: int = 10, sw: float = 1.6, dash: str = "") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>\n'


def text_lines(
    x: float,
    y: float,
    lines: list[str],
    size: float = 11.5,
    weight: str = "400",
    fill: str = C["ink"],
    anchor: str = "start",
    lh: float = 16.0,
) -> str:
    out = []
    for idx, line in enumerate(lines):
        out.append(
            f'  <text x="{x}" y="{y + idx * lh:.1f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{escape(line)}</text>\n'
        )
    return "".join(out)


def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "slate", sw: float = 2.0, dash: str = "") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{C[color]}" stroke-width="{sw}"{da} marker-end="url(#arr-{color})"/>\n'


def path_arrow(d: str, color: str = "slate", sw: float = 2.0, dash: str = "") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <path d="{d}" fill="none" stroke="{C[color]}" stroke-width="{sw}"{da} marker-end="url(#arr-{color})"/>\n'


def save_svg(filename: str, content: str) -> None:
    for d in DEST_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        (d / filename).write_text(content, encoding="utf-8")
    print(f"  [SVG] wrote {filename} ({len(content)/1024:.1f} KB)")


def build_risiko_landkarte() -> None:
    """Diagramm 1: 5-Phasen-Risiko-Landkarte entlang des LLM-Lebenszyklus (analog VL 06)."""
    w, h = 1160, 490
    s = svg_header(w, h, "5-Phasen-Risiko-Landkarte entlang des LLM-Lebenszyklus")
    s += text_lines(28, 34, ["Wo systematische LLM-Risiken entstehen: 5 Phasen vom Datenkorpus bis zum Betrieb"], 18, "700", C["ink"])
    s += text_lines(28, 55, ["Analog zur ML-Fehler-Landkarte (VL 06): Jede Lebenszyklus-Phase erzeugt eigene Risiken und verlangt passende Gegenmaßnahmen."], 12.2, "400", C["muted"])

    phases = [
        (
            "1 · Datenkuratierung",
            "Web-Texte, Bücher, Code",
            [
                "• Inkorrekte & satirische",
                "  Webdaten („Pizza-Kleber“)",
                "• Historische Biases (VL 09)",
                "• Benchmark-Kontamination",
                "  (Data Leakage im Test)",
            ],
            [
                "• Kuratierung & Filterung",
                "• Dekontamination von",
                "  Evaluations-Benchmarks",
                "• Daten-Audits & Herkunft",
            ],
        ),
        (
            "2 · Pre-Training",
            "Next-Token-Vorhersage",
            [
                "• Wurzel der Extrinsic-",
                "  Halluzinationen:",
                "  Statistik ≠ Faktenbank",
                "• Seltene Fakten (Singletons)",
                "  werden geraten (T = 0!)",
            ],
            [
                "• Externes Grounding:",
                "  Markdown-Wissensbasis,",
                "  Hybrid-RAG, GraphRAG",
                "• Keine Fakten-Speicherung",
                "  im Modellgewicht erwarten",
            ],
        ),
        (
            "3 · Post-Training",
            "SFT, RLHF & Alignment",
            [
                "• Antwortzwang: Raten bringt",
                "  Punkte, Passen bringt 0",
                "• Sycophancy (Zustimmen",
                "  trotz falscher Vorgabe)",
                "• Mode Collapse (Einheitsstil)",
            ],
            [
                "• Klare Boundaries im Prompt",
                "  („Nicht im Kontext“ erlauben)",
                "• Verbalized Sampling für",
                "  Antwort-Vielfalt",
                "• Kalibrierte Belohnungen",
            ],
        ),
        (
            "4 · Prompt & Kontext",
            "Anweisung + Grounding",
            [
                "• Prompt-Sensitivität &",
                "  Negations-Schwäche",
                "• Lost in the Middle (VL 10)",
                "• Chunking- & Retrieval-Miss",
                "• Indirekte Prompt Injection",
            ],
            [
                "• 6-Bausteine-Prompt &",
                "  <quelle>-Delimiter",
                "• Ganze .md-Abschnitte oder",
                "  Hybrid Search + Reranking",
                "• Guardrails (VL 12)",
            ],
        ),
        (
            "5 · Inferenz & Betrieb",
            "Sampling & Multi-Turn",
            [
                "• Hohes T / Top-k verstärkt",
                "  Ausreißer-Tokens",
                "• Faithfulness-Fehler trotz",
                "  korrekter Quelle im Kontext",
                "• Multi-Turn-Verfall (Fehler",
                "  verfestigen sich im Chat)",
            ],
            [
                "• Niedriges T bei Fakten",
                "• Chain-of-Verification &",
                "  Prüfkriterien (→ Evals VL 12)",
                "• Kontext-Reset bei",
                "  Themenwechsel + HITL",
            ],
        ),
    ]

    col_w = 208
    gap = 16
    x0 = 28

    for i, (head, sub, risks, fixes) in enumerate(phases):
        x = x0 + i * (col_w + gap)
        # Phase header box
        s += rect(x, 76, col_w, 56, C["petrol_bg"], C["petrol"], rx=10, sw=1.8)
        s += text_lines(x + col_w / 2, 98, [head], 13, "700", C["petrol"], anchor="middle")
        s += text_lines(x + col_w / 2, 117, [sub], 10.8, "400", C["muted"], anchor="middle")

        if i < len(phases) - 1:
            s += arrow(x + col_w + 2, 104, x + col_w + gap - 2, 104, "petrol", 2.0)

        # Connector down
        s += arrow(x + col_w / 2, 132, x + col_w / 2, 150, "slate", 1.6)

        # Risk box (red)
        s += rect(x, 152, col_w, 152, C["red_bg"], C["red_bd"], rx=9, sw=1.5)
        s += rect(x + 10, 160, 126, 20, C["red"], C["red"], rx=6, sw=0)
        s += text_lines(x + 18, 174, ["Typische Risiken"], 10.5, "700", "#ffffff")
        s += text_lines(x + 10, 196, risks, 10.8, "400", C["ink"], lh=16.5)

        # Countermeasure arrow
        s += arrow(x + col_w / 2, 304, x + col_w / 2, 324, "teal", 1.7)

        # Fix box (teal)
        s += rect(x, 326, col_w, 136, C["teal_bg"], C["teal_bd"], rx=9, sw=1.5)
        s += rect(x + 10, 334, 148, 20, C["teal"], C["teal"], rx=6, sw=0)
        s += text_lines(x + 18, 348, ["Wirksame Gegenmittel"], 10.5, "700", "#ffffff")
        s += text_lines(x + 10, 370, fixes, 10.8, "400", C["ink"], lh=16.2)

    s += "</svg>\n"
    save_svg("11-llm-risiko-landkarte.drawio.svg", s)


def build_grounding_architekturen() -> None:
    """Diagramm 2: Die 4 Grounding-Architekturen im Vergleich (2026)."""
    w, h = 1160, 480
    s = svg_header(w, h, "Die 4 Grounding-Architekturen im Vergleich (Stand 2026)")
    s += text_lines(28, 34, ["Wissensanbindung (Grounding) 2026: Vier Architekturen von 0 € bis Enterprise"], 18, "700", C["ink"])
    s += text_lines(28, 55, ["Gemeinsames Ziel: Fakten liegen außerhalb der Modellgewichte. Wahl richtet sich nach Datenmenge, Kosten, Struktur und Latenz."], 12.2, "400", C["muted"])

    cards = [
        (
            "1 · Long-Context Stuffing",
            "Komplette Dateien im Prompt",
            C["slate"],
            C["slate_bg"],
            C["slate_bd"],
            ["Dokumente (< 100 S.)", "direkt in <quelle>", "128k–1M Kontext", "LLM antwortet"],
            "Kosten: 0 € DB, hohe Token-Kosten",
            "Ideal: Ad-hoc-Analyse kleiner Pakete",
            "Grenze: Lost in the Middle, skaliert nicht",
        ),
        (
            "2 · Markdown-Ordner",
            "index.md + Abschnitte (kein Chunking)",
            C["teal"],
            C["teal_bg"],
            C["teal_bd"],
            ["Ordner mit .md-Dateien", "index.md + Stichwort/grep", "Ganzer Abschnitt geladen", "LLM mit <quelle>"],
            "Kosten: ~0 € (Git / Dateisystem)",
            "Ideal: Studien-, Team- & KMU-Wikis",
            "Ausblick VL 12: AGENTS.md + Agentic Search",
        ),
        (
            "3 · Vektor- & Hybrid-RAG",
            "Chunking + Embeddings (VL 03)",
            C["petrol"],
            C["petrol_bg"],
            C["petrol_bd"],
            ["Dokumente → Chunks", "Embeddings + BM25 Index", "Top-k + Reranker", "LLM mit Top-k Chunks"],
            "Kosten: Cloud-DB + Re-Indexing",
            "Ideal: 100.000+ PDFs & Synonym-Suche",
            "Grenze: Starres Chunking zerreißt Kontext",
        ),
        (
            "4 · Ontologie / GraphRAG",
            "Entitäten, Relationen & Regeln",
            C["amber"],
            C["amber_bg"],
            C["amber_bd"],
            ["Texte → Entitäten-Graph", "(Gesetz)→[ersetzt]→(Art.)", "Multi-Hop-Graphsuche", "LLM mit Teilgraph"],
            "Kosten: Hoher Schema-/Pflegeaufwand",
            "Ideal: Recht, Medizin, Lieferketten",
            "Stärke: Globale & Multi-Hop-Fragen",
        ),
    ]

    cw = 264
    gap = 16
    x0 = 28

    for idx, (title, sub, col, bg, bd, steps, c1, c2, c3) in enumerate(cards):
        x = x0 + idx * (cw + gap)
        s += rect(x, 76, cw, 376, "#ffffff", bd, rx=11, sw=1.7)
        s += rect(x, 76, cw, 54, bg, bd, rx=11, sw=1.7)
        s += text_lines(x + cw / 2, 99, [title], 13.5, "700", col, anchor="middle")
        s += text_lines(x + cw / 2, 118, [sub], 10.8, "400", C["muted"], anchor="middle")

        # 4 miniature pipeline boxes
        by = 144
        for si, st in enumerate(steps):
            bfill = bg if si == 3 else "#f8fafc"
            bstr = col if si == 3 else C["slate_bd"]
            fw = "700" if si == 3 else "500"
            s += rect(x + 18, by, cw - 36, 32, bfill, bstr, rx=7, sw=1.3)
            s += text_lines(x + cw / 2, by + 20, [st], 11.2, fw, col if si == 3 else C["ink"], anchor="middle")
            if si < 3:
                s += arrow(x + cw / 2, by + 32, x + cw / 2, by + 48, "slate", 1.5)
            by += 49

        # Summary strip at bottom
        s += rect(x + 12, 344, cw - 24, 96, "#f8fafc", C["slate_bd"], rx=8, sw=1.1)
        s += text_lines(x + 20, 365, [c1], 10.5, "700", col)
        s += text_lines(x + 20, 386, [c2], 10.5, "400", C["ink"])
        s += text_lines(x + 20, 407, [c3], 10.5, "400", C["muted"])
        if idx == 3:
            pass

    # Bottom caution note
    s += text_lines(
        580,
        469,
        ["Wichtig bei allen 4 Ansätzen: Grounding senkt Halluzinationen drastisch, schließt Faithfulness-Fehler aber nie vollständig aus."],
        11.2,
        "700",
        C["red"],
        anchor="middle",
    )
    s += "</svg>\n"
    save_svg("11-grounding-architekturen.drawio.svg", s)


def build_diffusion_training_inferenz() -> None:
    """Diagramm 3: Diffusion Schritt fuer Schritt: Training (oben) vs. Inferenz (unten)."""
    w, h = 1160, 500
    s = svg_header(w, h, "Diffusion Schritt für Schritt: Training vs. Inferenz")
    s += text_lines(28, 32, ["Diffusion Schritt für Schritt: Rauschen erkennen lernen (Training) und rückwärts anwenden (Inferenz)"], 17.5, "700", C["ink"])
    s += text_lines(28, 53, ["Leitbild: Ein Tropfen Tinte löst sich leicht im Wasser auf (Forward). Das Netz lernt, pro Schritt einen kleinen Hauch Nebel zurückzunehmen."], 12.0, "400", C["muted"])

    # --- ROW 1: TRAINING ---
    s += rect(24, 72, 1112, 194, C["petrol_bg"], C["petrol_bd"], rx=12, sw=1.6)
    s += rect(38, 84, 330, 24, C["petrol"], C["petrol"], rx=6, sw=0)
    s += text_lines(50, 100, ["PHASE 1 · TRAINING (millionenfach wiederholt)"], 11.5, "700", "#ffffff")
    s += text_lines(382, 100, ["Ein direkter Rausch-Schritt pro Trainingsbild: keine 50er-Schleife nötig!"], 11.2, "600", C["petrol"])

    t_boxes = [
        (40, 122, 165, 118, "#ffffff", C["petrol"], "1 · Echtes Bild + Text", ["Foto x₀ → eingefrorener", "VAE → Latent z₀", "(64×64×4) + Text c"]),
        (232, 122, 200, 118, "#ffffff", C["amber"], "2 · Bekanntes Rauschen ε", ["Ziehe Zufalls-Schritt t ∈ [1, T]", "und Gauß-Rauschen ε.", "Mische direkt in 1 Schritt:", "z_t = √ᾱ_t·z₀ + √(1-ᾱ_t)·ε"]),
        (460, 122, 205, 118, C["amber_bg"], C["amber"], "3 · Diffusionsnetz ε_θ", ["U-Net oder DiT erhält:", "(z_t, Zeitschritt t, CLIP(c)).", "15 % Text leer → lernt CFG.", "Schätzt Rauschen ε̂!"]),
        (693, 122, 195, 118, C["red_bg"], C["red"], "4 · MSE-Verlust (VL 04)", ["Vergleiche geschätztes", "mit echtem Rauschen:", "L = || ε − ε̂ ||²", "Einfacher Regressions-Loss!"]),
        (916, 122, 204, 118, C["teal_bg"], C["teal"], "5 · Backprop (VL 07)", ["Gradienten berechnen &", "Gewichte θ per AdamW", "aktualisieren.", "(VAE & CLIP bleiben fest!)"]),
    ]
    for i, (bx, by, bw, bh, fill, strk, head, lines) in enumerate(t_boxes):
        s += rect(bx, by, bw, bh, fill, strk, rx=9, sw=1.6)
        s += text_lines(bx + bw / 2, by + 24, [head], 12, "700", strk, anchor="middle")
        s += text_lines(bx + 11, by + 46, lines, 10.6, "400", C["ink"], lh=16.5)
        if i < len(t_boxes) - 1:
            nx = t_boxes[i + 1][0]
            s += arrow(bx + bw + 2, by + bh / 2, nx - 2, by + bh / 2, "petrol", 2.0)

    # --- ROW 2: INFERENZ ---
    s += rect(24, 284, 1112, 198, C["teal_bg"], C["teal_bd"], rx=12, sw=1.6)
    s += rect(38, 296, 360, 24, C["teal"], C["teal"], rx=6, sw=0)
    s += text_lines(50, 312, ["PHASE 2 · INFERENZ / BILDERZEUGUNG (20–50 Schritte)"], 11.5, "700", "#ffffff")
    s += text_lines(412, 312, ["Alle Gewichte eingefroren: schrittweises Entrauschen aus reinem Zufall"], 11.2, "600", C["teal"])

    i_boxes = [
        (40, 336, 178, 120, "#ffffff", C["slate"], "1 · Start: Reines Rauschen", ["Ziehe Zufalls-Latent", "z_T ~ N(0, I) (100 % Schnee)", "+ Nutzer-Prompt c", "über CLIP-Encoder"]),
        (250, 336, 224, 120, C["amber_bg"], C["amber"], "2 · Netz schätzt Rauschen", ["Trainiertes U-Net / DiT", "schätzt Rauschanteil ε̂", "mit Cross-Attention auf Text", "+ Guidance Scale w (CFG)"]),
        (506, 336, 214, 120, "#ffffff", C["teal"], "3 · Scheduler zieht ab", ["Entfernt kleinen Rauschanteil:", "z_t → z_{t−1} (erst grobe", "Formen, dann Textur &", "feine Details)"]),
        (752, 336, 170, 120, "#ffffff", C["petrol"], "4 · VAE-Decoder", ["Entpackt fertiges", "Latent z₀ (64×64×4)", "8× größer zurück in", "scharfe Pixel"]),
        (952, 336, 168, 120, C["petrol_bg"], C["petrol"], "5 · Fertiges Bild", ["Hochauflösendes Bild", "(z. B. 512×512×3", "oder 1024×1024×3)", "passend zum Prompt"]),
    ]
    for i, (bx, by, bw, bh, fill, strk, head, lines) in enumerate(i_boxes):
        s += rect(bx, by, bw, bh, fill, strk, rx=9, sw=1.6)
        s += text_lines(bx + bw / 2, by + 24, [head], 12, "700", strk, anchor="middle")
        s += text_lines(bx + 11, by + 46, lines, 10.6, "400", C["ink"], lh=16.5)
        if i < len(i_boxes) - 1:
            nx = i_boxes[i + 1][0]
            s += arrow(bx + bw + 2, by + bh / 2, nx - 2, by + bh / 2, "teal", 2.0)

    # Feedback loop arrow from Box 3 back to Box 2 (20-50x)
    s += path_arrow("M 613 456 L 613 472 L 362 472 L 362 458", "amber", 2.1, dash="5,3")
    s += rect(418, 461, 146, 19, C["amber_bg"], C["amber"], rx=6, sw=1.1)
    s += text_lines(491, 474, ["20–50 × wiederholen"], 10.5, "700", C["amber"], anchor="middle")

    s += "</svg>\n"
    save_svg("11-diffusion-training-inferenz.drawio.svg", s)


def build_latent_diffusion_pipeline() -> None:
    """Diagramm 4: Die 3 Bausteine von Latent Diffusion (CLIP + Latent Denoiser + VAE, 48x kleiner)."""
    w, h = 1160, 440
    s = svg_header(w, h, "Latent-Diffusion-Gesamtarchitektur: CLIP, Latent-Raum und VAE")
    s += text_lines(28, 32, ["Latent Diffusion (Rombach et al. 2022): Drei neuronale Netze arbeiten zusammen"], 18, "700", C["ink"])
    s += text_lines(28, 53, ["Phase 0 (vorab trainiert & eingefroren): CLIP übersetzt Text, VAE komprimiert Pixel um Faktor 48. Nur der Entrauscher läuft iterativ."], 12.0, "400", C["muted"])

    # TOP PATH: Text Conditioning (Amber)
    s += rect(34, 82, 210, 82, C["amber_bg"], C["amber"], rx=10, sw=1.6)
    s += text_lines(139, 106, ["① Text-Prompt"], 13, "700", C["amber"], anchor="middle")
    s += text_lines(139, 126, ["„Historische Bibliothek", "im warmen Lampenlicht“"], 11, "400", C["ink"], anchor="middle", lh=16)

    s += arrow(244, 123, 294, 123, "amber", 2.0)

    s += rect(296, 82, 266, 82, C["amber_bg"], C["amber"], rx=10, sw=1.8)
    s += text_lines(429, 105, ["② Text-Encoder (CLIP / T5)"], 13, "700", C["amber"], anchor="middle")
    s += text_lines(429, 125, ["Eingefroren (vorab kontrastiv trainiert)", "Tokens → Bedeutungsvektoren (77 × 768)"], 10.8, "400", C["ink"], anchor="middle", lh=16)

    # Cross-Attention arrow down into Latent Denoiser
    s += path_arrow("M 562 123 L 622 123 L 622 204", "amber", 2.2)
    s += rect(572, 148, 168, 38, "#ffffff", C["amber"], rx=7, sw=1.3)
    s += text_lines(656, 164, ["Cross-Attention (VL 10)"], 11, "700", C["amber"], anchor="middle")
    s += text_lines(656, 179, ["steuert jeden Schritt + CFG"], 10.2, "400", C["muted"], anchor="middle")

    # Efficiency Callout Box (top right)
    s += rect(776, 82, 350, 82, C["petrol_bg"], C["petrol"], rx=10, sw=1.5, dash="5,3")
    s += text_lines(951, 104, ["Warum der Latent-Raum? (48× weniger Rechenlast)"], 12, "700", C["petrol"], anchor="middle")
    s += text_lines(
        951,
        124,
        [
            "Pixelraum: 512 × 512 × 3 = 786.432 Werte",
            "Latent-Raum:  64 × 64 × 4 =  16.384 Werte (48× kleiner!)",
        ],
        10.8,
        "500",
        C["ink"],
        anchor="middle",
        lh=17,
    )

    # BOTTOM PATH: Latent Space & Image (Petrol / Teal)
    # Dashed Latent Space container
    s += rect(278, 196, 514, 152, "#f8fafc", C["petrol_bd"], rx=12, sw=1.6, dash="6,4")
    s += text_lines(294, 215, ["KOMPRIMIERTER LATENT-RAUM (64 × 64 × 4)"], 11, "700", C["petrol"])

    s += rect(34, 224, 210, 108, C["slate_bg"], C["slate_bd"], rx=10, sw=1.6)
    s += text_lines(139, 248, ["③ Start-Rauschen z_T"], 13, "700", C["slate"], anchor="middle")
    s += text_lines(139, 269, ["Zufälliges Gauß-Rauschen", "direkt im 64×64×4-Format", "(kein pixelgroßes Rauschen!)"], 10.8, "400", C["ink"], anchor="middle", lh=16)

    s += arrow(244, 278, 294, 278, "petrol", 2.0)

    s += rect(296, 226, 246, 106, C["petrol_bg"], C["petrol"], rx=10, sw=1.8)
    s += text_lines(419, 250, ["④ Entrauscher (U-Net / DiT)"], 13, "700", C["petrol"], anchor="middle")
    s += text_lines(419, 271, ["Schätzt Rauschen ε̂(z_t, t, c)", "mit Zeitschritt t & Text-Vektor.", "Einziges Netz im Loop!"], 10.8, "400", C["ink"], anchor="middle", lh=16)

    s += arrow(542, 278, 578, 278, "petrol", 2.0)

    s += rect(580, 226, 194, 106, C["teal_bg"], C["teal"], rx=10, sw=1.7)
    s += text_lines(677, 250, ["⑤ Scheduler (Sampler)"], 13, "700", C["teal"], anchor="middle")
    s += text_lines(677, 271, ["Zieht Rauschen ab:", "z_T → … → z₀", "(20–50 Schritte)"], 10.8, "400", C["ink"], anchor="middle", lh=16)

    # Loop back inside latent space
    s += path_arrow("M 677 332 L 677 362 L 419 362 L 419 334", "teal", 2.0, dash="5,3")
    s += rect(486, 352, 126, 20, "#ffffff", C["teal"], rx=6, sw=1.1)
    s += text_lines(549, 366, ["t = T → 0"], 10.8, "700", C["teal"], anchor="middle")

    # Out to VAE Decoder -> Final Image
    s += arrow(774, 278, 822, 278, "teal", 2.0)

    s += rect(824, 224, 144, 108, C["violet_bg"], C["violet"], rx=10, sw=1.8)
    s += text_lines(896, 248, ["⑥ VAE-Decoder"], 12.5, "700", C["violet"], anchor="middle")
    s += text_lines(896, 269, ["Eingefroren:", "Entpackt 8×", "64×64×4 →", "512×512×3"], 10.6, "400", C["ink"], anchor="middle", lh=15.5)

    s += arrow(968, 278, 996, 278, "violet", 2.0)

    s += rect(998, 224, 128, 108, C["teal_bg"], C["teal"], rx=10, sw=1.8)
    s += text_lines(1062, 252, ["⑦ Bild"], 13.5, "700", C["teal"], anchor="middle")
    s += text_lines(1062, 274, ["512 × 512 × 3", "(oder 1024²)", "Pixel-Ausgabe"], 10.8, "500", C["ink"], anchor="middle", lh=16)

    # Bottom Legend
    s += rect(34, 386, 1092, 38, "#f8fafc", C["slate_bd"], rx=8, sw=1.1)
    s += text_lines(
        580,
        409,
        ["Im Training gibt es zusätzlich den VAE-Encoder (echtes Bild → z₀). Bei der Inferenz reicht der VAE-Decoder am Ende."],
        11.2,
        "600",
        C["slate"],
        anchor="middle",
    )

    s += "</svg>\n"
    save_svg("11-latent-diffusion-pipeline.drawio.svg", s)


def build_unet_vs_dit() -> None:
    """Diagramm 5: Raschka-Stil technischer Schaltplan-Vergleich: U-Net vs. DiT + Flow Matching."""
    w, h = 1160, 560
    s = svg_header(w, h, "Technischer Schaltplan-Vergleich: U-Net vs. Diffusion Transformer (DiT)")
    s += text_lines(28, 32, ["Blick in den Entrauscher: U-Net (SD 1.5 / XL) vs. Diffusion Transformer / DiT (SD3 / Flux)"], 17.5, "700", C["ink"])
    s += text_lines(28, 53, ["Signalfluß von unten nach oben: Der Wechsel von Faltungen (VL 08) zu Patch-Transformern (VL 08 & VL 10) + Flow Matching."], 12.0, "400", C["muted"])

    # ==================== LEFT PANEL: U-NET ====================
    s += rect(24, 72, 542, 466, "#fafdff", C["petrol_bd"], rx=12, sw=1.6)
    s += rect(40, 84, 510, 32, C["petrol_bg"], C["petrol"], rx=8, sw=1.4)
    s += text_lines(295, 105, ["U-Net-Entrauscher (Stable Diffusion 1.5 / XL, 2022–2023)"], 13, "700", C["petrol"], anchor="middle")

    # Input at bottom
    s += rect(170, 480, 250, 38, C["slate_bg"], C["slate"], rx=8, sw=1.4)
    s += text_lines(295, 504, ["Eingabe: Verrauschtes Latent z_t (64×64×4)"], 11.2, "600", C["ink"], anchor="middle")

    # Left Encoder tower (going UP-LEFT) & Right Decoder tower (going UP-RIGHT)
    # Bottom arrow splits to Encoder Start
    s += path_arrow("M 230 480 L 230 458 L 145 458 L 145 442", "petrol", 1.8)

    # Encoder blocks (bottom to top on left)
    s += rect(52, 388, 186, 52, C["petrol_bg"], C["petrol"], rx=8, sw=1.5)
    s += text_lines(145, 409, ["Conv2D-Down Block 1"], 11.5, "700", C["petrol"], anchor="middle")
    s += text_lines(145, 427, ["64×64 → 32×32 (Faltung VL 08)"], 10.2, "400", C["ink"], anchor="middle")

    s += arrow(145, 388, 145, 356, "petrol", 1.8)

    s += rect(52, 302, 186, 52, C["petrol_bg"], C["petrol"], rx=8, sw=1.5)
    s += text_lines(145, 323, ["Conv2D-Down Block 2"], 11.5, "700", C["petrol"], anchor="middle")
    s += text_lines(145, 341, ["32×32 → 16×16 + Self-Attn"], 10.2, "400", C["ink"], anchor="middle")

    # Into Bottleneck (top-middle U-turn)
    s += path_arrow("M 145 302 L 145 270 L 188 270", "petrol", 1.8)

    # Bottleneck
    s += rect(190, 244, 210, 52, C["amber_bg"], C["amber"], rx=8, sw=1.8)
    s += text_lines(295, 265, ["Bottleneck (8×8) + Cross-Attn"], 11.5, "700", C["amber"], anchor="middle")
    s += text_lines(295, 283, ["Text CLIP(c) + Zeitschritt t"], 10.2, "400", C["ink"], anchor="middle")

    # Out of Bottleneck to Decoder
    s += path_arrow("M 400 270 L 445 270 L 445 300", "teal", 1.8)

    # Decoder blocks (top to bottom on right? Wait: keep strict bottom-to-top? Better: U-shape going DOWN on right OR clear Up-Encoder -> Bottleneck -> Up-Decoder?
    # Actually let's do strict bottom-to-top for BOTH: Input at bottom-left -> Encoder UP -> Bottleneck -> Decoder UP? No, classic U-Net is readable as Left-Up -> Top-Bridge -> Right-Down OR Bottom-Input -> Encoder -> Bottleneck -> Decoder -> Top-Output!
    # Wait: Let's draw U-Net cleanly Bottom-to-Top: Input (bottom) -> Downsampling 64->16 -> Bottleneck 8x8 -> Upsampling 16->64 -> Output (top) with clean curved Skip-Connections on the right! Zero ambiguity AND strictly bottom-to-top just like Raschka!)
    # Let's reset Left Panel to crisp bottom-to-top U-Net stack with side Skip-Connections!
    s = svg_header(w, h, "Technischer Schaltplan-Vergleich: U-Net vs. Diffusion Transformer (DiT)")
    s += text_lines(28, 32, ["Blick in den Entrauscher: U-Net (SD 1.5 / XL) vs. Diffusion Transformer / DiT (SD3 / Flux)"], 17.5, "700", C["ink"])
    s += text_lines(28, 53, ["Signalfluß strikt von unten nach oben: Wechsel von CNN-Faltungen (VL 08) zu Patch-Transformern (VL 08 & VL 10) + Flow Matching."], 12.0, "400", C["muted"])

    # LEFT PANEL: U-NET (strict bottom-to-top with Skip Connections)
    s += rect(24, 72, 542, 468, "#fafdff", C["petrol_bd"], rx=12, sw=1.6)
    s += rect(40, 84, 510, 32, C["petrol_bg"], C["petrol"], rx=8, sw=1.4)
    s += text_lines(295, 105, ["U-Net (Stable Diffusion 1.5 / XL · CNN + Skip-Connections)"], 12.6, "700", C["petrol"], anchor="middle")

    # Output at top
    s += rect(120, 128, 310, 34, C["teal_bg"], C["teal"], rx=8, sw=1.6)
    s += text_lines(275, 149, ["Ausgabe: Geschätztes Rauschen ε̂ (64×64×4)"], 10.8, "700", C["teal"], anchor="middle")

    # Decoder Upsampling
    s += rect(150, 182, 250, 50, C["petrol_bg"], C["petrol"], rx=8, sw=1.5)
    s += text_lines(275, 202, ["Decoder · Upsampling (Conv2D)"], 11.8, "700", C["petrol"], anchor="middle")
    s += text_lines(275, 219, ["16×16 → 32×32 → 64×64 + Cross-Attn"], 10.3, "400", C["ink"], anchor="middle")
    s += arrow(275, 182, 275, 164, "teal", 1.9)

    # Bottleneck
    s += rect(150, 254, 250, 56, C["amber_bg"], C["amber"], rx=8, sw=1.8)
    s += text_lines(275, 276, ["Bottleneck (8×8 · globale Struktur)"], 11.8, "700", C["amber"], anchor="middle")
    s += text_lines(275, 294, ["Self-Attention + Cross-Attention auf Text"], 10.3, "400", C["ink"], anchor="middle")
    s += arrow(275, 254, 275, 234, "petrol", 1.9)

    # Encoder Downsampling
    s += rect(150, 332, 250, 50, C["petrol_bg"], C["petrol"], rx=8, sw=1.5)
    s += text_lines(275, 352, ["Encoder · Downsampling (Conv2D)"], 11.8, "700", C["petrol"], anchor="middle")
    s += text_lines(275, 369, ["64×64 → 32×32 → 16×16 (Faltung VL 08)"], 10.3, "400", C["ink"], anchor="middle")
    s += arrow(275, 332, 275, 312, "petrol", 1.9)

    # Input at bottom
    s += rect(150, 404, 250, 38, C["slate_bg"], C["slate"], rx=8, sw=1.4)
    s += text_lines(275, 427, ["Eingabe: Verrauschtes Latent z_t (64×64×4)"], 11.0, "600", C["ink"], anchor="middle")
    s += arrow(275, 404, 275, 384, "slate", 1.9)

    # Side injection (Left): CLIP + Time t
    s += rect(38, 256, 86, 54, "#ffffff", C["amber"], rx=7, sw=1.4)
    s += text_lines(81, 277, ["CLIP(c)"], 11, "700", C["amber"], anchor="middle")
    s += text_lines(81, 294, ["+ Zeit t"], 10.5, "500", C["ink"], anchor="middle")
    s += arrow(124, 283, 148, 283, "amber", 1.8)

    # Skip-Connection (Right): Encoder -> Decoder bypassing Bottleneck
    s += path_arrow("M 400 357 L 444 357 L 444 207 L 402 207", "teal", 2.0, dash="5,3")
    s += rect(452, 256, 102, 54, "#ffffff", C["teal"], rx=7, sw=1.3)
    s += text_lines(503, 275, ["Skip-Verbindung"], 10.5, "700", C["teal"], anchor="middle")
    s += text_lines(503, 291, ["rettet feine", "Kanten (VL 08)"], 10, "400", C["muted"], anchor="middle", lh=13)

    # Bottom summary pill Left
    s += rect(40, 460, 510, 64, "#f8fafc", C["slate_bd"], rx=8, sw=1.1)
    s += text_lines(
        52,
        480,
        [
            "• Stark bei lokalen Bildmustern (Faltungen), skaliert aber schlechter auf riesige Modelle.",
            "• Klassische DDPM-Trajektorien verlaufen gekrümmt (oft 30–50 Schritte nötig).",
            "• Beispiele: Stable Diffusion 1.5 (~860 Mio. Param.), SDXL (~2,6 Mrd. Param.).",
        ],
        10.5,
        "400",
        C["ink"],
        lh=16.5,
    )

    # ==================== RIGHT PANEL: DiT + FLOW MATCHING ====================
    s += rect(594, 72, 542, 468, "#fafdfb", C["teal_bd"], rx=12, sw=1.6)
    s += rect(610, 84, 510, 32, C["teal_bg"], C["teal"], rx=8, sw=1.4)
    s += text_lines(865, 105, ["Diffusion Transformer · DiT + Flow Matching (SD3 / Flux, ab 2024)"], 12.4, "700", C["teal"], anchor="middle")

    # Output at top
    s += rect(694, 128, 330, 34, C["teal_bg"], C["teal"], rx=8, sw=1.6)
    s += text_lines(859, 149, ["Ausgabe: Geschwindigkeitsfeld v̂ (Flow Matching)"], 10.8, "700", C["teal"], anchor="middle")

    # Linear Unpatchify
    s += rect(726, 180, 266, 36, "#ffffff", C["teal"], rx=8, sw=1.4)
    s += text_lines(859, 202, ["Linear + Unpatchify → 64×64×4 Latent"], 11.0, "600", C["ink"], anchor="middle")
    s += arrow(859, 180, 859, 164, "teal", 1.9)

    # Stacked DiT Transformer Block (with N x badge!)
    s += rect(716, 234, 286, 106, C["teal_bg"], C["teal"], rx=10, sw=1.8)
    s += rect(1012, 264, 108, 42, C["amber_bg"], C["amber"], rx=8, sw=1.4)
    s += text_lines(1066, 282, ["N × gestapelt"], 11, "700", C["amber"], anchor="middle")
    s += text_lines(1066, 297, ["(z. B. 28–57 Blöcke)"], 9.8, "500", C["ink"], anchor="middle")
    s += line_dash(1002, 285, 1012, 285, C["amber"])

    s += text_lines(859, 255, ["DiT-Transformer-Block (VL 10)"], 12.0, "700", C["teal"], anchor="middle")
    s += rect(734, 265, 250, 28, "#ffffff", C["teal_bd"], rx=6, sw=1.2)
    s += text_lines(859, 283, ["Multi-Head Self-/Joint-Attention (Bild + Text)"], 10.3, "600", C["ink"], anchor="middle")
    s += rect(734, 300, 250, 28, "#ffffff", C["teal_bd"], rx=6, sw=1.2)
    s += text_lines(859, 318, ["SwiGLU / MLP + Residual + adaLN-Zero (Zeit t)"], 10.3, "600", C["ink"], anchor="middle")
    s += arrow(859, 234, 859, 218, "teal", 1.9)

    # Patchify (Bridge to ViT VL 08!)
    s += rect(726, 356, 266, 36, C["petrol_bg"], C["petrol"], rx=8, sw=1.5)
    s += text_lines(859, 378, ["Patchify (2×2-Patches wie ViT, VL 08) + RoPE"], 10.8, "600", C["petrol"], anchor="middle")
    s += arrow(859, 356, 859, 342, "teal", 1.9)

    # Input at bottom
    s += rect(726, 408, 266, 34, C["slate_bg"], C["slate"], rx=8, sw=1.4)
    s += text_lines(859, 429, ["Eingabe: Verrauschtes Latent z_t (64×64×4)"], 11.0, "600", C["ink"], anchor="middle")
    s += arrow(859, 408, 859, 394, "slate", 1.9)

    # Side injection (Left of DiT): CLIP + T5 + Time t
    s += rect(608, 258, 94, 58, "#ffffff", C["amber"], rx=7, sw=1.4)
    s += text_lines(655, 277, ["CLIP + T5"], 11, "700", C["amber"], anchor="middle")
    s += text_lines(655, 293, ["Text-Tokens"], 10.0, "500", C["ink"], anchor="middle")
    s += text_lines(655, 307, ["+ Zeit t"], 10.0, "500", C["muted"], anchor="middle")
    s += arrow(702, 287, 714, 287, "amber", 1.8)

    # Bottom summary pill Right
    s += rect(610, 460, 510, 64, "#f8fafc", C["slate_bd"], rx=8, sw=1.1)
    s += text_lines(
        622,
        480,
        [
            "• Vereint VL 08 (ViT-Patches) & VL 10 (Transformer + RoPE): skaliert wie ein LLM!",
            "• Flow Matching lernt gerade Pfade z_0 ↔ ε → scharfe Bilder in oft 4–20 Schritten.",
            "• Gemeinsame Bild-Text-Attention liefert deutlich bessere Text- & Detailtreue (Flux, SD3).",
        ],
        10.5,
        "400",
        C["ink"],
        lh=16.5,
    )

    s += "</svg>\n"
    save_svg("11-unet-vs-dit-schaltplan.drawio.svg", s)


def line_dash(x1: float, y1: float, x2: float, y2: float, color: str) -> str:
    return f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.6" stroke-dasharray="3,2"/>\n'


def main() -> None:
    print("[VL11 Diagrams] Generating 5 SVGs ...")
    build_risiko_landkarte()
    build_grounding_architekturen()
    build_diffusion_training_inferenz()
    build_latent_diffusion_pipeline()
    build_unet_vs_dit()
    print("[VL11 Diagrams] Done.")


if __name__ == "__main__":
    main()
