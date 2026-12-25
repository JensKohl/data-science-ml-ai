#!/usr/bin/env python3
"""
Erzeugt alle 8 technischen SVG-Diagramme fuer Vorlesung 11 mit grosser,
hoersaaltauglicher Typografie und synchronisiert sie in:
  - assets/diagrams/
  - web/public/diagrams/
  - slides/public/diagrams/

Diagramme:
  1. 11-gan-prinzip.drawio.svg               (NEU: Generator vs. Diskriminator + Anwendungen)
  2. 11-latent-diffusion-pipeline.drawio.svg (vergroesserter Text)
  3. 11-diffusion-training-inferenz.drawio.svg (vergroesserter Text)
  4. 11-unet-vs-dit-schaltplan.drawio.svg    (Raschka-Stil U-Net vs. DiT + Flow Matching)
  5. 11-llm-risiko-landkarte.drawio.svg      (vergroesserter Text)
  6. 11-prompt-anatomie-alammar.drawio.svg   (NEU: Prompt-Anatomie nach Alammar & Grootendorst)
  7. 11-grounding-architekturen.drawio.svg   (vergroesserter Text)
  8. 11-ontologie-knowledge-graph.drawio.svg (NEU: Ontologie verknuepft heterogene Datenquellen)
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
      text {{ font-family: {FONT}; }}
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


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str, rx: int = 10, sw: float = 1.7, dash: str = "") -> str:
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
) -> str:
    out = []
    for idx, line in enumerate(lines):
        out.append(
            f'  <text x="{x}" y="{y + idx * lh:.1f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{escape(line)}</text>\n'
        )
    return "".join(out)


def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "slate", sw: float = 2.2, dash: str = "") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{C[color]}" stroke-width="{sw}"{da} marker-end="url(#arr-{color})"/>\n'


def path_arrow(d: str, color: str = "slate", sw: float = 2.2, dash: str = "") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <path d="{d}" fill="none" stroke="{C[color]}" stroke-width="{sw}"{da} marker-end="url(#arr-{color})"/>\n'


def line_dash(x1: float, y1: float, x2: float, y2: float, color: str) -> str:
    return f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.8" stroke-dasharray="4,2"/>\n'


def save_svg(filename: str, content: str) -> None:
    for d in DEST_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        (d / filename).write_text(content, encoding="utf-8")
    print(f"  [SVG] wrote {filename} ({len(content)/1024:.1f} KB)")


def build_gan_prinzip() -> None:
    """NEU: Generator vs. Diskriminator Duell + 4 Praxis-Anwendungen."""
    w, h = 1080, 440
    s = svg_header(w, h, "Funktionsprinzip eines Generative Adversarial Network (GAN)")
    s += text_lines(28, 34, ["Generative Adversarial Networks (GANs): Das Duell zweier neuronaler Netze"], 20, "700", C["ink"])
    s += text_lines(28, 56, ["Vorläufer: Predictability Minimization (Schmidhuber 1992) · Bild-Durchbruch: Goodfellow et al. (2014)"], 13, "400", C["muted"])

    # Left: Noise -> Generator -> Fake image
    s += rect(28, 86, 152, 90, C["slate_bg"], C["slate"], rx=10)
    s += text_lines(104, 118, ["Zufallsvektor z"], 14.5, "700", C["slate"], anchor="middle")
    s += text_lines(104, 142, ["z ~ N(0, I)", "(Start-Rauschen)"], 12.5, "400", C["muted"], anchor="middle", lh=17)

    s += arrow(180, 131, 218, 131, "petrol")

    s += rect(220, 80, 218, 102, C["petrol_bg"], C["petrol"], rx=10, sw=2.0)
    s += text_lines(329, 108, ["Generator G"], 16, "700", C["petrol"], anchor="middle")
    s += text_lines(329, 130, ["(„Fälscher“-Netz)"], 13, "600", C["ink"], anchor="middle")
    s += text_lines(329, 152, ["Erzeugt künstliches", "Bild G(z) aus z"], 12.5, "400", C["muted"], anchor="middle", lh=16.5)

    s += arrow(438, 131, 480, 131, "petrol")

    s += rect(482, 92, 136, 78, "#ffffff", C["amber"], rx=9)
    s += text_lines(550, 123, ["Fälschung"], 14.5, "700", C["amber"], anchor="middle")
    s += text_lines(550, 145, ["Generiertes Bild"], 12.5, "400", C["ink"], anchor="middle")

    # Real training data (bottom middle)
    s += rect(482, 206, 136, 78, C["teal_bg"], C["teal"], rx=9)
    s += text_lines(550, 237, ["Echte Fotos"], 14.5, "700", C["teal"], anchor="middle")
    s += text_lines(550, 259, ["Trainingsdaten x"], 12.5, "400", C["ink"], anchor="middle")

    # Both enter Discriminator
    s += path_arrow("M 618 131 L 656 131 L 656 172 L 686 172", "amber")
    s += path_arrow("M 618 245 L 656 245 L 656 206 L 686 206", "teal")

    s += rect(688, 136, 212, 106, C["amber_bg"], C["amber"], rx=10, sw=2.0)
    s += text_lines(794, 165, ["Diskriminator D"], 16, "700", C["amber"], anchor="middle")
    s += text_lines(794, 187, ["(„Kunstgutachter“ / CNN)"], 12.8, "600", C["ink"], anchor="middle")
    s += text_lines(794, 210, ["Prüft: Echt (1)", "oder Fälschung (0)?"], 12.8, "400", C["muted"], anchor="middle", lh=17)

    s += arrow(900, 189, 938, 189, "amber")

    s += rect(940, 146, 114, 86, C["slate_bg"], C["slate"], rx=10)
    s += text_lines(997, 178, ["Urteil &"], 14, "700", C["slate"], anchor="middle")
    s += text_lines(997, 198, ["Verlust"], 14, "700", C["slate"], anchor="middle")
    s += text_lines(997, 218, ["0 ... 1"], 12.5, "600", C["ink"], anchor="middle")

    # Backprop feedback loop to BOTH D and G (Amber/Petrol statt Rot - striktes Rot-Protokoll!)
    s += path_arrow("M 997 232 L 997 308 L 329 308 L 329 184", "petrol", 2.1, dash="6,3")
    s += path_arrow("M 794 308 L 794 244", "amber", 2.1, dash="6,3")
    s += rect(468, 294, 344, 28, "#ffffff", C["petrol"], rx=7, sw=1.4)
    s += text_lines(640, 313, ["Backpropagation trainiert G & D gegeneinander"], 12.5, "700", C["petrol"], anchor="middle")

    # Applications strip at bottom
    s += rect(28, 342, 1026, 78, "#f8fafc", C["slate_bd"], rx=10, sw=1.3)
    s += text_lines(46, 366, ["Typische Anwendungen:"], 13.5, "700", C["petrol"])
    s += text_lines(220, 366, ["• Synthetische Porträts & Daten-Augmentation    • Mode: Virtual Try-On (Kleidung anprobieren)"], 13, "500", C["ink"])
    s += text_lines(220, 392, ["• Super-Resolution (Schärfen alter Fotos)       • Bild-zu-Bild-Übersetzung (Tag ↔ Nacht, Skizze → Foto)"], 13, "500", C["ink"])

    s += "</svg>\n"
    save_svg("11-gan-prinzip.drawio.svg", s)


def build_risiko_landkarte() -> None:
    """Diagramm: 5-Phasen-Risiko-Landkarte mit deutlich groesserer, hoersaaltauglicher Schrift."""
    w, h = 1140, 540
    s = svg_header(w, h, "5-Phasen-Risiko-Landkarte entlang des LLM-Lebenszyklus")
    s += text_lines(24, 34, ["Wo LLM-Risiken entstehen: 5 Phasen vom Datenkorpus bis zum Betrieb"], 20, "700", C["ink"])
    s += text_lines(24, 57, ["Analog zur ML-Fehler-Landkarte (VL 06): Jede Phase erzeugt eigene Schwächen und verlangt passende Gegenmittel."], 13.2, "400", C["muted"])

    phases = [
        (
            "1 · Daten",
            "Web-Texte & Code",
            ["• Falsche / ironische", "  Web-Daten („Pizza“)", "• Historische Biases", "• Prüfdaten-Leakage", "  im Training"],
            ["• Daten-Filterung", "• Dekontamination", "  von Benchmarks", "• Daten-Audits"],
        ),
        (
            "2 · Pre-Training",
            "Next-Token-Ziel",
            ["• Extrinsic-Halluzi-", "  nationen: Statistik", "  ≠ Nachschlagewerk", "• Seltene Fakten", "  werden geraten"],
            ["• Externes Grounding", "  (Markdown, RAG,", "  Ontologie)", "• Keine Fakten im", "  Gewicht erwarten"],
        ),
        (
            "3 · Post-Training",
            "SFT & Alignment",
            ["• Rate-Zwang (Raten", "  bringt Punkte)", "• Sycophancy (gibt", "  Nutzern recht)", "• Mode Collapse"],
            ["• Boundaries erlauben", "  „Weiß ich nicht“", "• Verbalized Sampling", "  für Vielfalt", "• Kalibrierte Strafen"],
        ),
        (
            "4 · Prompt/Kontext",
            "Eingabe & Quellen",
            ["• Sensitivität &", "  Negations-Fehler", "• Lost in the Middle", "• Chunking-Brüche", "• Prompt Injection"],
            ["• Klare Prompt-", "  Anatomie + <quelle>", "• Ganze Abschnitte", "  oder Hybrid-RAG", "• Guardrails (VL 12)"],
        ),
        (
            "5 · Betrieb",
            "Inferenz & Chat",
            ["• Hohes T verstärkt", "  Ausreißer-Tokens", "• Faithfulness-Fehler", "  trotz Quelle", "• Multi-Turn-Verfall"],
            ["• Niedriges T für", "  Faktenaufgaben", "• Verification / CoVe", "• Neuer Chat statt", "  Endlos-Dialog"],
        ),
    ]

    col_w = 206
    gap = 15
    x0 = 24

    for i, (head, sub, risks, fixes) in enumerate(phases):
        x = x0 + i * (col_w + gap)
        s += rect(x, 78, col_w, 60, C["petrol_bg"], C["petrol"], rx=10, sw=1.9)
        s += text_lines(x + col_w / 2, 103, [head], 15, "700", C["petrol"], anchor="middle")
        s += text_lines(x + col_w / 2, 124, [sub], 12.2, "400", C["muted"], anchor="middle")

        if i < len(phases) - 1:
            s += arrow(x + col_w + 2, 108, x + col_w + gap - 2, 108, "petrol", 2.2)

        s += arrow(x + col_w / 2, 138, x + col_w / 2, 158, "slate", 1.8)

        # Risk box (red)
        s += rect(x, 160, col_w, 174, C["red_bg"], C["red_bd"], rx=9, sw=1.6)
        s += rect(x + 10, 169, 138, 24, C["red"], C["red"], rx=6, sw=0)
        s += text_lines(x + 18, 186, ["Typische Risiken"], 12.2, "700", "#ffffff")
        s += text_lines(x + 10, 212, risks, 13.0, "400", C["ink"], lh=21.5)

        s += arrow(x + col_w / 2, 334, x + col_w / 2, 356, "teal", 1.9)

        # Fix box (teal)
        s += rect(x, 358, col_w, 164, C["teal_bg"], C["teal_bd"], rx=9, sw=1.6)
        s += rect(x + 10, 367, 158, 24, C["teal"], C["teal"], rx=6, sw=0)
        s += text_lines(x + 18, 384, ["Gegenmaßnahmen"], 12.2, "700", "#ffffff")
        s += text_lines(x + 10, 409, fixes, 12.8, "400", C["ink"], lh=20.5)

    s += "</svg>\n"
    save_svg("11-llm-risiko-landkarte.drawio.svg", s)


def build_prompt_anatomie_alammar() -> None:
    """NEU: Komplette Prompt-Anatomie (6 Kernbausteine nach Alammar & Grootendorst 2024 + 5 moderne Praxis-Ergänzungen)."""
    w, h = 1080, 560
    s = svg_header(w, h, "Anatomie eines präzisen Prompts: 6 Kernbausteine plus 5 moderne Praxis-Ergänzungen")
    s += text_lines(22, 31, ["Anatomie eines präzisen Prompts (erweitert nach Alammar & Grootendorst 2024)"], 20, "700", C["ink"])
    s += text_lines(22, 53, ["Beispiel: Recherche-Assistent (Brücke zu VL 12) · 6 Kernbausteine plus 5 bewährte Erweiterungen aus Forschung & Praxis"], 13.2, "400", C["muted"])

    # Left vertical grouping: SYSTEM-PROMPT (rows 0..3) and USER-PROMPT (rows 4..5)
    # Row geometry
    y0 = 68
    bh = 56
    gap = 7
    sys_h = 4 * bh + 3 * gap
    usr_y = y0 + sys_h + 10
    usr_h = 2 * bh + 1 * gap

    # System-Prompt side rail & soft container
    s += rect(18, y0 - 4, 1044, sys_h + 8, "#f8fafc", C["petrol_bd"], rx=10, sw=1.4, dash="5,3")
    s += rect(24, y0 + 2, 34, sys_h - 4, C["petrol"], C["petrol"], rx=7, sw=0)
    s += f'<text x="46" y="{y0 + sys_h / 2:.1f}" transform="rotate(-90 46 {y0 + sys_h / 2:.1f})" font-size="13.5" font-weight="700" fill="#ffffff" text-anchor="middle">SYSTEM-PROMPT</text>\n'

    # User-Prompt side rail & soft container
    s += rect(18, usr_y - 4, 1044, usr_h + 8, "#fffbeb", C["amber_bd"], rx=10, sw=1.4, dash="5,3")
    s += rect(24, usr_y + 2, 34, usr_h - 4, C["amber"], C["amber"], rx=7, sw=0)
    s += f'<text x="46" y="{usr_y + usr_h / 2:.1f}" transform="rotate(-90 46 {usr_y + usr_h / 2:.1f})" font-size="13.5" font-weight="700" fill="#ffffff" text-anchor="middle">USER-PROMPT</text>\n'

    sys_blocks = [
        ("1 · Rolle & Zielgruppe", C["petrol"], C["petrol_bg"],
         ["„Du bist ein wissenschaftlicher Recherche-", "Assistent für Studierende (sachlich, knapp).“"],
         ["Legt Fachperspektive,", "Sprachniveau & Stil fest."]),
        ("2 · Harte Grenzen", C["violet"], C["violet_bg"],
         ["„Nutze nur <quelle>. Fehlt ein Beleg, antworte:", "‚Nicht in den Quellen belegt.‘“"],
         ["Stoppt den Rate-Zwang", "(Guardrails / Boundaries)."]),
        ("3 · Beispiele (Few-Shot)", C["teal"], C["teal_bg"],
         ["„✅ GUT: ‚96,5 % Accuracy [Quelle 2]‘", "❌ SCHLECHT: ‚Studien zeigen gute Werte‘“"],
         ["Zeigt Qualitätsmaßstab", "und typische Fehler."]),
        ("4 · Format & Prüfung", C["slate"], C["slate_bg"],
         ["„JSON (kernaussage, quelle_id, grenze);", "max. 120 Wörter, Beleg je Aussage.“"],
         ["Maschinenlesbar & klar", "überprüfbar (Evals)."]),
    ]

    usr_blocks = [
        ("5 · Kontext & <quelle>", C["amber"], C["amber_bg"],
         ["„<quelle> [3 Fachartikel-Abstracts zu KI in", "der medizinischen Bilddiagnostik] </quelle>“"],
         ["Kapselt Fremddaten", "gegen Prompt Injection."]),
        ("6 · Präzise Aufgabe", C["teal"], C["teal_bg"],
         ["„Vergleiche die 3 Quellen zu Stärken & Grenzen", "von CNNs und benenne offene Widersprüche.“"],
         ["Klares Ziel ohne", "Interpretationsspielraum."]),
    ]

    def draw_rows(rows, start_y):
        out = ""
        yy = start_y
        for label, col, bg, ex_lines, desc_lines in rows:
            out += rect(66, yy, 198, bh, col, col, rx=8, sw=0)
            out += text_lines(165, yy + 33, [label], 13.8, "700", "#ffffff", anchor="middle")

            out += rect(272, yy, 488, bh, bg, col, rx=8, sw=1.5)
            out += text_lines(285, yy + 24, ex_lines, 13.4, "600", C["ink"], lh=19.5)

            out += arrow(762, yy + bh / 2, 786, yy + bh / 2, "slate", 1.8)

            out += rect(788, yy, 266, bh, "#ffffff", C["slate_bd"], rx=8, sw=1.3)
            out += text_lines(800, yy + 24, desc_lines, 13.4, "500", C["slate"], lh=19.5)
            yy += bh + gap
        return out

    s += draw_rows(sys_blocks, y0)
    s += draw_rows(usr_blocks, usr_y)

    # Bottom bar: 5 modern practice additions explicitly highlighted!
    bar_y = usr_y + usr_h + 14
    s += rect(18, bar_y, 1044, 72, C["teal_bg"], C["teal"], rx=10, sw=1.7)
    s += text_lines(34, bar_y + 22, ["+ 5 BEWÄHRTE ERWEITERUNGEN AUS FORSCHUNG & PRAXIS (Quellen im Webbook):"], 13.4, "700", C["teal"])

    pills = [
        ("① System- vs. User-Trennung", 198, C["petrol"]),
        ("② <quelle>-Delimiter", 172, C["amber"]),
        ("③ JSON-Schema Output", 190, C["slate"]),
        ("④ Context Engineering", 192, C["teal"]),
        ("⑤ Self-Consistency / CoVe", 216, C["violet"]),
    ]
    px = 34
    for plabel, pw, pcol in pills:
        s += rect(px, bar_y + 32, pw, 30, pcol, pcol, rx=7, sw=0)
        s += text_lines(px + pw / 2, bar_y + 52, [plabel], 12.6, "700", "#ffffff", anchor="middle")
        px += pw + 11

    s += "</svg>\n"
    save_svg("11-prompt-anatomie-alammar.drawio.svg", s)


def build_grounding_architekturen() -> None:
    """Diagramm: 4 Grounding-Architekturen mit groesserem, klar lesbarem Text."""
    w, h = 1140, 520
    s = svg_header(w, h, "Vier Grounding-Architekturen im Vergleich")
    s += text_lines(24, 34, ["Wissensanbindung (Grounding): Vier Architekturen im Vergleich"], 20, "700", C["ink"])
    s += text_lines(24, 57, ["Gemeinsames Ziel: Fakten liegen außerhalb der Modellgewichte. Wahl hängt von Datenmenge, Kosten und Struktur ab."], 13.2, "400", C["muted"])

    cards = [
        (
            "1 · Long-Context",
            "Dateien direkt im Prompt",
            C["slate"], C["slate_bg"], C["slate_bd"],
            ["Dokumente (< 100 S.)", "direkt in <quelle>", "128k–1M Kontext", "LLM antwortet"],
            "Kosten: 0 € DB, hohe Tokens",
            "Ideal: Ad-hoc / Datei-Upload",
            "Grenze: Lost in the Middle",
        ),
        (
            "2 · Markdown-Ordner",
            "index.md ohne Chunking",
            C["teal"], C["teal_bg"], C["teal_bd"],
            ["Ordner mit .md-Dateien", "index.md + Stichwort", "Ganzer Abschnitt geladen", "LLM mit <quelle>"],
            "Kosten: ~0 € (Git / Ordner)",
            "Ideal: Team- & KMU-Wikis",
            "VL 12: AGENTS.md + Agent",
        ),
        (
            "3 · Vektor-/Hybrid-RAG",
            "Chunks + Embeddings",
            C["petrol"], C["petrol_bg"], C["petrol_bd"],
            ["Text → fixe Chunks", "Embeddings + BM25", "Top-k + Reranker", "LLM mit Top-k Chunks"],
            "Kosten: Cloud-DB + Wartung",
            "Ideal: 100.000+ Dokumente",
            "Grenze: Zerschnittene Chunks",
        ),
        (
            "4 · Ontologie / Graph",
            "Entitäten & Relationen",
            C["amber"], C["amber_bg"], C["amber_bd"],
            ["Heterogene Quellen", "Entitäten + Relationen", "Multi-Hop-Graphsuche", "LLM mit Teilgraph"],
            "Kosten: Hoher Schema-Aufwand",
            "Ideal: Recht, Medizin, Kette",
            "Stärke: Quellen übergreifend",
        ),
    ]

    cw = 262
    gap = 14
    x0 = 24

    for idx, (title, sub, col, bg, bd, steps, c1, c2, c3) in enumerate(cards):
        x = x0 + idx * (cw + gap)
        s += rect(x, 76, cw, 408, "#ffffff", bd, rx=11, sw=1.8)
        s += rect(x, 76, cw, 58, bg, bd, rx=11, sw=1.8)
        s += text_lines(x + cw / 2, 101, [title], 15, "700", col, anchor="middle")
        s += text_lines(x + cw / 2, 122, [sub], 12.2, "400", C["muted"], anchor="middle")

        by = 148
        for si, st in enumerate(steps):
            bfill = bg if si == 3 else "#f8fafc"
            bstr = col if si == 3 else C["slate_bd"]
            fw = "700" if si == 3 else "600"
            s += rect(x + 14, by, cw - 28, 36, bfill, bstr, rx=7, sw=1.4)
            s += text_lines(x + cw / 2, by + 23, [st], 13.0, fw, col if si == 3 else C["ink"], anchor="middle")
            if si < 3:
                s += arrow(x + cw / 2, by + 36, x + cw / 2, by + 53, "slate", 1.7)
            by += 54

        s += rect(x + 10, 366, cw - 20, 108, "#f8fafc", C["slate_bd"], rx=8, sw=1.2)
        s += text_lines(x + 18, 390, [c1], 12.2, "700", col)
        s += text_lines(x + 18, 416, [c2], 12.2, "500", C["ink"])
        s += text_lines(x + 18, 442, [c3], 12.2, "400", C["muted"])

    s += text_lines(
        570,
        506,
        ["Wichtig bei allen 4 Ansätzen: Grounding senkt Halluzinationen stark, schließt Faithfulness-Fehler aber nie völlig aus."],
        12.8,
        "700",
        C["red"],
        anchor="middle",
    )
    s += "</svg>\n"
    save_svg("11-grounding-architekturen.drawio.svg", s)


def build_ontologie_knowledge_graph() -> None:
    """NEU: Zeigt, wie eine Ontologie verschiedenste heterogene Datenquellen verknuepft."""
    w, h = 1080, 470
    s = svg_header(w, h, "Ontologie und Knowledge Graph verknüpfen heterogene Datenquellen")
    s += text_lines(26, 33, ["Ontologie & Knowledge Graph: Verschiedenste Datenquellen fachlich verknüpfen"], 19.5, "700", C["ink"])
    s += text_lines(26, 55, ["Eine Ontologie definiert feste Begriffe (Klassen), Relationen und Regeln und schlägt Brücken zwischen getrennten Datensilos."], 12.8, "400", C["muted"])

    # Left column: 4 heterogeneous sources
    sources = [
        ("PDF · Gesetze", "EU AI Act & DSGVO", C["petrol"], C["petrol_bg"]),
        ("SQL · Datenbank", "Kunden- & Kreditdaten", C["teal"], C["teal_bg"]),
        ("Markdown · Wiki", "Modell-Dokumentation", C["amber"], C["amber_bg"]),
        ("Berichte · Logs", "Audit- & Fehlerprotokolle", C["violet"], C["violet_bg"]),
    ]
    sy = 84
    for title, sub, col, bg in sources:
        s += rect(26, sy, 212, 74, bg, col, rx=10, sw=1.7)
        s += text_lines(132, sy + 32, [title], 14, "700", col, anchor="middle")
        s += text_lines(132, sy + 54, [sub], 12.2, "400", C["ink"], anchor="middle")
        s += arrow(238, sy + 37, 294, sy + 37, "slate", 2.0)
        sy += 88

    # Center: Ontology + Knowledge Graph Container
    s += rect(296, 80, 500, 344, "#fafcfe", C["petrol_bd"], rx=12, sw=1.8, dash="6,3")
    s += rect(312, 92, 468, 30, C["petrol_bg"], C["petrol"], rx=7, sw=1.3)
    s += text_lines(546, 112, ["Gemeinsame Ontologie (Klassen, Relationen & Regeln)"], 13.5, "700", C["petrol"], anchor="middle")

    # Graph Nodes (clean non-overlapping layout)
    # Top-left node: Kreditmodell (SQL + Wiki)
    s += rect(322, 150, 178, 56, C["amber_bg"], C["amber"], rx=28, sw=1.8)
    s += text_lines(411, 174, ["Kreditmodell v2"], 13.5, "700", C["amber"], anchor="middle")
    s += text_lines(411, 193, ["(Klasse: KI-System)"], 11.5, "400", C["ink"], anchor="middle")

    # Top-right node: EU AI Act Anhang III (PDF)
    s += rect(590, 150, 186, 56, C["petrol_bg"], C["petrol"], rx=28, sw=1.8)
    s += text_lines(683, 174, ["Hochrisiko-KI"], 13.5, "700", C["petrol"], anchor="middle")
    s += text_lines(683, 193, ["(Anhang III Nr. 5b)"], 11.5, "400", C["ink"], anchor="middle")

    # Edge: Kreditmodell -[unterliegt]-> Hochrisiko-KI
    s += arrow(500, 178, 588, 178, "petrol", 2.0)
    s += text_lines(544, 169, ["unterliegt"], 11.8, "700", C["petrol"], anchor="middle")

    # Bottom-left node: Alter / Proxy-Merkmal (SQL + Audit)
    s += rect(322, 316, 178, 56, C["teal_bg"], C["teal"], rx=28, sw=1.8)
    s += text_lines(411, 340, ["Proxy-Bias-Risiko"], 13.5, "700", C["teal"], anchor="middle")
    s += text_lines(411, 359, ["(SQL + Audit-Log)"], 11.5, "400", C["ink"], anchor="middle")

    # Bottom-right node: Art. 4a VO 2026/1744 (PDF)
    s += rect(590, 316, 186, 56, C["violet_bg"], C["violet"], rx=28, sw=1.8)
    s += text_lines(683, 340, ["Art. 4a EU AI Act"], 13.5, "700", C["violet"], anchor="middle")
    s += text_lines(683, 359, ["(Bias-Prüfung erlaubt)"], 11.5, "400", C["ink"], anchor="middle")

    # Vertical edges
    s += arrow(411, 206, 411, 314, "teal", 2.0)
    s += text_lines(420, 265, ["zeigt im Audit"], 11.8, "700", C["teal"])

    s += arrow(683, 206, 683, 314, "violet", 2.0)
    s += text_lines(692, 265, ["verlangt"], 11.8, "700", C["violet"])

    # Horizontal bottom edge
    s += arrow(500, 344, 588, 344, "amber", 2.0)
    s += text_lines(544, 334, ["prüfbar nach"], 11.8, "700", C["amber"], anchor="middle")

    # Bottom caption inside graph box
    s += text_lines(546, 405, ["Multi-Hop-Antwort über 4 verschiedene Quellen hinweg!"], 12.5, "700", C["petrol"], anchor="middle")

    # Right column: LLM Grounded Output
    s += arrow(796, 252, 836, 252, "teal", 2.4)
    s += rect(838, 128, 216, 248, C["teal_bg"], C["teal"], rx=11, sw=1.9)
    s += text_lines(946, 158, ["Multi-Hop-Abfrage"], 14.5, "700", C["teal"], anchor="middle")
    s += text_lines(946, 184, ["„Welche unserer Modelle", "zeigen Bias-Signale und", "welche Rechtsgrundlage", "erlaubt ihre Prüfung?“"], 12.2, "600", C["ink"], anchor="middle", lh=18)
    s += rect(852, 266, 188, 94, "#ffffff", C["teal_bd"], rx=8, sw=1.3)
    s += text_lines(862, 288, ["✓ Verknüpft SQL, Wiki,", "  Audit & PDF sauber", "✓ Konsistente Begriffe", "✗ Hoher Pflegeaufwand"], 12.0, "500", C["ink"], lh=18.5)

    s += "</svg>\n"
    save_svg("11-ontologie-knowledge-graph.drawio.svg", s)


def build_latent_diffusion_pipeline() -> None:
    """Diagramm: Latent Diffusion mit deutlich groesserer, hoersaaltauglicher Schrift."""
    w, h = 1040, 475
    s = svg_header(w, h, "Latent-Diffusion-Gesamtarchitektur: CLIP, Latent-Raum und VAE")
    s += text_lines(20, 34, ["Latent Diffusion (Rombach et al. 2022): Drei Netze arbeiten zusammen"], 21, "700", C["ink"])
    s += text_lines(20, 57, ["Eingefroren: CLIP (Text) & VAE (48× Kompression). Nur der Entrauscher läuft in der Schleife."], 14.2, "400", C["muted"])

    # TOP PATH: Text Conditioning
    s += rect(20, 80, 208, 92, C["amber_bg"], C["amber"], rx=10, sw=1.9)
    s += text_lines(124, 108, ["① Text-Prompt"], 16, "700", C["amber"], anchor="middle")
    s += text_lines(124, 134, ["„Bibliothek im", "Lampenlicht“"], 14.2, "500", C["ink"], anchor="middle", lh=20)

    s += arrow(228, 126, 266, 126, "amber", 2.4)

    s += rect(268, 80, 276, 92, C["amber_bg"], C["amber"], rx=10, sw=2.0)
    s += text_lines(406, 108, ["② CLIP / T5 (fest)"], 16, "700", C["amber"], anchor="middle")
    s += text_lines(406, 134, ["Text → Bedeutungs-", "vektoren (77 × 768)"], 14.2, "500", C["ink"], anchor="middle", lh=20)

    # Cross-Attention down
    s += path_arrow("M 544 126 L 584 126 L 584 212", "amber", 2.4)
    s += rect(552, 148, 174, 48, "#ffffff", C["amber"], rx=7, sw=1.5)
    s += text_lines(639, 169, ["Cross-Attention"], 14.0, "700", C["amber"], anchor="middle")
    s += text_lines(639, 188, ["steuert + CFG"], 13.0, "500", C["muted"], anchor="middle")

    # Efficiency box (top right)
    s += rect(742, 80, 278, 92, C["petrol_bg"], C["petrol"], rx=10, sw=1.7, dash="5,3")
    s += text_lines(881, 107, ["48× Latent-Trick"], 15.8, "700", C["petrol"], anchor="middle")
    s += text_lines(881, 133, ["Pixel:  786.432 Werte", "Latent:  16.384 Werte"], 14.2, "600", C["ink"], anchor="middle", lh=21)

    # BOTTOM PATH: Latent Space & Image
    s += rect(248, 206, 468, 178, "#f8fafc", C["petrol_bd"], rx=12, sw=1.8, dash="6,4")
    s += text_lines(264, 229, ["KOMPRIMIERTER LATENT-RAUM (64 × 64 × 4)"], 14.0, "700", C["petrol"])

    s += rect(20, 244, 198, 122, C["slate_bg"], C["slate_bd"], rx=10, sw=1.8)
    s += text_lines(119, 273, ["③ Schnee z_T"], 15.8, "700", C["slate"], anchor="middle")
    s += text_lines(119, 300, ["Gauß-Rauschen", "N(0, I) direkt in", "64 × 64 × 4"], 14.0, "500", C["ink"], anchor="middle", lh=20)

    s += arrow(218, 305, 260, 305, "petrol", 2.4)

    s += rect(262, 246, 224, 120, C["petrol_bg"], C["petrol"], rx=10, sw=2.0)
    s += text_lines(374, 275, ["④ Entrauscher"], 15.8, "700", C["petrol"], anchor="middle")
    s += text_lines(374, 302, ["U-Net / DiT schätzt", "Rauschen ε̂(z_t,t,c)", "(einziges Loop-Netz)"], 13.8, "500", C["ink"], anchor="middle", lh=20)

    s += arrow(486, 305, 514, 305, "petrol", 2.4)

    s += rect(516, 246, 184, 120, C["teal_bg"], C["teal"], rx=10, sw=1.9)
    s += text_lines(608, 275, ["⑤ Scheduler"], 15.8, "700", C["teal"], anchor="middle")
    s += text_lines(608, 302, ["Zieht Rauschen ab:", "z_T → … → z₀", "(20–50 Schritte)"], 13.8, "500", C["ink"], anchor="middle", lh=20)

    # Loop back
    s += path_arrow("M 608 366 L 608 402 L 374 402 L 374 368", "teal", 2.4, dash="5,3")
    s += rect(418, 389, 150, 26, "#ffffff", C["teal"], rx=6, sw=1.4)
    s += text_lines(493, 407, ["20–50 × (t: T→0)"], 13.4, "700", C["teal"], anchor="middle")

    s += arrow(700, 305, 738, 305, "teal", 2.4)

    s += rect(740, 244, 140, 122, C["violet_bg"], C["violet"], rx=10, sw=2.0)
    s += text_lines(810, 273, ["⑥ VAE-Dec."], 15.5, "700", C["violet"], anchor="middle")
    s += text_lines(810, 300, ["Eingefroren:", "Entpackt 8×", "64² → 512²"], 13.8, "500", C["ink"], anchor="middle", lh=20)

    s += arrow(880, 305, 902, 305, "violet", 2.4)

    s += rect(904, 244, 116, 122, C["teal_bg"], C["teal"], rx=10, sw=2.0)
    s += text_lines(962, 275, ["⑦ Bild"], 16.0, "700", C["teal"], anchor="middle")
    s += text_lines(962, 302, ["512² /", "1024²", "RGB-Pixel"], 13.8, "500", C["ink"], anchor="middle", lh=20)

    s += rect(20, 426, 1000, 38, "#f8fafc", C["slate_bd"], rx=8, sw=1.3)
    s += text_lines(520, 450, ["Training: VAE-Encoder packt Fotos zu z₀. Inferenz: VAE-Decoder entpackt z₀ am Schluß zum Bild."], 13.8, "600", C["slate"], anchor="middle")

    s += "</svg>\n"
    save_svg("11-latent-diffusion-pipeline.drawio.svg", s)


def build_diffusion_training_inferenz() -> None:
    """Diagramm: Diffusion Training vs. Inferenz mit deutlich groesserer Schrift."""
    w, h = 1060, 525
    s = svg_header(w, h, "Diffusion Schritt für Schritt: Training vs. Inferenz")
    s += text_lines(20, 33, ["Diffusion: Rauschen erkennen (Training) & rückwärts abziehen (Inferenz)"], 20.5, "700", C["ink"])
    s += text_lines(20, 56, ["Training braucht nur 1 direkten Rausch-Schritt; Inferenz entrauscht in 20–50 kleinen Schritten."], 14.0, "400", C["muted"])

    # ROW 1: TRAINING
    s += rect(18, 72, 1024, 208, C["petrol_bg"], C["petrol_bd"], rx=12, sw=1.8)
    s += rect(30, 82, 342, 30, C["petrol"], C["petrol"], rx=6, sw=0)
    s += text_lines(42, 102, ["PHASE 1 · TRAINING (1-Schritt-Formel)"], 14.2, "700", "#ffffff")
    s += text_lines(388, 102, ["Keine 50er-Schleife nötig!"], 14.0, "700", C["petrol"])

    t_boxes = [
        (30, 124, 178, 142, "#ffffff", C["petrol"], "1 · Latent z₀", ["Foto x₀ durch", "VAE-Encoder →", "z₀ (64×64×4)"]),
        (228, 124, 196, 142, "#ffffff", C["amber"], "2 · Verrauschen", ["Ziehe t & ε ~ N(0,I).", "Direkt in 1 Schritt:", "z_t = √ᾱ·z₀+√(1-ᾱ)·ε"]),
        (444, 124, 192, 142, C["amber_bg"], C["amber"], "3 · Netz schätzt ε̂", ["U-Net/DiT erhält", "(z_t, t, CLIP(c)).", "15 % Text leer (CFG)"]),
        (656, 124, 184, 142, C["amber_bg"], C["amber"], "4 · MSE-Verlust", ["Vergleiche echtes", "vs. geratenes ε̂:", "L = || ε − ε̂ ||²"]),
        (860, 124, 170, 142, C["teal_bg"], C["teal"], "5 · Backprop", ["AdamW paßt θ an", "(VL 07). VAE &", "CLIP bleiben fest!"]),
    ]
    for i, (bx, by, bw, bh, fill, strk, head, lines) in enumerate(t_boxes):
        s += rect(bx, by, bw, bh, fill, strk, rx=9, sw=1.8)
        s += text_lines(bx + bw / 2, by + 29, [head], 15.0, "700", strk, anchor="middle")
        s += text_lines(bx + 10, by + 58, lines, 13.8, "500", C["ink"], lh=22.5)
        if i < len(t_boxes) - 1:
            nx = t_boxes[i + 1][0]
            s += arrow(bx + bw + 1, by + bh / 2, nx - 1, by + bh / 2, "petrol", 2.3)

    # ROW 2: INFERENZ
    s += rect(18, 294, 1024, 218, C["teal_bg"], C["teal_bd"], rx=12, sw=1.8)
    s += rect(30, 304, 386, 30, C["teal"], C["teal"], rx=6, sw=0)
    s += text_lines(42, 324, ["PHASE 2 · INFERENZ (20–50 Rückwärts-Schritte)"], 14.2, "700", "#ffffff")
    s += text_lines(432, 324, ["Alle Gewichte fest: aus Schnee zum Bild"], 14.0, "700", C["teal"])

    i_boxes = [
        (30, 346, 182, 132, "#ffffff", C["slate"], "1 · Start z_T", ["Reiner „Schnee“", "z_T ~ N(0, I) +", "Prompt via CLIP"]),
        (234, 346, 206, 132, C["amber_bg"], C["amber"], "2 · Netz schätzt ε̂", ["U-Net/DiT schätzt", "Rauschanteil +", "Guidance w (CFG)"]),
        (462, 346, 202, 132, "#ffffff", C["teal"], "3 · Scheduler", ["Zieht kleinen Teil", "ab: z_t → z_{t−1}", "(Form → Detail)"]),
        (686, 346, 168, 132, "#ffffff", C["petrol"], "4 · VAE-Dec.", ["Entpackt z₀", "(64²×4) 8× zu", "scharfen Pixeln"]),
        (876, 346, 154, 132, C["petrol_bg"], C["petrol"], "5 · Bild", ["Scharfes RGB", "(512² / 1024²)", "zum Prompt"]),
    ]
    for i, (bx, by, bw, bh, fill, strk, head, lines) in enumerate(i_boxes):
        s += rect(bx, by, bw, bh, fill, strk, rx=9, sw=1.8)
        s += text_lines(bx + bw / 2, by + 29, [head], 15.0, "700", strk, anchor="middle")
        s += text_lines(bx + 10, by + 57, lines, 13.8, "500", C["ink"], lh=22.0)
        if i < len(i_boxes) - 1:
            nx = i_boxes[i + 1][0]
            s += arrow(bx + bw + 1, by + bh / 2, nx - 1, by + bh / 2, "teal", 2.3)

    # Loop back arrow
    s += path_arrow("M 563 478 L 563 500 L 337 500 L 337 480", "amber", 2.4, dash="5,3")
    s += rect(374, 486, 156, 24, C["amber_bg"], C["amber"], rx=6, sw=1.3)
    s += text_lines(452, 503, ["20–50 × wiederholen"], 13.0, "700", C["amber"], anchor="middle")

    s += "</svg>\n"
    save_svg("11-diffusion-training-inferenz.drawio.svg", s)


def build_unet_vs_dit() -> None:
    """Diagramm: Raschka-Stil technischer Schaltplan-Vergleich U-Net vs. DiT + Flow Matching."""
    w, h = 1160, 560
    s = svg_header(w, h, "Technischer Schaltplan-Vergleich: U-Net vs. Diffusion Transformer (DiT)")
    s += text_lines(28, 32, ["Blick in den Entrauscher: U-Net (SD 1.5 / XL) vs. Diffusion Transformer / DiT (SD3 / Flux)"], 17.8, "700", C["ink"])
    s += text_lines(28, 53, ["Signalfluß strikt von unten nach oben: Wechsel von CNN-Faltungen (VL 08) zu Patch-Transformern (VL 08 & VL 10) + Flow Matching."], 12.2, "400", C["muted"])

    # LEFT PANEL: U-NET
    s += rect(24, 72, 542, 468, "#fafdff", C["petrol_bd"], rx=12, sw=1.6)
    s += rect(40, 84, 510, 32, C["petrol_bg"], C["petrol"], rx=8, sw=1.4)
    s += text_lines(295, 105, ["U-Net (Stable Diffusion 1.5 / XL · CNN + Skip-Connections)"], 13.0, "700", C["petrol"], anchor="middle")

    s += rect(116, 128, 318, 34, C["teal_bg"], C["teal"], rx=8, sw=1.6)
    s += text_lines(275, 150, ["Ausgabe: Geschätztes Rauschen ε̂ (64×64×4)"], 11.4, "700", C["teal"], anchor="middle")

    s += rect(144, 182, 262, 50, C["petrol_bg"], C["petrol"], rx=8, sw=1.5)
    s += text_lines(275, 202, ["Decoder · Upsampling (Conv2D)"], 12.2, "700", C["petrol"], anchor="middle")
    s += text_lines(275, 220, ["16×16 → 32×32 → 64×64 + Cross-Attn"], 10.8, "400", C["ink"], anchor="middle")
    s += arrow(275, 182, 275, 164, "teal", 2.0)

    s += rect(144, 254, 262, 56, C["amber_bg"], C["amber"], rx=8, sw=1.8)
    s += text_lines(275, 276, ["Bottleneck (8×8 · globale Struktur)"], 12.2, "700", C["amber"], anchor="middle")
    s += text_lines(275, 295, ["Self-Attention + Cross-Attention auf Text"], 10.8, "400", C["ink"], anchor="middle")
    s += arrow(275, 254, 275, 234, "petrol", 2.0)

    s += rect(144, 332, 262, 50, C["petrol_bg"], C["petrol"], rx=8, sw=1.5)
    s += text_lines(275, 352, ["Encoder · Downsampling (Conv2D)"], 12.2, "700", C["petrol"], anchor="middle")
    s += text_lines(275, 370, ["64×64 → 32×32 → 16×16 (Faltung VL 08)"], 10.8, "400", C["ink"], anchor="middle")
    s += arrow(275, 332, 275, 312, "petrol", 2.0)

    s += rect(144, 404, 262, 38, C["slate_bg"], C["slate"], rx=8, sw=1.4)
    s += text_lines(275, 428, ["Eingabe: Verrauschtes Latent z_t (64×64×4)"], 11.4, "600", C["ink"], anchor="middle")
    s += arrow(275, 404, 275, 384, "slate", 2.0)

    s += rect(36, 256, 86, 54, "#ffffff", C["amber"], rx=7, sw=1.4)
    s += text_lines(79, 277, ["CLIP(c)"], 11.5, "700", C["amber"], anchor="middle")
    s += text_lines(79, 295, ["+ Zeit t"], 11.0, "500", C["ink"], anchor="middle")
    s += arrow(122, 283, 142, 283, "amber", 1.9)

    s += path_arrow("M 406 357 L 444 357 L 444 207 L 408 207", "teal", 2.1, dash="5,3")
    s += rect(452, 254, 102, 58, "#ffffff", C["teal"], rx=7, sw=1.4)
    s += text_lines(503, 274, ["Skip-Verbindung"], 11.0, "700", C["teal"], anchor="middle")
    s += text_lines(503, 292, ["rettet feine", "Kanten (VL 08)"], 10.4, "400", C["muted"], anchor="middle", lh=14)

    s += rect(40, 458, 510, 68, "#f8fafc", C["slate_bd"], rx=8, sw=1.1)
    s += text_lines(
        52, 478,
        [
            "• Stark bei lokalen Bildmustern (Faltungen), skaliert aber schlechter auf riesige Modelle.",
            "• Klassische DDPM-Pfade verlaufen gekrümmt (oft 30–50 Schritte nötig).",
            "• Beispiele: Stable Diffusion 1.5 (~860 Mio. Param.), SDXL (~2,6 Mrd. Param.).",
        ],
        11.0, "400", C["ink"], lh=18.0,
    )

    # RIGHT PANEL: DiT + FLOW MATCHING
    s += rect(594, 72, 542, 468, "#fafdfb", C["teal_bd"], rx=12, sw=1.6)
    s += rect(610, 84, 510, 32, C["teal_bg"], C["teal"], rx=8, sw=1.4)
    s += text_lines(865, 105, ["Diffusion Transformer · DiT + Flow Matching (SD3 / Flux, ab 2024)"], 12.6, "700", C["teal"], anchor="middle")

    s += rect(690, 128, 338, 34, C["teal_bg"], C["teal"], rx=8, sw=1.6)
    s += text_lines(859, 150, ["Ausgabe: Geschwindigkeitsfeld v̂ (Flow Matching)"], 11.4, "700", C["teal"], anchor="middle")

    s += rect(722, 180, 274, 36, "#ffffff", C["teal"], rx=8, sw=1.4)
    s += text_lines(859, 203, ["Linear + Unpatchify → 64×64×4 Latent"], 11.4, "600", C["ink"], anchor="middle")
    s += arrow(859, 180, 859, 164, "teal", 2.0)

    s += rect(714, 234, 290, 106, C["teal_bg"], C["teal"], rx=10, sw=1.8)
    s += rect(1012, 262, 110, 46, C["amber_bg"], C["amber"], rx=8, sw=1.4)
    s += text_lines(1067, 282, ["N × gestapelt"], 11.5, "700", C["amber"], anchor="middle")
    s += text_lines(1067, 298, ["(28–57 Blöcke)"], 10.5, "500", C["ink"], anchor="middle")
    s += line_dash(1004, 285, 1012, 285, C["amber"])

    s += text_lines(859, 255, ["DiT-Transformer-Block (VL 10)"], 12.5, "700", C["teal"], anchor="middle")
    s += rect(730, 265, 258, 28, "#ffffff", C["teal_bd"], rx=6, sw=1.2)
    s += text_lines(859, 284, ["Multi-Head Self-/Joint-Attention (Bild+Text)"], 10.8, "600", C["ink"], anchor="middle")
    s += rect(730, 300, 258, 28, "#ffffff", C["teal_bd"], rx=6, sw=1.2)
    s += text_lines(859, 319, ["SwiGLU / MLP + Residual + adaLN-Zero (t)"], 10.8, "600", C["ink"], anchor="middle")
    s += arrow(859, 234, 859, 218, "teal", 2.0)

    s += rect(722, 356, 274, 36, C["petrol_bg"], C["petrol"], rx=8, sw=1.5)
    s += text_lines(859, 379, ["Patchify (2×2 wie ViT, VL 08) + RoPE"], 11.2, "600", C["petrol"], anchor="middle")
    s += arrow(859, 356, 859, 342, "teal", 2.0)

    s += rect(722, 408, 274, 34, C["slate_bg"], C["slate"], rx=8, sw=1.4)
    s += text_lines(859, 430, ["Eingabe: Verrauschtes Latent z_t (64×64×4)"], 11.4, "600", C["ink"], anchor="middle")
    s += arrow(859, 408, 859, 394, "slate", 2.0)

    s += rect(606, 256, 94, 60, "#ffffff", C["amber"], rx=7, sw=1.4)
    s += text_lines(653, 277, ["CLIP + T5"], 11.5, "700", C["amber"], anchor="middle")
    s += text_lines(653, 294, ["Text-Tokens"], 10.5, "500", C["ink"], anchor="middle")
    s += text_lines(653, 309, ["+ Zeit t"], 10.5, "500", C["muted"], anchor="middle")
    s += arrow(700, 287, 712, 287, "amber", 1.9)

    s += rect(610, 458, 510, 68, "#f8fafc", C["slate_bd"], rx=8, sw=1.1)
    s += text_lines(
        622, 478,
        [
            "• Vereint VL 08 (ViT-Patches) & VL 10 (Transformer + RoPE): skaliert wie ein LLM!",
            "• Flow Matching lernt gerade Pfade z₀ ↔ ε → scharfe Bilder in oft 4–20 Schritten.",
            "• Gemeinsame Bild-Text-Attention liefert deutlich bessere Text- & Detailtreue (Flux, SD3).",
        ],
        11.0, "400", C["ink"], lh=18.0,
    )

    s += "</svg>\n"
    save_svg("11-unet-vs-dit-schaltplan.drawio.svg", s)


def main() -> None:
    print("[VL11 Diagrams] Generating 8 enlarged/new SVGs ...")
    build_gan_prinzip()
    build_risiko_landkarte()
    build_prompt_anatomie_alammar()
    build_grounding_architekturen()
    build_ontologie_knowledge_graph()
    build_latent_diffusion_pipeline()
    build_diffusion_training_inferenz()
    build_unet_vs_dit()
    print("[VL11 Diagrams] Done.")


if __name__ == "__main__":
    main()
