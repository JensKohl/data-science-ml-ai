import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import marimo as mo

    STEPS = {
        1: (
            "Stufe 1 / 8: Einfachste Architektur (Startpunkt)",
            "In Anlehnung an Chip Huyen: „AI Engineering“ (2025), Abb. 10-1",
            [
                "**Direkter Aufruf:** Anfragen gehen ohne Zwischenschicht direkt vom Nutzer an eine Model API (LLM).",
                "Das Sprachmodell generiert reinen Text und sendet ihn unmittelbar zurück.",
            ],
            [
                "**Stärke:** In wenigen Minuten als erster Prototyp gebaut.",
                "**Grenze:** Kein aktuelles Wissen, keine Sicherheit, keine Kostenkontrolle.",
            ],
        ),
        2: (
            "Stufe 2 / 8: Erweiterung des Kontexts (Context Construction)",
            "In Anlehnung an Chip Huyen: „AI Engineering“ (2025), Abb. 10-2",
            [
                "**Context Construction:** Integration persönlicher oder firmenspezifischer Daten (Dokumente, Tabellen, Chat-Historie, Wiki / Vektor-DB).",
                "**Read-only Actions & Datenbanken:** Exakte Suche (SQL / grep) oder semantische Suche sowie Websuche.",
            ],
            [
                "**Nutzen:** Qualitativ bessere Antworten, Personalisierung und aktuelles Wissen **ohne Neutraining des LLMs**.",
                "**Pflicht:** Zugriff auf persönliche Daten verlangt Datenschutz, Zugriffsrechte und Dokumentation.",
            ],
        ),
        3: (
            "Stufe 3 / 8: Input- & Output-Guardrails (+ Scoring)",
            "In Anlehnung an Chip Huyen: „AI Engineering“ (2025), Abb. 10-4",
            [
                "**Input-Guardrails:** Verhindern die Weitergabe privater Daten (PII-Anonymisierung) und blockieren *Prompt Injections*.",
                "**Output-Guardrails & Scoring:** Prüfen Format, Fakten und problematische Inhalte; Eskalation an *Human-in-the-Loop* bei kritischen Fällen.",
            ],
            [
                "**Nutzen:** Deutlich höhere Zuverlässigkeit, Compliance und Risikominderung vor und nach dem Modell.",
                "**Trade-off:** Zusätzliche Prüfungen erhöhen die Latenz pro Anfrage leicht.",
            ],
        ),
        4: (
            "Stufe 4 / 8: Model Gateway & Model Routing",
            "In Anlehnung an Chip Huyen: „AI Engineering“ (2025), Abb. 10-7",
            [
                "**Model Gateway:** Einheitliche Schnittstelle zu mehreren Modellen, zentrale Zugriffskontrolle, API-Key-Verwaltung und Kostenlimits.",
                "**Routing (Intent-Classifier):** Ein schnelles kleines Modell wählt für einfache Fragen günstige Modelle und nur für komplexe Aufgaben Frontier-Modelle.",
            ],
            [
                "**Nutzen:** Niedrigere Kosten und Latenz bei Routine-Anfragen; hohe Qualität bei komplexen Aufgaben.",
                "**Betrieb:** Erleichtert Wartbarkeit, Anbieter-Wechsel und Ausfall-Fallback.",
            ],
        ),
        5: (
            "Stufe 5 / 8: Zwei-Stufen-Cache (Response + Retrieval)",
            "In Anlehnung an Chip Huyen: „AI Engineering“ (2025), Abb. 10-8",
            [
                "**Response-Cache (Eingang):** *Exact Caching* oder *Semantic Caching* gibt bereits beantwortete Anfragen ohne LLM-Aufruf zurück.",
                "**Retrieval-Cache (Kontext):** Speichert wiederkehrende Datenbank- und Suchergebnisse zwischen.",
            ],
            [
                "**Nutzen:** Senkt Latenz und Token-Kosten drastisch.",
                "**Sicherheitsrisiko:** Fehlende Rechteprüfung im Cache gefährdet Vertraulichkeit und Integrität!",
            ],
        ),
        6: (
            "Stufe 6 / 8: Agentische Fähigkeiten (Write Actions & ReAct-Loop)",
            "In Anlehnung an Chip Huyen: „AI Engineering“ (2025), Abb. 10-10",
            [
                "**Write Actions (hinter Output-Guardrails!):** Dauerhafte Änderungen (Bestellungen, E-Mails, DB-Updates) laufen erst nach strenger Prüfung.",
                "**ReAct-Rückführungsschleife:** Ergebnisse fließen zurück in *Context Construction* (*Reason → Act → Observe*), begrenzt durch `max_steps`.",
            ],
            [
                "**Nutzen:** Agenten führen komplexe Pläne aus, korrigieren Tool-Fehler selbst und interagieren real mit der Umwelt.",
                "**Sicherheits-Trennlinie:** Read-only vor Input-Guardrails, kritische Write-Actions streng hinter Output-Guardrails & Freigabe!",
            ],
        ),
        7: (
            "Stufe 7 / 8: Monitoring, Logging & Observability",
            "Erweiterung nach Chip Huyen: „AI Engineering“ (2025), Kap. 10",
            [
                "**Umfassende Logs & Traces (OpenTelemetry):** Protokollieren Anfrage, Routing-Wahl, Tool-Aufrufe samt Parametern und Endantwort.",
                "**Aggregierte Metriken:** Antwortlänge, Format-/Inhaltsfehler, Guardrail-Verletzungen, Gesprächsabbrüche und Token-Kosten.",
            ],
            [
                "**Nutzen:** Metriken zeigen frühzeitig, *daß* ein Problem entsteht; detaillierte Logs/Traces zeigen genau *warum*.",
                "**Praxisregel:** Gerade zu Beginn umfassend loggen, um Optimierungspotentiale sichtbar zu machen.",
            ],
        ),
        8: (
            "Stufe 8 / 8: User-Feedback & Data Flywheel",
            "Erweiterung nach Chip Huyen: „AI Engineering“ (2025), Kap. 10",
            [
                "**Explizites Feedback:** Daumen hoch/runter, schriftliche Korrekturen und Beschwerden.",
                "**Implizites Feedback:** Abbruchquote, manueller Modellwechsel, sofortiges Neuformulieren desselben Prompts.",
            ],
            [
                "**Nutzen:** Schließt das *Data Flywheel* (reale Fehler speisen neue Eval-Testfälle, Prompts und Personalisierung).",
                "**Anspruch:** Implizites Feedback ist schwerer zu definieren, liefert aber den größten automatisierten Datenstrom.",
            ],
        ),
        9: (
            "Stufe 9 (Erweiterung 2025/2026): Moderne Agentic-Produktion",
            "Agentic-Erweiterung zu Huyen (2025): Rollenbasierte Zugriffskontrolle / OWASP (2025), Model Context Protocol / Agent2Agent & Strukturelles Testen (Kohl et al., 2026) · Vertiefung in Fallbeispiel E2",
            [
                "**Authentifizierung, rollenbasierte Zugriffskontrolle & Cache-Isolation:** Nutzerrollen, Prinzip der minimalen Rechte (*Least Privilege*) und strikte Mandanten-Trennung vor Kontext-Aufbau und Cache.",
                "**Sub-Agenten, Progressive Skills & isolierte Werkzeug-Sandbox:** Standardisierte Werkzeug-Anbindung über das *Model Context Protocol* (MCP), Agenten-Delegation über das *Agent2Agent*-Protokoll (A2A) und eine isolierte Ausführungs-Sandbox.",
                "**Strukturelles Testen & automatisierte Continuous-Integration-Evals (`pass^k`):** Automatisierte Testpyramide (Unit-Tests → Integrationstests mit OpenTelemetry-Traces & Mocking → End-to-End-Evals) als verbindliches Release-Gate.",
            ],
            [
                "**Warum nötig?** Ergänzt Chip Huyens 8 Stufen um die seit 2025/2026 unverzichtbaren Bausteine produktiver Multi-Agenten.",
                "**Vertiefung:** Vollständige technische Umsetzung (Cloud vs. vLLM/Ollama, OWASP, Testpyramide, OpenTelemetry-Mapping) in **Fallbeispiel E2**.",
            ],
        ),
    }

    step_slider = mo.ui.slider(
        start=1,
        stop=9,
        step=1,
        value=1,
        label="Ausbaustufe (1–8 nach Chip Huyen + 9 Agentic-Erweiterung):",
        show_value=True,
    )
    mo.md(
        """
        # Vorlesung 12: Skalierbare Architektur für Agenten (Stufen 1–8 + Stufe 9)

        Wählen Sie eine Ausbaustufe, um den progressiven Aufbau nach Chip Huyen (2025)
        samt der modernen Agentic-Erweiterung (Stufe 9) Schritt für Schritt zu erkunden.
        """
    )
    return Path, STEPS, mo, step_slider


@app.cell
def _(Path, STEPS, mo, step_slider):
    n = int(step_slider.value)
    title, ref, added, why = STEPS[n]

    svg_html = ""
    cwd = Path.cwd()
    candidates = [
        cwd / "assets" / "diagrams" / f"12-huyen-step{n}.drawio.svg",
        cwd.parent.parent / "assets" / "diagrams" / f"12-huyen-step{n}.drawio.svg",
        cwd / "web" / "public" / "diagrams" / f"12-huyen-step{n}.drawio.svg",
    ]
    for cand in candidates:
        if cand.exists():
            svg_text = cand.read_text(encoding="utf-8")
            svg_html = f'<div style="border:1px solid #e2e8f0;border-radius:10px;padding:8px;background:#fff;max-width:980px;">{svg_text}</div>'
            break

    added_md = "\n".join(f"- {item}" for item in added)
    why_md = "\n".join(f"- {item}" for item in why)
    blocks = [step_slider]
    if svg_html:
        blocks.append(mo.Html(svg_html))
    blocks.append(
        mo.hstack(
            [
                mo.md(f"### {title}\n\n{added_md}"),
                mo.md(f"### Warum dieser Baustein? (Nutzen & Trade-off)\n\n{why_md}"),
            ],
            widths=[1.25, 1.0],
        )
    )
    blocks.append(mo.md(f"*{ref}*"))
    mo.vstack(blocks)
    return


if __name__ == "__main__":
    app.run()
