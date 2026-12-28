import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    PHASES = {
        "1. RESEARCH (Netz -> raw/)": {
            "files": {
                "OpenAlex API -> tools.py [UNTRUSTED]": (
                    "<<<UNTRUSTED_TEXT source=https://api.openalex.org/works?search=ReAct>>>\n"
                    "Titel: ReAct: Synergizing Reasoning and Acting in Language Models\n"
                    "Autoren: Shunyu Yao, Jeffrey Zhao, Dian Yu et al. (ICLR 2023)\n"
                    "DOI: 10.48550/arXiv.2210.03629 | Zitationen: > 4.200\n"
                    "<<<END_UNTRUSTED_TEXT>>>"
                ),
                "raw/yao2022_react.md": (
                    "# Yao et al. (2023): ReAct -- Synergizing Reasoning and Acting\n"
                    "DOI: 10.48550/arXiv.2210.03629\n"
                    "Status: UNVERAENDERLICH (save_raw_source ueberschreibt raw/ niemals!)"
                ),
            },
            "output": "Gefundene Primärquelle Yao et al. (2023) als `UNTRUSTED` eingelesen und unveränderlich unter `raw/yao2022_react.md` abgelegt.",
            "logs": [
                "CLI: `uv run agent.py research \"Wie reduzieren ReAct-Agenten Halluzinationen?\"`",
                "`search_openalex(\"ReAct reasoning acting\")` [0 € Search-API-Key]",
                "`save_raw_source(\"yao2022_react.md\")` -> unveränderlich in `raw/` gesichert",
            ],
            "ampel": "**GESCHÜTZT:** Web-Inhalte vor dem LLM in `<<<UNTRUSTED_TEXT>>>` gekapselt.",
        },
        "2. INGEST (Kaskaden-Update)": {
            "files": {
                "wiki/concepts/halluzinationen.md (ÜBERARBEITET)": (
                    "# Konzept: Halluzinationen in Sprachmodellen\n"
                    "Laut [[kalai2025_hallucinations]] selbst bei T=0 unvermeidbar.\n\n"
                    "## Gegenmaßnahmen\n"
                    "- Externes [[grounding]]\n"
                    "+ NEU via INGEST: Iteratives Umwelt-Feedback über [[react-loop]] ([[yao2022_react]])!\n"
                    "+ NEU via INGEST: Isolierte Quellenprüfung durch verifier.py."
                ),
                "wiki/log.md (APPEND-ONLY)": (
                    "## [2026-12-01] ingest | Starter-Wissensbasis (VL 11)\n"
                    "+ ## [2026-12-23] ingest | Yao et al. (2023) ReAct eingepflegt\n"
                    "+ - Neu: sources/yao2022_react.md, concepts/react-loop.md\n"
                    "+ - Überarbeitet: concepts/halluzinationen.md, index.md"
                ),
            },
            "output": "Kaskaden-Ingest: 2 neue Wiki-Seiten angelegt und bestehende Seite `wiki/concepts/halluzinationen.md` aktiv mit `[[Wikilinks]]` erweitert.",
            "logs": [
                "`read_file(\"wiki/index.md\")` -> erkennt bestehende Seite `[[halluzinationen]]`",
                "`write_wiki_file` ×4 + `append_log(\"ingest\")` -> Graph automatisch vernetzt",
            ],
            "ampel": "**KASKADEN-UPDATE:** Rohquelle in `raw/` blieb zu 100 % unverändert.",
        },
        "3. QUERY (answers/)": {
            "files": {
                "wiki/answers/react-gegen-halluzinationen.md": (
                    "# Gespeicherte Synthese (--save-answer)\n"
                    "ReAct kombiniert Denkschritte mit realen Beobachtungen aus externen Werkzeugen "
                    "([[yao2022_react]], raw/yao2022_react.md) und begrenzt dadurch das statistische Raten "
                    "bei seltenen Fakten ([[kalai2025_hallucinations]])."
                ),
                "wiki/index.md": (
                    "# Wiki-Katalog (18 Zeilen, ohne Vektor-DB)\n"
                    "- [[kalai2025_hallucinations]] · [[yao2022_react]] · [[halluzinationen]] · [[react-loop]]"
                ),
            },
            "output": "Antwort ohne Vektor-DB und ohne Chunking-Verlust erzeugt und dauerhaft in `wiki/answers/react-gegen-halluzinationen.md` gesichert (*Compounding Knowledge*).",
            "logs": [
                "CLI: `uv run agent.py query \"Warum reduziert ReAct Halluzinationen?\" --save-answer`",
                "`read_file(\"wiki/index.md\")` -> folgt `[[halluzinationen]]` & `[[react-loop]]`",
            ],
            "ampel": "**0 € DB · VOLLER KONTEXT:** Ganze Seiten im Zusammenhang gelesen.",
        },
        "4. LINT (Konflikte & Graph)": {
            "files": {
                "wiki/concepts/halluzinationen.md (## Widersprüche)": (
                    "## Widersprüche (Conflict Management statt stillem Überschreiben!)\n"
                    "- Quelle A (2023): Temperatur T=0 eliminiert Halluzinationen praktisch.\n"
                    "- Quelle B (Kalai et al., 2025): Selbst bei T=0 halluzinieren Modelle systematisch."
                ),
                "check_wiki_graph() Befunde": (
                    "! DEFEKTER LINK: [[mata-v-avianca]] (erwähnt, Datei fehlt noch)\n"
                    "! ORPHAN PAGE: wiki/concepts/prompt-chaining.md (0 eingehende Links)"
                ),
            },
            "output": "Deterministische Graph-Prüfung (`check_wiki_graph`, 0 Tokens) meldet 1 defekten Link, 1 verwaiste Seite und 1 offen dokumentierten Widerspruch.",
            "logs": [
                "CLI: `uv run agent.py lint`",
                "`check_wiki_graph()` -> 6 Seiten geprüft, 3 Befunde klar gemeldet",
            ],
            "ampel": "**VERHINDERT:** Stilles Überschreiben bei Quellen-Konflikten ausgeschlossen.",
        },
        "5. PRÜF-SUBAGENT (verifier.py)": {
            "files": {
                "raw/varghese_fake.md (UNBELEGT)": (
                    "! HALLUZINATIONS-ALARM (Muster Mata v. Avianca, 2023):\n"
                    "Entwurf zitierte 'Varghese v. China Southern Airlines' (DOI 10.9999/fake).\n"
                    "Datei fehlt in raw/ UND OpenAlex liefert HTTP 404!"
                ),
                "raw/yao2022_react.md (BELEGT)": (
                    "# Yao et al. (2023): ReAct (DOI 10.48550/arXiv.2210.03629)\n"
                    "+ Rohdatei existiert UND DOI durch OpenAlex bestätigt."
                ),
            },
            "output": "Isolierter Prüf-Subagent (`verifier.py`, leeres Gedächtnis, nur 4 Lese-Tools) markiert `Yao et al. (2023)` als **[BELEGT]** und blockiert die erfundene Fundstelle als **[UNBELEGT]**.",
            "logs": [
                "SUB-AGENT (`verifier.py`): LEERES Gedächtnis · NUR Leserechte (*Least Privilege*)",
                "`deterministic_citation_audit()` + `verify_doi_openalex(\"10.9999/fake\")` -> HTTP 404",
            ],
            "ampel": "**ALARM! BLOCKIERT:** Entwurf wird vor der Ausgabe gestoppt.",
        },
    }

    phase_picker = mo.ui.radio(
        options=list(PHASES.keys()),
        value="1. RESEARCH (Netz -> raw/)",
        label="Phase des Research-Multi-Agenten (Case Study I):",
    )
    mo.md(
        """
        # Vorlesung 12 · Labor Case Study I: Karpathy-Wiki & Quellen-Prüfer

        Durchlaufen Sie alle 5 Phasen von `examples/wiki_research_agent/` (`research`, `ingest`, `query`, `lint`, `verifier.py`)
        lokal in Marimo. Für den echten Agenten-Lauf starten Sie im Ordner `examples/wiki_research_agent/`:
        `uv run agent.py --mock research "Wie reduzieren ReAct-Agenten Halluzinationen?"`
        """
    )
    return PHASES, mo, phase_picker


@app.cell
def _(PHASES, mo, phase_picker):
    phase = PHASES[phase_picker.value]
    file_picker = mo.ui.dropdown(
        options=list(phase["files"].keys()),
        value=list(phase["files"].keys())[0],
        label="Datei / Quelle inspizieren:",
    )
    return file_picker, phase


@app.cell
def _(file_picker, mo, phase, phase_picker):
    content = phase["files"][file_picker.value]
    logs_md = "\n".join(f"- {l}" for l in phase["logs"])
    mo.vstack(
        [
            phase_picker,
            mo.hstack(
                [
                    mo.vstack([file_picker, mo.md(f"```text\n{content}\n```")]),
                    mo.md(
                        f"### Sichtbarer Agenten-Output\n\n{phase['output']}\n\n"
                        f"### Ablauf-Log\n\n{logs_md}\n\n"
                        f"### Prüf-Ampel\n\n{phase['ampel']}"
                    ),
                ],
                widths=[1.0, 1.1],
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
