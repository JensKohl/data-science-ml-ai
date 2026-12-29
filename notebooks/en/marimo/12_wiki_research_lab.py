import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    PHASES = {
        "1. RESEARCH (Web -> raw/)": {
            "files": {
                "OpenAlex API -> tools.py [UNTRUSTED]": (
                    "<<<UNTRUSTED_TEXT source=https://api.openalex.org/works?search=ReAct>>>\n"
                    "Title: ReAct: Synergizing Reasoning and Acting in Language Models\n"
                    "Authors: Shunyu Yao, Jeffrey Zhao, Dian Yu et al. (ICLR 2023)\n"
                    "DOI: 10.48550/arXiv.2210.03629 | Citations: > 4,200\n"
                    "<<<END_UNTRUSTED_TEXT>>>"
                ),
                "raw/yao2022_react.md": (
                    "# Yao et al. (2023): ReAct -- Synergizing Reasoning and Acting\n"
                    "DOI: 10.48550/arXiv.2210.03629\n"
                    "Status: IMMUTABLE (save_raw_source never overwrites raw/!)"
                ),
            },
            "output": "Primary source Yao et al. (2023) ingested as `UNTRUSTED` and stored immutably under `raw/yao2022_react.md`.",
            "logs": [
                'CLI: `uv run agent.py research "How do ReAct agents reduce hallucinations?"`',
                '`search_openalex("ReAct reasoning acting")` [€0 search API key]',
                '`save_raw_source("yao2022_react.md")` -> saved immutably in `raw/`',
            ],
            "ampel": "**PROTECTED:** Web content wrapped in `<<<UNTRUSTED_TEXT>>>` before reaching the LLM.",
        },
        "2. INGEST (Cascading Update)": {
            "files": {
                "wiki/concepts/halluzinationen.md (UPDATED)": (
                    "# Concept: Hallucinations in Language Models\n"
                    "Per [[kalai2025_hallucinations]] unavoidable even at T=0.\n\n"
                    "## Countermeasures\n"
                    "- External [[grounding]]\n"
                    "+ NEW via INGEST: Iterative environment feedback via [[react-loop]] ([[yao2022_react]])!\n"
                    "+ NEW via INGEST: Isolated source verification via verifier.py."
                ),
                "wiki/log.md (APPEND-ONLY)": (
                    "## [2026-12-01] ingest | Starter knowledge base (Lecture 11)\n"
                    "+ ## [2026-12-23] ingest | Yao et al. (2023) ReAct ingested\n"
                    "+ - New: sources/yao2022_react.md, concepts/react-loop.md\n"
                    "+ - Updated: concepts/halluzinationen.md, index.md"
                ),
            },
            "output": "Cascading ingest: 2 new wiki pages created and existing page `wiki/concepts/halluzinationen.md` actively expanded with `[[Wikilinks]]`.",
            "logs": [
                '`read_file("wiki/index.md")` -> detects existing page `[[halluzinationen]]`',
                '`write_wiki_file` x4 + `append_log("ingest")` -> graph automatically re-linked',
            ],
            "ampel": "**CASCADING UPDATE:** Raw source in `raw/` remained 100% untouched.",
        },
        "3. QUERY (answers/)": {
            "files": {
                "wiki/answers/react-gegen-halluzinationen.md": (
                    "# Saved Synthesis (--save-answer)\n"
                    "ReAct pairs reasoning steps with real observations from external tools "
                    "([[yao2022_react]], raw/yao2022_react.md) and thus limits statistical guessing "
                    "on rare facts ([[kalai2025_hallucinations]])."
                ),
                "wiki/index.md": (
                    "# Wiki Catalog (18 lines, no vector DB)\n"
                    "- [[kalai2025_hallucinations]] · [[yao2022_react]] · [[halluzinationen]] · [[react-loop]]"
                ),
            },
            "output": "Answer synthesized without a vector DB and without chunking loss, then saved permanently to `wiki/answers/react-gegen-halluzinationen.md` (*Compounding Knowledge*).",
            "logs": [
                'CLI: `uv run agent.py query "Why does ReAct reduce hallucinations?" --save-answer`',
                '`read_file("wiki/index.md")` -> follows `[[halluzinationen]]` & `[[react-loop]]`',
            ],
            "ampel": "**€0 DB · FULL CONTEXT:** Entire pages read in full context.",
        },
        "4. LINT (Conflicts & Graph)": {
            "files": {
                "wiki/concepts/halluzinationen.md (## Contradictions)": (
                    "## Contradictions (Conflict Management instead of silent overwriting!)\n"
                    "- Source A (2023): Temperature T=0 practically eliminates hallucinations.\n"
                    "- Source B (Kalai et al., 2025): Even at T=0, models systematically hallucinate."
                ),
                "check_wiki_graph() Findings": (
                    "! BROKEN LINK: [[mata-v-avianca]] (referenced, file missing)\n"
                    "! ORPHAN PAGE: wiki/concepts/prompt-chaining.md (0 incoming links)"
                ),
            },
            "output": "Deterministic graph check (`check_wiki_graph`, 0 tokens) reports 1 broken link, 1 orphan page, and 1 transparently logged contradiction.",
            "logs": [
                "CLI: `uv run agent.py lint`",
                "`check_wiki_graph()` -> 6 pages audited, 3 findings clearly reported",
            ],
            "ampel": "**PREVENTED:** Silent overwriting on source conflicts ruled out.",
        },
        "5. VERIFIER SUB-AGENT (verifier.py)": {
            "files": {
                "raw/varghese_fake.md (UNSUPPORTED)": (
                    "! HALLUCINATION ALERT (Mata v. Avianca pattern, 2023):\n"
                    "Draft cited 'Varghese v. China Southern Airlines' (DOI 10.9999/fake).\n"
                    "File missing in raw/ AND OpenAlex returns HTTP 404!"
                ),
                "raw/yao2022_react.md (SUPPORTED)": (
                    "# Yao et al. (2023): ReAct (DOI 10.48550/arXiv.2210.03629)\n"
                    "+ Raw file exists AND DOI confirmed via OpenAlex."
                ),
            },
            "output": "Isolated verification sub-agent (`verifier.py`, empty memory, 4 read-only tools) marks `Yao et al. (2023)` as **[SUPPORTED]** and blocks the fabricated citation as **[UNSUPPORTED]**.",
            "logs": [
                "SUB-AGENT (`verifier.py`): EMPTY memory · READ-ONLY permissions (*Least Privilege*)",
                '`deterministic_citation_audit()` + `verify_doi_openalex("10.9999/fake")` -> HTTP 404',
            ],
            "ampel": "**ALERT! BLOCKED:** Draft is stopped before output.",
        },
    }

    phase_picker = mo.ui.radio(
        options=list(PHASES.keys()),
        value="1. RESEARCH (Web -> raw/)",
        label="Phase of the Research Multi-Agent (Case Study I):",
    )
    mo.md(
        """
        # Lecture 12 · Lab Case Study I: Karpathy Wiki & Source Verifier

        Walk through all 5 phases of `examples/wiki_research_agent/` (`research`, `ingest`, `query`, `lint`, `verifier.py`)
        locally in Marimo. To run the real agent, launch inside `examples/wiki_research_agent/`:
        `uv run agent.py --mock research "How do ReAct agents reduce hallucinations?"`
        """
    )
    return PHASES, mo, phase_picker


@app.cell
def _(PHASES, mo, phase_picker):
    phase = PHASES[phase_picker.value]
    file_picker = mo.ui.dropdown(
        options=list(phase["files"].keys()),
        value=list(phase["files"].keys())[0],
        label="Inspect file / source:",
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
                        f"### Visible Agent Output\n\n{phase['output']}\n\n"
                        f"### Execution Log\n\n{logs_md}\n\n"
                        f"### Audit Verdict\n\n{phase['ampel']}"
                    ),
                ],
                widths=[1.0, 1.1],
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
