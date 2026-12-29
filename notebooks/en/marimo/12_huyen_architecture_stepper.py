import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import marimo as mo

    STEPS = {
        1: (
            "Stage 1 / 8: Simplest Architecture (Starting Point)",
            'Adapted from Chip Huyen: "AI Engineering" (2025), Fig. 10-1',
            [
                "**Direct call:** Requests go straight from the user to a Model API (LLM) with no intermediate layer.",
                "The language model generates plain text and sends it straight back.",
            ],
            [
                "**Strength:** Built in minutes as a first prototype.",
                "**Limit:** No fresh knowledge, no safety, no cost control.",
            ],
        ),
        2: (
            "Stage 2 / 8: Context Enhancement (Context Construction)",
            'Adapted from Chip Huyen: "AI Engineering" (2025), Fig. 10-2',
            [
                "**Context Construction:** Connects personal or company-specific data (documents, tables, chat history, wiki / vector DB).",
                "**Read-only Actions & Databases:** Exact search (SQL / grep) or semantic search plus web search.",
            ],
            [
                "**Benefit:** Higher-quality answers, personalization, and fresh knowledge **without retraining the LLM**.",
                "**Obligation:** Accessing personal data demands privacy safeguards, access permissions, and documentation.",
            ],
        ),
        3: (
            "Stage 3 / 8: Input & Output Guardrails (+ Scoring)",
            'Adapted from Chip Huyen: "AI Engineering" (2025), Fig. 10-4',
            [
                "**Input Guardrails:** Prevent exposure of private data (PII anonymization) and block *Prompt Injections*.",
                "**Output Guardrails & Scoring:** Check format, facts, and problematic content; escalate critical cases to *Human-in-the-Loop*.",
            ],
            [
                "**Benefit:** Much higher reliability, compliance, and risk mitigation before and after the model.",
                "**Trade-off:** Extra checks add slight latency per request.",
            ],
        ),
        4: (
            "Stage 4 / 8: Model Gateway & Model Routing",
            'Adapted from Chip Huyen: "AI Engineering" (2025), Fig. 10-7',
            [
                "**Model Gateway:** Unified interface to multiple models, centralized access control, API-key management, and spend caps.",
                "**Routing (Intent Classifier):** A small fast model routes routine queries to cheap models and hard tasks to frontier models.",
            ],
            [
                "**Benefit:** Lower cost and latency on routine queries; high quality on complex tasks.",
                "**Operations:** Simplifies maintenance, provider switching, and outage failover.",
            ],
        ),
        5: (
            "Stage 5 / 8: Two-Tier Cache (Response + Retrieval)",
            'Adapted from Chip Huyen: "AI Engineering" (2025), Fig. 10-8',
            [
                "**Response Cache (Entry):** *Exact Caching* or *Semantic Caching* returns previously answered queries without calling the LLM.",
                "**Retrieval Cache (Context):** Caches recurring database and search results.",
            ],
            [
                "**Benefit:** Slashes latency and token spend dramatically.",
                "**Security risk:** Missing permission checks in the cache endanger confidentiality and integrity!",
            ],
        ),
        6: (
            "Stage 6 / 8: Agentic Capabilities (Write Actions & ReAct Loop)",
            'Adapted from Chip Huyen: "AI Engineering" (2025), Fig. 10-10',
            [
                "**Write Actions (behind Output Guardrails!):** Permanent changes (orders, emails, DB updates) run only after strict validation.",
                "**ReAct feedback loop:** Results flow back into *Context Construction* (*Reason -> Act -> Observe*), bounded by `max_steps`.",
            ],
            [
                "**Benefit:** Agents execute complex plans, self-correct tool errors, and interact with the real environment.",
                "**Security dividing line:** Read-only before Input Guardrails; critical Write Actions strictly behind Output Guardrails & approval!",
            ],
        ),
        7: (
            "Stage 7 / 8: Monitoring, Logging & Observability",
            'Extension following Chip Huyen: "AI Engineering" (2025), Ch. 10',
            [
                "**Full Logs & Traces (OpenTelemetry):** Record query, routing choice, tool calls with parameters, and final answer.",
                "**Aggregated Metrics:** Response length, format/content errors, guardrail violations, drop-offs, and token spend.",
            ],
            [
                "**Benefit:** Metrics reveal early *that* a problem emerges; detailed logs/traces reveal *why*.",
                "**Rule of thumb:** Log broadly early on so optimization opportunities stay visible.",
            ],
        ),
        8: (
            "Stage 8 / 8: User Feedback & Data Flywheel",
            'Extension following Chip Huyen: "AI Engineering" (2025), Ch. 10',
            [
                "**Explicit Feedback:** Thumbs up/down, written corrections, and complaints.",
                "**Implicit Feedback:** Drop-off rate, manual model switch, immediate rephrasing of the same prompt.",
            ],
            [
                "**Benefit:** Closes the *Data Flywheel* (real failures feed new eval test cases, prompts, and personalization).",
                "**Challenge:** Implicit feedback is harder to define, yet yields the largest automated data stream.",
            ],
        ),
        9: (
            "Stage 9 (2025/2026 Extension): Modern Agentic Production",
            "Agentic extension to Huyen (2025): Role-Based Access Control / OWASP (2025), Model Context Protocol / Agent2Agent & Structural Testing (Kohl et al., 2026) · Deep dive in Appendix E2",
            [
                "**Authentication, Role-Based Access Control & Cache Isolation:** User roles, *Least Privilege*, and strict tenant isolation ahead of Context Construction and caches.",
                "**Sub-Agents, Progressive Skills & Isolated Tool Sandbox:** Standardized tool access via *Model Context Protocol* (MCP), agent delegation via *Agent2Agent* (A2A), and an isolated execution sandbox.",
                "**Structural Testing & Automated Continuous Integration Evals (`pass^k`):** Automated test pyramid (unit tests -> integration tests with OpenTelemetry traces & mocking -> end-to-end evals) as a mandatory release gate.",
            ],
            [
                "**Why needed?** Extends Chip Huyen's 8 stages with the building blocks indispensable for production multi-agents in 2025/2026.",
                "**Deep dive:** Complete technical blueprint (Cloud vs. vLLM/Ollama, OWASP, test pyramid, OpenTelemetry mapping) in **Appendix E2**.",
            ],
        ),
    }

    step_slider = mo.ui.slider(
        start=1,
        stop=9,
        step=1,
        value=1,
        label="Stage (1-8 Chip Huyen + 9 Agentic Extension):",
        show_value=True,
    )
    mo.md(
        """
        # Lecture 12: Scalable Agent Architecture (Stages 1-8 + Stage 9)

        Select a stage to explore the progressive build following Chip Huyen (2025)
        together with the modern agentic extension (Stage 9) step by step.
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
        cwd / "assets" / "diagrams" / "en" / f"12-huyen-step{n}.drawio.svg",
        cwd.parent.parent / "assets" / "diagrams" / "en" / f"12-huyen-step{n}.drawio.svg",
        cwd.parent.parent.parent / "assets" / "diagrams" / "en" / f"12-huyen-step{n}.drawio.svg",
        cwd / "web" / "public" / "diagrams" / "en" / f"12-huyen-step{n}.drawio.svg",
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
                mo.md(f"### Why This Component? (Benefit & Trade-off)\n\n{why_md}"),
            ],
            widths=[1.25, 1.0],
        )
    )
    blocks.append(mo.md(f"*{ref}*"))
    mo.vstack(blocks)
    return


if __name__ == "__main__":
    app.run()
