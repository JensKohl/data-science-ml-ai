---
id: "E2"
order: 19
act: 5
title: "Case Study E2: Productionalizing Agents End-to-End"
subtitle: "From Prototype to a Hardened, Scalable Agent Architecture"
leitfrage: "How do you turn a working LLM agent into a privacy-compliant, hardened, observable, measurable, and reliable production system?"
duration: "Case Study (~20–25 min)"
hasSlides: false
status: "ready"
---

## Overview and Relevance

Today, you can build a working agent prototype on your own laptop in a single afternoon. Moving into **continuous production operation**, however, is an entirely different discipline: in production, success depends not on clever prompts, but on **architecture stages, the right operating model (cloud vs. self-hosting), hard security boundaries, rigorous evals (`pass^k`), and end-to-end observability**.

This case study takes the fully executable open-source agent from our course repository, **`examples/wiki_research_agent/`** (Case Study I from [Lecture 12](/en/12-agentic-ai/): 4 Python files + `AGENTS.md`, 0 external libraries, runnable with `uv`), and shows step by step how to mature it into a resilient production system. Every recommendation in this chapter is deliberately cross-checked against six authoritative **reference works and industry standards**:

| Reference Work / Industry Standard | Verified Guiding Principles in This Chapter |
|---|---|
| **Chip Huyen: *AI Engineering*** [@huyen2025aiengineering] | 8 incremental architecture stages (plus modern agentic extension Stage 9), Model Gateway, caching, input/output guardrails, feedback loop (*Data Flywheel*) |
| **Anthropic Engineering** [@anthropic2024agents; @anthropic2025context; @anthropic2026evals] | *Practical escalation ladder* (workflow before autonomous agent), context isolation against *Context Rot*, *Golden Path*, `pass@k` vs. `pass^k`, deterministic graders + calibrated judge LLMs |
| **Structural Testing of Agents (Kohl et al.)** [@kohl2026structural; @cohn2010agile] | Software-engineering test automation pyramid (Unit → Integration → End-to-End, *Fail-Fast*), **OpenTelemetry traces**, **LLM mocking** & trace assertions in *Continuous Integration / Continuous Delivery (CI/CD)* |
| **OWASP Top 10 for LLM Applications** [@owasp2025llm] & **Willison / Beurer-Kellner et al.** [@willison2025trifecta; @beurerkellner2025patterns] | Protection against OWASP LLM01 (*Prompt Injection*), LLM02 (*Sensitive Information Disclosure*), and LLM06 (*Excessive Agency*); breaking the *Lethal Trifecta* |
| **OpenTelemetry GenAI Semantic Conventions** [@otel2025genai] | Vendor-neutral trace/span hierarchy (`gen_ai.chat`, `gen_ai.execute_tool`), token, cost, and latency telemetry |
| **vLLM / PagedAttention (Kwon et al.)** [@kwon2023pagedattention] | Clean separation between local single-user operation (Ollama) and scaled multi-user GPU serving (*Continuous Batching* & *PagedAttention*) |

At the key practical touchpoints (guardrails, evals, and tamper-proof evaluators), we link directly to the **Career Coach** [@kohl2026careercoach] and **`examples/tabular_autoresearch/`** from [Lecture 12](/en/12-agentic-ai/).

> **Immediately testable locally (no API key required in offline mock mode):**
> ```bash
> cd examples/wiki_research_agent
> uv run agent.py --mock research "How do ReAct agents reduce hallucinations?"
> uv run agent.py --mock lint
> ```

---

## 1. Starting Point: `examples/wiki_research_agent/`

Before scaling a system for production, every responsibility must be cleanly separated. `examples/wiki_research_agent/` implements Andrej Karpathy's `AGENTS.md` LLM-wiki pattern [@karpathy2026llmwiki] in five lean files (`AGENTS.md` + four Python modules):

| File | Responsibility in the Prototype | Key Production Property |
|---|---|---|
| **`AGENTS.md`** | Behavioral and wiki schema (`raw/`, `wiki/sources/`, `concepts/`, `entities/`, `answers/`, `index.md`, `log.md`, `Ingest`/`Query`/`Lint`, contradiction rule) | Versionable, human-readable specification without framework lock-in |
| **`llm.py`** | Provider-agnostic OpenAI-compatible HTTP client (cloud endpoints, Ollama with `num_ctx`, LM Studio, `--mock`) with retry backoff on HTTP 429/5xx | Portability between cloud APIs and local models with zero code changes |
| **`tools.py`** | 11 tools (10 for the main agent + `verify_doi_openalex` exclusively for the verifier: OpenAlex, arXiv, Wikipedia, file I/O, graph checks), path sandbox (`safe_path`), immutable `raw/`, `<<<UNTRUSTED_TEXT>>>` wrapping | Deterministic boundaries & data/instruction separation |
| **`verifier.py`** | Isolated literature-verification sub-agent with empty memory, read-only permissions (`VERIFIER_TOOLS`), and deterministic pre-check (`deterministic_citation_audit`) | *Least Privilege* & context isolation against hallucinations (*Mata v. Avianca* [@mata2023avianca]) |
| **`agent.py`** | ReAct loop [@yao2023react] with fixed `max_steps` limit, JSON Lines trace log (JSONL, `traces/*.jsonl`), and four CLI commands (`research`, `ingest`, `query`, `lint`) | Cost cap & structured baseline logging |

---

## 2. Architectural Walkthrough Along Chip Huyen's 8 Stages + Stage 9

In *AI Engineering* [@huyen2025aiengineering] (cf. the interactive 9-stage stepper in [Lecture 12](/en/12-agentic-ai/)), Chip Huyen lays out an incremental maturity path instead of premature over-engineering. Figure 1 shows the complete target architecture including the modern agentic extension (**Stage 9**); the table that follows maps every stage to what is already implemented in `examples/wiki_research_agent/` and which components must be added for scaled production operation:

![Target architecture for production agents: Chip Huyen's 8 stages plus Stage 9 (Modern Agentic Extension)](/diagrams/en/12-huyen-step9.drawio.svg)

*Figure 1: Complete target architecture for production Agentic AI systems based on Chip Huyen's 8 stages [@huyen2025aiengineering], extended with Stage 9 (Authentication, Role-Based Access Control & Cache Isolation, Sub-Agents, Progressive Skills & Isolated Tool Sandbox with Model Context Protocol / Agent2Agent, and Structural Testing & Automated Continuous Integration Evals following Kohl et al. [@kohl2026structural]).*

| Architecture Stage | Already Implemented in `examples/wiki_research_agent/` | Additions for Production Operation at Scale |
|---|---|---|
| **1. Simplest Architecture (Base LLM)** | `AGENTS.md` + structured user task via OpenAI-compatible `llm.py` | Prompt versioning in the repo, enforced JSON output schemas (*Structured Outputs* [@willard2023guided]) |
| **2. Context Enhancement (*Read-only*)** | Agentic index lookup (`wiki/index.md` → `read_file` / `search_wiki`) over immutable `raw/` | Hybrid search (BM25 + vector index + reranker) once scaling to thousands of documents ([Lecture 11](/en/11-generative-ai-in-practice/)) |
| **3. Input & Output Guardrails (+ Scoring)** | `mark_untrusted()` (`<<<UNTRUSTED_TEXT>>>` + injection-pattern warning), `deterministic_citation_audit()` | Upstream **Input Guardrail** (redaction of *Personally Identifiable Information* / PII, jailbreak filter) and downstream **Output Guardrail** + *Human-in-the-Loop* |
| **4. Model Gateway & Model Routing** | Split between `LLM_MODEL` and cheaper `VERIFIER_MODEL`, retry backoff on HTTP 429/5xx | Central **Model Gateway** (intent routing, fallback providers, API-key management, per-team cost quotas) |
| **5. Two-Stage Caching (Response + Retrieval)** | Not yet implemented | **Prompt Caching** (Key-Value / KV cache against quadratic $\propto k^2$ costs) + exact/semantic response and retrieval cache |
| **6. Agentic Capabilities (*Write Actions* & ReAct)** | ReAct loop with `@tool` registry, `safe_path` sandbox, read-only `raw/`, `max_steps` | Strict split between *Read-only* ahead of Input Guardrail vs. *Write Actions* behind Output Guardrail, idempotency keys |
| **7. Monitoring, Logging & Observability** | Every run writes a structured trace to `traces/*.jsonl` | **OpenTelemetry** (*GenAI Semantic Conventions* [@otel2025genai]) with central dashboard, latency/cost alerts, and PII redaction (Section 6) |
| **8. User Feedback & Data Flywheel** | `check_wiki_graph` (orphans / broken links) + manual correction | Explicit and implicit user feedback continuously feeds new gold test cases (**Data Flywheel**) |
| **9. Modern Agentic Extension (2025/2026)** | Isolated sub-agent (`verifier.py`, empty memory, 4 read-only tools) + offline mock run | **Authentication, role-based access control & cache isolation** (tenant isolation), **Model Context Protocol (MCP), Agent2Agent (A2A) & tool sandbox** [@mcp2024spec], **test pyramid & Continuous Integration evals (`pass^k`)** [@kohl2026structural] |

---

## 3. Operations, Scaling & Privacy: Cloud Platform vs. Self-Hosting

In practice, two misconceptions come up constantly: that data privacy automatically forces you to self-host GPUs, or conversely, that a locally running Ollama model can simply be opened up to thousands of employees. Neither is true. For production agents, you need to distinguish clearly between **three fundamentally different operating models**:

| Operating Model | Typical Platforms / Stack | Privacy & Compliance | Scaling & Operational Overhead | When Is It the Right Choice? |
|---|---|---|---|---|
| **Path A: Managed Cloud AI Platforms** *(enterprise default)* | **AWS Bedrock** (`eu-central-1`), **Google Cloud Vertex AI** (`europe-west3`), **Azure AI Foundry** (EU) | Very high under proper contracts: **EU data residency**, *Zero Data Retention* (no training on customer data), isolated corporate network (*Private VPC*), GDPR Data Processing Agreement (DPA), ISO/SOC2 | **Elastic autoscaling** for thousands of concurrent users; zero GPU maintenance, pay-per-token billing | **Default choice for almost all production teams** needing high quality, burst capacity, and low infrastructure overhead |
| **Path B: 100% Local Self-Hosting (Single User)** | **Ollama**, **LM Studio** on your own laptop / workstation | **Maximum (100% local):** not a single byte leaves the device; €0 API cost; works offline | **Single user only (or a handful of concurrent requests)**; bounded by laptop RAM or GPU VRAM | Personal data (CV, seminar paper), teaching, local development & confidential single-user analyses |
| **Path C: Dedicated Enterprise Self-Hosting (Cluster)** | **vLLM** (*PagedAttention* [@kwon2023pagedattention]) or **SGLang** on your own GPU cluster / Kubernetes | Full physical data sovereignty inside your own data center (on-premises / air-gapped) | Thousands of users possible via **Continuous Batching** & multi-GPU replicas, but **high MLOps overhead & fixed costs** | Only under strict cloud bans (classified material, tightly regulated hospitals/agencies) or very high, steady 24/7 volume |

**Why a single laptop running Ollama does not scale to thousands of users:**
On a single machine, Ollama processes requests largely serially or with very limited concurrency; even with ten simultaneous users, wait times spike rapidly and the KV cache exhausts all GPU memory. Production self-hosting at scale therefore requires dedicated inference engines such as **vLLM** (Kwon et al. [@kwon2023pagedattention]), which split the KV cache into small pages like virtual memory (**PagedAttention**, virtually zero fragmentation) and dynamically batch requests at the token level (**Continuous Batching**, 2–4× higher throughput). If your organization does not want to run a dedicated GPU infrastructure team and a certified EU cloud is legally permissible, **Path A (AWS Bedrock / Google Cloud Vertex AI in an EU region)** is almost always significantly faster, more reliable, and cheaper than Path C.

### Practical Quickstart for Path B (100% Local on Your Machine)

For teaching, personal research notes, or your own CV, you can switch `examples/wiki_research_agent/` to Ollama (`qwen3:8b`, recommended from 16 GB RAM or 8–12 GB VRAM) or LM Studio (`http://localhost:1234/v1`) without touching a single line of code. The crucial detail is the **context fix** (32,768 tokens instead of Ollama's silent 4,096-token default) together with a sufficiently generous `LLM_TIMEOUT`:

<div class="os-tabs" style="margin:0.8rem 0 1rem;border:1px solid #cbd5e1;border-radius:10px;overflow:hidden;background:#0f172a;">
  <div style="display:flex;gap:4px;padding:6px 8px;background:#1e293b;border-bottom:1px solid #334155;">
    <button type="button" onclick="var p=this.closest('.os-tabs');p.querySelector('[data-os=unix]').style.display='block';p.querySelector('[data-os=win]').style.display='none';this.style.background='#0f5c6e';this.style.color='#fff';this.nextElementSibling.style.background='transparent';this.nextElementSibling.style.color='#cbd5e1';" style="border:none;border-radius:6px;padding:5px 12px;font-size:0.82rem;font-weight:700;cursor:pointer;background:#0f5c6e;color:#fff;">macOS / Linux (zsh / bash)</button>
    <button type="button" onclick="var p=this.closest('.os-tabs');p.querySelector('[data-os=unix]').style.display='none';p.querySelector('[data-os=win]').style.display='block';this.style.background='#0f5c6e';this.style.color='#fff';this.previousElementSibling.style.background='transparent';this.previousElementSibling.style.color='#cbd5e1';" style="border:none;border-radius:6px;padding:5px 12px;font-size:0.82rem;font-weight:700;cursor:pointer;background:transparent;color:#cbd5e1;">Windows (PowerShell)</button>
  </div>
  <pre data-os="unix" style="margin:0;padding:12px 14px;color:#e2e8f0;font-size:0.86rem;line-height:1.5;overflow-x:auto;"><code>ollama pull qwen3:8b
export OLLAMA_CONTEXT_LENGTH=32768
ollama serve</code></pre>
  <pre data-os="win" style="display:none;margin:0;padding:12px 14px;color:#e2e8f0;font-size:0.86rem;line-height:1.5;overflow-x:auto;"><code>ollama pull qwen3:8b
$env:OLLAMA_CONTEXT_LENGTH = "32768"
ollama serve</code></pre>
</div>

Afterward, the same configuration block in `examples/wiki_research_agent/.env` is all you need (for Path A, simply swap `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` for your corporate endpoint or Model Gateway):

```dotenv
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen3:8b
LLM_API_KEY=not-needed
LLM_NUM_CTX=32768
LLM_TIMEOUT=300
```

---

## 4. Agent Security: Breaking the *Lethal Trifecta* & OWASP Risks

Both the **OWASP Top 10 for LLM Applications** (especially LLM01 *Prompt Injection*, LLM02 *Sensitive Information Disclosure*, and LLM06 *Excessive Agency* [@owasp2025llm]) and Simon Willison's **Lethal Trifecta** [@willison2025trifecta] identify the exact same core structural risk: the moment an agent simultaneously has **(1) access to private data**, **(2) exposure to untrusted external content**, and **(3) the ability to perform external write or communication actions**, a hidden **indirect prompt injection** inside a web page or email can hijack the system [@beurerkellner2025patterns].

How does `examples/wiki_research_agent/` break this triangle?
1. **Pillar 1 (Source integrity & Least Privilege):** `save_raw_source()` refuses to overwrite existing files in `raw/`; `verifier.py` receives exclusively read-only tools.
2. **Pillar 2 (Data vs. instructions):** External responses from OpenAlex, arXiv, and Wikipedia are wrapped by `mark_untrusted()` inside `<<<UNTRUSTED_TEXT>>>` delimiters and scanned for injection patterns.
3. **Pillar 3 (Cutting external impact / *Excessive Agency*):** The agent cannot send emails, invoke arbitrary webhooks, or touch any files outside `raw/` and `wiki/` (`safe_path()` blocks path-traversal escapes such as `../../.env`).

### Cross-Reference to the Career Coach (Lecture 12): Why Prompt Rules Alone Never Suffice

The companion teaching repository **Career Coach** (`JensKohl/UseCase_LLMAgent_Teaching` [@kohl2026careercoach], cf. [Lecture 12](/en/12-agentic-ai/), Case Study II) demonstrates this exact lesson on a manipulated German job posting (*Isarwerk Mobilität GmbH*):
- **Without guardrails**, the model obeys hidden instructions embedded in the job posting and smuggles fabricated qualifications into the generated resume (`data/output/resume.html`).
- **Only a combination of multiple defense layers (*Defense in Depth*)** reliably stops the attack: delimiters, input scanning, deterministic code fact-checking via `verify_grounding()` against `master_cv.md`, and final human review before submission. **Security boundaries always belong in deterministic code and permission systems, never merely as a polite request in the system prompt.**

---

## 5. Systematic Testing & Evals: Test Pyramid, `pass^k` & Read-Only Evaluators

### 5.1 Test Structurally First, Evaluate End-to-End Second (Test Automation Pyramid)

In many projects, teams immediately test agents as a black box at the acceptance level (end-to-end evals with a live LLM). That is slow, expensive, and makes root-cause analysis difficult when runs fail. Analogous to classical software engineering, **Kohl et al.** [@kohl2026structural] show that the **software-engineering test automation pyramid** (Cohn [@cohn2010agile]) transfers directly to LLM agents with a **"Fail-Fast" strategy** (Figure 2): higher, more expensive tiers run in CI/CD only once all lower tiers have passed:

![Test automation pyramid for LLM-based agents (original Figure 2 from Kohl et al.)](/figures/en/anhang-e2-kohl-test-pyramid.png)

*Figure 2: Test automation pyramid for LLM-based agents (original Figure 2 from Kohl et al. [@kohl2026structural], adapted from Cohn [@cohn2010agile]). Scientific quotation (§ 51 German Copyright Act / UrhG).*

1. **Testing individual components of the agent in isolation (*Unit Tests*):** Unit tests verify the smallest testable building blocks of an agent in isolation across varied inputs against their specification. For deterministic components, direct output comparison suffices; for the non-deterministic LLM, **OpenTelemetry traces** expose internal behavior and interactions, which automated **assertions** (`pytest` / `Expect`) verify against expected behavior:
   - *Agent Core & Tools:* valid initialization/configuration, whether tools can be invoked, and plausible return values (e.g., `search_events()`).
   - *Memory & Knowledge Base:* reading/writing, privacy isolation between users, empty/malformed queries, and freshness of newly ingested data.
   - *Textual Input & LLM:* validation against prompt injections as well as overly long or malformed formats; plausible responses from a fine-tuned model.
2. **Interaction of components (*Integration Tests*):** Assuming unit tests have already passed, integration tests target failures that arise only when multiple components interact. Whenever the LLM or distributed cloud components are involved, **OpenTelemetry traces** paired with automated **assertions** (`pytest` / `Expect`) check actual against expected behavior:
   - *Typical interfaces:* *Planning & Memory* (does conversation history persist across restarts for follow-up questions?), *Planning & Knowledge Base* (are the right records retrieved?), *Agent Core & Tools* (was the right tool called with exact parameters?), and interactions between individual agents in multi-agent systems.
   - *Measured LLM mocking:* Mocking the LLM ensures reproducibility, faster execution, and lower token costs (analogous to mocking a database), but must never replace *all* involved components simultaneously; otherwise, no real insight into their integration remains.
3. **Acceptance and end-to-end tests of the agent (*Acceptance Tests*):** Only after all unit and integration tests pass is the full agent tested end-to-end in its real target environment (for instance, as a cloud container via HTTPS/JSON or a voice interface) from an end-user perspective against both non-functional requirements (such as *look and feel* and latency) and functional requirements (typically via evals, see the next section; *validation*).

Structural tests (*verification*) and end-to-end evals (*validation*) catch different classes of bugs; only combining them in a CI/CD pipeline enables efficient **regression testing** after targeted changes (to prompts, models, tools, or data), faster *Root Cause Analysis*, automated multilingual testing, and *Test-Driven Development (TDD)* grounded in real traces [@kohl2026structural].

### 5.2 End-to-End Evals: `pass@k` vs. `pass^k` & Three Evaluation Tiers

Once unit and integration tests are green, end-to-end evals measure stochastic overall quality on live runs [@anthropic2026evals]. At a single-trial success probability of $p = 0.85$ (85%):
- **`pass@k` (at least 1 success in $k$ attempts):** $1 - (1 - p)^k$ reaches an impressive 99.7% at $k = 3$ (useful when a human or compiler picks the best candidate).
- **`pass^k` (all $k$ independent runs error-free):** $p^k$ drops to **61.4%** at $k = 3$ and **44.4%** at $k = 5$! For automated production workflows, `pass^k` is what counts.

Above unit and integration tests, three evaluation tiers have proven effective in practice:
1. **Deterministic code checks (0 tokens, instant in CI):** Check file paths, `[[Wikilinks]]` (`deterministic_citation_audit()`, `check_wiki_graph()`), or mandatory tool calls (such as `tests/evals.py` in the **Career Coach** with nine isolated tasks [@kohl2026careercoach]).
2. **Model-based evaluators (*LLM-as-a-Judge*) with calibration:** Score open-ended content criteria against a fixed rubric [@zheng2023judge], but must be calibrated regularly against human gold examples due to position, length, and single-token sensitivity [@zhao2025onetoken].
3. **Read-only evaluators (cross-reference `examples/tabular_autoresearch/`):** Whenever an agent optimizes itself (*Level-1 self-improvement*, [Lecture 12](/en/12-agentic-ai/)), the evaluator must remain immutable (`prepare.py` read-only, live logs `results.tsv`/`changes.md` in `.gitignore`, single-unlock `Hidden Test Vault` on *UCI Default of Credit Card Clients* [@yeh2009credit; @yeh2009creditdataset]: `val_cost` 0.8523 → 0.5340, confirmed at `test_cost` 0.5772, −32.2%).

---

## 6. Observability & Tracing: From `traces/*.jsonl` to OpenTelemetry

In classical software, checking error logs (*"HTTP 500 on line 42"*) is often enough. With LLM agents, the most expensive and dangerous failures strike **silently with HTTP 200**: an agent spins through six redundant search loops, calls a tool with half-right arguments, drops the system prompt after step 5, or hallucinates a source despite a green API response. Without end-to-end **Observability** across the entire decision tree, you are flying blind in production.

### 6.1 The Data Model: Session → Trace → Span

The vendor-neutral industry standard **OpenTelemetry (OTel)** with its **Generative AI Semantic Conventions** [@otel2025genai] structures every agent run into three nested levels:

1. **Session:** A coherent user session spanning multiple dialog turns (for example, a full evening of literature research).
2. **Trace:** A single end-to-end request (such as `uv run agent.py research "..."`), uniquely identified by a `trace_id`.
3. **Span:** Every individual step inside the trace with start time, duration, parent span (`parent_span_id`), status, and structured attributes (Figure 3): LLM call (`gen_ai.chat`), tool execution (`gen_ai.execute_tool`), guardrail check (`guardrail.*`), or isolated sub-agent (`subagent.verifier`).

![OpenTelemetry trace waterfall of an agent run](/figures/en/anhang-e2-otel-trace-waterfall.png)

*Figure 3: Illustrative OpenTelemetry trace waterfall view of a complete `wiki_research_agent` run. Each bar represents a span with its own latency (including Time to First Token, TTFT), token accounting, and guardrail status; bottlenecks, loops, and the isolated verifier sub-agent with its deterministic pre-check and DOI lookup (`verify_doi_openalex`) become immediately visible. Own illustration adapted from the OpenTelemetry GenAI Semantic Conventions [@otel2025genai].*

### 6.2 Concrete Mapping: `traces/*.jsonl` → OpenTelemetry Attributes

In `examples/wiki_research_agent/agent.py`, the prototype already records every step as JSON lines in `traces/<timestamp>_<mode>.jsonl`. Moving to a production OTel stack does not require rewriting the agent logic, only mapping those fields cleanly onto standardized `gen_ai.*` attributes [@otel2025genai]:

| Field in `examples/wiki_research_agent` (`traces/*.jsonl`) | Standard Attribute in OpenTelemetry (`gen_ai.*`) | Why This Field Is Indispensable in Production |
|---|---|---|
| `mode` (`research` / `ingest` / `query` / `lint`) | `gen_ai.workflow.name` / root span name | Cleanly separates cost and latency by use case |
| `model` (`qwen3:8b`, `gemini-2.5-flash`) | `gen_ai.request.model` & `gen_ai.provider.name` | Enables A/B comparisons and model migrations |
| `prompt_tokens` / `completion_tokens` | `gen_ai.usage.input_tokens` / `gen_ai.usage.output_tokens` | Exact per-request cost accounting & detection of context explosions |
| `tool_name` & `args` | Span `gen_ai.execute_tool` + `gen_ai.tool.name` | Reveals which tools are slow or fail frequently |
| `step` (`1..max_steps`) & `finish_reason` | `gen_ai.response.finish_reasons` (`stop`, `tool_calls`, `length`, `max_steps`) | Exposes infinite loops (`max_steps` aborts) and context overflows |
| `verifier` (`status`: `BELEGT`/`UNBELEGT`, German CLI labels for "supported"/"unsupported", `passed_deterministic`) | Custom eval/guardrail span attributes | Tracks hallucination and guardrail rates live in production |

### 6.3 The Four Pillars of Production Agent Observability

A production monitoring dashboard needs far more than server CPU graphs. Track four distinct signal groups:

1. **Latency & user experience:** Separate **TTFT (*Time to First Token*, e.g., < 1 s)** on streaming responses from **total latency (p50, p95, p99)**. In agent workloads, external tool APIs or multi-turn LLM loops often dominate p95 rather than raw token generation speed.
2. **Cost & token economics:** Track **cost per successful task** (not just per individual call!), average step count $k$, input/output token ratio, and **prompt cache hit rate**. An unnoticed bug that mutates the system prompt dynamically (such as placing a per-second timestamp at the very top) invalidates the entire KV cache and multiplies your bill overnight.
3. **Technical reliability:** Measure **tool error rates** (HTTP 429/5xx, timeouts), **schema/JSON parse errors** in tool arguments, and the share of runs terminated by `max_steps`.
4. **Quality, safety & drift:** Log **guardrail triggers** (blocked prompt injections, PII hits, prevented write actions), the **verifier rejection rate**, explicit user feedback (thumbs up/down, edits), and **online sampled evals** (for instance, asynchronously grading 5% of live traces through the calibrated eval pipeline to catch silent *model drift* after a provider update early).

### 6.4 Practical Instrumentation & Privacy Warning for Traces

With a thin wrapper around `llm.chat()` and `tools.run_tool()`, you can emit the exact same events locally to `traces/*.jsonl` **and** via the OpenTelemetry Collector to open-source backends such as **Langfuse**, **Arize Phoenix**, or **Grafana Tempo** without vendor lock-in:

```python
import re
import time

# Mandatory filter BEFORE every trace export: mask sensitive data (PII)!
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

def redact_pii(text: str) -> str:
    return EMAIL_RE.sub("[REDACTED_EMAIL]", text)

def build_otel_llm_span(
    model: str,
    provider: str,
    usage: dict,
    start_ts: float,
    finish_reason: str,
) -> dict:
    """Builds an OTel-compatible attribute payload for a gen_ai.chat span."""
    return {
        "span_name": f"chat {model}",
        "duration_ms": round((time.perf_counter() - start_ts) * 1000, 1),
        "attributes": {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": provider,
            "gen_ai.request.model": model,
            "gen_ai.usage.input_tokens": int(usage.get("prompt_tokens", 0)),
            "gen_ai.usage.output_tokens": int(usage.get("completion_tokens", 0)),
            "gen_ai.response.finish_reasons": [finish_reason],
        },
    }
```

> **Observability privacy trap (OWASP LLM02 [@owasp2025llm]):** Even if your LLM runs in a privacy-compliant EU cloud or locally via Ollama, you create an immediate data leak the moment a tracing library (*Software Development Kit*, SDK) ships unfiltered prompts, customer emails, or CVs to an unprotected US cloud dashboard (*Software as a Service*, SaaS)! Therefore, always configure (1) **opt-in payload logging** (separated from metadata by default in the OTel GenAI Conventions), (2) automatic **PII redaction before export**, and (3) for sensitive data, a **self-hosted or EU-hosted tracing backend** with a strict deletion schedule (*Retention Policy*).

---

## Go-Live Checklist for Production Agents

1. **Practical escalation ladder verified:** Does the task truly require an autonomous ReAct loop, or is a deterministic workflow with 2–3 fixed LLM calls sufficient [@anthropic2024agents]?
2. **Appropriate operating model selected:** Managed EU cloud (AWS Bedrock / Vertex AI) for scaled teams, local Ollama/LM Studio for single-user privacy, or a dedicated vLLM cluster only under genuine cloud bans or high steady volume.
3. **Lethal Trifecta & OWASP LLM06 broken:** No unchecked combination of private data, external web text, and external write actions; *Human-in-the-Loop* ahead of irreversible actions.
4. **Hard limits enforced in code:** `max_steps`, HTTP timeout, per-request cost budget, and path/permission sandbox.
5. **Test pyramid, evals & OTel observability active:** Unit and integration tests (using LLM mocking and trace assertions under *Fail-Fast* [@kohl2026structural]) run in CI before every release, `pass^k` is measured on end-to-end evals, all spans carry `gen_ai.*` attributes, and PII is redacted prior to trace export.

---

## References and Further Reading

### References

<!-- bibliography -->

### Ready-to-Use Course Projects & Standards Documentation

- **Wiki Research Multi-Agent (`uv`, 0 dependencies):** `examples/wiki_research_agent/` and companion notebook [12_wiki_research_agent.ipynb](/notebooks/en/exercises/12_wiki_research_agent.ipynb) ([Solution](/notebooks/en/solutions/12_wiki_research_agent_solution.ipynb)).
- **Career Coach (6 modules, guardrails & 9 evals):** [`github.com/JensKohl/UseCase_LLMAgent_Teaching`](https://github.com/JensKohl/UseCase_LLMAgent_Teaching) [@kohl2026careercoach].
- **Tabular AutoResearch (3-file loop & Hidden Test Vault):** `examples/tabular_autoresearch/` (documented in [Lecture 12](/en/12-agentic-ai/)).
- **OpenTelemetry GenAI Semantic Conventions:** [opentelemetry.io/docs/specs/semconv/gen-ai](https://opentelemetry.io/docs/specs/semconv/gen-ai/) [@otel2025genai].
- **OWASP Top 10 for LLM Applications:** [genai.owasp.org/llm-top-10](https://genai.owasp.org/llm-top-10/) [@owasp2025llm].
