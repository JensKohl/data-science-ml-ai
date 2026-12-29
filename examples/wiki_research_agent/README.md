# Karpathy `AGENTS.md` LLM Wiki + Research & Citation Verification Agent

Compact teaching and practical agent accompanying **Lecture 12 (*Agentic AI*)** with zero external dependencies (Python standard library only, runnable via `uv`).

## File Overview
- `AGENTS.md`: Complete Karpathy wiki schema (`raw/`, `wiki/`, `index.md`, `log.md`, `Ingest` / `Query` / `Lint`, `[[Wikilinks]]`, contradiction rule).
- `llm.py`: Provider-agnostic OpenAI-compatible client (Ollama including `num_ctx`, LM Studio, Mistral, Gemini, OpenAI, plus `--mock`).
- `tools.py`: Free online research (**OpenAlex**, **arXiv**, **Wikipedia** without any search API key!), sandbox (`raw/` immutable, `wiki/` editable), `<<<UNTRUSTED_TEXT>>>` guardrail, and deterministic graph check (`check_wiki_graph`).
- `verifier.py`: Isolated **literature & source verification sub-agent** with empty memory and read-only permissions (*Least Privilege*, response to *Mata v. Avianca*).
- `agent.py`: ReAct loop with `max_steps`, trace log (`traces/*.jsonl`), and 4 commands (`research`, `ingest`, `query`, `lint`).

## Quickstart (Without an API Key in Offline Mock Mode)
```bash
cd examples/wiki_research_agent
uv run agent.py --mock research "How do ReAct agents reduce hallucinations?"
uv run agent.py --mock lint
```

## Local Self-Hosting with Ollama (100% Privacy & IP Protection)
```bash
ollama pull qwen3:8b
OLLAMA_CONTEXT_LENGTH=32768 ollama serve
cp env.example .env   # Uncomment the Ollama block
uv run agent.py research "Context Engineering in LLM Agents"
```

## Optional: Browse the Wiki Comfortably in Obsidian (Zero Lock-In!)
Because the agent generates standard Markdown with `[[Wikilinks]]`, you do not need any Obsidian integration in code: simply open the generated `wiki/` folder in [Obsidian](https://obsidian.md/) via **"Open folder as vault"**, and all cross-references, backlinks, and the visual **Graph View** work immediately. Alternatively, you can read the exact same files directly in VS Code or any text editor.
