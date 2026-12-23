# Karpathy `AGENTS.md`-LLM-Wiki + Research- & Literatur-Prüf-Agent

Kompakter Lehr- und Praxis-Agent zu **Vorlesung 12 (*Agentic AI*)** ohne externe Bibliotheken (reine Python-Standardbibliothek, startbar via `uv`).

## Dateien im Überblick
- `AGENTS.md`: Vollständiges Karpathy-Wiki-Schema (`raw/`, `wiki/`, `index.md`, `log.md`, `Ingest` / `Query` / `Lint`, `[[Wikilinks]]`, Widerspruchs-Regel).
- `llm.py`: Anbieterunabhängiger OpenAI-kompatibler Client (Ollama inkl. `num_ctx`, LM Studio, Mistral, Gemini, OpenAI + `--mock`).
- `tools.py`: Kostenlose Online-Recherche (**OpenAlex**, **arXiv**, **Wikipedia** ohne Search-API-Key!), Sandbox (`raw/` unveränderlich, `wiki/` editierbar), `<<<UNTRUSTED_TEXT>>>`-Guardrail und deterministischer Graph-Check (`check_wiki_graph`).
- `verifier.py`: Isolierter **Literatur- & Quellen-Prüf-Subagent** mit leerem Gedächtnis und reinen Leserechten (*Least Privilege*, Antwort auf *Mata v. Avianca*).
- `agent.py`: ReAct-Schleife mit `max_steps`, Trace-Protokoll (`traces/*.jsonl`) und 4 Befehlen (`research`, `ingest`, `query`, `lint`).

## Schnellstart (ohne API-Key im Offline-Mock-Modus)
```bash
cd examples/wiki_research_agent
uv run agent.py --mock research "Wie reduzieren ReAct-Agenten Halluzinationen?"
uv run agent.py --mock lint
```

## Lokales Self-Hosting mit Ollama (100 % Datenschutz & IP-Schutz)
```bash
ollama pull qwen3:8b
OLLAMA_CONTEXT_LENGTH=32768 ollama serve
cp env.example .env   # Ollama-Block aktivieren
uv run agent.py research "Context Engineering in LLM Agents"
```

## Optional: Wiki bequem in Obsidian lesen (0 Lock-in!)
Da der Agent standardkonformes Markdown mit `[[Wikilinks]]` erzeugt, müssen Sie Obsidian im Code nicht einbinden: Öffnen Sie in [Obsidian](https://obsidian.md/) einfach den erzeugten Ordner `wiki/` über **„Ordner als Vault öffnen“**: sofort funktionieren alle Querverweise, Backlinks und die visuelle **Graph View**. Alternativ lesen Sie exakt dieselben Dateien direkt in VS Code oder jedem Texteditor.
