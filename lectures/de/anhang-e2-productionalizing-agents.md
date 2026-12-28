---
id: "E2"
order: 19
act: 5
title: "Fallbeispiel E2: Productionalizing Agents End-to-End"
subtitle: "Vom Prototyp zur abgesicherten, skalierbaren Agenten-Architektur"
leitfrage: "Wie machen Sie aus einem lauffähigen LLM-Agenten ein datenschutzkonformes, abgesichertes, beobachtbares und meßbares, verläßliches Produktivsystem?"
duration: "Fallstudie (~20–25 Min)"
hasSlides: false
status: "ready"
---

## Übersicht und Relevanz

Ein funktionierender Agenten-Prototyp auf dem eigenen Laptop entsteht heute an einem Nachmittag. Der Schritt in den **produktiven Dauerbetrieb** ist jedoch eine ganz andere Disziplin: Dort entscheiden nicht clevere Prompts, sondern **Architektur-Stufen, die richtige Betriebsform (Cloud vs. Self-Hosting), harte Sicherheitsgrenzen, belastbare Evals (`pass^k`) und durchgängige Observability**.

Dieses Fallbeispiel nimmt den vollständig lauffähigen Open-Source-Agenten aus unserem Kurs-Repository, **`examples/wiki_research_agent/`** (Case Study I aus [Vorlesung 12](/12-agentic-ai/): 4 Python-Dateien + `AGENTS.md`, 0 externe Bibliotheken, startbar mit `uv`), und zeigt Schritt für Schritt, wie er zu einem belastbaren Produktivsystem reift. Alle Empfehlungen in diesem Kapitel sind gezielt gegen sechs maßgebliche **Standardwerke und Industriestandards** abgeglichen:

| Referenzwerk / Industriestandard | Geprüfte Leitprinzipien in diesem Kapitel |
|---|---|
| **Chip Huyen: *AI Engineering*** [@huyen2025aiengineering] | 8 schrittweise Ausbaustufen (plus moderne Agentic-Erweiterung Stufe 9), Model Gateway, Caching, Input-/Output-Guardrails, Feedback-Loop (*Data Flywheel*) |
| **Anthropic Engineering** [@anthropic2024agents; @anthropic2025context; @anthropic2026evals] | *Praxis-Eskalationsleiter* (Workflow vor autonomem Agenten), Kontext-Isolation gegen *Context Rot*, *Golden Path*, `pass@k` vs. `pass^k`, deterministische Grader + kalibrierte Richter-LLMs |
| **Strukturelles Testen von Agenten (Kohl et al.)** [@kohl2026structural; @cohn2010agile] | Test-Automatisierungspyramide aus dem Software Engineering (Unit → Integration → End-to-End, *Fail-Fast*), **OpenTelemetry-Traces**, **LLM-Mocking** & Trace-Assertions in *Continuous Integration / Continuous Delivery (CI/CD)* |
| **OWASP Top 10 for LLM Applications** [@owasp2025llm] & **Willison / Beurer-Kellner et al.** [@willison2025trifecta; @beurerkellner2025patterns] | Schutz gegen OWASP LLM01 (*Prompt Injection*), LLM02 (*Sensitive Information Disclosure*) und LLM06 (*Excessive Agency*); Aufbrechen des *Lethal Trifecta* |
| **OpenTelemetry GenAI Semantic Conventions** [@otel2025genai] | Herstellerneutrale Trace-/Span-Hierarchie (`gen_ai.chat`, `gen_ai.execute_tool`), Token-, Kosten- und Latenz-Telemetrie |
| **vLLM / PagedAttention (Kwon et al.)** [@kwon2023pagedattention] | Saubere Trennung zwischen lokalem 1-Nutzer-Betrieb (Ollama) und skaliertem Multi-User-GPU-Serving (*Continuous Batching* & *PagedAttention*) |

An den entscheidenden Praxis-Nahtstellen (Guardrails, Evals und manipulationssichere Evaluatoren) verknüpfen wir direkt auf den **Career Coach** [@kohl2026careercoach] sowie auf **`examples/tabular_autoresearch/`** aus [Vorlesung 12](/12-agentic-ai/).

> **Sofort lokal testbar (ohne API-Key im Offline-Mock-Modus):**
> ```bash
> cd examples/wiki_research_agent
> uv run agent.py --mock research "Wie reduzieren ReAct-Agenten Halluzinationen?"
> uv run agent.py --mock lint
> ```

---

## 1. Ausgangsbasis: `examples/wiki_research_agent/`

Bevor man ein System produktionsreif ausbaut, muß jede Verantwortlichkeit sauber getrennt sein. `examples/wiki_research_agent/` implementiert Andrej Karpathys `AGENTS.md`-LLM-Wiki-Muster [@karpathy2026llmwiki] in fünf schlanken Dateien (`AGENTS.md` + vier Python-Module):

| Datei | Verantwortung im Prototyp | Zentrale Produktions-Eigenschaft |
|---|---|---|
| **`AGENTS.md`** | Verhaltens- und Wiki-Schema (`raw/`, `wiki/sources/`, `concepts/`, `entities/`, `answers/`, `index.md`, `log.md`, `Ingest`/`Query`/`Lint`, Widerspruchs-Regel) | Versionierbare, menschenlesbare Spezifikation ohne Framework-Lock-in |
| **`llm.py`** | Modellanbieterunabhängiger OpenAI-kompatibler HTTP-Client (Cloud-Endpunkte, Ollama mit `num_ctx`, LM Studio, `--mock`) mit Retry-Backoff bei HTTP 429/5xx | Portabilität zwischen Cloud-API und lokalem Modell ohne Codeänderung |
| **`tools.py`** | 11 Werkzeuge (10 für den Hauptagenten + `verify_doi_openalex` exklusiv für den Verifier: OpenAlex, arXiv, Wikipedia, Datei-Ein-/Ausgabe, Graph-Prüfung), Pfad-Sandbox (`safe_path`), unveränderliches `raw/`, `<<<UNTRUSTED_TEXT>>>`-Kapselung | Deterministische Grenzen & Daten-/Instruktionstrennung |
| **`verifier.py`** | Isolierter Literatur-Prüf-Subagent mit leerem Gedächtnis, reinen Leserechten (`VERIFIER_TOOLS`) und deterministischem Vorab-Check (`deterministic_citation_audit`) | *Least Privilege* & Kontext-Isolation gegen Halluzinationen (*Mata v. Avianca* [@mata2023avianca]) |
| **`agent.py`** | ReAct-Schleife [@yao2023react] mit festem `max_steps`-Limit, JSON-Lines-Trace-Protokoll (JSONL, `traces/*.jsonl`) und vier Kommandozeilen-Befehlen (CLI: `research`, `ingest`, `query`, `lint`) | Kostenbremse & strukturierte Grund-Protokollierung |

---

## 2. Architektonischer Walkthrough entlang Chip Huyens 8 Stufen + Stufe 9

Chip Huyen beschreibt in *AI Engineering* [@huyen2025aiengineering] (vgl. den interaktiven 9-Stufen-Stepper in [Vorlesung 12](/12-agentic-ai/)) einen schrittweisen Reifegrad-Pfad statt vorzeitiger Überkomplexität. Abbildung 1 zeigt das vollständige Zielbild einschließlich der modernen Agentic-Erweiterung (**Stufe 9**); die anschließende Tabelle ordnet jeder Ausbaustufe exakt zu, was in `examples/wiki_research_agent/` bereits umgesetzt ist und welche Bausteine für den skalierten Produktivbetrieb hinzukommen:

![Zielarchitektur für produktive Agenten: Chip Huyens 8 Ausbaustufen plus Stufe 9 (Moderne Agentic-Erweiterung)](/diagrams/12-huyen-step9.drawio.svg)

*Abbildung 1: Vollständige Zielarchitektur für produktive Agentic-AI-Systeme auf Basis der 8 Ausbaustufen nach Chip Huyen [@huyen2025aiengineering], erweitert um Stufe 9 (Authentifizierung, rollenbasierte Zugriffskontrolle & Cache-Isolation, Sub-Agenten, Progressive Skills & isolierte Werkzeug-Sandbox mit Model Context Protocol / Agent2Agent sowie strukturelles Testen & automatisierte Continuous-Integration-Evals nach Kohl et al. [@kohl2026structural]).*

| Ausbaustufe | Bereits in `examples/wiki_research_agent/` umgesetzt | Ergänzung für Produktivbetrieb at Scale |
|---|---|---|
| **1. Einfachste Architektur (Basis-LLM)** | `AGENTS.md` + strukturierte Nutzeraufgabe über OpenAI-kompatibles `llm.py` | Prompt-Versionierung im Repo, erzwungene JSON-Ausgabeschemata (*Structured Outputs* [@willard2023guided]) |
| **2. Erweiterung des Kontexts (*Read-only*)** | Agentische Index-Suche (`wiki/index.md` → `read_file` / `search_wiki`) auf unveränderlichem `raw/` | Hybrid-Suche (BM25 + Vektor-Index + Reranker) ab tausenden Dokumenten ([Vorlesung 11](/11-generative-ai-praxis/)) |
| **3. Input- & Output-Guardrails (+ Scoring)** | `mark_untrusted()` (`<<<UNTRUSTED_TEXT>>>` + Injection-Muster-Warnung), `deterministic_citation_audit()` | Vorgeschalteter **Input-Guardrail** (Redaktion personenbezogener Daten / PII, *Personally Identifiable Information*, Jailbreak-Filter) und nachgeschalteter **Output-Guardrail** + *Human-in-the-Loop* |
| **4. Model Gateway & Model Routing** | Trennung `LLM_MODEL` vs. günstigeres `VERIFIER_MODEL`, Retry-Backoff bei HTTP 429/5xx | Zentrales **Model Gateway** (Intent-Routing, Fallback-Provider, API-Key-Verwaltung, Kostenkontingente pro Team) |
| **5. Zwei-Stufen-Caching (Response + Retrieval)** | Noch nicht umgesetzt | **Prompt Caching** (Key-Value- bzw. KV-Cache gegen quadratische $\propto k^2$-Kosten) + Exact/Semantic Response- & Retrieval-Cache |
| **6. Agentische Fähigkeiten (*Write Actions* & ReAct)** | ReAct-Schleife mit `@tool`-Registry, `safe_path`-Sandbox, schreibgeschütztem `raw/`, `max_steps` | Strikte Trennung *Read-only* vor Input-Guardrail vs. *Write Actions* hinter Output-Guardrail, Idempotenz-Schlüssel |
| **7. Monitoring, Logging & Observability** | Jede Ausführung schreibt einen strukturierten Trace nach `traces/*.jsonl` | **OpenTelemetry** (*GenAI Semantic Conventions* [@otel2025genai]) mit zentralem Dashboard, Latenz-/Kosten-Alarmen und PII-Redaktion (Abschnitt 6) |
| **8. User-Feedback & Data Flywheel** | `check_wiki_graph` (Orphans/defekte Links) + manuelle Korrektur | Explizites & implizites Nutzerfeedback speist kontinuierlich neue Gold-Testfälle (**Data Flywheel**) |
| **9. Moderne Agentic-Erweiterung (2025/2026)** | Isolierter Sub-Agent (`verifier.py`, leeres Gedächtnis, 4 Lese-Tools) + Offline-Mock-Lauf | **Authentifizierung, rollenbasierte Zugriffskontrolle & Cache-Isolation** (Mandantentrennung), **Model Context Protocol (MCP), Agent2Agent (A2A) & Werkzeug-Sandbox** [@mcp2024spec], **Testpyramide & Continuous-Integration-Evals (`pass^k`)** [@kohl2026structural] |

---

## 3. Betrieb, Skalierung & Datenschutz: Cloud-Plattform vs. Self-Hosting

In der Praxis begegnet man häufig dem Mißverständnis, Datenschutz erzwinge automatisch eigenes GPU-Self-Hosting, oder umgekehrt, ein lokal laufendes Ollama-Modell lasse sich einfach für tausende Mitarbeitende freischalten. Beides stimmt nicht. Für produktive Agenten müssen Sie klar zwischen **drei grundlegend verschiedenen Betriebsmodellen** unterscheiden:

| Betriebsmodell | Typische Plattformen / Stack | Datenschutz & Compliance | Skalierung & Betriebsaufwand | Wann ist es die richtige Wahl? |
|---|---|---|---|---|
| **Weg A: Managed Cloud-KI-Plattformen** *(Standard für Unternehmen)* | **AWS Bedrock** (`eu-central-1`), **Google Cloud Vertex AI** (`europe-west3`), **Azure AI Foundry** (EU) | Sehr hoch bei sauberem Vertrag: **EU-Datenresidenz**, *Zero Data Retention* (kein Training auf Kundendaten), isoliertes Firmennetz (*Private VPC*), DSGVO-Auftragsverarbeitungsvertrag (AVV), ISO/SOC2 | **Elastisches Autoscaling** für tausende parallele Nutzer; 0 GPU-Wartung, Bezahlung nach Token-Nutzung | **Standardwahl für fast alle Produktiv-Teams**, die hohe Qualität, Spitzenlasten und geringen Infrastrukturaufwand brauchen |
| **Weg B: 100&nbsp;% lokales Self-Hosting (Einzelplatz)** | **Ollama**, **LM Studio** auf eigenem Laptop / Workstation | **Maximal (100&nbsp;% lokal):** kein Byte verläßt das Gerät; 0&nbsp;€ API-Kosten; offline nutzbar | **Nur für 1 Nutzer (oder wenige parallele Anfragen)**; begrenzt durch Laptop-RAM bzw. Grafikspeicher (VRAM) | Persönliche Daten (Lebenslauf, Seminararbeit), Lehre, lokale Entwicklung & vertrauliche Einzel-Analysen |
| **Weg C: Dediziertes Enterprise-Self-Hosting (Cluster)** | **vLLM** (*PagedAttention* [@kwon2023pagedattention]) oder **SGLang** auf eigenem GPU-Cluster / Kubernetes | Volle physische Datenhoheit im eigenen Rechenzentrum (On-Premise / Air-Gapped) | Tausende Nutzer möglich durch **Continuous Batching** & Multi-GPU-Replikas, aber **hoher MLOps-Aufwand & Fixkosten** | Nur bei striktem Cloud-Verbot (Verschlußsachen, streng regulierte Kliniken/Behörden) oder sehr hohem, konstantem 24/7-Volumen |

**Warum ein einzelner Laptop mit Ollama nicht für tausende Nutzer taugt:**
Auf einem einzelnen Rechner verarbeitet Ollama Anfragen weitgehend seriell oder mit sehr begrenzter Parallelität; schon bei zehn gleichzeitigen Nutzern steigt die Wartezeit rapide an, und der KV-Cache füllt den gesamten Grafikspeicher. Produktives Self-Hosting at Scale erfordert deshalb spezialisierte Inferenz-Engines wie **vLLM** (Kwon et al. [@kwon2023pagedattention]), die den KV-Cache wie virtuellen Arbeitsspeicher in kleine Seiten zerlegen (**PagedAttention**, praktisch kein Verschnitt) und Anfragen dynamisch auf Token-Ebene bündeln (**Continuous Batching**, 2–4× höherer Durchsatz). Wenn Ihr Unternehmen kein dediziertes GPU-Infrastruktur-Team betreiben möchte und rechtlich eine zertifizierte EU-Cloud zulässig ist, ist **Weg A (AWS Bedrock / Google Cloud Vertex AI in einer EU-Region)** fast immer deutlich schneller, zuverlässiger und günstiger als Weg C.

### Praktischer Schnellstart für Weg B (100 % lokal auf Ihrem Rechner)

Für Lehre, eigene Forschungsnotizen oder Ihren privaten Lebenslauf wechseln Sie in `examples/wiki_research_agent/` ohne Codeänderung auf Ollama (`qwen3:8b`, empfohlen ab 16 GB RAM bzw. 8–12 GB VRAM) oder LM Studio (`http://localhost:1234/v1`). Entscheidend ist der **Kontext-Fix** (32.768 Tokens statt der stillen 4.096-Standardgrenze von Ollama) sowie ein ausreichendes `LLM_TIMEOUT`:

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

Anschließend genügt in `examples/wiki_research_agent/.env` derselbe Konfigurationsblock (bei Weg A tauschen Sie lediglich `LLM_BASE_URL`, `LLM_MODEL` und `LLM_API_KEY` gegen Ihren Firmen-Endpunkt bzw. Ihr Model Gateway aus):

```dotenv
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen3:8b
LLM_API_KEY=not-needed
LLM_NUM_CTX=32768
LLM_TIMEOUT=300
```

---

## 4. Agenten-Sicherheit: *Lethal Trifecta* & OWASP-Risiken aufbrechen

Sowohl die **OWASP Top 10 for LLM Applications** (insbesondere LLM01 *Prompt Injection*, LLM02 *Sensitive Information Disclosure* und LLM06 *Excessive Agency* [@owasp2025llm]) als auch Simon Willisons **Lethal Trifecta** [@willison2025trifecta] benennen dasselbe strukturelle Kernrisiko: Sobald ein Agent gleichzeitig **(1) Zugriff auf private Daten**, **(2) Kontakt mit unvertrauenswürdigen externen Inhalten** und **(3) die Fähigkeit zu externen Schreib- oder Kommunikationsaktionen** besitzt, kann eine versteckte **indirekte Prompt Injection** in einer Webseite oder E-Mail das System kapern [@beurerkellner2025patterns].

Wie schützt `examples/wiki_research_agent/` gegen dieses Dreieck?
1. **Säule 1 (Quellen-Integrität & Least Privilege):** `save_raw_source()` weigert sich, bestehende Dateien in `raw/` zu überschreiben; `verifier.py` erhält ausschließlich Lese-Tools.
2. **Säule 2 (Daten vs. Instruktion):** Externe Antworten von OpenAlex, arXiv und Wikipedia werden durch `mark_untrusted()` in `<<<UNTRUSTED_TEXT>>>`-Delimiter verpackt und gegen Injection-Muster geprüft.
3. **Säule 3 (Außenwirkung / *Excessive Agency*) kappen:** Der Agent darf keine E-Mails senden, keine fremden Webhooks aufrufen und keine Dateien außerhalb von `raw/` und `wiki/` anfassen (`safe_path()` blockiert Pfadausbrüche wie `../../.env`).

### Querverweis auf den Career Coach (VL 12): Warum Prompt-Regeln allein nie reichen

Im begleitenden Lehr-Repository **Career Coach** (`JensKohl/UseCase_LLMAgent_Teaching` [@kohl2026careercoach], vgl. [Vorlesung 12](/12-agentic-ai/), Case Study II) wird genau diese Lektion am Beispiel einer manipulierten deutschen Stellenanzeige (*Isarwerk Mobilität GmbH*) vorgeführt:
- **Ohne Guardrails** übernimmt das Modell versteckte Anweisungen aus der Stellenanzeige und schmuggelt erfundene Qualifikationen in den generierten Lebenslauf (`data/output/resume.html`).
- **Erst die Kombination mehrerer Schutzschichten (*Defence in Depth*):** Delimiter, Input-Scan, deterministischer Code-Faktenabgleich `verify_grounding()` gegen `master_cv.md` und menschliche Endkontrolle vor dem Versand stoppen den Angriff verläßlich. **Sicherheitsgrenzen gehören immer in deterministischen Code und Berechtigungssysteme, niemals bloß als Bitte in den System-Prompt.**

---

## 5. Systematisches Testen & Evals: Testpyramide, `pass^k` & schreibgeschützte Evaluatoren

### 5.1 Erst strukturell testen, dann End-to-End evaluieren (Test-Automatisierungspyramide)

In vielen Projekten werden Agenten sofort als Black-Box auf Akzeptanz-Ebene (End-to-End-Evals mit echtem LLM) geprüft. Das ist langsam, teuer und erschwert bei Fehlschlägen die Ursachenanalyse. Analog zum klassischen Software Engineering zeigen **Kohl et al.** [@kohl2026structural], daß die **Test-Automatisierungspyramide aus dem Software Engineering** (Cohn [@cohn2010agile]) mit **„Fail-Fast“-Strategie** direkt auf LLM-Agenten übertragbar ist (Abbildung 2): Höhere, teurere Schichten laufen in CI/CD erst dann, wenn alle unteren Schichten bestanden sind:

![Test-Automatisierungspyramide für LLM-basierte Agenten (Original-Abbildung Fig. 2 aus Kohl et al.)](/figures/anhang-e2-kohl-test-pyramid.png)

*Abbildung 2: Test-Automatisierungspyramide für LLM-basierte Agenten (Original-Abbildung Fig. 2 aus Kohl et al. [@kohl2026structural], in Anlehnung an Cohn [@cohn2010agile]; Wiedergabe zu Lehr- und Belegzwecken, § 51 UrhG).*

1. **Testen einzelner Komponenten des Agenten in Isolation (*Unit Tests*):** Unit-Tests prüfen die kleinsten testbaren Bestandteile eines Agenten isoliert mit verschiedenen Eingaben gegen ihre Spezifikation. Für deterministische Komponenten genügt der direkte Output-Vergleich; beim nicht-deterministischen LLM liefern **OpenTelemetry-Traces** Einblick in internes Verhalten und Interaktionen, die per automatisierter **Assertions** (`pytest` / `Expect`) gegen das erwartete Verhalten geprüft werden:
   - *Agent Core & Tools:* gültige Initialisierung/Konfiguration, Aufrufbarkeit und plausible Rückgaben (z. B. `search_events()`).
   - *Memory & Knowledge Base:* Lesen/Schreiben, Datenschutz-Trennung zwischen Nutzern, leere/fehlerhafte Anfragen und Aktualität neuer Daten.
   - *Textual Input & LLM:* Validierung gegen Prompt Injections sowie überlange/fehlerhafte Formate; plausible Antworten eines feinabgestimmten Modells.
2. **Zusammenspiel von Komponenten (*Integration Tests*):** Unter der Annahme bereits bestandener Unit-Tests decken Integrationstests gezielt Fehler auf, die erst aus der Kombination mehrerer Komponenten entstehen. Sobald das LLM oder verteilte Cloud-Komponenten beteiligt sind, prüfen **OpenTelemetry-Traces** mit automatisierten **Assertions** (`pytest` / `Expect`) das Soll- gegen das Ist-Verhalten:
   - *Typische Schnittstellen:* *Planning & Memory* (bleibt der Verlauf nach Neustart für Folgefragen erhalten?), *Planning & Knowledge Base* (werden die richtigen Daten abgerufen?), *Agent Core & Tools* (richtiges Tool mit exakten Parametern?) sowie die Interaktion zwischen Einzelagenten in Multi-Agenten-Systemen.
   - *Maßvolles LLM-Mocking:* Das Mocken des LLM sorgt für Reproduzierbarkeit, höhere Geschwindigkeit und niedrigere Token-Kosten (analog zum Mocken einer Datenbank), darf aber niemals *alle* beteiligten Komponenten gleichzeitig ersetzen, da sonst kein echter Einblick in ihre Integration mehr entsteht.
3. **Akzeptanz- und End-to-End-Tests des Agenten (*Acceptance Tests*):** Erst wenn alle Unit- und Integrationstests erfolgreich waren, wird der vollständige Agent End-to-End in seiner realen Zielumgebung (z. B. als Container in der Cloud per HTTPS/JSON oder Sprachschnittstelle) aus Endnutzersicht sowohl gegen nicht-funktionale (z. B. *Look and Feel*, Latenz) als auch gegen funktionale Anforderungen (meist mit Evals, siehe nächster Abschnitt) geprüft (*Validation*).

Strukturelle Tests (*Verifikation*) und End-to-End-Evals (*Validation*) decken unterschiedliche Fehlerklassen ab; erst ihre Kombination in einer CI/CD-Pipeline ermöglicht effiziente **Regressionstests** bei begrenzten Änderungen (an Prompt, Modell, Tools oder Daten), schnellere Ursachenanalyse (*Root Cause Analysis*), automatisiertes mehrsprachiges Testen sowie *Test-Driven Development (TDD)* aus realen Traces [@kohl2026structural].

### 5.2 End-to-End-Evals: `pass@k` vs. `pass^k` & drei Bewertungsstufen

Sobald Unit- und Integrationstests grün sind, messen End-to-End-Evals die stochastische Gesamtqualität im realen Lauf [@anthropic2026evals]. Bei einer Einzel-Erfolgswahrscheinlichkeit von $p = 0{,}85$ (85 %) gilt:
- **`pass@k` (mindestens 1 Erfolg in $k$ Versuchen):** $1 - (1 - p)^k$ ergibt bei $k = 3$ stolze 99,7 % (nützlich, wenn Mensch oder Compiler das beste Ergebnis auswählen).
- **`pass^k` (alle $k$ unabhängigen Läufe fehlerfrei):** $p^k$ sinkt bei $k = 3$ auf **61,4 %**, bei $k = 5$ auf **44,4 %**! Für produktive Prozesse ist `pass^k` maßgeblich.

Für die Bewertung oberhalb der Unit-/Integrationstests bewähren sich drei Stufen:
1. **Deterministische Code-Checks (0 Tokens, sofort in CI):** Prüfen z. B. Dateipfade, `[[Wikilinks]]` (`deterministic_citation_audit()`, `check_wiki_graph()`) oder Pflicht-Tools (wie `tests/evals.py` im **Career Coach** mit neun isolierten Aufgaben [@kohl2026careercoach]).
2. **Modellbasierte Prüfer (*LLM-as-a-Judge*) mit Kalibrierung:** Bewerten offene inhaltliche Kriterien nach fester Rubrik [@zheng2023judge], müssen wegen Positions-, Längen- und Einzel-Token-Anfälligkeit [@zhao2025onetoken] aber regelmäßig gegen menschliche Gold-Beispiele kalibriert werden.
3. **Schreibgeschützte Evaluatoren (Querverweis `examples/tabular_autoresearch/`):** Sobald ein Agent sich selbst optimiert (*Ebene-1-Selbstverbesserung*, [Vorlesung 12](/12-agentic-ai/)), muß der Evaluator unveränderlich bleiben (`prepare.py` read-only, Live-Protokolle `results.tsv`/`changes.md` in `.gitignore`, einmalig entsperrter `Hidden Test Vault` auf *UCI Default of Credit Card Clients* [@yeh2009credit; @yeh2009creditdataset]: `val_cost` 0,8523 → 0,5340, bestätigt mit `test_cost` 0,5772, −32,2 %).

---

## 6. Observability & Tracing: Von `traces/*.jsonl` zu OpenTelemetry

Bei klassischer Software genügt oft ein Blick in die Fehler-Logs (*„HTTP 500 in Zeile 42“*). Bei LLM-Agenten schlagen die teuersten und gefährlichsten Fehler dagegen **still bei HTTP 200** zu: Ein Agent dreht sechs unnötige Such-Schleifen, ruft ein Werkzeug mit halbrichtigen Argumenten auf, verliert nach Schritt 5 den System-Prompt oder halluziniert eine Quelle trotz grüner API-Antwort. Ohne durchgängige **Observability** (Beobachtbarkeit des gesamten Entscheidungsbaums) fliegen Sie im Betrieb blind.

### 6.1 Das Datenmodell: Session → Trace → Span

Der herstellerneutrale Industriestandard **OpenTelemetry (OTel)** mit seinen **Generative AI Semantic Conventions** [@otel2025genai] strukturiert jeden Agenten-Lauf in drei verschachtelte Ebenen:

1. **Session:** Eine zusammenhängende Nutzer-Sitzung über mehrere Dialogrunden hinweg (z. B. ein kompletter Recherche-Abend).
2. **Trace:** Ein einzelner End-to-End-Auftrag (z. B. `uv run agent.py research "..."`), eindeutig identifiziert durch eine `trace_id`.
3. **Span:** Jeder einzelne Teilschritt innerhalb des Traces mit Startzeit, Dauer, Eltern-Span (`parent_span_id`), Status und strukturierten Attributen (Abbildung 3): LLM-Aufruf (`gen_ai.chat`), Werkzeugausführung (`gen_ai.execute_tool`), Guardrail-Prüfung (`guardrail.*`) oder isolierter Sub-Agent (`subagent.verifier`).

![OpenTelemetry Trace-Waterfall eines Agenten-Laufs](/figures/anhang-e2-otel-trace-waterfall.png)

*Abbildung 3: Beispielhafte OpenTelemetry-Trace-Waterfall-Ansicht eines vollständigen `wiki_research_agent`-Laufs (zur Illustration). Jeder Balken entspricht einem Span mit eigener Latenz (inklusive *Time to First Token*, TTFT), Token-Bilanz und Guardrail-Status; Engpässe, Schleifen und der isolierte Verifier-Sub-Agent samt deterministischem Vorab-Check und DOI-Prüfung (`verify_doi_openalex`) werden sofort sichtbar. Eigene Darstellung nach den OpenTelemetry GenAI Semantic Conventions [@otel2025genai].*

### 6.2 Konkretes Mapping: `traces/*.jsonl` → OpenTelemetry-Attribute

In `examples/wiki_research_agent/agent.py` schreibt der Prototyp bereits alle Einzelschritte als JSON-Zeilen in `traces/<timestamp>_<mode>.jsonl`. Der Übergang in einen produktiven OTel-Stack erfordert keine Neukonstruktion der Agenten-Logik, sondern ein sauberes Mapping auf standardisierte `gen_ai.*`-Attribute [@otel2025genai]:

| Feld in `examples/wiki_research_agent` (`traces/*.jsonl`) | Standard-Attribut in OpenTelemetry (`gen_ai.*`) | Warum dieses Feld im Betrieb unverzichtbar ist |
|---|---|---|
| `mode` (`research` / `ingest` / `query` / `lint`) | `gen_ai.workflow.name` / Root-Span-Name | Trennt Kosten und Latenz sauber nach Anwendungsfall |
| `model` (`qwen3:8b`, `gemini-2.5-flash`) | `gen_ai.request.model` & `gen_ai.provider.name` | Ermöglicht A/B-Vergleiche und Modell-Migrationen |
| `prompt_tokens` / `completion_tokens` | `gen_ai.usage.input_tokens` / `gen_ai.usage.output_tokens` | Exakte Kostenrechnung pro Request & Aufspüren von Kontext-Explosionen |
| `tool_name` & `args` | Span `gen_ai.execute_tool` + `gen_ai.tool.name` | Zeigt, welche Werkzeuge langsam sind oder häufig fehlschlagen |
| `step` (`1..max_steps`) & `finish_reason` | `gen_ai.response.finish_reasons` (`stop`, `tool_calls`, `length`, `max_steps`) | Deckt Endlosschleifen (`max_steps`-Abbrüche) und Kontext-Überläufe auf |
| `verifier` (`status`: `BELEGT`/`UNBELEGT`, `passed_deterministic`) | Custom Eval-/Guardrail-Span-Attribute | Mißt Halluzinations- und Guardrail-Raten live im Produktivbetrieb |

### 6.3 Die vier Säulen produktiver Agenten-Observability

Für ein produktives Monitoring-Dashboard genügen keine bloßen Server-CPU-Werte. Überwachen Sie vier fachlich getrennte Signalgruppen:

1. **Latenz & Nutzererlebnis:** Trennen Sie **TTFT (*Time to First Token*, z. B. < 1 s)** bei Streaming-Antworten von der **Gesamt-Latenz (p50, p95, p99)**. Im Agenten-Betrieb bestimmen oft externe Tool-APIs oder mehrfache LLM-Runden p95, nicht die reine Token-Geschwindigkeit.
2. **Kosten & Token-Ökonomie:** Verfolgen Sie **Kosten je erfolgreichem Auftrag** (nicht nur je Einzel-Call!), durchschnittliche Schrittzahl $k$, Input-/Output-Verhältnis sowie die **Prompt-Cache-Hit-Rate**. Ein unbemerkter Bug, der den System-Prompt dynamisch verändert (z. B. ein Sekunden-Zeitstempel ganz oben), zerstört den gesamten KV-Cache und vervielfacht die Rechnung über Nacht.
3. **Technische Zuverlässigkeit:** Messen Sie **Tool-Fehlerraten** (HTTP 429/5xx, Timeouts), **Schema-/JSON-Parse-Fehler** bei Tool-Argumenten und den Anteil der Läufe, die wegen `max_steps` abgebrochen wurden.
4. **Qualität, Sicherheit & Drift:** Erfassen Sie **Guardrail-Auslösungen** (blockierte Prompt Injections, PII-Treffer, verhinderte Schreibaktionen), die **Verifier-Ablehnungsquote**, explizites Nutzerfeedback (Daumen hoch/runter, Korrekturen) sowie **Online-Stichproben-Evals** (z. B. 5 % aller Live-Traces werden asynchron durch den kalibrierten Eval-Prozeß geprüft, um stillen *Model Drift* nach einem Anbieter-Update frühzeitig zu erkennen).

### 6.4 Praktische Instrumentierung & Datenschutz-Warnung für Traces

Mit einem schlanken Wrapper rund um `llm.chat()` und `tools.run_tool()` senden Sie dieselben Ereignisse lokal an `traces/*.jsonl` **und** über den OpenTelemetry-Collector an Open-Source-Plattformen wie **Langfuse**, **Arize Phoenix** oder **Grafana Tempo** (ohne Hersteller-Bindung):

```python
import re
import time

# Pflicht-Filter VOR jedem Trace-Export: sensible Daten (PII) maskieren!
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
    """Erzeugt ein OTel-kompatibles Attribut-Paket für einen gen_ai.chat-Span."""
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

> **Datenschutz-Falle bei Observability (OWASP LLM02 [@owasp2025llm]):** Selbst wenn Ihr LLM datenschutzkonform in einer EU-Cloud oder lokal über Ollama läuft, entsteht sofort ein Datenleck, wenn eine Tracing-Bibliothek (SDK, *Software Development Kit*) ungefilterte Prompts, Kunden-E-Mails oder Lebensläufe an ein ungeschütztes US-Cloud-Dashboard (*Software as a Service*, SaaS) sendet! Konfigurieren Sie deshalb (1) **Opt-in für Payload-Logging** (in den OTel GenAI Conventions standardmäßig getrennt von Metadaten), (2) automatische **PII-Redaktion vor dem Export** und (3) bei sensiblen Daten ein **selbst gehostetes bzw. EU-basiertes Tracing-Backend** mit fester Löschfrist (*Retention Policy*).

---

## Go-Live-Checkliste für produktive Agenten

1. **Praxis-Eskalationsleiter geprüft:** Braucht die Aufgabe tatsächlich eine autonome ReAct-Schleife, oder genügt ein deterministischer Workflow mit 2–3 festen LLM-Aufrufen [@anthropic2024agents]?
2. **Passendes Betriebsmodell gewählt:** Managed EU-Cloud (AWS Bedrock / Vertex AI) für skalierte Teams, lokales Ollama/LM Studio für Einzelplatz-Privatsphäre, oder dediziertes vLLM-Cluster nur bei echtem Cloud-Verbot / Hochvolumen.
3. **Lethal Trifecta & OWASP LLM06 gebrochen:** Keine unkontrollierte Kombination aus privaten Daten, externem Web-Text und schreibender Außenwirkung; *Human-in-the-Loop* vor irreversiblen Aktionen.
4. **Hard Limits im Code erzwungen:** `max_steps`, HTTP-Timeout, Kostenbudget pro Request und Pfad-/Rechte-Sandbox.
5. **Testpyramide, Evals & OTel-Observability aktiv:** Unit- und Integrationstests (mit LLM-Mocking und Trace-Assertions nach *Fail-Fast* [@kohl2026structural]) laufen vor jedem Release in CI, `pass^k` ist auf End-to-End-Evals gemessen, alle Spans tragen `gen_ai.*`-Attribute und PII wird vor dem Trace-Export geschwärzt.

---

## Literatur und weitere Links

### Literaturverzeichnis

<!-- bibliography -->

### Direkt nutzbare Kurs-Projekte & Standard-Dokumentation

- **Wiki Research Multi-Agent (`uv`, 0 Dependencies):** `examples/wiki_research_agent/` und begleitendes Notebook [12_wiki_research_agent.ipynb](/notebooks/exercises/12_wiki_research_agent.ipynb) ([Lösung](/notebooks/solutions/12_wiki_research_agent_loesung.ipynb)).
- **Career Coach (6 Module, Guardrails & 9 Evals):** [`github.com/JensKohl/UseCase_LLMAgent_Teaching`](https://github.com/JensKohl/UseCase_LLMAgent_Teaching) [@kohl2026careercoach].
- **Tabular AutoResearch (3-Dateien-Schleife & Hidden Test Vault):** `examples/tabular_autoresearch/` (dokumentiert in [Vorlesung 12](/12-agentic-ai/)).
- **OpenTelemetry GenAI Semantic Conventions:** [opentelemetry.io/docs/specs/semconv/gen-ai](https://opentelemetry.io/docs/specs/semconv/gen-ai/) [@otel2025genai].
- **OWASP Top 10 for LLM Applications:** [genai.owasp.org/llm-top-10](https://genai.owasp.org/llm-top-10/) [@owasp2025llm].
