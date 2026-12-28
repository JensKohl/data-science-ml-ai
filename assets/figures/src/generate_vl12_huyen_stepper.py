#!/usr/bin/env python3
"""
Erzeugt das interaktive 9-Stufen-Architektur-Widget (Chip Huyen, 2025 + Stufe 9 Agentic-Erweiterung)
fuer Vorlesung 12 mit Schritt-fuer-Schritt-Aufbau und Auto-Animation und synchronisiert es in:
  - web/public/marimo/12_huyen_architektur_stepper/index.html
  - slides/public/marimo/12_huyen_architektur_stepper/index.html
  - notebooks/marimo/12_huyen_architektur_stepper.py
  - web/public/notebooks/marimo/12_huyen_architektur_stepper.py
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

HTML = r'''<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Vorlesung 12: Skalierbare Architektur für Agenten (Stufen 1–8 + Stufe 9 Erweiterung)</title>
<style>
  :root {
    --bg: #f8fafc;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --petrol: #0f5c6e;
    --petrol-bg: #e8f3f6;
    --orange: #ea580c;
    --orange-bg: #fff7ed;
    --teal: #1a7a6d;
    --teal-bg: #e7f5f2;
    --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 12px;
    font-family: var(--sans);
    background: var(--bg);
    color: var(--ink);
    font-size: 14px;
    line-height: 1.48;
  }
  .shell {
    max-width: 1080px;
    margin: 0 auto;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.06);
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 10px 14px;
    background: #0f172a;
    color: #fff;
  }
  .step-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    align-items: center;
  }
  .step-pill {
    border: 1px solid rgba(255,255,255,0.22);
    background: rgba(255,255,255,0.08);
    color: #e2e8f0;
    padding: 6px 11px;
    border-radius: 8px;
    font-weight: 700;
    font-size: 12.5px;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .step-pill:hover { background: rgba(255,255,255,0.2); }
  .step-pill.active {
    background: var(--orange);
    border-color: #fdba74;
    color: #ffffff;
  }
  .ctrl-row {
    display: flex;
    gap: 6px;
    align-items: center;
  }
  .ctrl-btn {
    border: 1px solid rgba(255,255,255,0.25);
    background: rgba(255,255,255,0.1);
    color: #ffffff;
    padding: 6px 12px;
    border-radius: 8px;
    font-weight: 700;
    font-size: 12.5px;
    cursor: pointer;
  }
  .ctrl-btn:hover { background: rgba(255,255,255,0.22); }
  .ctrl-btn.primary { background: var(--petrol); border-color: #7db8c6; }
  .ctrl-btn.playing { background: var(--orange); border-color: #fdba74; }

  .stage {
    padding: 14px 16px 16px;
  }
  .img-wrap {
    border: 1px solid var(--border);
    border-radius: 10px;
    background: #ffffff;
    padding: 6px;
    text-align: center;
    margin-bottom: 12px;
  }
  .img-wrap img {
    max-width: 100%;
    height: auto;
    max-height: 410px;
    display: block;
    margin: 0 auto;
    border-radius: 6px;
  }
  .explain-grid {
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 12px;
  }
  @media (max-width: 600px) { .explain-grid { grid-template-columns: 1fr; } }
  .card {
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    background: #ffffff;
  }
  .card.highlight {
    border-color: #fdba74;
    background: var(--orange-bg);
  }
  .card h4 {
    margin: 0 0 6px;
    font-size: 13.5px;
    color: var(--petrol);
  }
  .card.highlight h4 { color: var(--orange); }
  .card ul {
    margin: 4px 0 0;
    padding-left: 18px;
    font-size: 13px;
  }
  .card li { margin-bottom: 5px; }
  .badge-src {
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 8px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px;
  }
</style>
</head>
<body>
<div class="shell">
  <div class="toolbar">
    <div class="step-pills" id="step-pills">
      <button class="step-pill active" data-step="1">1</button>
      <button class="step-pill" data-step="2">2</button>
      <button class="step-pill" data-step="3">3</button>
      <button class="step-pill" data-step="4">4</button>
      <button class="step-pill" data-step="5">5</button>
      <button class="step-pill" data-step="6">6</button>
      <button class="step-pill" data-step="7">7</button>
      <button class="step-pill" data-step="8">8</button>
      <button class="step-pill" data-step="9">9 (Erw.)</button>
    </div>
    <div class="ctrl-row">
      <button class="ctrl-btn" id="btn-prev">◀ Zurück</button>
      <button class="ctrl-btn primary" id="btn-next">Weiter ▶</button>
      <button class="ctrl-btn" id="btn-play">▶ Auto-Animation</button>
    </div>
  </div>
  <div class="stage">
    <div class="img-wrap">
      <img id="arch-img" src="../../diagrams/12-huyen-step1.drawio.svg" alt="Skalierbare Architektur Stufe 1" />
    </div>
    <div class="explain-grid">
      <div class="card highlight">
        <h4 id="step-title">Stufe 1 / 8: Einfachste Architektur</h4>
        <ul id="step-added"></ul>
      </div>
      <div class="card">
        <h4>Warum dieser Baustein? (Nutzen &amp; Trade-off)</h4>
        <ul id="step-why"></ul>
      </div>
    </div>
    <div class="badge-src">
      <span id="step-ref">In Anlehnung an Chip Huyen: „AI Engineering“ (2025), Abb. 10-1</span>
      <span>Orange umrahmt = in dieser Stufe neu hinzugekommener Baustein</span>
    </div>
  </div>
</div>

<script>
const STEPS = [
  {
    n: 1,
    title: 'Stufe 1 / 8: Einfachste Architektur (Startpunkt)',
    ref: 'In Anlehnung an Chip Huyen: „AI Engineering“ (2025), Abb. 10-1',
    added: [
      '<strong>Direkter Aufruf:</strong> Anfragen gehen ohne Zwischenschicht direkt vom Nutzer an eine Model API (LLM).',
      'Das Sprachmodell generiert reinen Text und sendet ihn unmittelbar an den Nutzer zurück.'
    ],
    why: [
      '<strong>Stärke:</strong> In wenigen Minuten als erster Prototyp gebaut.',
      '<strong>Grenze:</strong> Deckt fast keine Kunden- oder Betreiberanforderung ab (kein aktuelles Wissen, keine Sicherheit, keine Kostenkontrolle): deshalb bauen wir sie schrittweise aus!'
    ]
  },
  {
    n: 2,
    title: 'Stufe 2 / 8: Erweiterung des Kontexts (Context Construction)',
    ref: 'In Anlehnung an Chip Huyen: „AI Engineering“ (2025), Abb. 10-2',
    added: [
      '<strong>Context Construction:</strong> Integration persönlicher oder firmenspezifischer Daten (Dokumente, Tabellen, Chat-Historie, Wiki / Vektor-DB).',
      '<strong>Read-only Actions &amp; Datenbanken:</strong> Exakte Suche (100 % Gleichheit, z. B. SQL / grep) oder semantische Suche (Ähnlichkeit) sowie Websuche.'
    ],
    why: [
      '<strong>Nutzen:</strong> Qualitativ bessere Antworten, Personalisierung und aktuelles Wissen <strong>ohne Neutraining des LLMs</strong>.',
      '<strong>Pflicht:</strong> Zugriff auf persönliche Daten verlangt sofort Datenschutz, Zugriffsrechte und saubere Dokumentation.'
    ]
  },
  {
    n: 3,
    title: 'Stufe 3 / 8: Input- &amp; Output-Guardrails (+ Scoring)',
    ref: 'In Anlehnung an Chip Huyen: „AI Engineering“ (2025), Abb. 10-4',
    added: [
      '<strong>Input-Guardrails:</strong> Verhindern die Weitergabe privater Daten (PII-Anonymisierung) und blockieren schädliche Prompts (<em>Prompt Injection</em>).',
      '<strong>Output-Guardrails &amp; Scoring:</strong> Prüfen Format, Fakten und problematische Inhalte; bei kritischen Fällen erfolgt Eskalation an den Menschen (<em>Human-in-the-Loop</em>).'
    ],
    why: [
      '<strong>Nutzen:</strong> Deutlich höhere Zuverlässigkeit, Compliance und Risikominderung vor und nach dem Modell.',
      '<strong>Trade-off:</strong> Zusätzliche Prüfungen erhöhen die Latenz pro Anfrage leicht.'
    ]
  },
  {
    n: 4,
    title: 'Stufe 4 / 8: Model Gateway &amp; Model Routing',
    ref: 'In Anlehnung an Chip Huyen: „AI Engineering“ (2025), Abb. 10-7',
    added: [
      '<strong>Model Gateway:</strong> Einheitliche Schnittstelle zu verschiedenen Modellen, zentrale Zugriffskontrolle, API-Key-Verwaltung und Kostenlimits.',
      '<strong>Routing (Intent-Classifier):</strong> Ein kleines, schnelles ML-/LLM-Modell sagt voraus, was der Nutzer will, und wählt das passende Modell (oder fragt nach / lehnt ab).'
    ],
    why: [
      '<strong>Nutzen:</strong> Leichte Anfragen gehen an günstige, schnelle Modelle; nur komplexe Aufgaben nutzen teure Frontier-Modelle.',
      '<strong>Betrieb:</strong> Erleichtert Wartbarkeit, Anbieter-Wechsel und Ausfall-Fallback enorm.'
    ]
  },
  {
    n: 5,
    title: 'Stufe 5 / 8: Zwei-Stufen-Cache (Response + Retrieval)',
    ref: 'In Anlehnung an Chip Huyen: „AI Engineering“ (2025), Abb. 10-8',
    added: [
      '<strong>Response-Cache (Eingang):</strong> Prüft per <em>Exact Caching</em> (identisch) oder <em>Semantic Caching</em> (ähnlich), ob die Antwort schon vorliegt → direkte Rückgabe ohne LLM-Aufruf.',
      '<strong>Retrieval-Cache (Kontext):</strong> Speichert wiederkehrende Datenbank- und Suchergebnisse zwischen.'
    ],
    why: [
      '<strong>Nutzen:</strong> Senkt Latenz und Token-Kosten drastisch (Key &amp; Value werden nicht neu berechnet).',
      '<strong>Sicherheitsrisiko:</strong> Unbefugtes Auslesen oder fehlende Rechteprüfung im Cache gefährdet Vertraulichkeit und Integrität!'
    ]
  },
  {
    n: 6,
    title: 'Stufe 6 / 8: Agentische Fähigkeiten (Write Actions &amp; ReAct-Loop)',
    ref: 'In Anlehnung an Chip Huyen: „AI Engineering“ (2025), Abb. 10-10',
    added: [
      '<strong>Write Actions (hinter Output-Guardrails!):</strong> Dauerhafte Änderungen in der Umwelt (Bestellungen auslösen, E-Mails senden, DB-Updates) laufen erst nach strenger Prüfung.',
      '<strong>ReAct-Rückführungsschleife:</strong> Ergebnisse fließen zurück in die Kontext-Erstellung (<em>Reason → Act → Observe</em>), bis das Ziel oder <code>max_steps</code> erreicht ist.'
    ],
    why: [
      '<strong>Nutzen:</strong> Agenten führen komplexe Pläne eigenständig aus, korrigieren Tool-Fehler selbst und interagieren real mit der Umwelt.',
      '<strong>Sicherheits-Trennlinie:</strong> Read-only vor Input-Guardrails, kritische Write-Actions streng hinter Output-Guardrails &amp; Freigabe!'
    ]
  },
  {
    n: 7,
    title: 'Stufe 7 / 8: Monitoring, Logging &amp; Observability',
    ref: 'Erweiterung nach Chip Huyen: „AI Engineering“ (2025), Kap. 10',
    added: [
      '<strong>Umfassende Logs &amp; Traces (OpenTelemetry):</strong> Protokollieren Nutzeranfrage, Routing-Wahl, Tool-Aufrufe samt Parametern, Modell-Ausgabe und Endantwort.',
      '<strong>Aggregierte Metriken:</strong> Antwortlänge, Format-/Inhaltsfehler, Guardrail-Verletzungen, Gesprächsabbrüche und Token-Kosten.'
    ],
    why: [
      '<strong>Nutzen:</strong> Metriken zeigen frühzeitig, <em>daß</em> ein Problem entsteht; detaillierte Logs/Traces zeigen für die Ursachenanalyse genau <em>warum</em>.',
      '<strong>Praxisregel:</strong> Gerade zu Beginn umfassend loggen, um Optimierungspotentiale und Risiken sichtbar zu machen.'
    ]
  },
  {
    n: 8,
    title: 'Stufe 8 / 8: User-Feedback &amp; Data Flywheel',
    ref: 'Erweiterung nach Chip Huyen: „AI Engineering“ (2025), Kap. 10',
    added: [
      '<strong>Explizites Feedback:</strong> Direkte Bewertungen (Daumen hoch/runter), schriftliche Korrekturen und Beschwerden.',
      '<strong>Implizites Feedback:</strong> Verhalten des Nutzers auswerten (plötzlicher Abbruch, manueller Modellwechsel, sofortiges Neuformulieren desselben Prompts).'
    ],
    why: [
      '<strong>Nutzen:</strong> Schließt das <strong>Data Flywheel</strong>: Reale Fehler werden zu neuen Eval-Testfällen und verbessern Prompts, Skills und Personalisierung kontinuierlich.',
      '<strong>Anspruch:</strong> Kriterien für implizites Feedback sind schwerer zu definieren, liefern aber den größten automatisierten Datenstrom.'
    ]
  },
  {
    n: 9,
    title: 'Stufe 9 (Erweiterung 2025/2026): Moderne Agentic-Produktion',
    ref: 'Agentic-Erweiterung zu Huyen (2025): Rollenbasierte Zugriffskontrolle / OWASP (2025), Model Context Protocol / Agent2Agent (2024/2025) & Strukturelles Testen (Kohl et al., 2026) · Vertiefung in Fallbeispiel E2',
    added: [
      '<strong>Authentifizierung, rollenbasierte Zugriffskontrolle &amp; Cache-Isolation:</strong> Nutzerrollen, Prinzip der minimalen Rechte (<em>Least Privilege</em>) und strikte Mandanten-Trennung direkt vor Kontext-Aufbau und Cache (verhindert mandantenübergreifende Datenlecks).',
      '<strong>Sub-Agenten, Progressive Skills &amp; isolierte Werkzeug-Sandbox:</strong> Standardisierte Werkzeug-Anbindung über das <em>Model Context Protocol</em> (MCP), Agenten-Delegation über das <em>Agent2Agent</em>-Protokoll (A2A) und eine isolierte Ausführungs-Sandbox rund um <em>Write Actions</em>.',
      '<strong>Strukturelles Testen &amp; automatisierte Continuous-Integration-Evals (<code>pass^k</code>):</strong> Automatisierte Testpyramide (Unit-Tests → Integrationstests mit OpenTelemetry-Traces &amp; Mocking → End-to-End-Evals) als verbindliches Release-Gate.'
    ],
    why: [
      '<strong>Warum nötig?</strong> Chip Huyens 8 Stufen (Buch 2025) decken den Grund-Stack ab; Multi-Agenten, offene Protokolle und strukturelle Continuous-Integration-Tests sind seit 2025/2026 unverzichtbarer Produktionsstandard.',
      '<strong>Vertiefung:</strong> Die vollständige technische Umsetzung (Cloud vs. vLLM/Ollama, OWASP, Testpyramide &amp; OpenTelemetry-Mapping) finden Sie in <strong>Fallbeispiel E2</strong>!'
    ]
  }
];

const MAX_STEP = STEPS.length;
let current = 1;
let timer = null;

function render(stepNum) {
  current = stepNum;
  const s = STEPS[stepNum - 1];
  document.getElementById('arch-img').src = `../../diagrams/12-huyen-step${s.n}.drawio.svg`;
  document.getElementById('arch-img').alt = s.title;
  document.getElementById('step-title').innerHTML = s.title;
  document.getElementById('step-added').innerHTML = s.added.map(x => `<li>${x}</li>`).join('');
  document.getElementById('step-why').innerHTML = s.why.map(x => `<li>${x}</li>`).join('');
  document.getElementById('step-ref').textContent = s.ref;
  document.querySelectorAll('.step-pill').forEach(b => {
    b.classList.toggle('active', Number(b.dataset.step) === stepNum);
  });
}

function stopPlay() {
  if (timer) { clearInterval(timer); timer = null; }
  const btn = document.getElementById('btn-play');
  btn.textContent = '▶ Auto-Animation';
  btn.classList.remove('playing');
}

document.querySelectorAll('.step-pill').forEach(b => {
  b.addEventListener('click', () => { stopPlay(); render(Number(b.dataset.step)); });
});
document.getElementById('btn-prev').addEventListener('click', () => {
  stopPlay(); render(current > 1 ? current - 1 : MAX_STEP);
});
document.getElementById('btn-next').addEventListener('click', () => {
  stopPlay(); render(current < MAX_STEP ? current + 1 : 1);
});
document.getElementById('btn-play').addEventListener('click', () => {
  if (timer) { stopPlay(); return; }
  const btn = document.getElementById('btn-play');
  btn.textContent = '⏸ Pause';
  btn.classList.add('playing');
  if (current === MAX_STEP) render(1);
  timer = setInterval(() => {
    if (current < MAX_STEP) render(current + 1);
    else stopPlay();
  }, 2400);
});

render(1);
</script>
</body>
</html>
'''

MARIMO_NOTEBOOK = r'''import marimo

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
'''


def main() -> None:
    targets = [
        ROOT / "web" / "public" / "marimo" / "12_huyen_architektur_stepper" / "index.html",
        ROOT / "slides" / "public" / "marimo" / "12_huyen_architektur_stepper" / "index.html",
    ]
    for t in targets:
        t.parent.mkdir(parents=True, exist_ok=True)
        t.write_text(HTML, encoding="utf-8")
        print(f"Written: {t.relative_to(ROOT)}")

    for py_target in [
        ROOT / "notebooks" / "marimo" / "12_huyen_architektur_stepper.py",
        ROOT / "web" / "public" / "notebooks" / "marimo" / "12_huyen_architektur_stepper.py",
    ]:
        py_target.parent.mkdir(parents=True, exist_ok=True)
        py_target.write_text(MARIMO_NOTEBOOK, encoding="utf-8")
        print(f"Written: {py_target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
