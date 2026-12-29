"""Build lightweight, 100% offline interactive BPE free-text playground for Lecture 10 (Building Block 1).

Outputs (DE):
- web/public/marimo/10_bpe_freitext_demo/index.html
- slides/public/marimo/10_bpe_freitext_demo/index.html
- notebooks/marimo/10_bpe_freitext_demo.py

Outputs (EN):
- web/public/marimo/en/10_bpe_freetext_demo/index.html
- slides/public/marimo/en/10_bpe_freetext_demo/index.html
- notebooks/en/marimo/10_bpe_freetext_demo.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

HTML_DE = """<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Interaktive BPE-Freitext-Demo (Vorlesung 10)</title>
<style>
  :root {
    --petrol: #1f485b;
    --petrol-mid: #2c5f76;
    --teal: #2c7a6b;
    --amber: #b8732a;
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #d5dde3;
    --text: #1e293b;
    --muted: #64748b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 12px 14px;
    font-family: 'DM Sans', system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    font-size: 13.5px;
    line-height: 1.42;
  }
  .header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 10px;
  }
  .title { font-size: 15px; font-weight: 700; color: var(--petrol); }
  .presets { display: flex; flex-wrap: wrap; gap: 6px; }
  .btn {
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--petrol);
    padding: 4px 9px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: all .15s;
  }
  .btn:hover:not(:disabled) { background: #e6f0f5; border-color: var(--petrol-mid); }
  .btn:disabled { opacity: 0.42; cursor: not-allowed; }
  .step-btns { display: flex; align-items: center; gap: 4px; flex-wrap: nowrap; }
  .step-btn {
    border: 1px solid #94a3b8;
    background: #ffffff;
    color: var(--petrol);
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    transition: all .15s;
    white-space: nowrap;
  }
  .step-btn:hover:not(:disabled) { background: var(--petrol-mid); color: #ffffff; border-color: var(--petrol-mid); }
  .step-btn:disabled { opacity: 0.38; cursor: not-allowed; }
  textarea {
    width: 100%;
    min-height: 54px;
    padding: 8px 10px;
    border: 1.4px solid var(--border);
    border-radius: 8px;
    font-family: inherit;
    font-size: 13.5px;
    color: var(--text);
    background: #ffffff;
    resize: vertical;
  }
  textarea:focus { outline: none; border-color: var(--petrol-mid); }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px 14px;
    margin: 10px 0;
    padding: 9px 12px;
    background: #eef4f7;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
  }
  .slider-wrap { display: flex; align-items: center; gap: 8px; flex: 1 1 260px; }
  input[type=range] { flex: 1; accent-color: var(--petrol-mid); }
  .stat-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-bottom: 10px;
  }
  .stat {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 10px;
  }
  .stat .lbl { font-size: 11px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: .02em; }
  .stat .val { font-size: 16px; font-weight: 700; color: var(--petrol); margin-top: 2px; }
  .stat.teal .val { color: var(--teal); }
  .stat.amber .val { color: var(--amber); }
  .panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
    margin-bottom: 8px;
  }
  .panel-title { font-size: 12px; font-weight: 700; color: var(--petrol); margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }
  .chips { display: flex; flex-wrap: wrap; gap: 4px; }
  .chip {
    display: inline-block;
    padding: 2px 6px;
    border-radius: 5px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 12px;
    border: 1px solid rgba(31,72,91,.22);
    white-space: pre;
  }
  .c0 { background: #e6f0f5; color: #1f485b; }
  .c1 { background: #e6f4f0; color: #14532d; }
  .c2 { background: #fef3e4; color: #9a5b13; }
  .c3 { background: #eef2ff; color: #312e81; }
  .c4 { background: #f1f5f9; color: #334155; }
  .merges {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11.5px;
    color: #334155;
    max-height: 76px;
    overflow-y: auto;
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .merge-tag {
    background: #f1f8f6;
    border: 1px solid #b5ddd3;
    color: #14532d;
    padding: 1px 6px;
    border-radius: 4px;
  }
  .footer-note {
    font-size: 11.5px;
    color: var(--muted);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
    margin-top: 6px;
  }
  .footer-note a { color: var(--petrol-mid); font-weight: 600; text-decoration: none; }
  .footer-note a:hover { text-decoration: underline; }
</style>
</head>
<body>
  <div class="header">
    <div class="title">Interaktive BPE-Werkstatt: Eigener Text live von Zeichen zu Subwords</div>
    <div class="presets">
      <button class="btn" data-txt="Donaudampfschifffahrtsgesellschaft und Donaudampfschifffahrt">Kompositum (DE)</button>
      <button class="btn" data-txt="Der Hund beißt den Mann. Der Mann beißt den Hund.">Reihenfolge (DE)</button>
      <button class="btn" data-txt="It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of">Dickens (EN)</button>
      <button class="btn" data-txt="123456789 + 987654321 = 1111111110">Zahlen (Split)</button>
    </div>
  </div>

  <textarea id="inp" aria-label="Eigener Text für BPE-Tokenisierung">Der Hund beißt den Mann. Der Mann beißt den Hund. Die Bank am Fluß war morsch.</textarea>

  <div class="controls">
    <div class="slider-wrap">
      <label for="steps" style="font-weight:700;color:#1f485b;white-space:nowrap;">BPE-Merge-Schritte:</label>
      <input id="steps" type="range" min="0" max="20" value="8" />
      <strong id="stepVal" style="min-width:48px;text-align:right;color:#1f485b;">8 / 20</strong>
    </div>
    <div class="step-btns" aria-label="Schrittsteuerung">
      <button id="btnStart" class="step-btn" type="button" title="Auf 0 Merges zurücksetzen">⏮ 0</button>
      <button id="btnPrev" class="step-btn" type="button" title="1 Schritt zurück">◀ −1</button>
      <button id="btnNext" class="step-btn" type="button" title="1 Schritt vor">▶ +1</button>
      <button id="btnEnd" class="step-btn" type="button" title="Alle möglichen Merges anwenden">⏭ Ende</button>
    </div>
    <label style="font-size:12px;color:#334155;display:flex;align-items:center;gap:5px;cursor:pointer;">
      <input id="splitDigits" type="checkbox" checked />
      Ziffern einzeln halten (wie <code>Qwen3</code>)
    </label>
    <div style="flex-basis:100%;font-size:11.8px;color:#334155;margin-top:-2px;">
      <strong>Was ist ein BPE-Merge-Schritt?</strong> BPE sucht das aktuell häufigste benachbarte Token-Paar und verschmilzt es zu einem neuen Token (erst z. B. <code>'t'+'h' → 'th'</code>, später <code>'th'+'e' → 'the'</code>). Alte Tokens bleiben erhalten; das Training stoppt bei Zielgröße <em>V</em>.
    </div>
  </div>

  <div class="stat-row">
    <div class="stat amber">
      <div class="lbl">1. Einzelzeichen (0 Merges)</div>
      <div class="val" id="nChar">—</div>
    </div>
    <div class="stat teal">
      <div class="lbl">2. BPE-Subwords (aktuell)</div>
      <div class="val" id="nBpe">—</div>
    </div>
    <div class="stat">
      <div class="lbl">3. Ganze Wörter (naiv)</div>
      <div class="val" id="nWord">—</div>
    </div>
  </div>

  <div class="panel">
    <div class="panel-title">
      <span>Aktuelle BPE-Zerlegung (<code>·</code> = Leerzeichen)</span>
      <span id="ratioLbl" style="color:#2c7a6b;"></span>
    </div>
    <div id="chips" class="chips"></div>
  </div>

  <div class="panel">
    <div class="panel-title"><span>Angewandte BPE-Verschmelzungen (häufigstes Paar zuerst)</span></div>
    <div id="merges" class="merges"></div>
  </div>

  <div class="footer-note">
    <span>Zeigt das echte BPE-Prinzip direkt auf Ihrem Text (Pre-Tokenisierung + häufigstes Nachbarpaar verschmelzen).</span>
    <span>Für echte 100k–200k-Produktionsvokabulare: <a href="https://tiktokenizer.vercel.app/" target="_blank" rel="noopener noreferrer">tiktokenizer.vercel.app ↗</a></span>
  </div>

<script>
const inp = document.getElementById('inp');
const steps = document.getElementById('steps');
const stepVal = document.getElementById('stepVal');
const btnStart = document.getElementById('btnStart');
const btnPrev = document.getElementById('btnPrev');
const btnNext = document.getElementById('btnNext');
const btnEnd = document.getElementById('btnEnd');
const splitDigits = document.getElementById('splitDigits');
const nChar = document.getElementById('nChar');
const nBpe = document.getElementById('nBpe');
const nWord = document.getElementById('nWord');
const chipsEl = document.getElementById('chips');
const mergesEl = document.getElementById('merges');
const ratioLbl = document.getElementById('ratioLbl');

let currentMaxM = 0;

function preTokenize(text, keepDigitsSingle) {
  const pattern = keepDigitsSingle
    ? / ?[\\p{L}]+|[0-9]| ?[^\\s\\p{L}0-9]+|\\s+/gu
    : / ?[\\p{L}]+| ?[0-9]+| ?[^\\s\\p{L}0-9]+|\\s+/gu;
  return text.match(pattern) || [];
}

function runBpe(text, maxSteps, keepDigitsSingle) {
  const rawChunks = preTokenize(text, keepDigitsSingle);
  let seqs = rawChunks.map(ch => ({
    locked: keepDigitsSingle && /^[0-9]$/.test(ch),
    toks: Array.from(ch)
  }));
  const merges = [];
  for (let s = 0; s < maxSteps; s++) {
    const counts = new Map();
    for (const seq of seqs) {
      if (seq.locked) continue;
      for (let i = 0; i < seq.toks.length - 1; i++) {
        const key = seq.toks[i] + '\\u0000' + seq.toks[i + 1];
        counts.set(key, (counts.get(key) || 0) + 1);
      }
    }
    let bestKey = null, bestCount = 1;
    for (const [k, c] of counts.entries()) {
      if (c > bestCount) { bestCount = c; bestKey = k; }
    }
    if (!bestKey) break;
    const [a, b] = bestKey.split('\\u0000');
    const merged = a + b;
    merges.push({ step: s + 1, a, b, merged, count: bestCount });
    seqs = seqs.map(seq => {
      if (seq.locked) return seq;
      const out = [];
      for (let i = 0; i < seq.toks.length; i++) {
        if (i < seq.toks.length - 1 && seq.toks[i] === a && seq.toks[i + 1] === b) {
          out.push(merged);
          i++;
        } else {
          out.push(seq.toks[i]);
        }
      }
      return { locked: false, toks: out };
    });
  }
  const flat = [];
  for (const seq of seqs) for (const t of seq.toks) flat.push(t);
  return { flat, merges };
}

function fmt(s) { return s.replace(/ /g, '·').replace(/\\n/g, '↵'); }

function update() {
  const txt = inp.value || '';
  const chars = Array.from(txt).length;
  const words = (txt.trim().match(/\\S+/g) || []).length;
  const full = runBpe(txt, 35, splitDigits.checked);
  const maxM = Math.max(0, full.merges.length);
  currentMaxM = maxM;
  steps.max = String(Math.max(1, maxM));
  if (Number(steps.value) > maxM) steps.value = String(maxM);
  const curSteps = Math.min(Number(steps.value), maxM);
  stepVal.textContent = `${curSteps} / ${maxM}`;

  btnStart.disabled = curSteps <= 0;
  btnPrev.disabled = curSteps <= 0;
  btnNext.disabled = curSteps >= maxM;
  btnEnd.disabled = curSteps >= maxM;

  const res = runBpe(txt, curSteps, splitDigits.checked);
  nChar.textContent = `${chars} Tokens`;
  nBpe.textContent = `${res.flat.length} Tokens`;
  nWord.textContent = `${words} Wörter`;

  const saved = chars > 0 ? Math.round((1 - res.flat.length / chars) * 100) : 0;
  ratioLbl.textContent = chars > 0 ? `−${saved} % gegenüber Einzelzeichen` : '';

  chipsEl.innerHTML = '';
  res.flat.forEach((tok, idx) => {
    const span = document.createElement('span');
    span.className = 'chip c' + (idx % 5);
    span.textContent = fmt(tok);
    chipsEl.appendChild(span);
  });

  mergesEl.innerHTML = '';
  if (res.merges.length === 0) {
    mergesEl.innerHTML = '<span style="color:#64748b;">Regler nach rechts schieben oder „▶ +1“ klicken, um häufige Zeichenpaare schrittweise zu verschmelzen.</span>';
  } else {
    res.merges.forEach(m => {
      const tag = document.createElement('span');
      tag.className = 'merge-tag';
      tag.textContent = `#${m.step}: "${fmt(m.a)}"+"${fmt(m.b)}" → "${fmt(m.merged)}" (${m.count}×)`;
      mergesEl.appendChild(tag);
    });
  }
}

inp.addEventListener('input', update);
steps.addEventListener('input', update);
splitDigits.addEventListener('change', update);
btnStart.addEventListener('click', () => { steps.value = '0'; update(); });
btnPrev.addEventListener('click', () => { steps.value = String(Math.max(0, Number(steps.value) - 1)); update(); });
btnNext.addEventListener('click', () => { steps.value = String(Math.min(currentMaxM, Number(steps.value) + 1)); update(); });
btnEnd.addEventListener('click', () => { steps.value = String(currentMaxM); update(); });
document.querySelectorAll('.btn[data-txt]').forEach(b => {
  b.addEventListener('click', () => {
    inp.value = b.getAttribute('data-txt');
    steps.value = '10';
    update();
  });
});
update();
</script>
</body>
</html>
"""

HTML_EN = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Interactive BPE Free-Text Workshop (Lecture 10)</title>
<style>
  :root {
    --petrol: #1f485b;
    --petrol-mid: #2c5f76;
    --teal: #2c7a6b;
    --amber: #b8732a;
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #d5dde3;
    --text: #1e293b;
    --muted: #64748b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 12px 14px;
    font-family: 'DM Sans', system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    font-size: 13.5px;
    line-height: 1.42;
  }
  .header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 10px;
  }
  .title { font-size: 15px; font-weight: 700; color: var(--petrol); }
  .presets { display: flex; flex-wrap: wrap; gap: 6px; }
  .btn {
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--petrol);
    padding: 4px 9px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: all .15s;
  }
  .btn:hover:not(:disabled) { background: #e6f0f5; border-color: var(--petrol-mid); }
  .btn:disabled { opacity: 0.42; cursor: not-allowed; }
  .step-btns { display: flex; align-items: center; gap: 4px; flex-wrap: nowrap; }
  .step-btn {
    border: 1px solid #94a3b8;
    background: #ffffff;
    color: var(--petrol);
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    transition: all .15s;
    white-space: nowrap;
  }
  .step-btn:hover:not(:disabled) { background: var(--petrol-mid); color: #ffffff; border-color: var(--petrol-mid); }
  .step-btn:disabled { opacity: 0.38; cursor: not-allowed; }
  textarea {
    width: 100%;
    min-height: 54px;
    padding: 8px 10px;
    border: 1.4px solid var(--border);
    border-radius: 8px;
    font-family: inherit;
    font-size: 13.5px;
    color: var(--text);
    background: #ffffff;
    resize: vertical;
  }
  textarea:focus { outline: none; border-color: var(--petrol-mid); }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px 14px;
    margin: 10px 0;
    padding: 9px 12px;
    background: #eef4f7;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
  }
  .slider-wrap { display: flex; align-items: center; gap: 8px; flex: 1 1 260px; }
  input[type=range] { flex: 1; accent-color: var(--petrol-mid); }
  .stat-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-bottom: 10px;
  }
  .stat {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 10px;
  }
  .stat .lbl { font-size: 11px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: .02em; }
  .stat .val { font-size: 16px; font-weight: 700; color: var(--petrol); margin-top: 2px; }
  .stat.teal .val { color: var(--teal); }
  .stat.amber .val { color: var(--amber); }
  .panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
    margin-bottom: 8px;
  }
  .panel-title { font-size: 12px; font-weight: 700; color: var(--petrol); margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }
  .chips { display: flex; flex-wrap: wrap; gap: 4px; }
  .chip {
    display: inline-block;
    padding: 2px 6px;
    border-radius: 5px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 12px;
    border: 1px solid rgba(31,72,91,.22);
    white-space: pre;
  }
  .c0 { background: #e6f0f5; color: #1f485b; }
  .c1 { background: #e6f4f0; color: #14532d; }
  .c2 { background: #fef3e4; color: #9a5b13; }
  .c3 { background: #eef2ff; color: #312e81; }
  .c4 { background: #f1f5f9; color: #334155; }
  .merges {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11.5px;
    color: #334155;
    max-height: 76px;
    overflow-y: auto;
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .merge-tag {
    background: #f1f8f6;
    border: 1px solid #b5ddd3;
    color: #14532d;
    padding: 1px 6px;
    border-radius: 4px;
  }
  .footer-note {
    font-size: 11.5px;
    color: var(--muted);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
    margin-top: 6px;
  }
  .footer-note a { color: var(--petrol-mid); font-weight: 600; text-decoration: none; }
  .footer-note a:hover { text-decoration: underline; }
</style>
</head>
<body>
  <div class="header">
    <div class="title">Interactive BPE Workshop: Your Own Text Live from Characters to Subwords</div>
    <div class="presets">
      <button class="btn" data-txt="Donaudampfschifffahrtsgesellschaft und Donaudampfschifffahrt">Compound (DE)</button>
      <button class="btn" data-txt="The dog bites the man. The man bites the dog. The bank by the river was crumbling.">Word Order (EN)</button>
      <button class="btn" data-txt="It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of">Dickens (EN)</button>
      <button class="btn" data-txt="Artificial intelligence transforms education and research. / Die Wissenschaft und Forschung im deutschen Maschinenbau.">EN vs. DE</button>
      <button class="btn" data-txt="123456789 + 987654321 = 1111111110">Digits (Split)</button>
    </div>
  </div>

  <textarea id="inp" aria-label="Custom text for BPE tokenization">The dog bites the man. The man bites the dog. The bank by the river was crumbling.</textarea>

  <div class="controls">
    <div class="slider-wrap">
      <label for="steps" style="font-weight:700;color:#1f485b;white-space:nowrap;">BPE Merge Steps:</label>
      <input id="steps" type="range" min="0" max="20" value="8" />
      <strong id="stepVal" style="min-width:48px;text-align:right;color:#1f485b;">8 / 20</strong>
    </div>
    <div class="step-btns" aria-label="Step controls">
      <button id="btnStart" class="step-btn" type="button" title="Reset to 0 merges">⏮ 0</button>
      <button id="btnPrev" class="step-btn" type="button" title="Step back 1 merge">◀ −1</button>
      <button id="btnNext" class="step-btn" type="button" title="Step forward 1 merge">▶ +1</button>
      <button id="btnEnd" class="step-btn" type="button" title="Apply all possible merges">⏭ End</button>
    </div>
    <label style="font-size:12px;color:#334155;display:flex;align-items:center;gap:5px;cursor:pointer;">
      <input id="splitDigits" type="checkbox" checked />
      Keep digits separate (like <code>Qwen3</code>)
    </label>
    <div style="flex-basis:100%;font-size:11.8px;color:#334155;margin-top:-2px;">
      <strong>What is a BPE merge step?</strong> BPE finds the currently most frequent adjacent token pair and merges it into a new token (first e.g. <code>'t'+'h' → 'th'</code>, later <code>'th'+'e' → 'the'</code>). Older tokens stay in the vocabulary; training stops at target size <em>V</em>.
    </div>
  </div>

  <div class="stat-row">
    <div class="stat amber">
      <div class="lbl">1. Single Characters (0 Merges)</div>
      <div class="val" id="nChar">-</div>
    </div>
    <div class="stat teal">
      <div class="lbl">2. BPE Subwords (current)</div>
      <div class="val" id="nBpe">-</div>
    </div>
    <div class="stat">
      <div class="lbl">3. Whole Words (naive)</div>
      <div class="val" id="nWord">-</div>
    </div>
  </div>

  <div class="panel">
    <div class="panel-title">
      <span>Current BPE Tokenization (<code>·</code> = space)</span>
      <span id="ratioLbl" style="color:#2c7a6b;"></span>
    </div>
    <div id="chips" class="chips"></div>
  </div>

  <div class="panel">
    <div class="panel-title"><span>Applied BPE Merges (most frequent pair first)</span></div>
    <div id="merges" class="merges"></div>
  </div>

  <div class="footer-note">
    <span>Demonstrates the real BPE principle live on your own text (pre-tokenization + merging the most frequent adjacent pair).</span>
    <span>For real 100k–200k production vocabularies: <a href="https://tiktokenizer.vercel.app/" target="_blank" rel="noopener noreferrer">tiktokenizer.vercel.app ↗</a></span>
  </div>

<script>
const inp = document.getElementById('inp');
const steps = document.getElementById('steps');
const stepVal = document.getElementById('stepVal');
const btnStart = document.getElementById('btnStart');
const btnPrev = document.getElementById('btnPrev');
const btnNext = document.getElementById('btnNext');
const btnEnd = document.getElementById('btnEnd');
const splitDigits = document.getElementById('splitDigits');
const nChar = document.getElementById('nChar');
const nBpe = document.getElementById('nBpe');
const nWord = document.getElementById('nWord');
const chipsEl = document.getElementById('chips');
const mergesEl = document.getElementById('merges');
const ratioLbl = document.getElementById('ratioLbl');

let currentMaxM = 0;

function preTokenize(text, keepDigitsSingle) {
  const pattern = keepDigitsSingle
    ? / ?[\\p{L}]+|[0-9]| ?[^\\s\\p{L}0-9]+|\\s+/gu
    : / ?[\\p{L}]+| ?[0-9]+| ?[^\\s\\p{L}0-9]+|\\s+/gu;
  return text.match(pattern) || [];
}

function runBpe(text, maxSteps, keepDigitsSingle) {
  const rawChunks = preTokenize(text, keepDigitsSingle);
  let seqs = rawChunks.map(ch => ({
    locked: keepDigitsSingle && /^[0-9]$/.test(ch),
    toks: Array.from(ch)
  }));
  const merges = [];
  for (let s = 0; s < maxSteps; s++) {
    const counts = new Map();
    for (const seq of seqs) {
      if (seq.locked) continue;
      for (let i = 0; i < seq.toks.length - 1; i++) {
        const key = seq.toks[i] + '\\u0000' + seq.toks[i + 1];
        counts.set(key, (counts.get(key) || 0) + 1);
      }
    }
    let bestKey = null, bestCount = 1;
    for (const [k, c] of counts.entries()) {
      if (c > bestCount) { bestCount = c; bestKey = k; }
    }
    if (!bestKey) break;
    const [a, b] = bestKey.split('\\u0000');
    const merged = a + b;
    merges.push({ step: s + 1, a, b, merged, count: bestCount });
    seqs = seqs.map(seq => {
      if (seq.locked) return seq;
      const out = [];
      for (let i = 0; i < seq.toks.length; i++) {
        if (i < seq.toks.length - 1 && seq.toks[i] === a && seq.toks[i + 1] === b) {
          out.push(merged);
          i++;
        } else {
          out.push(seq.toks[i]);
        }
      }
      return { locked: false, toks: out };
    });
  }
  const flat = [];
  for (const seq of seqs) for (const t of seq.toks) flat.push(t);
  return { flat, merges };
}

function fmt(s) { return s.replace(/ /g, '·').replace(/\\n/g, '↵'); }

function update() {
  const txt = inp.value || '';
  const chars = Array.from(txt).length;
  const words = (txt.trim().match(/\\S+/g) || []).length;
  const full = runBpe(txt, 35, splitDigits.checked);
  const maxM = Math.max(0, full.merges.length);
  currentMaxM = maxM;
  steps.max = String(Math.max(1, maxM));
  if (Number(steps.value) > maxM) steps.value = String(maxM);
  const curSteps = Math.min(Number(steps.value), maxM);
  stepVal.textContent = `${curSteps} / ${maxM}`;

  btnStart.disabled = curSteps <= 0;
  btnPrev.disabled = curSteps <= 0;
  btnNext.disabled = curSteps >= maxM;
  btnEnd.disabled = curSteps >= maxM;

  const res = runBpe(txt, curSteps, splitDigits.checked);
  nChar.textContent = `${chars} tokens`;
  nBpe.textContent = `${res.flat.length} tokens`;
  nWord.textContent = `${words} words`;

  const saved = chars > 0 ? Math.round((1 - res.flat.length / chars) * 100) : 0;
  ratioLbl.textContent = chars > 0 ? `−${saved}% vs. single characters` : '';

  chipsEl.innerHTML = '';
  res.flat.forEach((tok, idx) => {
    const span = document.createElement('span');
    span.className = 'chip c' + (idx % 5);
    span.textContent = fmt(tok);
    chipsEl.appendChild(span);
  });

  mergesEl.innerHTML = '';
  if (res.merges.length === 0) {
    mergesEl.innerHTML = '<span style="color:#64748b;">Move the slider right or click "▶ +1" to merge frequent character pairs step by step.</span>';
  } else {
    res.merges.forEach(m => {
      const tag = document.createElement('span');
      tag.className = 'merge-tag';
      tag.textContent = `#${m.step}: "${fmt(m.a)}"+"${fmt(m.b)}" → "${fmt(m.merged)}" (${m.count}×)`;
      mergesEl.appendChild(tag);
    });
  }
}

inp.addEventListener('input', update);
steps.addEventListener('input', update);
splitDigits.addEventListener('change', update);
btnStart.addEventListener('click', () => { steps.value = '0'; update(); });
btnPrev.addEventListener('click', () => { steps.value = String(Math.max(0, Number(steps.value) - 1)); update(); });
btnNext.addEventListener('click', () => { steps.value = String(Math.min(currentMaxM, Number(steps.value) + 1)); update(); });
btnEnd.addEventListener('click', () => { steps.value = String(currentMaxM); update(); });
document.querySelectorAll('.btn[data-txt]').forEach(b => {
  b.addEventListener('click', () => {
    inp.value = b.getAttribute('data-txt');
    steps.value = '10';
    update();
  });
});
update();
</script>
</body>
</html>
"""

MARIMO_PY_DE = '''import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # Interaktive BPE-Freitext-Werkstatt (Vorlesung 10)
        Geben Sie einen beliebigen Text ein und beobachten Sie Schritt für Schritt, wie **Byte-Pair Encoding (BPE)**
        häufige Nachbarpaare zu Subword-Tokens verschmilzt.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    PRESETS = {
        "Reihenfolge & Bank (Standard)": "Der Hund beißt den Mann. Der Mann beißt den Hund. Die Bank am Fluß war morsch.",
        "Kompositum (DE)": "Donaudampfschifffahrtsgesellschaft und Donaudampfschifffahrt",
        "Dickens (EN)": "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of",
        "Zahlen (Split)": "123456789 + 987654321 = 1111111110",
    }
    preset_dd = mo.ui.dropdown(
        options=list(PRESETS.keys()),
        value="Reihenfolge & Bank (Standard)",
        label="Beispieltext",
    )
    split_digits = mo.ui.checkbox(value=True, label="Ziffern einzeln halten (wie Qwen3)")
    get_step, set_step = mo.state(8)
    return PRESETS, get_step, preset_dd, set_step, split_digits


@app.cell
def _(PRESETS, mo, preset_dd, split_digits):
    text_in = mo.ui.text_area(value=PRESETS[preset_dd.value], label="Eigener Text")
    mo.vstack([mo.hstack([preset_dd, split_digits]), text_in])
    return (text_in,)


@app.cell
def _(get_step, mo, set_step, split_digits, text_in):
    import re
    from collections import Counter

    def run_bpe(text: str, max_steps: int, keep_digits_single: bool):
        pat = (
            r" ?[^\\W\\d_]+|[0-9]| ?[^\\s\\w]+|\\s+"
            if keep_digits_single
            else r" ?[^\\W\\d_]+| ?[0-9]+| ?[^\\s\\w]+|\\s+"
        )
        raw_chunks = re.findall(pat, text)
        seqs = [
            (keep_digits_single and len(ch) == 1 and ch.isdigit(), list(ch))
            for ch in raw_chunks
        ]
        merges = []
        for step in range(max_steps):
            pair_counts = Counter()
            for locked, tok_list in seqs:
                if locked:
                    continue
                for i in range(len(tok_list) - 1):
                    pair_counts[(tok_list[i], tok_list[i + 1])] += 1
            if not pair_counts:
                break
            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break
            merged = best_pair[0] + best_pair[1]
            merges.append((step + 1, best_pair[0], best_pair[1], merged, best_count))
            new_seqs = []
            for locked, tok_list in seqs:
                if locked:
                    new_seqs.append((True, tok_list))
                    continue
                out = []
                i = 0
                while i < len(tok_list):
                    if i < len(tok_list) - 1 and (tok_list[i], tok_list[i + 1]) == best_pair:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(tok_list[i])
                        i += 1
                new_seqs.append((False, out))
            seqs = new_seqs
        flat = [tok for _, tok_list in seqs for tok in tok_list]
        return flat, merges

    text = text_in.value or ""
    _, full_merges = run_bpe(text, 35, split_digits.value)
    max_m = len(full_merges)
    cur_step = max(0, min(get_step(), max_m))

    btn_start = mo.ui.button(label="⏮ 0", on_click=lambda _: set_step(0))
    btn_prev = mo.ui.button(label="◀ −1", on_click=lambda _: set_step(max(0, cur_step - 1)))
    btn_next = mo.ui.button(label="▶ +1", on_click=lambda _: set_step(min(max_m, cur_step + 1)))
    btn_end = mo.ui.button(label="⏭ Ende", on_click=lambda _: set_step(max_m))
    merges_slider = mo.ui.slider(
        0,
        max(1, max_m),
        value=cur_step,
        label=f"BPE-Merge-Schritte ({cur_step} / {max_m})",
        on_change=lambda v: set_step(int(v)),
    )

    flat, merges = run_bpe(text, cur_step, split_digits.value)
    fmt_tok = lambda s: s.replace(" ", "·").replace("\\n", "↵")
    chips_md = " ".join(f"`{fmt_tok(t)}`" for t in flat)
    merges_md = (
        "\\n".join(
            f"- **#{s}:** `{fmt_tok(a)}` + `{fmt_tok(b)}` → `{fmt_tok(m)}` ({c}×)"
            for s, a, b, m, c in merges
        )
        if merges
        else "_Noch keine Verschmelzungen (Regler nach rechts schieben oder „▶ +1“ klicken)._"
    )
    saved = round((1 - len(flat) / max(len(text), 1)) * 100) if text else 0
    mo.vstack(
        [
            mo.hstack([merges_slider, btn_start, btn_prev, btn_next, btn_end]),
            mo.md(
                f"### Sichtbarer Output · BPE-Ergebnis\\n\\n"
                f"- **Einzelzeichen:** {len(text)} → **BPE-Tokens:** {len(flat)} (**−{saved} %**)\\n"
                f"- **Token-Chips (`·` = Leerzeichen):** {chips_md}\\n\\n"
                f"**Angewandte Merge-Schritte ({len(merges)} / {max_m}):**\\n{merges_md}"
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
'''

MARIMO_PY_EN = '''import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # Interactive BPE Free-Text Workshop (Lecture 10)
        Type any text and watch step by step how **Byte-Pair Encoding (BPE)** merges frequent adjacent pairs into subword tokens.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    PRESETS = {
        "Word Order & Bank (Default)": "The dog bites the man. The man bites the dog. The bank by the river was crumbling.",
        "German Compound (DE)": "Donaudampfschifffahrtsgesellschaft und Donaudampfschifffahrt",
        "EN vs. DE Comparison": "Artificial intelligence transforms education and research. / Die Wissenschaft und Forschung im deutschen Maschinenbau.",
        "Dickens (EN)": "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of",
        "Digits (Split)": "123456789 + 987654321 = 1111111110",
    }
    preset_dd = mo.ui.dropdown(
        options=list(PRESETS.keys()),
        value="Word Order & Bank (Default)",
        label="Sample text",
    )
    split_digits = mo.ui.checkbox(value=True, label="Keep digits separate (like Qwen3)")
    get_step, set_step = mo.state(8)
    return PRESETS, get_step, preset_dd, set_step, split_digits


@app.cell
def _(PRESETS, mo, preset_dd, split_digits):
    text_in = mo.ui.text_area(value=PRESETS[preset_dd.value], label="Custom text")
    mo.vstack([mo.hstack([preset_dd, split_digits]), text_in])
    return (text_in,)


@app.cell
def _(get_step, mo, set_step, split_digits, text_in):
    import re
    from collections import Counter

    def run_bpe(text: str, max_steps: int, keep_digits_single: bool):
        pat = (
            r" ?[^\\W\\d_]+|[0-9]| ?[^\\s\\w]+|\\s+"
            if keep_digits_single
            else r" ?[^\\W\\d_]+| ?[0-9]+| ?[^\\s\\w]+|\\s+"
        )
        raw_chunks = re.findall(pat, text)
        seqs = [
            (keep_digits_single and len(ch) == 1 and ch.isdigit(), list(ch))
            for ch in raw_chunks
        ]
        merges = []
        for step in range(max_steps):
            pair_counts = Counter()
            for locked, tok_list in seqs:
                if locked:
                    continue
                for i in range(len(tok_list) - 1):
                    pair_counts[(tok_list[i], tok_list[i + 1])] += 1
            if not pair_counts:
                break
            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break
            merged = best_pair[0] + best_pair[1]
            merges.append((step + 1, best_pair[0], best_pair[1], merged, best_count))
            new_seqs = []
            for locked, tok_list in seqs:
                if locked:
                    new_seqs.append((True, tok_list))
                    continue
                out = []
                i = 0
                while i < len(tok_list):
                    if i < len(tok_list) - 1 and (tok_list[i], tok_list[i + 1]) == best_pair:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(tok_list[i])
                        i += 1
                new_seqs.append((False, out))
            seqs = new_seqs
        flat = [tok for _, tok_list in seqs for tok in tok_list]
        return flat, merges

    text = text_in.value or ""
    _, full_merges = run_bpe(text, 35, split_digits.value)
    max_m = len(full_merges)
    cur_step = max(0, min(get_step(), max_m))

    btn_start = mo.ui.button(label="⏮ 0", on_click=lambda _: set_step(0))
    btn_prev = mo.ui.button(label="◀ −1", on_click=lambda _: set_step(max(0, cur_step - 1)))
    btn_next = mo.ui.button(label="▶ +1", on_click=lambda _: set_step(min(max_m, cur_step + 1)))
    btn_end = mo.ui.button(label="⏭ End", on_click=lambda _: set_step(max_m))
    merges_slider = mo.ui.slider(
        0,
        max(1, max_m),
        value=cur_step,
        label=f"BPE Merge Steps ({cur_step} / {max_m})",
        on_change=lambda v: set_step(int(v)),
    )

    flat, merges = run_bpe(text, cur_step, split_digits.value)
    fmt_tok = lambda s: s.replace(" ", "·").replace("\\n", "↵")
    chips_md = " ".join(f"`{fmt_tok(t)}`" for t in flat)
    merges_md = (
        "\\n".join(
            f"- **#{s}:** `{fmt_tok(a)}` + `{fmt_tok(b)}` → `{fmt_tok(m)}` ({c}×)"
            for s, a, b, m, c in merges
        )
        if merges
        else "_No merges applied yet (move the slider right or click '▶ +1')._"
    )
    saved = round((1 - len(flat) / max(len(text), 1)) * 100) if text else 0
    mo.vstack(
        [
            mo.hstack([merges_slider, btn_start, btn_prev, btn_next, btn_end]),
            mo.md(
                f"### Visible Output · BPE Result\\n\\n"
                f"- **Single characters:** {len(text)} → **BPE tokens:** {len(flat)} (**−{saved}%**)\\n"
                f"- **Token chips (`·` = space):** {chips_md}\\n\\n"
                f"**Applied merge steps ({len(merges)} / {max_m}):**\\n{merges_md}"
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
'''


def build_lang(lang: str) -> None:
    if lang == "de":
        html = HTML_DE
        py_src = MARIMO_PY_DE
        html_targets = [
            "web/public/marimo/10_bpe_freitext_demo/index.html",
            "slides/public/marimo/10_bpe_freitext_demo/index.html",
        ]
        py_target = "notebooks/marimo/10_bpe_freitext_demo.py"
    else:
        html = HTML_EN
        py_src = MARIMO_PY_EN
        html_targets = [
            "web/public/marimo/en/10_bpe_freetext_demo/index.html",
            "slides/public/marimo/en/10_bpe_freetext_demo/index.html",
        ]
        py_target = "notebooks/en/marimo/10_bpe_freetext_demo.py"

    for rel in html_targets:
        p = ROOT / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html, encoding="utf-8")
        print(f"Wrote {p}")
    mp = ROOT / py_target
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(py_src, encoding="utf-8")
    print(f"Wrote {mp}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Lecture 10 BPE free-text lab.")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]
    for lang in langs:
        build_lang(lang)


if __name__ == "__main__":
    main()
