"""Build lightweight, 100% offline interactive BPE free-text playground for Vorlesung 10 (Baustein 1).

Outputs:
- web/public/marimo/10_bpe_freitext_demo/index.html
- slides/public/marimo/10_bpe_freitext_demo/index.html
- notebooks/marimo/10_bpe_freitext_demo.py
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

HTML = """<!doctype html>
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
  .btn:hover { background: #e6f0f5; border-color: var(--petrol-mid); }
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
    gap: 14px;
    margin: 10px 0;
    padding: 8px 12px;
    background: #eef4f7;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
  }
  .slider-wrap { display: flex; align-items: center; gap: 8px; flex: 1 1 250px; }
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
    max-height: 70px;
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
    <label style="font-size:12px;color:#334155;display:flex;align-items:center;gap:5px;cursor:pointer;">
      <input id="splitDigits" type="checkbox" checked />
      Ziffern einzeln halten (wie <code>Qwen3</code>)
    </label>
    <div style="flex-basis:100%;font-size:11.8px;color:#334155;margin-top:-4px;">
      <strong>Was ist ein BPE-Merge-Schritt?</strong> BPE sucht das aktuell häufigste benachbarte Token-Paar und verschmilzt es zu einem neuen Token (erst z. B. <code>'t'+'h' → 'th'</code>, im nächsten Schritt <code>'th'+'e' → 'the'</code>). Alte Tokens bleiben erhalten; das Training stoppt bei Zielgröße <em>V</em>.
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
const splitDigits = document.getElementById('splitDigits');
const nChar = document.getElementById('nChar');
const nBpe = document.getElementById('nBpe');
const nWord = document.getElementById('nWord');
const chipsEl = document.getElementById('chips');
const mergesEl = document.getElementById('merges');
const ratioLbl = document.getElementById('ratioLbl');

function preTokenize(text, keepDigitsSingle) {
  // Split into word-like chunks (keeping leading space with following word, like GPT-2/Qwen3 BPE)
  const pattern = keepDigitsSingle
    ? / ?[\\p{L}]+|[0-9]| ?[^\\s\\p{L}0-9]+|\\s+/gu
    : / ?[\\p{L}]+| ?[0-9]+| ?[^\\s\\p{L}0-9]+|\\s+/gu;
  return text.match(pattern) || [];
}

function runBpe(text, maxSteps, keepDigitsSingle) {
  const rawChunks = preTokenize(text, keepDigitsSingle);
  // Represent each chunk as array of single characters (digits stay locked if keepDigitsSingle)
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
  // Determine max useful merges (cap at 35)
  const full = runBpe(txt, 35, splitDigits.checked);
  const maxM = Math.max(0, full.merges.length);
  steps.max = String(Math.max(1, maxM));
  if (Number(steps.value) > maxM) steps.value = String(maxM);
  const curSteps = Math.min(Number(steps.value), maxM);
  stepVal.textContent = `${curSteps} / ${maxM}`;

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
    mergesEl.innerHTML = '<span style="color:#64748b;">Regler nach rechts schieben, um häufige Zeichenpaare schrittweise zu verschmelzen.</span>';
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

MARIMO_PY = '''import marimo

__generated_with = "0.10.0"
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
    text_in = mo.ui.text_area(
        value="Der Hund beißt den Mann. Der Mann beißt den Hund. Die Bank am Fluß war morsch.",
        label="Eigener Text",
    )
    merges_slider = mo.ui.slider(0, 25, value=8, label="BPE-Merge-Schritte")
    mo.vstack([text_in, merges_slider])
    return merges_slider, text_in


if __name__ == "__main__":
    app.run()
'''


def main() -> None:
    for rel in [
        "web/public/marimo/10_bpe_freitext_demo/index.html",
        "slides/public/marimo/10_bpe_freitext_demo/index.html",
    ]:
        p = ROOT / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(HTML, encoding="utf-8")
        print(f"Wrote {p}")
    mp = ROOT / "notebooks/marimo/10_bpe_freitext_demo.py"
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(MARIMO_PY, encoding="utf-8")
    print(f"Wrote {mp}")


if __name__ == "__main__":
    main()
