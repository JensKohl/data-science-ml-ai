"""Generate clean PyTorch Exercise and Solution notebooks for Lecture 10 (DE & EN).

Outputs (DE):
- notebooks/exercises/10_qwen3_einblick_pytorch.ipynb
- notebooks/solutions/10_qwen3_einblick_pytorch_loesung.ipynb

Outputs (EN):
- notebooks/en/exercises/10_qwen3_inspection_pytorch.ipynb
- notebooks/en/solutions/10_qwen3_inspection_pytorch_solution.ipynb
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def make_notebook_de(is_solution: bool) -> dict:
    cells = [
        md_cell(
            """
# Vorlesung 10: Röntgenblick in ein modernes Sprachmodell (`Qwen3-0.6B` in PyTorch)

**Kurs:** Einführung in Machine Learning & Künstliche Intelligenz (WS 26/27, Dr. Jens Kohl)  
**Modell & Lizenz:** `Qwen/Qwen3-0.6B-Base` und `Qwen/Qwen3-0.6B` (Apache-2.0-Lizenz, kein API-Key nötig)  
**Hardware:** Automatische 3-Stufen-Wahl (`cuda` für NVIDIA-GPU → `mps` für Apple Silicon ab M1 → `cpu`)

### Lernziele dieses Notebooks
1. **BPE-Tokenisierung messen:** Direkter Vergleich `GPT-2` vs. `GPT-4o` vs. `Qwen3` auf 7 gemeinfreien Klassikern der Weltliteratur (DE, EN, ES, ZH) und einem offenen deutschen Kontrollsatz.
2. **Self-Attention röntgen:** Echte kausal maskierte Aufmerksamkeitsgewichte aus `Qwen3-0.6B-Base` auslesen (*„Die Bank am Fluß“* vs. *„Die Bank lehnte den Kredit ab“*).
3. **Next-Token-Verteilung & Decoding steuern:** Memorierungs-Peak (*Shakespeare: Hamlet*) gegen offene Verteilung (*Kaffee-Satz*) unter Temperatur $T$ (inkl. $T = 0{,}0$ Greedy) und Top-$p$ (Nucleus Sampling) vergleichen.
4. **Pre-Training vs. Post-Training erleben:** Dieselbe Fachfrage an `Qwen3-0.6B-Base` (nur Pre-Training) vs. `Qwen3-0.6B` (Non-Thinking- und Thinking-Modus) stellen.
"""
        ),
        code_cell(
            """
# Lokal reproduzierbar mit uv: uv run --with transformers --with tiktoken --with torch --with matplotlib jupyter lab
# Optional in Google Colab: !uv pip install -q transformers tiktoken torch matplotlib

import math
import torch
import tiktoken
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

# 3-stufige Hardware-Beschleunigung (NVIDIA GPU -> Apple Silicon MPS ab M1 -> CPU)
if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"Aktives Rechengerät: {device}")
"""
        ),
        md_cell(
            """
## Teil 1: BPE-Tokenisierung im Sprachvergleich (`GPT-2` vs. `GPT-4o` vs. `Qwen3`)

Wir prüfen alle **7 gemeinfreien Klassiker** plus unseren **offenen deutschen Kontrollsatz** mit drei echten Tokenizern.
"""
        ),
        code_cell(
            """
enc_gpt2 = tiktoken.get_encoding("r50k_base")   # GPT-2 (2019, 50.257 Tokens)
enc_gpt4o = tiktoken.get_encoding("o200k_base") # GPT-4o (2024, 200.019 Tokens)
tok_qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")  # Qwen3 (2025, 151.936 Tokens)

tests = [
    ("DE: Kafka (Verwandlung)", "Als Gregor Samsa eines Morgens aus unruhigen Träumen erwachte, fand er sich in seinem Bett zu einem ungeheueren"),
    ("DE: Kafka (Proceß)",      "Jemand mußte Josef K. verleumdet haben, denn ohne daß er etwas Böses getan hätte, wurde er eines Morgens"),
    ("DE: Goethe (Faust I)",    "Habe nun, ach! Philosophie, Juristerei und Medizin, und leider auch"),
    ("EN: Shakespeare (Hamlet)","To be, or not to be, that is the"),
    ("EN: Dickens (Two Cities)","It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of"),
    ("ES: Cervantes (Quijote)", "En un lugar de la Mancha, de cuyo nombre no quiero"),
    ("ZH: Three Kingdoms",      "话说天下大势，分久必合，合久必"),
    ("DE: Kontrollsatz",        "Am ersten Tag im neuen Job war ich so nervös, daß ich aus Versehen meinen Kaffee über den"),
]

print(f"{'Testsatz':28s} | {'GPT-2':>5s} | {'GPT-4o':>6s} | {'Qwen3':>5s} | Faktor GPT-2/Qwen3")
print("-" * 72)
for name, text in tests:
    n_g2 = len(enc_gpt2.encode(text))
    n_g4 = len(enc_gpt4o.encode(text))
    n_q3 = len(tok_qwen.encode(text, add_special_tokens=False))
    print(f"{name:28s} | {n_g2:5d} | {n_g4:6d} | {n_q3:5d} | {n_g2/n_q3:5.2f}x")
"""
        ),
        md_cell(
            """
### Aufgabe 1 (Token-Zerlegung inspizieren)
Geben Sie die einzelnen Subword-Stücke für das chinesische Zitat (*Romance of the Three Kingdoms*) sowie das deutsche Kompositum `Donaudampfschifffahrtsgesellschaft` im `Qwen3`-Tokenizer aus.
"""
        ),
        code_cell(
            """
# LÖSUNG Aufgabe 1
for probe in ["话说天下大势，分久必合，合久必", "Donaudampfschifffahrtsgesellschaft"]:
    ids = tok_qwen.encode(probe, add_special_tokens=False)
    pieces = [tok_qwen.decode([i]) for i in ids]
    print(f"{probe} -> {len(pieces)} Tokens: {pieces}")
"""
            if is_solution
            else """
# TODO Aufgabe 1: Zerlegen Sie beide Texte mit tok_qwen.encode(..., add_special_tokens=False)
# und geben Sie die einzelnen dekodierten Token-Bausteine aus.
for probe in ["话说天下大势，分久必合，合久必", "Donaudampfschifffahrtsgesellschaft"]:
    pass
"""
        ),
        md_cell(
            """
## Teil 2: Architektur von `Qwen3-0.6B-Base` laden & Self-Attention röntgen

Mit `attn_implementation="eager"` gibt PyTorch bei `output_attentions=True` die exakten Attention-Matrizen aller 28 Schichten und 16 Query-Köpfe zurück.
"""
        ),
        code_cell(
            """
base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B-Base",
    dtype=torch.float32,
    attn_implementation="eager",
).to(device)
base_model.eval()

cfg = base_model.config
n_params = sum(p.numel() for p in base_model.parameters())
print(f"Gesamtparameter: {n_params:,}")
print(f"Schichten: {cfg.num_hidden_layers} | d_model: {cfg.hidden_size} | FFN (SwiGLU): {cfg.intermediate_size}")
print(f"GQA-Köpfe: {cfg.num_attention_heads} Query-Köpfe teilen sich {cfg.num_key_value_heads} KV-Köpfe (head_dim={cfg.head_dim})")
print(f"Vokabular: {cfg.vocab_size:,} | Kontextfenster: {cfg.max_position_embeddings:,} Tokens")
"""
        ),
        code_cell(
            """
def plot_attention(sentence: str, layer_idx: int = 16, head_idx: int = 0) -> None:
    ids = tok_qwen.encode(sentence, add_special_tokens=False)
    pieces = [tok_qwen.decode([i]).replace(" ", "·") for i in ids]
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = base_model(input_ids=inp, output_attentions=True)
    att = out.attentions[layer_idx][0, head_idx].float().cpu().numpy()
    masked = np.ma.masked_where(np.triu(np.ones_like(att, dtype=bool), k=1), att)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(color="#f1f5f9")
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=max(0.4, float(att[:, 1:].max())))
    ax.set_xticks(range(len(pieces)))
    ax.set_yticks(range(len(pieces)))
    ax.set_xticklabels(pieces, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(pieces, fontsize=8.5)
    ax.set_title(f"Qwen3-0.6B-Base Attention (Schicht {layer_idx+1}, Kopf {head_idx+1})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.show()

# Hinweis zu den Vorlesungs-Köpfen (0-indiziert = Schicht-1, Kopf-1):
#   Dickens (Parallelismus): layer_idx=19, head_idx=8 | Three Kingdoms: layer_idx=6, head_idx=11
#   Kafka Proceß (Satzklammer): layer_idx=21, head_idx=7 | Bank am Fluß: layer_idx=19, head_idx=12
plot_attention("Die Bank am Fluß war morsch, deshalb setzten wir uns nicht auf sie.", layer_idx=19, head_idx=12)
plot_attention("Die Bank lehnte den Kredit ab, deshalb wechselten wir das Konto.", layer_idx=7, head_idx=14)
"""
        ),
        md_cell(
            """
## Teil 3: Next-Token-Wahrscheinlichkeiten, Temperatur $T$ und Top-$p$ (Nucleus Sampling)

Vergleichen Sie den spitzen Memorierungs-Peak der Weltliteratur mit der breiten Verteilung des offenen Kontrollsatzes (auch bei $T = 0{,}0$ für exaktes Greedy Decoding).
"""
        ),
        code_cell(
            """
def inspect_next_token(prompt: str, temperature: float = 1.0, top_p: float = 0.85, top_k: int = 8):
    ids = tok_qwen.encode(prompt, add_special_tokens=False)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = base_model(input_ids=inp).logits[0, -1].float().cpu()
    if temperature <= 0.0:
        # Exaktes Greedy Decoding: 100 % auf dem argmax-Token
        probs = torch.zeros_like(logits)
        probs[int(torch.argmax(logits))] = 1.0
        t_lbl = "0.0 (Greedy)"
    else:
        probs = torch.softmax(logits / temperature, dim=-1)
        t_lbl = f"{temperature}"
    vals, idxs = torch.topk(probs, k=top_k)
    cum = 0.0
    print(f"Prompt: {prompt!r}  (T={t_lbl}, Top-p={top_p})")
    for rank, (p, tid) in enumerate(zip(vals.tolist(), idxs.tolist())):
        in_nucleus = (rank == 0) if temperature <= 0.0 else ((cum < top_p) or (rank == 0))
        cum += p
        marker = "AKTIV" if in_nucleus else "abgeschnitten"
        print(f"  {tok_qwen.decode([tid])!r:18s} | {p*100:5.1f} % | {marker}")
    print()

# 1. Memorierung (Shakespeare: Hamlet) vs. 2. Offener Kontrollsatz (Kaffee)
inspect_next_token(tests[3][1], temperature=1.0, top_p=0.85)
inspect_next_token(tests[-1][1], temperature=0.0, top_p=0.85)
inspect_next_token(tests[-1][1], temperature=0.25, top_p=0.85)
inspect_next_token(tests[-1][1], temperature=1.60, top_p=0.85)
"""
        ),
        md_cell(
            """
### Aufgabe 2 (Eigene Temperatur- & Weltliteratur-Prüfung)
Testen Sie Kafkas *Der Proceß* (`tests[1][1]`), Dickens (`tests[4][1]`) und *Romance of the Three Kingdoms* (`tests[6][1]`) sowie einen eigenen deutschen Satz Ihrer Wahl bei $T = 0{,}25$ und $T = 1{,}50$.
"""
        ),
        code_cell(
            """
# LÖSUNG Aufgabe 2
for idx in [1, 4, 6]:
    for temp_val in [0.25, 1.50]:
        inspect_next_token(tests[idx][1], temperature=temp_val, top_p=0.85, top_k=5)

eigener_satz = "Nach dem Abschluß der Vorlesung öffnete die Studentin ihren"
inspect_next_token(eigener_satz, temperature=0.25, top_p=0.85, top_k=6)
inspect_next_token(eigener_satz, temperature=1.50, top_p=0.85, top_k=6)
"""
            if is_solution
            else """
# TODO Aufgabe 2: Rufen Sie inspect_next_token() für tests[1][1], tests[4][1], tests[6][1]
# sowie einen eigenen deutschen Satz bei T=0.25 und T=1.50 auf.
"""
        ),
        md_cell(
            """
## Teil 4: Pre-Training vs. Post-Training (`Qwen3-0.6B-Base` vs. `Qwen3-0.6B`)

Wir stellen exakt dieselbe Fachfrage an das **Basismodell** (nur Next-Token-Pre-Training) und anschließend an das **feinabgestimmte Chat-/Reasoning-Modell** (`enable_thinking=False` vs. `enable_thinking=True`).
"""
        ),
        code_cell(
            """
frage = "Erkläre in zwei Sätzen, was Overfitting im Machine Learning ist."

# 1. Basismodell (nur Pre-Training: schreibt einfach Text weiter!)
inp_base = tok_qwen(frage, return_tensors="pt").to(device)
with torch.no_grad():
    out_base = base_model.generate(
        **inp_base,
        max_new_tokens=60,
        do_sample=False,
        pad_token_id=tok_qwen.eos_token_id,
    )
print("=== Qwen3-0.6B-Base (nur Pre-Training) ===")
print(tok_qwen.decode(out_base[0, inp_base["input_ids"].shape[1]:], skip_special_tokens=True))

# Basismodell aus dem Speicher freigeben
del base_model
if device.type == "mps":
    torch.mps.empty_cache()
elif device.type == "cuda":
    torch.cuda.empty_cache()

# 2. Post-Trained Modell (SFT + Alignment + Reasoning-RL)
inst_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
inst_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32).to(device)
inst_model.eval()

for think_flag, label in [(False, "Non-Thinking (Direktantwort)"), (True, "Thinking (mit Denkschritten)")]:
    chat_text = inst_tok.apply_chat_template(
        [{"role": "user", "content": frage}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=think_flag,
    )
    inp_inst = inst_tok([chat_text], return_tensors="pt").to(device)
    with torch.no_grad():
        out_inst = inst_model.generate(
            **inp_inst,
            max_new_tokens=320 if think_flag else 90,
            do_sample=False,
            pad_token_id=inst_tok.eos_token_id,
        )
    print(f"\\n=== Qwen3-0.6B: {label} ===")
    print(inst_tok.decode(out_inst[0, inp_inst["input_ids"].shape[1]:], skip_special_tokens=True))
"""
        ),
    ]
    return _wrap_nb(cells)


def make_notebook_en(is_solution: bool) -> dict:
    cells = [
        md_cell(
            """
# Lecture 10: Looking Inside a Modern Language Model (`Qwen3-0.6B` in PyTorch)

**Course:** Introduction to Machine Learning & Artificial Intelligence (Dr. Jens Kohl)  
**Models & License:** `Qwen/Qwen3-0.6B-Base` and `Qwen/Qwen3-0.6B` (Apache 2.0 license, no API key required)  
**Hardware:** Automatic 3-stage selection (`cuda` for NVIDIA GPU → `mps` for Apple Silicon M1+ → `cpu`)

### Learning Objectives of This Notebook
1. **Measure BPE tokenization:** Direct comparison of `GPT-2` vs. `GPT-4o` vs. `Qwen3` across 7 public-domain classics of world literature (DE, EN, ES, ZH) and an open German control sentence.
2. **Inspect Self-Attention:** Read out real causally masked attention weights from `Qwen3-0.6B-Base` (Dickens parallelism & *Romance of the Three Kingdoms* mirror pattern, plus word-sense disambiguation).
3. **Control next-token distributions & decoding:** Compare a sharp memorization peak (*Shakespeare: Hamlet*) against a broad open distribution (the coffee control sentence) under temperature $T$ (including $T = 0.0$ Greedy) and Top-$p$ (Nucleus Sampling).
4. **Experience Pre-Training vs. Post-Training live:** Send the exact same technical question to `Qwen3-0.6B-Base` (pre-training only) vs. `Qwen3-0.6B` (Non-Thinking and Thinking modes).
"""
        ),
        code_cell(
            """
# Reproducible locally with uv: uv run --with transformers --with tiktoken --with torch --with matplotlib jupyter lab
# Optional in Google Colab: !uv pip install -q transformers tiktoken torch matplotlib

import math
import torch
import tiktoken
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

# 3-stage hardware acceleration (NVIDIA GPU -> Apple Silicon MPS M1+ -> CPU)
if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"Active compute device: {device}")
"""
        ),
        md_cell(
            """
## Part 1: Cross-Language BPE Tokenization (`GPT-2` vs. `GPT-4o` vs. `Qwen3`)

We test all **7 public-domain classics** plus our **open German control sentence** using three real tokenizers (the German prompts use the exact verbatim strings from the lecture's empirical measurements).
"""
        ),
        code_cell(
            """
enc_gpt2 = tiktoken.get_encoding("r50k_base")   # GPT-2 (2019, 50,257 tokens)
enc_gpt4o = tiktoken.get_encoding("o200k_base") # GPT-4o (2024, 200,019 tokens)
tok_qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")  # Qwen3 (2025, 151,936 tokens)

# Exact verbatim multilingual benchmark prompts from Lecture 10 (Unicode escapes preserve original spelling)
tests = [
    ("DE: Kafka (Metamorphosis)", "Als Gregor Samsa eines Morgens aus unruhigen Tr\\u00e4umen erwachte, fand er sich in seinem Bett zu einem ungeheueren"),
    ("DE: Kafka (The Trial)",     "Jemand mu\\u00dfte Josef K. verleumdet haben, denn ohne da\\u00df er etwas B\\u00f6ses getan h\\u00e4tte, wurde er eines Morgens"),
    ("DE: Goethe (Faust I)",      "Habe nun, ach! Philosophie, Juristerei und Medizin, und leider auch"),
    ("EN: Shakespeare (Hamlet)",  "To be, or not to be, that is the"),
    ("EN: Dickens (Two Cities)",  "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of"),
    ("ES: Cervantes (Quixote)",   "En un lugar de la Mancha, de cuyo nombre no quiero"),
    ("ZH: Three Kingdoms",        "话说天下大势，分久必合，合久必"),
    ("DE: Control sentence",      "Am ersten Tag im neuen Job war ich so nerv\\u00f6s, da\\u00df ich aus Versehen meinen Kaffee \\u00fcber den"),
]

print(f"{'Test Prompt':28s} | {'GPT-2':>5s} | {'GPT-4o':>6s} | {'Qwen3':>5s} | Ratio GPT-2/Qwen3")
print("-" * 72)
for name, text in tests:
    n_g2 = len(enc_gpt2.encode(text))
    n_g4 = len(enc_gpt4o.encode(text))
    n_q3 = len(tok_qwen.encode(text, add_special_tokens=False))
    print(f"{name:28s} | {n_g2:5d} | {n_g4:6d} | {n_q3:5d} | {n_g2/n_q3:5.2f}x")
"""
        ),
        md_cell(
            """
### Exercise 1 (Inspect Subword Pieces)
Print the individual subword tokens produced by the `Qwen3` tokenizer for the Chinese quote (*Romance of the Three Kingdoms*) and the German compound word `Donaudampfschifffahrtsgesellschaft`.
"""
        ),
        code_cell(
            """
# SOLUTION Exercise 1
for probe in ["话说天下大势，分久必合，合久必", "Donaudampfschifffahrtsgesellschaft"]:
    ids = tok_qwen.encode(probe, add_special_tokens=False)
    pieces = [tok_qwen.decode([i]) for i in ids]
    print(f"{probe} -> {len(pieces)} tokens: {pieces}")
"""
            if is_solution
            else """
# TODO Exercise 1: Encode both strings with tok_qwen.encode(..., add_special_tokens=False)
# and print the decoded subword token pieces.
for probe in ["话说天下大势，分久必合，合久必", "Donaudampfschifffahrtsgesellschaft"]:
    pass
"""
        ),
        md_cell(
            """
## Part 2: Load `Qwen3-0.6B-Base` Architecture & Inspect Self-Attention

With `attn_implementation="eager"`, PyTorch returns the exact attention matrices across all 28 layers and 16 Query heads when `output_attentions=True` is set.
"""
        ),
        code_cell(
            """
base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B-Base",
    dtype=torch.float32,
    attn_implementation="eager",
).to(device)
base_model.eval()

cfg = base_model.config
n_params = sum(p.numel() for p in base_model.parameters())
print(f"Total parameters: {n_params:,}")
print(f"Layers: {cfg.num_hidden_layers} | d_model: {cfg.hidden_size} | FFN (SwiGLU): {cfg.intermediate_size}")
print(f"GQA heads: {cfg.num_attention_heads} Query heads share {cfg.num_key_value_heads} KV heads (head_dim={cfg.head_dim})")
print(f"Vocabulary: {cfg.vocab_size:,} | Context window: {cfg.max_position_embeddings:,} tokens")
"""
        ),
        code_cell(
            """
def plot_attention(sentence: str, layer_idx: int = 16, head_idx: int = 0) -> None:
    ids = tok_qwen.encode(sentence, add_special_tokens=False)
    pieces = [tok_qwen.decode([i]).replace(" ", "·") for i in ids]
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = base_model(input_ids=inp, output_attentions=True)
    att = out.attentions[layer_idx][0, head_idx].float().cpu().numpy()
    masked = np.ma.masked_where(np.triu(np.ones_like(att, dtype=bool), k=1), att)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(color="#f1f5f9")
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=max(0.4, float(att[:, 1:].max())))
    ax.set_xticks(range(len(pieces)))
    ax.set_yticks(range(len(pieces)))
    ax.set_xticklabels(pieces, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(pieces, fontsize=8.5)
    ax.set_title(f"Qwen3-0.6B-Base Attention (Layer {layer_idx+1}, Head {head_idx+1})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.show()

# Verified Lecture 10 heads (0-indexed = Layer-1, Head-1):
#   Dickens (parallelism): layer_idx=19, head_idx=8 | Three Kingdoms: layer_idx=6, head_idx=11
#   Kafka The Trial (verb bracket): layer_idx=21, head_idx=7
plot_attention(tests[4][1], layer_idx=19, head_idx=8)
plot_attention(tests[6][1], layer_idx=6, head_idx=11)
"""
        ),
        md_cell(
            """
## Part 3: Next-Token Probabilities, Temperature $T$, and Top-$p$ (Nucleus Sampling)

Compare the sharp memorization peak on world literature against the broad distribution on the open control sentence (including $T = 0.0$ for exact Greedy Decoding).
"""
        ),
        code_cell(
            """
def inspect_next_token(prompt: str, temperature: float = 1.0, top_p: float = 0.85, top_k: int = 8):
    ids = tok_qwen.encode(prompt, add_special_tokens=False)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = base_model(input_ids=inp).logits[0, -1].float().cpu()
    if temperature <= 0.0:
        # Exact Greedy Decoding: 100% on the argmax token
        probs = torch.zeros_like(logits)
        probs[int(torch.argmax(logits))] = 1.0
        t_lbl = "0.0 (Greedy)"
    else:
        probs = torch.softmax(logits / temperature, dim=-1)
        t_lbl = f"{temperature}"
    vals, idxs = torch.topk(probs, k=top_k)
    cum = 0.0
    print(f"Prompt: {prompt!r}  (T={t_lbl}, Top-p={top_p})")
    for rank, (p, tid) in enumerate(zip(vals.tolist(), idxs.tolist())):
        in_nucleus = (rank == 0) if temperature <= 0.0 else ((cum < top_p) or (rank == 0))
        cum += p
        marker = "ACTIVE" if in_nucleus else "pruned"
        print(f"  {tok_qwen.decode([tid])!r:18s} | {p*100:5.1f}% | {marker}")
    print()

# 1. Memorization (Shakespeare: Hamlet) vs. 2. Open control sentence (coffee)
inspect_next_token(tests[3][1], temperature=1.0, top_p=0.85)
inspect_next_token(tests[-1][1], temperature=0.0, top_p=0.85)
inspect_next_token(tests[-1][1], temperature=0.25, top_p=0.85)
inspect_next_token(tests[-1][1], temperature=1.60, top_p=0.85)
"""
        ),
        md_cell(
            """
### Exercise 2 (Temperature & World-Literature Test)
Test Kafka's *The Trial* (`tests[1][1]`), Dickens (`tests[4][1]`), and *Romance of the Three Kingdoms* (`tests[6][1]`), plus a custom sentence of your own at $T = 0.25$ and $T = 1.50$.
"""
        ),
        code_cell(
            """
# SOLUTION Exercise 2
for idx in [1, 4, 6]:
    for temp_val in [0.25, 1.50]:
        inspect_next_token(tests[idx][1], temperature=temp_val, top_p=0.85, top_k=5)

custom_sentence = "After the lecture ended, the student opened her"
inspect_next_token(custom_sentence, temperature=0.25, top_p=0.85, top_k=6)
inspect_next_token(custom_sentence, temperature=1.50, top_p=0.85, top_k=6)
"""
            if is_solution
            else """
# TODO Exercise 2: Call inspect_next_token() for tests[1][1], tests[4][1], tests[6][1],
# and a custom sentence of your choice at T=0.25 and T=1.50.
"""
        ),
        md_cell(
            """
## Part 4: Pre-Training vs. Post-Training (`Qwen3-0.6B-Base` vs. `Qwen3-0.6B`)

We send the exact same technical question to the **base model** (Next-Token Pre-Training only) and then to the **post-trained chat/reasoning model** (`enable_thinking=False` vs. `enable_thinking=True`). Try both the English question below and the lecture's original German question to observe how `Qwen3-0.6B` switches internally into English during Thinking mode!
"""
        ),
        code_cell(
            """
question = "Explain in two sentences what overfitting in machine learning is."

# 1. Base model (Pre-Training only: simply continues raw text!)
inp_base = tok_qwen(question, return_tensors="pt").to(device)
with torch.no_grad():
    out_base = base_model.generate(
        **inp_base,
        max_new_tokens=60,
        do_sample=False,
        pad_token_id=tok_qwen.eos_token_id,
    )
print("=== Qwen3-0.6B-Base (Pre-Training only) ===")
print(tok_qwen.decode(out_base[0, inp_base["input_ids"].shape[1]:], skip_special_tokens=True))

# Release base model from memory
del base_model
if device.type == "mps":
    torch.mps.empty_cache()
elif device.type == "cuda":
    torch.cuda.empty_cache()

# 2. Post-trained model (SFT + Alignment + Reasoning RL)
inst_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
inst_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32).to(device)
inst_model.eval()

for think_flag, label in [(False, "Non-Thinking (direct answer)"), (True, "Thinking (with reasoning trace)")]:
    chat_text = inst_tok.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=think_flag,
    )
    inp_inst = inst_tok([chat_text], return_tensors="pt").to(device)
    with torch.no_grad():
        out_inst = inst_model.generate(
            **inp_inst,
            max_new_tokens=320 if think_flag else 90,
            do_sample=False,
            pad_token_id=inst_tok.eos_token_id,
        )
    print(f"\\n=== Qwen3-0.6B: {label} ===")
    print(inst_tok.decode(out_inst[0, inp_inst["input_ids"].shape[1]:], skip_special_tokens=True))
"""
        ),
    ]
    return _wrap_nb(cells)


def _wrap_nb(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
            "ci": "gpu-or-api",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_lang(lang: str) -> None:
    if lang == "de":
        ex_path = ROOT / "notebooks" / "exercises" / "10_qwen3_einblick_pytorch.ipynb"
        sol_path = ROOT / "notebooks" / "solutions" / "10_qwen3_einblick_pytorch_loesung.ipynb"
        ex_nb, sol_nb = make_notebook_de(False), make_notebook_de(True)
    else:
        ex_path = ROOT / "notebooks" / "en" / "exercises" / "10_qwen3_inspection_pytorch.ipynb"
        sol_path = ROOT / "notebooks" / "en" / "solutions" / "10_qwen3_inspection_pytorch_solution.ipynb"
        ex_nb, sol_nb = make_notebook_en(False), make_notebook_en(True)

    ex_path.parent.mkdir(parents=True, exist_ok=True)
    sol_path.parent.mkdir(parents=True, exist_ok=True)
    ex_path.write_text(json.dumps(ex_nb, ensure_ascii=False, indent=2), encoding="utf-8")
    sol_path.write_text(json.dumps(sol_nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {ex_path} and {sol_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Lecture 10 PyTorch notebooks.")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]
    for lang in langs:
        build_lang(lang)


if __name__ == "__main__":
    main()
