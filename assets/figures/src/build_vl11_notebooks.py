#!/usr/bin/env python3
"""
Erzeugt das Uebungs- und Loesungs-Notebook fuer Vorlesung 11 (DE & EN via --lang,
PyTorch mit 3-stufiger Hardware-Wahl cuda -> mps -> cpu fuer MacBook Air M-Serie, GPU und CPU):
  DE:
    - notebooks/exercises/11_grounding_und_diffusion_pytorch.ipynb
    - notebooks/solutions/11_grounding_und_diffusion_pytorch_loesung.ipynb
  EN:
    - notebooks/en/exercises/11_grounding_and_diffusion_pytorch.ipynb
    - notebooks/en/solutions/11_grounding_and_diffusion_pytorch_solution.ipynb
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in src.strip().splitlines()]}


def code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.strip().splitlines()],
    }


def make_notebook_en(is_solution: bool) -> dict:
    tag = "Reference Solution" if is_solution else "Exercise Notebook"
    cells = [
        md_cell(f"""# Lecture 11 ({tag}): Grounding Comparison & 2D Diffusion in PyTorch

In this notebook, you implement both practical pillars of **Lecture 11** hands-on in real code:
1. **Part A (Text Grounding without a Cloud Vector DB vs. Hybrid RAG):** On a folder of Markdown files (`lectures/en/01..10.md`), you compare **intact Markdown sections without chunking (`index.md` + keyword search)** against **rigid chunking + BM25/dense embeddings** and prepare grounded prompts for a local language model (`Qwen/Qwen3-0.6B`, `Temperature = 0`).
2. **Part B (Diffusion in Detail: Training AND Inference):** In PyTorch, you train a real compact **conditional 2D diffusion model (DDPM)** on the two-moons distribution (including **Classifier-Free Guidance** via 15% label dropout) and observe how the learned noise vector field forms and guides pure noise points in 50 steps into the chosen target shape.

> **Hardware note:** The code automatically selects `cuda` (NVIDIA GPU / Google Colab), then Apple Silicon `mps` (e.g. MacBook Air M-series), and falls back to `cpu` only if needed."""),
        code_cell("""import math
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

device = select_device()
print(f"PyTorch {torch.__version__} | Active device: {device}")"""),
        md_cell("""## Part A: 4-Way Grounding on Markdown Files (Chunk-Free vs. Chunking/BM25)

First, we load the lecture Markdown files (`lectures/en/01..10.md`): **once as intact, unsplit sections** (Markdown approach with `index.md`) and **once rigidly sliced into 200/450-character chunks** (classical RAG chunking).

*(Note: if you open this notebook outside the course repository in Google Colab, the fallback automatically creates 4 mini course Markdown sections in memory so every cell runs right away!)*"""),
        code_cell("""def load_course_sections():
    lec_dir = None
    for cand in [Path("../../../lectures/en"), Path("../../lectures/en"), Path("lectures/en")]:
        if cand.exists():
            lec_dir = cand
            break
    sections = []
    if lec_dir is not None:
        for i in range(1, 11):
            files = sorted(lec_dir.glob(f"{i:02d}-*.md"))
            if not files:
                continue
            raw = files[0].read_text(encoding="utf-8")
            raw = re.sub(r"^---[\\s\\S]*?---", "", raw, count=1)
            raw = re.sub(r":::slides?-only[\\s\\S]*?:::", "\\n", raw)
            parts = re.split(r"(?m)^(#{2,3}\\s+.+)$", raw)
            for k in range(1, len(parts), 2):
                head = parts[k].lstrip("#").strip()
                body = parts[k + 1].strip() if k + 1 < len(parts) else ""
                if len(body) > 150 and not head.lower().startswith(("references", "self-test")):
                    sections.append({"file": files[0].name, "heading": head, "text": body})
    if not sections:
        sections = [
            {"file": "06-model-evaluation.md", "heading": "Bank Marketing Profit Curve", "text": "At decision threshold τ* = 0.125, total profit rises to +€54,384 instead of +€22,984 at τ = 0.50."},
            {"file": "08-computer-vision-cnn.md", "heading": "NIH Malaria PyTorch Comparison", "text": "Phase-2 fine-tuning with MobileNetV2 achieves 96.5% test accuracy and 0.992 ROC-AUC on unseen patient smears."},
            {"file": "09-explainable-ai-fairness.md", "heading": "EU AI Act 2026 Digital Omnibus", "text": "Under the Digital Omnibus on AI (Regulation (EU) 2026/1744), the new Art. 4a replaces the repealed Art. 10(5) for bias detection."},
            {"file": "10-sequences-transformers-llms.md", "heading": "Qwen3-0.6B Architecture", "text": "Qwen3-0.6B has exactly 596,049,920 parameters, 28 Transformer blocks, and GQA with 16 query heads and 8 KV heads."},
        ]
    return sections

sections = load_course_sections()
print(f"Loaded Markdown sections (no chunking): {len(sections)}")
for s in sections[:4]:
    print(f"  - {s['file']} | {s['heading']} ({len(s['text'])} chars)")"""),
        md_cell("""### Exercise A.1: Chunk-Free Retrieval (`index.md` + Keyword Search) vs. Rigid Chunking

Using a real 2026 course question, compare what an **intact Markdown section** returns versus a short **200-character chunk**."""),
        code_cell(
            """def make_chunks(sections, chunk_size=200, overlap=30):
    chunks = []
    step = max(chunk_size - overlap, 50)
    for s in sections:
        full = f"{s['heading']}\\n{s['text']}"
        for pos in range(0, len(full), step):
            piece = full[pos:pos + chunk_size].strip()
            if len(piece) > 60:
                chunks.append({"file": s["file"], "heading": s["heading"], "text": piece})
            if pos + chunk_size >= len(full):
                break
    return chunks

def simple_grep_score(query: str, text: str) -> float:
    toks = [t for t in re.findall(r"[a-z0-9.,/]+", query.lower()) if len(t) > 2]
    low = text.lower()
    return sum(min(low.count(t), 4) for t in toks)

query = "Which new article replaces the repealed Art. 10(5) under Regulation (EU) 2026/1744?"
top_sec = max(sections, key=lambda s: simple_grep_score(query, s["heading"] + " " + s["text"]))
chunks_200 = make_chunks(sections, chunk_size=200, overlap=30)
top_chunk = max(chunks_200, key=lambda c: simple_grep_score(query, c["text"]))

print("=== Chunk-Free Markdown (Intact Section) ===")
print(f"Source: {top_sec['file']} | {top_sec['heading']} ({len(top_sec['text'])} chars)")
print(top_sec["text"][:420], "...\\n")

print("=== Rigid Chunking (200 chars) ===")
print(f"Source: {top_chunk['file']} | {top_chunk['heading']} ({len(top_chunk['text'])} chars)")
print(top_chunk["text"])"""
            if is_solution
            else """def make_chunks(sections, chunk_size=200, overlap=30):
    chunks = []
    step = max(chunk_size - overlap, 50)
    for s in sections:
        full = f"{s['heading']}\\n{s['text']}"
        for pos in range(0, len(full), step):
            piece = full[pos:pos + chunk_size].strip()
            if len(piece) > 60:
                chunks.append({"file": s["file"], "heading": s["heading"], "text": piece})
            if pos + chunk_size >= len(full):
                break
    return chunks

def simple_grep_score(query: str, text: str) -> float:
    # TODO: Split query into lowercase tokens (>2 chars) and sum capped counts in text.lower()
    raise NotImplementedError("Please implement the simple keyword scoring function.")

query = "Which new article replaces the repealed Art. 10(5) under Regulation (EU) 2026/1744?"
# TODO: Compare the top intact Markdown section against the top 200-character chunk!"""
        ),
        md_cell("""### Exercise A.2 (Optional with Local `Qwen3-0.6B`): Bare LLM vs. Grounded Prompt with `<source>` Delimiters

The next cell builds the exact same **Boundaries prompt** from Lecture 11. If `transformers` and `Qwen/Qwen3-0.6B` are available locally, you can observe the live difference between hallucination at `T = 0` and a source-faithful answer!"""),
        code_cell("""def build_grounded_prompt(question: str, context: str) -> str:
    return (
        "<source>\\n"
        f"{context}\\n"
        "</source>\\n\\n"
        f"Question: {question}\\n"
        "Rule: Use exclusively facts from <source> and cite the source file. "
        "If the answer is missing, reply: 'Not contained in the context.'"
    )

print(build_grounded_prompt(
    "In which lecture hall does the Summer 2027 oral re-exam take place?",
    "(No matching section in the course notes)"
))"""),
        md_cell("""---
## Part B: Diffusion from Scratch: Training AND Inference of a 2D DDPM in PyTorch

Now experience all phases of a diffusion model directly in code:
1. **Forward process (training):** A clean data point $x_0$ is mixed with Gaussian noise $\\varepsilon$ in one closed-form step: $x_t = \\sqrt{\\bar{\\alpha}_t}\\,x_0 + \\sqrt{1 - \\bar{\\alpha}_t}\\,\\varepsilon$.
2. **Training with MSE loss:** A compact MLP predicts the added noise $\\hat{\\varepsilon}_\\theta(x_t, t, c)$ with **15% label dropout** so it learns **Classifier-Free Guidance (CFG)**!
3. **Reverse process (inference):** Start from pure noise $x_T \\sim \\mathcal{N}(0, I)$ and step backward 50 times into the requested class (upper or lower moon)."""),
        code_cell("""torch.manual_seed(42)
np.random.seed(42)

def make_two_moons(n_per_class: int = 800, noise: float = 0.055):
    rng = np.random.default_rng(42)
    t0 = rng.uniform(0, np.pi, n_per_class)
    x0 = np.stack([np.cos(t0) - 0.5, np.sin(t0) - 0.25], axis=1)
    t1 = rng.uniform(0, np.pi, n_per_class)
    x1 = np.stack([1.0 - np.cos(t1) - 0.5, 0.5 - np.sin(t1) - 0.25], axis=1)
    x = np.concatenate([x0, x1], axis=0) + rng.normal(0, noise, (2 * n_per_class, 2))
    x = (x / np.std(x, axis=0, keepdims=True) * 0.95).astype(np.float32)
    y = np.concatenate([np.zeros(n_per_class, dtype=np.int64), np.ones(n_per_class, dtype=np.int64)])
    return x, y

T_STEPS = 50
ts = np.linspace(0.0, 1.0, T_STEPS + 1)
f = np.cos(((ts + 0.008) / 1.008) * (np.pi / 2.0)) ** 2
ab_all = np.clip(f / f[0], 1e-4, 0.9999)
betas = torch.tensor(np.clip(1.0 - ab_all[1:] / ab_all[:-1], 1e-4, 0.999), dtype=torch.float32, device=device)
alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

x_np, y_np = make_two_moons()
x_all = torch.from_numpy(x_np).to(device)
y_all = torch.from_numpy(y_np).to(device)
print(f"Training data: {x_all.shape} | Schedule T = {T_STEPS} | ᾱ_0 = {alpha_bars[0]:.3f}, ᾱ_49 = {alpha_bars[-1]:.4f}")"""),
        code_cell("""class ConditionalDDPM2D(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.class_emb = nn.Embedding(3, 16)  # 0 = upper, 1 = lower, 2 = unconditional (CFG)
        self.net = nn.Sequential(
            nn.Linear(2 + 16 + 16, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def time_embed(self, t: torch.Tensor) -> torch.Tensor:
        freqs = torch.exp(-math.log(1000.0) * torch.arange(8, device=t.device) / 7.0)
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x_t, self.time_embed(t), self.class_emb(c)], dim=-1))

model = ConditionalDDPM2D().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
print(f"Parameter count: {sum(p.numel() for p in model.parameters()):,}")"""),
        md_cell("""### Exercise B.1: The 5-Step Diffusion Training Loop

Implement or run the training loop: sample a random timestep $t$, add Gaussian noise $\\varepsilon$, replace 15% of class labels with the null class `2` (for CFG), predict the noise, and minimize the **MSE loss**."""),
        code_cell(
            """losses = []
for epoch in range(1, 301):
    model.train()
    perm = torch.randperm(len(x_all), device=device)
    ep_loss = 0.0
    n_batches = 0
    for start in range(0, len(x_all), 256):
        idx = perm[start:start + 256]
        x0 = x_all[idx]
        c = y_all[idx].clone()
        c[torch.rand(len(c), device=device) < 0.15] = 2  # 15% label dropout -> CFG!

        t = torch.randint(0, T_STEPS, (len(x0),), device=device)
        eps = torch.randn_like(x0)
        ab = alpha_bars[t].unsqueeze(1)
        x_t = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps

        eps_hat = model(x_t, t, c)
        loss = F.mse_loss(eps_hat, eps)

        opt.zero_grad()
        loss.backward()
        opt.step()
        ep_loss += float(loss.item())
        n_batches += 1
    losses.append(ep_loss / max(n_batches, 1))
    if epoch in (1, 50, 150, 300):
        print(f"Epoch {epoch:3d}/300 | MSE Loss = {losses[-1]:.4f}")

plt.figure(figsize=(6, 3))
plt.plot(losses, color="#0f5c6e", lw=2)
plt.title("DDPM Training Curve: Noise-Prediction Error ||ε − ε̂||²")
plt.xlabel("Epoch"); plt.ylabel("MSE Loss"); plt.grid(alpha=0.3); plt.show()"""
            if is_solution
            else """losses = []
for epoch in range(1, 301):
    model.train()
    perm = torch.randperm(len(x_all), device=device)
    for start in range(0, len(x_all), 256):
        idx = perm[start:start + 256]
        x0, c = x_all[idx], y_all[idx].clone()
        # TODO 1: Set 15% of labels in c to null class 2 (for CFG)
        # TODO 2: Sample random timesteps t in [0, T_STEPS) and Gaussian noise eps
        # TODO 3: Compute x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * eps
        # TODO 4: Predict eps_hat = model(x_t, t, c), MSE loss, backprop & opt.step()
        raise NotImplementedError("Please complete the 4 diffusion training steps.")"""
        ),
        md_cell("""### Exercise B.2: Inference (Reverse Denoising) & Classifier-Free Guidance (CFG)

Now reverse the process: start from pure random noise $x_T \\sim \\mathcal{N}(0, I)$ and denoise step by step with the CFG formula:
$$\\hat{\\varepsilon}_{\\text{CFG}} = \\hat{\\varepsilon}(x_t, t, \\varnothing) + w \\cdot \\bigl(\\hat{\\varepsilon}(x_t, t, c) - \\hat{\\varepsilon}(x_t, t, \\varnothing)\\bigr)$$"""),
        code_cell(
            """@torch.no_grad()
def sample_cfg(cls_id: int, guidance_w: float = 3.0, n_points: int = 250):
    model.eval()
    x = torch.randn((n_points, 2), device=device)
    c_cond = torch.full((n_points,), cls_id, dtype=torch.long, device=device)
    c_null = torch.full((n_points,), 2, dtype=torch.long, device=device)
    for step in reversed(range(T_STEPS)):
        t = torch.full((n_points,), step, dtype=torch.long, device=device)
        eps_u = model(x, t, c_null)
        eps_c = model(x, t, c_cond)
        eps_pred = eps_u + guidance_w * (eps_c - eps_u)
        coef = (1.0 - alphas[step]) / torch.sqrt(1.0 - alpha_bars[step])
        mean = (1.0 / torch.sqrt(alphas[step])) * (x - coef * eps_pred)
        x = mean + torch.sqrt(betas[step]) * torch.randn_like(x) if step > 0 else mean
    return x.cpu().numpy()

pts_a = sample_cfg(cls_id=0, guidance_w=3.0)
pts_b = sample_cfg(cls_id=1, guidance_w=3.0)

plt.figure(figsize=(5.5, 4.5))
plt.scatter(pts_a[:, 0], pts_a[:, 1], s=14, color="#0f5c6e", alpha=0.85, label="Prompt A (upper moon, w=3.0)")
plt.scatter(pts_b[:, 0], pts_b[:, 1], s=14, color="#b8732a", alpha=0.85, label="Prompt B (lower moon, w=3.0)")
plt.title("Generated 2D Points After 50 Reverse-Denoising Steps")
plt.legend(); plt.grid(alpha=0.25); plt.show()"""
            if is_solution
            else """@torch.no_grad()
def sample_cfg(cls_id: int, guidance_w: float = 3.0, n_points: int = 250):
    model.eval()
    x = torch.randn((n_points, 2), device=device)
    # TODO: Implement the reverse loop from step = T_STEPS - 1 down to 0 with CFG!
    raise NotImplementedError("Please implement the reverse-denoising loop with CFG.")

# Afterward, compare guidance strengths w = 0.0, 1.0, 3.0, and 6.0!"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def make_notebook_de(is_solution: bool) -> dict:
    tag = "Musterlösung" if is_solution else "Übungs-Notebook"
    cells = [
        md_cell(f"""# Vorlesung 11 ({tag}): Grounding-Vergleich & 2D-Diffusion in PyTorch

In diesem Notebook erarbeiten Sie beide Praxissäulen von **Vorlesung 11** selbst am echten Code:
1. **Teil A (Text-Grounding ohne Cloud-Vektordatenbank vs. Hybrid-RAG):** Sie vergleichen auf einem Ordner aus Markdown-Dateien (`lectures/de/01..10.md`) **Markdown-Abschnitte ohne Chunking (`index.md` + Stichwortsuche)** gegen **starres Chunking + BM25/Dense-Embeddings** und füttern das Ergebnis in ein lokales Sprachmodell (`Qwen/Qwen3-0.6B`, `Temperature = 0`).
2. **Teil B (Diffusion im Detail: Training UND Inferenz):** Sie trainieren in PyTorch ein echtes kleines **konditionales 2D-Diffusionsmodell (DDPM)** auf der Zwei-Monde-Verteilung (inkl. **Classifier-Free Guidance** durch 15 % Label-Dropout) und beobachten live, wie sich das gelernte Rausch-Vektorfeld formt und reine Rauschpunkte in 50 Schritten in die gewählte Zielform fließen.

> **Hardware-Hinweis:** Der Code nutzt automatisch `cuda` (NVIDIA-GPU / Google Colab), dann Apple Silicon `mps` (z. B. MacBook Air M-Serie) und fällt nur notfalls auf `cpu` zurück."""),
        code_cell("""import math
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

device = select_device()
print(f"PyTorch {torch.__version__} | Aktives Gerät: {device}")"""),
        md_cell("""## Teil A: 4-Wege-Grounding auf Markdown-Dateien (ohne Chunking vs. Chunking/BM25)

Zuerst lesen wir die Vorlesungs-Markdown-Dateien (`lectures/de/01..10.md`) ein: **einmal als ganze, unzerschnittene Abschnitte** (Markdown-Ansatz mit `index.md`) und **einmal starr in 450-Zeichen-Chunks zerschnitten** (klassisches RAG-Chunking).

*(Hinweis: Wenn Sie das Notebook außerhalb des Kurs-Repos in Google Colab öffnen, legt der Fallback automatisch 4 Mini-Kurs-Markdown-Dateien im Arbeitsspeicher an, damit jede Zelle sofort läuft!)*"""),
        code_cell("""def load_course_sections():
    lec_dir = Path("../../lectures/de")
    if not lec_dir.exists():
        lec_dir = Path("lectures/de")
    sections = []
    if lec_dir.exists():
        for i in range(1, 11):
            files = sorted(lec_dir.glob(f"{i:02d}-*.md"))
            if not files:
                continue
            raw = files[0].read_text(encoding="utf-8")
            raw = re.sub(r"^---[\\s\\S]*?---", "", raw, count=1)
            raw = re.sub(r":::slides?-only[\\s\\S]*?:::", "\\n", raw)
            parts = re.split(r"(?m)^(#{2,3}\\s+.+)$", raw)
            for k in range(1, len(parts), 2):
                head = parts[k].lstrip("#").strip()
                body = parts[k + 1].strip() if k + 1 < len(parts) else ""
                if len(body) > 150 and not head.lower().startswith(("literatur", "selbsttest")):
                    sections.append({"file": files[0].name, "heading": head, "text": body})
    if not sections:
        sections = [
            {"file": "06-modell-evaluation.md", "heading": "Bank-Marketing Gewinnkurve", "text": "Beim Entscheidungsschwellenwert τ* = 0,125 steigt der Gesamtgewinn auf +54.384 Euro statt +22.984 Euro bei τ = 0,50."},
            {"file": "08-computer-vision-cnn.md", "heading": "NIH Malaria PyTorch-Vergleich", "text": "Phase-2-Fine-Tuning mit MobileNetV2 erreicht 96,5 % Test-Accuracy und 0,992 ROC-AUC auf ungesehenen Patienten-Ausstrichen."},
            {"file": "09-explainable-ai-fairness.md", "heading": "EU AI Act 2026 Digital Omnibus", "text": "Mit dem Digital Omnibus on AI (VO (EU) 2026/1744) ersetzt der neue Art. 4a den gestrichenen Art. 10 Abs. 5 für die Bias-Erkennung."},
            {"file": "10-sequenzen-transformer-llm.md", "heading": "Qwen3-0.6B Architektur", "text": "Qwen3-0.6B besitzt exakt 596.049.920 Parameter, 28 Transformer-Blöcke sowie GQA mit 16 Query- und 8 KV-Köpfen."},
        ]
    return sections

sections = load_course_sections()
print(f"Geladene Markdown-Abschnitte (ohne Chunking): {len(sections)}")
for s in sections[:4]:
    print(f"  - {s['file']} | {s['heading']} ({len(s['text'])} Zeichen)")"""),
        md_cell("""### Aufgabe A.1: Retrieval ohne Chunking (`index.md` + Stichwortsuche) vs. starres Chunking

Vergleichen Sie an einer echten 2026er Kursfrage, was der **ganze Markdown-Abschnitt** gegenüber einem kurzen **200-Zeichen-Chunk** liefert."""),
        code_cell(
            """def make_chunks(sections, chunk_size=200, overlap=30):
    chunks = []
    step = max(chunk_size - overlap, 50)
    for s in sections:
        full = f"{s['heading']}\\n{s['text']}"
        for pos in range(0, len(full), step):
            piece = full[pos:pos + chunk_size].strip()
            if len(piece) > 60:
                chunks.append({"file": s["file"], "heading": s["heading"], "text": piece})
            if pos + chunk_size >= len(full):
                break
    return chunks

def simple_grep_score(query: str, text: str) -> float:
    toks = [t for t in re.findall(r"[a-zäöüß0-9.,/]+", query.lower()) if len(t) > 2]
    low = text.lower()
    return sum(min(low.count(t), 4) for t in toks)

query = "Welcher neue Artikel ersetzt laut VO (EU) 2026/1744 den gestrichenen Art. 10 Abs. 5?"
top_sec = max(sections, key=lambda s: simple_grep_score(query, s["heading"] + " " + s["text"]))
chunks_200 = make_chunks(sections, chunk_size=200, overlap=30)
top_chunk = max(chunks_200, key=lambda c: simple_grep_score(query, c["text"]))

print("=== Markdown ohne Chunking (ganzer Abschnitt) ===")
print(f"Quelle: {top_sec['file']} | {top_sec['heading']} ({len(top_sec['text'])} Zeichen)")
print(top_sec["text"][:420], "...\\n")

print("=== Starres Chunking (200 Zeichen) ===")
print(f"Quelle: {top_chunk['file']} | {top_chunk['heading']} ({len(top_chunk['text'])} Zeichen)")
print(top_chunk["text"])"""
            if is_solution
            else """def make_chunks(sections, chunk_size=200, overlap=30):
    chunks = []
    step = max(chunk_size - overlap, 50)
    for s in sections:
        full = f"{s['heading']}\\n{s['text']}"
        for pos in range(0, len(full), step):
            piece = full[pos:pos + chunk_size].strip()
            if len(piece) > 60:
                chunks.append({"file": s["file"], "heading": s["heading"], "text": piece})
            if pos + chunk_size >= len(full):
                break
    return chunks

def simple_grep_score(query: str, text: str) -> float:
    # TODO: Zerlegen Sie query in Kleinbuchstaben-Wörter (>2 Zeichen) und zählen Sie Treffer in text.lower()
    raise NotImplementedError("Bitte einfache Stichwort-Bewertung implementieren.")

query = "Welcher neue Artikel ersetzt laut VO (EU) 2026/1744 den gestrichenen Art. 10 Abs. 5?"
# TODO: Vergleichen Sie den besten ganzen Abschnitt mit dem besten 200-Zeichen-Chunk!"""
        ),
        md_cell("""### Aufgabe A.2 (Optional mit lokalem `Qwen3-0.6B`): Blankes LLM vs. Grounded Prompt mit `<quelle>`-Delimitern

Die folgende Zelle baut den exakt selben **Boundaries-Prompt** wie in Vorlesung 11. Wenn `transformers` und `Qwen/Qwen3-0.6B` verfügbar sind, sehen Sie live den Unterschied zwischen Halluzination bei `T = 0` und quellentreuer Antwort!"""),
        code_cell("""def build_grounded_prompt(question: str, context: str) -> str:
    return (
        "<quelle>\\n"
        f"{context}\\n"
        "</quelle>\\n\\n"
        f"Frage: {question}\\n"
        "Regel: Nutze ausschließlich Angaben aus <quelle> und nenne die Quelldatei. "
        "Wenn die Antwort fehlt, antworte: 'Nicht im Kontext enthalten.'"
    )

print(build_grounded_prompt(
    "In welchem Hörsaal findet die Nachprüfung im SoSe 2027 statt?",
    "(Kein passender Abschnitt im Kursskript)"
))"""),
        md_cell("""---
## Teil B: Diffusion von Grund auf: Training UND Inferenz eines 2D-DDPM in PyTorch

Jetzt erleben Sie alle Phasen eines Diffusionsmodells direkt im Code:
1. **Forward-Prozeß (Training):** Ein echter Datenpunkt $x_0$ wird in einem Schritt mit Gauß-Rauschen $\\varepsilon$ gemischt: $x_t = \\sqrt{\\bar{\\alpha}_t}\\,x_0 + \\sqrt{1 - \\bar{\\alpha}_t}\\,\\varepsilon$.
2. **Training mit MSE-Verlust:** Ein kompaktes MLP schätzt das hinzugefügte Rauschen $\\hat{\\varepsilon}_\\theta(x_t, t, c)$ mit **15 % Label-Dropout**, damit es später **Classifier-Free Guidance (CFG)** beherrscht!
3. **Reverse-Prozeß (Inferenz):** Start aus reinem Rauschen $x_T \\sim \\mathcal{N}(0, I)$ → in 50 Schritten zurück in die gewählte Klasse (oberer oder unterer Mond)."""),
        code_cell("""torch.manual_seed(42)
np.random.seed(42)

def make_two_moons(n_per_class: int = 800, noise: float = 0.055):
    rng = np.random.default_rng(42)
    t0 = rng.uniform(0, np.pi, n_per_class)
    x0 = np.stack([np.cos(t0) - 0.5, np.sin(t0) - 0.25], axis=1)
    t1 = rng.uniform(0, np.pi, n_per_class)
    x1 = np.stack([1.0 - np.cos(t1) - 0.5, 0.5 - np.sin(t1) - 0.25], axis=1)
    x = np.concatenate([x0, x1], axis=0) + rng.normal(0, noise, (2 * n_per_class, 2))
    x = (x / np.std(x, axis=0, keepdims=True) * 0.95).astype(np.float32)
    y = np.concatenate([np.zeros(n_per_class, dtype=np.int64), np.ones(n_per_class, dtype=np.int64)])
    return x, y

T_STEPS = 50
ts = np.linspace(0.0, 1.0, T_STEPS + 1)
f = np.cos(((ts + 0.008) / 1.008) * (np.pi / 2.0)) ** 2
ab_all = np.clip(f / f[0], 1e-4, 0.9999)
betas = torch.tensor(np.clip(1.0 - ab_all[1:] / ab_all[:-1], 1e-4, 0.999), dtype=torch.float32, device=device)
alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

x_np, y_np = make_two_moons()
x_all = torch.from_numpy(x_np).to(device)
y_all = torch.from_numpy(y_np).to(device)
print(f"Trainingsdaten: {x_all.shape} | Schedule T = {T_STEPS} | ᾱ_0 = {alpha_bars[0]:.3f}, ᾱ_49 = {alpha_bars[-1]:.4f}")"""),
        code_cell("""class ConditionalDDPM2D(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.class_emb = nn.Embedding(3, 16)  # 0 = oben, 1 = unten, 2 = ohne Bedingung (CFG)
        self.net = nn.Sequential(
            nn.Linear(2 + 16 + 16, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def time_embed(self, t: torch.Tensor) -> torch.Tensor:
        freqs = torch.exp(-math.log(1000.0) * torch.arange(8, device=t.device) / 7.0)
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x_t, self.time_embed(t), self.class_emb(c)], dim=-1))

model = ConditionalDDPM2D().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
print(f"Parameteranzahl: {sum(p.numel() for p in model.parameters()):,}")"""),
        md_cell("""### Aufgabe B.1: Der 5-Schritte-Diffusion-Trainingsloop

Implementieren bzw. starten Sie das Training: Zufälligen Zeitschritt $t$ ziehen, Gauß-Rauschen $\\varepsilon$ addieren, 15 % der Klassenlabels auf die Null-Klasse `2` setzen (für CFG), Rauschen vorhersagen und den **MSE-Verlust** minimieren."""),
        code_cell(
            """losses = []
for epoch in range(1, 301):
    model.train()
    perm = torch.randperm(len(x_all), device=device)
    ep_loss = 0.0
    n_batches = 0
    for start in range(0, len(x_all), 256):
        idx = perm[start:start + 256]
        x0 = x_all[idx]
        c = y_all[idx].clone()
        c[torch.rand(len(c), device=device) < 0.15] = 2  # 15 % Label-Dropout -> CFG!

        t = torch.randint(0, T_STEPS, (len(x0),), device=device)
        eps = torch.randn_like(x0)
        ab = alpha_bars[t].unsqueeze(1)
        x_t = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps

        eps_hat = model(x_t, t, c)
        loss = F.mse_loss(eps_hat, eps)

        opt.zero_grad()
        loss.backward()
        opt.step()
        ep_loss += float(loss.item())
        n_batches += 1
    losses.append(ep_loss / max(n_batches, 1))
    if epoch in (1, 50, 150, 300):
        print(f"Epoche {epoch:3d}/300 | MSE-Verlust = {losses[-1]:.4f}")

plt.figure(figsize=(6, 3))
plt.plot(losses, color="#0f5c6e", lw=2)
plt.title("DDPM-Trainingsverlauf: Rausch-Schätz-Fehler ||ε − ε̂||²")
plt.xlabel("Epoche"); plt.ylabel("MSE-Verlust"); plt.grid(alpha=0.3); plt.show()"""
            if is_solution
            else """losses = []
for epoch in range(1, 301):
    model.train()
    perm = torch.randperm(len(x_all), device=device)
    for start in range(0, len(x_all), 256):
        idx = perm[start:start + 256]
        x0, c = x_all[idx], y_all[idx].clone()
        # TODO 1: Setzen Sie 15 % der Labels in c auf die Null-Klasse 2 (für CFG)
        # TODO 2: Ziehen Sie zufällige Zeitschritte t in [0, T_STEPS) und Gauß-Rauschen eps
        # TODO 3: Berechnen Sie x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * eps
        # TODO 4: Vorhersage eps_hat = model(x_t, t, c), MSE-Verlust, Backprop & opt.step()
        raise NotImplementedError("Bitte die 4 Diffusion-Trainingsschritte ergänzen.")"""
        ),
        md_cell("""### Aufgabe B.2: Inferenz (Reverse Denoising) & Classifier-Free Guidance (CFG)

Jetzt drehen wir den Prozeß um: Start mit reinem Zufallsrauschen $x_T \\sim \\mathcal{N}(0, I)$ und schrittweises Entrauschen mit der CFG-Formel:
$$\\hat{\\varepsilon}_{\\text{CFG}} = \\hat{\\varepsilon}(x_t, t, \\varnothing) + w \\cdot \\bigl(\\hat{\\varepsilon}(x_t, t, c) - \\hat{\\varepsilon}(x_t, t, \\varnothing)\\bigr)$$"""),
        code_cell(
            """@torch.no_grad()
def sample_cfg(cls_id: int, guidance_w: float = 3.0, n_points: int = 250):
    model.eval()
    x = torch.randn((n_points, 2), device=device)
    c_cond = torch.full((n_points,), cls_id, dtype=torch.long, device=device)
    c_null = torch.full((n_points,), 2, dtype=torch.long, device=device)
    for step in reversed(range(T_STEPS)):
        t = torch.full((n_points,), step, dtype=torch.long, device=device)
        eps_u = model(x, t, c_null)
        eps_c = model(x, t, c_cond)
        eps_pred = eps_u + guidance_w * (eps_c - eps_u)
        coef = (1.0 - alphas[step]) / torch.sqrt(1.0 - alpha_bars[step])
        mean = (1.0 / torch.sqrt(alphas[step])) * (x - coef * eps_pred)
        x = mean + torch.sqrt(betas[step]) * torch.randn_like(x) if step > 0 else mean
    return x.cpu().numpy()

pts_a = sample_cfg(cls_id=0, guidance_w=3.0)
pts_b = sample_cfg(cls_id=1, guidance_w=3.0)

plt.figure(figsize=(5.5, 4.5))
plt.scatter(pts_a[:, 0], pts_a[:, 1], s=14, color="#0f5c6e", alpha=0.85, label="Prompt A (oberer Mond, w=3,0)")
plt.scatter(pts_b[:, 0], pts_b[:, 1], s=14, color="#b8732a", alpha=0.85, label="Prompt B (unterer Mond, w=3,0)")
plt.title("Generierte 2D-Punkte nach 50 Reverse-Denoising-Schritten")
plt.legend(); plt.grid(alpha=0.25); plt.show()"""
            if is_solution
            else """@torch.no_grad()
def sample_cfg(cls_id: int, guidance_w: float = 3.0, n_points: int = 250):
    model.eval()
    x = torch.randn((n_points, 2), device=device)
    # TODO: Implementieren Sie die Reverse-Schleife von step = T_STEPS - 1 bis 0 mit CFG!
    raise NotImplementedError("Bitte Reverse-Denoising-Schleife mit CFG implementieren.")

# Testen Sie anschließend verschiedene Guidance-Stärken w = 0.0, 1.0, 3.0 und 6.0!"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def generate_for_lang(lang: str) -> None:
    if lang == "en":
        ex_path = ROOT / "notebooks" / "en" / "exercises" / "11_grounding_and_diffusion_pytorch.ipynb"
        sol_path = ROOT / "notebooks" / "en" / "solutions" / "11_grounding_and_diffusion_pytorch_solution.ipynb"
        maker = make_notebook_en
    else:
        ex_path = ROOT / "notebooks" / "exercises" / "11_grounding_und_diffusion_pytorch.ipynb"
        sol_path = ROOT / "notebooks" / "solutions" / "11_grounding_und_diffusion_pytorch_loesung.ipynb"
        maker = make_notebook_de

    ex_path.parent.mkdir(parents=True, exist_ok=True)
    sol_path.parent.mkdir(parents=True, exist_ok=True)
    ex_path.write_text(json.dumps(maker(False), ensure_ascii=False, indent=2), encoding="utf-8")
    sol_path.write_text(json.dumps(maker(True), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [NB:{lang}] wrote {ex_path}")
    print(f"  [NB:{lang}] wrote {sol_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Lecture 11 PyTorch exercise & solution notebooks (DE/EN).")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]
    for lang in langs:
        generate_for_lang(lang)


if __name__ == "__main__":
    main()
