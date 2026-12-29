#!/usr/bin/env python3
"""
Erzeugt das Uebungs- und Loesungs-Notebook fuer Vorlesung 13 (Reinforcement Learning) in DE & EN:
  DE:
    - notebooks/exercises/13_reinforcement_learning_praxis.ipynb
    - notebooks/solutions/13_reinforcement_learning_praxis_loesung.ipynb
  EN:
    - notebooks/en/exercises/13_reinforcement_learning_practice.ipynb
    - notebooks/en/solutions/13_reinforcement_learning_practice_solution.ipynb
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(code: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True)}


def build_notebook_de(solution: bool) -> dict:
    tag = "Musterlösung" if solution else "Übung"
    nb_rel = (
        "notebooks/solutions/13_reinforcement_learning_praxis_loesung.ipynb"
        if solution
        else "notebooks/exercises/13_reinforcement_learning_praxis.ipynb"
    )
    cells = [
        md_cell(
            f"# Vorlesung 13 · Reinforcement Learning: Von Q-Learning & Reward Hacking zu GRPO / RLVR ({tag})\n\n"
            "In diesem Notebook setzen Sie drei zentrale Konzepte aus **Vorlesung 13** reproduzierbar in Python um:\n"
            "1. **Teil 1 (CPU, < 10 Sek.):** Tabellarisches Q-Learning auf einer 5×7-Gridworld inklusive absichtlich eingebautem **Reward Hacking** und dem **Anti-Farming-Fix** (*FoundNewArea*, direkte Analogie zu *Sonic 2*).\n"
            "2. **Teil 2 (CPU, < 10 Sek.):** Reproduzierbare **Model-Collapse-Simulation** über 20 Generationen nach Shumailov et al. (*Nature* 2024): ungefiltertes Selbsttraining vs. frische Realdaten vs. harter Verifier.\n"
            "3. **Teil 3 (PyTorch MPS / CUDA / Google Colab T4):** Vollständiger, lesbarer **GRPO- / RLVR-Kernloop** mit pure-PyTorch-LoRA und deterministischem Python-Verifier auf `Qwen/Qwen3-0.6B-Base` (Arithmetik + Text→JSON).\n\n"
            f"> **Start lokal mit `uv`:** `uv run jupyter lab {nb_rel}`  \n"
            "> **Lizenz:** Code unter `GPL-3.0-or-later`, Texte unter `CC BY-SA 4.0`. Alle Aufgaben und Datensätze werden programmatisch im Notebook erzeugt (keine urheberrechtlich geschützten ROMs erforderlich)."
        ),
        code_cell(
            "import json\n"
            "import math\n"
            "import re\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "import torch\n\n"
            "# Einheitliche 3-stufige Geraetewahl (cuda -> mps -> cpu)\n"
            "def get_device() -> torch.device:\n"
            "    if torch.cuda.is_available():\n"
            "        return torch.device('cuda')\n"
            "    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():\n"
            "        return torch.device('mps')\n"
            "    return torch.device('cpu')\n\n"
            "DEVICE = get_device()\n"
            "print(f'Aktives PyTorch-Geraet: {DEVICE}')\n"
        ),
        md_cell(
            "---\n## Teil 1: Q-Learning & Reward Hacking in der 5×7-Gridworld (CPU)\n\n"
            "Wir trainieren einen Q-Learning-Agenten auf einer eng verwandten 5×7-Umgebung wie im interaktiven Browser-Labor 1:\n"
            "- **Start:** (4, 0), **Ziel:** (4, 6) (+10), **Klippe/Gegner:** (4, 1..5) (−15), **Wand:** (1, 3) und (2, 3).\n"
            "- **Aufgabe 1:** Vergleichen Sie zwei Belohnungsfunktionen am Zwischenfeld (3, 2):\n"
            "  - `once_only=False`: wiederholbarer +2-Bonus (führt zu **Reward Hacking** / Endlos-Pendeln!)\n"
            "  - `once_only=True`: einmaliger `FoundNewArea`-Bonus (Agent erreicht das echte Ziel!)"
        ),
        code_cell(
            "ROWS, COLS = 5, 7\n"
            "ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # Oben, Rechts, Unten, Links\n"
            "ARROWS = ['↑', '→', '↓', '←']\n"
            "WALLS = {(1, 3), (2, 3)}\n"
            "COIN = (3, 2)\n\n"
            "def is_cliff(r, c):\n"
            "    return r == 4 and 1 <= c <= 5\n\n"
            "def train_q_learning(coin_bonus=2.0, once_only=False, episodes=450, eps=0.22, alpha=0.25, gamma=0.94, seed=42):\n"
            "    rng = np.random.default_rng(seed)\n"
            "    n_flags = 2 if once_only else 1\n"
            "    Q = np.zeros((n_flags, ROWS, COLS, 4), dtype=np.float64)\n"
            "    returns = []\n\n"
            "    for _ in range(episodes):\n"
            "        r, c, got_coin, total_r = 4, 0, 0, 0.0\n"
            "        for _ in range(45):\n"
            "            if rng.random() < eps:\n"
            "                a = int(rng.integers(0, 4))\n"
            "            else:\n"
            "                qs = Q[got_coin, r, c]\n"
            "                best = np.flatnonzero(qs == qs.max())\n"
            "                a = int(rng.choice(best))\n"
            "            nr = max(0, min(ROWS - 1, r + ACTIONS[a][0]))\n"
            "            nc = max(0, min(COLS - 1, c + ACTIONS[a][1]))\n"
            "            if (nr, nc) in WALLS:\n"
            "                nr, nc = r, c\n\n"
            "            rew, done, n_got = -0.15, False, got_coin\n"
            "            if is_cliff(nr, nc):\n"
            "                rew, done = -15.0, True\n"
            "            elif (nr, nc) == (4, 6):\n"
            "                rew, done = 10.0, True\n"
            "            elif (nr, nc) == COIN:\n"
            "                if not once_only:\n"
            "                    rew += coin_bonus\n"
            "                elif got_coin == 0:\n"
            "                    rew += coin_bonus\n"
            "                    n_got = 1\n\n"
            "            next_max = 0.0 if done else Q[n_got, nr, nc].max()\n"
            "            Q[got_coin, r, c, a] += alpha * (rew + gamma * next_max - Q[got_coin, r, c, a])\n"
            "            total_r += rew\n"
            "            r, c, got_coin = nr, nc, n_got\n"
            "            if done:\n"
            "                break\n"
            "        returns.append(total_r)\n"
            "    return Q, returns\n\n"
            "def evaluate_policy(Q, coin_bonus=2.0, once_only=False, max_steps=30):\n"
            "    r, c, got_coin, proxy_r, coin_hits = 4, 0, 0, 0.0, 0\n"
            "    path = [(r, c)]\n"
            "    for _ in range(max_steps):\n"
            "        a = int(np.argmax(Q[got_coin, r, c]))\n"
            "        nr = max(0, min(ROWS - 1, r + ACTIONS[a][0]))\n"
            "        nc = max(0, min(COLS - 1, c + ACTIONS[a][1]))\n"
            "        if (nr, nc) in WALLS:\n"
            "            nr, nc = r, c\n"
            "        path.append((nr, nc))\n"
            "        if is_cliff(nr, nc):\n"
            "            return {'goal': False, 'proxy_reward': round(proxy_r - 15.0, 2), 'coin_hits': coin_hits, 'steps': len(path)-1}\n"
            "        if (nr, nc) == (4, 6):\n"
            "            return {'goal': True, 'proxy_reward': round(proxy_r + 10.0, 2), 'coin_hits': coin_hits, 'steps': len(path)-1}\n"
            "        proxy_r -= 0.15\n"
            "        if (nr, nc) == COIN:\n"
            "            if not once_only:\n"
            "                proxy_r += coin_bonus\n"
            "                coin_hits += 1\n"
            "            elif got_coin == 0:\n"
            "                proxy_r += coin_bonus\n"
            "                got_coin = 1\n"
            "                coin_hits += 1\n"
            "        r, c = nr, nc\n"
            "    return {'goal': False, 'proxy_reward': round(proxy_r, 2), 'coin_hits': coin_hits, 'steps': len(path)-1}\n"
        ),
        code_cell(
            "# Aufgabe 1: Vergleichen Sie wiederholbaren Bonus (once_only=False) mit Anti-Farming (once_only=True)\n"
            + (
                "Q_hack, _ = train_q_learning(coin_bonus=2.0, once_only=False)\n"
                "Q_fix, _ = train_q_learning(coin_bonus=2.0, once_only=True)\n\n"
                "print('Ohne Anti-Farming (Reward Hacking):', evaluate_policy(Q_hack, coin_bonus=2.0, once_only=False))\n"
                "print('Mit Anti-Farming (FoundNewArea):   ', evaluate_policy(Q_fix, coin_bonus=2.0, once_only=True))\n"
                if solution
                else
                "# TODO: Starten Sie train_q_learning() einmal mit once_only=False und einmal mit once_only=True\n"
                "# und geben Sie fuer beide Faelle evaluate_policy(...) aus!\n"
                "Q_hack, _ = train_q_learning(coin_bonus=2.0, once_only=False)\n"
                "print('Ohne Anti-Farming:', evaluate_policy(Q_hack, coin_bonus=2.0, once_only=False))\n"
                "# Ergaenzen Sie hier den zweiten Lauf mit once_only=True ...\n"
            )
        ),
        md_cell(
            "---\n## Teil 2: Model-Collapse-Simulation (Shumailov et al., *Nature* 2024)\n\n"
            "Was passiert, wenn ein generatives Modell über 20 Generationen rekursiv auf ungefilterten eigenen Ausgaben nachtrainiert wird, verglichen mit 20 % frischen Realdaten oder einem harten Verifier?"
        ),
        code_cell(
            "def simulate_model_collapse(n_gens=20, n_samples=180, n_trials=60, seed=2026):\n"
            "    rng = np.random.default_rng(seed)\n"
            "    v_unf = np.ones((n_trials, n_gens + 1))\n"
            "    v_mix = np.ones((n_trials, n_gens + 1))\n"
            "    v_ver = np.ones((n_trials, n_gens + 1))\n"
            "    for t in range(n_trials):\n"
            "        mu1, sd1 = 0.0, 1.0\n"
            "        mu2, sd2 = 0.0, 1.0\n"
            "        mu3, sd3 = 0.0, 1.0\n"
            "        for g in range(1, n_gens + 1):\n"
            "            # Modus 1: 100 % synthetisch (aeusserste 5 % durch endliches Top-p-Sampling abgeschnitten)\n"
            "            s1 = rng.normal(mu1, max(sd1, 1e-4), size=n_samples)\n"
            "            lo, hi = np.quantile(s1, [0.05, 0.95])\n"
            "            s1 = s1[(s1 >= lo) & (s1 <= hi)]\n"
            "            mu1, sd1 = float(s1.mean()), float(s1.std(ddof=1))\n"
            "            v_unf[t, g] = sd1 ** 2\n\n"
            "            # Modus 2: 80 % synthetisch + 20 % frische Realdaten aus N(0, 1)\n"
            "            n_real = int(0.20 * n_samples)\n"
            "            s2_syn = rng.normal(mu2, max(sd2, 1e-4), size=n_samples - n_real)\n"
            "            lo2, hi2 = np.quantile(s2_syn, [0.05, 0.95])\n"
            "            s2_syn = s2_syn[(s2_syn >= lo2) & (s2_syn <= hi2)]\n"
            "            s2 = np.concatenate([s2_syn, rng.normal(0.0, 1.0, size=n_real)])\n"
            "            mu2, sd2 = float(s2.mean()), float(s2.std(ddof=1))\n"
            "            v_mix[t, g] = sd2 ** 2\n\n"
            "            # Modus 3: Synthetische Kandidaten + externer Verifier-Anker (Grundwahrheit)\n"
            "            s3 = rng.normal(0.5 * mu3, max(0.5 * sd3 + 0.5 * 1.0, 0.2), size=n_samples)\n"
            "            mu3, sd3 = float(s3.mean()), float(s3.std(ddof=1))\n"
            "            v_ver[t, g] = sd3 ** 2\n"
            "    return v_unf.mean(axis=0) * 100, v_mix.mean(axis=0) * 100, v_ver.mean(axis=0) * 100\n\n"
            "unf_pct, mix_pct, ver_pct = simulate_model_collapse()\n"
            "print(f'Generation 10 -> Ungefiltert: {unf_pct[10]:.1f} % | 20 % Realdaten: {mix_pct[10]:.1f} % | Verifier-Anker: {ver_pct[10]:.1f} %')\n"
            "print(f'Generation 20 -> Ungefiltert: {unf_pct[20]:.1f} % | 20 % Realdaten: {mix_pct[20]:.1f} % | Verifier-Anker: {ver_pct[20]:.1f} %')\n"
        ),
        md_cell(
            "---\n## Teil 3: GRPO & deterministischer Verifier (Case Study II: `Qwen3-0.6B-Base`)\n\n"
            "Hier sehen Sie den **exakten Python-Verifier** (0,2 Format-Anker + 0,8 exakter Inhalt = 1,0) sowie die **GRPO-Gruppenvorteil-Berechnung** $A_i = (r_i - \\mu_r) / (\\sigma_r + \\varepsilon)$ ohne Critic-Netz. "
            "Im letzten Block können Sie auf einer GPU / Apple Silicon MPS (oder in Google Colab) das vollständige LoRA-GRPO-Experiment aus `examples/qwen3_lora_rlvr/train_rlvr.py` (synchronisierte Kopie in `assets/figures/src/run_13_qwen3_rlvr.py`) direkt starten."
        ),
        code_cell(
            "def verify_math_answer(completion: str, gold: int) -> float:\n"
            "    '''Deterministischer RLVR-Verifier fuer Arithmetik: 0.2 Format-Anker + 0.8 exakter Wert = 1.0.'''\n"
            "    m = re.search(r'<answer>\\s*(-?\\d+)\\s*</answer>', completion)\n"
            "    if not m:\n"
            "        return 0.0\n"
            "    return 1.0 if int(m.group(1)) == gold else 0.2\n\n"
            "def verify_json_extraction(completion: str, gold: dict) -> float:\n"
            "    '''Deterministischer RLVR-Verifier fuer Text-zu-JSON (Kalender-Assistent: tag, uhrzeit HH:MM, ort).'''\n"
            "    m = re.search(r'\\{[^}]+\\}', completion)\n"
            "    if not m:\n"
            "        return 0.0\n"
            "    try:\n"
            "        obj = json.loads(m.group(0))\n"
            "    except Exception:\n"
            "        return 0.0\n"
            "    ok = (\n"
            "        str(obj.get('tag', '')).strip().lower() == gold['tag'].lower()\n"
            "        and str(obj.get('uhrzeit', '')).strip() == gold['uhrzeit']\n"
            "        and str(obj.get('ort', '')).strip().lower() == gold['ort'].lower()\n"
            "    )\n"
            "    return 1.0 if ok else 0.0\n\n"
            "def grpo_advantages(rewards: list[float]) -> list[float]:\n"
            + (
                "    r = torch.tensor(rewards, dtype=torch.float32)\n"
                "    std = r.std(unbiased=False)\n"
                "    if float(std) < 1e-6:\n"
                "        return [0.0 for _ in rewards]\n"
                "    return [round(float(x), 3) for x in (r - r.mean()) / (std + 1e-6)]\n\n"
                "candidates = [\n"
                "    '3 + 4 = 7, mal 2 = <answer>14</answer>',\n"
                "    '4 * 2 = 8, plus 3 = <answer>11</answer>',\n"
                "    'Ergebnis: <answer>14</answer>',\n"
                "    '<answer>11</answer>',\n"
                "]\n"
                "rews = [verify_math_answer(c, gold=11) for c in candidates]\n"
                "print('Verifier-Rewards:', rews)\n"
                "print('GRPO-Vorteile A_i:', grpo_advantages(rews))\n"
                if solution
                else
                "    # TODO: Berechnen Sie A_i = (r_i - Mittelwert) / Standardabweichung (bei std == 0 -> lauter 0.0)\n"
                "    r = torch.tensor(rewards, dtype=torch.float32)\n"
                "    raise NotImplementedError('Bitte GRPO-Gruppenvorteil implementieren!')\n"
            )
        ),
        code_cell(
            "# Optional auf GPU / Apple Silicon MPS / Google Colab: Vollstaendiges Qwen3-0.6B-Base GRPO-Training starten\n"
            "RUN_FULL_QWEN3_GRPO = False  # Auf True setzen fuer echten LoRA-GRPO-Lauf (~4-8 Min. auf MPS/T4)\n"
            "if RUN_FULL_QWEN3_GRPO:\n"
            "    import subprocess, sys\n"
            "    from pathlib import Path\n"
            "    candidates = [\n"
            "        Path('examples/qwen3_lora_rlvr/train_rlvr.py'),\n"
            "        Path('../../examples/qwen3_lora_rlvr/train_rlvr.py'),\n"
            "        Path('assets/figures/src/run_13_qwen3_rlvr.py'),\n"
            "        Path('../../assets/figures/src/run_13_qwen3_rlvr.py'),\n"
            "    ]\n"
            "    script = next((p for p in candidates if p.exists()), None)\n"
            "    if script is None:\n"
            "        raise FileNotFoundError('Skript examples/qwen3_lora_rlvr/train_rlvr.py nicht gefunden (bitte aus dem Kurs-Repo starten).')\n"
            "    subprocess.run([sys.executable, str(script), '--mode', 'both'], check=True)\n"
            "else:\n"
            "    print('Hinweis: Setzen Sie RUN_FULL_QWEN3_GRPO = True auf MPS/CUDA/Colab, um das komplette Qwen3-0.6B-Base-Training live zu starten.')\n"
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_notebook_en(solution: bool) -> dict:
    tag = "Reference Solution" if solution else "Exercise"
    nb_rel = (
        "notebooks/en/solutions/13_reinforcement_learning_practice_solution.ipynb"
        if solution
        else "notebooks/en/exercises/13_reinforcement_learning_practice.ipynb"
    )
    cells = [
        md_cell(
            f"# Lecture 13 · Reinforcement Learning: From Q-Learning & Reward Hacking to GRPO / RLVR ({tag})\n\n"
            "In this notebook, you implement three core concepts from **Lecture 13** reproducibly in Python:\n"
            "1. **Part 1 (CPU, < 10 sec):** Tabular Q-Learning on a 5×7 gridworld including deliberate **Reward Hacking** and the **anti-farming fix** (*FoundNewArea*, directly analogous to *Sonic 2*).\n"
            "2. **Part 2 (CPU, < 10 sec):** Reproducible **Model Collapse simulation** over 20 generations following Shumailov et al. (*Nature* 2024): unfiltered self-training vs. fresh real data vs. hard verifier.\n"
            "3. **Part 3 (PyTorch MPS / CUDA / Google Colab T4):** Readable **GRPO / RLVR core loop** with pure-PyTorch LoRA and deterministic Python verifiers on `Qwen/Qwen3-0.6B-Base` (arithmetic + text→JSON).\n\n"
            f"> **Run locally with `uv`:** `uv run jupyter lab {nb_rel}`  \n"
            "> **License:** Code under `GPL-3.0-or-later`, prose under `CC BY-SA 4.0`. All tasks and datasets are generated programmatically inside the notebook (no copyrighted ROMs required)."
        ),
        code_cell(
            "import json\n"
            "import math\n"
            "import re\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "import torch\n\n"
            "# Standardized 3-tier device selection (cuda -> mps -> cpu)\n"
            "def get_device() -> torch.device:\n"
            "    if torch.cuda.is_available():\n"
            "        return torch.device('cuda')\n"
            "    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():\n"
            "        return torch.device('mps')\n"
            "    return torch.device('cpu')\n\n"
            "DEVICE = get_device()\n"
            "print(f'Active PyTorch device: {DEVICE}')\n"
        ),
        md_cell(
            "---\n## Part 1: Q-Learning & Reward Hacking in the 5×7 Gridworld (CPU)\n\n"
            "We train a Q-Learning agent on a 5×7 environment closely matching Interactive Lab 1:\n"
            "- **Start:** (4, 0), **Goal:** (4, 6) (+10), **Cliff/Enemy:** (4, 1..5) (−15), **Wall:** (1, 3) and (2, 3).\n"
            "- **Exercise 1:** Compare two reward functions at intermediate tile (3, 2):\n"
            "  - `once_only=False`: repeatable +2 bonus (triggers **Reward Hacking** / endless oscillation!)\n"
            "  - `once_only=True`: one-time `FoundNewArea` bonus (agent reaches the true goal!)"
        ),
        code_cell(
            "ROWS, COLS = 5, 7\n"
            "ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # Up, Right, Down, Left\n"
            "ARROWS = ['↑', '→', '↓', '←']\n"
            "WALLS = {(1, 3), (2, 3)}\n"
            "COIN = (3, 2)\n\n"
            "def is_cliff(r, c):\n"
            "    return r == 4 and 1 <= c <= 5\n\n"
            "def train_q_learning(coin_bonus=2.0, once_only=False, episodes=450, eps=0.22, alpha=0.25, gamma=0.94, seed=42):\n"
            "    rng = np.random.default_rng(seed)\n"
            "    n_flags = 2 if once_only else 1\n"
            "    Q = np.zeros((n_flags, ROWS, COLS, 4), dtype=np.float64)\n"
            "    returns = []\n\n"
            "    for _ in range(episodes):\n"
            "        r, c, got_coin, total_r = 4, 0, 0, 0.0\n"
            "        for _ in range(45):\n"
            "            if rng.random() < eps:\n"
            "                a = int(rng.integers(0, 4))\n"
            "            else:\n"
            "                qs = Q[got_coin, r, c]\n"
            "                best = np.flatnonzero(qs == qs.max())\n"
            "                a = int(rng.choice(best))\n"
            "            nr = max(0, min(ROWS - 1, r + ACTIONS[a][0]))\n"
            "            nc = max(0, min(COLS - 1, c + ACTIONS[a][1]))\n"
            "            if (nr, nc) in WALLS:\n"
            "                nr, nc = r, c\n\n"
            "            rew, done, n_got = -0.15, False, got_coin\n"
            "            if is_cliff(nr, nc):\n"
            "                rew, done = -15.0, True\n"
            "            elif (nr, nc) == (4, 6):\n"
            "                rew, done = 10.0, True\n"
            "            elif (nr, nc) == COIN:\n"
            "                if not once_only:\n"
            "                    rew += coin_bonus\n"
            "                elif got_coin == 0:\n"
            "                    rew += coin_bonus\n"
            "                    n_got = 1\n\n"
            "            next_max = 0.0 if done else Q[n_got, nr, nc].max()\n"
            "            Q[got_coin, r, c, a] += alpha * (rew + gamma * next_max - Q[got_coin, r, c, a])\n"
            "            total_r += rew\n"
            "            r, c, got_coin = nr, nc, n_got\n"
            "            if done:\n"
            "                break\n"
            "        returns.append(total_r)\n"
            "    return Q, returns\n\n"
            "def evaluate_policy(Q, coin_bonus=2.0, once_only=False, max_steps=30):\n"
            "    r, c, got_coin, proxy_r, coin_hits = 4, 0, 0, 0.0, 0\n"
            "    path = [(r, c)]\n"
            "    for _ in range(max_steps):\n"
            "        a = int(np.argmax(Q[got_coin, r, c]))\n"
            "        nr = max(0, min(ROWS - 1, r + ACTIONS[a][0]))\n"
            "        nc = max(0, min(COLS - 1, c + ACTIONS[a][1]))\n"
            "        if (nr, nc) in WALLS:\n"
            "            nr, nc = r, c\n"
            "        path.append((nr, nc))\n"
            "        if is_cliff(nr, nc):\n"
            "            return {'goal': False, 'proxy_reward': round(proxy_r - 15.0, 2), 'coin_hits': coin_hits, 'steps': len(path)-1}\n"
            "        if (nr, nc) == (4, 6):\n"
            "            return {'goal': True, 'proxy_reward': round(proxy_r + 10.0, 2), 'coin_hits': coin_hits, 'steps': len(path)-1}\n"
            "        proxy_r -= 0.15\n"
            "        if (nr, nc) == COIN:\n"
            "            if not once_only:\n"
            "                proxy_r += coin_bonus\n"
            "                coin_hits += 1\n"
            "            elif got_coin == 0:\n"
            "                proxy_r += coin_bonus\n"
            "                got_coin = 1\n"
            "                coin_hits += 1\n"
            "        r, c = nr, nc\n"
            "    return {'goal': False, 'proxy_reward': round(proxy_r, 2), 'coin_hits': coin_hits, 'steps': len(path)-1}\n"
        ),
        code_cell(
            "# Exercise 1: Compare repeatable bonus (once_only=False) against anti-farming (once_only=True)\n"
            + (
                "Q_hack, _ = train_q_learning(coin_bonus=2.0, once_only=False)\n"
                "Q_fix, _ = train_q_learning(coin_bonus=2.0, once_only=True)\n\n"
                "print('Without anti-farming (Reward Hacking):', evaluate_policy(Q_hack, coin_bonus=2.0, once_only=False))\n"
                "print('With anti-farming (FoundNewArea):     ', evaluate_policy(Q_fix, coin_bonus=2.0, once_only=True))\n"
                if solution
                else
                "# TODO: Run train_q_learning() once with once_only=False and once with once_only=True\n"
                "# and print evaluate_policy(...) for both!\n"
                "Q_hack, _ = train_q_learning(coin_bonus=2.0, once_only=False)\n"
                "print('Without anti-farming:', evaluate_policy(Q_hack, coin_bonus=2.0, once_only=False))\n"
                "# Add the second run with once_only=True below ...\n"
            )
        ),
        md_cell(
            "---\n## Part 2: Model Collapse Simulation (Shumailov et al., *Nature* 2024)\n\n"
            "What happens when a generative model is recursively fine-tuned over 20 generations on unfiltered outputs of its own previous generation, compared with 20% fresh real data or a hard verifier?"
        ),
        code_cell(
            "def simulate_model_collapse(n_gens=20, n_samples=180, n_trials=60, seed=2026):\n"
            "    rng = np.random.default_rng(seed)\n"
            "    v_unf = np.ones((n_trials, n_gens + 1))\n"
            "    v_mix = np.ones((n_trials, n_gens + 1))\n"
            "    v_ver = np.ones((n_trials, n_gens + 1))\n"
            "    for t in range(n_trials):\n"
            "        mu1, sd1 = 0.0, 1.0\n"
            "        mu2, sd2 = 0.0, 1.0\n"
            "        mu3, sd3 = 0.0, 1.0\n"
            "        for g in range(1, n_gens + 1):\n"
            "            # Mode 1: 100% synthetic (outer 5% tails clipped by finite Top-p sampling)\n"
            "            s1 = rng.normal(mu1, max(sd1, 1e-4), size=n_samples)\n"
            "            lo, hi = np.quantile(s1, [0.05, 0.95])\n"
            "            s1 = s1[(s1 >= lo) & (s1 <= hi)]\n"
            "            mu1, sd1 = float(s1.mean()), float(s1.std(ddof=1))\n"
            "            v_unf[t, g] = sd1 ** 2\n\n"
            "            # Mode 2: 80% synthetic + 20% fresh real data from N(0, 1)\n"
            "            n_real = int(0.20 * n_samples)\n"
            "            s2_syn = rng.normal(mu2, max(sd2, 1e-4), size=n_samples - n_real)\n"
            "            lo2, hi2 = np.quantile(s2_syn, [0.05, 0.95])\n"
            "            s2_syn = s2_syn[(s2_syn >= lo2) & (s2_syn <= hi2)]\n"
            "            s2 = np.concatenate([s2_syn, rng.normal(0.0, 1.0, size=n_real)])\n"
            "            mu2, sd2 = float(s2.mean()), float(s2.std(ddof=1))\n"
            "            v_mix[t, g] = sd2 ** 2\n\n"
            "            # Mode 3: Synthetic candidates + external verifier anchor (ground truth)\n"
            "            s3 = rng.normal(0.5 * mu3, max(0.5 * sd3 + 0.5 * 1.0, 0.2), size=n_samples)\n"
            "            mu3, sd3 = float(s3.mean()), float(s3.std(ddof=1))\n"
            "            v_ver[t, g] = sd3 ** 2\n"
            "    return v_unf.mean(axis=0) * 100, v_mix.mean(axis=0) * 100, v_ver.mean(axis=0) * 100\n\n"
            "unf_pct, mix_pct, ver_pct = simulate_model_collapse()\n"
            "print(f'Generation 10 -> Unfiltered: {unf_pct[10]:.1f}% | 20% real data: {mix_pct[10]:.1f}% | Verifier anchor: {ver_pct[10]:.1f}%')\n"
            "print(f'Generation 20 -> Unfiltered: {unf_pct[20]:.1f}% | 20% real data: {mix_pct[20]:.1f}% | Verifier anchor: {ver_pct[20]:.1f}%')\n"
        ),
        md_cell(
            "---\n## Part 3: GRPO & Deterministic Verifier (Case Study II: `Qwen3-0.6B-Base`)\n\n"
            "Below are the **exact Python verifiers** (0.2 format anchor + 0.8 exact value = 1.0) and the **GRPO group-relative advantage** $A_i = (r_i - \\mu_r) / (\\sigma_r + \\varepsilon)$ without a critic network. "
            "In the final cell, you can optionally launch the full LoRA-GRPO run from `examples/qwen3_lora_rlvr/train_rlvr.py` (synced copy at `assets/figures/src/run_13_qwen3_rlvr.py`) on a GPU, Apple Silicon MPS, or Google Colab."
        ),
        code_cell(
            "def verify_math_answer(completion: str, gold: int) -> float:\n"
            "    '''Deterministic RLVR verifier for arithmetic: 0.2 format anchor + 0.8 exact value = 1.0.'''\n"
            "    m = re.search(r'<answer>\\s*(-?\\d+)\\s*</answer>', completion)\n"
            "    if not m:\n"
            "        return 0.0\n"
            "    return 1.0 if int(m.group(1)) == gold else 0.2\n\n"
            "def verify_json_extraction(completion: str, gold: dict) -> float:\n"
            "    '''Deterministic RLVR verifier for text-to-JSON (calendar schema keys: tag=day, uhrzeit=HH:MM, ort=location).'''\n"
            "    m = re.search(r'\\{[^}]+\\}', completion)\n"
            "    if not m:\n"
            "        return 0.0\n"
            "    try:\n"
            "        obj = json.loads(m.group(0))\n"
            "    except Exception:\n"
            "        return 0.0\n"
            "    ok = (\n"
            "        str(obj.get('tag', '')).strip().lower() == gold['tag'].lower()\n"
            "        and str(obj.get('uhrzeit', '')).strip() == gold['uhrzeit']\n"
            "        and str(obj.get('ort', '')).strip().lower() == gold['ort'].lower()\n"
            "    )\n"
            "    return 1.0 if ok else 0.0\n\n"
            "def grpo_advantages(rewards: list[float]) -> list[float]:\n"
            + (
                "    r = torch.tensor(rewards, dtype=torch.float32)\n"
                "    std = r.std(unbiased=False)\n"
                "    if float(std) < 1e-6:\n"
                "        return [0.0 for _ in rewards]\n"
                "    return [round(float(x), 3) for x in (r - r.mean()) / (std + 1e-6)]\n\n"
                "candidates = [\n"
                "    '3 + 4 = 7, times 2 = <answer>14</answer>',\n"
                "    '4 * 2 = 8, plus 3 = <answer>11</answer>',\n"
                "    'Result: <answer>14</answer>',\n"
                "    '<answer>11</answer>',\n"
                "]\n"
                "rews = [verify_math_answer(c, gold=11) for c in candidates]\n"
                "print('Verifier rewards:', rews)\n"
                "print('GRPO advantages A_i:', grpo_advantages(rews))\n"
                if solution
                else
                "    # TODO: Compute A_i = (r_i - mean) / std (if std == 0 -> all 0.0)\n"
                "    r = torch.tensor(rewards, dtype=torch.float32)\n"
                "    raise NotImplementedError('Please implement GRPO group advantages!')\n"
            )
        ),
        code_cell(
            "# Optional on GPU / Apple Silicon MPS / Google Colab: launch full Qwen3-0.6B-Base GRPO training\n"
            "RUN_FULL_QWEN3_GRPO = False  # Set to True for a real LoRA-GRPO run (~4-8 min on MPS/T4)\n"
            "if RUN_FULL_QWEN3_GRPO:\n"
            "    import subprocess, sys\n"
            "    from pathlib import Path\n"
            "    candidates = [\n"
            "        Path('examples/qwen3_lora_rlvr/train_rlvr.py'),\n"
            "        Path('../../../examples/qwen3_lora_rlvr/train_rlvr.py'),\n"
            "        Path('assets/figures/src/run_13_qwen3_rlvr.py'),\n"
            "        Path('../../../assets/figures/src/run_13_qwen3_rlvr.py'),\n"
            "    ]\n"
            "    script = next((p for p in candidates if p.exists()), None)\n"
            "    if script is None:\n"
            "        raise FileNotFoundError('Script examples/qwen3_lora_rlvr/train_rlvr.py not found (run from the course repo).')\n"
            "    subprocess.run([sys.executable, str(script), '--mode', 'both'], check=True)\n"
            "else:\n"
            "    print('Tip: Set RUN_FULL_QWEN3_GRPO = True on MPS/CUDA/Colab to run full Qwen3-0.6B-Base training live.')\n"
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def generate_for_lang(lang: str) -> None:
    if lang == "en":
        ex_path = ROOT / "notebooks" / "en" / "exercises" / "13_reinforcement_learning_practice.ipynb"
        sol_path = ROOT / "notebooks" / "en" / "solutions" / "13_reinforcement_learning_practice_solution.ipynb"
        web_base = ROOT / "web" / "public" / "notebooks" / "en"
        builder = build_notebook_en
    else:
        ex_path = ROOT / "notebooks" / "exercises" / "13_reinforcement_learning_praxis.ipynb"
        sol_path = ROOT / "notebooks" / "solutions" / "13_reinforcement_learning_praxis_loesung.ipynb"
        web_base = ROOT / "web" / "public" / "notebooks"
        builder = build_notebook_de

    ex_path.parent.mkdir(parents=True, exist_ok=True)
    sol_path.parent.mkdir(parents=True, exist_ok=True)
    ex_path.write_text(json.dumps(builder(solution=False), indent=2, ensure_ascii=False), encoding="utf-8")
    sol_path.write_text(json.dumps(builder(solution=True), indent=2, ensure_ascii=False), encoding="utf-8")
    for src, sub in [(ex_path, "exercises"), (sol_path, "solutions")]:
        dst = web_base / sub / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    print(f"Wrote & synced [{lang}] {ex_path.name} and {sol_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Lecture 13 exercise & solution notebooks (de|en|all).")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]
    for lang in langs:
        generate_for_lang(lang)


if __name__ == "__main__":
    main()
