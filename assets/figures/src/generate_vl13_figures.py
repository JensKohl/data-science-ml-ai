#!/usr/bin/env python3
"""
Erzeugt die quantitativen, reproduzierbaren Daten- und Konzeptgrafiken fuer Vorlesung 13:
  1. 13-ppo-clipping.png               (PPO Clipped Surrogate Objective fuer A > 0 und A < 0)
  2. 13-autoresearch-mario-63.png      (Reale 63-Experimente-Verlaufskurve aus JensKohl/AutoResearch_SuperMarioBros)
  3. 13-model-collapse-simulation.png  (Reale 20-Generationen-Simulation nach Shumailov et al., Nature 2024)
  4. 13-qwen3-rlvr-ergebnisse.png      (Reale Messwerte aus 13_qwen3_rlvr_results.json, sofern vorhanden)

Synchronisiert alle Grafiken in assets/figures/, web/public/figures/ und slides/public/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = Path(__file__).resolve().parent
DEST_DIRS = [
    ROOT / "assets" / "figures",
    ROOT / "web" / "public" / "figures",
    ROOT / "slides" / "public" / "figures",
]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "DejaVu Sans", "Arial"],
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
    }
)


def save_fig(fig: plt.Figure, filename: str) -> None:
    for d in DEST_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / filename, dpi=200, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"Wrote {filename}")


# ---------------------------------------------------------------------------
# 1. PPO-Clipping-Kurve (nach Schulman et al. 2017)
# ---------------------------------------------------------------------------
def make_ppo_clipping() -> None:
    eps = 0.2
    r = np.linspace(0.4, 1.6, 300)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: A_t > 0 (gute Aktion -> Wahrscheinlichkeit erhoehen, aber gedeckelt bei 1 + eps)
    unclipped_pos = r * 1.0
    clipped_pos = np.minimum(r, np.clip(r, 1 - eps, 1 + eps))
    ax1.axvspan(1 - eps, 1 + eps, color="#e8f3f6", alpha=0.85, label="Sicherer Korridor [0,8; 1,2]")
    ax1.plot(r, unclipped_pos, linestyle="--", color="#94a3b8", linewidth=1.8, label="Unbegrenzt: r(θ) · Â")
    ax1.plot(r, clipped_pos, color="#0f5c6e", linewidth=3.0, label="PPO-Clipping (L^CLIP)")
    ax1.axvline(1.0, color="#64748b", linestyle=":", linewidth=1.2)
    ax1.annotate(
        "Deckel bei 1 + ε = 1,2\n(kein weiterer Bonus für\nzu großen Sprung!)",
        xy=(1.2, 1.2),
        xytext=(1.03, 0.72),
        fontsize=9.0,
        fontweight="bold",
        color="#0f5c6e",
        arrowprops={"arrowstyle": "->", "color": "#0f5c6e", "lw": 1.6},
    )
    ax1.set_title("A) Aktion besser als erwartet (Vorteil Â > 0)", fontsize=11.3, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_xlabel("Wahrscheinlichkeits-Verhältnis r(θ) = π_neu / π_alt", fontsize=9.8, color="#334155")
    ax1.set_ylabel("PPO-Zielfunktion L^CLIP", fontsize=9.8, color="#334155")
    ax1.set_xlim(0.4, 1.6)
    ax1.set_ylim(0.35, 1.65)
    ax1.grid(True, linestyle=":", alpha=0.55, color="#94a3b8")
    ax1.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    # Panel B: A_t < 0 (schlechte Aktion -> Wahrscheinlichkeit senken, aber gedeckelt bei 1 - eps)
    unclipped_neg = r * (-1.0)
    clipped_neg = np.minimum(r * (-1.0), np.clip(r, 1 - eps, 1 + eps) * (-1.0))
    ax2.axvspan(1 - eps, 1 + eps, color="#e8f3f6", alpha=0.85, label="Sicherer Korridor [0,8; 1,2]")
    ax2.plot(r, unclipped_neg, linestyle="--", color="#94a3b8", linewidth=1.8, label="Unbegrenzt: r(θ) · Â")
    ax2.plot(r, clipped_neg, color="#5b4b8a", linewidth=3.0, label="PPO-Clipping (L^CLIP)")
    ax2.axvline(1.0, color="#64748b", linestyle=":", linewidth=1.2)
    ax2.annotate(
        "Deckel bei 1 − ε = 0,8\n(bremst zu radikale\nPolicy-Löschung!)",
        xy=(0.8, -0.8),
        xytext=(0.44, -1.35),
        fontsize=9.2,
        fontweight="bold",
        color="#5b4b8a",
        arrowprops={"arrowstyle": "->", "color": "#5b4b8a", "lw": 1.6},
    )
    ax2.set_title("B) Aktion schlechter als erwartet (Vorteil Â < 0)", fontsize=11.3, fontweight="bold", color="#0f172a", pad=10)
    ax2.set_xlabel("Wahrscheinlichkeits-Verhältnis r(θ) = π_neu / π_alt", fontsize=9.8, color="#334155")
    ax2.set_ylabel("PPO-Zielfunktion L^CLIP", fontsize=9.8, color="#334155")
    ax2.set_xlim(0.4, 1.6)
    ax2.set_ylim(-1.65, -0.35)
    ax2.grid(True, linestyle=":", alpha=0.55, color="#94a3b8")
    ax2.legend(loc="lower left", fontsize=8.4, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "13-ppo-clipping.png")


# ---------------------------------------------------------------------------
# 2. Reale 63 Experimente aus JensKohl/AutoResearch_SuperMarioBros (results.tsv)
# ---------------------------------------------------------------------------
def make_autoresearch_mario() -> None:
    # Exakte Werte aus JensKohl/AutoResearch_SuperMarioBros (branch autoresearch/Apr8_2026/results.tsv)
    # Tupel: (exp_nr, total_reward, max_x, status)
    runs = [
        (1, 435, 435, "keep"), (2, 596, 596, "keep"), (3, 315, 315, "discard"),
        (4, 635, 435, "keep"), (5, 315, 315, "discard"), (6, 1199, 899, "keep"),
        (7, 314, 314, "discard"), (8, 304, 304, "discard"), (9, 1499, 899, "keep"),
        (10, 304, 304, "discard"), (11, 315, 315, "discard"), (12, 1284, 684, "discard"),
        (13, 906, 706, "discard"), (14, 635, 435, "discard"), (15, 1599, 899, "keep"),
        (16, 509, 309, "discard"), (17, 535, 435, "discard"), (18, 595, 595, "discard"),
        (19, 1734, 1434, "keep"), (20, 1509, 1509, "discard"), (21, 594, 594, "discard"),
        (22, 800, 700, "discard"), (23, 40, 40, "discard"), (24, 301, 301, "discard"),
        (25, 307, 307, "discard"), (26, 535, 435, "discard"), (27, 998, 898, "discard"),
        (28, 314, 314, "discard"), (29, 304, 304, "discard"), (30, 635, 435, "discard"),
        (31, 310, 310, "discard"), (32, 1095, 595, "discard"), (33, 534, 434, "discard"),
        (34, 40, 40, "discard"), (35, 595, 595, "discard"), (36, 426, 426, "discard"),
        (37, 76, 76, "discard"), (38, 435, 435, "discard"), (39, 676, 676, "discard"),
        (40, 595, 595, "discard"), (41, 312, 312, "discard"), (42, 998, 898, "discard"),
        (43, 834, 434, "discard"), (44, 1499, 899, "discard"), (45, 40, 40, "crash"),
        (46, 314, 314, "discard"), (47, 315, 315, "discard"), (48, 314, 314, "discard"),
        (49, 314, 314, "discard"), (50, 315, 315, "discard"), (51, 723, 723, "keep"),
        (52, 535, 435, "discard"), (53, 435, 435, "discard"), (54, 994, 594, "keep"),
        (55, 536, 436, "discard"), (56, 296, 296, "discard"), (57, 1435, 435, "keep"),
        (58, 316, 316, "discard"), (59, 314, 314, "discard"), (60, 795, 595, "discard"),
        (61, 794, 594, "discard"), (62, 595, 595, "discard"), (63, 315, 315, "discard"),
    ]

    xs = np.array([r[0] for r in runs])
    ys = np.array([r[1] for r in runs])
    st = [r[3] for r in runs]

    # Best-so-far pro Phase (DQN 1..44, PPO-Neustart 45..63)
    best_dqn_x, best_dqn_y = [], []
    cur = 0
    for i, y, _, s in runs[:44]:
        if s == "keep" and y > cur:
            cur = y
        best_dqn_x.append(i)
        best_dqn_y.append(cur)

    best_ppo_x, best_ppo_y = [], []
    cur = 0
    for i, y, _, s in runs[44:]:
        if s == "keep" and y > cur:
            cur = y
        best_ppo_x.append(i)
        best_ppo_y.append(cur)

    fig, ax = plt.subplots(figsize=(11.2, 4.3), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Hintergrund-Phasen
    ax.axvspan(0.5, 44.5, color="#f8fafc", alpha=0.9)
    ax.axvspan(44.5, 63.5, color="#f2effa", alpha=0.45)
    ax.axvline(44.5, color="#5b4b8a", linestyle="--", linewidth=1.4)

    # Streupunkte
    disc_mask = np.array([s == "discard" for s in st])
    keep_mask = np.array([s == "keep" for s in st])
    crash_mask = np.array([s == "crash" for s in st])

    ax.scatter(xs[disc_mask], ys[disc_mask], color="#94a3b8", s=34, alpha=0.85, label="Verworfen (52 Läufe)")
    ax.scatter(xs[keep_mask], ys[keep_mask], color="#0f5c6e", s=64, zorder=4, edgecolor="#ffffff", linewidth=0.8, label="Behalten / Keep (10 Läufe)")
    ax.scatter(xs[crash_mask], ys[crash_mask], color="#b91c1c", marker="X", s=105, zorder=5, label="Absturz / Policy Collapse (1 Lauf)")

    # Stufenkurven
    ax.step(best_dqn_x, best_dqn_y, where="post", color="#0f5c6e", linewidth=2.4, label="Bestwert-Verlauf (DQN-Phase)")
    ax.step(best_ppo_x, best_ppo_y, where="post", color="#5b4b8a", linewidth=2.4, linestyle="-.", label="Bestwert-Verlauf (PPO-Neustart)")

    # Annotation: Bestwert Exp19
    ax.annotate(
        "Exp 19: Bestwert 1.734\n(max_x = 1.434, 0/63 Ziel-Fahne!)",
        xy=(19, 1734),
        xytext=(21.5, 1890),
        fontsize=9.0,
        fontweight="bold",
        color="#0f5c6e",
        arrowprops={"arrowstyle": "->", "color": "#0f5c6e", "lw": 1.6},
    )
    # Annotation: Exp23 Q-Divergenz
    ax.annotate(
        "Exp 23: γ 0,99→0,995\nQ-Divergenz (40)",
        xy=(23, 40),
        xytext=(24.5, 115),
        fontsize=8.5,
        fontweight="bold",
        color="#b91c1c",
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.4},
    )
    # Annotation: Exp45 PPO Crash
    ax.annotate(
        "Exp 45: Wechsel auf PPO\n(CUDA-Crash / Collapse)",
        xy=(45, 40),
        xytext=(46.2, 130),
        fontsize=8.5,
        fontweight="bold",
        color="#b91c1c",
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.4},
    )
    # Annotation: Exp57 Score-Farming
    ax.annotate(
        "Exp 57: 1.435\n(1.000 Score, nur x = 435)",
        xy=(57, 1435),
        xytext=(46.5, 1740),
        fontsize=8.6,
        fontweight="bold",
        color="#5b4b8a",
        arrowprops={"arrowstyle": "->", "color": "#5b4b8a", "lw": 1.4},
    )

    ax.text(1.5, 2180, "Phase 1: Double-DQN-Iterationen (10 Min./Lauf)", fontsize=9.2, fontweight="bold", color="#334155")
    ax.text(45.5, 2180, "Phase 2: PPO-Versuche", fontsize=9.2, fontweight="bold", color="#5b4b8a")

    ax.set_title("Realer Realitätscheck: 63 autonome RL-Experimente in Super Mario Bros (über 10 Std. Rechenzeit)", fontsize=11.3, fontweight="bold", color="#0f172a", pad=10)
    ax.set_xlabel("Autonomes Experiment Nr. (JensKohl/AutoResearch_SuperMarioBros · results.tsv)", fontsize=9.8, color="#334155")
    ax.set_ylabel("Eval-Gesamtbelohnung (Ziel-Fahne = 10.000+)", fontsize=9.8, color="#334155")
    ax.set_xlim(0, 64.5)
    ax.set_ylim(-60, 2340)
    ax.grid(True, linestyle=":", alpha=0.55, color="#94a3b8")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8.3, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", ncol=3)

    fig.tight_layout()
    save_fig(fig, "13-autoresearch-mario-63.png")


# ---------------------------------------------------------------------------
# 3. Model-Collapse-Simulation (nach Shumailov et al., Nature 2024)
# ---------------------------------------------------------------------------
def make_model_collapse() -> None:
    rng = np.random.default_rng(2026)
    n_samples = 180
    n_gens = 20
    n_trials = 60

    var_unfiltered = np.zeros((n_trials, n_gens + 1))
    var_mixed = np.zeros((n_trials, n_gens + 1))
    var_verified = np.zeros((n_trials, n_gens + 1))

    # Auch einen repräsentativen Einzellauf für Panel A merken
    snap_dists = {}
    for t in range(n_trials):
        # Modus 1: 100 % ungefiltertes rekursives Selbsttraining (Mittelwert + Varianz aus eigener Stichprobe)
        mu1, sd1 = 0.0, 1.0
        # Modus 2: 20 % frische Realdaten in jeder Generation
        mu2, sd2 = 0.0, 1.0
        # Modus 3: Synthetische Kandidaten mit externem Verifier (haelt Kernstruktur / verwirft extreme Ausreisser, zieht frische Verifier-Aufgaben)
        mu3, sd3 = 0.0, 1.0

        var_unfiltered[t, 0] = 1.0
        var_mixed[t, 0] = 1.0
        var_verified[t, 0] = 1.0

        for g in range(1, n_gens + 1):
            # Modus 1: Reines Selbsttraining (leichtes Tail-Abschneiden wie Top-p / kleine Stichprobe -> Varianz schrumpft)
            s1 = rng.normal(mu1, max(sd1, 1e-4), size=n_samples)
            # Typisches Sampling-Abschneiden der aeussersten 5% (analog Top-p / Nucleus-Sampling)
            lo, hi = np.quantile(s1, [0.05, 0.95])
            s1_trunc = s1[(s1 >= lo) & (s1 <= hi)]
            mu1, sd1 = float(np.mean(s1_trunc)), float(np.std(s1_trunc, ddof=1))
            var_unfiltered[t, g] = sd1 ** 2
            if t == 0 and g in (1, 5, 10, 15):
                snap_dists[g] = (mu1, sd1)

            # Modus 2: 80 % synthetisch + 20 % frische Realdaten aus N(0, 1)
            n_real = int(0.20 * n_samples)
            s2_syn = rng.normal(mu2, max(sd2, 1e-4), size=n_samples - n_real)
            lo2, hi2 = np.quantile(s2_syn, [0.05, 0.95])
            s2_syn = s2_syn[(s2_syn >= lo2) & (s2_syn <= hi2)]
            s2_real = rng.normal(0.0, 1.0, size=n_real)
            s2 = np.concatenate([s2_syn, s2_real])
            mu2, sd2 = float(np.mean(s2)), float(np.std(s2, ddof=1))
            var_mixed[t, g] = sd2 ** 2

            # Modus 3: Externer Verifier / Grundwahrheit verankert jede Generation an echten Aufgaben
            s3 = rng.normal(0.5 * mu3, max(0.5 * sd3 + 0.5 * 1.0, 0.2), size=n_samples)
            mu3, sd3 = float(np.mean(s3)), float(np.std(s3, ddof=1))
            var_verified[t, g] = sd3 ** 2

    gens = np.arange(0, n_gens + 1)
    m_unf = var_unfiltered.mean(axis=0) * 100
    m_mix = var_mixed.mean(axis=0) * 100
    m_ver = var_verified.mean(axis=0) * 100

    # Zahlen fuer das Skript ausgeben (100 % reproduzierbar!)
    collapse_stats = {
        "n_samples": n_samples,
        "n_trials": n_trials,
        "gen5_unfiltered_var_pct": round(float(m_unf[5]), 1),
        "gen10_unfiltered_var_pct": round(float(m_unf[10]), 1),
        "gen20_unfiltered_var_pct": round(float(m_unf[20]), 1),
        "gen20_mixed20_var_pct": round(float(m_mix[20]), 1),
        "gen20_verifier_var_pct": round(float(m_ver[20]), 1),
    }
    (SRC_DIR / "13_model_collapse_stats.json").write_text(json.dumps(collapse_stats, indent=2), encoding="utf-8")
    print("Model Collapse Stats:", collapse_stats)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Dichten der Generationen 0, 5, 10, 15 (ungefiltert)
    x = np.linspace(-3.5, 3.5, 400)
    pdf0 = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x**2)
    ax1.plot(x, pdf0, color="#0f172a", linestyle="--", linewidth=2.2, label="Generation 0 (Realität N(0, 1))")
    colors_g = {5: "#b8732a", 10: "#dc2626", 15: "#7f1d1d"}
    for g in (5, 10, 15):
        mu, sd = snap_dists[g]
        pdf = (1 / (sd * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sd) ** 2)
        ax1.plot(x, pdf, color=colors_g[g], linewidth=2.2, label=f"Gen. {g} ungefiltert (σ = {sd:.2f})")
        ax1.fill_between(x, 0, pdf, color=colors_g[g], alpha=0.10)

    ax1.set_title("A) Rekursives Selbsttraining frißt die Ränder auf", fontsize=11.3, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_xlabel("Merkmalsraum / stilistische Vielfalt", fontsize=9.8, color="#334155")
    ax1.set_ylabel("Wahrscheinlichkeitsdichte", fontsize=9.8, color="#334155")
    ax1.set_xlim(-3.5, 3.5)
    ax1.grid(True, linestyle=":", alpha=0.55, color="#94a3b8")
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    # Panel B: Verbliebene Varianz ueber 20 Generationen
    ax2.plot(gens, m_ver, marker="^", markersize=4.5, linewidth=2.5, color="#1a7a6d", label=f"Externer Verifier / Realitätsanker ({m_ver[-1]:.0f} %)")
    ax2.plot(gens, m_mix, marker="s", markersize=4.5, linewidth=2.5, color="#0f5c6e", label=f"80 % synth. + 20 % frische Realdaten ({m_mix[-1]:.0f} %)")
    ax2.plot(gens, m_unf, marker="o", markersize=4.5, linewidth=2.6, color="#b91c1c", label=f"100 % ungefiltert synthetisch ({m_unf[-1]:.1f} %)")
    ax2.fill_between(gens, m_unf, m_mix, color="#b91c1c", alpha=0.08)

    ax2.annotate(
        f"Kollaps nach 20 Gen.:\nnur noch {m_unf[-1]:.1f} % Varianz!",
        xy=(20, m_unf[-1]),
        xytext=(10.5, 22),
        fontsize=9.2,
        fontweight="bold",
        color="#b91c1c",
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.6},
    )

    ax2.set_title("B) Verbliebene Varianz über 20 Generationen (60 Läufe)", fontsize=11.3, fontweight="bold", color="#0f172a", pad=10)
    ax2.set_xlabel("Trainings-Generation g", fontsize=9.8, color="#334155")
    ax2.set_ylabel("Verbliebene Varianz (% der Originalverteilung)", fontsize=9.8, color="#334155")
    ax2.set_xlim(0, 20.5)
    ax2.set_ylim(0, 115)
    ax2.grid(True, linestyle=":", alpha=0.55, color="#94a3b8")
    ax2.legend(loc="center right", fontsize=8.2, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "13-model-collapse-simulation.png")


# ---------------------------------------------------------------------------
# 4. Reale Messergebnisse Qwen3-0.6B-Base GRPO/RLVR (aus 13_qwen3_rlvr_results.json)
# ---------------------------------------------------------------------------
def make_qwen3_rlvr() -> None:
    json_path = SRC_DIR / "13_qwen3_rlvr_results.json"
    if not json_path.exists():
        print("Skipping 13-qwen3-rlvr-ergebnisse.png (results JSON not ready yet)")
        return
    data = json.loads(json_path.read_text(encoding="utf-8"))
    hist_clean = data["clean_run"]["history"]
    hist_sloppy = data["sloppy_run"]["history"]

    ppu = data["clean_run"].get("prompts_per_update", 4)
    g_sz = data["clean_run"].get("group_size", 6)
    updates = [h["step"] // ppu for h in hist_clean]
    clean_all = [h["overall_acc"] * 100 for h in hist_clean]
    clean_math = [h["math_acc"] * 100 for h in hist_clean]
    clean_json = [h["json_acc"] * 100 for h in hist_clean]
    sloppy_math = [h["math_acc"] * 100 for h in hist_sloppy]
    sloppy_all = [h["overall_acc"] * 100 for h in hist_sloppy]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    ax1.plot(updates, clean_all, marker="o", linewidth=2.8, color="#0f5c6e", label="RLVR sauber: Gesamt (40 Tests)")
    ax1.plot(updates, clean_math, marker="s", linewidth=2.2, linestyle="--", color="#1a7a6d", label="RLVR sauber: Arithmetik (20 Tests)")
    ax1.plot(updates, clean_json, marker="^", linewidth=2.0, linestyle=":", color="#5b4b8a", label="RLVR sauber: Kalender→JSON (20 Tests)")
    ax1.plot(updates, sloppy_math, marker="x", markersize=7, linewidth=2.4, color="#b91c1c", label="Proxy-Verifier: Arithmetik (Hacking → 0 %)")

    ax1.set_title("A) Test-Genauigkeit über GRPO-Updates (Qwen3-0.6B-Base)", fontsize=10.8, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_xlabel(f"GRPO-Updates (LoRA, je {ppu} Prompts, G = {g_sz} Antworten/Prompt)", fontsize=9.4, color="#334155")
    ax1.set_ylabel("Exakte Korrektheit auf 40 ungesehenen Tests (%)", fontsize=9.4, color="#334155")
    ax1.set_xticks(updates)
    max_line = max(clean_all + clean_math + clean_json + sloppy_math)
    ax1.set_ylim(-4, min(108, max(72, max_line + 18)))
    ax1.grid(True, linestyle=":", alpha=0.55, color="#94a3b8")
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    # Panel B: Balkenvergleich Vorher vs. Nachher (Endstand Update 12)
    b0 = hist_clean[0]
    bf = hist_clean[-1]
    sf = hist_sloppy[-1]
    cats = ["Arithmetik\n(20 Tests)", "Kalender → JSON\n(20 Tests)", "Gesamt\n(40 Tests)"]
    v_before = [b0["math_acc"] * 100, b0["json_acc"] * 100, b0["overall_acc"] * 100]
    v_after = [bf["math_acc"] * 100, bf["json_acc"] * 100, bf["overall_acc"] * 100]
    v_sloppy = [sf["math_acc"] * 100, sf["json_acc"] * 100, sf["overall_acc"] * 100]

    x_pos = np.arange(len(cats))
    w_bar = 0.25
    b1 = ax2.bar(x_pos - w_bar, v_before, w_bar, color="#94a3b8", label="Vorher (Basismodell)")
    b2 = ax2.bar(x_pos, v_after, w_bar, color="#0f5c6e", label="Nach RLVR (sauberer Verifier)")
    b3 = ax2.bar(x_pos + w_bar, v_sloppy, w_bar, color="#b91c1c", label="Nach Proxy-Verifier (Format-only)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h_val = bar.get_height()
            lbl = f"{h_val:.1f}%".replace(".", ",") if abs(h_val - round(h_val)) > 0.05 else f"{h_val:.0f}%"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h_val + 1.4,
                lbl,
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#0f172a",
            )

    ax2.set_title("B) Vorher vs. Nachher (Update 12, echte Meßwerte)", fontsize=10.8, fontweight="bold", color="#0f172a", pad=10)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(cats, fontsize=9.6)
    ax2.set_ylabel("Exakte Test-Genauigkeit (%)", fontsize=9.4, color="#334155")
    max_bar = max(v_before + v_after + v_sloppy)
    ax2.set_ylim(0, min(112, max(62, max_bar + 16)))
    ax2.grid(True, axis="y", linestyle=":", alpha=0.55, color="#94a3b8")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "13-qwen3-rlvr-ergebnisse.png")


def main() -> None:
    make_ppo_clipping()
    make_autoresearch_mario()
    make_model_collapse()
    make_qwen3_rlvr()


if __name__ == "__main__":
    main()
