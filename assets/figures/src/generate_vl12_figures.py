#!/usr/bin/env python3
"""
Erzeugt das quantitative Diagramm fuer Vorlesung 12:
  - 12-token-kosten-quadratisch.png
    Vergleicht das quadratische Wachstum kumulierter Input-Tokens im zustandslosen
    ReAct-Loop (1..15 Schritte) ohne Optimierung vs. mit Sub-Agent-Kontext-Isolation
    vs. effektiv verrechneten Kosten mit Prompt Caching (~85 % Rabatt auf Cache-Praefix).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def dest_dirs(lang: str) -> list[Path]:
    sub = "en" if lang == "en" else ""
    return [
        ROOT / "assets" / "figures" / sub if sub else ROOT / "assets" / "figures",
        ROOT / "web" / "public" / "figures" / sub if sub else ROOT / "web" / "public" / "figures",
        ROOT / "slides" / "public" / "figures" / sub if sub else ROOT / "slides" / "public" / "figures",
    ]


LABELS = {
    "de": {
        "leg_raw": "Ohne Isolation / ohne Caching",
        "leg_iso": "Mit Sub-Agent-Isolation + Skills",
        "leg_cache": "Effektive Kosten mit Prompt Caching",
        "ann_raw": "{v:.0f}k Tokens\n(quadratisch!)",
        "ann_iso": "{v:.0f}k Tokens",
        "ann_cache": "~{v:.0f}k Äquiv.",
        "t1": "A) Quadratische Token-Falle im zustandslosen Loop",
        "x1": "Anzahl ReAct-Schritte k pro Nutzeranfrage",
        "y1": "Kumulierte Input-Tokens (in Tausend)",
        "bars": [
            "Naiver Loop\n(Rohtext im Chat)",
            "Sub-Agent-Isolation\n+ Progressive Skills",
            "Prompt Caching\n(~85 % Präfix-Rabatt)",
        ],
        "bar_fmt": "{v}k\n({pct:.0f} %)",
        "t2": "B) Effekt bei 12 Schritten (Typische Recherche-Aufgabe)",
        "y2": "Effektiv verrechnete Input-Tokens (k)",
        "dec": ",",
    },
    "en": {
        "leg_raw": "No isolation / no caching",
        "leg_iso": "With sub-agent isolation + skills",
        "leg_cache": "Effective cost with Prompt Caching",
        "ann_raw": "{v:.0f}k tokens\n(quadratic!)",
        "ann_iso": "{v:.0f}k tokens",
        "ann_cache": "~{v:.0f}k equiv.",
        "t1": "A) Quadratic Token Trap in a Stateless Loop",
        "x1": "Number of ReAct steps k per user query",
        "y1": "Cumulative input tokens (in thousands)",
        "bars": [
            "Naive loop\n(raw text in chat)",
            "Sub-agent isolation\n+ Progressive Skills",
            "Prompt Caching\n(~85% prefix discount)",
        ],
        "bar_fmt": "{v}k\n({pct:.0f}%)",
        "t2": "B) Impact at 12 Steps (Typical Research Task)",
        "y2": "Effectively billed input tokens (k)",
        "dec": ".",
    },
}


def render_for_lang(lang: str) -> None:
    L = LABELS[lang]
    steps = np.arange(1, 16)
    base_sys = 1800  # System-Prompt + Guardrails + Tool-Schemas
    per_step_raw = 1400  # z. B. lange Web-/Job-Tool-Ausgaben ohne Isolation
    per_step_isolated = 320  # mit Sub-Agent-Zusammenfassung + Progressive Disclosure

    # Kumulierte Input-Tokens ueber k Schritte: sum_{i=1..k} (base + (i-1)*delta)
    cum_raw = np.array([sum(base_sys + (i - 1) * per_step_raw for i in range(1, k + 1)) for k in steps])
    cum_isolated = np.array([sum(base_sys + (i - 1) * per_step_isolated for i in range(1, k + 1)) for k in steps])

    # Mit Prompt Caching: neuer Anteil (100 %) + bereits gesendetes Praefix (~15 % effektive Kosten)
    eff_cached_raw = np.array(
        [
            sum(
                (base_sys if i == 1 else per_step_raw)
                + (0 if i == 1 else 0.15 * (base_sys + (i - 2) * per_step_raw))
                for i in range(1, k + 1)
            )
            for k in steps
        ]
    )

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "DejaVu Sans", "Arial"],
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 1.0,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Kumulierte Input-Tokens (quadratische Kostenfalle)
    ax1.plot(steps, cum_raw / 1000, marker="o", linewidth=2.6, color="#b91c1c", label=L["leg_raw"])
    ax1.plot(steps, cum_isolated / 1000, marker="s", linewidth=2.5, color="#0f5c6e", label=L["leg_iso"])
    ax1.plot(steps, eff_cached_raw / 1000, marker="^", linewidth=2.5, linestyle="--", color="#1a7a6d", label=L["leg_cache"])

    ax1.fill_between(steps, cum_isolated / 1000, cum_raw / 1000, color="#b91c1c", alpha=0.08)
    ax1.annotate(
        L["ann_raw"].format(v=cum_raw[-1] / 1000),
        xy=(15, cum_raw[-1] / 1000),
        xytext=(10.0, 152),
        fontsize=9.5,
        fontweight="bold",
        color="#b91c1c",
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.6},
    )
    ax1.annotate(
        L["ann_iso"].format(v=cum_isolated[-1] / 1000),
        xy=(15, cum_isolated[-1] / 1000),
        xytext=(10.8, 78),
        fontsize=9.5,
        fontweight="bold",
        color="#0f5c6e",
        arrowprops={"arrowstyle": "->", "color": "#0f5c6e", "lw": 1.6},
    )
    ax1.annotate(
        L["ann_cache"].format(v=eff_cached_raw[-1] / 1000),
        xy=(15, eff_cached_raw[-1] / 1000),
        xytext=(10.8, 12),
        fontsize=9.5,
        fontweight="bold",
        color="#1a7a6d",
        arrowprops={"arrowstyle": "->", "color": "#1a7a6d", "lw": 1.6},
    )

    ax1.set_title(L["t1"], fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_xlabel(L["x1"], fontsize=10, color="#334155")
    ax1.set_ylabel(L["y1"], fontsize=10, color="#334155")
    ax1.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax1.set_ylim(0, 190)
    ax1.grid(True, linestyle=":", alpha=0.55, color="#94a3b8")
    ax1.legend(loc="upper left", fontsize=8.6, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    # Panel B: Vergleich bei k = 12 Schritten (Balken)
    k_idx = 11  # k = 12
    labels = L["bars"]
    vals = [cum_raw[k_idx] / 1000, cum_isolated[k_idx] / 1000, eff_cached_raw[k_idx] / 1000]
    colors = ["#b91c1c", "#0f5c6e", "#1a7a6d"]

    bars = ax2.bar(labels, vals, color=colors, width=0.55, edgecolor="#0f172a", linewidth=0.7)
    for b, v in zip(bars, vals):
        pct = 100.0 * v / vals[0]
        v_fmt = f"{v:.1f}".replace(".", L["dec"])
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + 3.2,
            L["bar_fmt"].format(v=v_fmt, pct=pct),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )
    ax2.set_title(L["t2"], fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax2.set_ylabel(L["y2"], fontsize=10, color="#334155")
    ax2.set_ylim(0, 140)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.55, color="#94a3b8")
    ax2.tick_params(axis="x", labelsize=8.8)

    fig.tight_layout(pad=1.6)
    for d in dest_dirs(lang):
        d.mkdir(parents=True, exist_ok=True)
        out = d / "12-token-kosten-quadratisch.png"
        fig.savefig(out, dpi=200, facecolor="#ffffff")
    plt.close(fig)
    print(f"[{lang}] Generated 12-token-kosten-quadratisch.png (k=12: {vals[0]:.1f}k vs {vals[1]:.1f}k vs {vals[2]:.1f}k; k=15: {cum_raw[-1]/1000:.1f}k)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Lecture 12 quantitative figures.")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]
    for lang in langs:
        render_for_lang(lang)


if __name__ == "__main__":
    main()
