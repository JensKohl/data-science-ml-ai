#!/usr/bin/env python3
"""Reproduzierbares Grafik-Skript für Vorlesung 01 (& Vorlesung 04) / Reproducible figure script (DE & EN).

Erzeugt eine eigene, gestochen scharfe Kalifornien-Karte aus dem Public-Domain-Datensatz
California Housing (Pace & Barry, 1997; US-Zensus 1990):
  DE: assets/figures/01-california-housing-karte.png
  EN: assets/figures/en/01-california-housing-karte.png

Aufruf:
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python assets/figures/src/01_generate_figures.py --lang all
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "datasets"
FIG_DIR = ROOT / "assets" / "figures"

LABELS = {
    "de": {
        "cbar_label": "Median-Hauswert (in 1.000 US-Dollar)",
        "cbar_ticks": ["100 Tsd. $", "200 Tsd. $", "300 Tsd. $", "400 Tsd. $", "500+ Tsd. $"],
        "pop_label": lambda p: f"{p:,}".replace(",", ".") + " Einw.",
        "legend_title": "Bevölkerung je Bezirk",
        "title": "Kalifornien: Median-Hauswerte & Bevölkerungsdichte (20.640 Bezirke)",
        "xlabel": "Längengrad (° West)",
        "ylabel": "Breitengrad (° Nord)",
        "footnote": "Eigene Darstellung auf Basis von Pace & Barry (1997), US-Zensus 1990 (Public Domain).",
    },
    "en": {
        "cbar_label": "Median House Value (in $1,000s)",
        "cbar_ticks": ["$100k", "$200k", "$300k", "$400k", "$500k+"],
        "pop_label": lambda p: f"{p:,} residents",
        "legend_title": "District Population",
        "title": "California: Median House Values & Population Density (20,640 Districts)",
        "xlabel": "Longitude (° West)",
        "ylabel": "Latitude (° North)",
        "footnote": "Own illustration adapted from Pace & Barry (1997), 1990 US Census (Public Domain).",
    },
}


def build_california_housing_map(lang: str = "de") -> None:
    lbl = LABELS[lang]
    df = pd.read_csv(DATA_DIR / "california_housing.csv")
    # Sort ascending by house value so high-value coastal districts remain clearly visible
    df = df.sort_values("MedHouseVal", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.6, 6.0), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    # Subtle grid and clean spines
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cbd5e1")
        ax.spines[sp].set_linewidth(0.9)
    ax.grid(True, color="#e2e8f0", linewidth=0.7, linestyle="-")
    ax.set_axisbelow(True)

    # Point area proportional to population (capped gently for extreme outlier blocks)
    pop_clipped = np.clip(df["Population"].values, 80, 18_000)
    sizes = 4.0 + (pop_clipped / 180.0)
    vals_k = df["MedHouseVal"].values * 100.0  # in $1,000s

    sc = ax.scatter(
        df["Longitude"].values,
        df["Latitude"].values,
        s=sizes,
        c=vals_k,
        cmap="viridis",
        vmin=50.0,
        vmax=500.0,
        alpha=0.52,
        edgecolors="none",
        rasterized=True,
    )

    # Geographic aspect ratio correction at ~37 deg latitude
    ax.set_aspect(1.0 / np.cos(np.deg2rad(37.0)))
    ax.set_xlim(-125.0, -113.8)
    ax.set_ylim(32.1, 42.3)

    # Subtle city orientation labels (clean, non-overlapping)
    cities = [
        ("San Francisco", -122.42, 37.77, (-124.85, 36.45)),
        ("Sacramento", -121.49, 38.58, (-119.35, 39.65)),
        ("Los Angeles", -118.24, 34.05, (-121.55, 33.40)),
        ("San Diego", -117.16, 32.72, (-115.65, 32.55)),
    ]
    for name, lon, lat, (tx, ty) in cities:
        ax.annotate(
            name,
            xy=(lon, lat),
            xytext=(tx, ty),
            fontsize=8.8,
            fontweight="600",
            color="#1e293b",
            ha="left" if tx > lon else "left",
            va="center",
            arrowprops=dict(arrowstyle="-", color="#475569", lw=0.85, shrinkA=2, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.92, lw=0.7),
            zorder=5,
        )

    # Colorbar for median house value
    cbar = fig.colorbar(sc, ax=ax, fraction=0.042, pad=0.03, aspect=26)
    cbar.solids.set(alpha=1.0)
    cbar.set_label(lbl["cbar_label"], color="#1e293b", fontsize=9.8, fontweight="600", labelpad=8)
    cbar.set_ticks([100, 200, 300, 400, 500])
    cbar.set_ticklabels(lbl["cbar_ticks"])
    cbar.ax.tick_params(colors="#334155", labelsize=8.8)
    cbar.outline.set_edgecolor("#cbd5e1")

    # Size legend for district population in upper right
    legend_pops = [1_000, 5_000, 15_000]
    handles = [
        ax.scatter([], [], s=4.0 + p / 180.0, c="#156082", alpha=0.65, edgecolors="#ffffff", linewidths=0.5,
                   label=lbl["pop_label"](p))
        for p in legend_pops
    ]
    leg = ax.legend(
        handles=handles,
        title=lbl["legend_title"],
        loc="upper right",
        frameon=True,
        fontsize=8.6,
        title_fontsize=8.9,
        labelspacing=0.65,
        borderpad=0.65,
    )
    leg.get_frame().set_facecolor("#ffffff")
    leg.get_frame().set_edgecolor("#cbd5e1")
    leg.get_frame().set_alpha(0.94)
    leg.get_title().set_color("#1e293b")
    leg.get_title().set_fontweight("600")
    for txt in leg.get_texts():
        txt.set_color("#334155")

    ax.set_title(
        lbl["title"],
        color="#0f172a",
        fontsize=11.4,
        fontweight="bold",
        pad=11,
    )
    ax.set_xlabel(lbl["xlabel"], color="#1e293b", fontsize=10.0, fontweight="600", labelpad=6)
    ax.set_ylabel(lbl["ylabel"], color="#1e293b", fontsize=10.0, fontweight="600", labelpad=6)
    ax.tick_params(colors="#334155", labelsize=9.0)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}°"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}°"))

    fig.text(
        0.015,
        0.012,
        lbl["footnote"],
        fontsize=7.8,
        color="#64748b",
    )

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    out_dir = FIG_DIR / "en" if lang == "en" else FIG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "01-california-housing-karte.png"
    fig.savefig(out_path, facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Lecture 01 figures (DE / EN).")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="all")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]
    for lang in langs:
        build_california_housing_map(lang)


if __name__ == "__main__":
    main()
