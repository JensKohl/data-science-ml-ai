#!/usr/bin/env python3
"""Generate English versions of the 4 Spotify Item2Vec / K-Means / ANN step figures
for Lecture 03 (assets/figures/en/03-spotify-step{1..4}.png).
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "assets" / "figures" / "en"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
    }
)


def make_step1() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(
        5.25,
        5.05,
        "Step 1: Input (Unstructured Playlists)",
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
        color="#1e293b",
    )

    playlists = [
        ("Playlist #1 (Late Night):   [Blinding Lights, Starboy, The Night We Met]", 7.95),
        ("Playlist #2 (Chill Beats):   [Lofi Hip Hop 01, Coffee Shop, Lofi Study]", 7.75),
        ("Playlist #3 (Rock Hits):   [Hotel California, Sweet Child O' Mine, Smells Like Teen Spirit]", 9.95),
        ("Playlist #4 (Synthwave):   [Blinding Lights, Midnight City, Resonance]", 7.95),
        ("Playlist #5 (Focus & Study):  [Lofi Study, Coffee Shop, Rainy Night]", 7.65),
    ]

    ys = [4.05, 3.15, 2.25, 1.35, 0.45]
    for (text, width), y in zip(playlists, ys):
        box = FancyBboxPatch(
            (0.22, y - 0.28),
            width,
            0.58,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor="#eef2f5",
            edgecolor="#aebbc6",
            linewidth=1.6,
        )
        ax.add_patch(box)
        ax.text(
            0.38,
            y + 0.01,
            text,
            ha="left",
            va="center",
            fontsize=13.5,
            color="#1e293b",
        )

    plt.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "03-spotify-step1.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_step2() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.5), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.axis("off")

    ax.set_title(
        "Step 2: Embedding / Transformation (Item2Vec: 128-D Space)",
        fontsize=18,
        fontweight="bold",
        color="#1e293b",
        pad=14,
    )

    col_labels = ["Song Title", "Dim 1", "Dim 2", "Dim 3", "... (128d)", "Dim 128"]
    rows = [
        ["Blinding Lights", "0.428", "-0.105", "+0.891", "...", "+0.034"],
        ["Midnight City", "0.395", "-0.112", "+0.844", "...", "+0.051"],
        ["Sweet Child O' Mine", "-0.712", "+0.540", "-0.210", "...", "-0.618"],
        ["Lofi Study", "+0.012", "+0.915", "-0.620", "...", "+0.412"],
    ]

    tbl = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.0, 1.0, 0.94],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11.5)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#0f172a")
        cell.set_linewidth(1.4)
        if r == 0:
            cell.set_facecolor("#1e3566")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#f8fafc")
            cell.get_text().set_color("#1e293b")

    plt.tight_layout(pad=0.35)
    fig.savefig(OUT_DIR / "03-spotify-step2.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_step3() -> None:
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # 3 synthetic mood clusters matching original layout
    lofi = rng.normal(loc=[-2.5, 8.8], scale=[0.62, 0.52], size=(36, 2))
    synth = rng.normal(loc=[4.6, 1.9], scale=[0.58, 0.58], size=(36, 2))
    rock = rng.normal(loc=[-6.4, -6.5], scale=[0.75, 0.62], size=(36, 2))

    # Fixed anchor coordinates for labeled tracks
    pts = {
        "Coffee Shop": (-2.9, 9.35, "#23a364", (-0.8, 10.35), "left"),
        "Lofi Study": (-2.3, 8.1, "#23a364", (-0.8, 7.3), "left"),
        "Midnight City": (4.9, 2.35, "#425673", (3.8, 4.05), "right"),
        "Blinding Lights": (4.5, 1.35, "#425673", (3.8, 0.45), "right"),
        "Hotel California": (-6.9, -5.9, "#d64550", (-4.1, -4.6), "left"),
        "Sweet Child O' Mine": (-6.3, -7.1, "#d64550", (-3.9, -7.45), "left"),
    }

    ax.grid(True, color="#e2e8f0", linewidth=0.9, zorder=0)
    ax.scatter(lofi[:, 0], lofi[:, 1], s=78, color="#3bbf7e", alpha=0.82, label="Lo-Fi / Study", zorder=2)
    ax.scatter(synth[:, 0], synth[:, 1], s=78, color="#5f7290", alpha=0.82, label="Synthwave / Pop", zorder=2)
    ax.scatter(rock[:, 0], rock[:, 1], s=78, color="#e66c75", alpha=0.82, label="Classic Rock", zorder=2)

    for label, (px, py, col, (tx, ty), ha) in pts.items():
        ax.scatter([px], [py], s=115, color=col, edgecolor="#0f172a", linewidth=1.6, zorder=4)
        ax.annotate(
            label,
            xy=(px, py),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=12.5,
            fontweight="bold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=col, linewidth=1.6),
            arrowprops=dict(arrowstyle="-", color=col, lw=1.6),
            zorder=5,
        )

    ax.set_xlim(-9.3, 7.2)
    ax.set_ylim(-9.2, 11.8)
    ax.set_title(
        "Step 3: K-Means Pre-Filtering in Vector Space (2D t-SNE Projection)",
        fontsize=15.5,
        fontweight="bold",
        color="#1e293b",
        pad=12,
    )
    ax.set_xlabel("t-SNE Dimension 1 (for 2D visualization only)", fontsize=12, color="#334155", labelpad=8)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=12, color="#334155", labelpad=8)
    ax.tick_params(colors="#334155", labelsize=10.5)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=11.5, borderpad=0.7)

    plt.tight_layout(pad=0.5)
    fig.savefig(OUT_DIR / "03-spotify-step3.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_step4() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.grid(True, color="#e2e8f0", linewidth=0.9, zorder=0)

    catalog = np.array(
        [
            [4.02, 4.18],
            [4.20, 4.07],
            [4.40, 4.40],
            [4.45, 5.48],
            [4.68, 5.33],
            [4.83, 4.74],
            [4.91, 5.88],
            [4.95, 4.46],
            [5.07, 4.38],
            [5.13, 4.74],
            [5.13, 4.03],
            [5.19, 3.98],
            [5.38, 5.23],
            [5.38, 5.01],
            [5.82, 5.71],
        ]
    )
    neighbors = {
        "#1: Midnight City": (4.90, 5.19, (5.20, 5.48), "left"),
        "#2: Starboy": (4.82, 5.15, (4.43, 5.18), "right"),
        "#3: Resonance": (4.92, 4.73, (5.20, 4.56), "left"),
    }
    star_x, star_y = 5.00, 5.00

    ax.scatter(
        catalog[:, 0],
        catalog[:, 1],
        s=125,
        color="#9aa7b8",
        edgecolor="#475569",
        linewidth=1.1,
        label="Catalog songs in local cluster",
        zorder=2,
    )

    radius_circle = Circle(
        (star_x, star_y),
        0.34,
        fill=False,
        edgecolor="#169c49",
        linestyle=(0, (4, 3)),
        linewidth=2.6,
        label="Local search radius (ANN)",
        zorder=3,
    )
    ax.add_patch(radius_circle)

    for label, (nx, ny, (tx, ty), ha) in neighbors.items():
        ax.plot([star_x, nx], [star_y, ny], linestyle="--", color="#475569", linewidth=1.6, zorder=3)
        ax.scatter([nx], [ny], s=135, color="#16a34a", edgecolor="#15803d", linewidth=1.0, zorder=4)
        ax.annotate(
            label,
            xy=(nx, ny),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=12.5,
            fontweight="bold",
            color="#15803d",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#16a34a", linewidth=1.6),
            arrowprops=dict(arrowstyle="-", color="#16a34a", lw=1.5),
            zorder=5,
        )

    ax.scatter(
        [star_x],
        [star_y],
        marker="*",
        s=480,
        color="#d61f3c",
        edgecolor="#881337",
        linewidth=1.0,
        label='Current song: "Blinding Lights"',
        zorder=6,
    )

    ax.set_xlim(3.92, 5.95)
    ax.set_ylim(3.88, 6.02)
    ax.set_title(
        "Step 4: Real-Time Recommendation via Approximate Nearest Neighbors (ANN)",
        fontsize=15.0,
        fontweight="bold",
        color="#1e293b",
        pad=12,
    )
    ax.set_xlabel("Vector Dimension 1 (schematic 2D view)", fontsize=12, color="#334155", labelpad=8)
    ax.set_ylabel("Vector Dimension 2", fontsize=12, color="#334155", labelpad=8)
    ax.tick_params(colors="#334155", labelsize=10.5)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=11, borderpad=0.6)

    plt.tight_layout(pad=0.5)
    fig.savefig(OUT_DIR / "03-spotify-step4.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_step1()
    make_step2()
    make_step3()
    make_step4()
    print(f"Generated 4 English Spotify step figures in {OUT_DIR}")
