#!/usr/bin/env python3
"""Reproduzierbares Grafik-Skript für Vorlesung 03 / Reproducible figure script (DE & EN).

Erzeugt alle 10 programmatischen Diagramme für Vorlesung 03 (Unüberwachtes Lernen):
  DE: assets/figures/03-*.png
  EN: assets/figures/en/03-*.png

Aufruf:
  MPLCONFIGDIR=/tmp/mpl NUMBA_CACHE_DIR=/tmp/numba .venv/bin/python assets/figures/src/03_generate_figures.py --lang en
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_digits, make_blobs, make_moons
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from mlxtend.frequent_patterns import apriori, association_rules
import umap

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = ROOT / "assets" / "figures"
DATA_DIR = ROOT / "datasets"

BG_OUTER = "#14171c"
BG_PANEL = "#1b2028"
GRID_COL = "#28303c"
TEXT_MAIN = "#f0f3f6"
TEXT_MUTED = "#aeb6c0"
PALETTE = ["#4fa3c7", "#5fb49c", "#e0a952"]
SLATE_PT = "#7c98b3"
SEG_COLORS = ["#5fb49c", "#4fa3c7", "#b893d6", "#899eb2"]


def out_dir_for(lang: str) -> Path:
    d = FIG_DIR / "en" if lang == "en" else FIG_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def style_dark_ax(ax, grid: bool = True, ticks: bool = True) -> None:
    ax.set_facecolor(BG_PANEL)
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    if grid:
        ax.grid(True, color=GRID_COL, linewidth=0.8, alpha=0.85)
        ax.set_axisbelow(True)
    if ticks:
        ax.tick_params(colors=TEXT_MUTED, labelsize=9.2)
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def load_loan_data() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    loan = pd.read_csv(DATA_DIR / "Loan_Data.csv")
    X = loan[["ApplicantIncome", "LoanAmount"]].copy()
    X["LoanAmount"] = X["LoanAmount"].fillna(X["LoanAmount"].median())
    iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=0)
    clean_mask = iso.fit_predict(X) == 1
    Xc = X.loc[clean_mask].reset_index(drop=True)
    return X, Xc, clean_mask


def load_retail_data() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    retail_pkl = DATA_DIR / "retail.pkl"
    if retail_pkl.exists():
        df = pd.read_pickle(retail_pkl)
    else:
        df = pd.read_excel(DATA_DIR / "Online Retail.xlsx")

    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    valid = df[
        (~df["InvoiceNo"].str.startswith("C"))
        & df["Description"].notna()
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
    ].copy()
    valid["Description"] = valid["Description"].str.strip()
    valid["LineTotal"] = valid["Quantity"] * valid["UnitPrice"]

    cust_sales = valid.dropna(subset=["CustomerID"]).copy()
    ref_date = cust_sales["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = cust_sales.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda s: (ref_date - s.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("LineTotal", "sum"),
    )
    X_rfm_log = np.column_stack([
        np.log1p(rfm["Recency"]),
        np.log1p(rfm["Frequency"]),
        np.log1p(rfm["Monetary"]),
    ])
    X_rfm_scaled = StandardScaler().fit_transform(X_rfm_log)
    return valid, rfm, X_rfm_scaled


# ---------------------------------------------------------------------------
# 1. 03-skalierung-vergleich.png
# ---------------------------------------------------------------------------
def build_scaling_comparison(lang: str, Xc: pd.DataFrame) -> None:
    km_raw = KMeans(n_clusters=3, random_state=42, n_init=10).fit(Xc.values)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(Xc.values)
    km_sc = KMeans(n_clusters=3, random_state=42, n_init=10).fit(Xs)

    order_raw = np.argsort(km_raw.cluster_centers_[:, 0])
    inv_raw = {old: new for new, old in enumerate(order_raw)}
    lab_raw = np.array([inv_raw[l] for l in km_raw.labels_])
    cent_raw = km_raw.cluster_centers_[order_raw]

    cm = np.zeros((3, 3), dtype=int)
    for a, b in zip(lab_raw, km_sc.labels_):
        cm[a, b] += 1
    r_ind, c_ind = linear_sum_assignment(-cm)
    map_sc = {c: r for r, c in zip(r_ind, c_ind)}
    lab_sc = np.array([map_sc[l] for l in km_sc.labels_])
    cent_sc = np.zeros_like(cent_raw)
    cent_sc_orig = scaler.inverse_transform(km_sc.cluster_centers_)
    for old_c, new_r in map_sc.items():
        cent_sc[new_r] = cent_sc_orig[old_c]

    switched = lab_raw != lab_sc
    n_switched = int(switched.sum())
    pct_switched = n_switched / len(Xc) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1), dpi=160, sharey=True)
    fig.patch.set_facecolor(BG_OUTER)

    v_cuts = [
        0.5 * (cent_raw[0, 0] + cent_raw[1, 0]),
        0.5 * (cent_raw[1, 0] + cent_raw[2, 0]),
    ]

    if lang == "de":
        pct_str = f"{pct_switched:.1f}".replace(".", ",")
        titles = [
            "Ohne Skalierung: Einkommen dominiert zu 99,9 %",
            f"Mit z-Score-Skalierung: {n_switched} Anträge ({pct_str} %) wechseln!",
        ]
        note_left = "Fast senkrechte Streifen:\nKreditsumme spielt kaum eine Rolle"
        note_right = "Weiße Ringe = Anträge mit\nneuer Cluster-Zuordnung"
        switched_lbl = f"Cluster gewechselt ({n_switched})"
        xlabel = "Monatliches Einkommen des Antragstellers"
        ylabel = "Kreditsumme (in Tsd.)"
    else:
        titles = [
            "Without Scaling: Income Dominates at 99.9%",
            f"With z-Score Scaling: {n_switched} Applications ({pct_switched:.1f}%) Switch!",
        ]
        note_left = "Nearly vertical stripes:\nLoan amount barely matters"
        note_right = "White rings = applications with\nnew cluster assignment"
        switched_lbl = f"Switched cluster ({n_switched})"
        xlabel = "Applicant Monthly Income"
        ylabel = "Loan Amount (in thousands)"

    for idx, (ax, labels, cents, title) in enumerate(
        zip(axes, [lab_raw, lab_sc], [cent_raw, cent_sc], titles)
    ):
        style_dark_ax(ax, grid=True, ticks=True)
        for c_id in range(3):
            m = labels == c_id
            ax.scatter(
                Xc.loc[m, "ApplicantIncome"],
                Xc.loc[m, "LoanAmount"],
                s=26,
                c=PALETTE[c_id],
                alpha=0.88,
                edgecolors="none",
                label=f"Cluster {c_id + 1} (n={int(m.sum())})",
            )

        if idx == 0:
            for vc in v_cuts:
                ax.axvline(vc, color="#cbd5e1", linestyle="--", linewidth=1.2, alpha=0.75)
            ax.text(
                0.97, 0.06, note_left, transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9.3, color=TEXT_MAIN,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#12161c", edgecolor="#3b495c", alpha=0.92),
            )
        else:
            ax.scatter(
                Xc.loc[switched, "ApplicantIncome"],
                Xc.loc[switched, "LoanAmount"],
                s=54, facecolors="none", edgecolors="#ffffff", linewidths=0.95, alpha=0.9,
                label=switched_lbl,
            )
            ax.text(
                0.97, 0.06, note_right, transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9.3, color=TEXT_MAIN,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#12161c", edgecolor="#3b495c", alpha=0.92),
            )

        ax.scatter(
            cents[:, 0], cents[:, 1], marker="X", s=170,
            c="#ffffff", edgecolors="#0e1116", linewidths=1.5, zorder=6,
        )
        ax.set_title(title, color=TEXT_MAIN, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=10)
        leg = ax.legend(loc="upper right", frameon=True, fontsize=8.6)
        leg.get_frame().set_facecolor("#12161c")
        leg.get_frame().set_edgecolor("#334050")
        for txt in leg.get_texts():
            txt.set_color(TEXT_MAIN)

    axes[0].set_ylabel(ylabel, color=TEXT_MUTED, fontsize=10)
    plt.tight_layout(pad=1.4)
    out_path = out_dir_for(lang) / "03-skalierung-vergleich.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# 2. 03-kmeans-schritte.png
# ---------------------------------------------------------------------------
def build_kmeans_steps(lang: str) -> None:
    X, _ = make_blobs(
        n_samples=150,
        centers=[(-3.2, -2.5), (3.4, -1.8), (-0.4, 3.3)],
        cluster_std=1.18,
        random_state=7,
    )
    # Deliberately slightly off-center initial centroids so step 2->3->4 movement is clear
    init_c = np.array([[-4.8, -2.8], [3.7, -2.6], [-0.3, 5.4]])

    def assign_pts(pts, cents):
        dists = np.linalg.norm(pts[:, None, :] - cents[None, :, :], axis=2)
        return np.argmin(dists, axis=1)

    def update_cents(pts, labels, k=3):
        return np.array([pts[labels == j].mean(axis=0) for j in range(k)])

    lab1 = assign_pts(X, init_c)
    c2 = update_cents(X, lab1)

    c_fin = c2.copy()
    lab_fin = lab1.copy()
    for _ in range(25):
        nl = assign_pts(X, c_fin)
        nc = update_cents(X, nl)
        if np.array_equal(nl, lab_fin):
            break
        lab_fin, c_fin = nl, nc

    step_colors = ["#5fb49c", "#4fa3c7", "#e0a952"]
    if lang == "de":
        titles = [
            "1  Start: 3 Zentren zufällig",
            "2  Zuordnen: nächstes Zentrum",
            "3  Zentren neu berechnen",
            "4  Wiederholen bis stabil",
        ]
    else:
        titles = [
            "1  Start: 3 random centroids",
            "2  Assign: nearest centroid",
            "3  Update centroids",
            "4  Repeat until stable",
        ]

    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.6), dpi=180, sharex=True, sharey=True)
    fig.patch.set_facecolor(BG_OUTER)

    panels = [
        (None, init_c),
        (lab1, init_c),
        (lab1, c2),
        (lab_fin, c_fin),
    ]
    for ax, (labs, cents), title in zip(axes, panels, titles):
        style_dark_ax(ax, grid=False, ticks=False)
        if labs is None:
            ax.scatter(X[:, 0], X[:, 1], s=26, c=SLATE_PT, alpha=0.88, edgecolors="none")
        else:
            for c_id in range(3):
                m = labs == c_id
                ax.scatter(X[m, 0], X[m, 1], s=26, c=step_colors[c_id], alpha=0.88, edgecolors="none")
        ax.scatter(
            cents[:, 0], cents[:, 1], marker="X", s=160,
            c="#ffffff", edgecolors="#0e1116", linewidths=1.3, zorder=6,
        )
        ax.set_title(title, color=TEXT_MAIN, fontsize=11.0, fontweight="bold", pad=8)

    plt.tight_layout(pad=1.0)
    out_path = out_dir_for(lang) / "03-kmeans-schritte.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# 3. 03-elbow-silhouette.png
# ---------------------------------------------------------------------------
def build_elbow_silhouette(lang: str, Xc: pd.DataFrame) -> None:
    Xs = StandardScaler().fit_transform(Xc.values)
    ks = list(range(2, 10))
    sses, sils = [], []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(Xs)
        sses.append(float(km.inertia_))
        sils.append(float(silhouette_score(Xs, km.labels_)))

    best_idx = int(np.argmax(sils))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=180)
    fig.patch.set_facecolor(BG_OUTER)

    if lang == "de":
        t_left = "Elbow: SSE sinkt immer, aber irgendwann kaum noch"
        t_right = "Silhouette: höher ist besser (max. 1)"
        yl_left = "SSE (Summe quadrierter Abstände)"
        yl_right = "Mittlere Silhouette"
        xl = "Anzahl Cluster k"
    else:
        t_left = "Elbow: SSE Always Drops, Eventually Slowly"
        t_right = "Silhouette: Higher Is Better (max. 1)"
        yl_left = "SSE (Sum of Squared Distances)"
        yl_right = "Mean Silhouette Score"
        xl = "Number of Clusters k"

    style_dark_ax(axes[0], grid=True, ticks=True)
    axes[0].plot(ks, sses, color="#4fa3c7", linewidth=2.2, marker="o", markersize=6.5)
    axes[0].set_title(t_left, color=TEXT_MAIN, fontsize=11.4, fontweight="bold", pad=9)
    axes[0].set_xlabel(xl, color=TEXT_MUTED, fontsize=10)
    axes[0].set_ylabel(yl_left, color=TEXT_MUTED, fontsize=10)
    axes[0].set_xticks(ks)

    style_dark_ax(axes[1], grid=True, ticks=True)
    axes[1].plot(ks, sils, color="#5fb49c", linewidth=2.2, marker="o", markersize=6.5)
    axes[1].scatter([ks[best_idx]], [sils[best_idx]], s=150, color="#e0a952", zorder=6)
    axes[1].set_title(t_right, color=TEXT_MAIN, fontsize=11.4, fontweight="bold", pad=9)
    axes[1].set_xlabel(xl, color=TEXT_MUTED, fontsize=10)
    axes[1].set_ylabel(yl_right, color=TEXT_MUTED, fontsize=10)
    axes[1].set_xticks(ks)

    plt.tight_layout(pad=1.3)
    out_path = out_dir_for(lang) / "03-elbow-silhouette.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path} (SSE k=2..4: {[round(s, 1) for s in sses[:3]]}, max sil={sils[best_idx]:.2f})")


# ---------------------------------------------------------------------------
# 4. 03-kmeans-vs-dbscan.png
# ---------------------------------------------------------------------------
def build_kmeans_vs_dbscan(lang: str) -> None:
    X_moons, _ = make_moons(n_samples=320, noise=0.06, random_state=42)
    outliers = np.array([[-1.25, 0.98], [-1.05, 0.88], [0.40, 1.45], [2.15, -0.82]])
    X = np.vstack([X_moons, outliers])

    km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(X)
    db = DBSCAN(eps=0.22, min_samples=5).fit(X)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=180, sharex=True, sharey=True)
    fig.patch.set_facecolor(BG_OUTER)

    if lang == "de":
        t_left = "K-Means: schneidet die Monde falsch"
        t_right = "DBSCAN: folgt der Form, markiert Rauschen"
    else:
        t_left = "K-Means: Splits Both Moons Wrongly"
        t_right = "DBSCAN: Follows the Shape, Flags Noise"

    cols2 = ["#5fb49c", "#4fa3c7"]
    style_dark_ax(axes[0], grid=False, ticks=False)
    for c_id in range(2):
        m = km.labels_ == c_id
        axes[0].scatter(X[m, 0], X[m, 1], s=24, c=cols2[c_id], alpha=0.88, edgecolors="none")
    axes[0].scatter(
        km.cluster_centers_[:, 0], km.cluster_centers_[:, 1],
        marker="X", s=180, c="#ffffff", edgecolors="#0e1116", linewidths=1.4, zorder=6,
    )
    axes[0].set_title(t_left, color=TEXT_MAIN, fontsize=11.6, fontweight="bold", pad=9)

    style_dark_ax(axes[1], grid=False, ticks=False)
    unique_db = [c for c in sorted(set(db.labels_)) if c != -1]
    for idx_c, c_id in enumerate(unique_db):
        m = db.labels_ == c_id
        axes[1].scatter(X[m, 0], X[m, 1], s=24, c=cols2[idx_c % 2], alpha=0.88, edgecolors="none")
    noise_m = db.labels_ == -1
    axes[1].scatter(
        X[noise_m, 0], X[noise_m, 1], s=58, c="#e0a952",
        edgecolors="#ffffff", linewidths=0.9, zorder=6,
    )
    axes[1].set_title(t_right, color=TEXT_MAIN, fontsize=11.6, fontweight="bold", pad=9)

    plt.tight_layout(pad=1.0)
    out_path = out_dir_for(lang) / "03-kmeans-vs-dbscan.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path} (DBSCAN clusters={len(unique_db)}, noise={int(noise_m.sum())})")


# ---------------------------------------------------------------------------
# 5. 03-isolation-schnitte.png
# ---------------------------------------------------------------------------
def _isolate_target_cuts(
    pts: np.ndarray,
    target_idx: int,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    rng: np.random.Generator,
    max_cuts: int = 30,
) -> list[tuple[int, float, tuple[float, float, float, float]]]:
    """Perform random axis-aligned isolation cuts tracking the target point's rectangle."""
    x0, x1 = xlim
    y0, y1 = ylim
    active = np.arange(len(pts))
    cuts = []
    for _ in range(max_cuts):
        if len(active) <= 1:
            break
        axis = int(rng.integers(0, 2))
        vals = pts[active, axis]
        lo, hi = float(vals.min()), float(vals.max())
        if hi <= lo:
            axis = 1 - axis
            vals = pts[active, axis]
            lo, hi = float(vals.min()), float(vals.max())
        cut = float(rng.uniform(lo, hi))
        cuts.append((axis, cut, (x0, x1, y0, y1)))
        if pts[target_idx, axis] < cut:
            active = active[pts[active, axis] < cut]
            if axis == 0:
                x1 = cut
            else:
                y1 = cut
        else:
            active = active[pts[active, axis] >= cut]
            if axis == 0:
                x0 = cut
            else:
                y0 = cut
    return cuts


def build_isolation_cuts(lang: str) -> None:
    rng_pts = np.random.default_rng(12)
    cloud = rng_pts.normal(loc=(0.0, 0.0), scale=(0.82, 0.72), size=(65, 2))
    outlier = np.array([[3.25, 2.55]])
    pts = np.vstack([cloud, outlier])
    outlier_idx = len(pts) - 1
    # Pick a point right in the dense center of the cloud
    center_idx = int(np.argmin(np.linalg.norm(cloud, axis=1)))

    xlim = (-3.8, 4.4)
    ylim = (-2.8, 3.6)

    # Deterministic seeds yielding exact 3 cuts (outlier) and 13 cuts (normal point)
    cuts_out = None
    for s in range(5000):
        c = _isolate_target_cuts(pts, outlier_idx, xlim, ylim, np.random.default_rng(s))
        if len(c) == 3:
            cuts_out = c
            break
    cuts_norm = None
    for s in range(5000):
        c = _isolate_target_cuts(pts, center_idx, xlim, ylim, np.random.default_rng(s))
        if len(c) == 13:
            cuts_norm = c
            break

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), dpi=180, sharex=True, sharey=True)
    fig.patch.set_facecolor(BG_OUTER)

    if lang == "de":
        t_left = f"Ausreißer: nach wenigen Schnitten allein\n({len(cuts_out)} Schnitte)"
        t_right = f"Normaler Punkt: viele Schnitte nötig\n({len(cuts_norm)} Schnitte)"
    else:
        t_left = f"Outlier: Isolated After Few Cuts\n({len(cuts_out)} cuts)"
        t_right = f"Normal Point: Many Cuts Needed\n({len(cuts_norm)} cuts)"

    for ax, cuts, t_idx, title in [
        (axes[0], cuts_out, outlier_idx, t_left),
        (axes[1], cuts_norm, center_idx, t_right),
    ]:
        style_dark_ax(ax, grid=False, ticks=False)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        for axis, cut, (bx0, bx1, by0, by1) in cuts:
            if axis == 0:
                ax.plot([cut, cut], [by0, by1], color="#4fa3c7", linewidth=1.05, alpha=0.85)
            else:
                ax.plot([bx0, bx1], [cut, cut], color="#4fa3c7", linewidth=1.05, alpha=0.85)
        mask_other = np.ones(len(pts), dtype=bool)
        mask_other[t_idx] = False
        ax.scatter(pts[mask_other, 0], pts[mask_other, 1], s=26, c=SLATE_PT, alpha=0.85, edgecolors="none", zorder=4)
        ax.scatter(
            [pts[t_idx, 0]], [pts[t_idx, 1]], s=135, c="#e0a952",
            edgecolors="#ffffff", linewidths=1.4, zorder=6,
        )
        ax.set_title(title, color=TEXT_MAIN, fontsize=11.4, fontweight="bold", pad=8)

    plt.tight_layout(pad=1.0)
    out_path = out_dir_for(lang) / "03-isolation-schnitte.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path} (cuts: outlier={len(cuts_out)}, normal={len(cuts_norm)})")


# ---------------------------------------------------------------------------
# 6. 03-isolation-forest-loan.png
# ---------------------------------------------------------------------------
def build_isolation_forest_loan(lang: str, X_all: pd.DataFrame, clean_mask: np.ndarray) -> None:
    anom_mask = ~clean_mask
    n_norm = int(clean_mask.sum())
    n_anom = int(anom_mask.sum())

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=180, sharex=True, sharey=True)
    fig.patch.set_facecolor(BG_OUTER)

    if lang == "de":
        t_left = f"Vorher: alle {len(X_all)} Anträge"
        t_right = "Isolation Forest markiert 5 % als auffällig"
        xlabel = "Einkommen des Antragstellers (monatlich)"
        ylabel = "Kreditsumme (in Tsd.)"
        lbl_norm = f"unauffällig ({n_norm})"
        lbl_anom = f"Anomalie ({n_anom})"
    else:
        t_left = f"Before: All {len(X_all)} Applications"
        t_right = "Isolation Forest Flags 5% as Anomalies"
        xlabel = "Applicant Monthly Income"
        ylabel = "Loan Amount (in thousands)"
        lbl_norm = f"Normal ({n_norm})"
        lbl_anom = f"Anomaly ({n_anom})"

    style_dark_ax(axes[0], grid=True, ticks=True)
    axes[0].scatter(X_all["ApplicantIncome"], X_all["LoanAmount"], s=22, c="#4fa3c7", alpha=0.82, edgecolors="none")
    axes[0].set_title(t_left, color=TEXT_MAIN, fontsize=11.6, fontweight="bold", pad=9)
    axes[0].set_xlabel(xlabel, color=TEXT_MUTED, fontsize=10)
    axes[0].set_ylabel(ylabel, color=TEXT_MUTED, fontsize=10)

    style_dark_ax(axes[1], grid=True, ticks=True)
    axes[1].scatter(
        X_all.loc[clean_mask, "ApplicantIncome"], X_all.loc[clean_mask, "LoanAmount"],
        s=22, c="#4fa3c7", alpha=0.82, edgecolors="none", label=lbl_norm,
    )
    axes[1].scatter(
        X_all.loc[anom_mask, "ApplicantIncome"], X_all.loc[anom_mask, "LoanAmount"],
        s=52, c="#e0a952", edgecolors="#ffffff", linewidths=0.85, zorder=6, label=lbl_anom,
    )
    axes[1].set_title(t_right, color=TEXT_MAIN, fontsize=11.6, fontweight="bold", pad=9)
    axes[1].set_xlabel(xlabel, color=TEXT_MUTED, fontsize=10)
    leg = axes[1].legend(loc="upper right", frameon=True, fontsize=9.6)
    leg.get_frame().set_facecolor("#12161c")
    leg.get_frame().set_edgecolor("#334050")
    for txt in leg.get_texts():
        txt.set_color(TEXT_MAIN)

    plt.tight_layout(pad=1.2)
    out_path = out_dir_for(lang) / "03-isolation-forest-loan.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path} (normal={n_norm}, anomalies={n_anom})")


# ---------------------------------------------------------------------------
# 7. 03-dimensionsreduktion-ziffern.png
# ---------------------------------------------------------------------------
def compute_digits_projections() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    digits = load_digits()
    X, y = digits.data, digits.target
    X_pca = PCA(n_components=2, random_state=42).fit_transform(X)
    X_tsne = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto").fit_transform(X)
    X_umap = umap.UMAP(n_components=2, random_state=42).fit_transform(X)
    return X_pca, X_tsne, X_umap, y


def build_digits_projection(
    lang: str,
    projections: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    X_pca, X_tsne, X_umap, y = projections

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.9), dpi=180)
    fig.patch.set_facecolor(BG_OUTER)

    if lang == "de":
        suptitle = "Dieselben 1 797 Ziffernbilder (64 Pixel je Bild) in 2 Dimensionen; Farbe = echte Ziffer"
    else:
        suptitle = "The Same 1,797 Digit Images (64 Pixels Each) in 2 Dimensions; Color = True Digit"

    fig.suptitle(suptitle, color=TEXT_MUTED, fontsize=10.6, y=0.96)
    for ax, Z, title in zip(axes, [X_pca, X_tsne, X_umap], ["PCA (linear)", "t-SNE", "UMAP"]):
        style_dark_ax(ax, grid=False, ticks=False)
        ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=11, alpha=0.88, edgecolors="none")
        ax.set_title(title, color=TEXT_MAIN, fontsize=11.6, fontweight="bold", pad=8)

    plt.tight_layout(rect=[0, 0, 1, 0.91], pad=1.0)
    out_path = out_dir_for(lang) / "03-dimensionsreduktion-ziffern.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# 8. 03-retail-rfm.png
# ---------------------------------------------------------------------------
def build_retail_rfm(lang: str, rfm: pd.DataFrame, X_rfm_scaled: np.ndarray) -> None:
    df_r = rfm.copy()
    df_r["Segment"] = KMeans(n_clusters=4, random_state=0, n_init=10).fit_predict(X_rfm_scaled)

    # Order segments deterministically by median Monetary descending
    med_m = df_r.groupby("Segment")["Monetary"].median().sort_values(ascending=False)
    seg_order = list(med_m.index)
    total_rev = float(df_r["Monetary"].sum())

    if lang == "de":
        names = ["Stammkunden", "Solide Käufer", "Gelegenheitskäufer", "Abgewandert"]
        t_left = "4 338 Kunden in vier Segmenten"
        t_right = "Anteil am Gesamtumsatz"
        xl_left = "Recency: Tage seit dem letzten Kauf"
        yl_left = "Monetary: Gesamtumsatz (£, log)"
        xl_right = "Prozent"
        pct_fmt = lambda v: f"{round(v)} %"
    else:
        names = ["Loyal Regulars", "Solid Buyers", "Occasional Buyers", "Churned"]
        t_left = "4,338 Customers in Four Segments"
        t_right = "Share of Total Revenue"
        xl_left = "Recency: Days Since Last Purchase"
        yl_left = "Monetary: Total Spend (£, log)"
        xl_right = "Percent"
        pct_fmt = lambda v: f"{round(v)}%"

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=180, gridspec_kw={"width_ratios": [1.42, 1.0]})
    fig.patch.set_facecolor(BG_OUTER)

    # Left: Recency vs Monetary (log)
    style_dark_ax(axes[0], grid=True, ticks=True)
    # Plot in reverse order so Loyal Regulars and Occasional Buyers stay clearly visible on top
    handles = []
    for idx_s in [3, 1, 2, 0]:
        seg_id = seg_order[idx_s]
        sub = df_r[df_r["Segment"] == seg_id]
        axes[0].scatter(
            sub["Recency"], sub["Monetary"],
            s=14, c=SEG_COLORS[idx_s], alpha=0.72, edgecolors="none",
        )
    # Legend in canonical order 0..3
    for idx_s, seg_id in enumerate(seg_order):
        cnt = int((df_r["Segment"] == seg_id).sum())
        h = axes[0].scatter([], [], s=34, c=SEG_COLORS[idx_s], alpha=0.9, label=f"{names[idx_s]} ({cnt:,})" if lang == "en" else f"{names[idx_s]} ({cnt})")
        handles.append(h)

    axes[0].set_yscale("log")
    axes[0].set_xlabel(xl_left, color=TEXT_MUTED, fontsize=10)
    axes[0].set_ylabel(yl_left, color=TEXT_MUTED, fontsize=10)
    axes[0].set_title(t_left, color=TEXT_MAIN, fontsize=11.8, fontweight="bold", pad=9)
    leg = axes[0].legend(handles=handles, loc="lower right", frameon=True, fontsize=9.0)
    leg.get_frame().set_facecolor("#12161c")
    leg.get_frame().set_edgecolor("#334050")
    for txt in leg.get_texts():
        txt.set_color(TEXT_MAIN)

    # Right: Revenue share horizontal bar chart
    style_dark_ax(axes[1], grid=True, ticks=True)
    axes[1].yaxis.grid(False)
    for sp in ("top", "right"):
        axes[1].spines[sp].set_visible(False)
    shares = [float(df_r.loc[df_r["Segment"] == seg_id, "Monetary"].sum() / total_rev * 100.0) for seg_id in seg_order]
    y_pos = np.arange(len(names))
    axes[1].barh(y_pos, shares, color=SEG_COLORS, height=0.72)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(names, color=TEXT_MUTED, fontsize=10)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 84)
    axes[1].set_xlabel(xl_right, color=TEXT_MUTED, fontsize=10)
    axes[1].set_title(t_right, color=TEXT_MAIN, fontsize=11.8, fontweight="bold", pad=9)
    for yp, sh in zip(y_pos, shares):
        axes[1].text(sh + 1.4, yp, pct_fmt(sh), va="center", ha="left", color=TEXT_MAIN, fontsize=10.2)

    plt.tight_layout(pad=1.2)
    out_path = out_dir_for(lang) / "03-retail-rfm.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path} (shares={[round(s, 1) for s in shares]})")


# ---------------------------------------------------------------------------
# 9. 03-retail-anomalien.png
# ---------------------------------------------------------------------------
def build_retail_anomalies(lang: str, rfm: pd.DataFrame, X_rfm_scaled: np.ndarray) -> None:
    iso = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
    is_anom = iso.fit_predict(X_rfm_scaled) == -1
    n_anom = int(is_anom.sum())

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=180)
    fig.patch.set_facecolor(BG_OUTER)
    style_dark_ax(ax, grid=True, ticks=True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    if lang == "de":
        title = "Ausreißer-Kunden: sehr viele Bestellungen, sehr hoher Umsatz"
        xlabel = "Anzahl Bestellungen (log)"
        ylabel = "Gesamtumsatz (£, log)"
        lbl_norm = "unauffällig"
        lbl_anom = f"auffällig ({n_anom})"
    else:
        title = "Outlier Customers: Very High Order Count or Spend"
        xlabel = "Number of Orders (log)"
        ylabel = "Total Spend (£, log)"
        lbl_norm = "Normal"
        lbl_anom = f"Anomaly ({n_anom})"

    ax.scatter(
        rfm.loc[~is_anom, "Frequency"], rfm.loc[~is_anom, "Monetary"],
        s=16, c="#4fa3c7", alpha=0.58, edgecolors="none", label=lbl_norm,
    )
    ax.scatter(
        rfm.loc[is_anom, "Frequency"], rfm.loc[is_anom, "Monetary"],
        s=52, c="#e0a952", edgecolors="#ffffff", linewidths=0.85, zorder=6, label=lbl_anom,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=10.2)
    ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=10.2)
    ax.set_title(title, color=TEXT_MAIN, fontsize=11.8, fontweight="bold", pad=10)
    leg = ax.legend(loc="lower right", frameon=True, fontsize=10.0)
    leg.get_frame().set_facecolor("#12161c")
    leg.get_frame().set_edgecolor("#334050")
    for txt in leg.get_texts():
        txt.set_color(TEXT_MAIN)

    plt.tight_layout(pad=1.2)
    out_path = out_dir_for(lang) / "03-retail-anomalien.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path} (anomalies={n_anom})")


# ---------------------------------------------------------------------------
# 10. 03-retail-regeln.png
# ---------------------------------------------------------------------------
def compute_uk_rules(valid: pd.DataFrame) -> pd.DataFrame:
    uk = valid[valid["Country"] == "United Kingdom"]
    basket_uk = (
        uk.groupby(["InvoiceNo", "Description"])["Quantity"]
        .sum()
        .unstack()
        .fillna(0)
        > 0
    )
    freq_items = apriori(basket_uk, min_support=0.02, use_colnames=True)
    rules = association_rules(freq_items, metric="lift", min_threshold=1.2)
    return rules.sort_values("lift", ascending=True).reset_index(drop=True)


def build_retail_rules(lang: str, rules: pd.DataFrame) -> None:
    n_rules = len(rules)
    max_lift = float(rules["lift"].max())
    max_conf = float(rules["confidence"].max())

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=180)
    fig.patch.set_facecolor(BG_OUTER)
    style_dark_ax(ax, grid=True, ticks=True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    sc = ax.scatter(
        rules["support"],
        rules["confidence"],
        c=rules["lift"],
        cmap="viridis",
        s=46,
        alpha=0.88,
        edgecolors="#0e1116",
        linewidths=0.45,
        zorder=4,
    )

    top_rule = rules.iloc[-1]
    if lang == "de":
        annot = f"Top-Lift: {max_lift:.1f}".replace(".", ",") + " (Weihnachts-Set)"
        xlabel = "Support (Anteil der 18.019 UK-Warenkörbe mit Regel)"
        title = f"{n_rules} Regeln im UK-Datensatz (valid): Support, Confidence, Lift"
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3f}".replace(".", ",")))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.1f}".replace(".", ",")))
    else:
        annot = f"Top Lift: {max_lift:.1f} (Christmas Set)"
        xlabel = "Support (Share of 18,019 UK Baskets with Rule)"
        title = f"{n_rules} Rules in the UK Dataset (valid): Support, Confidence, Lift"
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3f}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.1f}"))

    ax.annotate(
        annot,
        xy=(float(top_rule["support"]), float(top_rule["confidence"])),
        xytext=(0.0315, 0.875),
        fontsize=8.8,
        fontweight="600",
        color=TEXT_MAIN,
        arrowprops=dict(arrowstyle="->", color="#e0a952", lw=1.1, shrinkA=2, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#12161c", edgecolor="#e0a952", alpha=0.92),
        zorder=6,
    )

    cbar = fig.colorbar(sc, ax=ax, pad=0.03)
    cbar.set_label("Lift", color=TEXT_MUTED, fontsize=10, labelpad=6)
    cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=9.0)
    cbar.outline.set_edgecolor(GRID_COL)

    ax.set_xlim(0.019, float(rules["support"].max()) + 0.002)
    ax.set_ylim(0.18, 0.96)
    ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=10, labelpad=6)
    ax.set_ylabel("Confidence", color=TEXT_MUTED, fontsize=10, labelpad=6)
    ax.set_title(title, color=TEXT_MAIN, fontsize=11.6, fontweight="bold", pad=10)

    plt.tight_layout(pad=1.2)
    out_path = out_dir_for(lang) / "03-retail-regeln.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path} ({n_rules} rules, max_lift={max_lift:.2f}, max_conf={max_conf:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Lecture 03 figures (DE/EN).")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="all")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]

    X_all, Xc, clean_mask = load_loan_data()
    valid, rfm, X_rfm_scaled = load_retail_data()
    rules = compute_uk_rules(valid)
    digits_proj = compute_digits_projections()

    for lang in langs:
        build_scaling_comparison(lang, Xc)
        build_kmeans_steps(lang)
        build_elbow_silhouette(lang, Xc)
        build_kmeans_vs_dbscan(lang)
        build_isolation_cuts(lang)
        build_isolation_forest_loan(lang, X_all, clean_mask)
        build_digits_projection(lang, digits_proj)
        build_retail_rfm(lang, rfm, X_rfm_scaled)
        build_retail_anomalies(lang, rfm, X_rfm_scaled)
        build_retail_rules(lang, rules)


if __name__ == "__main__":
    main()
