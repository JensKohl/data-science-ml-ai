#!/usr/bin/env python3
"""Reproduzierbares Grafik-Skript für Vorlesung 03 (Unüberwachtes Lernen).

Erzeugt die Vergleichsgrafik zum Einfluß der Merkmalsskalierung (03-skalierung-vergleich.png)
sowie bei Bedarf alle weiteren Diagramme auf den Echtdatensätzen Loan_Data.csv und Online Retail.
Aufruf: .venv/bin/python assets/figures/src/03_generate_figures.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from matplotlib.ticker import FuncFormatter
from mlxtend.frequent_patterns import apriori, association_rules

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = ROOT / "assets" / "figures"
DATA_DIR = ROOT / "datasets"

BG_OUTER = "#14171c"
BG_PANEL = "#1b2028"
GRID_COL = "#28303c"
TEXT_MAIN = "#f0f3f6"
TEXT_MUTED = "#aeb6c0"
PALETTE = ["#4fa3c7", "#5fb49c", "#e0a952"]


def build_scaling_comparison() -> None:
    loan = pd.read_csv(DATA_DIR / "Loan_Data.csv")
    X = loan[["ApplicantIncome", "LoanAmount"]].copy()
    X["LoanAmount"] = X["LoanAmount"].fillna(X["LoanAmount"].median())

    iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=0)
    clean_mask = iso.fit_predict(X) == 1
    Xc = X.loc[clean_mask].reset_index(drop=True)

    km_raw = KMeans(n_clusters=3, random_state=42, n_init=10).fit(Xc.values)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(Xc.values)
    km_sc = KMeans(n_clusters=3, random_state=42, n_init=10).fit(Xs)

    # Sort raw clusters by income ascending so colors stay consistent left-to-right
    order_raw = np.argsort(km_raw.cluster_centers_[:, 0])
    inv_raw = {old: new for new, old in enumerate(order_raw)}
    lab_raw = np.array([inv_raw[l] for l in km_raw.labels_])
    cent_raw = km_raw.cluster_centers_[order_raw]

    # Align scaled cluster IDs to raw cluster IDs via Hungarian maximum-overlap matching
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

    # Vertical midpoints between raw cluster centers (showing why raw K-Means cuts vertical stripes)
    v_cuts = [
        0.5 * (cent_raw[0, 0] + cent_raw[1, 0]),
        0.5 * (cent_raw[1, 0] + cent_raw[2, 0]),
    ]

    pct_str = f"{pct_switched:.1f}".replace(".", ",")
    titles = [
        "Ohne Skalierung: Einkommen dominiert zu 99,9 %",
        f"Mit z-Score-Skalierung: {n_switched} Anträge ({pct_str} %) wechseln!",
    ]

    for idx, (ax, labels, cents, title) in enumerate(
        zip(axes, [lab_raw, lab_sc], [cent_raw, cent_sc], titles)
    ):
        ax.set_facecolor(BG_PANEL)
        for sp in ax.spines.values():
            sp.set_color(GRID_COL)
        ax.grid(True, color=GRID_COL, linewidth=0.8, alpha=0.85)
        ax.set_axisbelow(True)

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
                0.97,
                0.06,
                "Fast senkrechte Streifen:\nKreditsumme spielt kaum eine Rolle",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=9.3,
                color=TEXT_MAIN,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#12161c", edgecolor="#3b495c", alpha=0.92),
            )
        else:
            ax.scatter(
                Xc.loc[switched, "ApplicantIncome"],
                Xc.loc[switched, "LoanAmount"],
                s=54,
                facecolors="none",
                edgecolors="#ffffff",
                linewidths=0.95,
                alpha=0.9,
                label=f"Cluster gewechselt ({n_switched})",
            )
            ax.text(
                0.97,
                0.06,
                "Weiße Ringe = Anträge mit\nneuer Cluster-Zuordnung",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=9.3,
                color=TEXT_MAIN,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#12161c", edgecolor="#3b495c", alpha=0.92),
            )

        # Plot cluster centroids as prominent white X with dark outline
        ax.scatter(
            cents[:, 0],
            cents[:, 1],
            marker="X",
            s=170,
            c="#ffffff",
            edgecolors="#0e1116",
            linewidths=1.5,
            zorder=6,
        )

        ax.set_title(title, color=TEXT_MAIN, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("Monatliches Einkommen des Antragstellers", color=TEXT_MUTED, fontsize=10)
        ax.tick_params(colors=TEXT_MUTED, labelsize=9.2)
        leg = ax.legend(loc="upper right", frameon=True, fontsize=8.6)
        leg.get_frame().set_facecolor("#12161c")
        leg.get_frame().set_edgecolor("#334050")
        for txt in leg.get_texts():
            txt.set_color(TEXT_MAIN)

    axes[0].set_ylabel("Kreditsumme (in Tsd.)", color=TEXT_MUTED, fontsize=10)
    plt.tight_layout(pad=1.4)
    out_path = FIG_DIR / "03-skalierung-vergleich.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path}")


def build_retail_rules() -> None:
    """Erzeugt 03-retail-regeln.png konsistent auf allen gültigen UK-Rechnungen (`valid`, inkl. Gastbestellungen)."""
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
    rules = rules.sort_values("lift", ascending=True).reset_index(drop=True)

    n_rules = len(rules)
    max_lift = float(rules["lift"].max())
    max_conf = float(rules["confidence"].max())

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=180)
    fig.patch.set_facecolor(BG_OUTER)
    ax.set_facecolor(BG_PANEL)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID_COL)
    ax.grid(True, color=GRID_COL, linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)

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

    # Annotate top-lift rule cleanly in open top-right area
    top_rule = rules.iloc[-1]
    ax.annotate(
        f"Top-Lift: {max_lift:.1f}".replace(".", ",") + " (Weihnachts-Set)",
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

    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3f}".replace(".", ",")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.1f}".replace(".", ",")))
    ax.set_xlim(0.019, float(rules["support"].max()) + 0.002)
    ax.set_ylim(0.18, 0.96)
    ax.set_xlabel("Support (Anteil der 18.019 UK-Warenkörbe mit Regel)", color=TEXT_MUTED, fontsize=10, labelpad=6)
    ax.set_ylabel("Confidence", color=TEXT_MUTED, fontsize=10, labelpad=6)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.2)
    ax.set_title(
        f"{n_rules} Regeln im UK-Datensatz (valid): Support, Confidence, Lift",
        color=TEXT_MAIN,
        fontsize=11.6,
        fontweight="bold",
        pad=10,
    )

    plt.tight_layout(pad=1.2)
    out_path = FIG_DIR / "03-retail-regeln.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path} ({n_rules} rules, max_lift={max_lift:.2f}, max_conf={max_conf:.3f})")


if __name__ == "__main__":
    build_scaling_comparison()
    build_retail_rules()
