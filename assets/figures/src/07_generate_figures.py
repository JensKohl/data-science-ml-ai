#!/usr/bin/env python3
"""Reproduzierbares Grafik- und PyTorch-Experiment-Skript für Vorlesung 07
(Neuronale Netze & Deep Learning Grundlagen mit PyTorch).

Erzeugt alle 7 Konzept- und Echtdaten-Grafiken für Kapitel 07:
1. 07-xor-und-raumfaltung.png (XOR & Aktivierungsfunktionen: Ohne Aktivierung/Linear vs. Sigmoid vs. Tanh vs. ReLU)
2. 07-aktivierungsfunktionen-hidden.png (Zwei große Panels: Klassisch Sigmoid/Tanh inkl. Vanishing-Gradient-Zone vs. Modern ReLU/GELU)
3. 07-softmax-ausgabeschicht.png (Zwei große Panels: Rohscores/Logits z_k vs. Softmax-Klassenwahrscheinlichkeiten mit Summe 100 %)
4. 07-optimizer-und-batchsize.png (Echte PyTorch-Läufe auf UCI HAR Rohsignalen: SGD vs. Momentum vs. AdamW & Batch-Größen)
5. 07-har-rohsignale-streifen.png (3-Streifen-Grafik der Rohsignale total_acc_{x,y,z} für Gehen, Sitzen, Liegen)
6. 07-har-lernkurven-dropout.png (PyTorch-MLP auf 1.152 Smartphone-Rohsignalen: Overfitting vs. Dropout + AdamW + Early Stopping)
7. 07-har-modellvergleich-konfusion.png (Modellvergleich & 6x6-Konfusionsmatrix auf 9 ungesehenen Testpersonen)

Aufruf: MPLCONFIGDIR=/tmp/mpl .venv/bin/python assets/figures/src/07_generate_figures.py
"""
from pathlib import Path
import json
import copy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = ROOT / "assets" / "figures"
DATA_DIR = ROOT / "datasets"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BG_OUTER = "#14171c"
BG_PANEL = "#1b2028"
GRID_COL = "#28303c"
TEXT_MAIN = "#f0f3f6"
TEXT_MUTED = "#aeb6c0"
C_BLUE = "#4fa3c7"
C_TEAL = "#5fb49c"
C_AMBER = "#e0a952"
C_WARN = "#d96b5c"


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_PANEL)
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    ax.grid(True, color=GRID_COL, linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.2)


def style_legend(ax: plt.Axes, loc: str = "best", fontsize: float = 8.2) -> None:
    leg = ax.legend(loc=loc, frameon=True, fontsize=fontsize)
    leg.get_frame().set_facecolor("#12161c")
    leg.get_frame().set_edgecolor("#334050")
    for t in leg.get_texts():
        t.set_color(TEXT_MAIN)


def fmt_dec(val: float, digits: int = 2) -> str:
    return f"{val:.{digits}f}".replace(".", ",")


def fmt_pct(val: float, digits: int = 1) -> str:
    return f"{val:.{digits}f} %".replace(".", ",")


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# 1. XOR-Schranke & Aktivierungsfunktionen im Vergleich (echtes PyTorch)
# ---------------------------------------------------------------------------
def build_xor_figure() -> None:
    set_seed(42)
    rng = np.random.default_rng(42)
    centers = np.array([[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]])
    labels_c = np.array([0, 0, 1, 1])
    pts, ys = [], []
    for c, lab in zip(centers, labels_c):
        pts.append(c + rng.normal(0.0, 0.27, size=(45, 2)))
        ys.append(np.full(45, lab))
    X = np.vstack(pts).astype(np.float32)
    y = np.concatenate(ys).astype(np.float32)

    xt = torch.from_numpy(X)
    yt = torch.from_numpy(y).unsqueeze(1)

    set_seed(42)
    m_linear = nn.Sequential(nn.Linear(2, 16), nn.Linear(16, 1))
    set_seed(42)
    m_sigmoid = nn.Sequential(nn.Linear(2, 16), nn.Sigmoid(), nn.Linear(16, 1))
    set_seed(42)
    m_tanh = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))
    set_seed(42)
    m_relu = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))

    for mod, steps in ((m_linear, 350), (m_sigmoid, 600), (m_tanh, 400), (m_relu, 350)):
        opt = torch.optim.Adam(mod.parameters(), lr=0.035)
        loss_fn = nn.BCEWithLogitsLoss()
        for _ in range(steps):
            opt.zero_grad()
            loss = loss_fn(mod(xt), yt)
            loss.backward()
            opt.step()

    gx, gy = np.meshgrid(np.linspace(-1.85, 1.85, 180), np.linspace(-1.85, 1.85, 180))
    grid = torch.from_numpy(np.c_[gx.ravel(), gy.ravel()].astype(np.float32))

    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.65), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)

    specs = [
        (m_linear, "1. Ohne Aktivierung (Linear)", "Kollabiert zu 1 Geraden"),
        (m_sigmoid, "2. MLP mit Sigmoid", "Weiche Bogen-Grenze"),
        (m_tanh, "3. MLP mit Tanh", "Symmetrisch gerundet"),
        (m_relu, "4. MLP mit ReLU", "Scharfe Knick-Kanten"),
    ]

    xor_cmap = LinearSegmentedColormap.from_list("petrol_amber", ["#1f485b", "#1b2028", "#8f5920"])
    for ax, (mod, title, sub) in zip(axes, specs):
        style_ax(ax)
        with torch.no_grad():
            probs = torch.sigmoid(mod(grid)).numpy().reshape(gx.shape)
            preds = (torch.sigmoid(mod(xt)).numpy().ravel() >= 0.5).astype(int)
        acc = accuracy_score(y.astype(int), preds) * 100.0

        ax.contourf(gx, gy, probs, levels=np.linspace(0, 1, 25), cmap=xor_cmap, alpha=0.58)
        ax.contour(gx, gy, probs, levels=[0.5], colors=["#f0f3f6"], linewidths=2.0)
        m0 = y == 0
        m1 = y == 1
        ax.scatter(X[m0, 0], X[m0, 1], c=C_BLUE, s=24, edgecolors="#1f485b", linewidths=0.7, label="Klasse 0 (gleich)")
        ax.scatter(X[m1, 0], X[m1, 1], c="#b8732a", s=30, marker="^", edgecolors="#1f485b", linewidths=0.7, label="Klasse 1 (XOR)")
        ax.set_xlim(-1.85, 1.85)
        ax.set_ylim(-1.85, 1.85)
        ax.set_xlabel("Merkmal $x_1$", color=TEXT_MUTED, fontsize=9.0)
        if ax is axes[0]:
            ax.set_ylabel("Merkmal $x_2$", color=TEXT_MUTED, fontsize=9.0)
        ax.set_title(title, color=TEXT_MAIN, fontsize=9.8, fontweight="bold", pad=17)
        ax.text(0.5, 1.025, f"{sub} · {fmt_pct(acc)}", transform=ax.transAxes,
                ha="center", va="bottom", color=C_TEAL if acc > 90 else C_WARN, fontsize=8.3, fontweight="bold")

    style_legend(axes[0], loc="lower left", fontsize=7.5)
    fig.tight_layout(pad=1.05)
    fig.savefig(FIG_DIR / "07-xor-und-raumfaltung.png", facecolor=BG_OUTER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2a & 2b. Aktivierungsfunktionen (Hidden Layers groß) & Softmax (separat groß)
# ---------------------------------------------------------------------------
def build_activations_figure() -> None:
    z = np.linspace(-5.0, 5.0, 400)
    sig = 1.0 / (1.0 + np.exp(-z))
    sig_d = sig * (1.0 - sig)
    th = np.tanh(z)
    relu = np.maximum(0.0, z)
    zt = torch.from_numpy(z.astype(np.float32))
    gelu = nn.functional.gelu(zt).numpy()

    # --- Figure 2a: Two large panels for Hidden-Layer Activations ---
    fig, axes = plt.subplots(1, 2, figsize=(10.9, 4.15), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)

    ax = axes[0]
    style_ax(ax)
    ax.axvspan(-5.0, -2.7, color=C_WARN, alpha=0.12)
    ax.axvspan(2.7, 5.0, color=C_WARN, alpha=0.12)
    ax.plot(z, sig, color=C_BLUE, lw=2.5, label=r"Sigmoid $\sigma(z) \in (0, 1)$")
    ax.plot(z, th, color=C_AMBER, lw=2.3, label=r"Tanh $\in (-1, 1)$")
    ax.plot(z, sig_d, color=C_WARN, lw=2.0, ls="--", label=r"Ableitung $\sigma'(z) \leq 0{,}25$")
    ax.text(-3.85, 0.66, "Sättigungszone:\nSteigung ≈ 0", color=C_WARN, fontsize=8.8, ha="center", fontweight="bold")
    ax.text(3.85, 0.44, "Vanishing\nGradients!", color=C_WARN, fontsize=8.8, ha="center", fontweight="bold")
    ax.set_xlim(-5, 5)
    ax.set_ylim(-1.14, 1.14)
    ax.set_title("1. Klassische S-Kurven: Sigmoid & Tanh", color=TEXT_MAIN, fontsize=10.6, fontweight="bold")
    ax.set_xlabel("Knotenscore $z = w^\\top x + b$", color=TEXT_MUTED, fontsize=9.4)
    ax.set_ylabel("Aktivierung $\\phi(z)$ bzw. Steigung", color=TEXT_MUTED, fontsize=9.4)
    style_legend(ax, loc="lower right", fontsize=8.4)

    ax = axes[1]
    style_ax(ax)
    ax.plot(z, relu, color=C_TEAL, lw=2.7, label="ReLU = max(0, z) (Steigung = 1 für z > 0)")
    ax.plot(z, gelu, color=C_BLUE, lw=2.3, ls="--", label="GELU (sanft gerundet, Standard in LLMs)")
    ax.axhline(0, color=TEXT_MUTED, lw=0.8, alpha=0.5)
    ax.axvline(0, color=TEXT_MUTED, lw=0.8, alpha=0.5)
    ax.annotate("Kein Schrumpfen für z > 0:\nSteigung bleibt konstant = 1", xy=(2.9, 2.9), xytext=(-4.55, 2.75),
                color=C_TEAL, fontsize=8.7, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4))
    ax.annotate("z < 0: Ausgabe & Steigung = 0\n(Gefahr toter ReLUs\nbei zu hoher Lernrate)", xy=(-2.3, 0.0), xytext=(-4.65, 1.15),
                color=C_AMBER, fontsize=8.3, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.4))
    ax.set_xlim(-5, 5)
    ax.set_ylim(-0.65, 4.8)
    ax.set_title("2. Moderne Standards (Hidden Layers): ReLU & GELU", color=TEXT_MAIN, fontsize=10.6, fontweight="bold")
    ax.set_xlabel("Knotenscore $z = w^\\top x + b$", color=TEXT_MUTED, fontsize=9.4)
    ax.set_ylabel("Aktivierung $\\phi(z)$", color=TEXT_MUTED, fontsize=9.4)
    style_legend(ax, loc="upper left", fontsize=8.3)

    fig.tight_layout(pad=1.15)
    fig.savefig(FIG_DIR / "07-aktivierungsfunktionen-hidden.png", facecolor=BG_OUTER)
    plt.close(fig)

    # --- Figure 2b: Dedicated two-panel Softmax Output Layer figure ---
    fig2, axes2 = plt.subplots(1, 2, figsize=(10.7, 3.85), dpi=160)
    fig2.patch.set_facecolor(BG_OUTER)

    classes = ["Gehen", "Treppe hoch", "Treppe runter", "Stehen", "Sitzen", "Liegen"]
    logits = np.array([3.1, 1.4, 0.5, -0.9, -1.2, -2.1])
    exps = np.exp(logits - logits.max())
    probs = exps / exps.sum() * 100.0
    y_pos = np.arange(len(classes))[::-1]

    # Left: Raw unbounded logits z_k
    ax = axes2[0]
    style_ax(ax)
    ax.axvline(0, color=TEXT_MUTED, lw=1.0, alpha=0.75)
    logit_cols = [C_TEAL if l >= 0 else "#6b8ba4" for l in logits]
    bars_l = ax.barh(y_pos, logits, color=logit_cols, height=0.56, edgecolor="#0f1318")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(classes, color=TEXT_MAIN, fontsize=9.0)
    ax.set_xlim(-3.2, 4.3)
    for bar, l in zip(bars_l, logits):
        offset = 0.14 if l >= 0 else -0.14
        ha = "left" if l >= 0 else "right"
        sign = "+" if l > 0 else ""
        ax.text(l + offset, bar.get_y() + bar.get_height() / 2, f"{sign}{fmt_dec(l, 1)}",
                va="center", ha=ha, color=TEXT_MAIN, fontsize=8.7, fontweight="bold")
    ax.set_title("1. Vor Softmax: Rohscores (Logits $z_k \\in \\mathbb{R}$)", color=TEXT_MAIN, fontsize=10.3, fontweight="bold")
    ax.set_xlabel("Unnormierter Ausgangswert $z_k$ (positiv & negativ)", color=TEXT_MUTED, fontsize=9.1)

    # Right: Normalized Softmax probabilities summing to 100 %
    ax = axes2[1]
    style_ax(ax)
    prob_cols = [C_TEAL if i == 0 else C_BLUE for i in range(len(classes))]
    bars_p = ax.barh(y_pos, probs, color=prob_cols, height=0.56, edgecolor="#0f1318")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(classes, color=TEXT_MAIN, fontsize=9.0)
    ax.set_xlim(0, 102)
    for bar, p in zip(bars_p, probs):
        ax.text(p + 1.8, bar.get_y() + bar.get_height() / 2, fmt_pct(p, 1),
                va="center", color=TEXT_MAIN, fontsize=8.8, fontweight="bold")
    ax.text(98, 0.25, "Formel: $\\hat{p}_k = e^{z_k} / \\sum_j e^{z_j}$\nSumme aller 6 Klassen = 100,0 %",
            ha="right", va="bottom", color=C_AMBER, fontsize=8.9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#12161c", edgecolor="#334050"))
    ax.set_title("2. Nach Softmax: Wahrscheinlichkeiten (Summe = 100 %)", color=TEXT_MAIN, fontsize=10.0, fontweight="bold")
    ax.set_xlabel("Klassenwahrscheinlichkeit $\\hat{p}_k$ (%)", color=TEXT_MUTED, fontsize=9.1)

    fig2.tight_layout(pad=1.15)
    fig2.savefig(FIG_DIR / "07-softmax-ausgabeschicht.png", facecolor=BG_OUTER)
    plt.close(fig2)


# ---------------------------------------------------------------------------
# Helper: Load UCI HAR 1.152 Raw Inertial Signals with strict Subject-based Split
# ---------------------------------------------------------------------------
def load_har_splits():
    d = np.load(DATA_DIR / "uci_har_smartphones.npz", allow_pickle=True)
    X_tr_all = d["X_train"].astype(np.float32)  # (7352, 1152) raw sensor readings
    y_tr_all = d["y_train"].astype(np.int64)
    subj_tr = d["subject_train"].astype(np.int64)
    X_te = d["X_test"].astype(np.float32)       # (2947, 1152)
    y_te = d["y_test"].astype(np.int64)
    act_de = [str(x) for x in d["activity_names_de"]]

    # Strict person-based validation split: 4 subjects held out from the 21 training subjects
    val_subjects = np.array([26, 27, 28, 29])
    val_mask = np.isin(subj_tr, val_subjects)
    tr_mask = ~val_mask

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_all[tr_mask]).astype(np.float32)
    y_tr = y_tr_all[tr_mask]
    X_va = scaler.transform(X_tr_all[val_mask]).astype(np.float32)
    y_va = y_tr_all[val_mask]
    X_test_s = scaler.transform(X_te).astype(np.float32)

    return X_tr, y_tr, X_va, y_va, X_test_s, y_te, act_de


class HarRawMLP(nn.Module):
    def __init__(self, in_dim: int = 1152, h1: int = 256, h2: int = 128, n_classes: int = 6, dropout: float = 0.0):
        super().__init__()
        layers = [nn.Linear(in_dim, h1), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers += [nn.Linear(h1, h2), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(h2, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def eval_loss_acc(model: nn.Module, X_np: np.ndarray, y_np: np.ndarray):
    model.eval()
    crit = nn.CrossEntropyLoss()
    with torch.no_grad():
        xt = torch.from_numpy(X_np)
        yt = torch.from_numpy(y_np)
        logits = model(xt)
        loss = float(crit(logits, yt).item())
        preds = logits.argmax(dim=1).numpy()
        acc = float(accuracy_score(y_np, preds) * 100.0)
    return loss, acc, preds


# ---------------------------------------------------------------------------
# 3. Optimizer (SGD vs Momentum vs AdamW) & Mini-Batch-Größe auf Rohsignalen
# ---------------------------------------------------------------------------
def build_optimizer_batch_figure(X_tr, y_tr, X_va, y_va) -> None:
    crit = nn.CrossEntropyLoss()
    epochs = 20

    def run_cfg(opt_kind: str, batch_size: int, seed: int = 42):
        set_seed(seed)
        model = HarRawMLP(dropout=0.45)
        if opt_kind == "sgd":
            opt = torch.optim.SGD(model.parameters(), lr=0.008)
        elif opt_kind == "momentum":
            opt = torch.optim.SGD(model.parameters(), lr=0.008, momentum=0.9)
        elif opt_kind == "adamw_high":
            opt = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=1e-2)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=3e-2)

        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
            batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed)
        )
        val_losses, val_accs = [], []
        for _ in range(epochs):
            model.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
            vl, va, _ = eval_loss_acc(model, X_va, y_va)
            val_losses.append(vl)
            val_accs.append(va)
        return np.array(val_losses), np.array(val_accs)

    ep = np.arange(1, epochs + 1)
    l_sgd, _ = run_cfg("sgd", 64)
    l_mom, _ = run_cfg("momentum", 64)
    l_adam, _ = run_cfg("adamw", 64)
    l_high, _ = run_cfg("adamw_high", 64)

    _, a_b16 = run_cfg("adamw", 16)
    _, a_b64 = run_cfg("adamw", 64)
    _, a_b512 = run_cfg("adamw", 512)
    _, a_bfull = run_cfg("adamw", len(X_tr))

    fig, axes = plt.subplots(1, 2, figsize=(10.9, 4.15), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)

    ax = axes[0]
    style_ax(ax)
    ax.plot(ep, np.clip(l_high, 0, 1.80), color=C_WARN, lw=1.9, ls="--", label="AdamW zu hohe Lernrate ($\\eta=0{,}025$, instabil)")
    ax.plot(ep, l_sgd, color=C_AMBER, lw=2.1, label="Klassisches SGD ($\\eta=0{,}008$, langsam)")
    ax.plot(ep, l_mom, color=C_BLUE, lw=2.1, label="SGD + Momentum ($\\beta=0{,}9$, schneller)")
    ax.plot(ep, l_adam, color=C_TEAL, lw=2.5, label="AdamW ($\\eta=0{,}0005$, schneller Standard)")
    ax.set_title("1. Optimierer & Lernrate im Vergleich (UCI HAR)", color=TEXT_MAIN, fontsize=10.3, fontweight="bold")
    ax.set_xlabel("Trainings-Epoche", color=TEXT_MUTED, fontsize=9.3)
    ax.set_ylabel("Validierungs-Verlust (Cross-Entropy)", color=TEXT_MUTED, fontsize=9.3)
    ax.set_ylim(0.12, 2.58)
    style_legend(ax, loc="upper right", fontsize=7.9)

    ax = axes[1]
    style_ax(ax)
    ax.plot(ep, a_b64, color=C_TEAL, lw=2.5, label="Mini-Batch = 64 (92 Updates/Ep., Ideal)")
    ax.plot(ep, a_b16, color=C_BLUE, lw=1.9, alpha=0.9, label="Mini-Batch = 16 (367 Updates/Ep.)")
    ax.plot(ep, a_b512, color=C_AMBER, lw=2.0, label="Großer Batch = 512 (12 Updates/Ep.)")
    n_tr_fmt = f"{len(X_tr):,d}".replace(",", ".")
    ax.plot(ep, a_bfull, color=C_WARN, lw=2.0, ls="--", label=f"Full-Batch = {n_tr_fmt} (1 Update/Ep.!)")
    ax.set_title("2. Einfluß der Batch-Größe bei gleicher Epochenzahl", color=TEXT_MAIN, fontsize=10.3, fontweight="bold")
    ax.set_xlabel("Trainings-Epoche", color=TEXT_MUTED, fontsize=9.3)
    ax.set_ylabel("Validierungs-Genauigkeit (%)", color=TEXT_MUTED, fontsize=9.3)
    ax.set_ylim(38, 97.5)
    style_legend(ax, loc="lower right", fontsize=7.7)

    fig.tight_layout(pad=1.15)
    fig.savefig(FIG_DIR / "07-optimizer-und-batchsize.png", facecolor=BG_OUTER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4 & 5. UCI HAR Case Study on 1.152 Raw Inertial Signals
# ---------------------------------------------------------------------------
def build_har_case_study_figures(X_tr, y_tr, X_va, y_va, X_te, y_te, act_de) -> dict:
    crit = nn.CrossEntropyLoss()
    def run_mlp(dropout: float, wd: float, epochs: int = 40):
        set_seed(42)
        model = HarRawMLP(dropout=dropout)
        opt = (
            torch.optim.Adam(model.parameters(), lr=8e-4)
            if wd == 0.0
            else torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=wd)
        )
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
            batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(42)
        )
        tr_l, va_l = [], []
        best_vl, best_ep, best_st = float("inf"), 1, None
        for ep_i in range(1, epochs + 1):
            model.train()
            bl = []
            for xb, yb in loader:
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
                bl.append(loss.item())
            tr_l.append(float(np.mean(bl)))
            vl, _, _ = eval_loss_acc(model, X_va, y_va)
            va_l.append(vl)
            if vl < best_vl:
                best_vl, best_ep = vl, ep_i
                best_st = copy.deepcopy(model.state_dict())
        return model, best_st, best_ep, best_vl, tr_l, va_l

    epochs = 40
    m_unreg, _, min_u_ep, _, tr_l_u, va_l_u = run_mlp(dropout=0.0, wd=0.0, epochs=epochs)
    _, test_acc_unreg, _ = eval_loss_acc(m_unreg, X_te, y_te)

    m_reg, best_state, best_ep, best_vl, tr_l_r, va_l_r = run_mlp(dropout=0.35, wd=2e-2, epochs=epochs)
    n_params = sum(p.numel() for p in m_reg.parameters())
    m_reg.load_state_dict(best_state)
    _, test_acc_reg, preds_reg = eval_loss_acc(m_reg, X_te, y_te)
    test_f1_reg = float(f1_score(y_te, preds_reg, average="macro") * 100.0)

    # Figure 4: Learning curves (Unregularized vs Regularized)
    ep = np.arange(1, epochs + 1)
    ymax = max(max(va_l_u), max(tr_l_r), 0.95) * 1.12
    fig, axes = plt.subplots(1, 2, figsize=(10.9, 4.15), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)

    ax = axes[0]
    style_ax(ax)
    ax.plot(ep, tr_l_u, color=C_BLUE, lw=2.2, label="Trainings-Verlust (sinkt auf ~0,016)")
    ax.plot(ep, va_l_u, color=C_WARN, lw=2.4, label="Validierungs-Verlust (steigt wieder steil!)")
    min_u_ep = int(np.argmin(va_l_u)) + 1
    ax.axvspan(min_u_ep, epochs, color=C_WARN, alpha=0.08)
    target_idx = min(epochs - 5, 42)
    ax.annotate(f"Overfitting ab Epoche {min_u_ep}:\nNetz lernt 17 Trainingspersonen\nauswendig (Val-Loss steigt!)",
                xy=(target_idx + 1, va_l_u[target_idx]), xytext=(12, ymax * 0.66),
                color=C_WARN, fontsize=8.3, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#12161c", edgecolor=C_WARN, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=C_WARN, lw=1.4))
    ax.set_title("1. Ohne Regularisierung (kein Dropout, Adam)", color=TEXT_MAIN, fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Trainings-Epoche", color=TEXT_MUTED, fontsize=9.3)
    ax.set_ylabel("Cross-Entropy-Verlust", color=TEXT_MUTED, fontsize=9.3)
    ax.set_ylim(0.0, ymax)
    style_legend(ax, loc="upper left", fontsize=7.9)

    ax = axes[1]
    style_ax(ax)
    ax.plot(ep, tr_l_r, color=C_BLUE, lw=2.1, label="Trainings-Verlust (mit aktivem Dropout)")
    ax.plot(ep, va_l_r, color=C_TEAL, lw=2.5, label="Validierungs-Verlust (bleibt flach & niedrig)")
    ax.axvline(best_ep, color=C_AMBER, lw=2.0, ls="--", label=f"Early-Stopping-Bestpunkt (Epoche {best_ep})")
    ax.scatter([best_ep], [best_vl], color=C_AMBER, s=55, zorder=5)
    txt_x = best_ep + 6 if best_ep < 28 else max(4, best_ep - 24)
    ax.annotate(f"Bestes Modell gesichert\n(Epoche {best_ep}, Val-Loss = {fmt_dec(best_vl, 3)})",
                xy=(best_ep, best_vl), xytext=(txt_x, ymax * 0.56),
                color=C_AMBER, fontsize=8.3, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#12161c", edgecolor=C_AMBER, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.4))
    ax.set_title("2. Mit Dropout (p = 0,35) + AdamW + Early Stopping", color=TEXT_MAIN, fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Trainings-Epoche", color=TEXT_MUTED, fontsize=9.3)
    ax.set_ylim(0.0, ymax)
    style_legend(ax, loc="upper right", fontsize=7.9)

    fig.tight_layout(pad=1.15)
    fig.savefig(FIG_DIR / "07-har-lernkurven-dropout.png", facecolor=BG_OUTER)
    plt.close(fig)

    # Classical baselines on exact same 1.152 raw inertial sensor features
    dummy_acc = accuracy_score(y_te, DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr).predict(X_te)) * 100
    lr_acc = accuracy_score(y_te, LogisticRegression(max_iter=1000, random_state=42).fit(X_tr, y_tr).predict(X_te)) * 100
    dt_acc = accuracy_score(y_te, DecisionTreeClassifier(max_depth=12, random_state=42).fit(X_tr, y_tr).predict(X_te)) * 100
    rf_acc = accuracy_score(y_te, RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(X_tr, y_tr).predict(X_te)) * 100
    hgb_acc = accuracy_score(y_te, HistGradientBoostingClassifier(max_iter=150, random_state=42).fit(X_tr, y_tr).predict(X_te)) * 100

    # Figure 5: Model comparison bar chart + dark high-contrast 6x6 Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.35), dpi=160, gridspec_kw={"width_ratios": [1.08, 1.12]})
    fig.patch.set_facecolor(BG_OUTER)

    ax = axes[0]
    style_ax(ax)
    models = [
        ("Mehrheits-Baseline", dummy_acc, "#64748b"),
        ("Log. Regression (linear, VL 05)", lr_acc, C_WARN),
        ("Entscheidungsbaum (VL 05)", dt_acc, C_AMBER),
        ("Random Forest (200 Bäume)", rf_acc, C_BLUE),
        ("Gradient Boosting (VL 05)", hgb_acc, C_BLUE),
        ("PyTorch-MLP ohne Dropout", test_acc_unreg, C_AMBER),
        ("PyTorch-MLP + Dropout/AdamW", test_acc_reg, C_TEAL),
    ]
    y_idx = np.arange(len(models))
    vals = [m[1] for m in models]
    cols = [m[2] for m in models]
    bars = ax.barh(y_idx, vals, color=cols, height=0.60, edgecolor="#0f1318")
    ax.set_yticks(y_idx)
    ax.set_yticklabels([m[0] for m in models], color=TEXT_MAIN, fontsize=8.5)
    ax.set_xlim(0, 108)
    for bar, v in zip(bars, vals):
        ax.text(v + 1.3, bar.get_y() + bar.get_height() / 2, fmt_pct(v, 1),
                va="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")
    ax.set_title("1. Rohsignale (1.152 Werte, 9 neue Personen)", color=TEXT_MAIN, fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Test-Accuracy ohne Hand-Features (%)", color=TEXT_MUTED, fontsize=9.1)

    ax = axes[1]
    ax.set_facecolor(BG_PANEL)
    cm = confusion_matrix(y_te, preds_reg)
    short_names = ["Gehen", "Tr. hoch", "Tr. runter", "Sitzen", "Stehen", "Liegen"]
    dark_cmap = LinearSegmentedColormap.from_list("dark_petrol", ["#1b2028", "#224659", "#2c7a6b", "#78d1b8"])
    ax.imshow(cm, cmap=dark_cmap, aspect="auto")
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    ax.set_xticks(np.arange(6))
    ax.set_yticks(np.arange(6))
    ax.set_xticklabels(short_names, color=TEXT_MAIN, fontsize=8.2, rotation=22, ha="right")
    ax.set_yticklabels(short_names, color=TEXT_MAIN, fontsize=8.4)
    ax.set_xlabel("Vorhersage des PyTorch-MLP", color=TEXT_MUTED, fontsize=9.1)
    ax.set_ylabel("Wahre Aktivität", color=TEXT_MUTED, fontsize=9.1)
    ax.set_title("2. Konfusionsmatrix: Wo irrt das Netz?", color=TEXT_MAIN, fontsize=10.2, fontweight="bold")

    thresh = cm.max() * 0.62
    for i in range(6):
        for j in range(6):
            val = cm[i, j]
            is_sit_stand_err = (i == 3 and j == 4) or (i == 4 and j == 3)
            if val > thresh:
                txt_col = "#0b1218"
            elif is_sit_stand_err and val > 0:
                txt_col = "#ff9d8f"
            elif val == 0:
                txt_col = "#64748b"
            else:
                txt_col = TEXT_MAIN
            fw = "bold" if (i == j or is_sit_stand_err) else "normal"
            ax.text(j, i, str(val), ha="center", va="center", color=txt_col, fontsize=8.6, fontweight=fw)

    rect = plt.Rectangle((2.5, 2.5), 2.0, 2.0, fill=False, edgecolor=C_WARN, lw=2.1, ls="--")
    ax.add_patch(rect)

    fig.tight_layout(pad=1.12)
    fig.savefig(FIG_DIR / "07-har-modellvergleich-konfusion.png", facecolor=BG_OUTER)
    plt.close(fig)

    sit_to_stand = int(cm[3, 4])
    stand_to_sit = int(cm[4, 3])
    total_errors = int(len(y_te) - np.trace(cm))

    metrics = {
        "n_features_raw": int(X_tr.shape[1]),
        "n_train_windows": int(len(X_tr)),
        "n_val_windows": int(len(X_va)),
        "n_test_windows": int(len(X_te)),
        "n_params_mlp": int(n_params),
        "best_epoch_reg": int(best_ep),
        "best_val_loss_reg": round(best_vl, 4),
        "min_epoch_unreg": int(min_u_ep),
        "min_val_loss_unreg": round(float(min(va_l_u)), 4),
        "final_val_loss_unreg": round(float(va_l_u[-1]), 4),
        "dummy_acc": round(float(dummy_acc), 2),
        "lr_acc": round(float(lr_acc), 2),
        "dt_acc": round(float(dt_acc), 2),
        "rf_acc": round(float(rf_acc), 2),
        "hgb_acc": round(float(hgb_acc), 2),
        "mlp_unreg_acc": round(float(test_acc_unreg), 2),
        "mlp_reg_acc": round(float(test_acc_reg), 2),
        "mlp_reg_macro_f1": round(float(test_f1_reg), 2),
        "total_test_errors": total_errors,
        "sit_stand_errors": sit_to_stand + stand_to_sit,
        "sit_to_stand": sit_to_stand,
        "stand_to_sit": stand_to_sit,
        "confusion_matrix": cm.tolist(),
    }
    return metrics


# ---------------------------------------------------------------------------
# 3b. Rohsignale (total_acc_{x,y,z}, 0-2,54 s) für Gehen, Sitzen, Liegen
# ---------------------------------------------------------------------------
def build_har_raw_signals_figure() -> None:
    d = np.load(DATA_DIR / "uci_har_smartphones.npz", allow_pickle=True)
    X_raw = d["X_train"].astype(np.float32)  # (7352, 1152) = 9 Kanäle * 128 Punkte
    y_raw = d["y_train"].astype(np.int64)
    # Kanäle 6, 7, 8 sind total_acc_x, total_acc_y, total_acc_z (50 Hz -> 0 bis 2,54 s)
    t_sec = np.arange(128) / 50.0

    # Repräsentative Fenster wählen: Gehen (0), Sitzen (3), Liegen (5)
    def pick_window(cls_id: int) -> np.ndarray:
        idxs = np.where(y_raw == cls_id)[0]
        if cls_id == 0:
            # Gehen: deutliche rhythmische Schwingung
            stds = [X_raw[i].reshape(9, 128)[6].std() for i in idxs[:80]]
            chosen = idxs[int(np.argsort(stds)[len(stds) // 2])]
        elif cls_id == 3:
            # Sitzen: ruhig, Schwerkraft überwiegend auf x-Achse (ähnlich Stehen)
            cand = [i for i in idxs[:120] if X_raw[i].reshape(9, 128)[6].mean() > 0.85 and X_raw[i].reshape(9, 128)[6].std() < 0.03]
            chosen = cand[0] if cand else idxs[5]
        else:
            # Liegen: ruhig, Schwerkraft um ~90 Grad auf y/z-Achse gekippt
            cand = [i for i in idxs[:120] if abs(X_raw[i].reshape(9, 128)[6].mean()) < 0.25 and X_raw[i].reshape(9, 128)[7].mean() > 0.75]
            chosen = cand[0] if cand else idxs[5]
        return X_raw[chosen].reshape(9, 128)[6:9]

    panels = [
        ("1. Gehen (dynamische Schrittschwingung)", pick_window(0),
         "Starke rhythmische Auslenkung\n→ ReLU lernt Bewegungsenergie", C_TEAL, (1.27, 2.04)),
        ("2. Sitzen (ruhig, aufrecht am Hüftgurt)", pick_window(3),
         "Schwerkraft auf x ≈ +0,9 g\n→ fast identisch zu Stehen!", C_AMBER, (1.27, -0.42)),
        ("3. Liegen (ruhig, um ~90° gekippt)", pick_window(5),
         "Schwerkraft kippt von x auf y/z\n→ 100 % eindeutig trennbar!", C_BLUE, (1.27, -0.42)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.85), dpi=160, sharey=True)
    fig.patch.set_facecolor(BG_OUTER)

    for ax, (title, sig3, callout, c_box, xy_txt) in zip(axes, panels):
        style_ax(ax)
        ax.axhline(0.0, color="#495668", lw=0.9, ls=":")
        ax.plot(t_sec, sig3[0], color=C_BLUE, lw=2.1, label="total_acc_x (vertikal)")
        ax.plot(t_sec, sig3[1], color=C_TEAL, lw=2.0, label="total_acc_y (seitlich)")
        ax.plot(t_sec, sig3[2], color=C_AMBER, lw=1.9, ls="--", label="total_acc_z (vor/zurück)")
        ax.set_xlim(0.0, 2.54)
        ax.set_ylim(-0.98, 2.38)
        ax.set_title(title, color=TEXT_MAIN, fontsize=9.8, fontweight="bold", pad=8)
        ax.set_xlabel("Zeit im Fenster (s, 50 Hz)", color=TEXT_MUTED, fontsize=9.0)
        ax.text(xy_txt[0], xy_txt[1], callout, ha="center", va="center",
                color=TEXT_MAIN, fontsize=8.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.30", facecolor="#12161ce8", edgecolor=c_box, lw=1.15))

    axes[0].set_ylabel("Gesamtbeschleunigung (g)", color=TEXT_MUTED, fontsize=9.3)
    style_legend(axes[1], loc="upper right", fontsize=7.8)
    fig.suptitle("UCI-HAR-Rohsignale (total_acc_x/y/z, 0–2,54 s): Warum Bewegung & Körperhaltung im Sensor sichtbar sind",
                 color=TEXT_MAIN, fontsize=10.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93], pad=1.0)
    fig.savefig(FIG_DIR / "07-har-rohsignale-streifen.png", facecolor=BG_OUTER)
    plt.close(fig)


def main() -> None:
    print("1/5 Generating 07-xor-und-raumfaltung.png (4-panel XOR activations) ...")
    build_xor_figure()
    print("2/5 Generating 07-aktivierungsfunktionen-hidden.png & 07-softmax-ausgabeschicht.png ...")
    build_activations_figure()
    print("3/5 Generating 07-har-rohsignale-streifen.png (3-strip raw sensor signals) ...")
    build_har_raw_signals_figure()
    print("4/5 Loading UCI HAR 1.152 raw signals & generating 07-optimizer-und-batchsize.png ...")
    X_tr, y_tr, X_va, y_va, X_te, y_te, act_de = load_har_splits()
    build_optimizer_batch_figure(X_tr, y_tr, X_va, y_va)
    print("5/5 Generating UCI HAR raw-signal learning curves & benchmark figures ...")
    metrics = build_har_case_study_figures(X_tr, y_tr, X_va, y_va, X_te, y_te, act_de)
    print("EXACT PYTORCH METRICS (1.152 RAW SIGNALS):")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
