import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import torch
    import torch.nn as nn
    from sklearn.datasets import make_circles
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    return (
        accuracy_score,
        make_circles,
        mo,
        nn,
        np,
        plt,
        torch,
        train_test_split,
    )


@app.cell
def _(mo):
    mo.md(
        """
        # Vorlesung 07: Interaktives MLP- & Backpropagation-Labor (PyTorch)

        Erproben Sie live, warum ein einzelnes Neuron (**Logistische Regression** aus Vorlesung 05) und ein
        mehrschichtiges Netz **ohne** nicht-lineare Aktivierungsfunktion an verschachtelten Mustern wie **XOR**,
        **Kreisen** und **Spiralen** scheitern, und wie ein **Multi-Layer Perceptron (MLP)** in PyTorch durch
        **ReLU-Schichten**, passende **Lernrate $\\eta$**, **AdamW** und **Dropout** eine verläßliche
        Entscheidungsgrenze lernt.
        """
    )
    return


@app.cell
def _(mo):
    dataset_ui = mo.ui.dropdown(
        options={
            "1. XOR-Quadrat (Minsky & Papert 1969)": "xor",
            "2. Konzentrische Kreise": "circles",
            "3. Zwei verschränkte Spiralen": "spirals",
        },
        value="1. XOR-Quadrat (Minsky & Papert 1969)",
        label="2D-Muster (Aufgabe)",
    )
    arch_ui = mo.ui.dropdown(
        options={
            "1 Neuron (Log. Regression, 0 Hidden)": "0",
            "Flaches MLP: 1 Hidden Layer (8 Knoten)": "8",
            "Tiefes MLP: 2 Hidden Layers (12 → 8)": "12-8",
            "Breites MLP: 2 Hidden Layers (20 → 16)": "20-16",
        },
        value="Tiefes MLP: 2 Hidden Layers (12 → 8)",
        label="Netz-Architektur",
    )
    act_ui = mo.ui.dropdown(
        options={
            "ReLU: max(0, z) (Standard)": "relu",
            "Tanh: (-1 bis +1, glatte Kurven)": "tanh",
            "Sigmoid: (0 bis 1, flache Gradienten)": "sigmoid",
            "KEINE / Linear (kollabiert zur Geraden!)": "linear",
        },
        value="ReLU: max(0, z) (Standard)",
        label="Aktivierungsfunktion φ(z)",
    )
    lr_ui = mo.ui.slider(0.0, 0.12, value=0.02, step=0.001, label="Lernrate η")
    dropout_ui = mo.ui.slider(0.0, 0.5, value=0.0, step=0.05, label="Dropout-Rate p")
    epochs_ui = mo.ui.slider(0, 300, value=140, step=10, label="Trainings-Epochen")
    mo.vstack(
        [
            mo.hstack([dataset_ui, arch_ui, act_ui]),
            mo.hstack([lr_ui, dropout_ui, epochs_ui]),
        ]
    )
    return act_ui, arch_ui, dataset_ui, dropout_ui, epochs_ui, lr_ui


@app.cell
def _(
    accuracy_score,
    act_ui,
    arch_ui,
    dataset_ui,
    dropout_ui,
    epochs_ui,
    lr_ui,
    make_circles,
    mo,
    nn,
    np,
    plt,
    torch,
    train_test_split,
):
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    kind = dataset_ui.value

    if kind == "xor":
        centers = np.array([[-0.95, -0.95], [0.95, 0.95], [-0.95, 0.95], [0.95, -0.95]])
        labs = np.array([0, 0, 1, 1])
        X = np.vstack([c + rng.normal(0, 0.30, size=(55, 2)) for c in centers]).astype(np.float32)
        y = np.concatenate([np.full(55, l) for l in labs]).astype(np.float32)
    elif kind == "circles":
        X_raw, y_raw = make_circles(n_samples=220, noise=0.11, factor=0.40, random_state=42)
        X, y = (X_raw * 1.3).astype(np.float32), y_raw.astype(np.float32)
    else:
        n_half = 110
        frac = np.linspace(0.0, 1.0, n_half)
        r = 0.20 + frac * 1.32
        t0 = frac * 2.55 * np.pi + rng.normal(0, 0.15, size=n_half)
        t1 = frac * 2.55 * np.pi + np.pi + rng.normal(0, 0.15, size=n_half)
        x0 = np.c_[r * np.cos(t0), r * np.sin(t0)]
        x1 = np.c_[r * np.cos(t1), r * np.sin(t1)]
        X = np.vstack([x0, x1]).astype(np.float32)
        y = np.concatenate([np.zeros(n_half), np.ones(n_half)]).astype(np.float32)

    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=80, random_state=42, stratify=y)

    act_map = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
        "linear": nn.Identity,
    }
    ActCls = act_map[act_ui.value]
    arch_spec = arch_ui.value
    hidden_sizes = [] if arch_spec == "0" else [int(s) for s in arch_spec.split("-")]

    layers = []
    in_dim = 2
    p_drop = float(dropout_ui.value)
    for h_dim in hidden_sizes:
        layers.append(nn.Linear(in_dim, h_dim))
        layers.append(ActCls())
        if p_drop > 0.0:
            layers.append(nn.Dropout(p_drop))
        in_dim = h_dim
    layers.append(nn.Linear(in_dim, 1))
    model = nn.Sequential(*layers)

    n_params = sum(p.numel() for p in model.parameters())
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )
    model = model.to(device)
    lr_val = float(lr_ui.value)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_val, weight_decay=2e-3)
    crit = nn.BCEWithLogitsLoss()
    xt_tr = torch.from_numpy(X_tr).to(device)
    yt_tr = torch.from_numpy(y_tr).unsqueeze(1).to(device)
    xt_va = torch.from_numpy(X_va).to(device)
    yt_va = torch.from_numpy(y_va).unsqueeze(1).to(device)

    tr_losses, va_losses = [], []
    # Epoche 0 (untrainierter Startzustand)
    model.eval()
    with torch.no_grad():
        tr_losses.append(float(crit(model(xt_tr), yt_tr).item()))
        va_losses.append(float(crit(model(xt_va), yt_va).item()))

    for _ in range(int(epochs_ui.value)):
        if lr_val > 0.0:
            model.train()
            opt.zero_grad()
            loss = crit(model(xt_tr), yt_tr)
            loss.backward()
            opt.step()
            tr_losses.append(float(loss.item()))
        else:
            tr_losses.append(tr_losses[-1])
        model.eval()
        with torch.no_grad():
            va_losses.append(float(crit(model(xt_va), yt_va).item()))

    model.eval()
    with torch.no_grad():
        tr_preds = (torch.sigmoid(model(xt_tr)).cpu().numpy().ravel() >= 0.5).astype(int)
        va_preds = (torch.sigmoid(model(xt_va)).cpu().numpy().ravel() >= 0.5).astype(int)
        tr_acc = accuracy_score(y_tr.astype(int), tr_preds) * 100.0
        va_acc = accuracy_score(y_va.astype(int), va_preds) * 100.0
        gx, gy = np.meshgrid(np.linspace(-1.8, 1.8, 140), np.linspace(-1.8, 1.8, 140))
        grid = torch.from_numpy(np.c_[gx.ravel(), gy.ravel()].astype(np.float32)).to(device)
        probs = torch.sigmoid(model(grid)).cpu().numpy().reshape(gx.shape)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
    axes[0].contourf(gx, gy, probs, levels=np.linspace(0, 1, 21), cmap="YlGnBu_r", alpha=0.25)
    axes[0].contour(gx, gy, probs, levels=[0.5], colors=["#1f485b"], linewidths=2.0)
    axes[0].scatter(X_tr[y_tr == 0, 0], X_tr[y_tr == 0, 1], c="#2c5f76", alpha=0.55, s=26, edgecolors="white", lw=0.6)
    axes[0].scatter(X_tr[y_tr == 1, 0], X_tr[y_tr == 1, 1], c="#b8732a", alpha=0.55, s=30, marker="^", edgecolors="white", lw=0.6)
    axes[0].scatter(X_va[y_va == 0, 0], X_va[y_va == 0, 1], c="#2c5f76", s=34, edgecolors="#1f485b", lw=1.1, label="Klasse 0 (Val)")
    axes[0].scatter(X_va[y_va == 1, 0], X_va[y_va == 1, 1], c="#b8732a", s=38, marker="^", edgecolors="#1f485b", lw=1.1, label="Klasse 1 (Val)")
    axes[0].set_title(f"Entscheidungsgrenze (Val: {va_acc:.1f} % | {n_params} Param.)".replace(".", ","))
    axes[0].legend(loc="lower left", fontsize=8.5)

    ep_axis = np.arange(len(tr_losses))
    axes[1].axhline(0.693, color="#94a3b8", ls=":", lw=1.1, label="Raten (0,693)")
    axes[1].plot(ep_axis, tr_losses, label="Train-Loss", color="#2c5f76", lw=2)
    axes[1].plot(ep_axis, va_losses, label="Val-Loss", color="#2c7a6b", lw=2, ls="--")
    axes[1].set_title(f"Cross-Entropy-Verlust (Val-Loss: {va_losses[-1]:.3f})".replace(".", ","))
    axes[1].set_xlabel("Epoche")
    axes[1].set_ylabel("Binary Cross-Entropy")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()

    if lr_val == 0.0:
        diag = "**Diagnose (Lernrate η = 0,000):** Bei Lernrate null bleiben alle Gewichte unverändert eingefroren – das Netz lernt nicht."
    elif arch_spec == "0":
        diag = "**Diagnose (Einzelnes Neuron = Logistische Regression):** Ohne Hidden Layer kann das Modell nur *eine einzige gerade Trennlinie* ziehen (Underfitting)."
    elif act_ui.value == "linear":
        diag = f"**Diagnose (Keine Nicht-Linearität!):** Trotz **{n_params} Parametern** kollabieren sämtliche linearen Schichten algebraisch wieder zu einer einzigen Geraden."
    elif act_ui.value == "sigmoid" and kind == "spirals":
        diag = "**Diagnose (Sigmoid in Hidden Layers):** Die flachen Ränder von Sigmoid (Steigung ≤ 0,25) bremsen den Gradientenfluß spürbar (*Vanishing Gradients*). Mit **ReLU** oder **Tanh** lernt das Netz die Spiralen rascher."
    else:
        diag = f"**Diagnose (MLP mit {act_ui.value.upper()}):** Train-Genauigkeit **{tr_acc:.1f} %**, Validierungs-Genauigkeit **{va_acc:.1f} %** nach {int(epochs_ui.value)} Epochen ({n_params} Parameter).".replace(".", ",")

    mo.vstack([fig, mo.md(diag)])
    return


if __name__ == "__main__":
    app.run()
