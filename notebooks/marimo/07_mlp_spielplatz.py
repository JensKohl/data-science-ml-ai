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
        # Vorlesung 07: Interaktiver MLP- & Backpropagation-Spielplatz (PyTorch)

        Erproben Sie live, warum ein einzelnes Neuron (**Logistische Regression** aus Vorlesung 05) und ein
        mehrschichtiges Netz **ohne** nicht-lineare Aktivierungsfunktion an verschachtelten Mustern wie **XOR**,
        **Kreisen** und **Spiralen** scheitern, und wie ein **Multi-Layer Perceptron (MLP)** in PyTorch durch
        **ReLU-Schichten**, **AdamW** und **Dropout** eine verläßliche Entscheidungsgrenze lernt.
        """
    )
    return


@app.cell
def _(mo):
    dataset_ui = mo.ui.dropdown(
        options={
            "1. XOR-Quadrat (Minsky & Papert 1969)": "xor",
            "2. Konzentrische Kreise": "circles",
            "3. Zwei Spiralen": "spirals",
        },
        value="1. XOR-Quadrat (Minsky & Papert 1969)",
        label="2D-Datensatz",
    )
    hidden_ui = mo.ui.slider(0, 24, value=12, step=4, label="Knoten je Hidden Layer (0 = 1 Neuron)")
    act_ui = mo.ui.dropdown(
        options={"ReLU": "relu", "Tanh": "tanh", "Sigmoid": "sigmoid", "Keine (Linear)": "linear"},
        value="ReLU",
        label="Aktivierungsfunktion",
    )
    dropout_ui = mo.ui.slider(0.0, 0.4, value=0.1, step=0.05, label="Dropout-Rate p")
    epochs_ui = mo.ui.slider(20, 300, value=140, step=20, label="Trainings-Epochen")
    mo.hstack([dataset_ui, hidden_ui, act_ui, dropout_ui, epochs_ui])
    return act_ui, dataset_ui, dropout_ui, epochs_ui, hidden_ui


@app.cell
def _(
    accuracy_score,
    act_ui,
    dataset_ui,
    dropout_ui,
    epochs_ui,
    hidden_ui,
    make_circles,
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
        centers = np.array([[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]])
        labs = np.array([0, 0, 1, 1])
        X = np.vstack([c + rng.normal(0, 0.28, size=(60, 2)) for c in centers]).astype(np.float32)
        y = np.concatenate([np.full(60, l) for l in labs]).astype(np.float32)
    elif kind == "circles":
        X_raw, y_raw = make_circles(n_samples=240, noise=0.11, factor=0.42, random_state=42)
        X, y = (X_raw * 1.3).astype(np.float32), y_raw.astype(np.float32)
    else:
        n_half = 120
        t = np.linspace(0.2, 2.5 * np.pi, n_half)
        r = np.linspace(0.25, 1.45, n_half)
        x0 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, 0.09, size=(n_half, 2))
        x1 = np.c_[r * np.cos(t + np.pi), r * np.sin(t + np.pi)] + rng.normal(0, 0.09, size=(n_half, 2))
        X = np.vstack([x0, x1]).astype(np.float32)
        y = np.concatenate([np.zeros(n_half), np.ones(n_half)]).astype(np.float32)

    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.33, random_state=42, stratify=y)

    act_map = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
        "linear": nn.Identity,
    }
    ActCls = act_map[act_ui.value]
    h = int(hidden_ui.value)
    if h == 0:
        model = nn.Sequential(nn.Linear(2, 1))
    else:
        model = nn.Sequential(
            nn.Linear(2, h),
            ActCls(),
            nn.Dropout(float(dropout_ui.value)),
            nn.Linear(h, h),
            ActCls(),
            nn.Linear(h, 1),
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=1e-2)
    crit = nn.BCEWithLogitsLoss()
    xt_tr = torch.from_numpy(X_tr).to(device)
    yt_tr = torch.from_numpy(y_tr).unsqueeze(1).to(device)
    xt_va = torch.from_numpy(X_va).to(device)
    yt_va = torch.from_numpy(y_va).unsqueeze(1).to(device)

    tr_losses, va_losses = [], []
    for _ in range(int(epochs_ui.value)):
        model.train()
        opt.zero_grad()
        loss = crit(model(xt_tr), yt_tr)
        loss.backward()
        opt.step()
        tr_losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            va_losses.append(float(crit(model(xt_va), yt_va).item()))

    model.eval()
    with torch.no_grad():
        va_preds = (torch.sigmoid(model(xt_va)).cpu().numpy().ravel() >= 0.5).astype(int)
        va_acc = accuracy_score(y_va.astype(int), va_preds) * 100.0
        gx, gy = np.meshgrid(np.linspace(-1.8, 1.8, 140), np.linspace(-1.8, 1.8, 140))
        grid = torch.from_numpy(np.c_[gx.ravel(), gy.ravel()].astype(np.float32)).to(device)
        probs = torch.sigmoid(model(grid)).cpu().numpy().reshape(gx.shape)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    axes[0].contourf(gx, gy, probs, levels=np.linspace(0, 1, 21), cmap="YlGnBu_r", alpha=0.25)
    axes[0].contour(gx, gy, probs, levels=[0.5], colors=["#1f485b"], linewidths=2.0)
    axes[0].scatter(X_va[y_va == 0, 0], X_va[y_va == 0, 1], c="#2c5f76", edgecolors="#1f485b", label="Klasse 0")
    axes[0].scatter(X_va[y_va == 1, 0], X_va[y_va == 1, 1], c="#b8732a", edgecolors="#1f485b", marker="^", label="Klasse 1")
    axes[0].set_title(f"Entscheidungsgrenze (Val-Accuracy: {va_acc:.1f} %)")
    axes[0].legend(loc="lower left")

    axes[1].plot(tr_losses, label="Train-Loss", color="#2c5f76", lw=2)
    axes[1].plot(va_losses, label="Val-Loss", color="#2c7a6b", lw=2, ls="--")
    axes[1].set_title("Cross-Entropy-Verlust über Epochen")
    axes[1].set_xlabel("Epoche")
    axes[1].legend()
    fig.tight_layout()
    fig
    return


if __name__ == "__main__":
    app.run()
