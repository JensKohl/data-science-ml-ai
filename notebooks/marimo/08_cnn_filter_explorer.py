import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import torch
    import torch.nn as nn

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    return Path, device, mo, nn, np, plt, torch


@app.cell
def _(mo):
    mo.md(
        """
        # Vorlesung 08: Interaktiver 3×3-Filter-, Faltungs- & Max-Pooling-Explorer (PyTorch)

        Erproben Sie live, wie eine **2D-Faltungsschicht (`nn.Conv2d`)** mit einem nur **9 Gewichte** großen
        `3×3`-Filter (**Kernel**) Kanten, Konturen und Punktstrukturen unabhängig von ihrer Position im Bild erkennt,
        welche Rolle **Padding**, **Stride** und **ReLU** spielen und wie **Max-Pooling (`2×2, Stride = 2`)** die
        Datenmenge um `75 %` verdichtet.
        """
    )
    return


@app.cell
def _(mo):
    img_ui = mo.ui.dropdown(
        options={
            "1. Malaria-Blutzelle (Infiziert, NIH bzw. Modellzelle)": "cell",
            "2. Geometrisches Testmuster (Kanten, Kreuz & Kreis)": "geom",
        },
        value="1. Malaria-Blutzelle (Infiziert, NIH bzw. Modellzelle)",
        label="Eingabebild",
    )
    kernel_ui = mo.ui.dropdown(
        options={
            "Umriß & Punkt-Detektor (Laplace)": "0, -1, 0; -1, 4, -1; 0, -1, 0",
            "Vertikale Kanten (Sobel X)": "1, 0, -1; 2, 0, -2; 1, 0, -1",
            "Horizontale Kanten (Sobel Y)": "-1, -2, -1; 0, 0, 0; 1, 2, 1",
            "Diagonale Kanten (Selbsttest #5)": "2, 1, 0; 1, 0, -1; 0, -1, -2",
            "Bild schärfen": "0, -1, 0; -1, 5, -1; 0, -1, 0",
            "Weichzeichnen (3×3 Mittelwert)": "0.11, 0.11, 0.11; 0.11, 0.11, 0.11; 0.11, 0.11, 0.11",
        },
        value="Umriß & Punkt-Detektor (Laplace)",
        label="Vorlage für 3×3-Filter",
    )
    relu_ui = mo.ui.checkbox(value=True, label="ReLU max(0, z) aktivieren")
    stride_ui = mo.ui.dropdown(options={"Stride 1": 1, "Stride 2": 2}, value="Stride 1", label="Schrittweite")
    pad_ui = mo.ui.dropdown(options={"Same (Padding = 1)": 1, "Valid (Padding = 0)": 0}, value="Same (Padding = 1)", label="Rand-Auffüllung")
    mo.hstack([img_ui, kernel_ui, stride_ui, pad_ui, relu_ui])
    return img_ui, kernel_ui, pad_ui, relu_ui, stride_ui


@app.cell
def _(kernel_ui, mo):
    custom_k_ui = mo.ui.text(
        value=kernel_ui.value,
        label="Eigene 9 Filtergewichte (3 Zeilen getrennt durch ';', Werte durch ','):",
        full_width=True,
    )
    custom_k_ui
    return (custom_k_ui,)


@app.cell
def _(Path, custom_k_ui, device, img_ui, nn, np, pad_ui, plt, relu_ui, stride_ui, torch):
    size = 64
    yy, xx = np.mgrid[0:size, 0:size]
    npz_candidates = [Path("datasets/nih_malaria_patients_mini.npz"), Path("../../datasets/nih_malaria_patients_mini.npz")]
    npz_p = next((p for p in npz_candidates if p.exists()), None)

    if img_ui.value == "cell" and npz_p is not None:
        d = np.load(npz_p, allow_pickle=True)
        inf_idx = int(np.where(d["y_test"] == 1)[0][0])
        rgb = d["X_test"][inf_idx].astype(np.float32) / 255.0  # [3, 64, 64]
        img = (0.25 * rgb[0] + 0.60 * rgb[1] + 0.15 * rgb[2]).astype(np.float32)
    elif img_ui.value == "cell":
        dist_cell = np.sqrt((xx - 32) ** 2 + (yy - 31) ** 2)
        img = np.where(dist_cell <= 24, 0.78 - 0.12 * np.exp(-((dist_cell) / 10) ** 2), 0.06).astype(np.float32)
        p1 = np.exp(-(((xx - 39) ** 2 + (yy - 36) ** 2) / (2 * 2.3 ** 2)))
        img = np.clip(img - 0.55 * p1, 0.0, 1.0).astype(np.float32)
    else:
        img = np.full((size, size), 0.12, dtype=np.float32)
        img[10:54, 10:28] = 0.85
        dist_c = np.sqrt((xx - 44) ** 2 + (yy - 22) ** 2)
        img[dist_c <= 10] = 0.92
        img[42:46, 34:56] = 0.88
        img[34:56, 43:47] = 0.88

    try:
        vals = [float(v.strip()) for row in custom_k_ui.value.split(";") for v in row.split(",") if v.strip()]
        K = np.array(vals[:9], dtype=np.float32).reshape(3, 3)
    except Exception:
        K = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)

    conv = nn.Conv2d(1, 1, kernel_size=3, stride=int(stride_ui.value), padding=int(pad_ui.value), bias=False).to(device)
    with torch.no_grad():
        conv.weight.copy_(torch.from_numpy(K).view(1, 1, 3, 3).to(device))
        x_t = torch.from_numpy(img).view(1, 1, size, size).to(device)
        fmap_t = conv(x_t)
        if relu_ui.value:
            fmap_t = torch.relu(fmap_t)
        pool_t = nn.MaxPool2d(kernel_size=2, stride=2)(fmap_t)

    fmap = fmap_t.squeeze().cpu().numpy()
    pooled = pool_t.squeeze().cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5), dpi=130)
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"1. Eingabe ({size}×{size})")
    axes[1].imshow(fmap, cmap="viridis")
    axes[1].set_title(f"2. Feature Map ({fmap.shape[0]}×{fmap.shape[1]})")
    axes[2].imshow(pooled, cmap="viridis")
    axes[2].set_title(f"3. Nach 2×2 Max-Pooling ({pooled.shape[0]}×{pooled.shape[1]})")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    fig
    return


if __name__ == "__main__":
    app.run()
