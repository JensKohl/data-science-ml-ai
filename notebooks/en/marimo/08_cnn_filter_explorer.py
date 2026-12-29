import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import base64
    import io
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from PIL import Image
    import torch
    import torch.nn as nn

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    return Image, Path, base64, device, io, mo, nn, np, plt, torch


@app.cell
def _(mo):
    mo.md(
        """
        # Lecture 08: Interactive 3×3 Filter, Convolution & Max-Pooling Explorer (PyTorch)

        Explore live how a **2D convolutional layer (`nn.Conv2d`)** with just **9 weights** in a
        3×3 filter (**kernel**) detects edges, contours, and spot structures anywhere in an image,
        what role **padding**, **stride**, and **`ReLU`** play, and how **Max-Pooling (2×2, Stride = 2)**
        compresses data volume by 75%. Without `ReLU`, the centered **`RdBu_r`** color scale maps negative
        values to blue, zero to white, and positive values to red.
        """
    )
    return


@app.cell
def _(mo):
    img_ui = mo.ui.dropdown(
        options={
            "1. Labrador in Grass (Original Photo)": "dog",
            "2. Malaria Blood Cell (Case Study Preview, NIH / Model Cell)": "cell",
            "3. Geometric Test Pattern (Edges, Cross & Circle)": "geom",
        },
        value="1. Labrador in Grass (Original Photo)",
        label="Input Image (96×96)",
    )
    kernel_ui = mo.ui.dropdown(
        options={
            "Outline & Spot Detector (Laplacian)": "0, -1, 0; -1, 4, -1; 0, -1, 0",
            "Vertical Edges (Sobel X)": "1, 0, -1; 2, 0, -2; 1, 0, -1",
            "Horizontal Edges (Sobel Y)": "-1, -2, -1; 0, 0, 0; 1, 2, 1",
            "Diagonal Edges (Self-Test #5)": "2, 1, 0; 1, 0, -1; 0, -1, -2",
            "Sharpen Contrast & Edges": "0, -1, 0; -1, 5, -1; 0, -1, 0",
            "Box Blur (Average 1/9)": "0.111, 0.111, 0.111; 0.111, 0.111, 0.111; 0.111, 0.111, 0.111",
            "Unchanged Original (Identity)": "0, 0, 0; 0, 1, 0; 0, 0, 0",
        },
        value="Outline & Spot Detector (Laplacian)",
        label="3×3 Filter Preset",
    )
    relu_ui = mo.ui.checkbox(value=True, label="Enable ReLU max(0, z)")
    stride_ui = mo.ui.dropdown(options={"Stride 1": 1, "Stride 2": 2}, value="Stride 1", label="Stride")
    pad_ui = mo.ui.dropdown(options={"Same (Padding = 1)": 1, "Valid (Padding = 0)": 0}, value="Same (Padding = 1)", label="Padding")
    mo.hstack([img_ui, kernel_ui, stride_ui, pad_ui, relu_ui])
    return img_ui, kernel_ui, pad_ui, relu_ui, stride_ui


@app.cell
def _(kernel_ui, mo):
    custom_k_ui = mo.ui.text(
        value=kernel_ui.value,
        label="Custom 9 filter weights (3 rows separated by ';', values by ','):",
        full_width=True,
    )
    custom_k_ui
    return (custom_k_ui,)


@app.cell
def _(Image, Path, base64, custom_k_ui, device, img_ui, io, mo, nn, np, pad_ui, plt, relu_ui, stride_ui, torch):
    size = 96
    yy, xx = np.mgrid[0:size, 0:size]
    npz_candidates = [
        Path("datasets/nih_malaria_patients_mini.npz"),
        Path("../../datasets/nih_malaria_patients_mini.npz"),
        Path("../../../datasets/nih_malaria_patients_mini.npz"),
    ]
    npz_p = next((p for p in npz_candidates if p.exists()), None)

    DOG_B64 = (
        "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBAUEBAYFBQUGBgYHCQ4JCQgICRINDQoOFRIWFhUSFBQXGiEcFxgfGRQUHScdHyIjJSUlFhwpLCgkKyEkJST/"
        "2wBDAQYGBgkICREJCREkGBQYJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCT/wAARCABgAGADASIAAhEBAxEB/"
        "8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2Jyg"
        "gkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDx"
        "MXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3A"
        "AECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6g"
        "oOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDrcMfxq"
        "9a6HqV6m+2sp5F/vBeD+NXdIlsNG1GLzwl3cgMx5ykeMdu556mu38MapdT6Y93eyoZJpXeOLOBHFnCj8hk/WvCo0lPdluhJK7PN7nS7/T+bqznhB7shA/Oqx"
        "YEbT34r0iy8dadq2oXlnBNBcx26gStEwkUE9K4TV7eIX0kkDpJFISyGM8e49vpSq0lBXQpU3FXKDYAB4460PGvynAx700xhiCqv8vvnFDKMD52zn0OPxrnJL"
        "aNvO0HkfypXVSpDEgdfTmoohtIAzyOtT+W2MH8hTRIwLuQD065PNJsOBgkj14qyt7b2Cq8+nyXw77XCBfw6mtSz17wlcqEudLktWYdd7A/nmrhTUupoqbauj"
        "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"
    )

    if img_ui.value == "dog":
        im_dog = Image.open(io.BytesIO(base64.b64decode(DOG_B64))).convert("RGB").resize((size, size))
        rgb = np.asarray(im_dog, dtype=np.float32) / 255.0
        img = (0.25 * rgb[:, :, 0] + 0.60 * rgb[:, :, 1] + 0.15 * rgb[:, :, 2]).astype(np.float32)
    elif img_ui.value == "cell" and npz_p is not None:
        d = np.load(npz_p, allow_pickle=True)
        inf_idx = int(np.where(d["y_test"] == 1)[0][0])
        rgb_u8 = np.transpose(d["X_test"][inf_idx], (1, 2, 0))
        im_cell = Image.fromarray(rgb_u8).resize((size, size), Image.BILINEAR)
        rgb = np.asarray(im_cell, dtype=np.float32) / 255.0
        img = (0.25 * rgb[:, :, 0] + 0.60 * rgb[:, :, 1] + 0.15 * rgb[:, :, 2]).astype(np.float32)
    elif img_ui.value == "cell":
        dist_cell = np.sqrt((xx - 48) ** 2 + (yy - 46) ** 2)
        img = np.where(dist_cell <= 36, 0.78 - 0.12 * np.exp(-((dist_cell) / 15) ** 2), 0.06).astype(np.float32)
        p1 = np.exp(-(((xx - 58) ** 2 + (yy - 54) ** 2) / (2 * 3.5 ** 2)))
        img = np.clip(img - 0.55 * p1, 0.0, 1.0).astype(np.float32)
    else:
        img = np.full((size, size), 0.10, dtype=np.float32)
        img[16:80, 14:42] = 0.86
        dist_c = np.sqrt((xx - 67) ** 2 + (yy - 31) ** 2)
        img[dist_c <= 15] = 0.92
        img[62:68, 52:84] = 0.90
        img[50:82, 65:71] = 0.90

    try:
        vals = [float(v.strip()) for row in custom_k_ui.value.split(";") for v in row.split(",") if v.strip()]
        if len(vals) != 9:
            raise ValueError("Exactly 9 values required")
        K = np.array(vals, dtype=np.float32).reshape(3, 3)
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

    if relu_ui.value:
        cmap = "viridis"
        vmin = 0.0
        vmax = max(float(fmap.max()), 1e-6)
        conv_title = f"2. Feature Map + ReLU ({fmap.shape[0]}×{fmap.shape[1]})"
    else:
        cmap = "RdBu_r"
        abs_max = max(float(np.abs(fmap).max()), 1e-6)
        vmin, vmax = -abs_max, abs_max
        conv_title = f"2. Raw Convolution Without ReLU ({fmap.shape[0]}×{fmap.shape[1]})"

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.65), dpi=130)
    axes[0].imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title(f"1. Input ({size}×{size})")

    im1 = axes[1].imshow(fmap, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[1].set_title(conv_title)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(pooled, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[2].set_title(f"3. After 2×2 Max-Pooling ({pooled.shape[0]}×{pooled.shape[1]})")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()

    stats = mo.md(
        f"**Feature Map Range:** min = `{fmap.min():+.3f}`, max = `{fmap.max():+.3f}` · "
        f"**Color Scale:** {'`viridis` from 0 (ReLU active)' if relu_ui.value else '`RdBu_r` centered at 0 (blue = negative, white = 0, red = positive)'}"
    )
    mo.vstack([fig, stats])
    return


if __name__ == "__main__":
    app.run()
