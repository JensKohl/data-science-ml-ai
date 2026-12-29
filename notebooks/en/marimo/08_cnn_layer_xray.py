import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from PIL import Image
    import io
    import base64
    import torch
    import torch.nn as nn

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    class CompactMalariaCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(128, 2),
            )

        def forward(self, x):
            return self.head(self.features(x))

    CELL_EN = {
        "inf_clear": (
            "1. Parasitized (clear parasite inside cell)",
            "Distinct dark-purple parasite inclusion: Blocks 1 & 2 capture edges and ring contrast, while Block 3 concentrates the signal into a few highly active parasite channels.",
        ),
        "inf_edge": (
            "2. Parasitized (parasite right at cell edge)",
            "The parasite sits near the outer rim rather than the center: thanks to shared 3×3 filters (weight sharing), the exact same detector channels fire reliably at the border too!",
        ),
        "hlt_pink": (
            "3. Uninfected (typical smooth pink blood cell)",
            "Uniform cytoplasm with no local contrast break: Block 1 highlights only the smooth outer cell border, while Block 3 stays nearly silent inside -> clear vote for Uninfected.",
        ),
        "hlt_purple": (
            "4. Uninfected (strongly purple-stained decoy!)",
            "The entire healthy cell has a bluish-purple tint (staining variance!). A simple color threshold would fail, but the CNN checks local contrasts and stays calm.",
        ),
        "inf_subtle": (
            "5. Parasitized (small, faint parasite spot)",
            "Subtler, lower-contrast inclusion: only the deeper blocks (Blocks 2 & 3) separate the small parasite signal cleanly from background noise.",
        ),
        "borderline": (
            "6. Borderline case (close model uncertainty)",
            "Close call near 50%: this is exactly the type of uncertain cell a Human-in-the-Loop screening system prioritizes for final expert review!",
        ),
    }

    return CELL_EN, CompactMalariaCNN, Image, Path, base64, device, io, json, mo, nn, np, plt, torch


@app.cell
def _(mo):
    mo.md(
        """
        # Lecture 08: CNN Layer X-Ray: A Malaria Cell Travels Through Every Layer

        Watch live in a real PyTorch forward pass how our **93,730-parameter `CompactMalariaCNN`** processes an unseen
        NIH malaria blood cell step by step: from the RGB input image (3 × 128 × 128) through the three convolutional blocks
        (32 × 64 × 64 → 64 × 32 × 32 → 128 × 16 × 16) and **Global Average Pooling** (128 values) to the final
        **Softmax diagnosis** (*Uninfected* vs. *Parasitized*).
        """
    )
    return


@app.cell
def _(CompactMalariaCNN, Path, device, json, torch):
    data_candidates = [
        Path("research/extracted/vl08/cnn_layer_xray_data.json"),
        Path("../../research/extracted/vl08/cnn_layer_xray_data.json"),
        Path("../../../research/extracted/vl08/cnn_layer_xray_data.json"),
    ]
    ckpt_candidates = [
        Path("research/extracted/vl08/compact_malaria_cnn.pt"),
        Path("../../research/extracted/vl08/compact_malaria_cnn.pt"),
        Path("../../../research/extracted/vl08/compact_malaria_cnn.pt"),
    ]
    data_p = next((p for p in data_candidates if p.exists()), None)
    ckpt_p = next((p for p in ckpt_candidates if p.exists()), None)

    xray_data = json.loads(data_p.read_text()) if data_p else None
    model = CompactMalariaCNN().to(device)
    has_weights = False
    if ckpt_p is not None:
        model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
        model.eval()
        has_weights = True
    return has_weights, model, xray_data


@app.cell
def _(CELL_EN, mo, xray_data):
    cell_opts = (
        {CELL_EN.get(c["id"], (c["title"], ""))[0]: c["id"] for c in xray_data["cells"]}
        if xray_data
        else {"Sample Cell": "demo"}
    )
    cell_ui = mo.ui.dropdown(options=cell_opts, value=next(iter(cell_opts.keys())), label="Unseen NIH Test Cell")
    stage_ui = mo.ui.dropdown(
        options={
            "0. Input (RGB 3 × 128 × 128)": 0,
            "1. Conv Block 1 (32 × 64 × 64)": 1,
            "2. Conv Block 2 (64 × 32 × 32)": 2,
            "3. Conv Block 3 (128 × 16 × 16)": 3,
            "4. Global Average Pooling (128 values)": 4,
            "5. Linear(128, 2) + Softmax (Diagnosis)": 5,
        },
        value="3. Conv Block 3 (128 × 16 × 16)",
        label="Network Stage",
    )
    mo.hstack([cell_ui, stage_ui])
    return cell_ui, stage_ui


@app.cell
def _(CELL_EN, Image, base64, cell_ui, device, has_weights, io, mo, model, np, plt, stage_ui, torch, xray_data):
    if xray_data is None:
        mo.md("Please run `research/extracted/vl08/export_cnn_layer_xray.py` first.")
    else:
        cell = next(c for c in xray_data["cells"] if c["id"] == cell_ui.value)
        note_en = CELL_EN.get(cell["id"], (cell["title"], cell["note"]))[1]
        b64_str = cell["input_png"].split(",", 1)[1]
        im_rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGB"), dtype=np.float32) / 255.0

        # Live PyTorch forward pass if weights are available locally
        if has_weights:
            x_t = torch.from_numpy(np.transpose(im_rgb, (2, 0, 1))).unsqueeze(0).to(device)
            mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
            with torch.no_grad():
                x_n = (x_t - mean) / std
                b1_t = model.features[0:4](x_n)
                b2_t = model.features[4:8](b1_t)
                b3_t = model.features[8:12](b2_t)
                b1 = b1_t.squeeze(0).cpu().numpy()
                b2 = b2_t.squeeze(0).cpu().numpy()
                b3 = b3_t.squeeze(0).cpu().numpy()
                gap_t = model.head[0](b3_t).flatten(1)
                gap = gap_t.squeeze(0).cpu().numpy()
                logits = model.head[3](gap_t).squeeze(0).cpu().numpy()
                probs = np.exp(logits - logits.max())
                probs = probs / probs.sum()
                W = model.head[3].weight.detach().cpu().numpy()
                contrib = gap * (W[1] - W[0])
        else:
            b1 = b2 = b3 = None
            gap = np.array(cell["gap_128"], dtype=np.float32)
            contrib = np.array(cell["contrib_128"], dtype=np.float32)
            logits = np.array(cell["logits"], dtype=np.float32)
            probs = np.array(cell["probs"], dtype=np.float32)

        st = int(stage_ui.value)
        if st == 0:
            fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.0), dpi=130)
            axes[0].imshow(im_rgb)
            axes[0].set_title("Input RGB (128×128)")
            for i, (nm, cm) in enumerate([("Red Channel (R)", "Reds"), ("Green Channel (G)", "Greens"), ("Blue Channel (B)", "Blues")], 1):
                axes[i].imshow(im_rgb[:, :, i - 1], cmap=cm, vmin=0, vmax=1)
                axes[i].set_title(nm)
            for ax in axes:
                ax.axis("off")
        elif st in (1, 2, 3):
            block_key = f"block{st}"
            maps_meta = cell[block_key]
            arr_live = {1: b1, 2: b2, 3: b3}[st]
            fig, axes = plt.subplots(2, 5, figsize=(12.0, 4.6), dpi=130)
            axes[0, 0].imshow(im_rgb)
            axes[0, 0].set_title("Original Cell")
            axes[0, 0].axis("off")
            axes[1, 0].axis("off")
            axes[1, 0].text(
                0.5, 0.5,
                f"Block {st}\nSmear {cell['smear_id']}\nTrue Label:\n{'Parasitized' if cell['true_label']==1 else 'Uninfected'}",
                ha="center", va="center", fontsize=10, fontweight="bold",
            )
            for idx, m in enumerate(maps_meta[:8]):
                r, c_i = divmod(idx, 4)
                ax = axes[r, c_i + 1]
                ch = m["ch"]
                if arr_live is not None:
                    fmap = arr_live[ch]
                else:
                    raw = np.frombuffer(base64.b64decode(m["data"]), dtype=np.uint8)
                    fmap = raw.reshape(m["size"], m["size"]).astype(np.float32) / 255.0 * m["vmax"]
                ax.imshow(fmap, cmap="viridis", vmin=0.0)
                lbl = f"Channel #{ch}"
                if st == 3 and "contrib" in m:
                    lbl += f" ({m['contrib']:+.2f})"
                ax.set_title(lbl, fontsize=9)
                ax.axis("off")
        elif st == 4:
            fig, ax = plt.subplots(figsize=(11.5, 3.3), dpi=130)
            xs = np.arange(len(contrib))
            cols = ["#d96b5c" if v >= 0 else "#2c7a6b" for v in contrib]
            ax.bar(xs, contrib, color=cols, width=0.85)
            ax.axhline(0, color="#333", linewidth=0.9)
            ax.set_title("Global Average Pooling (128 Channels): Contribution per Channel (red = Parasitized, green = Uninfected)")
            ax.set_xlabel("Channel Index (0..127)")
            ax.set_ylabel("Contribution to Logit Difference")
        else:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.2), dpi=130, gridspec_kw={"width_ratios": [1, 1.8]})
            ax1.imshow(im_rgb)
            ax1.set_title(f"Smear {cell['smear_id']} (True: {'Parasitized' if cell['true_label']==1 else 'Uninfected'})")
            ax1.axis("off")
            ax2.barh(["Uninfected (0)", "Parasitized (1)"], [probs[0] * 100, probs[1] * 100], color=["#2c7a6b", "#d96b5c"])
            ax2.set_xlim(0, 112)
            ax2.set_xlabel("Softmax Probability (%)")
            ax2.set_title(f"Logits: [{logits[0]:+.2f}, {logits[1]:+.2f}] → Prediction")
            for i, p in enumerate(probs):
                ax2.text(p * 100 + 2, i, f"{p*100:.1f}%", va="center", fontweight="bold")
        plt.tight_layout()
        info = mo.md(
            f"**Diagnosis (`CompactMalariaCNN`):** P(Uninfected) = **{probs[0]*100:.1f}%** · "
            f"P(Parasitized) = **{probs[1]*100:.1f}%** · True Label: **{'Parasitized' if cell['true_label']==1 else 'Uninfected'}**  \n"
            f"{note_en}"
        )
        mo.vstack([fig, info])
    return


if __name__ == "__main__":
    app.run()
