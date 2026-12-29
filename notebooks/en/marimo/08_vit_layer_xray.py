import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import base64
    import io
    import json
    from pathlib import Path
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    CELL_EN = {
        "inf_clear": (
            "1. Parasitized (clear parasite inside cell)",
            "The 3 attention heads in Block 12 and the 12-layer rollout focus sharply on the 2–4 central parasite patches, producing a clean signal against the rest of the cell.",
        ),
        "inf_edge": (
            "2. Parasitized (parasite right at cell edge)",
            "Without sliding 3×3 convolutions, the [CLS] token locates the edge parasite in a single global Self-Attention step: any of the 196 patches can talk directly to any border patch.",
        ),
        "hlt_pink": (
            "3. Uninfected (typical smooth pink blood cell)",
            "No individual patch breaks away from the smooth cell surface: attention stays evenly spread along the cell contour, and the green Uninfected dimensions in [CLS] dominate clearly.",
        ),
        "hlt_purple": (
            "4. Uninfected (strongly purple-stained decoy!)",
            "The Vision Transformer is not fooled by the heavy purple base stain either: because all interior cell patches resemble one another, no global contrast outlier fires.",
        ),
        "inf_subtle": (
            "5. Parasitized (small, faint parasite spot)",
            "Revealing comparison to the CNN: thanks to global context across all 196 patches, the ViT compares even faint inclusions directly against the surrounding healthy cell area.",
        ),
        "borderline": (
            "6. Borderline case (close model uncertainty)",
            "Direct comparison on a hard borderline cell: notice how confident or uncertain ViT-Tiny is compared to the 93,730-parameter CNN; for critical cases, expert review (Human-in-the-Loop) remains essential.",
        ),
    }

    return CELL_EN, Image, Path, base64, io, json, mo, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Lecture 08 (Outlook): Vision Transformer X-Ray (`ViT-Tiny`)

        Follow the exact same **6 unseen NIH malaria cells** from the CNN lab through our fine-tuned
        **Vision Transformer** (`vit_tiny_patch16_224` from `timm`, 12 blocks, 3 attention heads): from the
        **14 × 14 = 196 image patches** through learned **Positional Embeddings**, **Multi-Head Self-Attention**
        in Blocks 2, 6, and 12 with **12-Block Rollout**, to the final **`[CLS]` token** (192 dimensions) and a
        direct Softmax comparison with our CNN.
        """
    )
    return


@app.cell
def _(Path, json):
    candidates = [
        Path("research/extracted/vl08/vit_layer_xray_data.json"),
        Path("../../research/extracted/vl08/vit_layer_xray_data.json"),
        Path("../../../research/extracted/vl08/vit_layer_xray_data.json"),
    ]
    data_p = next((p for p in candidates if p.exists()), None)
    vit_data = json.loads(data_p.read_text()) if data_p else None
    return (vit_data,)


@app.cell
def _(CELL_EN, mo, vit_data):
    cell_opts = (
        {CELL_EN.get(c["id"], (c["title"], ""))[0]: c["id"] for c in vit_data["cells"]}
        if vit_data
        else {"Sample Cell": "demo"}
    )
    cell_ui = mo.ui.dropdown(options=cell_opts, value=next(iter(cell_opts.keys())), label="Unseen NIH Test Cell")
    stage_ui = mo.ui.dropdown(
        options={
            "0. Patch Splitting (14 × 14 patches of 16 × 16)": 0,
            "1. Patch Embedding + Positional Similarity": 1,
            "2. Early Self-Attention (Block 2 · 3 Heads)": 2,
            "3. Middle Self-Attention (Block 6 · 3 Heads)": 3,
            "4. Final Self-Attention (Block 12 + Rollout)": 4,
            "5. [CLS] Vector (192) → Softmax vs. CNN": 5,
        },
        value="4. Final Self-Attention (Block 12 + Rollout)",
        label="Transformer Stage",
    )
    patch_ui = mo.ui.slider(0, 195, value=90, label="Reference Patch (#0..#195)")
    mo.hstack([cell_ui, stage_ui, patch_ui])
    return cell_ui, patch_ui, stage_ui


@app.cell
def _(CELL_EN, Image, base64, cell_ui, io, mo, np, patch_ui, plt, stage_ui, vit_data):
    if vit_data is None:
        mo.md("Please run `research/extracted/vl08/export_vit_layer_xray.py` first.")
    else:
        cell = next(c for c in vit_data["cells"] if c["id"] == cell_ui.value)
        note_en = CELL_EN.get(cell["id"], (cell["title"], cell["note"]))[1]
        b64_img = cell["input_png"].split(",", 1)[1]
        im_rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64_img))).convert("RGB"), dtype=np.float32) / 255.0
        st = int(stage_ui.value)
        p_idx = int(patch_ui.value)
        pr, pc = divmod(p_idx, 14)

        def decode14(b64_s):
            return np.frombuffer(base64.b64decode(b64_s), dtype=np.uint8).reshape(14, 14).astype(np.float32) / 255.0

        if st == 0:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.8), dpi=130)
            ax1.imshow(im_rgb)
            step = im_rgb.shape[0] / 14.0
            for k in range(1, 14):
                ax1.axhline(k * step, color="white", lw=0.6, alpha=0.55)
                ax1.axvline(k * step, color="white", lw=0.6, alpha=0.55)
            ax1.add_patch(plt.Rectangle((pc * step, pr * step), step, step, fill=False, ec="#f6b73c", lw=2.2))
            ax1.set_title(f"14 × 14 Patch Grid (active: #{p_idx})")
            ax1.axis("off")

            r0, r1 = int(pr * step), max(int((pr + 1) * step), int(pr * step) + 1)
            c0, c1 = int(pc * step), max(int((pc + 1) * step), int(pc * step) + 1)
            ax2.imshow(im_rgb[r0:r1, c0:c1], interpolation="nearest")
            ax2.set_title(f"Patch #{p_idx} (Row {pr + 1}, Col {pc + 1}) → 1 Token")
            ax2.axis("off")
        elif st == 1:
            pnorm = decode14(cell["patch_norm"]["data"])
            pos_mat = np.frombuffer(base64.b64decode(vit_data["pos_sim"]), dtype=np.uint8).reshape(196, 196)
            pos_map = pos_mat[p_idx].reshape(14, 14).astype(np.float32) / 127.5 - 1.0
            fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4), dpi=130)
            axes[0].imshow(im_rgb)
            axes[0].set_title(f"Original ({cell['smear_id']})")
            axes[1].imshow(pnorm, cmap="magma")
            axes[1].set_title("Patch Embedding Norm (14×14)")
            axes[2].imshow(pos_map, cmap="coolwarm", vmin=-1.0, vmax=1.0)
            axes[2].set_title(f"Positional Similarity to #{p_idx}")
            for ax in axes:
                ax.axis("off")
        elif st in (2, 3, 4):
            blk = cell[{2: "early", 3: "mid", 4: "late"}[st]]
            fig, axes = plt.subplots(1, 5, figsize=(12.5, 2.7), dpi=130)
            axes[0].imshow(im_rgb)
            axes[0].set_title("Original Cell")
            for h_i in range(3):
                axes[h_i + 1].imshow(decode14(blk["cls_heads"][h_i]["data"]), cmap="magma")
                axes[h_i + 1].set_title(f"Block {blk['block']} · Head {h_i + 1}")
            if st == 4:
                axes[4].imshow(decode14(cell["rollout"]["data"]), cmap="magma")
                axes[4].set_title("12-Block Rollout")
            else:
                axes[4].imshow(decode14(blk["cls_mean"]["data"]), cmap="magma")
                axes[4].set_title(f"Block {blk['block']} · Mean")
            for ax in axes:
                ax.axis("off")
        else:
            contrib = np.array(cell["cls_contrib_192"], dtype=np.float32)
            probs = cell["probs"]
            cnn_p = cell["cnn_probs"]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.2), dpi=130, gridspec_kw={"width_ratios": [1.6, 1.1]})
            cols = ["#c0483a" if v >= 0 else "#2c7a6b" for v in contrib]
            ax1.bar(np.arange(len(contrib)), contrib, color=cols, width=0.85)
            ax1.axhline(0, color="#333", lw=0.8)
            ax1.set_title("192 Dimensions of [CLS] Token (red = Parasitized, green = Uninfected)")
            ax1.set_xlabel("[CLS] Dimension")
            ax2.barh(["CNN P(Inf.)", "ViT P(Inf.)"], [cnn_p[1] * 100, probs[1] * 100], color=["#2c5f76", "#6d4c9f"])
            ax2.set_xlim(0, 114)
            ax2.set_xlabel("Probability Parasitized (%)")
            ax2.set_title("Direct Comparison CNN vs. ViT-Tiny")
            for idx_b, val in enumerate([cnn_p[1] * 100, probs[1] * 100]):
                ax2.text(val + 2, idx_b, f"{val:.1f}%", va="center", fontweight="bold")
        plt.tight_layout()
        info = mo.md(
            f"**`ViT-Tiny`:** P(Uninfected) = **{cell['probs'][0]*100:.1f}%** · "
            f"P(Parasitized) = **{cell['probs'][1]*100:.1f}%** "
            f"(Comparison `CompactMalariaCNN`: P(Parasitized) = **{cell['cnn_probs'][1]*100:.1f}%**) · "
            f"True Label: **{'Parasitized' if cell['true_label']==1 else 'Uninfected'}**  \n"
            f"{note_en}"
        )
        mo.vstack([fig, info])
    return


if __name__ == "__main__":
    app.run()
