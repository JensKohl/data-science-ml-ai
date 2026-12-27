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

    return Image, Path, base64, io, json, mo, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Vorlesung 08 (Ausblick): Röntgenblick in den Vision Transformer (`ViT-Tiny`)

        Verfolgen Sie exakt dieselben **6 ungesehenen NIH-Malariazellen** wie im CNN-Labor durch unseren feinangepaßten
        **Vision Transformer** (`vit_tiny_patch16_224` aus `timm`, 12 Blöcke, 3 Attention-Köpfe): von den **14 × 14 = 196 Bildkacheln**
        über die gelernten **Positions-Embeddings**, die **Multi-Head Self-Attention** in Block 2, 6 und 12 samt **12-Block-Rollout**
        bis zum finalen **`[CLS]`-Token** (192 Dimensionen) und dem direkten Softmax-Vergleich mit unserem CNN.
        """
    )
    return


@app.cell
def _(Path, json):
    candidates = [
        Path("research/extracted/vl08/vit_layer_xray_data.json"),
        Path("../../research/extracted/vl08/vit_layer_xray_data.json"),
    ]
    data_p = next((p for p in candidates if p.exists()), None)
    vit_data = json.loads(data_p.read_text()) if data_p else None
    return (vit_data,)


@app.cell
def _(mo, vit_data):
    cell_opts = {c["title"]: c["id"] for c in vit_data["cells"]} if vit_data else {"Beispielzelle": "demo"}
    cell_ui = mo.ui.dropdown(options=cell_opts, value=next(iter(cell_opts.keys())), label="Ungesehene NIH-Testzelle")
    stage_ui = mo.ui.dropdown(
        options={
            "0. Patch-Zerlegung (14 × 14 Kacheln à 16 × 16)": 0,
            "1. Patch-Embedding + Positions-Ähnlichkeit": 1,
            "2. Frühe Self-Attention (Block 2 · 3 Köpfe)": 2,
            "3. Mittlere Self-Attention (Block 6 · 3 Köpfe)": 3,
            "4. Finale Self-Attention (Block 12 + Rollout)": 4,
            "5. [CLS]-Vektor (192) → Softmax vs. CNN": 5,
        },
        value="4. Finale Self-Attention (Block 12 + Rollout)",
        label="Transformer-Station",
    )
    patch_ui = mo.ui.slider(0, 195, value=90, label="Referenz-Kachel (#0..#195)")
    mo.hstack([cell_ui, stage_ui, patch_ui])
    return cell_ui, patch_ui, stage_ui


@app.cell
def _(Image, base64, cell_ui, io, mo, np, patch_ui, plt, stage_ui, vit_data):
    if vit_data is None:
        mo.md("Bitte zuerst `research/extracted/vl08/export_vit_layer_xray.py` ausführen.")
    else:
        cell = next(c for c in vit_data["cells"] if c["id"] == cell_ui.value)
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
            ax1.set_title(f"14 × 14 Kachelgitter (aktiv: #{p_idx})")
            ax1.axis("off")

            r0, r1 = int(pr * step), max(int((pr + 1) * step), int(pr * step) + 1)
            c0, c1 = int(pc * step), max(int((pc + 1) * step), int(pc * step) + 1)
            ax2.imshow(im_rgb[r0:r1, c0:c1], interpolation="nearest")
            ax2.set_title(f"Kachel #{p_idx} (Zeile {pr + 1}, Spalte {pc + 1}) → 1 Token")
            ax2.axis("off")
        elif st == 1:
            pnorm = decode14(cell["patch_norm"]["data"])
            pos_mat = np.frombuffer(base64.b64decode(vit_data["pos_sim"]), dtype=np.uint8).reshape(196, 196)
            pos_map = pos_mat[p_idx].reshape(14, 14).astype(np.float32) / 127.5 - 1.0
            fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4), dpi=130)
            axes[0].imshow(im_rgb)
            axes[0].set_title(f"Original ({cell['smear_id']})")
            axes[1].imshow(pnorm, cmap="magma")
            axes[1].set_title("Patch-Embedding-Norm (14×14)")
            axes[2].imshow(pos_map, cmap="coolwarm", vmin=-1.0, vmax=1.0)
            axes[2].set_title(f"Positions-Ähnlichkeit zu #{p_idx}")
            for ax in axes:
                ax.axis("off")
        elif st in (2, 3, 4):
            blk = cell[{2: "early", 3: "mid", 4: "late"}[st]]
            fig, axes = plt.subplots(1, 5, figsize=(12.5, 2.7), dpi=130)
            axes[0].imshow(im_rgb)
            axes[0].set_title("Originalzelle")
            for h_i in range(3):
                axes[h_i + 1].imshow(decode14(blk["cls_heads"][h_i]["data"]), cmap="magma")
                axes[h_i + 1].set_title(f"Block {blk['block']} · Kopf {h_i + 1}")
            if st == 4:
                axes[4].imshow(decode14(cell["rollout"]["data"]), cmap="magma")
                axes[4].set_title("12-Block Rollout")
            else:
                axes[4].imshow(decode14(blk["cls_mean"]["data"]), cmap="magma")
                axes[4].set_title(f"Block {blk['block']} · Mittelwert")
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
            ax1.set_title("192 Dimensionen des [CLS]-Tokens (rot = Infiziert, grün = Gesund)")
            ax1.set_xlabel("[CLS]-Dimension")
            ax2.barh(["CNN P(Inf.)", "ViT P(Inf.)"], [cnn_p[1] * 100, probs[1] * 100], color=["#2c5f76", "#6d4c9f"])
            ax2.set_xlim(0, 114)
            ax2.set_xlabel("Wahrscheinlichkeit Infiziert (%)")
            ax2.set_title("Direktvergleich CNN vs. ViT-Tiny")
            for idx_b, val in enumerate([cnn_p[1] * 100, probs[1] * 100]):
                ax2.text(val + 2, idx_b, f"{val:.1f} %", va="center", fontweight="bold")
        plt.tight_layout()
        info = mo.md(
            f"**`ViT-Tiny`:** P(Gesund) = **{cell['probs'][0]*100:.1f} %** · "
            f"P(Infiziert) = **{cell['probs'][1]*100:.1f} %** "
            f"(Vergleich `CompactMalariaCNN`: P(Infiziert) = **{cell['cnn_probs'][1]*100:.1f} %**) · "
            f"Wahres Label: **{'Infiziert' if cell['true_label']==1 else 'Gesund'}**  \n"
            f"{cell['note']}"
        )
        mo.vstack([fig, info])
    return


if __name__ == "__main__":
    app.run()
