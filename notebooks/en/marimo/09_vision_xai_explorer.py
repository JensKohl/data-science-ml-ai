import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import base64
    import io
    import json
    from pathlib import Path
    import marimo as mo
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    return Image, Path, base64, io, json, mo, np, patches, plt


@app.cell
def _(mo):
    mo.md(
        r"""
        # Lecture 09: Vision XAI X-Ray Lab (MobileNetV2 · CompactCNN · ViT-Tiny)
        The exact same unseen **NIH Malaria test cells from Lecture 08** inspected across three cleanly separated models without mixing:
        - **`MobileNetV2` (last Conv `7×7`):** `0. Last Conv A^k` → `1. Weights α` → `2. Maps α·A` → `3. Sum Σ (Top-K)` → `4. ReLU (Phase 1 vs. 2)` → `5. Occlusion Check & Map`
        - **`CompactCNN` (`Block 3`, `16×16`):** `0. Block 3 A^k` → `1. Weights α` → `2. Maps α·A` → `3. Sum Σ (Top-K)` → `4. ReLU (Inf vs. Hlt)` → `5. Occlusion Check & Map`
        - **`ViT-Tiny` (`Block 12`, `14×14`):** `0. Block 12: 3 Heads` → `1. 12-Block Rollout` → `2. Occlusion Check & Map`
        """
    )
    return


@app.cell
def _(Path, json):
    EN_CELL_TEXT = {
        "showcase_shift": (
            "0. Demo Cell (Use Case 1: Phase 1 Rim Shortcut → Phase 2 Parasite)",
            "Direct counterpart to the figures in Use Case 1: in Phase 1 (frozen MobileNetV2), Grad-CAM drifts to the cell rim; after Phase 2 fine-tuning and in ViT-Tiny, activation locks onto the purple parasite.",
        ),
        "inf_clear": (
            "1. Infected (clear parasite inside the cell)",
            "Clear parasite inside the cell (Lecture 08 test cell 1): Phase 2 MobileNetV2, CompactMalariaCNN (16×16), and ViT-Tiny (14×14) all concentrate their focus squarely on the purple inclusion.",
        ),
        "inf_edge": (
            "2. Infected (parasite right at the cell edge)",
            "Parasite near the cell rim (Lecture 08 test cell 2): switch between 7×7 Grad-CAM (MobileNetV2), 16×16 Grad-CAM (CompactCNN), and 14×14 Self-Attention (ViT-Tiny) to see the gain in spatial resolution.",
        ),
        "hlt_pink": (
            "3. Healthy (typical smooth pink blood cell)",
            "Healthy smooth blood cell (Lecture 08 test cell 3): switch the target class at the top to 'Healthy': Grad-CAM now highlights the uniform, unremarkable cell interior as evidence against malaria.",
        ),
        "hlt_purple": (
            "4. Healthy (heavily purple-stained: color decoy!)",
            "Heavily purple-stained healthy cell (Lecture 08 test cell 4, color decoy!): ideal for error diagnosis: while naive color heuristics are fooled, Grad-CAM and ViT Attention show which structure is actually inspected.",
        ),
        "inf_subtle": (
            "5. Infected (small, faint parasite spot)",
            "Faint, small parasite spot (Lecture 08 test cell 5): fine spatial resolution makes the difference here across CompactCNN, Phase 2 MobileNetV2, and ViT-Tiny.",
        ),
        "borderline": (
            "6. Borderline Case (narrow model uncertainty)",
            "Challenging borderline case (Lecture 08 test cell 6): uncertain cases like this belong in a clinical gray zone with human second review (Art. 14 EU AI Act) alongside a visible heatmap.",
        ),
    }

    data_path = Path("research/extracted/vl09/vision_xai_xray_data.json")
    data = json.loads(data_path.read_text(encoding="utf-8"))
    for c in data["cells"]:
        if c["id"] in EN_CELL_TEXT:
            c["title"], c["note"] = EN_CELL_TEXT[c["id"]]
    return (data,)


@app.cell
def _(data, mo):
    cell_dd = mo.ui.dropdown(
        options={c["title"]: i for i, c in enumerate(data["cells"])},
        value=data["cells"][0]["title"],
        label="Malaria Test Cell",
    )
    model_dd = mo.ui.dropdown(
        options={
            "MobileNetV2 (last Conv: 7×7)": "mobilenet",
            "CompactMalariaCNN (Block 3: 16×16)": "cnn",
            "ViT-Tiny (Block 12: 14×14)": "vit",
        },
        value="MobileNetV2 (last Conv: 7×7)",
        label="Model",
    )
    cls_dd = mo.ui.dropdown(
        options={"Infected (c=1)": "inf", "Healthy (c=0)": "hlt"},
        value="Infected (c=1)",
        label="Target Class",
    )
    topk_sl = mo.ui.slider(0, 4, step=1, value=4, label="Top-K level (Step 3)")
    occ_cb = mo.ui.checkbox(value=False, label="Occlusion box active (final step)")
    occ_r = mo.ui.slider(0, 6, step=1, value=3, label="Row (0–6)")
    occ_c = mo.ui.slider(0, 6, step=1, value=5, label="Column (0–6)")
    mo.vstack([mo.hstack([cell_dd, model_dd, cls_dd]), mo.hstack([topk_sl, occ_cb, occ_r, occ_c])])
    return cell_dd, cls_dd, model_dd, occ_c, occ_cb, occ_r, topk_sl


@app.cell
def _(mo, model_dd):
    if model_dd.value == "vit":
        step_opts = {
            "0. Block 12: 3 Attention Heads": 0,
            "1. 12-Block Attention Rollout": 1,
            "2. Occlusion Check & 7×7 Occlusion Map (ViT-Tiny)": 2,
        }
        default_lbl = "0. Block 12: 3 Attention Heads"
    else:
        step_opts = {
            "0. Last Conv: Feature Maps A^k": 0,
            "1. Backward: Channel Weights α_k^c (GAP Bars)": 1,
            "2. Weighted Individual Maps α_k^c · A^k (Red/Blue)": 2,
            "3. Weighted Sum Σ α_k·A^k (Top-K before ReLU)": 3,
            "4. ReLU → Final Grad-CAM Heatmap": 4,
            "5. Occlusion Check & 7×7 Occlusion Map": 5,
        }
        default_lbl = "0. Last Conv: Feature Maps A^k"
    step_dd = mo.ui.dropdown(options=step_opts, value=default_lbl, label="XAI Step")
    step_dd
    return (step_dd,)


@app.cell
def _(Image, base64, cell_dd, cls_dd, data, io, mo, model_dd, np, occ_c, occ_cb, occ_r, patches, plt, step_dd, topk_sl):
    cell = data["cells"][cell_dd.value]
    cls = cls_dd.value
    st = int(step_dd.value)

    raw_png = base64.b64decode(cell["input_png"].split(",", 1)[1])
    orig = np.asarray(Image.open(io.BytesIO(raw_png)).convert("RGB"), dtype=np.float32) / 255.0
    H, W = orig.shape[0], orig.shape[1]

    def _dec_u8(b64_s, n, size=None):
        arr = np.frombuffer(base64.b64decode(b64_s), dtype=np.uint8).reshape(n, n)
        if size is not None:
            arr = np.asarray(Image.fromarray(arr).resize((size, size), Image.BILINEAR))
        return arr.astype(np.float32) / 255.0

    def _dec_relu_cam(signed_obj, n):
        raw = np.frombuffer(base64.b64decode(signed_obj["b64"]), dtype=np.uint8).reshape(n, n).astype(np.float32) - 128.0
        pos = np.maximum(0.0, raw)
        if pos.max() > 0:
            pos /= pos.max()
        return np.asarray(Image.fromarray(np.uint8(pos * 255)).resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0

    def _occ_heatmap(p_base, occ_arr):
        arr = np.array(occ_arr, dtype=np.float32).reshape(7, 7)
        drops = np.maximum(0.0, (p_base - arr) if cls == "inf" else (arr - p_base))
        max_d = float(drops.max())
        norm = np.clip(drops / max(max_d, 0.05), 0.0, 1.0)
        return np.asarray(Image.fromarray(np.uint8(norm * 255)).resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0, max_d

    def _draw_box(ax):
        pw = (48.0 / 224.0) * W; ph = (48.0 / 224.0) * H
        cx = ((int(occ_c.value) * 32 + 16) / 224.0) * W; cy = ((int(occ_r.value) * 32 + 16) / 224.0) * H
        ax.add_patch(patches.Rectangle((max(0, min(W - pw, cx - pw / 2)), max(0, min(H - ph, cy - ph / 2))), pw, ph, facecolor=(0.5, 0.5, 0.5, 0.85), edgecolor="#f59e0b", linewidth=1.8))

    if model_dd.value == "vit":
        vit = cell["vit_tiny"]
        occ_arr = cell["occlusion"]["vit_tiny"]
        if st == 0:
            fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
            for h, ax in enumerate(axes):
                ax.imshow(orig); ax.imshow(_dec_u8(vit["heads"][h], 14, size=W), cmap="jet", alpha=0.55, vmin=0, vmax=1)
                ax.set_title(f"Block 12 · Head {h+1}", fontweight="bold"); ax.axis("off")
            fig.tight_layout()
        elif st == 1:
            mean_h = sum(_dec_u8(vit["heads"][h], 14, size=W) for h in range(3)) / 3.0
            fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.8))
            axes[0].imshow(orig); axes[0].imshow(mean_h, cmap="jet", alpha=0.55, vmin=0, vmax=1); axes[0].set_title("Block 12 (Mean)"); axes[0].axis("off")
            axes[1].imshow(orig); axes[1].imshow(_dec_u8(vit["rollout"], 14, size=W), cmap="jet", alpha=0.55, vmin=0, vmax=1); axes[1].set_title(f"12-Block Rollout (P={vit['prob_inf']*100:.1f}%)"); axes[1].axis("off")
            fig.tight_layout()
        else:
            om, md = _occ_heatmap(vit["prob_inf"], occ_arr)
            idx = int(occ_r.value) * 7 + int(occ_c.value)
            fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8))
            axes[0].imshow(orig); axes[0].imshow(_dec_u8(vit["rollout"], 14, size=W), cmap="jet", alpha=0.55, vmin=0, vmax=1)
            axes[1].imshow(orig); axes[1].imshow(om, cmap="jet", alpha=0.58, vmin=0, vmax=1)
            if occ_cb.value:
                _draw_box(axes[0]); _draw_box(axes[1])
                axes[0].set_xlabel(f"P(Inf): {vit['prob_inf']*100:.1f}% → {occ_arr[idx]*100:.1f}% ({(occ_arr[idx]-vit['prob_inf'])*100:+.1f} pp)")
            axes[0].set_title("1. ViT Rollout + Occlusion Check"); axes[1].set_title(f"2. ViT 7×7 Occlusion (Max −{md*100:.1f} pp)")
            for ax in axes: ax.set_xticks([]); ax.set_yticks([])
            fig.tight_layout()
    else:
        mdl = cell["mobilenet_p2"] if model_dd.value == "mobilenet" else cell["compact_cnn"]
        occ_arr = cell["occlusion"]["mobilenet_p2"] if model_dd.value == "mobilenet" else cell["occlusion"]["compact_cnn"]
        cls_data = mdl["cls"][cls]
        g_n = mdl["grid"]

        if st in (0, 2):
            fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.2))
            maps = cls_data["top16_A"][:8] if st == 0 else [w["b64"] for w in cls_data["top8_weighted"]]
            cmap = "viridis" if st == 0 else "RdBu_r"
            for i, (ax, ch_id, m_b64) in enumerate(zip(axes.ravel(), cls_data["top16_ids"][:8], maps)):
                ax.imshow(_dec_u8(m_b64, g_n), cmap=cmap, vmin=0, vmax=1)
                sign_lbl = "" if st == 0 else (" (+)" if cls_data["bars"][i]["alpha"] >= 0 else " (−)")
                ax.set_title(f"{'A' if st == 0 else 'α·A'} #{ch_id}{sign_lbl}", fontsize=9.5, fontweight="bold")
                ax.axis("off")
            fig.tight_layout()
        elif st == 1:
            bars = cls_data["bars"]
            fig, ax = plt.subplots(figsize=(10.5, 3.6))
            alphas = [b["alpha"] for b in bars]
            ax.bar(range(len(bars)), alphas, color=["#c0483a" if a >= 0 else "#2563eb" for a in alphas])
            ax.axhline(0, color="#64748b", linewidth=1)
            ax.set_xticks(range(len(bars))); ax.set_xticklabels([f"#{b['ch']}" for b in bars], fontsize=8.5)
            ax.set_ylabel("Channel weight α"); ax.set_title("Step 1: Top-16 Channel Weights α (GAP)", fontweight="bold")
            fig.tight_layout()
        elif st == 3:
            k_val = mdl["k_steps"][min(int(topk_sl.value), len(mdl["k_steps"]) - 1)]
            s_obj = cls_data["signed_k"][str(k_val)]
            fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8))
            axes[0].imshow(orig); axes[0].imshow(_dec_u8(s_obj["b64"], g_n, size=W), cmap="RdBu_r", alpha=0.55, vmin=0, vmax=1); axes[0].set_title(f"Before ReLU (Top {k_val})"); axes[0].axis("off")
            axes[1].imshow(orig); axes[1].imshow(_dec_relu_cam(s_obj, g_n), cmap="jet", alpha=0.55, vmin=0, vmax=1); axes[1].set_title(f"After ReLU (Top {k_val})"); axes[1].axis("off")
            fig.tight_layout()
        elif st == 4:
            fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8))
            if model_dd.value == "mobilenet":
                p1_s = cell["mobilenet_p1"]["signed_inf" if cls == "inf" else "signed_hlt"]
                p2_s = cls_data["signed_k"][str(mdl["total_ch"])]
                axes[0].imshow(orig); axes[0].imshow(_dec_relu_cam(p1_s, 7), cmap="jet", alpha=0.55, vmin=0, vmax=1); axes[0].set_title(f"Phase 1 (P={cell['mobilenet_p1']['prob_inf']*100:.1f}%)"); axes[0].axis("off")
                axes[1].imshow(orig); axes[1].imshow(_dec_relu_cam(p2_s, 7), cmap="jet", alpha=0.55, vmin=0, vmax=1); axes[1].set_title(f"Phase 2 (P={cell['mobilenet_p2']['prob_inf']*100:.1f}%)"); axes[1].axis("off")
            else:
                axes[0].imshow(orig); axes[0].imshow(_dec_relu_cam(cell["compact_cnn"]["cls"]["inf"]["signed_k"]["128"], 16), cmap="jet", alpha=0.55, vmin=0, vmax=1); axes[0].set_title(f"Target: Infected (P={cell['compact_cnn']['prob_inf']*100:.1f}%)"); axes[0].axis("off")
                axes[1].imshow(orig); axes[1].imshow(_dec_relu_cam(cell["compact_cnn"]["cls"]["hlt"]["signed_k"]["128"], 16), cmap="jet", alpha=0.55, vmin=0, vmax=1); axes[1].set_title(f"Target: Healthy (P={cell['compact_cnn']['prob_hlt']*100:.1f}%)"); axes[1].axis("off")
            fig.tight_layout()
        else:
            cam_hm = _dec_relu_cam(cls_data["signed_k"][str(mdl["total_ch"])], g_n)
            om, md = _occ_heatmap(mdl["prob_inf"], occ_arr)
            idx = int(occ_r.value) * 7 + int(occ_c.value)
            fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8))
            axes[0].imshow(orig); axes[0].imshow(cam_hm, cmap="jet", alpha=0.55, vmin=0, vmax=1)
            axes[1].imshow(orig); axes[1].imshow(om, cmap="jet", alpha=0.58, vmin=0, vmax=1)
            if occ_cb.value:
                _draw_box(axes[0]); _draw_box(axes[1])
                axes[0].set_xlabel(f"P(Inf): {mdl['prob_inf']*100:.1f}% → {occ_arr[idx]*100:.1f}% ({(occ_arr[idx]-mdl['prob_inf'])*100:+.1f} pp)")
            axes[0].set_title(f"1. Grad-CAM ({g_n}×{g_n}) + Occlusion Check"); axes[1].set_title(f"2. Full 7×7 Occlusion (Max −{md*100:.1f} pp)")
            for ax in axes: ax.set_xticks([]); ax.set_yticks([])
            fig.tight_layout()

    mo.vstack([mo.md(f"**Cell note:** {cell['note']}"), fig])
    return


if __name__ == "__main__":
    app.run()
