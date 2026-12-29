import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import math
    from pathlib import Path
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    return Path, json, math, mo, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Lecture 11: Interactive Diffusion Lab (Training, Inference & Noise Schedule)
        Explore all three phases from Case Study II directly in Python:
        1. **Training (Epochs 1 → 600):** MSE learning curve and learned denoising vector field of the PyTorch 2D DDPM.
        2. **Inference & CFG:** Reverse denoising ($t = 50 \\to 0$) with class steering.
        3. **Image Noise Schedule & CFG Scale:** Linear schedule (Ho et al., 2020) vs. Cosine schedule
           (Nichol & Dhariwal, 2021) across all timesteps $t \\in [0, 999]$ plus CFG range guidance ($w \\in [0, 15]$).
        """
    )
    return


@app.cell
def _(Path, json):
    diff_data = None
    for cand in [
        Path("assets/figures/src/vl11_diffusion_data.json"),
        Path("../../assets/figures/src/vl11_diffusion_data.json"),
        Path("../../../assets/figures/src/vl11_diffusion_data.json"),
    ]:
        if cand.exists():
            diff_data = json.loads(cand.read_text(encoding="utf-8"))
            break
    return (diff_data,)


@app.cell
def _(mo):
    ep_sel = mo.ui.dropdown(
        options={"Epoch 1 (Start)": "1", "Epoch 30": "30", "Epoch 150": "150", "Epoch 600 (done)": "600"},
        value="Epoch 600 (done)",
        label="Tab 1 · Training Epoch",
    )
    vf_sel = mo.ui.dropdown(
        options={
            "Unconditional": "vector_field_uncond",
            "Prompt A (upper moon)": "vector_field_class0",
            "Prompt B (lower moon)": "vector_field_class1",
        },
        value="Unconditional",
        label="Tab 1 · Vector Field",
    )
    cls_sel = mo.ui.dropdown(
        options={"Unconditional (both moons)": "uncond", "Prompt A (upper)": "class0", "Prompt B (lower)": "class1"},
        value="Prompt A (upper)",
        label="Tab 2 · Target Class",
    )
    w_2d = mo.ui.dropdown(
        options={"w = 0.0 (ignores prompt)": "0.0", "w = 1.0 (gentle)": "1.0", "w = 3.0 (optimal 2D)": "3.0", "w = 6.0 (very tight 2D)": "6.0"},
        value="w = 3.0 (optimal 2D)",
        label="Tab 2 · 2D DDPM Guidance w",
    )
    step_2d = mo.ui.slider(0, 11, step=1, value=11, label="Tab 2 · Reverse Step Index (0 = t=50 → 11 = t=0)")
    sched = mo.ui.dropdown(
        options={"Cosine (Nichol & Dhariwal 2021)": "cosine", "Linear (Ho et al. 2020)": "linear"},
        value="Cosine (Nichol & Dhariwal 2021)",
        label="Tab 3 · Noise Schedule",
    )
    t_step = mo.ui.slider(0, 999, step=1, value=500, label="Tab 3 · Noise Timestep t (0..999)")
    cfg_w = mo.ui.slider(0.0, 15.0, step=0.5, value=6.0, label="Tab 3 · Image Diffusion CFG Scale w (0..15)")
    mo.vstack([
        mo.hstack([ep_sel, vf_sel]),
        mo.hstack([cls_sel, w_2d, step_2d]),
        mo.hstack([sched, t_step, cfg_w]),
    ])
    return cfg_w, cls_sel, ep_sel, sched, step_2d, t_step, vf_sel, w_2d


@app.cell
def _(cfg_w, cls_sel, diff_data, ep_sel, math, mo, np, plt, sched, step_2d, t_step, vf_sel, w_2d):
    T = 1000
    t_idx = int(t_step.value)
    betas_lin = np.linspace(1e-4, 0.02, T)
    ab_lin_all = np.cumprod(1.0 - betas_lin)
    ts = np.linspace(0.0, 1.0, T + 1)
    f_cos = np.cos(((ts + 0.008) / 1.008) * (np.pi / 2.0)) ** 2
    ab_cos_all = np.clip(f_cos[1:] / f_cos[0], 1e-5, 0.9999)

    alpha_bars = ab_lin_all if sched.value == "linear" else ab_cos_all
    ab = float(alpha_bars[min(t_idx, T - 1)])
    sig_w = math.sqrt(ab)
    noise_w = math.sqrt(max(1.0 - ab, 0.0))
    snr_db = 10.0 * math.log10(max(ab, 1e-8) / max(1.0 - ab, 1e-8))

    wv = float(cfg_w.value)
    if wv == 0.0:
        cfg_note = "Prompt ignored (purely unconditional)"
    elif wv <= 3.5:
        cfg_note = "Gentle steering (optimal for 2D DDPM; still weak for images)"
    elif wv <= 8.0:
        cfg_note = "Practical standard for image diffusion (typically w ≈ 5–7)"
    elif wv <= 12.0:
        cfg_note = "Strong prompt adherence (declining visual diversity)"
    else:
        cfg_note = "Oversaturation & unnatural edges (w > 12)"

    record_steps = [50, 45, 40, 35, 30, 25, 20, 15, 10, 5, 2, 0]
    t2d = record_steps[int(step_2d.value)]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
    if diff_data is not None:
        tp = np.array(diff_data["true_points"]["coords"])
        tl = np.array(diff_data["true_points"]["labels"])
        snap = diff_data["epoch_snapshots"][ep_sel.value]
        vf = snap[vf_sel.value]
        ax = axes[0]
        ax.scatter(tp[tl == 0, 0], tp[tl == 0, 1], s=8, color="#0f5c6e", alpha=0.25)
        ax.scatter(tp[tl == 1, 0], tp[tl == 1, 1], s=8, color="#b8732a", alpha=0.25)
        ax.quiver(vf["x"], vf["y"], vf["dx"], vf["dy"], color="#1a7a6d", scale=14, width=0.006)
        ax.set_xlim(-2.2, 2.2)
        ax.set_ylim(-2.2, 2.2)
        ax.set_title(f"1 · Training Epoch {ep_sel.value} (MSE {snap['mse_loss']:.3f})")

        ax2 = axes[1]
        run_key = "uncond_w0.0" if cls_sel.value == "uncond" else f"{cls_sel.value}_w{w_2d.value}"
        pts = np.array(diff_data["inference_runs"][run_key][str(t2d)])
        ax2.scatter(tp[tl == 0, 0], tp[tl == 0, 1], s=8, color="#0f5c6e", alpha=0.14)
        ax2.scatter(tp[tl == 1, 0], tp[tl == 1, 1], s=8, color="#b8732a", alpha=0.14)
        col = "#0f5c6e" if cls_sel.value == "class0" else "#b8732a" if cls_sel.value == "class1" else "#1a7a6d"
        ax2.scatter(pts[:, 0], pts[:, 1], s=14, color=col, alpha=0.88)
        ax2.set_xlim(-2.3, 2.3)
        ax2.set_ylim(-2.3, 2.3)
        ax2.set_title(f"2 · 2D Inference t = {t2d} ({run_key})")
    else:
        axes[0].text(0.5, 0.5, "vl11_diffusion_data.json not found", ha="center", va="center")
        axes[1].text(0.5, 0.5, "vl11_diffusion_data.json not found", ha="center", va="center")

    ax3 = axes[2]
    ax3.plot(np.arange(T), ab_lin_all, color="#b8732a", lw=2.0, label="Linear")
    ax3.plot(np.arange(T), ab_cos_all, color="#1a7a6d", lw=2.2, label="Cosine")
    ax3.axvline(t_idx, color="#0f5c6e", ls="--", lw=1.4)
    ax3.scatter([t_idx], [ab], color="#0f5c6e", s=45, zorder=5)
    ax3.set_xlabel("Timestep t (0..999)")
    ax3.set_ylabel("Signal retention ᾱ_t")
    ax3.set_title(f"3 · Noise Schedule at t = {t_idx}")
    ax3.legend(loc="upper right", fontsize=8.5)
    ax3.grid(alpha=0.3)
    fig.tight_layout()

    summary = mo.md(
        f"### Metrics · Noise Schedule & Image CFG\n\n"
        f"| Metric | Value |\n|---|---:|\n"
        f"| **Schedule** | `{sched.value}` at t = {t_idx} |\n"
        f"| **Signal retention $\\bar{{\\alpha}}_t$** | {ab:.4f} (image weight $\\sqrt{{\\bar{{\\alpha}}_t}} = {sig_w:.3f}$) |\n"
        f"| **Noise weight $\\sqrt{{1-\\bar{{\\alpha}}_t}}$** | {noise_w:.3f} |\n"
        f"| **Signal-to-Noise Ratio (SNR)** | {snr_db:+.1f} dB |\n"
        f"| **Image Diffusion CFG Weight $w$** | {wv:.1f} ({cfg_note}) |"
    )
    mo.vstack([fig, summary])
    return


if __name__ == "__main__":
    app.run()
