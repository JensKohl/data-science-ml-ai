#!/usr/bin/env python3
"""
Vorlesung 11 — Reale PyTorch-Messung fuer Case Study Teil B (Diffusion):
1. Echtes konditionales 2D-DDPM-Training (PyTorch: cuda -> mps -> cpu) auf
   einer 2-Klassen-Verteilung (Zwei Monde) inkl. 15 % Label-Dropout fuer
   Classifier-Free Guidance (CFG).
2. Speichert echte MSE-Trainingskurve, gelernte Rausch-/Score-Vektorfelder
   bei Epoche 1, 30, 150 und 600 sowie echte Reverse-Denoising-Trajektorien
   fuer Guidance-Scales w in {0.0, 1.0, 3.0, 6.0}.
3. Berechnet exakte Linear- vs. Cosine-Noise-Schedules (alpha_bar_t, SNR).

Ausgabe: assets/figures/src/vl11_diffusion_data.json
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
T_STEPS = 50
EPOCHS = 600
BATCH_SIZE = 256
N_SAMPLES_PER_CLASS = 1000
SNAPSHOT_EPOCHS = [1, 30, 150, 600]
CFG_SCALES = [0.0, 1.0, 3.0, 6.0]


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_two_moons(n_per_class: int, noise: float = 0.055, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t0 = rng.uniform(0.0, np.pi, n_per_class)
    x0 = np.stack([np.cos(t0) - 0.5, np.sin(t0) - 0.25], axis=1)

    t1 = rng.uniform(0.0, np.pi, n_per_class)
    x1 = np.stack([1.0 - np.cos(t1) - 0.5, 0.5 - np.sin(t1) - 0.25], axis=1)

    x = np.concatenate([x0, x1], axis=0)
    x += rng.normal(0.0, noise, size=x.shape)
    # Normalize roughly to [-1.4, 1.4]
    x = x / np.std(x, axis=0, keepdims=True) * 0.95
    y = np.concatenate([np.zeros(n_per_class, dtype=np.int64), np.ones(n_per_class, dtype=np.int64)])
    return x.astype(np.float32), y


def cosine_alpha_bar(t_norm: np.ndarray, s: float = 0.008) -> np.ndarray:
    f = np.cos(((t_norm + s) / (1.0 + s)) * (np.pi / 2.0)) ** 2
    f0 = np.cos((s / (1.0 + s)) * (np.pi / 2.0)) ** 2
    return np.clip(f / f0, 1e-4, 0.9999)


def build_ddpm_schedule(T: int) -> dict[str, np.ndarray]:
    ts = np.linspace(0.0, 1.0, T + 1)
    ab_all = cosine_alpha_bar(ts)
    betas = np.clip(1.0 - (ab_all[1:] / ab_all[:-1]), 1e-4, 0.999)
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)
    return {
        "betas": betas.astype(np.float32),
        "alphas": alphas.astype(np.float32),
        "alpha_bars": alpha_bars.astype(np.float32),
    }


def build_1000_schedules() -> dict[str, list[float]]:
    T = 1000
    t_idx = np.linspace(0, T - 1, 101, dtype=int)
    # Linear schedule (Ho et al. 2020: beta 1e-4 -> 0.02)
    betas_lin = np.linspace(1e-4, 0.02, T)
    ab_lin = np.cumprod(1.0 - betas_lin)
    snr_lin = ab_lin / np.maximum(1.0 - ab_lin, 1e-8)

    # Cosine schedule (Nichol & Dhariwal 2021)
    ab_cos = cosine_alpha_bar(np.linspace(0.0, 1.0, T))
    snr_cos = ab_cos / np.maximum(1.0 - ab_cos, 1e-8)

    return {
        "t": [int(v) for v in t_idx],
        "linear_alpha_bar": [round(float(ab_lin[i]), 5) for i in t_idx],
        "cosine_alpha_bar": [round(float(ab_cos[i]), 5) for i in t_idx],
        "linear_snr_db": [round(float(10.0 * np.log10(snr_lin[i])), 2) for i in t_idx],
        "cosine_snr_db": [round(float(10.0 * np.log10(snr_cos[i])), 2) for i in t_idx],
    }


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(1000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ConditionalDDPM2D(nn.Module):
    """Kompaktes konditionales Rausch-Schaetznetz mit Klasse 0, Klasse 1 und Null-Klasse 2 (fuer CFG)."""

    def __init__(self, hidden: int = 128, time_dim: int = 32, class_dim: int = 16):
        super().__init__()
        self.time_emb = SinusoidalTimeEmb(time_dim)
        self.class_emb = nn.Embedding(3, class_dim)  # 0=Mond oben, 1=Mond unten, 2=unconditional
        self.net = nn.Sequential(
            nn.Linear(2 + time_dim + class_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        te = self.time_emb(t)
        ce = self.class_emb(c)
        inp = torch.cat([x_t, te, ce], dim=-1)
        return self.net(inp)


@torch.no_grad()
def compute_vector_field(
    model: ConditionalDDPM2D,
    device: torch.device,
    t_step: int = 15,
    cls_id: int = 2,
    grid_n: int = 13,
) -> dict[str, list]:
    """Berechnet das gelernte -eps_theta(x, t) Denoising-Pfeilfeld auf einem 2D-Gitter."""
    xs = np.linspace(-2.2, 2.2, grid_n)
    ys = np.linspace(-2.2, 2.2, grid_n)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)
    x_t = torch.from_numpy(pts).to(device)
    t = torch.full((len(pts),), t_step, dtype=torch.long, device=device)
    c = torch.full((len(pts),), cls_id, dtype=torch.long, device=device)
    eps_hat = model(x_t, t, c).cpu().numpy()
    # Denoising direction points opposite to predicted noise: -eps_hat
    dx = -eps_hat[:, 0]
    dy = -eps_hat[:, 1]
    return {
        "x": [round(float(v), 3) for v in pts[:, 0]],
        "y": [round(float(v), 3) for v in pts[:, 1]],
        "dx": [round(float(v), 3) for v in dx],
        "dy": [round(float(v), 3) for v in dy],
    }


@torch.no_grad()
def sample_ddpm_trajectory(
    model: ConditionalDDPM2D,
    sched: dict[str, np.ndarray],
    device: torch.device,
    cls_id: int,
    guidance_w: float,
    n_points: int = 180,
    seed: int = 123,
) -> dict[str, list]:
    """Fuehrt echten Reverse-DDPM-Sampling-Loop mit Classifier-Free Guidance aus."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((n_points, 2), generator=gen).to(device)
    betas = torch.from_numpy(sched["betas"]).to(device)
    alphas = torch.from_numpy(sched["alphas"]).to(device)
    alpha_bars = torch.from_numpy(sched["alpha_bars"]).to(device)

    c_cond = torch.full((n_points,), cls_id, dtype=torch.long, device=device)
    c_uncond = torch.full((n_points,), 2, dtype=torch.long, device=device)

    # Record selected steps so browser JSON stays compact (~12 snapshots from t=50 down to t=0)
    record_steps = [50, 45, 40, 35, 30, 25, 20, 15, 10, 5, 2, 0]
    frames: dict[str, list[list[float]]] = {}
    frames["50"] = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in x.cpu().numpy()]

    for step in reversed(range(T_STEPS)):
        t_tensor = torch.full((n_points,), step, dtype=torch.long, device=device)
        eps_uncond = model(x, t_tensor, c_uncond)
        if guidance_w == 0.0 or cls_id == 2:
            eps_pred = eps_uncond
        else:
            eps_cond = model(x, t_tensor, c_cond)
            eps_pred = eps_uncond + guidance_w * (eps_cond - eps_uncond)

        alpha_t = alphas[step]
        alpha_bar_t = alpha_bars[step]
        beta_t = betas[step]

        coef = (1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)
        mean = (1.0 / torch.sqrt(alpha_t)) * (x - coef * eps_pred)

        if step > 0:
            z = torch.randn((n_points, 2), generator=gen).to(device)
            sigma = torch.sqrt(beta_t)
            x = mean + sigma * z
        else:
            x = mean

        if step in record_steps:
            frames[str(step)] = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in x.cpu().numpy()]

    return frames


def main() -> None:
    t0_wall = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = select_device()
    print(f"[VL11 Diffusion] Running on device: {device}")

    x_np, y_np = make_two_moons(N_SAMPLES_PER_CLASS, noise=0.055, seed=SEED)
    sched = build_ddpm_schedule(T_STEPS)

    x_all = torch.from_numpy(x_np).to(device)
    y_all = torch.from_numpy(y_np).to(device)
    alpha_bars_t = torch.from_numpy(sched["alpha_bars"]).to(device)

    model = ConditionalDDPM2D(hidden=128, time_dim=32, class_dim=16).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    loss_history: list[dict[str, float]] = []
    epoch_snapshots: dict[str, dict] = {}

    n_total = len(x_all)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_total, device=device)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_total, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            x0 = x_all[idx]
            c = y_all[idx].clone()
            # 15 % label dropout -> Classifier-Free Guidance (null class = 2)
            drop_mask = torch.rand(len(c), device=device) < 0.15
            c[drop_mask] = 2

            t = torch.randint(0, T_STEPS, (len(x0),), device=device)
            eps = torch.randn_like(x0)
            ab = alpha_bars_t[t].unsqueeze(1)
            x_t = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps

            eps_hat = model(x_t, t, c)
            loss = F.mse_loss(eps_hat, eps)

            opt.zero_grad()
            loss.backward()
            opt.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        if epoch in (1, 5, 10) or epoch % 15 == 0 or epoch == EPOCHS:
            loss_history.append({"epoch": epoch, "mse_loss": round(avg_loss, 4)})

        if epoch in SNAPSHOT_EPOCHS:
            model.eval()
            vf_all = compute_vector_field(model, device, t_step=14, cls_id=2, grid_n=13)
            vf_c0 = compute_vector_field(model, device, t_step=14, cls_id=0, grid_n=13)
            vf_c1 = compute_vector_field(model, device, t_step=14, cls_id=1, grid_n=13)
            # Sample quick unconditional preview at this epoch
            traj_preview = sample_ddpm_trajectory(model, sched, device, cls_id=2, guidance_w=0.0, n_points=180, seed=123)
            epoch_snapshots[str(epoch)] = {
                "mse_loss": round(avg_loss, 4),
                "vector_field_uncond": vf_all,
                "vector_field_class0": vf_c0,
                "vector_field_class1": vf_c1,
                "sample_final": traj_preview["0"],
            }
            print(f"  Epoch {epoch:3d}/{EPOCHS} | MSE Loss = {avg_loss:.4f}")

    # Generate full inference trajectories at final epoch for browser simulator & plots
    model.eval()
    inference_runs: dict[str, dict] = {}
    for cls_label, cls_id in [("uncond", 2), ("class0", 0), ("class1", 1)]:
        for w in CFG_SCALES:
            if cls_id == 2 and w != 0.0:
                continue
            key = f"{cls_label}_w{w:.1f}"
            inference_runs[key] = sample_ddpm_trajectory(
                model, sched, device, cls_id=cls_id, guidance_w=w, n_points=180, seed=123
            )

    # Also compute forward-process snapshots on a subset of true data points
    rng = np.random.default_rng(7)
    sub_idx = np.concatenate([rng.choice(N_SAMPLES_PER_CLASS, 120, replace=False),
                              N_SAMPLES_PER_CLASS + rng.choice(N_SAMPLES_PER_CLASS, 120, replace=False)])
    x_sub = x_np[sub_idx]
    y_sub = y_np[sub_idx]
    eps_fixed = rng.normal(0.0, 1.0, size=x_sub.shape).astype(np.float32)
    forward_frames: dict[str, list[list[float]]] = {}
    for t_step in [0, 5, 15, 25, 35, 49]:
        ab = float(sched["alpha_bars"][t_step]) if t_step > 0 else 1.0
        xt = np.sqrt(ab) * x_sub + np.sqrt(1.0 - ab) * eps_fixed
        forward_frames[str(t_step)] = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in xt]

    out = {
        "meta": {
            "device": str(device),
            "n_params": n_params,
            "epochs": EPOCHS,
            "t_steps": T_STEPS,
            "elapsed_sec": round(time.time() - t0_wall, 2),
            "dataset": "Zwei Monde (2.000 Trainingspunkte, 2 Klassen)",
            "snapshot_epochs": SNAPSHOT_EPOCHS,
            "cfg_scales": CFG_SCALES,
        },
        "loss_history": loss_history,
        "true_points": {
            "coords": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in x_sub],
            "labels": [int(v) for v in y_sub],
        },
        "forward_frames": forward_frames,
        "epoch_snapshots": epoch_snapshots,
        "inference_runs": inference_runs,
        "schedules_1000": build_1000_schedules(),
    }

    out_path = Path("assets/figures/src/vl11_diffusion_data.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[VL11 Diffusion] Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB) in {out['meta']['elapsed_sec']} s.")


if __name__ == "__main__":
    main()
