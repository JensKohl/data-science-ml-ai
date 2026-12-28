#!/usr/bin/env python3
"""
Echtes Neural Style Transfer nach Gatys, Ecker & Bethge (CVPR 2016) in PyTorch:
  - Inhalt: Lindauer Hafen mit Bayerischem Löwen, MS Schwaben & Leuchtturm (Julian Herzog, Wikimedia Commons, CC BY 4.0)
  - Stil:   Vincent van Gogh, Sternennacht ueber der Rhone (1888, Public Domain)
  - Netz:   Eingefrorenes VGG19 (features, genau wie im Original-Paper!)

Speichert das stilisierte Ergebnis nach assets/figures/src/wikimedia_cache/lindau_stylized.jpg.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "assets" / "figures" / "src" / "wikimedia_cache"


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_img(path: Path, size: tuple[int, int], device: torch.device) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    # Center-crop to match target aspect ratio cleanly (4:3 landscape for Lindau + Van Gogh)
    tw, th = size
    target_ratio = tw / th
    w, h = im.size
    cur_ratio = w / h
    if cur_ratio > target_ratio:
        nw = int(h * target_ratio)
        left = (w - nw) // 2
        im = im.crop((left, 0, left + nw, h))
    else:
        nh = int(w / target_ratio)
        top = int((h - nh) * 0.35)  # keep lighthouse + lion + reflections nicely framed
        im = im.crop((0, top, w, top + nh))
    im = im.resize((tw, th), Image.Resampling.LANCZOS)
    # Save cropped originals so 3-panel plot uses identical framing!
    im.save(CACHE / f"{path.stem}_cropped.jpg", quality=92)
    t = T.ToTensor()(im).unsqueeze(0).to(device)
    return t


def gram_matrix(feat: torch.Tensor) -> torch.Tensor:
    b, c, h, w = feat.size()
    f = feat.view(c, h * w)
    g = torch.mm(f, f.t())
    return g / (c * h * w)


def main() -> None:
    t0 = time.time()
    device = select_device()
    print(f"[StyleTransfer] Running Gatys (2016) VGG19 on {device} ...")

    size = (390, 260)  # Exact 3:2 keeps Lion, MS Schwaben, Lighthouse & Lake Constance completely framed!
    content = load_img(CACHE / "lindau.jpg", size, device)
    style = load_img(CACHE / "vangogh.jpg", size, device)

    vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features[:22].to(device).eval()
    for p in vgg.parameters():
        p.requires_grad_(False)
    # Replace MaxPool with AvgPool as recommended in Gatys et al. (2016) for smoother brushstrokes
    for i, layer in enumerate(vgg):
        if isinstance(layer, nn.MaxPool2d):
            vgg[i] = nn.AvgPool2d(kernel_size=2, stride=2)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    style_layers = {0, 5, 10, 19}
    content_layer = 21

    def get_feats(x: torch.Tensor):
        xn = (x - mean) / std
        s_feats = {}
        c_feat = None
        h = xn
        for idx, layer in enumerate(vgg):
            h = layer(h)
            if idx in style_layers:
                s_feats[idx] = h
            if idx == content_layer:
                c_feat = h
        return c_feat, s_feats

    with torch.no_grad():
        c_target, _ = get_feats(content)
        _, s_targets = get_feats(style)
        s_grams = {k: gram_matrix(v) for k, v in s_targets.items()}

    # Initialize from content image so lighthouse & Bavarian lion stay crisp
    canvas = content.clone().requires_grad_(True)
    opt = torch.optim.Adam([canvas], lr=0.03)

    style_weight = 2.5e5
    content_weight = 1.0
    tv_weight = 2e-5

    steps = 180
    for step in range(1, steps + 1):
        opt.zero_grad()
        c_now, s_now = get_feats(canvas.clamp(0.0, 1.0))
        c_loss = F.mse_loss(c_now, c_target)
        s_loss = sum(F.mse_loss(gram_matrix(s_now[k]), s_grams[k]) for k in style_layers)
        # Light total variation loss for clean painterly strokes
        tv_loss = torch.mean(torch.abs(canvas[:, :, :, :-1] - canvas[:, :, :, 1:])) + torch.mean(
            torch.abs(canvas[:, :, :-1, :] - canvas[:, :, 1:, :])
        )
        loss = content_weight * c_loss + style_weight * s_loss + tv_weight * tv_loss
        loss.backward()
        opt.step()
        with torch.no_grad():
            canvas.clamp_(0.0, 1.0)
        if step in (1, 60, 120, steps):
            print(f"  Step {step:3d}/{steps} | content={c_loss.item():.3f} | style*w={(style_weight*s_loss).item():.3f}")

    out_im = T.ToPILImage()(canvas.squeeze(0).detach().cpu().clamp(0.0, 1.0))
    out_path = CACHE / "lindau_stylized.jpg"
    out_im.save(out_path, quality=92)
    print(f"[StyleTransfer] Saved {out_path} in {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
