#!/usr/bin/env python3
"""
Erzeugt den interaktiven 3-Tab-Browser-Simulator fuer Diffusion (DE und EN via --lang,
100 % offline, keine externen CDN-Abhaengigkeiten):
  - Tab 1: Training sichtbar machen (Epochen-Slider 1 -> 30 -> 150 -> 600 + MSE-Kurve + Pfeilfeld)
  - Tab 2: Inferenz & Classifier-Free Guidance (Zeitschritt t = 50 -> 0, Klasse, Guidance Scale w)
  - Tab 3: Bild-Noise-Schedule & 48x Latent-Raum (echtes Foto unter Linear vs. Cosine Schedule)

Ausgabe (DE / EN):
  - web/public/marimo/{,en/}11_diffusion_training_{und_inferenz,and_inference}/index.html
  - slides/public/marimo/{,en/}11_diffusion_training_{und_inferenz,and_inference}/index.html
  - notebooks/{,en/}marimo/11_diffusion_training_{und_inferenz,and_inference}.py
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "assets" / "figures" / "src" / "vl11_diffusion_data.json"
CORDOBA_SRC = ROOT / "assets" / "figures" / "11-blueprint-puente-romano-cordoba.jpg"


def make_clean_photo_b64() -> str:
    """Erstellt eine hochaufloesende 640x360-RGB-Kopie (Ausschnitt der Puente Romano) als Base64-JPEG."""
    im = Image.open(CORDOBA_SRC).convert("RGB")
    w, h = im.size
    crop = im.crop((int(w * 0.05), int(h * 0.16), int(w * 0.95), int(h * 0.92)))
    crop = crop.resize((640, 360), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_html(data: dict, photo_b64: str, lang: str) -> str:
    en = lang == "en"
    data_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    n_params = f"{data['meta']['n_params']:,}" if en else f"{data['meta']['n_params']:,}".replace(",", ".")
    epochs = data["meta"]["epochs"]
    t_steps = data["meta"]["t_steps"]
    dec_js = 's' if en else 's.replace(".", ",")'

    if en:
        t = {
            "html_lang": "en",
            "title": "Interactive Diffusion Lab: Training, Inference &amp; Noise Schedule",
            "h1": "Interactive Diffusion Lab (PyTorch 2D DDPM &amp; Image Noise Schedule)",
            "meta": f"Real trained weights ({n_params} parameters · {epochs} epochs · T={t_steps} steps)",
            "tab1": "1 · Training (Epochs &amp; Vector Field)",
            "tab2": "2 · Inference (Denoising &amp; CFG)",
            "tab3": "3 · Image Noise &amp; 48× Latent Space",
            "train_ep_lbl": "Training Epoch",
            "ep_init": "Epoch 600",
            "ep1": "Epoch 1 (Start)",
            "ep30": "Epoch 30",
            "ep150": "Epoch 150",
            "ep600": "Epoch 600 (done)",
            "vf_lbl": "Vector Field Mode (−ε̂ = direction toward clean data)",
            "vf_uncond": "Unconditional",
            "vf_c0": "Class A (upper moon)",
            "vf_c1": "Class B (lower moon)",
            "kpi_ep": "Epoch",
            "kpi_loss_val": "0.322",
            "kpi_loss": "MSE Loss",
            "kpi_cfg_val": "15%",
            "kpi_cfg": "CFG Dropout",
            "train_note": (
                "<strong>What you are seeing:</strong> At <strong>Epoch 1</strong>, the learned arrows still point randomly in all directions. "
                "Only after hundreds of gradient-descent steps minimizing the simple noise-prediction error ‖ε − ε̂‖² do the arrows align cleanly onto both half-moons."
            ),
            "rev_lbl": "Reverse Timestep t (50 = pure noise → 0 = target shape)",
            "play_btn": "▶ Play Denoising (t = 50 → 0)",
            "cls_lbl": "Select Prompt / Class",
            "cls_uncond": "Unconditional (both moons)",
            "cls_c0": "Prompt: Class A (upper)",
            "cls_c1": "Prompt: Class B (lower)",
            "w_lbl": "Classifier-Free Guidance Scale w",
            "w_init": "w = 3.0",
            "w0": "w = 0.0 (ignores prompt)",
            "w1": "w = 1.0 (gentle)",
            "w3": "w = 3.0 (clear)",
            "w6": "w = 6.0 (very strong)",
            "kpi_step_lbl": "Noise Step t",
            "kpi_w_val": "3.0",
            "kpi_w_lbl": "Guidance w",
            "kpi_pts_lbl": "Start Particles",
            "infer_note": (
                "<strong>What you are seeing:</strong> All 180 points start at <code>t = 50</code> as an identical cloud of random noise. "
                "Using <strong>Guidance Scale w</strong>, you control how strongly the prompt pulls points toward Class A or B. "
                "Note on scale: in this compact <strong>2D DDPM</strong>, the sweet spot is <code>w = 1.0–3.0</code> (at <code>w = 6.0</code> points already squeeze together tightly); "
                "in high-resolution <strong>image models</strong> (Stable Diffusion / SDXL), standard values are typically <code>w = 5–7</code>, with oversaturation starting above <code>w &gt; 12</code>."
            ),
            "kpi_abar_val": "1.000",
            "kpi_abar_lbl": "Signal Retention ᾱ_t",
            "kpi_snr_val": "+30.0 dB",
            "kpi_snr_lbl": "Signal/Noise (SNR)",
            "kpi_lat_lbl": "Latent Compression",
            "fwd_lbl": "Forward Noise Step t (0 = original → 999 = pure noise)",
            "sched_lbl": "Compare Noise Schedules",
            "lat_lbl": "Resolution Comparison (VAE Compression)",
            "lat_pix": "Pixel space (512×512×3 = 786,432)",
            "lat_grid": "Latent grid (64×64×4 = 16,384 · 48× smaller)",
            "img_note": (
                "<strong>Why Latent Diffusion?</strong> Under the linear schedule, the subject is already nearly gone by <code>t = 500</code>, "
                "whereas the cosine schedule preserves structure much longer. Thanks to the VAE's <strong>48× compression</strong>, "
                "the diffusion network operates on a compact 64×64 grid instead of 786,432 raw pixels."
            ),
            "js_train_title": "Learned Noise Vector Field (−ε̂) & Sample · Epoch ",
            "js_ep_prefix": "Epoch ",
            "js_loss_title": "Training Curve: MSE Loss ||ε − ε̂||²",
            "js_ep1": "Epoch 1",
            "js_ep600": "Epoch 600",
            "js_infer_title": "Reverse Denoising · Timestep t = ",
            "js_lat_overlay": "8× downsampled latent grid (80×45 · 48× fewer values)",
            "js_sched_title": "Signal retention ᾱ_t: Linear (Amber) vs. Cosine (Teal)",
        }
    else:
        t = {
            "html_lang": "de",
            "title": "Interaktiver Diffusions-Simulator: Training, Inferenz &amp; Noise-Schedule",
            "h1": "Interaktives Diffusions-Labor (PyTorch-2D-DDPM &amp; Bild-Noise-Schedule)",
            "meta": f"Echte trainierte Gewichte ({n_params} Parameter · {epochs} Epochen · T={t_steps} Schritte)",
            "tab1": "1 · Training (Epochen &amp; Pfeilfeld)",
            "tab2": "2 · Inferenz (Entrauschen &amp; CFG)",
            "tab3": "3 · Bild-Rauschen &amp; 48× Latent-Raum",
            "train_ep_lbl": "Trainings-Epoche",
            "ep_init": "Epoche 600",
            "ep1": "Epoche 1 (Start)",
            "ep30": "Epoche 30",
            "ep150": "Epoche 150",
            "ep600": "Epoche 600 (fertig)",
            "vf_lbl": "Pfeilfeld-Modus (−ε̂ = Richtung zum sauberen Bild)",
            "vf_uncond": "Ohne Bedingung",
            "vf_c0": "Klasse A (oberer Mond)",
            "vf_c1": "Klasse B (unterer Mond)",
            "kpi_ep": "Epoche",
            "kpi_loss_val": "0,322",
            "kpi_loss": "MSE-Verlust",
            "kpi_cfg_val": "15 %",
            "kpi_cfg": "CFG-Dropout",
            "train_note": (
                "<strong>Was Sie hier sehen:</strong> Bei <strong>Epoche 1</strong> zeigen die gelernten Pfeile noch planlos ins Leere. "
                "Erst durch Hunderte Gradient-Descent-Schritte auf dem simplen Rausch-Schätz-Fehler ‖ε − ε̂‖² richten sich die Pfeile präzise auf die beiden Halbmonde aus."
            ),
            "rev_lbl": "Reverse-Zeitschritt t (50 = reines Rauschen → 0 = Zielform)",
            "play_btn": "▶ Entrauschen abspielen (t = 50 → 0)",
            "cls_lbl": "Prompt / Klasse wählen",
            "cls_uncond": "Unbedingt (beide Monde)",
            "cls_c0": "Prompt: Klasse A (oben)",
            "cls_c1": "Prompt: Klasse B (unten)",
            "w_lbl": "Classifier-Free Guidance Scale w",
            "w_init": "w = 3,0",
            "w0": "w = 0,0 (ignoriert Prompt)",
            "w1": "w = 1,0 (sanft)",
            "w3": "w = 3,0 (klar)",
            "w6": "w = 6,0 (sehr stark)",
            "kpi_step_lbl": "Rausch-Schritt t",
            "kpi_w_val": "3,0",
            "kpi_w_lbl": "Guidance w",
            "kpi_pts_lbl": "Start-Partikel",
            "infer_note": (
                "<strong>Was Sie hier sehen:</strong> Alle 180 Punkte starten bei <code>t = 50</code> als identischer Zufalls-Nebel. "
                "Über <strong>Guidance Scale w</strong> steuern Sie, wie stark der Text-Prompt das Rauschen in Richtung Klasse A oder B zieht. "
                "Hinweis zur Skala: Auf diesem kleinen <strong>2D-DDPM</strong> liegt das Optimum bei <code>w = 1,0–3,0</code> (bei <code>w = 6,0</code> werden die Punkte bereits eng zusammengedrückt); "
                "bei hochauflösenden <strong>Bildmodellen</strong> (Stable Diffusion / SDXL) liegt der Praxisstandard typischerweise bei <code>w = 5–7</code>, und erst ab <code>w &gt; 12</code> tritt Übersättigung auf."
            ),
            "kpi_abar_val": "1,000",
            "kpi_abar_lbl": "Signalanteil ᾱ_t",
            "kpi_snr_val": "+30,0 dB",
            "kpi_snr_lbl": "Signal/Rausch (SNR)",
            "kpi_lat_lbl": "Latent-Kompression",
            "fwd_lbl": "Forward-Rausch-Schritt t (0 = Original → 999 = reines Rauschen)",
            "sched_lbl": "Noise-Schedule vergleichen",
            "lat_lbl": "Auflösungs-Vergleich (VAE-Kompression)",
            "lat_pix": "Pixelraum (512×512×3 = 786.432)",
            "lat_grid": "Latent-Raster (64×64×4 = 16.384 · 48× kleiner)",
            "img_note": (
                "<strong>Warum Latent Diffusion?</strong> Beim linearen Schedule ist das Motiv schon bei <code>t = 500</code> kaum noch erkennbar, "
                "während der Cosine-Schedule Struktur länger erhält. Durch die <strong>48×-Kompression</strong> des VAE rechnet das Diffusionsnetz "
                "auf einem kompakten 64×64-Gitter statt auf 786.432 Einzelpixeln."
            ),
            "js_train_title": "Gelerntes Rausch-Vektorfeld (−ε̂) & Stichprobe · Epoche ",
            "js_ep_prefix": "Epoche ",
            "js_loss_title": "Trainingsverlauf: MSE-Verlust ||ε − ε̂||²",
            "js_ep1": "Epoche 1",
            "js_ep600": "Epoche 600",
            "js_infer_title": "Reverse Denoising · Zeitschritt t = ",
            "js_lat_overlay": "8× verkleinertes Latent-Raster (80×45 · 48× weniger Werte)",
            "js_sched_title": "Signalanteil ᾱ_t: Linear (Amber) vs. Cosine (Teal)",
        }

    return f"""<!DOCTYPE html>
<html lang="{t['html_lang']}">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{t['title']}</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569;
    --petrol: #0f5c6e; --teal: #1a7a6d; --amber: #b8732a; --red: #b91c1c;
    --border: #cbd5e1;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 14px 16px; background: var(--bg); color: var(--ink);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13.5px; line-height: 1.45;
  }}
  .wrap {{ max-width: 980px; margin: 0 auto; }}
  .head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 10px; }}
  .head h1 {{ font-size: 17px; margin: 0; color: var(--petrol); }}
  .head .meta {{ font-size: 11.5px; color: var(--muted); }}
  .tabs {{ display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 12px; }}
  .tab-btn {{
    padding: 7px 13px; border: 1.5px solid var(--border); border-radius: 8px;
    background: var(--card); color: var(--ink); font-weight: 600; font-size: 12.5px;
    cursor: pointer; transition: all .15s;
  }}
  .tab-btn.active {{ background: var(--petrol); color: #fff; border-color: var(--petrol); }}
  .panel {{ display: none; background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }}
  .panel.active {{ display: block; }}
  .grid2 {{ display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 14px; align-items: start; }}
  @media (max-width: 740px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .ctrl {{ background: #f1f5f9; border-radius: 10px; padding: 11px 13px; margin-bottom: 10px; }}
  .ctrl label {{ display: flex; justify-content: space-between; font-weight: 600; font-size: 12.5px; margin-bottom: 4px; }}
  .ctrl input[type=range] {{ width: 100%; accent-color: var(--petrol); }}
  .btn-row {{ display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }}
  .chip {{
    padding: 5px 10px; border: 1px solid var(--border); border-radius: 6px;
    background: #fff; font-size: 12px; font-weight: 600; cursor: pointer;
  }}
  .chip.active {{ background: var(--teal); color: #fff; border-color: var(--teal); }}
  .chip.play {{ background: var(--amber); color: #fff; border-color: var(--amber); }}
  canvas {{ width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 10px; background: #fff; display: block; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 8px; }}
  .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px; text-align: center; }}
  .kpi .v {{ font-size: 15px; font-weight: 700; color: var(--petrol); }}
  .kpi .l {{ font-size: 10.5px; color: var(--muted); }}
  .note {{ margin-top: 10px; padding: 9px 11px; border-left: 3.5px solid var(--teal); background: #e7f5f2; border-radius: 6px; font-size: 12px; }}
  body.slide-embed {{
    padding: 6px 8px; font-size: 11.5px; line-height: 1.28; overflow: hidden;
  }}
  body.slide-embed .wrap {{ max-width: 100%; }}
  body.slide-embed .head {{ display: none; }}
  body.slide-embed .tabs {{ margin-bottom: 5px; gap: 5px; }}
  body.slide-embed .tab-btn {{ padding: 4px 10px; font-size: 11.2px; border-radius: 6px; }}
  body.slide-embed .panel {{ padding: 7px 9px; border-radius: 9px; }}
  body.slide-embed .grid2 {{ grid-template-columns: 1.02fr 0.98fr; gap: 9px; }}
  body.slide-embed .ctrl {{ padding: 6px 8px; margin-bottom: 5px; border-radius: 8px; }}
  body.slide-embed .ctrl label {{ font-size: 11px; margin-bottom: 2px; margin-top: 5px !important; gap: 6px; }}
  body.slide-embed .ctrl label span:last-child {{ white-space: nowrap; flex-shrink: 0; }}
  body.slide-embed .ctrl label:first-child {{ margin-top: 0 !important; }}
  body.slide-embed .ctrl input[type=range] {{ margin: 1px 0; }}
  body.slide-embed .btn-row {{ gap: 4px; margin-top: 3px; }}
  body.slide-embed .chip {{ padding: 2.5px 6.5px; font-size: 10.4px; border-radius: 5px; }}
  body.slide-embed .kpi-row {{ gap: 5px; margin-top: 5px; }}
  body.slide-embed .kpi {{ padding: 3.5px 5px; }}
  body.slide-embed .kpi .v {{ font-size: 12.5px; }}
  body.slide-embed .kpi .l {{ font-size: 9.6px; }}
  body.slide-embed .note {{ margin-top: 5px; padding: 4.5px 7px; font-size: 10.1px; line-height: 1.24; }}
  body.slide-embed #cv-train, body.slide-embed #cv-infer {{ max-height: 356px; width: auto; max-width: 100%; margin: 0 auto; }}
  body.slide-embed #cv-loss {{ max-height: 132px; width: auto; max-width: 100%; margin: 0 auto; }}
  body.slide-embed #tab-img.panel.active {{
    display: grid; grid-template-columns: 1.02fr 0.98fr; gap: 9px; align-items: start;
  }}
  body.slide-embed #tab-img > div:first-child {{ max-width: none !important; margin: 0 !important; }}
  body.slide-embed #tab-img .grid2 {{
    grid-template-columns: 1fr !important; max-width: none !important; margin: 0 !important; gap: 5px;
  }}
  body.slide-embed #cv-img {{ max-height: 274px; width: auto !important; max-width: 100%; margin: 0 auto; }}
  body.slide-embed #cv-sched {{ max-height: 108px; width: auto; max-width: 100%; margin: 0 auto; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="head">
    <h1>{t['h1']}</h1>
    <div class="meta">{t['meta']}</div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" data-tab="train">{t['tab1']}</button>
    <button class="tab-btn" data-tab="infer">{t['tab2']}</button>
    <button class="tab-btn" data-tab="img">{t['tab3']}</button>
  </div>

  <!-- TAB 1: TRAINING -->
  <div id="tab-train" class="panel active">
    <div class="grid2">
      <div>
        <canvas id="cv-train" width="460" height="360"></canvas>
      </div>
      <div>
        <div class="ctrl">
          <label><span>{t['train_ep_lbl']}</span><span id="lbl-epoch">{t['ep_init']}</span></label>
          <div class="btn-row" id="epoch-btns">
            <button class="chip" data-ep="1">{t['ep1']}</button>
            <button class="chip" data-ep="30">{t['ep30']}</button>
            <button class="chip" data-ep="150">{t['ep150']}</button>
            <button class="chip active" data-ep="600">{t['ep600']}</button>
          </div>
          <label style="margin-top:10px;"><span>{t['vf_lbl']}</span></label>
          <div class="btn-row" id="vf-btns">
            <button class="chip active" data-vf="vector_field_uncond">{t['vf_uncond']}</button>
            <button class="chip" data-vf="vector_field_class0">{t['vf_c0']}</button>
            <button class="chip" data-vf="vector_field_class1">{t['vf_c1']}</button>
          </div>
        </div>
        <canvas id="cv-loss" width="340" height="170"></canvas>
        <div class="kpi-row">
          <div class="kpi"><div class="v" id="kpi-ep">600</div><div class="l">{t['kpi_ep']}</div></div>
          <div class="kpi"><div class="v" id="kpi-loss">{t['kpi_loss_val']}</div><div class="l">{t['kpi_loss']}</div></div>
          <div class="kpi"><div class="v">{t['kpi_cfg_val']}</div><div class="l">{t['kpi_cfg']}</div></div>
        </div>
        <div class="note">
          {t['train_note']}
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2: INFERENCE -->
  <div id="tab-infer" class="panel">
    <div class="grid2">
      <div>
        <canvas id="cv-infer" width="460" height="360"></canvas>
      </div>
      <div>
        <div class="ctrl">
          <label><span>{t['rev_lbl']}</span><span id="lbl-t">t = 0</span></label>
          <input id="sl-t" type="range" min="0" max="11" step="1" value="11" />
          <div class="btn-row">
            <button class="chip play" id="btn-play">{t['play_btn']}</button>
          </div>
          <label style="margin-top:10px;"><span>{t['cls_lbl']}</span></label>
          <div class="btn-row" id="cls-btns">
            <button class="chip" data-cls="uncond">{t['cls_uncond']}</button>
            <button class="chip active" data-cls="class0">{t['cls_c0']}</button>
            <button class="chip" data-cls="class1">{t['cls_c1']}</button>
          </div>
          <label style="margin-top:10px;"><span>{t['w_lbl']}</span><span id="lbl-w">{t['w_init']}</span></label>
          <div class="btn-row" id="w-btns">
            <button class="chip" data-w="0.0">{t['w0']}</button>
            <button class="chip" data-w="1.0">{t['w1']}</button>
            <button class="chip active" data-w="3.0">{t['w3']}</button>
            <button class="chip" data-w="6.0">{t['w6']}</button>
          </div>
        </div>
        <div class="kpi-row">
          <div class="kpi"><div class="v" id="kpi-step">0 / 50</div><div class="l">{t['kpi_step_lbl']}</div></div>
          <div class="kpi"><div class="v" id="kpi-w">{t['kpi_w_val']}</div><div class="l">{t['kpi_w_lbl']}</div></div>
          <div class="kpi"><div class="v">180</div><div class="l">{t['kpi_pts_lbl']}</div></div>
        </div>
        <div class="note">
          {t['infer_note']}
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 3: IMAGE NOISE & LATENT SPACE -->
  <div id="tab-img" class="panel">
    <div style="max-width:840px;margin:0 auto 10px;">
      <canvas id="cv-img" width="840" height="472" style="max-width:840px;width:100%;height:auto;margin:0 auto;"></canvas>
      <div class="kpi-row">
        <div class="kpi"><div class="v" id="kpi-abar">{t['kpi_abar_val']}</div><div class="l">{t['kpi_abar_lbl']}</div></div>
        <div class="kpi"><div class="v" id="kpi-snr">{t['kpi_snr_val']}</div><div class="l">{t['kpi_snr_lbl']}</div></div>
        <div class="kpi"><div class="v">48×</div><div class="l">{t['kpi_lat_lbl']}</div></div>
      </div>
    </div>
    <div class="grid2" style="grid-template-columns:1fr 1fr;max-width:840px;margin:0 auto;">
      <div>
        <div class="ctrl" style="margin-bottom:0;">
          <label><span>{t['fwd_lbl']}</span><span id="lbl-img-t">t = 0</span></label>
          <input id="sl-img-t" type="range" min="0" max="100" step="1" value="0" />
          <label style="margin-top:8px;"><span>{t['sched_lbl']}</span></label>
          <div class="btn-row" id="sched-btns">
            <button class="chip" data-sc="linear">Linear (Ho et al. 2020)</button>
            <button class="chip active" data-sc="cosine">Cosine (Nichol &amp; Dhariwal 2021)</button>
          </div>
          <label style="margin-top:8px;"><span>{t['lat_lbl']}</span></label>
          <div class="btn-row" id="lat-btns">
            <button class="chip active" data-lat="pixel">{t['lat_pix']}</button>
            <button class="chip" data-lat="latent">{t['lat_grid']}</button>
          </div>
        </div>
      </div>
      <div>
        <canvas id="cv-sched" width="420" height="170"></canvas>
        <div class="note" style="margin-top:8px;">
          {t['img_note']}
        </div>
      </div>
    </div>
  </div>
</div>

<script>
if (location.search.includes("embed=slide")) document.body.classList.add("slide-embed");
const DATA = {data_json};
const PHOTO_SRC = "{photo_b64}";
const RECORD_STEPS = [50, 45, 40, 35, 30, 25, 20, 15, 10, 5, 2, 0];
function fmtDec(s) {{ return {dec_js}; }}

document.querySelectorAll(".tab-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "train") drawTrain();
    if (btn.dataset.tab === "infer") drawInfer();
    if (btn.dataset.tab === "img") drawImageNoise();
  }});
}});

function mapX(v, w) {{ return ((v + 2.4) / 4.8) * (w - 40) + 20; }}
function mapY(v, h) {{ return h - (((v + 2.4) / 4.8) * (h - 40) + 20); }}

// --- TAB 1: TRAINING ---
let curEpoch = "600";
let curVF = "vector_field_uncond";

document.querySelectorAll("#epoch-btns .chip").forEach(b => {{
  b.addEventListener("click", () => {{
    document.querySelectorAll("#epoch-btns .chip").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    curEpoch = b.dataset.ep;
    drawTrain();
  }});
}});
document.querySelectorAll("#vf-btns .chip").forEach(b => {{
  b.addEventListener("click", () => {{
    document.querySelectorAll("#vf-btns .chip").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    curVF = b.dataset.vf;
    drawTrain();
  }});
}});

function drawArrow(ctx, x1, y1, x2, y2, color) {{
  const dx = x2 - x1, dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 1.5) return;
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 1.3;
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  const ang = Math.atan2(dy, dx);
  const hs = 4.5;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - hs * Math.cos(ang - 0.45), y2 - hs * Math.sin(ang - 0.45));
  ctx.lineTo(x2 - hs * Math.cos(ang + 0.45), y2 - hs * Math.sin(ang + 0.45));
  ctx.closePath(); ctx.fill();
}}

function drawTrain() {{
  const cv = document.getElementById("cv-train");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#fbfdff"; ctx.fillRect(0, 0, W, H);

  ctx.strokeStyle = "#eef2f6"; ctx.lineWidth = 1;
  for (let g = -2; g <= 2; g++) {{
    ctx.beginPath(); ctx.moveTo(mapX(g, W), 15); ctx.lineTo(mapX(g, W), H - 15); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(15, mapY(g, H)); ctx.lineTo(W - 15, mapY(g, H)); ctx.stroke();
  }}

  const tp = DATA.true_points;
  for (let i = 0; i < tp.coords.length; i++) {{
    const [x, y] = tp.coords[i];
    ctx.fillStyle = tp.labels[i] === 0 ? "rgba(15,92,110,0.22)" : "rgba(184,115,42,0.22)";
    ctx.beginPath(); ctx.arc(mapX(x, W), mapY(y, H), 3.0, 0, Math.PI * 2); ctx.fill();
  }}

  const snap = DATA.epoch_snapshots[curEpoch];
  const vf = snap[curVF];
  const arrowCol = curVF === "vector_field_class0" ? "#0f5c6e" : curVF === "vector_field_class1" ? "#b8732a" : "#1a7a6d";
  for (let i = 0; i < vf.x.length; i++) {{
    const x1 = mapX(vf.x[i], W), y1 = mapY(vf.y[i], H);
    const scale = 13;
    let vx = vf.dx[i] * scale, vy = -vf.dy[i] * scale;
    const m = Math.hypot(vx, vy);
    if (m > 22) {{ vx = vx / m * 22; vy = vy / m * 22; }}
    drawArrow(ctx, x1, y1, x1 + vx, y1 + vy, arrowCol);
  }}

  ctx.fillStyle = "rgba(15,23,42,0.72)";
  for (const [x, y] of snap.sample_final) {{
    ctx.beginPath(); ctx.arc(mapX(x, W), mapY(y, H), 2.3, 0, Math.PI * 2); ctx.fill();
  }}

  ctx.fillStyle = "#0f172a"; ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("{t['js_train_title']}" + curEpoch, 16, 20);

  document.getElementById("lbl-epoch").textContent = "{t['js_ep_prefix']}" + curEpoch;
  document.getElementById("kpi-ep").textContent = curEpoch;
  document.getElementById("kpi-loss").textContent = fmtDec(snap.mse_loss.toFixed(3));
  drawLossCurve(Number(curEpoch));
}}

function drawLossCurve(epNow) {{
  const cv = document.getElementById("cv-loss");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, W, H);
  const hist = DATA.loss_history;
  const padL = 42, padR = 14, padT = 22, padB = 26;
  const xOf = e => padL + (e / 600) * (W - padL - padR);
  const yOf = l => H - padB - ((l - 0.25) / 0.80) * (H - padT - padB);

  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1;
  [0.3, 0.5, 0.7, 0.9].forEach(v => {{
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillStyle = "#64748b"; ctx.font = "10px Inter, sans-serif";
    ctx.fillText(fmtDec(v.toFixed(1)), 12, y + 3);
  }});

  ctx.strokeStyle = "#0f5c6e"; ctx.lineWidth = 2.2;
  ctx.beginPath();
  hist.forEach((d, i) => {{
    const x = xOf(d.epoch), y = yOf(d.mse_loss);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }});
  ctx.stroke();

  const snap = DATA.epoch_snapshots[String(epNow)];
  const cx = xOf(epNow), cy = yOf(snap.mse_loss);
  ctx.fillStyle = "#b8732a";
  ctx.beginPath(); ctx.arc(cx, cy, 5, 0, Math.PI * 2); ctx.fill();

  ctx.fillStyle = "#0f172a"; ctx.font = "600 11px Inter, sans-serif";
  ctx.fillText("{t['js_loss_title']}", padL, 14);
  ctx.fillStyle = "#64748b"; ctx.font = "10px Inter, sans-serif";
  ctx.fillText("{t['js_ep1']}", padL, H - 8);
  ctx.fillText("{t['js_ep600']}", W - 64, H - 8);
}}

// --- TAB 2: INFERENCE ---
let curCls = "class0";
let curW = "3.0";
let curStepIdx = 11;
let playTimer = null;

document.getElementById("sl-t").addEventListener("input", e => {{
  curStepIdx = Number(e.target.value);
  drawInfer();
}});
document.querySelectorAll("#cls-btns .chip").forEach(b => {{
  b.addEventListener("click", () => {{
    document.querySelectorAll("#cls-btns .chip").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    curCls = b.dataset.cls;
    if (curCls === "uncond") {{
      curW = "0.0";
      document.querySelectorAll("#w-btns .chip").forEach(x => x.classList.toggle("active", x.dataset.w === "0.0"));
    }} else if (curW === "0.0") {{
      curW = "3.0";
      document.querySelectorAll("#w-btns .chip").forEach(x => x.classList.toggle("active", x.dataset.w === "3.0"));
    }}
    drawInfer();
  }});
}});
document.querySelectorAll("#w-btns .chip").forEach(b => {{
  b.addEventListener("click", () => {{
    document.querySelectorAll("#w-btns .chip").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    curW = b.dataset.w;
    if (curCls === "uncond" && curW !== "0.0") {{
      curCls = "class0";
      document.querySelectorAll("#cls-btns .chip").forEach(x => x.classList.toggle("active", x.dataset.cls === "class0"));
    }}
    drawInfer();
  }});
}});
document.getElementById("btn-play").addEventListener("click", () => {{
  if (playTimer) {{ clearInterval(playTimer); playTimer = null; }}
  curStepIdx = 0;
  document.getElementById("sl-t").value = 0;
  drawInfer();
  playTimer = setInterval(() => {{
    curStepIdx++;
    if (curStepIdx >= RECORD_STEPS.length) {{
      clearInterval(playTimer); playTimer = null; return;
    }}
    document.getElementById("sl-t").value = curStepIdx;
    drawInfer();
  }}, 240);
}});

function drawInfer() {{
  const cv = document.getElementById("cv-infer");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#fbfdff"; ctx.fillRect(0, 0, W, H);

  const tp = DATA.true_points;
  for (let i = 0; i < tp.coords.length; i++) {{
    const [x, y] = tp.coords[i];
    ctx.fillStyle = tp.labels[i] === 0 ? "rgba(15,92,110,0.14)" : "rgba(184,115,42,0.14)";
    ctx.beginPath(); ctx.arc(mapX(x, W), mapY(y, H), 3.0, 0, Math.PI * 2); ctx.fill();
  }}

  const runKey = (curCls === "uncond" ? "uncond_w0.0" : curCls + "_w" + curW);
  const safeIdx = Math.max(0, Math.min(RECORD_STEPS.length - 1, curStepIdx));
  const tVal = RECORD_STEPS[safeIdx];
  const pts = DATA.inference_runs[runKey][String(tVal)];
  const ptCol = curCls === "class0" ? "#0f5c6e" : curCls === "class1" ? "#b8732a" : "#1a7a6d";

  ctx.fillStyle = ptCol;
  for (const [x, y] of pts) {{
    ctx.beginPath(); ctx.arc(mapX(x, W), mapY(y, H), 3.3, 0, Math.PI * 2); ctx.fill();
  }}

  ctx.fillStyle = "#0f172a"; ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("{t['js_infer_title']}" + tVal + " (Guidance w = " + fmtDec(curW) + ")", 16, 20);
  document.getElementById("lbl-t").textContent = "t = " + tVal;
  document.getElementById("lbl-w").textContent = "w = " + fmtDec(curW);
  document.getElementById("kpi-step").textContent = tVal + " / 50";
  document.getElementById("kpi-w").textContent = fmtDec(curW);
}}

// --- TAB 3: IMAGE NOISE SCHEDULE & LATENT SPACE ---
let imgReady = false;
let basePixels = null;
let fixedNoise = null;
let curSched = "cosine";
let curLatMode = "pixel";
const baseImg = new Image();
baseImg.onload = () => {{
  const off = document.createElement("canvas");
  off.width = 640; off.height = 360;
  const octx = off.getContext("2d");
  octx.drawImage(baseImg, 0, 0, 640, 360);
  basePixels = octx.getImageData(0, 0, 640, 360);
  let s = 1337;
  const rnd = () => {{ s = (s * 1664525 + 1013904223) >>> 0; return (s + 1) / 4294967297; }};
  fixedNoise = new Float32Array(640 * 360 * 3);
  for (let i = 0; i < fixedNoise.length; i += 2) {{
    const u1 = Math.max(rnd(), 1e-6), u2 = rnd();
    const r = Math.sqrt(-2 * Math.log(u1));
    fixedNoise[i] = r * Math.cos(2 * Math.PI * u2);
    if (i + 1 < fixedNoise.length) fixedNoise[i + 1] = r * Math.sin(2 * Math.PI * u2);
  }}
  imgReady = true;
  drawImageNoise();
}};
baseImg.src = PHOTO_SRC;

document.getElementById("sl-img-t").addEventListener("input", () => drawImageNoise());
document.querySelectorAll("#sched-btns .chip").forEach(b => {{
  b.addEventListener("click", () => {{
    document.querySelectorAll("#sched-btns .chip").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    curSched = b.dataset.sc;
    drawImageNoise();
  }});
}});
document.querySelectorAll("#lat-btns .chip").forEach(b => {{
  b.addEventListener("click", () => {{
    document.querySelectorAll("#lat-btns .chip").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    curLatMode = b.dataset.lat;
    drawImageNoise();
  }});
}});

function drawImageNoise() {{
  const sc = DATA.schedules_1000;
  const rawIdx = Number(document.getElementById("sl-img-t").value);
  const idx = Math.max(0, Math.min(sc.t.length - 1, rawIdx));
  const tVal = sc.t[idx];
  const ab = curSched === "linear" ? sc.linear_alpha_bar[idx] : sc.cosine_alpha_bar[idx];
  const snr = curSched === "linear" ? sc.linear_snr_db[idx] : sc.cosine_snr_db[idx];

  document.getElementById("lbl-img-t").textContent = "t = " + tVal;
  document.getElementById("kpi-abar").textContent = fmtDec(ab.toFixed(3));
  document.getElementById("kpi-snr").textContent = (snr >= 0 ? "+" : "") + fmtDec(snr.toFixed(1)) + " dB";

  drawSchedChart(idx);
  if (!imgReady) return;

  const cv = document.getElementById("cv-img");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;

  const off = document.createElement("canvas");
  off.width = 640; off.height = 360;
  const octx = off.getContext("2d");
  const out = octx.createImageData(640, 360);
  const src = basePixels.data;
  const dst = out.data;
  const sA = Math.sqrt(ab), sB = Math.sqrt(Math.max(1 - ab, 0));

  for (let p = 0, ni = 0; p < src.length; p += 4, ni += 3) {{
    for (let c = 0; c < 3; c++) {{
      const x0 = (src[p + c] / 127.5) - 1.0;
      const xt = sA * x0 + sB * fixedNoise[ni + c];
      dst[p + c] = Math.max(0, Math.min(255, Math.round((xt + 1.0) * 127.5)));
    }}
    dst[p + 3] = 255;
  }}
  octx.putImageData(out, 0, 0);

  ctx.clearRect(0, 0, W, H);
  if (curLatMode === "latent") {{
    const tiny = document.createElement("canvas");
    tiny.width = 80; tiny.height = 45;
    tiny.getContext("2d").drawImage(off, 0, 0, 80, 45);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tiny, 0, 0, W, H);
    ctx.imageSmoothingEnabled = true;
    ctx.fillStyle = "rgba(15,92,110,0.88)";
    ctx.fillRect(14, 14, 380, 28);
    ctx.fillStyle = "#fff"; ctx.font = "600 13px Inter, sans-serif";
    ctx.fillText("{t['js_lat_overlay']}", 24, 32);
  }} else {{
    ctx.drawImage(off, 0, 0, W, H);
  }}
}}

function drawSchedChart(idx) {{
  const cv = document.getElementById("cv-sched");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, W, H);
  const sc = DATA.schedules_1000;
  const padL = 36, padR = 12, padT = 20, padB = 22;
  const xOf = i => padL + (i / 100) * (W - padL - padR);
  const yOf = v => H - padB - v * (H - padT - padB);

  ctx.strokeStyle = "#b8732a"; ctx.lineWidth = 2;
  ctx.beginPath();
  sc.linear_alpha_bar.forEach((v, i) => i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v)));
  ctx.stroke();

  ctx.strokeStyle = "#1a7a6d"; ctx.lineWidth = 2.2;
  ctx.beginPath();
  sc.cosine_alpha_bar.forEach((v, i) => i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v)));
  ctx.stroke();

  const mx = xOf(idx);
  ctx.strokeStyle = "#0f5c6e"; ctx.lineWidth = 1.4; ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(mx, padT); ctx.lineTo(mx, H - padB); ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#0f172a"; ctx.font = "600 10.5px Inter, sans-serif";
  ctx.fillText("{t['js_sched_title']}", padL, 13);
  ctx.fillStyle = "#64748b"; ctx.font = "10px Inter, sans-serif";
  ctx.fillText("t=0", padL, H - 6);
  ctx.fillText("t=999", W - 36, H - 6);
}}

drawTrain();
const _initTab = new URLSearchParams(location.search).get("tab");
if (_initTab) {{
  const _b = document.querySelector(`.tab-btn[data-tab="${{_initTab}}"]`);
  if (_b) _b.click();
}}
</script>
</body>
</html>
"""


def build_marimo_py(lang: str) -> str:
    if lang == "en":
        return r'''import marimo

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
'''

    return r'''import marimo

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
        # Vorlesung 11: Interaktives Diffusions-Labor (Training, Inferenz & Noise-Schedule)
        Erkunden Sie alle drei Phasen aus Case Study II direkt in Python:
        1. **Training (Epochen 1 → 600):** MSE-Lernkurve und gelerntes Entrausch-Pfeilfeld des PyTorch-2D-DDPM.
        2. **Inferenz & CFG:** Reverse Denoising ($t = 50 \\to 0$) mit Klassen-Steuerung.
        3. **Bild-Noise-Schedule & CFG-Skala:** Linear-Schedule (Ho et al., 2020) vs. Cosine-Schedule
           (Nichol & Dhariwal, 2021) über alle Zeitschritte $t \\in [0, 999]$ und CFG-Einordnung ($w \\in [0, 15]$).
        """
    )
    return


@app.cell
def _(Path, json):
    diff_data = None
    for cand in [
        Path("assets/figures/src/vl11_diffusion_data.json"),
        Path("../../assets/figures/src/vl11_diffusion_data.json"),
    ]:
        if cand.exists():
            diff_data = json.loads(cand.read_text(encoding="utf-8"))
            break
    return (diff_data,)


@app.cell
def _(mo):
    ep_sel = mo.ui.dropdown(
        options={"Epoche 1 (Start)": "1", "Epoche 30": "30", "Epoche 150": "150", "Epoche 600 (fertig)": "600"},
        value="Epoche 600 (fertig)",
        label="Tab 1 · Trainings-Epoche",
    )
    vf_sel = mo.ui.dropdown(
        options={
            "Ohne Bedingung": "vector_field_uncond",
            "Prompt A (oberer Mond)": "vector_field_class0",
            "Prompt B (unterer Mond)": "vector_field_class1",
        },
        value="Ohne Bedingung",
        label="Tab 1 · Pfeilfeld",
    )
    cls_sel = mo.ui.dropdown(
        options={"Unbedingt (beide Monde)": "uncond", "Prompt A (oben)": "class0", "Prompt B (unten)": "class1"},
        value="Prompt A (oben)",
        label="Tab 2 · Zielklasse",
    )
    w_2d = mo.ui.dropdown(
        options={"w = 0,0 (ignoriert Prompt)": "0.0", "w = 1,0 (sanft)": "1.0", "w = 3,0 (optimal 2D)": "3.0", "w = 6,0 (sehr eng 2D)": "6.0"},
        value="w = 3,0 (optimal 2D)",
        label="Tab 2 · 2D-DDPM Guidance w",
    )
    step_2d = mo.ui.slider(0, 11, step=1, value=11, label="Tab 2 · Reverse-Schritt-Index (0 = t=50 → 11 = t=0)")
    sched = mo.ui.dropdown(
        options={"Cosine (Nichol & Dhariwal 2021)": "cosine", "Linear (Ho et al. 2020)": "linear"},
        value="Cosine (Nichol & Dhariwal 2021)",
        label="Tab 3 · Noise-Schedule",
    )
    t_step = mo.ui.slider(0, 999, step=1, value=500, label="Tab 3 · Rausch-Zeitschritt t (0..999)")
    cfg_w = mo.ui.slider(0.0, 15.0, step=0.5, value=6.0, label="Tab 3 · Bild-Diffusion CFG-Skala w (0..15)")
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
        cfg_note = "Prompt ignoriert (rein unbedingt)"
    elif wv <= 3.5:
        cfg_note = "Sanfte Steuerung (optimal für 2D-DDPM; bei Bildern noch schwach)"
    elif wv <= 8.0:
        cfg_note = "Praxisstandard für Bild-Diffusion (typisch w ≈ 5–7)"
    elif wv <= 12.0:
        cfg_note = "Starke Prompt-Bindung (abnehmende Motiv-Vielfalt)"
    else:
        cfg_note = "Übersättigung & unnatürliche Kanten (w > 12)"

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
        ax.set_title(f"1 · Training Epoche {ep_sel.value} (MSE {snap['mse_loss']:.3f})")

        ax2 = axes[1]
        run_key = "uncond_w0.0" if cls_sel.value == "uncond" else f"{cls_sel.value}_w{w_2d.value}"
        pts = np.array(diff_data["inference_runs"][run_key][str(t2d)])
        ax2.scatter(tp[tl == 0, 0], tp[tl == 0, 1], s=8, color="#0f5c6e", alpha=0.14)
        ax2.scatter(tp[tl == 1, 0], tp[tl == 1, 1], s=8, color="#b8732a", alpha=0.14)
        col = "#0f5c6e" if cls_sel.value == "class0" else "#b8732a" if cls_sel.value == "class1" else "#1a7a6d"
        ax2.scatter(pts[:, 0], pts[:, 1], s=14, color=col, alpha=0.88)
        ax2.set_xlim(-2.3, 2.3)
        ax2.set_ylim(-2.3, 2.3)
        ax2.set_title(f"2 · 2D-Inferenz t = {t2d} ({run_key})")
    else:
        axes[0].text(0.5, 0.5, "vl11_diffusion_data.json nicht gefunden", ha="center", va="center")
        axes[1].text(0.5, 0.5, "vl11_diffusion_data.json nicht gefunden", ha="center", va="center")

    ax3 = axes[2]
    ax3.plot(np.arange(T), ab_lin_all, color="#b8732a", lw=2.0, label="Linear")
    ax3.plot(np.arange(T), ab_cos_all, color="#1a7a6d", lw=2.2, label="Cosine")
    ax3.axvline(t_idx, color="#0f5c6e", ls="--", lw=1.4)
    ax3.scatter([t_idx], [ab], color="#0f5c6e", s=45, zorder=5)
    ax3.set_xlabel("Zeitschritt t (0..999)")
    ax3.set_ylabel("Signalanteil ᾱ_t")
    ax3.set_title(f"3 · Noise-Schedule bei t = {t_idx}")
    ax3.legend(loc="upper right", fontsize=8.5)
    ax3.grid(alpha=0.3)
    fig.tight_layout()

    summary = mo.md(
        f"### Kennzahlen · Noise-Schedule & Bild-CFG\n\n"
        f"| Kennzahl | Wert |\n|---|---:|\n"
        f"| **Schedule** | `{sched.value}` bei t = {t_idx} |\n"
        f"| **Signalanteil $\\bar{{\\alpha}}_t$** | {ab:.4f} (Bildgewicht $\\sqrt{{\\bar{{\\alpha}}_t}} = {sig_w:.3f}$) |\n"
        f"| **Rauschgewicht $\\sqrt{{1-\\bar{{\\alpha}}_t}}$** | {noise_w:.3f} |\n"
        f"| **Signal-zu-Rausch-Verhältnis (SNR)** | {snr_db:+.1f} dB |\n"
        f"| **Bild-Diffusion CFG-Gewicht $w$** | {wv:.1f} ({cfg_note}) |"
    )
    mo.vstack([fig, summary])
    return


if __name__ == "__main__":
    app.run()
'''


def generate_for_lang(lang: str, data: dict, photo_b64: str) -> None:
    if lang == "en":
        slug = "11_diffusion_training_and_inference"
        out_htmls = [
            ROOT / "web" / "public" / "marimo" / "en" / slug / "index.html",
            ROOT / "slides" / "public" / "marimo" / "en" / slug / "index.html",
        ]
        out_py = ROOT / "notebooks" / "en" / "marimo" / f"{slug}.py"
    else:
        slug = "11_diffusion_training_und_inferenz"
        out_htmls = [
            ROOT / "web" / "public" / "marimo" / slug / "index.html",
            ROOT / "slides" / "public" / "marimo" / slug / "index.html",
        ]
        out_py = ROOT / "notebooks" / "marimo" / f"{slug}.py"

    html = build_html(data, photo_b64, lang)
    for p in out_htmls:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html, encoding="utf-8")
        print(f"  [HTML:{lang}] wrote {p} ({len(html)/1024:.1f} KB)")

    out_py.parent.mkdir(parents=True, exist_ok=True)
    out_py.write_text(build_marimo_py(lang), encoding="utf-8")
    print(f"  [Marimo:{lang}] wrote {out_py}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Lecture 11 Diffusion interactive lab (DE/EN).")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    photo_b64 = make_clean_photo_b64()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]
    for lang in langs:
        generate_for_lang(lang, data, photo_b64)


if __name__ == "__main__":
    main()
