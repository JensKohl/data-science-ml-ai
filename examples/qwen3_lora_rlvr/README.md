# Mini-RLVR / GRPO mit pure-PyTorch-LoRA auf `Qwen3-0.6B-Base`

Eigenständiges, reproduzierbares `uv`-Beispielprojekt zu **Vorlesung 13 (*Reinforcement Learning*, Case Study B)**, ausgekoppelt aus `assets/figures/src/run_13_qwen3_rlvr.py`.

Es implementiert **Group Relative Policy Optimization (GRPO)** und **Reinforcement Learning with Verifiable Rewards (RLVR)** samt eigenem `LoRALinear`-Adapter (`2.293.760` trainierbare Parameter = `0,38 %` von `Qwen3-0.6B-Base`) in reinem PyTorch, ganz ohne versteckte RL-Framework-Blackbox.

## Was das Projekt vergleicht
1. **Basismodell (`Qwen/Qwen3-0.6B-Base`, Apache 2.0):** Zero-Shot-Leistung vor RL auf 40 ungesehenen Testaufgaben (20 Arithmetik + 20 Kalender-Text→JSON).
2. **Sauberes RLVR / GRPO (`--mode clean`):** Deterministischer Python-Verifier (`0,2` Format + `0,8` exakter Wert), relativer Gruppenvorteil ohne Critic-Netz und KL-Strafe gegen das eingefrorene Referenzmodell.
3. **Reward-Hacking-Kontrolle (`--mode sloppy`):** Schlampiger Proxy-Verifier, der bloße Kürze und passendes Format ohne Rechenprüfung belohnt, und das Modell im echten Lauf dazu bringt, blind die erste Zahl abzuschreiben (`0,0 %` Arithmetik trotz `100 %` Format!).

## Hardware & 3-stufige Gerätewahl
`train_rlvr.py` wählt die Hardware automatisch in drei Stufen:
1. **`cuda`** (NVIDIA-GPU / Google Colab)
2. **`mps`** (Apple Silicon M1–M4)
3. **`cpu`** (Fallback; für den schnellen Offline-Selbsttest < 1 Sekunde)

## Schnellstart mit `uv`

```bash
cd examples/qwen3_lora_rlvr

# 1. Sofortiger Offline-Selbsttest (< 1 Sek., kein Modell-Download nötig):
#    Prüft LoRA-Gradientenfluß, GRPO-Vorteilsnormierung, sauberen vs. Proxy-Verifier & Gerät
uv run train_rlvr.py --mode selftest

# 2. Voller GRPO-Lauf auf Qwen3-0.6B-Base (sauberer Verifier + Reward-Hacking-Kontrolle)
uv run train_rlvr.py --mode both --updates 12 --out results.json

# Optional: nur sauberer RLVR-Lauf mit verkürzter Update-Zahl zum schnellen Testen
uv run train_rlvr.py --mode clean --updates 6 --out results_clean.json
```

## Lizenzen
- **Code dieses Beispielprojekts:** `GPL-3.0-or-later`
- **Basismodell:** `Qwen/Qwen3-0.6B-Base` (`Apache-2.0`)
