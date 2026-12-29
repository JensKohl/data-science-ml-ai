# Mini-RLVR / GRPO with Pure-PyTorch LoRA on `Qwen3-0.6B-Base`

Standalone, reproducible `uv` example project accompanying **Lecture 13 (*Reinforcement Learning*, Case Study II)**, extracted from `assets/figures/src/run_13_qwen3_rlvr.py`.

It implements **Group Relative Policy Optimization (GRPO)** and **Reinforcement Learning with Verifiable Rewards (RLVR)** together with a custom `LoRALinear` adapter (2,293,760 trainable parameters = 0.38% of `Qwen3-0.6B-Base`) in pure PyTorch, without any hidden RL framework black box.

## What This Project Compares
1. **Base model (`Qwen/Qwen3-0.6B-Base`, Apache 2.0):** Zero-shot performance before RL on 40 unseen test tasks (20 arithmetic + 20 calendar text-to-JSON).
2. **Clean RLVR / GRPO (`--mode clean`):** Deterministic Python verifier (0.2 format + 0.8 exact value), group-relative advantage without a critic network, and KL penalty against the frozen reference model.
3. **Reward-hacking control (`--mode sloppy`):** Sloppy proxy verifier that rewards mere brevity and valid formatting without checking the computation, causing the model in a real run to blindly copy the first number (0.0% arithmetic accuracy despite 100% format compliance).

*(Note: For exact numerical reproducibility with the Lecture 13 benchmark run, the synthetic dataset prompts and JSON keys `tag`, `uhrzeit`, and `ort` in `train_rlvr.py` remain identical to `assets/figures/src/run_13_qwen3_rlvr.py`.)*

## Hardware & 3-Tier Device Selection
`train_rlvr.py` automatically selects hardware in three tiers:
1. **`cuda`** (NVIDIA GPU / Google Colab)
2. **`mps`** (Apple Silicon M1–M4)
3. **`cpu`** (fallback; fast offline self-test takes < 1 second)

## Quickstart with `uv`

```bash
cd examples/qwen3_lora_rlvr

# 1. Instant offline self-test (< 1 sec, no model download required):
#    Verifies LoRA gradient flow, GRPO advantage normalization, clean vs. proxy verifier & device
uv run train_rlvr.py --mode selftest

# 2. Full GRPO run on Qwen3-0.6B-Base (clean verifier + reward-hacking control)
uv run train_rlvr.py --mode both --updates 12 --out results.json

# Optional: clean RLVR run only with fewer updates for quick testing
uv run train_rlvr.py --mode clean --updates 6 --out results_clean.json
```

## Licenses
- **Example project code:** `GPL-3.0-or-later`
- **Base model:** `Qwen/Qwen3-0.6B-Base` (`Apache-2.0`)
