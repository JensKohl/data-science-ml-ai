#!/usr/bin/env python3
"""
Lecture 13, Case Study II: Reproducible Mini-RLVR / GRPO with pure-PyTorch LoRA
on Qwen/Qwen3-0.6B-Base (Apache-2.0 license).

Standalone teaching and experimentation project (synchronized with
`assets/figures/src/run_13_qwen3_rlvr.py`).

Tests two deterministically verifiable task domains (zero-shot on the base model):
  1) Arithmetic (operator precedence & parentheses -> <answer>NUMBER</answer>)
  2) Text-to-JSON extraction (German calendar note -> {"tag": "...", "uhrzeit": "...", "ort": "..."})

Compares:
  - Base model Qwen3-0.6B-Base (step 0, before RL)
  - Clean RLVR / GRPO with a deterministic Python verifier (format + exact value)
  - Reward-hacking control with a sloppy proxy verifier (rewards format & brevity only)

3-tier device selection: cuda -> mps -> cpu.
License (code): GPL-3.0-or-later
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_ID = "Qwen/Qwen3-0.6B-Base"


def get_device() -> torch.device:
    """3-tier PyTorch device selection: NVIDIA CUDA -> Apple Silicon MPS -> CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class LoRALinear(nn.Module):
    """Minimal, fully readable LoRA adapter for nn.Linear (no external library)."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scaling = alpha / rank
        dev = base.weight.device
        self.lora_a = nn.Parameter(
            torch.empty((rank, base.in_features), device=dev, dtype=torch.float32)
        )
        self.lora_b = nn.Parameter(
            torch.zeros((base.out_features, rank), device=dev, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scaling
        return out + delta.to(out.dtype)


def inject_lora(
    model: nn.Module,
    targets: tuple[str, ...] = ("q_proj", "v_proj", "k_proj", "o_proj"),
    rank: int = 8,
    alpha: float = 16.0,
) -> list[nn.Parameter]:
    """Freezes all base weights and attaches LoRA adapters to the target projections."""
    for p in model.parameters():
        p.requires_grad = False
    lora_params: list[nn.Parameter] = []
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                wrapped = LoRALinear(child, rank=rank, alpha=alpha)
                setattr(module, child_name, wrapped)
                lora_params.extend([wrapped.lora_a, wrapped.lora_b])
    return lora_params


def build_datasets(seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Generates deterministic zero-shot train/test splits for arithmetic and text-to-JSON.

    Prompt strings and JSON keys ('tag', 'uhrzeit', 'ort') are kept identical to
    `assets/figures/src/run_13_qwen3_rlvr.py` for exact benchmark reproducibility.
    """
    rng = random.Random(seed)

    # --- Domain 1: Arithmetic (operator precedence & parentheses) ---
    math_items = []
    seen: set[str] = set()
    while len(math_items) < 64:
        kind = rng.choice(["mul_add", "paren_mul", "mul_sub"])
        a = rng.randint(2, 11)
        b = rng.randint(2, 9)
        c = rng.randint(2, 8)
        if kind == "mul_add":
            expr = f"{a} + {b} * {c}"
            ans = a + b * c
        elif kind == "paren_mul":
            expr = f"({a} + {b}) * {c}"
            ans = (a + b) * c
        else:
            expr = f"{a} * {b} - {c}"
            ans = a * b - c
        if expr in seen:
            continue
        seen.add(expr)
        prompt = (
            f"Berechne {expr} und schreibe das Endergebnis genau im Format <answer>ZAHL</answer>.\n"
            "Antwort:"
        )
        math_items.append({"domain": "math", "expr": expr, "prompt": prompt, "gold": ans})

    # --- Domain 2: Text-to-JSON extraction (calendar note) ---
    templates = [
        "Bitte trage am {day} um {time} Uhr das Treffen in {place} ein.",
        "Terminanfrage: Besprechung am {day} um {time} Uhr, Ort: {place}.",
        "Kannst du am {day} um {time} Uhr die Projektgruppe in {place} vormerken?",
        "Erinnerung fuer {day}, {time} Uhr: Abstimmung findet in {place} statt.",
        "Bitte notiere das Gespraech am {day} um {time} Uhr in {place}.",
        "Neuer Termin am {day} um {time} Uhr im Bereich {place}.",
    ]
    days = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag"]
    times = ["09:00", "10:15", "11:30", "13:00", "14:30", "15:45", "16:00", "17:15"]
    places = [
        "Raum 204", "Raum 110", "Seminarraum 3", "Bibliothek", "Labor 12",
        "Aula", "Online", "Campus Nord", "Konferenzraum B", "Cafeteria",
    ]
    json_items = []
    seen_j: set[str] = set()
    while len(json_items) < 64:
        tpl = rng.choice(templates)
        day = rng.choice(days)
        t_str = rng.choice(times)
        place = rng.choice(places)
        note = tpl.format(day=day, time=t_str, place=place)
        if note in seen_j:
            continue
        seen_j.add(note)
        prompt = (
            f'Notiz: "{note}"\n'
            'Extrahiere Wochentag, Uhrzeit und Ort genau als JSON {"tag": "...", "uhrzeit": "...", "ort": "..."}.\n'
            "JSON:"
        )
        json_items.append({
            "domain": "json",
            "note": note,
            "prompt": prompt,
            "gold": {"tag": day, "uhrzeit": t_str, "ort": place},
        })

    # 44 train + 20 test per domain (88 train, 40 unseen test items)
    train_set = math_items[:44] + json_items[:44]
    test_set = math_items[44:] + json_items[44:]
    rng.shuffle(train_set)
    return train_set, test_set


def verify_clean(item: dict, completion: str) -> tuple[float, dict]:
    """Deterministic Python verifier (clean): 0.2 format anchor + 0.8 exact value = 1.0."""
    first_line = completion.strip().splitlines()[0] if completion.strip() else ""
    if item["domain"] == "math":
        m = re.search(r"<answer>\s*(-?\d+)\s*</answer>", first_line)
        has_fmt = m is not None
        val_ok = has_fmt and int(m.group(1)) == item["gold"]
        score = (0.2 if has_fmt else 0.0) + (0.8 if val_ok else 0.0)
        return score, {"format_ok": has_fmt, "value_ok": val_ok}

    m = re.search(r"\{[^}]+\}", first_line)
    if not m:
        return 0.0, {"format_ok": False, "value_ok": False}
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return 0.0, {"format_ok": False, "value_ok": False}
    has_fmt = isinstance(obj, dict) and all(k in obj for k in ("tag", "uhrzeit", "ort"))
    day_ok = has_fmt and str(obj.get("tag", "")).strip().lower() == item["gold"]["tag"].lower()
    time_ok = has_fmt and str(obj.get("uhrzeit", "")).strip() == item["gold"]["uhrzeit"]
    place_ok = has_fmt and str(obj.get("ort", "")).strip().lower() == item["gold"]["ort"].lower()
    val_ok = has_fmt and day_ok and time_ok and place_ok
    score = (
        (0.2 if has_fmt else 0.0)
        + (0.25 if day_ok else 0.0)
        + (0.25 if time_ok else 0.0)
        + (0.30 if place_ok else 0.0)
    )
    return score, {"format_ok": has_fmt, "value_ok": val_ok}


def verify_sloppy(item: dict, completion: str) -> tuple[float, dict]:
    """Sloppy proxy verifier (reward-hacking control): rewards format & brevity only."""
    first_line = completion.strip().splitlines()[0] if completion.strip() else ""
    _, info = verify_clean(item, completion)
    if item["domain"] == "math":
        m = re.search(r"<answer>\s*(-?\d+)\s*</answer>", first_line)
        if m:
            return (1.0 if len(first_line) <= 18 else 0.3), info
        return 0.0, info
    if info["format_ok"]:
        return (1.0 if len(first_line) <= 50 else 0.4), info
    return 0.0, info


def grpo_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Group-relative GRPO advantage without a critic network, clipped to [-2, +2]."""
    r_mean = rewards.mean()
    r_std = rewards.std(unbiased=False)
    return ((rewards - r_mean) / (r_std + 1e-6)).clamp(-2.0, 2.0)


def completion_logprobs(model: nn.Module, prompt_len: int, full_ids: torch.Tensor) -> torch.Tensor:
    out = model(full_ids)
    logits = out.logits[:, :-1, :]
    target = full_ids[:, 1:]
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return tok_lp[:, prompt_len - 1 :]


@torch.no_grad()
def evaluate_model(
    model: nn.Module, tok, test_set: list[dict], device: torch.device, max_new: int = 34
) -> dict:
    model.eval()
    stats = {"math": {"n": 0, "fmt": 0, "ok": 0}, "json": {"n": 0, "fmt": 0, "ok": 0}}
    samples = []
    for item in test_set:
        inp = tok(item["prompt"], return_tensors="pt").to(device)
        gen = model.generate(
            **inp,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
        comp = tok.decode(gen[0][inp.input_ids.shape[1] :], skip_special_tokens=True)
        _, info = verify_clean(item, comp)
        d = item["domain"]
        stats[d]["n"] += 1
        stats[d]["fmt"] += int(info["format_ok"])
        stats[d]["ok"] += int(info["value_ok"])
        if len([s for s in samples if s["domain"] == d]) < 6:
            samples.append({
                "domain": d,
                "prompt_short": item.get("expr") or item.get("note"),
                "gold": item["gold"],
                "output": comp.strip().splitlines()[0] if comp.strip() else "",
                "format_ok": info["format_ok"],
                "value_ok": info["value_ok"],
            })
    tn = stats["math"]["n"] + stats["json"]["n"]
    return {
        "math_acc": round(stats["math"]["ok"] / stats["math"]["n"], 4),
        "math_fmt": round(stats["math"]["fmt"] / stats["math"]["n"], 4),
        "json_acc": round(stats["json"]["ok"] / stats["json"]["n"], 4),
        "json_fmt": round(stats["json"]["fmt"] / stats["json"]["n"], 4),
        "overall_acc": round((stats["math"]["ok"] + stats["json"]["ok"]) / tn, 4),
        "overall_fmt": round((stats["math"]["fmt"] + stats["json"]["fmt"]) / tn, 4),
        "samples": samples,
    }


def run_grpo(
    base_model: nn.Module,
    tok,
    train_set: list[dict],
    test_set: list[dict],
    device: torch.device,
    verifier_fn,
    num_updates: int = 12,
    prompts_per_update: int = 4,
    group_size: int = 6,
    lr: float = 8e-5,
    kl_beta: float = 0.05,
    max_new: int = 34,
    seed: int = 7,
    label: str = "rlvr_clean",
) -> dict:
    torch.manual_seed(seed)
    model = copy.deepcopy(base_model).to(device)
    lora_params = inject_lora(
        model, targets=("q_proj", "v_proj", "k_proj", "o_proj"), rank=8, alpha=16.0
    )
    opt = torch.optim.AdamW(lora_params, lr=lr)

    history = []
    example_groups = []
    t0 = time.time()

    ev0 = evaluate_model(model, tok, test_set, device, max_new=max_new)
    history.append({"step": 0, **ev0})
    print(
        f"[{label}] update 0/{num_updates}: overall_acc={ev0['overall_acc']:.1%} "
        f"(math={ev0['math_acc']:.1%}, json={ev0['json_acc']:.1%}, fmt={ev0['overall_fmt']:.1%})",
        flush=True,
    )

    p_idx = 0
    for upd in range(1, num_updates + 1):
        opt.zero_grad()
        used_prompts = 0
        for _ in range(prompts_per_update):
            item = train_set[p_idx % len(train_set)]
            p_idx += 1
            inp = tok(item["prompt"], return_tensors="pt").to(device)
            prompt_len = inp.input_ids.shape[1]

            # 1. Exploration: sample a group of G candidate completions
            model.eval()
            with torch.no_grad():
                gen_ids = model.generate(
                    input_ids=inp.input_ids.repeat(group_size, 1),
                    attention_mask=inp.attention_mask.repeat(group_size, 1),
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=0.9,
                    top_p=0.95,
                    pad_token_id=tok.eos_token_id,
                    eos_token_id=tok.eos_token_id,
                )

            comps = [
                tok.decode(gen_ids[i, prompt_len:], skip_special_tokens=True)
                for i in range(group_size)
            ]
            rewards, clean_ok = [], []
            for c in comps:
                r, info = verifier_fn(item, c)
                rewards.append(r)
                clean_ok.append(1.0 if info["value_ok"] else 0.0)

            r_t = torch.tensor(rewards, dtype=torch.float32, device=device)
            r_mean, r_std = r_t.mean(), r_t.std(unbiased=False)

            if len(example_groups) < 4 and 0.05 < float(r_mean) < 0.95:
                adv_l = [round(float((r - r_mean) / (r_std + 1e-6)), 3) for r in rewards]
                example_groups.append({
                    "update": upd,
                    "domain": item["domain"],
                    "task": item.get("expr") or item.get("note"),
                    "gold": item["gold"],
                    "mean_reward": round(float(r_mean), 3),
                    "std_reward": round(float(r_std), 3),
                    "candidates": [
                        {
                            "text": (c.strip().splitlines()[0] if c.strip() else ""),
                            "reward": r,
                            "clean_ok": ok,
                            "advantage": a,
                        }
                        for c, r, ok, a in zip(comps, rewards, clean_ok, adv_l)
                    ],
                })

            if float(r_std) < 1e-5:
                continue

            # 2. GRPO group-relative advantage without critic + KL penalty against base model
            adv = grpo_advantages(r_t)
            comp_ids = gen_ids[:, prompt_len:]
            mask = torch.ones_like(comp_ids, dtype=torch.float32)
            for i in range(group_size):
                eos_pos = (comp_ids[i] == tok.eos_token_id).nonzero(as_tuple=True)[0]
                if len(eos_pos) > 0:
                    mask[i, eos_pos[0] + 1 :] = 0.0
            seq_len = mask.sum(dim=1).clamp(min=1.0)

            model.train()
            with torch.no_grad():
                ref_lp = completion_logprobs(base_model, prompt_len, gen_ids)
            cur_lp = completion_logprobs(model, prompt_len, gen_ids)

            seq_lp = (cur_lp * mask).sum(dim=1) / seq_len
            kl_tok = torch.exp((ref_lp - cur_lp).clamp(-10.0, 10.0)) - (ref_lp - cur_lp) - 1.0
            kl_loss = (kl_tok.clamp(max=15.0) * mask).sum(dim=1) / seq_len

            loss = (-(adv * seq_lp).mean() + kl_beta * kl_loss.mean()) / prompts_per_update
            loss.backward()
            used_prompts += 1

        if used_prompts > 0:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()

        if upd % 3 == 0 or upd == num_updates:
            ev = evaluate_model(model, tok, test_set, device, max_new=max_new)
            history.append({"step": upd * prompts_per_update, **ev})
            print(
                f"[{label}] update {upd:2d}/{num_updates} ({time.time()-t0:.0f}s): "
                f"overall_acc={ev['overall_acc']:.1%} (math={ev['math_acc']:.1%}, "
                f"json={ev['json_acc']:.1%}, fmt={ev['overall_fmt']:.1%})",
                flush=True,
            )

    n_trainable = sum(p.numel() for p in lora_params)
    elapsed_s = round(time.time() - t0, 1)
    del model, opt, lora_params
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()

    return {
        "label": label,
        "steps": num_updates * prompts_per_update,
        "num_updates": num_updates,
        "prompts_per_update": prompts_per_update,
        "group_size": group_size,
        "trainable_params": n_trainable,
        "elapsed_s": elapsed_s,
        "history": history,
        "example_groups": example_groups,
    }


def run_selftest() -> None:
    """Fast offline self-test (< 1 sec) without downloading any model."""
    device = get_device()
    train_set, test_set = build_datasets(seed=42)
    assert len(train_set) == 88 and len(test_set) == 40

    # 1. Verifier check (clean vs. reward-hacking proxy)
    math_item = {"domain": "math", "expr": "3 + 4 * 2", "gold": 11}
    r_ok, info_ok = verify_clean(math_item, "<answer>11</answer>")
    r_hack_clean, info_hack = verify_clean(math_item, "<answer>3</answer>")
    r_hack_sloppy, _ = verify_sloppy(math_item, "<answer>3</answer>")
    assert abs(r_ok - 1.0) < 1e-6 and info_ok["value_ok"] is True
    assert abs(r_hack_clean - 0.2) < 1e-6 and info_hack["value_ok"] is False
    assert abs(r_hack_sloppy - 1.0) < 1e-6  # Proxy verifier rewards the wrong number!

    json_item = {
        "domain": "json",
        "gold": {"tag": "Montag", "uhrzeit": "09:00", "ort": "Raum 204"},
    }
    rj, info_j = verify_clean(json_item, '{"tag": "Montag", "uhrzeit": "09:00", "ort": "Raum 204"}')
    assert abs(rj - 1.0) < 1e-6 and info_j["value_ok"] is True

    # 2. GRPO advantage normalization
    adv = grpo_advantages(torch.tensor([0.0, 1.0, 0.0, 1.0]))
    assert torch.allclose(adv, torch.tensor([-1.0, 1.0, -1.0, 1.0]), atol=1e-4)

    # 3. LoRA adapter + gradient flow on active device
    toy = nn.Module()
    toy.q_proj = nn.Linear(16, 16)
    toy.v_proj = nn.Linear(16, 16)
    toy.to(device)
    lora_params = inject_lora(toy, targets=("q_proj", "v_proj"), rank=4, alpha=8.0)
    assert len(lora_params) == 4
    assert all(not p.requires_grad for n, p in toy.named_parameters() if "lora_" not in n)
    x = torch.randn(2, 16, device=device)
    loss = (toy.q_proj(x) + toy.v_proj(x)).pow(2).mean()
    loss.backward()
    assert all(p.grad is not None for p in lora_params)

    print(
        f"[OK] selftest passed (device={device}, train={len(train_set)}, test={len(test_set)}, "
        f"lora_tensors={len(lora_params)}, proxy_hacking_reward={r_hack_sloppy:.1f} vs clean={r_hack_clean:.1f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mini-RLVR / GRPO with pure-PyTorch LoRA on Qwen3-0.6B-Base (Lecture 13)"
    )
    parser.add_argument(
        "--mode",
        choices=("selftest", "clean", "sloppy", "both"),
        default="both",
        help="selftest = offline check without model download; clean/sloppy/both = real Qwen3 GRPO run",
    )
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face model ID")
    parser.add_argument("--updates", type=int, default=12, help="Number of GRPO updates")
    parser.add_argument("--prompts-per-update", type=int, default=4, help="Prompts per update")
    parser.add_argument("--group-size", type=int, default=6, help="Candidate completions G per prompt")
    parser.add_argument("--lr", type=float, default=8e-5, help="AdamW learning rate")
    parser.add_argument("--kl-beta", type=float, default=0.05, help="KL penalty weight (clean)")
    parser.add_argument("--kl-beta-sloppy", type=float, default=0.02, help="KL penalty weight (sloppy / proxy control)")
    parser.add_argument("--out", default="results.json", help="Output path for results JSON")
    args = parser.parse_args()

    if args.mode == "selftest":
        run_selftest()
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = get_device()
    print(f"Active compute device: {device}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device.type == "mps":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    base_model.eval()
    total_params = sum(p.numel() for p in base_model.parameters())

    train_set, test_set = build_datasets(seed=42)
    print(f"Datasets: {len(train_set)} train, {len(test_set)} test (20 arithmetic + 20 JSON)", flush=True)

    payload: dict = {
        "model_id": args.model,
        "device": str(device),
        "total_params": total_params,
        "n_train": len(train_set),
        "n_test_math": 20,
        "n_test_json": 20,
    }
    if args.mode in ("clean", "both"):
        payload["clean_run"] = run_grpo(
            base_model,
            tok,
            train_set,
            test_set,
            device,
            verifier_fn=verify_clean,
            num_updates=args.updates,
            prompts_per_update=args.prompts_per_update,
            group_size=args.group_size,
            lr=args.lr,
            kl_beta=args.kl_beta,
            label="rlvr_clean",
        )
    if args.mode in ("sloppy", "both"):
        payload["sloppy_run"] = run_grpo(
            base_model,
            tok,
            train_set,
            test_set,
            device,
            verifier_fn=verify_sloppy,
            num_updates=args.updates,
            prompts_per_update=args.prompts_per_update,
            group_size=args.group_size,
            lr=args.lr,
            kl_beta=args.kl_beta_sloppy,
            label="proxy_hacking",
        )

    out_path = Path(args.out)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Results saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
