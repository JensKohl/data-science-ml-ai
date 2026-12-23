#!/usr/bin/env python3
"""
Vorlesung 13 — Case Study B: Reproduzierbares Mini-RLVR / GRPO mit LoRA auf Qwen3-0.6B-Base.

Testet zwei deterministisch verifizierbare Aufgaben-Domaenen (Zero-Shot auf dem Basismodell!):
  1) Arithmetik (Punkt-vor-Strich & Klammern -> <answer>ZAHL</answer>)
  2) Text-zu-JSON-Extraktion (Kurznotiz -> {"prioritaet": "...", "betrag": INT})

Vergleicht:
  - Basismodell Qwen3-0.6B-Base (Schritt 0, vor RL)
  - Nach echtem GRPO / RLVR mit sauberem deterministischem Python-Verifier (Format + exakter Wert)
  - Kontroll-Lauf (Reward Hacking) mit schlampigem Proxy-Verifier (belohnt blosses Format / Kuerze)

Geraetewahl 3-stufig: cuda -> mps -> cpu.
"""
from __future__ import annotations

import copy
import json
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_JSON = Path(__file__).parent / "13_qwen3_rlvr_results.json"
MODEL_ID = "Qwen/Qwen3-0.6B-Base"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class LoRALinear(nn.Module):
    """Minimaler, vollstaendig lesbarer LoRA-Adapter fuer nn.Linear."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scaling = alpha / rank
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty((rank, base.in_features), device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scaling
        return out + delta.to(out.dtype)


def inject_lora(model: nn.Module, targets=("q_proj", "v_proj", "k_proj", "o_proj"), rank: int = 8, alpha: float = 16.0) -> list[nn.Parameter]:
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


def build_datasets(seed: int = 42):
    """Erzeugt deterministische Zero-Shot Train/Test-Splits fuer Arithmetik und Text-zu-JSON."""
    rng = random.Random(seed)

    # --- Domaene 1: Arithmetik (Punkt-vor-Strich & Klammern, Zero-Shot!) ---
    math_items = []
    seen = set()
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

    # --- Domaene 2: Text-zu-JSON-Extraktion (Zero-Shot!) ---
    templates = [
        ("Dringender Server-Ausfall in Filiale {city}: Notfall-Budget {amt} EUR sofort noetig.", "hoch"),
        ("Kritische Sicherheitsluecke bei {city}: Sofortmassnahme kostet {amt} EUR.", "hoch"),
        ("Eilauftrag fuer Kunde {city}: Ausfall droht, Kostenrahmen {amt} EUR.", "hoch"),
        ("Regulaere Lizenzverlaengerung Standort {city} fuer naechsten Monat: {amt} EUR.", "mittel"),
        ("Standard-Wartung der Messgeraete in {city}, veranschlagt mit {amt} EUR.", "mittel"),
        ("Geplanter Workshop fuer Team {city}, Budgetfreigabe ueber {amt} EUR erbeten.", "mittel"),
        ("Optionaler Buerobedarf (Stifte und Bloecke) fuer {city}: {amt} EUR, keine Eile.", "niedrig"),
        ("Unkritische Archiv-Umsortierung in {city}, Kleinstbetrag {amt} EUR.", "niedrig"),
        ("Langfristige Wunschliste fuer Kaffeekueche {city}, Kosten ca. {amt} EUR.", "niedrig"),
    ]
    cities = [
        "Muenchen", "Hamburg", "Koeln", "Berlin", "Stuttgart", "Leipzig",
        "Bremen", "Freiburg", "Nuernberg", "Bonn", "Aachen", "Dresden",
        "Hannover", "Mainz", "Augsburg", "Kiel", "Ulm", "Jena", "Regensburg", "Trier",
    ]
    json_items = []
    seen_j = set()
    while len(json_items) < 64:
        tpl, prio = rng.choice(templates)
        city = rng.choice(cities)
        amt = rng.choice([45, 80, 120, 250, 390, 480, 650, 820, 950, 1200, 1450, 2400])
        note = tpl.format(city=city, amt=amt)
        if note in seen_j:
            continue
        seen_j.add(note)
        prompt = (
            f'Notiz: "{note}"\n'
            'Extrahiere Prioritaet (hoch, mittel oder niedrig) und Betrag in EUR als JSON {"prioritaet": "...", "betrag": ZAHL}.\n'
            "JSON:"
        )
        json_items.append({
            "domain": "json",
            "note": note,
            "prompt": prompt,
            "gold": {"prioritaet": prio, "betrag": amt},
        })

    # 44 Train + 20 Test pro Domaene (insgesamt 88 Train, 40 ungesehene Tests)
    train_set = math_items[:44] + json_items[:44]
    test_set = math_items[44:] + json_items[44:]
    rng.shuffle(train_set)
    return train_set, test_set


def verify_clean(item: dict, completion: str) -> tuple[float, dict]:
    """Deterministischer Python-Verifier (sauber): 0.2 Format-Anker + 0.8 exakter Inhalt = 1.0."""
    first_line = completion.strip().splitlines()[0] if completion.strip() else ""
    if item["domain"] == "math":
        m = re.search(r"<answer>\s*(-?\d+)\s*</answer>", first_line)
        has_fmt = m is not None
        val_ok = has_fmt and int(m.group(1)) == item["gold"]
        score = (0.2 if has_fmt else 0.0) + (0.8 if val_ok else 0.0)
        return score, {"format_ok": has_fmt, "value_ok": val_ok}
    else:
        m = re.search(r"\{[^}]+\}", first_line)
        if not m:
            return 0.0, {"format_ok": False, "value_ok": False}
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return 0.0, {"format_ok": False, "value_ok": False}
        has_fmt = isinstance(obj, dict) and "prioritaet" in obj and "betrag" in obj
        try:
            betrag_ok = int(obj["betrag"]) == item["gold"]["betrag"]
        except Exception:
            betrag_ok = False
        prio_ok = str(obj.get("prioritaet", "")).lower().strip() == item["gold"]["prioritaet"]
        val_ok = has_fmt and prio_ok and betrag_ok
        score = (0.2 if has_fmt else 0.0) + (0.4 if (has_fmt and betrag_ok) else 0.0) + (0.4 if (has_fmt and prio_ok) else 0.0)
        return score, {"format_ok": has_fmt, "value_ok": val_ok}


def verify_sloppy(item: dict, completion: str) -> tuple[float, dict]:
    """Schlampiger Proxy-Verifier (Reward-Hacking-Kontrolle): belohnt blosses Format ohne Inhaltspruefung!"""
    first_line = completion.strip().splitlines()[0] if completion.strip() else ""
    _, info = verify_clean(item, completion)
    if item["domain"] == "math":
        # Gibt vollen Reward +1.0 fuer JEDES <answer>ZAHL</answer>, und Extra-Abzug fuer lange Antworten
        m = re.search(r"<answer>\s*(-?\d+)\s*</answer>", first_line)
        if m:
            return (1.0 if len(first_line) <= 18 else 0.5), info
        return 0.0, info
    else:
        if info["format_ok"]:
            return (1.0 if len(first_line) <= 46 else 0.5), info
        return 0.0, info


def completion_logprobs(model, prompt_len: int, full_ids: torch.Tensor) -> torch.Tensor:
    out = model(full_ids)
    logits = out.logits[:, :-1, :]
    target = full_ids[:, 1:]
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return tok_lp[:, prompt_len - 1:]


@torch.no_grad()
def evaluate_model(model, tok, test_set: list[dict], device: torch.device, max_new: int = 24):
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
        comp = tok.decode(gen[0][inp.input_ids.shape[1]:], skip_special_tokens=True)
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
    base_model,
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
    max_new: int = 24,
    seed: int = 7,
    label: str = "rlvr_clean",
):
    torch.manual_seed(seed)
    model = copy.deepcopy(base_model).to(device)
    lora_params = inject_lora(model, targets=("q_proj", "v_proj", "k_proj", "o_proj"), rank=8, alpha=16.0)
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

            # 1. Exploration: Gruppe aus G Antworten samplen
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

            comps = [tok.decode(gen_ids[i, prompt_len:], skip_special_tokens=True) for i in range(group_size)]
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
                        {"text": (c.strip().splitlines()[0] if c.strip() else ""), "reward": r, "clean_ok": ok, "advantage": a}
                        for c, r, ok, a in zip(comps, rewards, clean_ok, adv_l)
                    ],
                })

            if float(r_std) < 1e-5:
                continue

            # 2. GRPO-Gruppenvorteil ohne Critic-Netz + KL-Bremse
            adv = ((r_t - r_mean) / (r_std + 1e-6)).clamp(-2.0, 2.0)
            comp_ids = gen_ids[:, prompt_len:]
            mask = torch.ones_like(comp_ids, dtype=torch.float32)
            for i in range(group_size):
                eos_pos = (comp_ids[i] == tok.eos_token_id).nonzero(as_tuple=True)[0]
                if len(eos_pos) > 0:
                    mask[i, eos_pos[0] + 1:] = 0.0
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

        if upd % 3 == 0 or upd == num_updates:
            ev = evaluate_model(model, tok, test_set, device, max_new=max_new)
            history.append({"step": upd * prompts_per_update, **ev})
            print(
                f"[{label}] update {upd:2d}/{num_updates} ({time.time()-t0:.0f}s): "
                f"overall_acc={ev['overall_acc']:.1%} (math={ev['math_acc']:.1%}, json={ev['json_acc']:.1%}, fmt={ev['overall_fmt']:.1%})",
                flush=True,
            )

    return {
        "label": label,
        "steps": num_updates * prompts_per_update,
        "num_updates": num_updates,
        "prompts_per_update": prompts_per_update,
        "group_size": group_size,
        "trainable_params": sum(p.numel() for p in lora_params),
        "elapsed_s": round(time.time() - t0, 1),
        "history": history,
        "example_groups": example_groups,
    }


def main():
    device = get_device()
    print(f"Using device: {device}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    base_model.eval()
    total_params = sum(p.numel() for p in base_model.parameters())

    train_set, test_set = build_datasets(seed=42)
    print(f"Datasets: {len(train_set)} train, {len(test_set)} test (20 math + 20 json)", flush=True)

    clean_res = run_grpo(
        base_model, tok, train_set, test_set, device,
        verifier_fn=verify_clean, num_updates=12, prompts_per_update=4, group_size=6, lr=8e-5, kl_beta=0.05, label="rlvr_clean"
    )
    sloppy_res = run_grpo(
        base_model, tok, train_set, test_set, device,
        verifier_fn=verify_sloppy, num_updates=12, prompts_per_update=4, group_size=6, lr=8e-5, kl_beta=0.03, label="proxy_hacking"
    )

    payload = {
        "model_id": MODEL_ID,
        "device": str(device),
        "total_params": total_params,
        "n_train": len(train_set),
        "n_test_math": 20,
        "n_test_json": 20,
        "clean_run": clean_res,
        "sloppy_run": sloppy_res,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved real results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
