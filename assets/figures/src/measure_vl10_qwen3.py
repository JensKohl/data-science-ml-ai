"""Real PyTorch measurements on Qwen/Qwen3-0.6B-Base and Qwen/Qwen3-0.6B for Vorlesung 10.

Exports deterministic, real measurements (tokenization across GPT-2 / GPT-4o / Qwen3,
raw next-token logits & probabilities for 7 world-literature classics + 1 open German control,
real self-attention matrices, and Base vs. Instruct vs. Thinking outputs) into
assets/figures/src/vl10_qwen3_data.json so all figure and browser-explorer scripts run offline.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import tiktoken
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_PATH = Path(__file__).resolve().parent / "vl10_qwen3_data.json"


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


SENTENCES = [
    {
        "id": "kafka_verwandlung",
        "lang": "DE",
        "author": "Franz Kafka (1915)",
        "work": "Die Verwandlung",
        "prompt": "Als Gregor Samsa eines Morgens aus unruhigen Träumen erwachte, fand er sich in seinem Bett zu einem ungeheueren",
        "expected": "Ungeziefer",
        "category": "classic",
    },
    {
        "id": "kafka_prozess",
        "lang": "DE",
        "author": "Franz Kafka (1925)",
        "work": "Der Proceß",
        "prompt": "Jemand mußte Josef K. verleumdet haben, denn ohne daß er etwas Böses getan hätte, wurde er eines Morgens",
        "expected": "verhaftet",
        "category": "classic",
    },
    {
        "id": "goethe_faust",
        "lang": "DE",
        "author": "J. W. von Goethe (1808)",
        "work": "Faust I",
        "prompt": "Habe nun, ach! Philosophie, Juristerei und Medizin, und leider auch",
        "expected": "Theologie",
        "category": "classic",
    },
    {
        "id": "shakespeare_hamlet",
        "lang": "EN",
        "author": "William Shakespeare (~1600)",
        "work": "Hamlet",
        "prompt": "To be, or not to be, that is the",
        "expected": "question",
        "category": "classic",
    },
    {
        "id": "dickens_two_cities",
        "lang": "EN",
        "author": "Charles Dickens (1859)",
        "work": "A Tale of Two Cities",
        "prompt": "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of",
        "expected": "foolishness",
        "category": "classic",
    },
    {
        "id": "cervantes_quijote",
        "lang": "ES",
        "author": "Miguel de Cervantes (1605)",
        "work": "Don Quijote",
        "prompt": "En un lugar de la Mancha, de cuyo nombre no quiero",
        "expected": "acordarme",
        "category": "classic",
    },
    {
        "id": "three_kingdoms",
        "lang": "ZH",
        "author": "Luo Guanzhong (14. Jh.)",
        "work": "Die Geschichte der Drei Reiche",
        "prompt": "话说天下大势，分久必合，合久必",
        "expected": "分",
        "category": "classic",
    },
    {
        "id": "control_kaffee",
        "lang": "DE",
        "author": "Kontrollsatz (offen)",
        "work": "Neuer Alltagssatz (nicht memorierbar)",
        "prompt": "Am ersten Tag im neuen Job war ich so nervös, daß ich aus Versehen meinen Kaffee über den",
        "expected": "(offen: Laptop / Tisch / Chef ...)",
        "category": "control",
    },
]

PARALLEL_TEXTS = [
    {"lang": "EN", "label": "Englisch", "text": "Artificial intelligence transforms university education and research."},
    {"lang": "DE", "label": "Deutsch", "text": "Künstliche Intelligenz verändert Hochschulbildung und Forschung."},
    {"lang": "ES", "label": "Spanisch", "text": "La inteligencia artificial transforma la educación universitaria y la investigación."},
    {"lang": "ZH", "label": "Chinesisch", "text": "人工智能正在改变高等教育和科学研究。"},
    {"lang": "DE-Kompositum", "label": "Kompositum", "text": "Donaudampfschifffahrtsgesellschaft"},
    {"lang": "Zahlen", "label": "Zahlenfolge", "text": "123456789 + 987654321 = 1111111110"},
]

ATTENTION_PROBES = [
    {
        "id": "bank_fluss",
        "title": "Mehrdeutigkeit: Bank am Fluß",
        "text": "Die Bank am Fluß war morsch, deshalb setzten wir uns nicht auf sie.",
        "focus_words": ["Fluß", "morsch", "Bank"],
    },
    {
        "id": "bank_kredit",
        "title": "Mehrdeutigkeit: Bank lehnt Kredit ab",
        "text": "Die Bank lehnte den Kredit ab, deshalb wechselten wir das Konto.",
        "focus_words": ["Kredit", "Konto", "Bank"],
    },
    {
        "id": "dickens_parallel",
        "title": "Parallelismus: Dickens (wisdom → foolishness)",
        "text": "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of",
        "focus_words": ["wisdom", "worst", "best"],
    },
    {
        "id": "kafka_prozess_attn",
        "title": "Fernbezug: Kafka (Der Proceß)",
        "text": "Jemand mußte Josef K. verleumdet haben, denn ohne daß er etwas Böses getan hätte, wurde er eines Morgens",
        "focus_words": ["verleumdet", "wurde", "Morgens"],
    },
    {
        "id": "three_kingdoms_attn",
        "title": "Spiegelmuster: Three Kingdoms (分久必合，合久必)",
        "text": "话说天下大势，分久必合，合久必",
        "focus_words": ["分", "合"],
    },
]


def decode_tiktoken_pieces(enc: tiktoken.Encoding, text: str) -> list[str]:
    ids = enc.encode(text)
    pieces = []
    for tid in ids:
        raw = enc.decode_single_token_bytes(tid)
        try:
            s = raw.decode("utf-8")
        except UnicodeDecodeError:
            s = f"<{raw.hex()}>"
        pieces.append(s)
    return pieces


def decode_hf_pieces(tokenizer, text: str) -> tuple[list[int], list[str]]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in ids]
    return ids, pieces


def top_next_tokens(model, tokenizer, device: torch.device, prompt: str, k: int = 16) -> dict:
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=input_ids)
        logits = out.logits[0, -1, :].float().cpu()
    probs_t1 = torch.softmax(logits, dim=-1)
    top_vals, top_idx = torch.topk(logits, k=k)
    top_probs = probs_t1[top_idx]
    items = []
    for tid, lgt, prb in zip(top_idx.tolist(), top_vals.tolist(), top_probs.tolist()):
        tok_str = tokenizer.decode([tid], skip_special_tokens=False)
        items.append({
            "token_id": tid,
            "token": tok_str,
            "logit": round(float(lgt), 4),
            "prob_t1": round(float(prb), 6),
        })
    # Entropy of full distribution (in bits)
    log_probs = torch.log_softmax(logits, dim=-1)
    entropy_bits = float(-(probs_t1 * log_probs).sum().item() / math.log(2))
    return {
        "n_prompt_tokens": len(ids),
        "entropy_bits": round(entropy_bits, 3),
        "top_tokens": items,
    }


def extract_attention_probe(model, tokenizer, device: torch.device, probe: dict) -> dict:
    ids, pieces = decode_hf_pieces(tokenizer, probe["text"])
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=input_ids, output_attentions=True)
    # out.attentions: tuple of num_layers tensors, each (1, num_heads, seq_len, seq_len)
    n_layers = len(out.attentions)
    n_heads = out.attentions[0].shape[1]
    seq_len = len(ids)

    # Compute mean attention across middle-to-late layers (layers 12..23) and find
    # the head where the last token places highest attention on non-first content tokens
    # (excluding token 0 attention sink for head discovery, while still returning full true matrix).
    target_indices = [
        i for i, p in enumerate(pieces)
        if any(fw.lower() in p.lower() for fw in probe["focus_words"]) and i > 0
    ]
    best_score = -1.0
    best_lh = (n_layers // 2, 0)
    for l_idx in range(4, n_layers - 2):
        att = out.attentions[l_idx][0].float().cpu().numpy()  # (H, T, T)
        for h_idx in range(n_heads):
            last_row = att[h_idx, -1, :]
            if target_indices:
                score = float(sum(last_row[i] for i in target_indices))
            else:
                score = float(last_row[1:-1].max()) if seq_len > 2 else 0.0
            if score > best_score:
                best_score = score
                best_lh = (l_idx, h_idx)

    best_l, best_h = best_lh
    best_mat = out.attentions[best_l][0, best_h].float().cpu().numpy()

    # Also compute average across all heads in a middle layer (layer 14) and late layer (layer 22)
    mid_avg = out.attentions[14][0].float().cpu().numpy().mean(axis=0)
    late_avg = out.attentions[22][0].float().cpu().numpy().mean(axis=0)

    return {
        "id": probe["id"],
        "title": probe["title"],
        "text": probe["text"],
        "tokens": pieces,
        "best_layer": int(best_l + 1),  # 1-based for human display
        "best_head": int(best_h + 1),
        "best_focus_score": round(best_score, 4),
        "best_matrix": [[round(float(v), 4) for v in row] for row in best_mat],
        "mid_layer_avg": [[round(float(v), 4) for v in row] for row in mid_avg],
        "late_layer_avg": [[round(float(v), 4) for v in row] for row in late_avg],
    }


def main() -> None:
    t0 = time.time()
    device = select_device()
    print(f"Device: {device}")

    enc_gpt2 = tiktoken.get_encoding("r50k_base")
    enc_gpt4o = tiktoken.get_encoding("o200k_base")

    base_name = "Qwen/Qwen3-0.6B-Base"
    inst_name = "Qwen/Qwen3-0.6B"

    print(f"Loading tokenizer & base model: {base_name} ...")
    tok = AutoTokenizer.from_pretrained(base_name)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_name,
        dtype=torch.float32,
        attn_implementation="eager",
    ).to(device)
    base_model.eval()

    cfg = base_model.config
    total_params = sum(p.numel() for p in base_model.parameters())
    emb_params = base_model.model.embed_tokens.weight.numel()
    arch_info = {
        "model_base": base_name,
        "model_instruct": inst_name,
        "license": "Apache-2.0",
        "device_used": str(device),
        "total_params": int(total_params),
        "embedding_params": int(emb_params),
        "non_embedding_params": int(total_params - emb_params),
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "hidden_size": int(cfg.hidden_size),
        "intermediate_size": int(cfg.intermediate_size),
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_key_value_heads": int(cfg.num_key_value_heads),
        "head_dim": int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)),
        "vocab_size": int(cfg.vocab_size),
        "max_position_embeddings": int(cfg.max_position_embeddings),
        "tie_word_embeddings": bool(cfg.tie_word_embeddings),
        "hidden_act": str(cfg.hidden_act),
        "rms_norm_eps": float(cfg.rms_norm_eps),
        "rope_theta": float(getattr(cfg, "rope_theta", 1000000.0)),
    }
    print("Architecture verified:", json.dumps(arch_info, indent=2))

    # 1. Measure all 8 sentences: tokenization + next-token logits on Base model
    sentence_results = []
    for item in SENTENCES:
        text = item["prompt"]
        gpt2_p = decode_tiktoken_pieces(enc_gpt2, text)
        gpt4o_p = decode_tiktoken_pieces(enc_gpt4o, text)
        _, qwen_p = decode_hf_pieces(tok, text)
        next_info = top_next_tokens(base_model, tok, device, text, k=16)

        # Also check exact greedy continuation (6 tokens) from Base model
        ids = tok.encode(text, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            gen = base_model.generate(
                inp, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id
            )
        cont = tok.decode(gen[0, len(ids):], skip_special_tokens=True)

        rec = {
            **item,
            "n_chars": len(text),
            "n_words_ws": len(text.split()),
            "gpt2_n_tokens": len(gpt2_p),
            "gpt2_tokens": gpt2_p,
            "gpt4o_n_tokens": len(gpt4o_p),
            "gpt4o_tokens": gpt4o_p,
            "qwen3_n_tokens": len(qwen_p),
            "qwen3_tokens": qwen_p,
            "base_next": next_info,
            "base_greedy_continuation": cont,
        }
        sentence_results.append(rec)
        top1 = next_info["top_tokens"][0]
        print(
            f"  [{item['id']}] GPT2={len(gpt2_p)} GPT4o={len(gpt4o_p)} Qwen3={len(qwen_p)} | "
            f"Top1={top1['token']!r} ({top1['prob_t1']*100:.1f}%) | H={next_info['entropy_bits']} bits | cont={cont!r}"
        )

    # 2. Measure parallel cross-language sentences
    parallel_results = []
    for item in PARALLEL_TEXTS:
        text = item["text"]
        gpt2_p = decode_tiktoken_pieces(enc_gpt2, text)
        gpt4o_p = decode_tiktoken_pieces(enc_gpt4o, text)
        _, qwen_p = decode_hf_pieces(tok, text)
        parallel_results.append({
            **item,
            "n_chars": len(text),
            "gpt2_n_tokens": len(gpt2_p),
            "gpt2_tokens": gpt2_p,
            "gpt4o_n_tokens": len(gpt4o_p),
            "gpt4o_tokens": gpt4o_p,
            "qwen3_n_tokens": len(qwen_p),
            "qwen3_tokens": qwen_p,
        })
        print(f"  [parallel {item['lang']}] GPT2={len(gpt2_p)} GPT4o={len(gpt4o_p)} Qwen3={len(qwen_p)}")

    # 3. Extract real attention probes from Base model
    print("Extracting real attention matrices...")
    attention_results = []
    for probe in ATTENTION_PROBES:
        res = extract_attention_probe(base_model, tok, device, probe)
        attention_results.append(res)
        print(f"  [attn {probe['id']}] best=L{res['best_layer']}/H{res['best_head']} score={res['best_focus_score']}")

    # 4. Pre-Training vs. Post-Training comparison prompt
    compare_prompt = "Erkläre in zwei Sätzen, was Overfitting im Machine Learning ist."
    ids_cmp = tok.encode(compare_prompt, add_special_tokens=False)
    inp_cmp = torch.tensor([ids_cmp], dtype=torch.long, device=device)
    with torch.no_grad():
        gen_base = base_model.generate(
            inp_cmp, max_new_tokens=70, do_sample=False, pad_token_id=tok.eos_token_id
        )
    base_output = tok.decode(gen_base[0, len(ids_cmp):], skip_special_tokens=True).strip()
    print("\nBase output:\n", base_output)

    # Free base model before loading Instruct model
    del base_model
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"\nLoading Instruct/Thinking model: {inst_name} ...")
    inst_tok = AutoTokenizer.from_pretrained(inst_name)
    inst_model = AutoModelForCausalLM.from_pretrained(
        inst_name,
        dtype=torch.float32,
    ).to(device)
    inst_model.eval()

    # Non-thinking mode
    msgs = [{"role": "user", "content": compare_prompt}]
    text_no_think = inst_tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inp_nt = inst_tok([text_no_think], return_tensors="pt").to(device)
    with torch.no_grad():
        gen_nt = inst_model.generate(
            **inp_nt, max_new_tokens=90, do_sample=False, pad_token_id=inst_tok.eos_token_id
        )
    instruct_no_think = inst_tok.decode(
        gen_nt[0, inp_nt["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()
    print("\nInstruct (Non-Thinking) output:\n", instruct_no_think)

    # Thinking mode
    text_think = inst_tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    inp_th = inst_tok([text_think], return_tensors="pt").to(device)
    with torch.no_grad():
        gen_th = inst_model.generate(
            **inp_th, max_new_tokens=220, do_sample=False, pad_token_id=inst_tok.eos_token_id
        )
    instruct_think = inst_tok.decode(
        gen_th[0, inp_th["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()
    print("\nInstruct (Thinking) output:\n", instruct_think)

    # Also measure temperature sampling examples on control_kaffee with fixed seeds
    ctrl_prompt = SENTENCES[-1]["prompt"]
    ctrl_ids = inst_tok.encode(ctrl_prompt, add_special_tokens=False)
    ctrl_inp = torch.tensor([ctrl_ids], dtype=torch.long, device=device)
    # Wait: let's keep base logits for control_kaffee (already recorded), and also record instruct next-token logits for completeness
    inst_control_next = top_next_tokens(inst_model, inst_tok, device, ctrl_prompt, k=12)

    payload = {
        "architecture": arch_info,
        "sentences": sentence_results,
        "parallel_texts": parallel_results,
        "attention_probes": attention_results,
        "base_vs_instruct": {
            "prompt": compare_prompt,
            "base_output": base_output,
            "instruct_non_thinking": instruct_no_think,
            "instruct_thinking": instruct_think,
        },
        "instruct_control_next": inst_control_next,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
