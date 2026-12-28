import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # Interaktive BPE-Freitext-Werkstatt (Vorlesung 10)
        Geben Sie einen beliebigen Text ein und beobachten Sie Schritt für Schritt, wie **Byte-Pair Encoding (BPE)**
        häufige Nachbarpaare zu Subword-Tokens verschmilzt.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    PRESETS = {
        "Reihenfolge & Bank (Standard)": "Der Hund beißt den Mann. Der Mann beißt den Hund. Die Bank am Fluß war morsch.",
        "Kompositum (DE)": "Donaudampfschifffahrtsgesellschaft und Donaudampfschifffahrt",
        "Dickens (EN)": "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of",
        "Zahlen (Split)": "123456789 + 987654321 = 1111111110",
    }
    preset_dd = mo.ui.dropdown(
        options=list(PRESETS.keys()),
        value="Reihenfolge & Bank (Standard)",
        label="Beispieltext",
    )
    split_digits = mo.ui.checkbox(value=True, label="Ziffern einzeln halten (wie Qwen3)")
    get_step, set_step = mo.state(8)
    return PRESETS, get_step, preset_dd, set_step, split_digits


@app.cell
def _(PRESETS, mo, preset_dd, split_digits):
    text_in = mo.ui.text_area(value=PRESETS[preset_dd.value], label="Eigener Text")
    mo.vstack([mo.hstack([preset_dd, split_digits]), text_in])
    return (text_in,)


@app.cell
def _(get_step, mo, set_step, split_digits, text_in):
    import re
    from collections import Counter

    def run_bpe(text: str, max_steps: int, keep_digits_single: bool):
        pat = (
            r" ?[^\W\d_]+|[0-9]| ?[^\s\w]+|\s+"
            if keep_digits_single
            else r" ?[^\W\d_]+| ?[0-9]+| ?[^\s\w]+|\s+"
        )
        raw_chunks = re.findall(pat, text)
        seqs = [
            (keep_digits_single and len(ch) == 1 and ch.isdigit(), list(ch))
            for ch in raw_chunks
        ]
        merges = []
        for step in range(max_steps):
            pair_counts = Counter()
            for locked, tok_list in seqs:
                if locked:
                    continue
                for i in range(len(tok_list) - 1):
                    pair_counts[(tok_list[i], tok_list[i + 1])] += 1
            if not pair_counts:
                break
            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break
            merged = best_pair[0] + best_pair[1]
            merges.append((step + 1, best_pair[0], best_pair[1], merged, best_count))
            new_seqs = []
            for locked, tok_list in seqs:
                if locked:
                    new_seqs.append((True, tok_list))
                    continue
                out = []
                i = 0
                while i < len(tok_list):
                    if i < len(tok_list) - 1 and (tok_list[i], tok_list[i + 1]) == best_pair:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(tok_list[i])
                        i += 1
                new_seqs.append((False, out))
            seqs = new_seqs
        flat = [tok for _, tok_list in seqs for tok in tok_list]
        return flat, merges

    text = text_in.value or ""
    _, full_merges = run_bpe(text, 35, split_digits.value)
    max_m = len(full_merges)
    cur_step = max(0, min(get_step(), max_m))

    btn_start = mo.ui.button(label="⏮ 0", on_click=lambda _: set_step(0))
    btn_prev = mo.ui.button(label="◀ −1", on_click=lambda _: set_step(max(0, cur_step - 1)))
    btn_next = mo.ui.button(label="▶ +1", on_click=lambda _: set_step(min(max_m, cur_step + 1)))
    btn_end = mo.ui.button(label="⏭ Ende", on_click=lambda _: set_step(max_m))
    merges_slider = mo.ui.slider(
        0,
        max(1, max_m),
        value=cur_step,
        label=f"BPE-Merge-Schritte ({cur_step} / {max_m})",
        on_change=lambda v: set_step(int(v)),
    )

    flat, merges = run_bpe(text, cur_step, split_digits.value)
    fmt_tok = lambda s: s.replace(" ", "·").replace("\n", "↵")
    chips_md = " ".join(f"`{fmt_tok(t)}`" for t in flat)
    merges_md = (
        "\n".join(
            f"- **#{s}:** `{fmt_tok(a)}` + `{fmt_tok(b)}` → `{fmt_tok(m)}` ({c}×)"
            for s, a, b, m, c in merges
        )
        if merges
        else "_Noch keine Verschmelzungen (Regler nach rechts schieben oder „▶ +1“ klicken)._"
    )
    saved = round((1 - len(flat) / max(len(text), 1)) * 100) if text else 0
    mo.vstack(
        [
            mo.hstack([merges_slider, btn_start, btn_prev, btn_next, btn_end]),
            mo.md(
                f"### Sichtbarer Output · BPE-Ergebnis\n\n"
                f"- **Einzelzeichen:** {len(text)} → **BPE-Tokens:** {len(flat)} (**−{saved} %**)\n"
                f"- **Token-Chips (`·` = Leerzeichen):** {chips_md}\n\n"
                f"**Angewandte Merge-Schritte ({len(merges)} / {max_m}):**\n{merges_md}"
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
