import marimo

__generated_with = "0.10.0"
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
    text_in = mo.ui.text_area(
        value="Der Hund beißt den Mann. Der Mann beißt den Hund. Die Bank am Fluß war morsch.",
        label="Eigener Text",
    )
    merges_slider = mo.ui.slider(0, 25, value=8, label="BPE-Merge-Schritte")
    mo.vstack([text_in, merges_slider])
    return merges_slider, text_in


@app.cell
def _(merges_slider, mo, text_in):
    import re
    from collections import Counter

    text = text_in.value or ""
    raw_chunks = re.findall(r" ?[^\W\d_]+|[0-9]| ?[^\s\w]+|\s+", text)
    seqs = [list(ch) for ch in raw_chunks]
    merges = []
    for step in range(merges_slider.value):
        pair_counts = Counter()
        for tok_list in seqs:
            if len(tok_list) == 1 and tok_list[0].isdigit():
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
        for tok_list in seqs:
            out = []
            i = 0
            while i < len(tok_list):
                if i < len(tok_list) - 1 and (tok_list[i], tok_list[i + 1]) == best_pair:
                    out.append(merged)
                    i += 2
                else:
                    out.append(tok_list[i])
                    i += 1
            new_seqs.append(out)
        seqs = new_seqs

    flat = [tok for tok_list in seqs for tok in tok_list]
    fmt_tok = lambda s: s.replace(" ", "·").replace("\n", "↵")
    chips_md = " ".join(f"`{fmt_tok(t)}`" for t in flat)
    merges_md = (
        "\n".join(
            f"- **#{s}:** `{fmt_tok(a)}` + `{fmt_tok(b)}` → `{fmt_tok(m)}` ({c}×)"
            for s, a, b, m, c in merges
        )
        if merges
        else "_Noch keine Verschmelzungen (Regler nach rechts schieben)._"
    )
    saved = round((1 - len(flat) / max(len(text), 1)) * 100) if text else 0
    mo.md(
        f"### Sichtbarer Output · BPE-Ergebnis\n\n"
        f"- **Einzelzeichen:** `{len(text)}` → **BPE-Tokens:** `{len(flat)}` (**−{saved} %**)\n"
        f"- **Token-Chips (`·` = Leerzeichen):** {chips_md}\n\n"
        f"**Angewandte Merge-Schritte ({len(merges)}):**\n{merges_md}"
    )
    return


if __name__ == "__main__":
    app.run()
