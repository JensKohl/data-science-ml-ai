# Tabular AutoResearch (Karpathy's 3-File Pattern for Classical ML)

Standalone, reproducible `uv` example project accompanying **Lecture 12 (*Agentic AI*, Section 7: Level-1 Self-Improvement & Karpathy's `autoresearch`)**, built on the real, openly licensed **UCI Default of Credit Card Clients** dataset (Yeh & Lien, 2009; `30,000` clients, `23` features, `22.12%` default rate, **license `CC BY 4.0`**, DOI [`10.24432/C55S3H`](https://doi.org/10.24432/C55S3H)).

## The Pure 3-File Architecture + Live Logs

| File | Role | Git Status |
|---|---|---|
| **`program.md`** | Human research specification (target metric `val_cost`, contract rules, mandatory live logging to `results.tsv` & `changes.md`) | Versioned (Human) |
| **`prepare.py`** | **Read-only evaluator:** deterministic stratified `60 / 20 / 20` split (`18,000` train / `6,000` val / `6,000` **Hidden Test Vault**), cost metric **`FN = 5 × FP`**, **`PR-AUC`**, and **`estimate_model_size_kb()`** | Versioned (**Read-Only!**) |
| **`train.py`** | Single editable model file (feature engineering, model family, calibration, decision threshold $\tau$; currently holds Champion Episode 2) | Versioned (Agent/Human) |
| **`results.tsv`** | **Live metrics table** updated after every run (including **`model_size_kb`**) | **`.gitignore` (untracked!)** |
| **`changes.md`** | **Live research log** updated after every run (change, rationale, metrics, *KEEP*/*DISCARD*) | **`.gitignore` (untracked!)** |

**Why are `results.tsv` and `changes.md` listed in `.gitignore`?**
When an autonomous research loop runs for one or two hours and rolls back to the previous champion via `git checkout -- train.py` or `git reset --hard` after a `DISCARD`, both live logs remain completely intact. You can track every tested hypothesis and inspect model convergence at any time.

## Asymmetric Cost Metric & Hidden Test Vault

- **Primary target metric (minimize):**
  $$\text{val\_cost} = \frac{5 \cdot \text{FN} + 1 \cdot \text{FP}}{N_{\text{val}}}$$
  A missed credit default (`FN`) weighs five times as much as falsely flagging a reliable payer (`FP`). For calibrated probabilities, the theoretical cost-optimal decision threshold (Lecture 06) is $\tau^* = \frac{1}{1+5} = \frac{1}{6} \approx 0.1667$.
- **Companion diagnostic metrics:** **`PR-AUC`**, `ROC-AUC`, `Brier Score`, and **`model_size_kb`** (serialized model size).
- **Guard against *eval overfitting*:** `train.py` has no access to the `Hidden Test Vault` (`6,000` held-out clients) during the research loop. Only at the very end does the human unlock the vault once via `--unlock-test-vault`.

## Quickstart with `uv`

```bash
cd examples/tabular_autoresearch

# 1. Check dataset & splits (uses local course dataset or downloads directly from UCI)
uv run prepare.py --info

# 2. Run the current train.py (Champion Episode 2) on validation
uv run train.py

# 3. Test your own hypothesis in train.py -> `uv run train.py` -> record immediately in results.tsv & changes.md!

# 4. At the very end of your session: unlock the Hidden Test Vault once
uv run prepare.py --unlock-test-vault
```

## Summary of Our 10-Episode Reference Run

- **Baseline (Episode 0: `LogisticRegression`, $\tau = 0.50$, `2.1 KB`):** `val_cost = 0.85233` (`Test Vault = 0.85117`, `PR-AUC = 0.4978`)
- **Episode 1 (`LogisticRegression`, $\tau^* = 1/6$, `2.1 KB`):** `val_cost = 0.68233` (**KEEP**, `-19.9%` from the cost threshold alone!)
- **Episode 2 (`HistGradientBoostingClassifier`, $\tau^* = 1/6$, `241.6 KB`):** **`val_cost = 0.53400`** (**KEEP**, **Champion** across all 10 episodes, `PR-AUC = 0.5530`)
- **Episodes 3–10 (`8× DISCARD`):** Calibration trap `class_weight="balanced"` (Ep. 3: `0.69550`, `Brier = 0.1765`), `RandomForest` (`14,974.0 KB` = `62×` larger, Ep. 4: `0.53950`), `+12` domain features (Ep. 5: `0.54700`), overfitting with deeper trees (Ep. 6: `566.6 KB`, `0.54433`), stronger regularization (Ep. 7: `0.54533`), category cleanup (Ep. 8: `0.53717`), 5-fold sigmoid calibration (Ep. 9: `1,469.6 KB`, best `PR-AUC 0.5582` / `Brier 0.1337`, `val_cost 0.53667`), and a 5-seed HGB ensemble (Ep. 10: `1,766.5 KB`, `0.54117`).
- **One-time unlock of the `Hidden Test Vault` (Champion Episode 2):** **`test_cost = 0.57717`** (`-32.2%` vs. baseline `0.85117`, `PR-AUC = 0.5476`, `ROC-AUC = 0.7757`, generalization gap `+0.04317`).

## Licenses
- **Example project code:** `GPL-3.0-or-later`
- **Dataset:** *UCI Default of Credit Card Clients* (I-Cheng Yeh & Che-Hui Lien, 2009 / UCI ID 350, `CC BY 4.0`, DOI `10.24432/C55S3H`)
