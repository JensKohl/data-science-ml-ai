# Research Specification (`program.md`): Tabular AutoResearch

> **Inspiration:** Andrej Karpathy's 3-file `autoresearch` architecture (Lecture 12, Section 7), adapted to classical tabular machine learning (Lectures 05 & 06) on the real, openly licensed **UCI Default of Credit Card Clients** dataset (Yeh & Lien, 2009; `30,000` clients, `CC BY 4.0`, DOI `10.24432/C55S3H`).

---

## 1. Your Role & Target Metric

You act as an autonomous ML research agent. Your goal is to build the most cost-effective, well-calibrated, and compact predictive model possible on the credit default dataset.

- **Primary target metric (minimize!):** **`val_cost`**, the mean asymmetric error cost per client on the validation set (`6,000` clients):
  $$\text{val\_cost} = \frac{5 \cdot \text{FN} + 1 \cdot \text{FP}}{N_{\text{val}}}$$
  - A **missed credit default (`FN`)** costs **`5` cost units**.
  - A **false rejection or manual review of a reliable payer (`FP`)** costs **`1` cost unit**.
  - By the cost-threshold formula from **Lecture 06**, the theoretically optimal decision threshold for calibrated probabilities is:
    $$\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{1}{1 + 5} = \frac{1}{6} \approx 0.1667$$
- **Companion diagnostic metrics:** **`val_pr_auc`** (*Average Precision / PR-AUC*, maximize), `val_roc_auc`, `brier` score, and **`model_size_kb`** (serialized model size in KB via `prepare.estimate_model_size_kb(...)`).

---

## 2. Hard Rules (Contract) & Live Logging

1. **Only `train.py` may be edited.**
   All ideas (feature engineering, model family, regularization, hyperparameters, probability calibration, decision threshold $\tau$) belong exclusively in `train.py`.
2. **`prepare.py` is strictly read-only.**
   The data split (`60%` train = `18,000` / `20%` val = `6,000` / `20%` Hidden Test Vault = `6,000`) and the cost function must never be modified.
3. **The `Hidden Test Vault` is off-limits during the research loop.**
   During your experimentation loop, you only see `Train` and the validation metrics on `Val`. Only at the very end of the entire session does the human unlock the vault once via `uv run prepare.py --unlock-test-vault` to expose true *eval overfitting*.
4. **Time budget & reproducibility:**
   Every run of `uv run train.py` must stay under `30 seconds` on a standard CPU, be deterministic (`random_state=42`), and always print `model_size_kb` alongside `val_cost`, `val_pr_auc`, `roc_auc`, `brier`, `FN`, `FP`, and `tau`.
5. **Immediate live logging after EVERY single iteration (in BOTH `results.tsv` and `changes.md`):**
   Because a human often leaves an autonomous research loop running unattended for one to two hours and wants to monitor convergence live at any time, **both log files must be updated immediately after EVERY single run (both `KEEP` and `DISCARD`)**:
   - **`results.tsv` (append one new row):** Must contain the columns
     `episode	decision	val_cost	val_pr_auc	val_roc_auc	brier	tau	fn	fp	model_size_kb	elapsed_s	summary`
   - **`changes.md` (append one new episode entry):** Clearly and concisely explains for human readers:
     1. **What was concretely changed in `train.py`**,
     2. **Rationale / hypothesis** explaining why the change should improve the metric,
     3. **Measured metrics** (including `val_cost`, `val_pr_auc`, `brier`, and `model_size_kb`),
     4. **Decision (`KEEP` or `DISCARD`) and domain takeaway** (what do we learn for the next episode?).
6. **Git independence of the logs (preventing data loss on revert):**
   Both **`results.tsv`** and **`changes.md`** are listed in `.gitignore` and must **never be committed to Git**. When an episode ends with **`DISCARD`** and the agent resets `train.py` via `git checkout -- train.py` or `git reset --hard` back to the last champion, both live logs remain completely intact.
7. **Strict Keep/Discard discipline:**
   - Start with the unmodified baseline (`uv run train.py`, Episode 0) and record the result immediately in `results.tsv` and `changes.md`.
   - Formulate exactly **one** clear, well-reasoned hypothesis per iteration.
   - If `val_cost` strictly drops below the current best value → **KEEP** (keep the change in `train.py`, new champion).
   - If `val_cost` increases or stays the same → **DISCARD** (immediately roll `train.py` back to the previous champion; `results.tsv` and `changes.md` keep the entry!).

---

## 3. Promising Research Directions for `train.py`

- **Cost-optimal threshold instead of rigid `0.50`:** The baseline naively uses $\tau = 0.50$. Simply switching to the cost threshold $\tau^* = 1/6 \approx 0.1667$ (or selecting $\tau$ purely on `X_train` via out-of-fold CV) lowers `val_cost` substantially.
- **Domain feature engineering (without leakage!):**
  - Credit card utilization (`BILL_AMT1 / LIMIT_BAL`, mean and maximum across 6 months),
  - Repayment ratio (`PAY_AMT1 / (BILL_AMT1 + 1)`),
  - Delinquency aggregates (`max`, `sum`, count of late months across `PAY_0..PAY_6`, delinquency trend),
  - Cleaning undocumented category codes (`EDUCATION` `0, 5, 6 → 4`; `MARRIAGE` `0 → 3`).
- **Model families & model size (`model_size_kb`):** Deliberately compare lean linear models (`~1 KB`), compact `HistGradientBoostingClassifier` models (`~500 KB`), and large `RandomForest` / `ExtraTrees` ensembles (`10–30 MB`) in terms of cost, runtime, and memory footprint.
- **Probability calibration:** Following **Lecture 06** (van den Goorbergh et al., 2022), verify why artificial class balancing (`class_weight="balanced"`) distorts probabilities and how unbalanced models or `CalibratedClassifierCV` (sigmoid / isotonic) perform at the cost threshold $\tau^*$.
