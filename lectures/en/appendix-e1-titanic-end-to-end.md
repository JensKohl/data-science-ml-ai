---
id: "E1"
order: 18
act: 5
title: "Case Study E1: Classical ML End-to-End (Titanic)"
subtitle: "From Target Leakage Diagnosis Through Leakage-Free Pipelines to Error Analysis & XAI"
leitfrage: "How do you execute a classical tabular ML project step by step, cleanly, reproducibly, and without leakage, from raw data to error analysis?"
duration: "Case Study (~15 min)"
hasSlides: false
status: "ready"
---

## Overview and Relevance

Lectures [02](/en/02-data-science-fundamentals/) through [06](/en/06-model-evaluation/) and [09](/en/09-explainable-ai-fairness/) cover each individual tool (EDA, feature engineering, baselines, tree ensembles, evaluation, data leakage, and XAI) in depth on separate datasets. This appendix brings the **entire classical ML workflow together as one cohesive pipeline** on a compact, world-famous historical dataset: the complete passenger list of the **RMS Titanic** (1,309 passengers excluding crew, 14 columns; Dawson [@dawson1995titanic]).

Why is this classic case study worth revisiting despite its familiarity? Because those exact 1,309 rows pack **four core lessons of the entire course** into a minimal footprint:

1. **Spotting hidden target leakage (`boat` & `body`):** The full `titanic3` dataset contains two post-hoc columns; the lifeboat column `boat` alone is enough to produce a completely worthless 96.6% spurious accuracy.
2. **Domain feature engineering without cross-row leakage:** Extracting the courtesy title (`title`) from `name` cleanly separates boys (`Master`) from adult men (`Mr`).
3. **Rudin's principle on small tables [@rudin2019stop]:** A lean, fully interpretable Logistic Regression nearly matches the performance of complex tree ensembles.
4. **Subgroup error analysis & XAI:** Behind a global accuracy of 85.1% lie starkly unequal error rates across passenger groups.

> **Reproducible `uv` & Colab Notebook:** All steps and metrics in this chapter come from the directly executable companion notebook ([Exercise `.ipynb`](/notebooks/en/exercises/e1_titanic_end_to_end.ipynb) · [Exercise in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/exercises/e1_titanic_end_to_end.ipynb) · [Solution `.ipynb`](/notebooks/en/solutions/e1_titanic_end_to_end_solution.ipynb) · [Solution in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/solutions/e1_titanic_end_to_end_solution.ipynb); dataset locally at `datasets/titanic3.csv`).
> **Source & License Note:** Historical passenger data (*Encyclopedia Titanica* / Vanderbilt Biostatistics `titanic3.csv`, documented in Dawson [@dawson1995titanic]; historical facts in the public domain, public teaching dataset). Notebook code licensed under `GPL-3.0-or-later`.

---

## 1. Problem Formulation, Raw Data & the Target-Leakage Trap

**Problem formulation:** Using only information known **before the departure** of the *RMS Titanic* (passenger class, sex, age, family aboard, ticket fare, port of embarkation, cabin assignment), how accurately can we predict whether a passenger survived (`survived ∈ {0, 1}`), and which factors explain the remaining errors?

A first inspection (`df.shape`, `df.isna().sum()`) of `datasets/titanic3.csv` reveals:
- **1,309 passengers**, consisting of **500 survivors (38.2%)** and **809 fatalities (61.8%)**.
- **Missing values:** `cabin` (1,014 missing, predominantly 2nd and 3rd class), `home.dest` (564), `age` (263), `embarked` (2), `fare` (1).
- **Critical post-hoc columns:** `boat` (823 missing = lifeboat number) and `body` (1,188 missing = identification number of a recovered body).

Figure 1 already reveals the two strongest relationships across sex, passenger class, and age before training a single model:

![Exploratory Data Analysis of the Titanic dataset: survival rate by sex and passenger class as well as age distribution](/figures/en/anhang-e1-titanic-eda.png)

*Figure 1: Exploratory Data Analysis on `datasets/titanic3.csv` (1,309 passengers). Left: survival rate by sex and passenger class with sample sizes (1st-class women: 96.5% vs. 2nd/3rd-class men: ~15%). Right: age distribution of survivors and fatalities showing disproportionate rescue of young children. Own illustration adapted from Dawson [@dawson1995titanic].*

**Empirical leakage experiment:** If you accidentally leave `has_boat = df["boat"].notna()` as a feature in the model, even a simple Logistic Regression jumps to **96.6% test accuracy** and **ROC-AUC = 0.988**! From a domain perspective, this model is completely useless: anyone with a lifeboat number almost certainly survived, and that column is recorded only *after* the event (**Target Leakage**, cf. [Lecture 06](/en/06-model-evaluation/) [@kaufman2012leakage; @kapoor2023leakage]). We therefore drop `boat` and `body` immediately, along with free-text identifiers (`ticket`, `home.dest`).

---

## 2. Row-Wise Feature Engineering & Leakage-Free `Pipeline`

Before splitting the data, you may apply **strictly row-wise** transformations that compute no statistics across other passengers:

1. **`title` from `name`:** A regular expression extracts the honorific (`Mr`, `Miss`, `Mrs`, `Master`; French and rare variants are mapped to `Miss`/`Mrs` or `Rare`).
2. **`family_size = sibsp + parch + 1`** and **`is_alone = (family_size == 1)`:** Combines siblings/spouses and parents/children into a clear travel-party size.
3. **`has_cabin = cabin.notna()`:** Rather than blindly discarding the 77.5%-empty `cabin` column, this binary indicator records whether a documented cabin existed at all (a strong wealth and deck indicator).

Next, we freeze a **stratified 80/20 split** (**1,047 training** and **262 unseen test passengers**, `random_state = 42`). All data-dependent steps (median imputation for `age`/`fare`, mode imputation for `embarked`, `StandardScaler` for the linear model, `OneHotEncoder(handle_unknown="ignore")`) run strictly inside a `scikit-learn` `Pipeline` with `ColumnTransformer` [@pedregosa2011sklearn]:

```python
pre_linear = ColumnTransformer([
    (
        "num",
        Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]),
        num_cols,
    ),
    (
        "cat",
        Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]),
        cat_cols,
    ),
])
```

This guarantees that each of the five cross-validation folds estimates its imputation medians and scaling parameters exclusively on its own training split.

---

## 3. Systematic Model Comparison (Baseline to Gradient Boosting)

All four model stages are first compared via **5-Fold Stratified Cross-Validation (CV)** on the 1,047 training passengers and only afterward evaluated on the untouched **test vault (262 passengers)** at decision threshold $\tau = 0.50$:

| Model Stage | 5-Fold CV ROC-AUC | Test Accuracy | Test ROC-AUC | Test PR-AUC | Test F1 | Brier Score |
|---|---:|---:|---:|---:|---:|---:|
| **0. Baseline (`DummyClassifier`)** | 0.500&nbsp;±&nbsp;0.000 | 61.8% | 0.500 | 0.382 | 0.000 | 0.382 |
| **1. Logistic Regression (Glass-Box)** | 0.848&nbsp;±&nbsp;0.008 | 84.4% | 0.883 | 0.847 | 0.794 | 0.125 |
| **2. Random Forest (`max_depth=7`)** | **0.852&nbsp;±&nbsp;0.013** | **85.1%** | **0.894** | **0.872** | **0.800** | **0.119** |
| **3. Gradient Boosting (HistGradientBoosting)** | 0.847&nbsp;±&nbsp;0.009 | 81.7% | **0.894** | 0.845 | 0.750 | 0.123 |

**Three key takeaways from these real measurements:**

1. **No context without a baseline:** Even a trivial model that always predicts "did not survive" reaches 61.8% accuracy (with F1 = 0.000).
2. **On small tables, regularization beats blind complexity:** The depth-limited **Random Forest** (`n_estimators=300, max_depth=7, min_samples_leaf=4`) achieves the highest 5-fold CV score (0.852), the highest test accuracy (85.1%), the best PR-AUC (0.872), and the lowest Brier score (0.119, meaning the best-calibrated probabilities).
3. **Glass-box almost tied:** The fully interpretable **Logistic Regression** trails the Random Forest by just 0.7 percentage points at 84.4% accuracy and 0.883 ROC-AUC. It is precisely for settings like this that Cynthia Rudin [@rudin2019stop] (cf. [Lecture 09](/en/09-explainable-ai-fairness/)) advises weighing a tiny performance gain critically against full transparency.

---

## 4. Subgroup Error Analysis & XAI Check

A global accuracy of 85.1% (Random Forest confusion matrix on the 262 test passengers: **TN = 145**, **FP = 17**, **FN = 22**, **TP = 78**, for 39 errors in total) does not yet reveal *where* the model goes wrong. Breaking errors down by **`sex × pclass`** exposes a remarkably sharp pattern:

| Subgroup (`sex × pclass`) | Test Cases $n$ | Actual Survival Rate | Error Rate (Random Forest) | False Positives (FP) | False Negatives (FN) |
|---|---:|---:|---:|---:|---:|
| Women, 1st Class | 34 | 94.1% | 5.9% | 2 | 0 |
| Women, 2nd Class | 22 | 100.0% | **0.0%** | 0 | 0 |
| **Women, 3rd Class** | **38** | **44.7%** | **31.6%** | **12** | 0 |
| **Men, 1st Class** | **40** | **35.0%** | **32.5%** | 1 | **12** |
| Men, 2nd Class | 35 | 11.4% | 2.9% | 0 | 1 |
| Men, 3rd Class | 93 | 11.8% | 11.8% | 2 | 9 |

**Interpretation:** Just two socio-historically ambiguous groups account for **25 of the 39 total errors (64.1%)**: **women in 3rd class** (12 errors: the model consistently predicts survival, yet physical access to the boat deck was severely restricted, causing 12 women to be falsely predicted as survivors) and **men in 1st class** (13 errors = 12 FN + 1 FP: the model predicts death for nearly all men, missing 12 rescued 1st-class men and falsely predicting 1 deceased 1st-class man as rescued). Every other subgroup sits between 0% and 11.8% error. Here we hit the **irreducible error boundary** (*Bayes Error*, [Lecture 06](/en/06-model-evaluation/)) of the available columns: without data on exact cabin location, language barriers, or individual reaction times on the night of the sinking, this residual randomness cannot be compressed further.

### XAI Check: Permutation Feature Importance & Log-Odds Coefficients

To cross-check both the Random Forest and Logistic Regression against domain knowledge ([Lecture 09](/en/09-explainable-ai-fairness/)), we compute **Permutation Feature Importance** on the 262 unseen test passengers (`n_repeats = 30`, metric ROC-AUC [@breiman2001randomforest; @molnar2025iml]):

- **Top drivers in the Random Forest ($\Delta\text{ROC-AUC}$):** `sex` (+0.1279), `title` (+0.0331), `pclass` (+0.0262), `has_cabin` (+0.0137), `fare` (+0.0136). By contrast, `parch` (−0.0009) and `embarked` (−0.0019) add virtually no value once `family_size` and `pclass` are included.
- **Sanity check in Logistic Regression:** The two most extreme log-odds coefficients directly confirm the value of our feature engineering: **`title_Master` = +1.101** (boys carrying the child title were rescued disproportionately) versus **`title_Mr` = −0.995** (adult men), and **`sex_female` = +0.783** versus **`sex_male` = −0.765** (because `OneHotEncoder` is used without `drop="first"`, the $L_2$ regularization of Logistic Regression splits the sex weight symmetrically across both indicator columns). Without `title`, the linear model could not have separated boys cleanly from adult men.

> **Extensions in the Companion Notebook (Cross-Links to Lectures 05, 06 & 09):** The executable exercise and solution notebooks extend this core workflow with six additional building blocks: (1) the **2-panel EDA plot**, (2) a fully interpretable **single decision tree (`DecisionTreeClassifier(max_depth=3, min_samples_leaf=10)` + `plot_tree`)** together with leakage-free **`GridSearchCV`**, (3) **ROC curves**, `brier_score_loss`, and a **threshold comparison** ($\tau \in \{0.30,\; 0.50,\; 0.70\}$), (4) direct evidence of **cardinality bias** (*Mean Decrease in Impurity*, MDI: `feature_importances_` vs. `permutation_importance`), (5) a **subgroup fairness check** (True/False Positive Rate, TPR/FPR, by `sex` and `pclass`), and (6) the **"Kate, Leo & Billy" survival forecast** (Rose: 93.9%, Jack: 14.6%, Cal: 32.7% in the Random Forest) including **`TreeSHAP` waterfall plots** for Jack and Rose.

---

## Transferable 6-Step Checklist for Your Own Tabular Projects

1. **Clarify target and timing:** Which columns are only known *after* the decision point? (Strict target-leakage filter, just like `boat`/`body`.)
2. **Freeze the split before computing any statistics:** Stratified for classification (`stratify=y`), chronological for time series ([Appendix C](/en/appendix-c-time-series/)), grouped for repeated individuals or patients (`GroupKFold`, [Lecture 06](/en/06-model-evaluation/)).
3. **Build a leakage-free `Pipeline`:** Imputation, scaling, and encoding belong inside `ColumnTransformer` + `Pipeline` without exception.
4. **Baselines first:** `DummyClassifier` → interpretable linear/logistic reference → Random Forest / Gradient Boosting.
5. **Subgroup error analysis instead of a single headline score:** Where do FP and FN cluster, and are errors driven by missing information (Bayes Error) or missing features?
6. **XAI cross-check:** Do Permutation Importance and glass-box weights align with domain knowledge, or did the model learn a shortcut?

---

## References and Further Reading

### References

<!-- bibliography -->

### Ready-to-Use Course Files

- **Exercise Notebook (`uv` / Colab):** [e1_titanic_end_to_end.ipynb](/notebooks/en/exercises/e1_titanic_end_to_end.ipynb) ([Open directly in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/exercises/e1_titanic_end_to_end.ipynb))
- **Complete Solution (`uv` / Colab):** [e1_titanic_end_to_end_solution.ipynb](/notebooks/en/solutions/e1_titanic_end_to_end_solution.ipynb) ([Open solution in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/solutions/e1_titanic_end_to_end_solution.ipynb))
- **Follow-up `autoresearch` project on tables:** `examples/tabular_autoresearch/` (UCI Default of Credit Card Clients with asymmetric error costs FN = 5 × FP and `Hidden Test Vault`, cf. [Lecture 12](/en/12-agentic-ai/) and [Appendix E2](/en/appendix-e2-productionalizing-agents/)).
