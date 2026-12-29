---
id: "06"
order: 6
act: 2
title: "Model Evaluation & Common Failure Modes"
subtitle: "Generalization, Confusion Matrix, Data Leakage & Bayes' Theorem"
leitfrage: "How do we know whether a model generalizes reliably or is fooling us? What systematic weaknesses exist, and what can we do about them?"
duration: "90 min"
hasSlides: true
status: "ready"
---

## Overview and Relevance

*Level 1: Getting Started*

Imagine a software vendor pitching a new AI fraud-detection system for credit card payments to a bank, or a new rapid test for a rare metabolic disorder to a clinic. The sales pitch reads: **"Our model achieves 99.0% test accuracy!"** Should you deploy the system?

Let us do a quick calculation: if only 1% of card payments in everyday life are fraudulent (or only 1% of people tested actually have the rare disease) and 99% are benign, then a one-line program (`always return "benign"`) also achieves exactly **99.0% accuracy** without ever catching a single fraud case or a single sick person. Even in the opposite scenario, if a test genuinely detects 99% of sick patients and clears 95% of healthy people, then for a rare 1% disease **five out of six positive alarms are still false alarms** (**Base-Rate Fallacy** [@eddy1982clinical; @gigerenzer1995frequencies]).

That is the exact question where we ended [Lecture 05](/en/05-supervised-learning-classification/): on our hospital dataset (`krankenhaus.csv`, 4,412 patients [@sadikin2020ehr]), the **Random Forest** clearly outperformed all simpler methods with **76.0% test accuracy**. Yet at the default threshold of 0.50, even this model missed **35.3% of all patients requiring inpatient care** (189 of 535 inpatient cases in the test set). Judging models by a single percentage or accepting a training protocol unchecked invites costly or consequential mistakes in practice [@domingos2012; @kapoor2023leakage].

- **Medicine & psychology:** A missed diagnosis (*False Negative*) has very different consequences from a precautionary follow-up exam (*False Positive*); moreover, the reliability of any positive test result depends heavily on the underlying prevalence, as we will see today using **rapid COVID-19 antigen tests** [@eddy1982clinical; @pei2020antigentest].
- **Business, marketing & finance:** In direct marketing, a wasted phone call costs only a few euros, whereas a newly opened term-deposit account brings in many times that amount [@moro2014bank]. Conversely, an undetected loan default weighs far more heavily than several declined borderline applications.
- **Science & AI projects:** A systematic review by **Sayash Kapoor and Arvind Narayanan** uncovered unintentional **Data Leakage** in hundreds of published scientific ML studies across 17 disciplines, causing models to look impressive on test data while failing on genuinely new data [@kapoor2023leakage].

:::slides-only{minutes="2.5" subtitle="Motivation & Everyday Relevance"}
### When "99% Accuracy" Misleads: Why Evaluation Matters
- **Fraud detection example (1% fraud rate):** A program that labels every payment as legitimate immediately achieves **99.0% accuracy**, yet catches **zero fraud cases**.
- **Open question from Lecture 05 (`krankenhaus.csv`):** Our Random Forest achieved 76.0% test accuracy, **yet at threshold 0.50 missed 189 of 535 inpatient cases (35.3%)** [@sadikin2020ehr].
- **Science & practice:** In hundreds of published ML studies, unnoticed **Data Leakage** produced artificially inflated metrics [@kapoor2023leakage].
- **Relevance across all disciplines:** Whether you build models yourself, evaluate them in a business unit, or review studies, **sound evaluation protects against false conclusions.**

> Training a model in Python often takes only a few lines of code; reliably verifying whether it holds up on new data is the central methodological task in machine learning.
<!-- notes -->
Start with the simple opening question: "Would you buy a fraud filter with 99% accuracy?" Let it sink in briefly, then resolve it: without a reference benchmark (baseline), without separating error types, and without checking for data leakage, a single percentage tells you almost nothing.
:::

To map *where* typical errors arise systematically, we connect directly to our consistent **5-phase supervised machine learning workflow** from [Lecture 04](/en/04-supervised-learning-regression/) and [Lecture 05](/en/05-supervised-learning-classification/) (Figure 1):
1. **Data & EDA (Phase 1):** Inspect raw data $(X, y)$, check distributions, outliers, missing values, and base rates, and define the task and baseline ([Lecture 02](/en/02-data-science-fundamentals/)).
2. **Preprocessing & Split (Phase 2):** Divide the dataset into training, validation (or $k$-fold CV), and held-out test data (`X_test`, 20–30%), and fit every preprocessing step inside a `Pipeline` exclusively on training data.
3. **Training & Tuning (Phase 3):** Iteratively adjust open model weights $(w, b, \text{splits})$ via forward pass, loss function, and parameter updates, and tune hyperparameters ($\eta$, tree depth, $\alpha$) on validation data (Lectures 04 & 05).
4. **Evaluation & Decision (Phase 4, core of this lecture):** Freeze model weights, evaluate the final model once on `X_test`, compare metrics against the baseline, and tune the decision threshold $\tau$ to real error costs.
5. **Live Production (Phase 5):** Serve real-time predictions via API on new data without known $y$, monitor continuously for data and behavioral shifts, and run controlled retraining via A/B tests.

:::slides-and-book{minutes="2.5" subtitle="Full Workflow at a Glance" title="The 5-Phase Workflow in Supervised Machine Learning"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/04-ml-lebenszyklus-5-phasen.drawio.svg" alt="Five-phase workflow diagram of supervised machine learning: 1. Data and EDA with raw data, inspection, and target definition (Lecture 02); 2. Preprocessing and split into training, validation, and held-out test data with a Pipeline; 3. Training and tuning with open weights via forward pass, loss function, and parameter updates (core of Lectures 04 and 05); 4. Evaluation and decision with frozen weights on X_test, metrics, and threshold tuning (core of Lecture 06); 5. Live production with API inference, monitoring, and controlled retraining" />
<span class="ml-caption"><strong>Figure 1:</strong> Unified 5-phase workflow across Part II (Lectures 04–06), own illustration adapted from CRISP-DM (Chapman et al. [@chapman2000crispdm]) and Amershi et al. [@amershi2019se4ml]. Crucial for Lecture 06 is the strict boundary between <strong>Phase 3 (weights open)</strong> and <strong>Phase 4 (weights frozen, single evaluation on <code>X_test</code>)</strong> [@james2023islp; @ng2018yearning].</span>
</div>

> **Core rule:** As long as any model weight, scaling parameter, or hyperparameter is still being adjusted, you are in **Phase 3 (Training & Tuning)**; the **held-out test set (`X_test`)** is evaluated only once in **Phase 4** with the model completely frozen!
<!-- notes -->
Revisit the same 5-phase workflow from Lectures 04 and 05: Phase 1 (EDA) came from Lecture 02, Phases 2 and 3 (Split & Training) from Lectures 04–05; today we focus on the strict boundary before Phase 4 (frozen evaluation, metrics, decision threshold, Bayes), systematic failure modes across all 5 phases, and Phase 5 (MLOps) in the outlook.
:::

After this sixth chapter (closing **Part II: Classical Machine Learning**), you will be able to:
1. Use the **ML lifecycle error map** to pinpoint which systematic failure modes arise in each of the five project phases, explain the difference between **bias and variance** via the bullseye diagram and the U-curve, and apply the **3-tier baseline hierarchy**.
2. Split data cleanly via **Train/Validation/Test**, **stratified k-fold cross-validation** [@kohavi1995cv], and **temporal splits**, tune hyperparameters efficiently with **Random Search** [@bergstra2012randomsearch], and prevent the three main forms of **Data Leakage** [@kaufman2012leakage; @kapoor2023leakage] through `Pipeline` encapsulation.
3. Compute **Precision**, **Recall (Sensitivity)**, **Specificity**, and **F1 Score** from a **Confusion Matrix**, explain why the **Precision-Recall Curve** is more informative than the **ROC Curve** for rare target classes [@fawcett2006roc; @saito2015pr], explain why artificial resampling distorts probabilities [@vandengoorbergh2022imbalance], and adjust the **decision threshold** in Python according to error costs.
4. Apply **Bayes' Theorem** [@bayes1763essay] using the **set diagram**, the **3-step calculation flow**, and **natural frequencies** [@gigerenzer1995frequencies] to medical tests and **rapid COVID-19 tests** [@pei2020antigentest], and calculate the effect of a second confirmatory test.
5. Uncover a target leak (`duration`) and a financial-crisis drift [@gama2014drift] on the real **direct marketing dataset of a Portuguese bank** (41,188 phone contacts [@moro2014bank; @moro2014bankdataset]), and optimize campaign profit in euros via the decision threshold.

---

## Quick Introduction

*Level 1: Getting Started*

:::slides-only{layout="section" minutes="0.5"}
# Quick Introduction
## Error Map, Bias-Variance Trade-off & Baseline Hierarchy
:::

### The Error Map: Where Do Systematic Errors Arise Across the Lifecycle?

When a machine learning system fails in practice, the reason is almost never that a `scikit-learn` algorithm miscalculated internally. Rather, **systematic biases and methodological errors** emerge in every one of the five lifecycle phases [@suresh2021harm; @kapoor2023leakage] (Figure 2):

1. **In Phase 1 (Data & EDA):** If relevant groups are missing, if only successful cases remain in the database (**Selection** and **Survivorship Bias** from [Lecture 02](/en/02-data-science-fundamentals/)), or if records come from an unrepresentative subgroup (**Sampling Bias** [@suresh2021harm]), the model learns a distorted picture of reality. If the target class is also very rare (such as 1% fraud or disease), that already sets up later evaluation and false-alarm traps. *Countermeasure:* Thorough EDA, verifying data provenance, and checking the true base rate (prevalence) before modeling.
2. **In Phase 2 (Preprocessing & Split):** This is where **Data Leakage** [@kaufman2012leakage; @kapoor2023leakage] arises in three forms: scaling or imputation **before** the train/test split (*Preprocessing Leakage*), **future columns** in the input (such as call `duration` recorded *after* a marketing call, *Target Leakage*), and **temporal, group, or duplicate split errors** (randomly shuffling time series or identical individuals across training and test sets). *Countermeasure:* Split first, encapsulate every transformation inside a `Pipeline`, allow only features known beforehand, and split chronologically or by group when needed.
3. **In Phase 3 (Training & Tuning):** A model that is too simple misses the underlying pattern (**Underfitting / high bias**); a model that is too complex without limiting its degrees of freedom (such as an unrestricted deep decision tree) memorizes random noise (**Overfitting / high variance**). And repeatedly tuning hyperparameters directly on `X_test` quietly overfits the model to that exact test set [@james2023islp]. *Countermeasure:* Control complexity with regularization and ensembles (Lectures 04–05), tune hyperparameters exclusively via stratified k-fold cross-validation [@kohavi1995cv] and Random Search [@bergstra2012randomsearch] on `X_train`, and keep `X_test` locked until final evaluation.
4. **In Phase 4 (Evaluation & Decision):** Four classic misjudgments threaten here:
   - the **Accuracy Paradox**: with heavily imbalanced classes (e.g., 99% legitimate payments, 1% fraud), stubbornly predicting *"always legitimate"* yields 99% accuracy without catching a single target case;
   - sticking blindly to the **default threshold $\tau = 0.50$** even when a missed emergency weighs far more than a false alarm, as well as **distorted probabilities from artificial resampling** (`SMOTE` / `class_weight="balanced"` [@vandengoorbergh2022imbalance]);
   - **false alarms for rare events (*Base-Rate Fallacy / Bayes' Theorem*):** even a small 5% false-alarm rate generates roughly 50 false alarms among 990 healthy individuals versus only 10 true hits among 10 sick patients [@eddy1982clinical; @gigerenzer1995frequencies].
   - *Countermeasure:* Compare against baselines, use a confusion matrix, PR curve [@saito2015pr], calibrated cost threshold $\tau^*$, and frequency tree.
5. **In Phase 5 (Live Production):** Even a cleanly evaluated model degrades in production once the input distribution shifts (**Data Drift**, such as new customer segments or changed sensors) or the relationship between features and target changes (**Concept Drift**, such as after an interest-rate drop during a financial crisis [@gama2014drift]). On top of that come **Feedback Loops** [@sculley2015debt; @suresh2021harm]: if a fraud or credit model automatically blocks certain applications, the system never learns whether those rejected cases would actually have been benign, reinforcing its own blind spots in the next training cycle (examined in depth in [Lecture 09](/en/09-explainable-ai-fairness/)). *Countermeasure:* MLOps monitoring, drift alerts, regular retraining, and controlled A/B tests.

:::slides-and-book{minutes="2" subtitle="Roadmap Through Lecture 06" title="Error Map in the ML Lifecycle: Systematic Failure Modes & Countermeasures"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/06-fehlerquellen-lebenszyklus.drawio.svg" alt="Five-column error map along the ML lifecycle with red failure-mode boxes in the middle and green countermeasures below: 1. Data and EDA (Selection/Survivorship Bias, unrepresentative data, rare target class -> check EDA, provenance, and base rate); 2. Preprocessing and Split (Data Leakage via scaling before split, future columns like duration, or temporal, group, and duplicate split errors -> split first, use Pipeline, and temporal or group split); 3. Training and Tuning (Underfitting, Overfitting, tuning on X_test -> regularization/ensembles, stratified k-fold CV and Random Search on Train, lock X_test); 4. Evaluation and Decision (Accuracy Paradox, rigid threshold τ = 0.50 and resampling distortion, false alarms for rare classes per Bayes -> baseline, confusion matrix, PR curve, cost threshold, and frequency tree); 5. Live Production (Data Drift, Concept Drift, Feedback Loops -> MLOps monitoring, drift alerts, retraining, and controlled A/B tests)" />
<span class="ml-caption"><strong>Figure 2:</strong> Systematic failure modes from data collection to live production and their corresponding countermeasures, own illustration adapted from Suresh &amp; Guttag [@suresh2021harm] and Kapoor &amp; Narayanan [@kapoor2023leakage].</span>
</div>

> **Guiding idea:** Each of the five phases in the ML lifecycle carries its own systematic failure modes, and each has a clear methodological countermeasure.
<!-- notes -->
This overview structures the entire lecture directly along our 5 phases from Figure 1: Phase 1 is familiar from Lecture 02; today we examine Phase 2 (Data Leakage), Phase 3 (Bias-Variance, CV & Random Search), Phase 4 (Confusion Matrix, Threshold, Calibration & Bayes), and in the Case Study and Outlook Phase 5 (Drift, Feedback Loops & MLOps).
:::

The table below summarizes all five phases from Figure 2 with a concise explanation of each failure mode and its corresponding countermeasure for quick reference:

:::slides-and-book{minutes="2" subtitle="All 5 Phases at a Glance" title="Failure Modes Across the ML Lifecycle: Explanation & Countermeasures"}
| Phase | Typical Failure Modes &amp; Brief Explanation | Methodological Countermeasure |
|---|---|---|
| **1. Data &amp; EDA** | **Selection / Survivorship Bias** (Lecture 02), unrepresentative samples [@suresh2021harm], and **very rare target classes** distort the learning problem from the start. | Thorough EDA; verify data provenance and true base rate (prevalence) upfront. |
| **2. Preprocessing &amp; Split** | **Data Leakage** [@kaufman2012leakage; @kapoor2023leakage]: scaling before splitting, future columns (`duration`), or random splits on time series, groups, or duplicates. | Split first, then `Pipeline`; drop future columns; `TimeSeriesSplit` / `GroupKFold`. |
| **3. Training &amp; Tuning** | **Underfitting** (high bias), **Overfitting** (high variance), and repeated **hyperparameter tuning on `X_test`** [@james2023islp]. | Regularization &amp; ensembles (Lectures 04–05); stratified k-fold CV &amp; Random Search only on `X_train`. |
| **4. Evaluation &amp; Decision** | **Accuracy Paradox**, fixed threshold τ&nbsp;=&nbsp;0.50, **resampling calibration error** [@vandengoorbergh2022imbalance], and **Base-Rate Fallacy** (Bayes [@eddy1982clinical]). | Baseline, confusion matrix, PR curve [@saito2015pr], cost threshold τ*, &amp; frequency tree [@gigerenzer1995frequencies]. |
| **5. Live Production** | **Data Drift** (new inputs), **Concept Drift** (new behavior [@gama2014drift]), and **Feedback Loops** (model hides its own rejections, Lecture 09 [@sculley2015debt]). | MLOps monitoring, drift alerts, regular retraining, &amp; controlled A/B tests. |

> **Audit rule:** No ML project fails solely because of the algorithm: check each of the five phases specifically for these classic pitfalls.
<!-- notes -->
This table complements the visual map on the previous slide with a concise explanation for each phase. Briefly highlight feedback loops in Phase 5: when a model blocks applications, those counterexamples are missing from future training data, a topic we revisit in Lecture 09 under Fairness & Bias.
:::

### Generalization: The Bullseye Diagram and the Bias-Variance Curve

Let us reconnect to our **core thesis of the course** from [Lecture 01](/en/01-introduction-and-overview/): *Machine learning means compressing patterns in data so that they generalize to unseen cases [@schmidhuber2009compression; @domingos2012].* When a model misses the mark on new data, its total error (aside from irreducible random noise) breaks down into two fundamentally different components. The well-known **bullseye diagram** by **Scott Fortmann-Roe** [@fortmannroe2012biasvariance] makes these two error types immediately visible (Figure 3):

- **Bias (*systematic error*):** How far off is the model *on average* from the true pattern at the center of the target? **High bias** arises when the model is too simple and rigid (**Underfitting**, e.g., fitting a straight line to a curve): even if we retrain it ten times on fresh samples, all shots cluster tightly around the same wrong spot away from the center (Figure 3, bottom left).
- **Variance (*sampling sensitivity / spread*):** How widely do predictions jump around when you retrain the model on a slightly different training sample? **High variance** arises when a model is too complex (**Overfitting**, e.g., a very deep single tree with no depth limit): it conforms to every random outlier in its specific training set, scattering hits all across the target (Figure 3, top right) [@fortmannroe2012biasvariance; @james2023islp].

:::slides-and-book{minutes="2.5" subtitle="Two Types of Model Error" title="Bias vs. Variance Visually: The Bullseye Diagram"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/06-bias-varianz-zielscheibe.drawio.svg" alt="Four-panel bullseye diagram illustrating the difference between bias and variance: 1. Top left Low Bias and Low Variance (target state / good generalization: all hits tightly in the red center, e.g., Random Forest or Ridge); 2. Top right Low Bias and High Variance (overfitting / overly complex model: hits average around the center but scatter widely across all rings); 3. Bottom left High Bias and Low Variance (underfitting / overly rigid model: hits cluster tightly together but systematically offset above and right of center); 4. Bottom right High Bias and High Variance (worst case: systematically offset and widely scattered)" />
<span class="ml-caption"><strong>Figure 3:</strong> The bullseye diagram adapted from Scott Fortmann-Roe [@fortmannroe2012biasvariance] separates systematic offset (<strong>Bias</strong>, rows) from sampling spread (<strong>Variance</strong>, columns): each dot represents a model trained on a fresh training sample [@james2023islp].</span>
</div>

> **In short:** **High bias (Underfitting)** aims consistently off-target; **high variance (Overfitting)** reacts oversensitively to random quirks of the training sample!
<!-- notes -->
Connect back to Lecture 05: why did our Random Forest of 200 deep trees win? A single deep tree sits in the top-right panel (low bias, high variance). By averaging across 200 different random trees, the Random Forest pulls those widely scattered shots from the top right into the bullseye at the top left!
:::

Our **exam-preparation analogy** fits here seamlessly as well: a student who only skims the table of contents before the exam (**Underfitting / high bias**) makes many mistakes on practice exercises at home and even more on the exam. Someone who memorizes three old exams down to their typos (**Overfitting / high variance**) scores 100% at home but fails on new exam questions. Plotting model complexity on the x-axis, the **training error** drops steadily while the error on unseen data forms a **U-curve** (Figure 4):

:::slides-and-book{minutes="2.5" subtitle="Behavior Across Model Complexity" title="The Bias-Variance Trade-off: Training Error vs. U-Curve on New Data"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/06-bias-varianz-kurve.png" alt="Line chart of the bias-variance trade-off over model complexity from very simple on the left to very complex on the right: a horizontal dashed baseline runs near the top; the blue training error curve drops steadily toward zero; the red validation and test error curve forms a U-curve with high error on the left in the yellow region 1. Underfitting (High Bias: too rigid), its minimum in the green center 2. Best Model (Generalization), and a sharp rise on the right in the red region 3. Overfitting (High Variance: noise), leaving a wide gap above the low training error" />
<span class="ml-caption"><strong>Figure 4:</strong> As model complexity increases, training error (blue) falls steadily while error on unseen data (red) rises again past the optimum (<strong>Overfitting</strong>) [@james2023islp; @domingos2012].</span>
</div>

> A low training error alone never proves generalization: what matters is the minimum of the **U-curve on unseen data**!
<!-- notes -->
Read three typical project diagnoses directly from the curve: 1. Both training and test error are high -> Underfitting (left). 2. Training error is tiny while test error is high (wide gap on the right) -> Overfitting (use regularization, depth limits, ensembles, or more data). 3. Error still sits above the dashed baseline -> code bug or uninformative features.
:::

### The 3-Tier Baseline Hierarchy: How Do We Measure Real Model Quality?

In Figure 4, the dashed line near the top marks the **Baseline**. Whether 76% accuracy in an emergency room or \$63,000 RMSE on housing prices is actually good only becomes clear when compared against three explicit reference tiers [@ng2018yearning]:
1. **Tier 1: Trivial null rule (`DummyRegressor` / `DummyClassifier`):** What performance do you get with zero feature knowledge, simply by predicting the training mean (regression, Lecture 04) or the most frequent class (classification, Lecture 05)? If a model fails to beat this tier, either there is a bug or the columns contain no usable signal.
2. **Tier 2: Simple reference model or domain rule of thumb:** How well does the department's existing decision rule perform, or a cleanly scaled linear or logistic regression? A more complex method is only worthwhile if it noticeably outperforms this simple reference.
3. **Tier 3: Human-level baseline or theoretical data limit:** How accurately does an experienced domain expert decide using *those exact same* table columns [@ng2018yearning]? If healthy and sick patients overlap biologically across the same ten blood values, every algorithm hits a natural ceiling there; further progress then requires additional input features.

:::slides-only{minutes="2.5" subtitle="Reference Benchmark"}
### Three Reference Tiers for Interpreting Model Quality
<div class="ml-cols">
<div class="ml-card">
<strong>The Three Reference Tiers</strong>
<ol>
<li><strong>Simplest null rule (<code>Dummy</code>):</strong> Mean or most frequent class (e.g., 59.6% hospital, 88.7% bank).</li>
<li><strong>Simple reference model:</strong> Existing domain rule or scaled <strong>Linear / Logistic Regression</strong>.</li>
<li><strong>Human / data ceiling:</strong> Domain expert on <em>the exact same</em> input features [@ng2018yearning].</li>
</ol>
</div>
<div class="ml-card">
<strong>Practical Consequence</strong>
<ul>
<li><strong>Model ≤ Tier 1:</strong> Code bug or features with no predictive power.</li>
<li><strong>Complex model ≈ Tier 2:</strong> Prefer the simpler, easier-to-explain model.</li>
<li><strong>Model ≈ Tier 3, still too inaccurate:</strong> Instead of more parameter tuning, collect <strong>better features</strong>.</li>
</ul>
</div>
</div>

> **Rule of thumb:** In reports and presentations, always report the corresponding **baseline** alongside every model metric.
<!-- notes -->
These three tiers give every project clear direction: once you are already close to the data ceiling (Tier 3), weeks of hyperparameter tuning will barely move the needle; you need richer input data instead.
:::

---

## In Detail

*Level 2: Intuition, Mechanics, Systematic Weaknesses & Python Practice*

:::slides-only{layout="section" minutes="0.5"}
# In Detail I: Clean Data Splitting & Preventing Data Leakage
## Cross-Validation, Hyperparameter Search & Leak-Proof Pipelines
:::

### Train / Validation / Test, Cross-Validation, and Temporal Splits

Why is a simple 70/30 split no longer enough as soon as we **compare multiple algorithms and tune hyperparameters** (such as tree depth `max_depth`, neighbor count $k$, or learning rate $\eta$)?

If you try 50 different configurations and evaluate each one directly on `X_test`, you end up selecting whichever configuration happened by chance to look best on that particular test set. The reported test performance is then systematically inflated because `X_test` was already used to make selection decisions.

We therefore separate **model selection** from the **single final evaluation** strictly [@james2023islp; @kohavi1995cv]:
- **For very large datasets ($n > 50{,}000$):** A fixed three-way split into **Training** (e.g., 70%), **Validation** (15%, for model selection and hyperparameters), and **held-out Test data** (15%, single final check).
- **Standard for small to medium tables ($n \le 50{,}000$): $k$-Fold Cross-Validation (Figure 5, top):** First, 20–30% is held back as an independent test set (`X_test`, `y_test`). The training set (`X_train`, `y_train`) is divided into $k$ equal subsets (*folds*, typically $k = 5$ or $k = 10$ [@kohavi1995cv]). Across five runs, each fifth takes turns serving as the validation set while the remaining four fifths form the training data; for classification, **`StratifiedKFold`** preserves the exact class ratio in every fold [@kohavi1995cv]. The mean across all five runs (e.g., ROC-AUC = 0.795 ± 0.011 for our hospital Random Forest) governs model and hyperparameter choices without touching a single row of `X_test`.
- **Exception for timestamps or groups (Figure 5, bottom):** When data has a **temporal order** (financial markets, weather, campaigns from 2008 to 2010), random shuffling is forbidden: training data must precede validation and test data chronologically (`TimeSeriesSplit`). When multiple rows belong to the **same person** (e.g., multiple hospital visits), `GroupKFold` keeps all records for a given person inside the same fold.

:::slides-and-book{minutes="3" subtitle="Robust Data Splitting" title="Stratified 5-Fold Cross-Validation & Temporal Split for Time Series"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/06-cv-und-splits.drawio.svg" alt="Two-part data splitting diagram: Top Part A shows stratified 5-fold cross-validation on the 70% training data across five runs where the green validation fifth shifts step by step from left to right while the four blue fifths train, and the held-out test set on the right remains untouched throughout all five runs and is evaluated only once at the end; bottom Part B shows a temporal split for timestamped data where the past (e.g., May 2008 to July 2009) forms training and testing occurs exclusively on the future (2009 to November 2010)" />
<span class="ml-caption"><strong>Figure 5:</strong> Top: <strong>5-fold cross-validation</strong> rotates five times through <code>X_train</code> while <code>X_test</code> on the right stays untouched [@kohavi1995cv]; bottom: a temporal split separates past from future.</span>
</div>

> **Key takeaway:** Tune models and hyperparameters with **stratified 5-fold cross-validation** on `X_train` (or a **temporal split** for time series), and evaluate `X_test` only once at the very end!
<!-- notes -->
The advantage over a single small validation split is clear: in 5-fold CV, every training row serves for validation exactly once, and the spread across the 5 runs immediately reveals how stable the method is.
:::

#### Tuning Hyperparameters Efficiently: Why Random Search Beats Grid Search

For automated hyperparameter search with cross-validation, `scikit-learn` provides two core strategies:
- **Grid Search (`GridSearchCV`):** Evaluates every combination of fixed predefined levels (for three parameters with 5 levels each, that is already $5 \times 5 \times 5 = 125$ combinations, or 625 model fits with 5-fold CV).
- **Random Search (`RandomizedSearchCV`):** **James Bergstra and Yoshua Bengio** demonstrated why randomly sampling from parameter ranges usually beats a fixed grid by a wide margin [@bergstra2012randomsearch]: often a single hyperparameter (such as the learning rate $\eta$) drives most of the performance, while a second parameter barely matters. A $5 \times 5$ grid with 25 runs tests only **5 distinct learning rates** despite 25 trials, whereas `RandomizedSearchCV` covers **25 distinct learning rates** in the exact same 25 trials. *(More demanding projects also use **Bayesian optimization** tools like `Optuna` [@akiba2019optuna], which propose new candidates specifically in regions where previous trials performed well.)*

:::slides-only{minutes="2.5" subtitle="Hyperparameter Optimization"}
### Hyperparameter Search: Why Random Search Beats a Fixed Grid
<div class="ml-cols">
<div class="ml-card">
<strong>1. Fixed Grid (<code>GridSearchCV</code>)</strong>
<ul>
<li>Tests every combination of fixed steps (e.g., 5 × 5 × 5 = 125 models × 5 folds = 625 training runs).</li>
<li><strong>Drawback:</strong> Wastes compute on unimportant secondary parameters while testing the most important parameter at only a few values.</li>
</ul>
</div>
<div class="ml-card">
<strong>2. Random Search (<code>RandomizedSearchCV</code>) [@bergstra2012randomsearch]</strong>
<ul>
<li>Draws a fixed budget of candidates (e.g., 25 combinations) randomly from value ranges.</li>
<li><strong>Advantage:</strong> Tests <strong>25 distinct values</strong> of the most important parameter instead of 5 in 25 runs, finding strong settings far more efficiently.</li>
</ul>
</div>
</div>

> **Practical rule:** Start with sensible defaults, tune if needed using **`RandomizedSearchCV(..., cv=5)`** on `X_train` (or `Optuna` [@akiba2019optuna]), and evaluate only the final `best_estimator_` once on `X_test`.
<!-- notes -->
Visual intuition from Bergstra & Bengio (2012): on a 3×3 grid, 9 points test only 3 distinct values along the horizontal axis; 9 randomly sampled points test 9 distinct horizontal values for the exact same compute budget.
:::

### Data Leakage: The Three Most Common Leaks and Why `Pipeline` Beats Manual Prep

**Data Leakage** refers to any unintended flow of information into training that would not be available at actual prediction time [@kaufman2012leakage; @kapoor2023leakage]. What makes it especially treacherous is that **Data Leakage raises no error in your code; instead, it produces artificially high accuracy on both training and test sets.** Three primary forms appear again and again:

1. **Preprocessing Leakage:** Means and standard deviations (`StandardScaler`), missing-value imputations (`SimpleImputer`), feature selection, or synthetic minority examples (`SMOTE`) are computed **on the full table `X` before `train_test_split`**. That leaks the distribution and outliers of `X_test` directly into training [@james2023islp; @kapoor2023leakage].
   - *Why is scaling `X_train` once by hand not enough compared to building a `Pipeline`?* On a single train/test split, `scaler.fit_transform(X_train)` followed by `scaler.transform(X_test)` actually works without leaking. However, as soon as you call **5-fold cross-validation** (`cross_val_score` or `RandomizedSearchCV`), Python internally splits `X_train` five fresh times into four training folds and one validation fold! If you already scaled all of `X_train` manually beforehand, each validation fold is already baked into the mean of the training folds. Only a **`scikit-learn` `Pipeline`** automatically calls `fit` **separately inside every single fold** on the four active training folds alone (cf. [Appendix A](/en/appendix-a-python-marimo/))!
2. **Target Leakage (future columns):** A column contains information that only arises *during* or *after* the event to be predicted [@kaufman2012leakage]. In our bank direct-marketing dataset, that column is **`duration`** (length of the completed phone call in seconds [@moro2014bank]): before the call center decides whom to dial, the call duration does not yet exist; long calls already reflect a sales conversation in progress.
3. **Temporal, Group, or Duplicate Leakage:** Duplicate rows or repeated measurements of the same person land in both `X_train` and `X_test`, or future market data (such as 2010 interest rates) enter training for 2008 because of a random split.

:::slides-only{minutes="3" subtitle="Common Failure Mode in Phase 2"}
### Data Leakage: Three Common Types of Leaks
<div class="ml-cols-compact">
<div class="ml-card">
<strong>1. Preprocessing Leakage</strong>
<p><code>StandardScaler</code>, imputation, or feature selection computed on the <strong>entire dataset before splitting</strong> (or before cross-validation) [@kapoor2023leakage].</p>
<strong style="display:block;margin-top:0.45rem;">2. Future Columns (Target Leakage) [@kaufman2012leakage]</strong>
<p>A feature is created only <em>after</em> the decision (e.g., call <code>duration</code> in telemarketing or a therapy code recorded after diagnosis).</p>
</div>
<div class="ml-card">
<strong>3. Temporal, Group &amp; Duplicate Leakage</strong>
<ul>
<li><strong>Duplicates / same person</strong> in both <code>X_train</code> &amp; <code>X_test</code> → model recognizes individuals instead of general patterns.</li>
<li><strong>Random split on time series:</strong> Future observations bleed into training for past periods.</li>
</ul>
<strong style="display:block;margin-top:0.45rem;color:#e0a952;">Typical Warning Sign</strong>
<p>Suspiciously high scores (ROC-AUC &gt; 0.95) or a single strikingly dominant column in Feature Importance.</p>
</div>
</div>

> **Key takeaway:** Data Leakage triggers no code error; instead, it yields deceptively high training and test scores that collapse immediately in real-world use.
<!-- notes -->
Practical audit question against target leakage for every single column: "Is this exact value already in the database BEFORE the model has to make its decision in daily operation?" If not, drop the column before training.
:::

The Python snippet below shows the clean standard pattern using consistent `X_train`, `X_test`, `y_train`, `y_test` naming, where `make_pipeline` fits imputation and scaling freshly on the training folds in every single CV iteration:

```python
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

# 1. FIRST split off independent test set; 2. Encapsulate preprocessing INSIDE the Pipeline
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                     RandomForestClassifier(n_estimators=200, random_state=42))
params = {"randomforestclassifier__max_depth": [4, 6, 8, 12, None],
          "randomforestclassifier__min_samples_leaf": [1, 3, 5, 10]}

# 3. Random Search with 5-Fold CV ONLY on X_train; only afterward evaluate X_test once
cv5 = StratifiedKFold(5, shuffle=True, random_state=42)
search = RandomizedSearchCV(pipe, params, n_iter=8, cv=cv5, scoring="roc_auc", random_state=42).fit(X_train, y_train)
print("CV-AUC:", round(search.best_score_, 3), "| Test-AUC:", round(roc_auc_score(y_test, search.predict_proba(X_test)[:, 1]), 3))
```

In this way, medians and scaling parameters are computed in isolation within the respective training folds across all $8 \times 5 = 40$ fold runs, while `X_test` is evaluated only once on the very last line.

:::slides-only{minutes="3" subtitle="Countermeasures in Python"}
### Leak-Proof Architecture: Why `Pipeline` Beats Manual Prep
<div class="ml-cols">
<div class="ml-card">
<strong>Four Rules Against Data Leakage</strong>
<ol>
<li><strong>Timing check:</strong> Is every column known <em>before</em> prediction time? (If not, drop it!)</li>
<li><strong>Split first:</strong> <code>train_test_split</code> into <code>X_train</code> and <code>X_test</code> comes at the very start.</li>
<li><strong>Why <code>Pipeline</code>?</strong> In 5-fold CV, <code>X_train</code> is split 5× internally: only <code>Pipeline</code> scales each training fold in isolation!</li>
<li><strong>Final check:</strong> Evaluate <code>X_test</code> only once at the end.</li>
</ol>
</div>
<div class="ml-card">
<strong>Standard Pattern in <code>scikit-learn</code></strong>

```python
# 1. Split off test set first
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42)
# 2. Pipeline + 5-fold CV only on X_train
pipe = make_pipeline(
    SimpleImputer(), StandardScaler(), clf)
search = RandomizedSearchCV(
    pipe, params, n_iter=10, cv=5, scoring="roc_auc"
).fit(X_train, y_train)
# 3. Single final evaluation on X_test
p_test = search.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, p_test)
```

</div>
</div>

> **Key takeaway:** Wrap every data transformation in `make_pipeline(...)` so scaling and imputation stay strictly separated inside every cross-validation fold.
<!-- notes -->
Highlight the common misconception about manual scaling: writing `X_train_scaled = scaler.fit_transform(X_train)` and then calling `cross_val_score(clf, X_train_scaled, y_train, cv=5)` already leaks all 5 validation folds into the scaler's mean! With the Pipeline on the right, that never happens.
:::

:::slides-only{layout="section" minutes="0.5"}
# In Detail II: Confusion Matrix, Error Costs & Curves
## Separating Error Types and Controlling Decisions via the Threshold
:::

### Confusion Matrix and the Four Core Classification Metrics

Why is a single number such as 76.0% accuracy in the emergency room or 90.2% accuracy in direct marketing insufficient for a sound assessment? Because it lumps **two fundamentally different kinds of errors** together without distinction.

Arranging predicted classes (0 or 1) against true classes (0 or 1) in a 2×2 table yields the **Confusion Matrix**. A memorable illustration of its four cells comes from **Paul D. Ellis** [@ellis2010effectsize] using a pregnancy exam (Figure 6):
- **True Positive (TP):** Reality 1, prediction 1 (an actually positive case is correctly identified).
- **True Negative (TN):** Reality 0, prediction 0 (an actually negative case is correctly ruled out).
- **False Positive (FP, *Type I error / false alarm*):** Reality 0, prediction 1 (doctor tells a man: *"You're pregnant!"*; a healthy patient gets an extra check; a wasted marketing call).
- **False Negative (FN, *Type II error / missed case*):** Reality 1, prediction 0 (doctor tells a visibly pregnant woman: *"You're not pregnant!"*; an inpatient emergency is sent home; an undetected fraud case).

:::slides-and-book{minutes="2.5" subtitle="2×2 Decision Table" title="False Positive (FP) vs. False Negative (FN)"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/06-orig-schwangerschaft-konfusionsmatrix.jpeg" class="ml-book-tall" alt="Four-panel illustration of the confusion matrix using a pregnancy exam by Paul D. Ellis: Top left True Negative (doctor tells male patient: You're not pregnant), top right False Positive / Type 1 Error (doctor tells male patient: You're pregnant), bottom left False Negative / Type 2 Error (doctor tells visibly pregnant patient: You're not pregnant), bottom right True Positive (doctor tells visibly pregnant patient: You're pregnant)" style="max-height:272px;width:auto;background:#ffffff;padding:4px;border-radius:6px;" />
<span class="ml-caption"><strong>Figure 6:</strong> Type I and Type II errors in the 2×2 table, adapted from P. D. Ellis, <em>The Essential Guide to Effect Sizes</em> (scientific quotation, § 51 German Copyright Act / UrhG) [@ellis2010effectsize].</span>
</div>
<div class="ml-card">
<strong>The Four Outcomes of Binary Classification</strong>
<ul>
<li><strong>TP &amp; TN (blue border):</strong> Correct decisions on Class 1 and Class 0.</li>
<li><strong>False Positive (FP, Type I error):</strong> <em>False alarm</em> (precautionary follow-up exam; wasted phone call).</li>
<li><strong>False Negative (FN, Type II error):</strong> <em>Missed case</em> (sick emergency sent home; undetected fraud).</li>
<li><strong>Limit of Accuracy:</strong> (TP + TN) / Total weights 1 FP and 1 FN <strong>identically</strong>.</li>
</ul>
</div>
</div>

> **Guiding question before every evaluation:** Which mistake weighs heavier in your application, a **false alarm (FP)** or a **missed case (FN)**?
<!-- notes -->
This visual makes the distinction stick permanently: top right is the false alarm (False Positive / Type I error), bottom left is the missed real case (False Negative / Type II error).
:::

From TP, FP, FN, and TN follow four precise metrics [@fawcett2006roc; @james2023islp]. Let us compute each one directly on our **hospital Random Forest from Lecture 05** at the default threshold of 0.50 (1,324 test patients: 535 actually inpatient, 789 actually outpatient; the model produces $\text{TP} = 346$, $\text{FN} = 189$, $\text{FP} = 129$, $\text{TN} = 660$):

1. **Recall (*Sensitivity / True Positive Rate, TPR*):** *"What share of all actually positive cases ($\text{TP} + \text{FN}$) does the model catch?"*
   $$\text{Recall (Sensitivity)} = \frac{\text{TP}}{\text{TP} + \text{FN}} = \frac{346}{346 + 189} = \frac{346}{535} = \mathbf{64.7\,\%}$$
   Crucial wherever **missed cases (FN) carry severe consequences** (medicine, safety).
2. **Precision (*Positive Predictive Value, PPV*):** *"What share of all positive alarms ($\text{TP} + \text{FP}$) are genuinely positive?"*
   $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{346}{346 + 129} = \frac{346}{475} = \mathbf{72.8\,\%}$$
   Crucial wherever **false alarms (FP) are costly or disruptive** (spam filters, account freezes).
3. **Specificity (*True Negative Rate, TNR*):** *"What share of all actually negative cases ($\text{TN} + \text{FP}$) does the model correctly identify as negative?"*
   $$\text{Specificity} = \frac{\text{TN}}{\text{TN} + \text{FP}} = \frac{660}{660 + 129} = \frac{660}{789} = \mathbf{83.7\,\%}$$
   Its complement $1 - \text{Specificity}$ is the **False Positive Rate ($\text{FPR} = \text{FP}/(\text{TN}+\text{FP}) = 16.3\,\%$)**.
4. **F1 Score (*Balanced compromise between Precision and Recall*):** The harmonic mean of both quantities is high only when *both* Recall *and* Precision reach solid values:
   $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = 2 \cdot \frac{0.728 \cdot 0.647}{0.728 + 0.647} = \mathbf{0.685}$$

*(Tip for `scikit-learn`: `tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()` always unpacks the four cells in this exact order.)*

:::slides-only{minutes="3" subtitle="The Four Classification Metrics"}
### Precision, Recall, Specificity & F1 Score on the Hospital Example
<div class="ml-cols">
<div class="ml-card">
<strong>1. Recall (Sensitivity): Catching positive cases</strong>
<ul>
<li>Recall = TP / (TP + FN) = 346 / 535 = <strong>64.7%</strong>.</li>
<li>Asks: <em>"What percentage of all truly sick patients are caught?"</em> (Key in triage, screening, fraud).</li>
</ul>
<strong style="display:block;margin-top:0.45rem;">2. Precision: Limiting false alarms</strong>
<ul>
<li>Precision = TP / (TP + FP) = 346 / 475 = <strong>72.8%</strong>.</li>
<li>Asks: <em>"When the model raises an alarm, how often is it right?"</em> (Key in spam filters, account blocks).</li>
</ul>
</div>
<div class="ml-card">
<strong>3. Specificity: Recognizing negative cases</strong>
<ul>
<li>Specificity = TN / (TN + FP) = 660 / 789 = <strong>83.7%</strong>.</li>
<li>Complement: False Positive Rate FPR = 1 − Specificity = 16.3%.</li>
</ul>
<strong style="display:block;margin-top:0.45rem;">4. F1 Score: Balanced compromise</strong>
<ul>
<li>Harmonic mean 2 · (Prec · Rec) / (Prec + Rec) = <strong>0.685</strong>.</li>
<li>Reaches high values only when <strong>both Precision and Recall</strong> are high.</li>
</ul>
</div>
</div>

> **Memory aid:** **Recall** divides by all *actual positives* (guarding against missed FN); **Precision** divides by all *predicted positives* (guarding against false alarms FP).
<!-- notes -->
Both fractions share the same numerator TP = 346: Recall puts all 535 actual inpatients in the denominator, while Precision puts all 475 patients flagged for admission by the model in the denominator.
:::

### How Do You Lower the Threshold in Practice? Solving the Lecture 05 Hospital Problem

How do we actually change the decision threshold of an already trained model to cut down the 189 missed emergencies from [Lecture 05](/en/05-supervised-learning-classification/)?
- The default call `rf.predict(X_test)` hard-codes a cutoff of 0.50 (ties at exactly 0.50 are assigned to Class 0 by `scikit-learn`).
- Instead, we extract the estimated Class 1 (`inpatient`) probabilities via **`probs = rf.predict_proba(X_test)[:, 1]`** and compare them against our chosen threshold $\tau$ (*tau*, keeping $t$ unambiguously reserved for time/sequence steps throughout the course), in Python in a single line:
  `y_pred_30 = (rf.predict_proba(X_test)[:, 1] >= 0.30).astype(int)`

Which $\tau^*$ is optimal when a false alarm costs $C_{\text{FP}}$ and a missed case costs $C_{\text{FN}}$? For well-calibrated probabilities, decision theory yields the cost-optimal threshold [@fawcett2006roc]:
$$\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$$
If both errors cost the same ($C_{\text{FP}} = C_{\text{FN}}$), we get $\tau^* = 0.50$. If a missed inpatient emergency weighs, say, four times heavier than a precautionary follow-up exam ($C_{\text{FN}} = 4 \cdot C_{\text{FP}}$), the threshold drops to 0.20–**0.30**. Figure 7 shows the result on our 1,324 hospital test patients: lowering the cutoff to **$\tau = 0.30$** raises **Recall from 64.7% to 82.6%** and **cuts missed emergencies in half, from 189 down to 93** (while Precision drops from 72.8% to 55.7%):

:::book-only
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/en/06-krankenhaus-konfusionsmatrix-schwelle.png" alt="Two-panel chart on the 1,324 hospital test patients: Left shows the 2x2 confusion matrix of the Random Forest at default threshold 0.50 with TN = 660, FP = 129, red-highlighted FN = 189 missed emergencies (35.3% missed), and TP = 346 (Recall 64.7%); right shows the threshold curves from τ = 0.10 to 0.85, where lowering the threshold from 0.50 to the clinical threshold τ = 0.30 lifts Recall from 64.7% to 82.6% and halves missed emergencies from 189 to 93, while Precision and overall Accuracy decline" />
<span class="ml-caption"><strong>Figure 7:</strong> Left: confusion matrix for <code>rf.predict(X_test)</code> (τ = 0.50); right: threshold control via <code>(rf.predict_proba(X_test)[:, 1] &gt;= τ)</code>. At τ = 0.30, Recall rises to 82.6% [@sadikin2020ehr; @fawcett2006roc].</span>
</div>
:::

:::slides-only{minutes="3" subtitle="Solving the Lecture 05 Hospital Problem (189 → 93 Missed)"}
### Lowering the Threshold with `predict_proba`
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/figures/en/06-krankenhaus-konfusionsmatrix-schwelle.png" alt="Left: confusion matrix at threshold 0.50 with 189 missed emergencies; right: threshold curve halving missed emergencies to 93 at τ = 0.30" style="max-height:256px;width:auto;border-radius:6px;" />
</div>
<div class="ml-card" style="padding:0.42rem 0.78rem;">
<strong>Control without retraining [@sadikin2020ehr; @fawcett2006roc]:</strong> <code>y_pred = (rf.predict_proba(X_test)[:, 1] &gt;= 0.30).astype(int)</code> · Cost formula τ* = C<sub>FP</sub> / (C<sub>FP</sub> + C<sub>FN</sub>): for FN ≈ 2.3–4× FP we get <strong>τ ≈ 0.20–0.30</strong> → Missed emergencies <strong>189 → 93</strong> (Recall 64.7% → 82.6%).
</div>
</div>

> Using `predict_proba(X_test)[:, 1] >= τ`, we raise Recall deliberately at the expense of additional false alarms.
<!-- notes -->
Emphasize: the model itself is NOT retrained! We simply query its estimated admission probability with `predict_proba` and flag patients for medical review starting at 30% instead of waiting until 50%.
:::

### ROC Curve vs. Precision-Recall Curve: How to Read Both Charts

To compare two models independently of any single cutoff across **all possible thresholds $\tau$ between 0 and 1**, the computer sweeps $\tau$ step by step from 1.00 down to 0.00 and plots a point for each $\tau$ (Figure 8):

1. **Left: The ROC Curve (*Receiver Operating Characteristic*, area underneath: ROC-AUC [@fawcett2006roc]):**
   - **Y-axis:** **Recall ($\text{TPR} = \text{TP} / (\text{TP} + \text{FN})$)**, i.e., *what percentage of all actual buyers* are detected.
   - **X-axis:** **False Positive Rate ($\text{FPR} = \text{FP} / (\text{FP} + \text{TN})$)**, i.e., *what percentage of all non-buyers* are called unnecessarily. The further the curve arches toward the top left above the dashed random diagonal (0.500), the better the model ranks cases (1.000 = ideal).
   - **Why does the ROC curve look overly optimistic for rare target classes?** Our bank dataset contains 10,965 non-buyers (88.7% negatives). If at $\tau = 0.10$ the model calls 940 buyers along with **1,754 non-buyers in vain (FP)**, the ROC x-axis divides those 1,754 false alarms by all 10,965 non-buyers: $\text{FPR} = 1{,}754 / 10{,}965 = \mathbf{16.0\,\%}$. Because of that huge denominator of non-buyers, the point stays far to the left and ROC-AUC = 0.812 looks very impressive [@saito2015pr].
2. **Right: The Precision-Recall Curve (PR-AUC / *Average Precision* [@saito2015pr]):**
   - **X-axis:** **Recall** (67.5% of buyers found at $\tau = 0.10$).
   - **Y-axis:** **Precision ($\text{TP} / (\text{TP} + \text{FP})$)**, i.e., *what percentage of calls actually placed result in a subscription*. The thousands of correctly ignored non-buyers (TN) never enter this formula! At the exact same point $\tau = 0.10$, you immediately see that among the 940 + 1,754 = 2,694 calls placed, only **34.9% are actual hits** (PR-AUC = 0.488 compared to the 11.3% random base rate):

:::book-only
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/en/06-roc-vs-pr-kurve.png" alt="Side-by-side comparison of two curves for the same clean bank-marketing model on 12,357 test customers: Left shows the ROC curve with an apparently high ROC-AUC = 0.812, where at threshold τ = 0.10 the false positive rate of 16.0% looks small even though it hides 1,754 false alarms; right shows the Precision-Recall curve with PR-AUC = 0.488 versus the 11.3% random base rate, revealing directly at the same point τ = 0.10 that at 67.5% Recall, Precision drops to 34.9%" />
<span class="ml-caption"><strong>Figure 8:</strong> Every point on each curve corresponds to one threshold τ. Left: the <strong>ROC x-axis</strong> divides the 1,754 false alarms by all 10,965 non-buyers (16.0% looks small); right: the <strong>PR y-axis</strong> divides the 940 hits directly by all 2,694 calls placed (34.9% true hit rate) [@fawcett2006roc; @saito2015pr].</span>
</div>
:::

:::slides-only{minutes="2" subtitle="Comparing Models Across All Thresholds (1/2)"}
### The ROC Curve: Structure & Why It Misleads on Rare Classes
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/en/06-roc-kurve-einzeln.png" alt="ROC curve of the bank-marketing model with ROC-AUC = 0.812 and marker at τ = 0.10 (Recall 67.5%, FPR 16.0% representing 1,754 false alarms)" style="max-height:248px;width:auto;border-radius:6px;" />
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>How to read the ROC curve [@fawcett2006roc]</strong>
<ol>
<li><strong>Construction:</strong> Sweep threshold τ from 1.00 down to 0.00; each τ yields one point on the curve.</li>
<li><strong>Axes &amp; area (ROC-AUC):</strong> <strong>Y = Recall</strong> (% of buyers caught) vs. <strong>X = False Positive Rate</strong> FP / (FP + TN) (0.50 = random, 1.00 = ideal).</li>
<li><strong>Weakness on rare classes (τ = 0.10) [@saito2015pr]:</strong> 1,754 false alarms divided by <strong>all 10,965 non-buyers</strong> is only 16.0%; the many TNs make ROC-AUC = 0.812 look deceptively strong!</li>
</ol>
</div>
</div>
</div>

> **ROC rule of thumb:** For balanced classes (~50:50), **ROC-AUC** is a solid overall measure; when negatives (TN) heavily outnumber positives, however, the x-axis conceals thousands of false alarms.
<!-- notes -->
Walk through the yellow point τ = 0.10 step by step: the model calls 1,754 people in vain (FP). Because the ROC x-axis denominator includes all 10,965 non-buyers in the database (1,754 / 10,965 = 16.0%), the point stays far left and the curve looks deceptively strong.
:::

:::slides-only{minutes="2" subtitle="Comparing Models Across All Thresholds (2/2)"}
### The Precision-Recall Curve: True Hit Rate on Rare Classes
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/en/06-pr-kurve-einzeln.png" alt="Precision-Recall curve of the same bank-marketing model with PR-AUC = 0.488 versus 11.3% random base rate and marker at τ = 0.10 (Recall 67.5%, Precision 34.9% from 940 hits out of 2,694 calls)" style="max-height:248px;width:auto;border-radius:6px;" />
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>What the PR curve does differently [@saito2015pr]</strong>
<ol>
<li><strong>Different y-axis:</strong> Plots <strong>Recall (X)</strong> directly against <strong>Precision (Y)</strong> TP / (TP + FP) across all thresholds τ.</li>
<li><strong>No TN cushion:</strong> The 9,211 non-buyers never called (TN) drop out of the formula (random baseline = <strong>11.3% base rate</strong>).</li>
<li><strong>Same point τ = 0.10 read directly:</strong> Among 940 + 1,754 = 2,694 calls, only <strong>34.9% convert</strong> (nearly two thirds false alarms, PR-AUC = 0.488).</li>
</ol>
</div>
</div>
</div>

> **Reading rule after Saito & Rehmsmeier [@saito2015pr]:** Whenever the target class is rare (< 15–20%), use the **Precision-Recall Curve (PR-AUC)** because it directly shows how many alarms are true hits!
<!-- notes -->
Comparing directly against the previous slide delivers the aha moment: it is the exact same model and the exact same yellow point τ = 0.10! Here, the y-axis asks from the call center's perspective: "What percentage of our 2,694 calls actually lead to a contract?" Answer: 34.9%.
:::

And what if **concrete euro amounts** are available for false alarms and true hits? Then you do not need to guess an abstract compromise like the F1 score: for each candidate threshold $\tau$ (e.g., in 0.01 increments on validation data), you calculate the total business value directly from $\text{TP}(\tau)$ and $\text{FP}(\tau)$:
$$\text{Total Profit}(\tau) = \text{TP}(\tau) \cdot \text{Net Revenue per Hit} - \text{FP}(\tau) \cdot \text{Cost per False Alarm}$$
*(or minimize total cost $\text{FN}(\tau) \cdot C_{\text{FN}} + \text{FP}(\tau) \cdot C_{\text{FP}}$)* and pick the exact $\tau^*$ that maximizes euro profit or minimizes total loss!

:::slides-only{minutes="3" subtitle="Project Guidance"}
### Metric Guide & Optimizing with Euro Amounts

| Project Situation | Unsuitable | Right Approach |
|---|---|---|
| **Balanced classes (~50:50)** | Train Acc only | **Test Accuracy** &amp; **ROC-AUC** [@fawcett2006roc] |
| **Rare target class (< 15%)** | Accuracy / ROC-AUC alone | **PR-AUC** (*Average Precision*) &amp; **F1 Score** [@saito2015pr] |
| **Missed cases (FN) critical** *(triage)* | Threshold 0.50 | Set **minimum Recall** → lower threshold τ via `predict_proba` |
| **False alarms (FP) critical** *(spam)* | Recall alone | Enforce **high Precision** → raise threshold τ |
| **Quantifiable error costs &amp; gains** *(campaign, credit)* | Abstract metrics | For each τ, compute **Profit(τ) = TP(τ)·Net Revenue − FP(τ)·FP Cost** &amp; pick maximum τ*! |

> **Key takeaway:** Select the best probability model using **ROC-AUC or PR-AUC**, then set the **decision threshold $\tau^*$** using your domain cost or profit formula.
<!-- notes -->
Point specifically to the bottom row: as soon as the business unit can quantify what a false alarm (FP) costs and what a hit (TP) earns, this simple sum translates every confusion matrix straight into euros, just as we will do in the direct-marketing case study next!
:::

### Machine Learning on Imbalanced Data: Resampling vs. Calibration & Cost Threshold $\tau^*$

Whenever a target class is rare (such as 11.3% term-deposit subscriptions, 1% credit-card fraud, or 0.5% machine failures), older tutorials often recommend three reflexes to artificially rebalance the training data to 50:50:
1. **Class weighting in the loss (`class_weight="balanced"` in `scikit-learn`, `scale_pos_weight = N_neg / N_pos` in `XGBoost` [@chen2016xgboost] / `LightGBM`):** Every error on a rare positive case automatically receives a higher weight during training.
2. **Oversampling / SMOTE (*Synthetic Minority Over-sampling Technique*, Chawla et al. [@chawla2002smote]) & Undersampling:** The minority class is duplicated or filled in with synthetic intermediate points between neighbors, or the majority class is randomly thinned out. **Ironclad anti-leakage rule:** If you ever test resampling, it must run **exclusively inside the training folds of a pipeline** (e.g., `imblearn.pipeline.Pipeline`), **never** before `train_test_split` or before cross-validation, otherwise near-copies of the same cases appear in both training and test sets!
3. **The key research finding (van den Goorbergh et al., *JAMIA* [@vandengoorbergh2022imbalance]):** A comprehensive simulation and empirical study shows that artificial rebalancing (oversampling, undersampling, SMOTE, or `class_weight="balanced"`) **barely improves** the ranking power (ROC-AUC) of modern models, while systematically **destroying probability calibration**!

A direct experiment on our own bank-marketing dataset (12,357 test customers, true subscription rate **11.3%**) demonstrates this exact effect:
- **`HistGradientBoosting` on the original distribution:** ROC-AUC = 0.812, PR-AUC = 0.488, calibration error (*Brier Score* [@brier1950verification]) **0.075**, mean predicted subscription probability **11.2%** (almost identical to the real base rate!).
- **`HistGradientBoosting` with `class_weight="balanced"`:** ROC-AUC = 0.814, PR-AUC = 0.490 (virtually unchanged), yet the Brier Score **doubles to 0.152** and the mean predicted probability shoots up artificially to **37.7%**! For `LogisticRegression`, ROC-AUC stays identical (0.803) and PR-AUC dips slightly (0.468 → 0.462), while the mean estimate is distorted to **39.1%**.

That immediately breaks our cost formula $\tau^* = C_{\text{FP}} / (C_{\text{FP}} + C_{\text{FN}})$ on uncalibrated, artificially rebalanced models! **The proven workflow for imbalanced data is therefore:** train the model first on the **unchanged real class proportions**, compare ranking quality via **PR-AUC**, and control decisions via the **cost-optimal threshold $\tau^*$** (only when extreme rarity $< 0.1\%$ prevents a model from learning any structure at all is it worth testing `class_weight` or SMOTE **strictly inside the pipeline**, followed by **recalibration** via `CalibratedClassifierCV`).

:::slides-only{minutes="3" subtitle="Class Imbalance Pitfall"}
### Imbalanced Data: Why Threshold $\tau^*$ Usually Beats SMOTE
<div class="ml-cols">
<div class="ml-card">
<strong>Common Training Tweaks &amp; Risk</strong>
<ul>
<li><strong>Class weights:</strong> <code>class_weight="balanced"</code> / <code>scale_pos_weight</code> weight rare cases higher.</li>
<li><strong>SMOTE [@chawla2002smote] / resampling:</strong> Synthetic minority samples are allowed <strong>only inside the training pipeline</strong> (never before split/CV!).</li>
<li><strong>Finding (van den Goorbergh et al. [@vandengoorbergh2022imbalance]):</strong> Discrimination (AUC) barely rises, while <strong>probabilities become severely distorted</strong>!</li>
</ul>
</div>
<div class="ml-card">
<strong>Measurement on Our Bank Data (True: 11.3%)</strong>
<ul>
<li><strong>Original HGB:</strong> PR-AUC = 0.488, mean estimate <strong>11.2%</strong> (calibrated; Brier = 0.075 [@brier1950verification]).</li>
<li><strong>With <code>class_weight="balanced"</code>:</strong> PR-AUC = 0.490, yet estimate jumps to <strong>37.7%</strong> (Brier = 0.152)!</li>
<li><strong>Standard path:</strong> Keep original data → compare via <strong>PR-AUC</strong> → steer decisions via <strong>τ*</strong>.</li>
</ul>
</div>
</div>

> **Rule of thumb:** Artificial balancing distorts probabilities [@vandengoorbergh2022imbalance]; start with the original distribution + PR-AUC + cost threshold $\tau^*$!
<!-- notes -->
A widespread misconception in practice is: "With a 10% minority class, you must immediately apply SMOTE." Our own experiment on the 41,188 bank calls confirms van den Goorbergh et al. (2022) directly: PR-AUC stays practically unchanged (0.488 vs. 0.490), yet probabilities inflate by more than a factor of 3 (37.7% instead of 11.3%), breaking every euro-cost formula for τ*!
:::

:::slides-only{layout="section" minutes="0.5"}
# In Detail III: Bayes' Theorem & the Base-Rate Fallacy
## Set Diagram, Rapid COVID-19 Test & Natural Frequencies
:::

### Bayes' Theorem: Set Diagram, 3-Step Flow, and Rapid COVID-19 Tests

Let us now turn to the **Base-Rate Fallacy**, founded mathematically by **Thomas Bayes** [@bayes1763essay] and made famous in medicine by **David M. Eddy** [@eddy1982clinical]: in Eddy's study on breast cancer screening (1% base rate / prevalence, roughly 80% sensitivity and 90% specificity; exact values 79.2% sensitivity and 90.4% specificity → 7.7%), the true probability of disease given a positive result was only **7.7%**; nevertheless, **95 out of 100 surveyed physicians** estimated it at around **75%** because they confused $P(\text{Test}+ \mid \text{Sick})$ (sensitivity) with the reverse question $P(\text{Sick} \mid \text{Test}+)$! Even in our more accurate opening example (1% prevalence, 99% sensitivity, 95% specificity), the true hit rate is only **16.7%**.

:::slides-only{minutes="2.5" subtitle="Core Problem of Conditional Probabilities"}
### The Screening Problem (after Eddy): Never Swap the Two Directions
<div class="ml-cols">
<div class="ml-card">
<strong>Known Test Properties (Manufacturer Specs)</strong>
<ul>
<li><strong>Base rate (prevalence) Pr(Sick):</strong> Share of actually sick people in the group (e.g., 1%).</li>
<li><strong>Sensitivity Pr(Test + | Sick):</strong> Share of cases detected among the sick (e.g., 99%).</li>
<li><strong>Specificity Pr(Test − | Healthy):</strong> Share of correct clearances among the healthy (e.g., 95% → 5% false-alarm rate).</li>
</ul>
</div>
<div class="ml-card">
<strong>Quantity Needed in Practice: Pr(Sick | Test +)</strong>
<ul>
<li><strong>Eddy's finding [@eddy1982clinical]:</strong> At 1% prevalence (exact 79.2% sens. and 90.4% spec. → 7.7%), <strong>95 of 100 doctors estimated ~75%</strong>; the true value was only <strong>7.7%</strong>.</li>
<li><strong>Even at 99% / 95% [@bayes1763essay]:</strong> True value is only <strong>16.7%</strong> (5 of 6 alarms are false alarms).</li>
<li><strong>Cause:</strong> The 5% false alarms apply to a healthy group that is <strong>99 times larger</strong>!</li>
</ul>
</div>
</div>

> **Core distinction:** $P(\text{Test}+ \mid \text{Sick})$ (*Sensitivity*) and $P(\text{Sick} \mid \text{Test}+)$ (*reliability of a positive result*) are two completely different probabilities!
<!-- notes -->
Mixing up the conditioning direction is the heart of the base-rate fallacy: for a rare disease, "almost every sick person tests positive" does NOT mean "almost every positive test comes from a sick person"!
:::

Why this happens and how to compute $P(\text{Sick} \mid \text{Test}+)$ as well as the false-alarm share $P(\text{Healthy} \mid \text{Test}+)$ step by step is shown in Figure 9: on the left as a **set diagram** and on the right as a **two-path 3-step flowchart**, using a **rapid COVID-19 antigen test** meeting the minimum criteria of Germany's Paul-Ehrlich-Institut and Robert Koch Institute (**80% sensitivity**, **97% specificity**, i.e., a 3% false-alarm rate among uninfected individuals [@pei2020antigentest]):

1. **Step 1 (Multiply along both paths):** In **summer during low incidence (0.5% prevalence**, $P(\text{Sick}) = 0.005$, $P(\text{Healthy}) = 0.995$), infected individuals yield $0.005 \cdot 0.80 = 0.0040$ true hits (0.40% of everyone), while the 99.5% healthy individuals yield $0.995 \cdot 0.03 = 0.02985$ false alarms (2.99% of everyone, the red area in the set diagram!).
2. **Step 2 (Add):** Together, $P(\text{Test}+) = 0.0040 + 0.02985 = 0.03385$ (3.39%) of all people tested see a positive line (the dashed frame in the set diagram).
3. **Step 3 (Divide by $P(\text{Test}+)$):** The share of actually infected people among all positive rapid tests in summer is only $0.0040 / 0.03385 = \mathbf{11.8\,\%}$, while **88.2%** ($0.02985 / 0.03385$) are false alarms (which is why a confirmatory PCR test was mandatory in summer!).
- **Contrast during a winter wave or with clear symptoms (15% prevalence, $P(\text{Sick}) = 0.15$):** The exact same rapid test now produces $0.15 \cdot 0.80 = 0.1200$ true hits versus only $0.85 \cdot 0.03 = 0.0255$ false alarms $\Rightarrow 0.1200 / 0.1455 = \mathbf{82.5\,\%}$ **true hit rate** (only 17.5% false alarms)!

:::slides-and-book{minutes="3.5" subtitle="Area Diagram & 3-Step Flowchart" title="Bayes' Theorem in a Set Diagram & 3-Step Flowchart (Rapid COVID-19 Test)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/06-bayes-mengendiagramm-rechenweg.drawio.svg" alt="Two-part diagram of Bayes' Theorem: Left shows the set diagram of all tested individuals (100%), containing the small green subset Sick Pr(Sick) on the left overlaid by the dashed frame of all positive tests Pr(Test +), which splits into the small dark-green True Hits (TP) block and the much larger red False Alarms among Healthy (FP) block; right shows the two-path 3-step flowchart for a rapid COVID-19 test (80% sensitivity, 97% specificity, summer prevalence 0.5%): from the left path Pr(Sick) = 0.005 and right path Pr(Healthy) = 0.995, 1. Multiply produces 0.0040 true hits and 0.02985 false alarms, 2. Add combines both into Pr(Test +) = 0.03385, and 3. Divide yields side by side Pr(Sick | Test +) = only 11.8% and False Alarm Pr(Healthy | Test +) = 88.2% (below, the contrast with a winter wave at 15% prevalence and an 82.5% true hit rate)" />
<span class="ml-caption"><strong>Figure 9:</strong> Left: the <strong>set diagram</strong> shows visually why at low prevalence Pr(Sick) the red false-alarm region dominates inside the dashed Test-+ box. Right: the <strong>two-path 3-step flowchart</strong> computes for the same rapid COVID-19 test (80% / 97% [@pei2020antigentest]) an 11.8% hit rate (88.2% false alarms) in summer versus 82.5% during a winter wave [@bayes1763essay].</span>
</div>

> **Practical takeaway from rapid COVID-19 tests:** The reliability of a positive test is not a fixed device constant; it rises and falls dramatically with the current **base rate (prevalence)**!
<!-- notes -->
This slide brings together the set diagram, 3-step flow, and rapid COVID-19 test numbers (80% / 97%) in one view. On the left, the area sizes immediately show why the red FP rectangle dominates. On the right, comparing summer (0.5% -> 11.8%) against winter (15% -> 82.5%) proves why the same test required PCR confirmation in summer.
:::

The same calculation works even faster without any decimals using **natural frequencies** on 1,000 individuals after **Gerd Gigerenzer and Ulrich Hoffrage** [@gigerenzer1995frequencies] (Figure 10). At the same time, the right side of Figure 10 shows the practical remedy when prevalence is low. If you send the ~60 people who tested positive in our 1% screening (99% sensitivity / 95% specificity) to a **conditionally independent second confirmatory test**, those individuals already start with a **16.7% updated base rate**. The second test filters out 95% of the 50 false alarms (leaving only ~2.5 false alarms alongside ~10 sick individuals) and lifts the hit rate to **79.8%** (or over 98% with a high-specificity PCR test):

:::slides-and-book{minutes="3" subtitle="Natural Frequencies & Second Test" title="The 1,000-Person Frequency Tree & Rescue via a 2nd Confirmatory Test"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/06-bayes-haeufigkeitsbaum.drawio.svg" alt="Frequency tree for 1,000 tested people at 1% prevalence: Left branch has 10 actually sick people, of whom at 99% sensitivity roughly 10 test positive (TP, exact 9.9); right branch has 990 actually healthy people, of whom at 95% specificity roughly 940 stay negative (TN), yet 5% trigger roughly 50 false alarms (FP, exact 49.5). At the bottom both merge into roughly 60 positive alarms (10 sick + 50 healthy), yielding only a 16.7% true hit rate; the green box on the right shows how an independent second confirmatory test on these 60 people filters out 95% of the 50 false alarms and raises the hit rate to 79.8%" />
<span class="ml-caption"><strong>Figure 10:</strong> The same Bayesian calculation in natural frequencies on 1,000 people (9.9 / 59.4 = 16.7%) alongside the effect of an independent second confirmatory test (79.8%) [@gigerenzer1995frequencies; @bayes1763essay].</span>
</div>

> **Mental-math rule:** Translate percentages immediately into 1,000 or 10,000 concrete cases, and always back up alarms for rare events with a **second independent verification stage**!
<!-- notes -->
Both tools together give complete mastery: the set diagram + 3-step scheme for probabilities Pr(...), and the 1,000-person tree for error-free mental math in 20 seconds! On the right, emphasize the system-architecture consequence: rapid test -> PCR, mammogram -> biopsy, AI fraud score -> push approval in the banking app.
:::

:::vertiefung{title="Deep Dive: Formal Bayes' Theorem, Sequential Updating & the Bridge to Naive Bayes"}
The 3-step flowchart (Figure 9) and the frequency tree (Figure 10) correspond exactly to **Bayes' Theorem** [@bayes1763essay]. Letting $S$ denote the event *"person is sick"* and $+$ denote *"test is positive,"* the **posterior probability** $P(S \mid +)$ is given by:

$$P(S \mid +) = \frac{P(+ \mid S) \cdot P(S)}{P(+)} = \frac{P(+ \mid S) \cdot P(S)}{P(+ \mid S)\cdot P(S) + P(+ \mid \neg S)\cdot P(\neg S)}$$

For our screening example with **prior base rate** $P(S) = 0.01$ ($P(\neg S) = 0.99$), **sensitivity** $P(+ \mid S) = 0.99$, and **false-positive rate** $P(+ \mid \neg S) = 1 - 0.95 = 0.05$, we obtain:

$$P(S \mid +) = \frac{0.99 \cdot 0.01}{0.99 \cdot 0.01 + 0.05 \cdot 0.99} = \frac{0.0099}{0.0099 + 0.0495} = \frac{0.0099}{0.0594} = \frac{1}{6} \approx \mathbf{0.1667\;(16.7\,\%)}$$

In **sequential Bayesian updating**, this *posterior* $P_1(S) = \frac{1}{6}$ becomes the new *prior* for a **conditionally independent** second test $+_2$ (independent error sources given the true state $S$ or $\neg S$: running the same faulty sensor twice on the same sample would *not* be independent, whereas a second measurement method is):

$$P(S \mid +_1, +_2) = \frac{0.99 \cdot \frac{1}{6}}{0.99 \cdot \frac{1}{6} + 0.05 \cdot \frac{5}{6}} = \frac{0.99}{0.99 + 0.25} = \frac{0.99}{1.24} \approx \mathbf{0.7984\;(79.8\,\%)}$$

The **Naive Bayes classifier** from [Lecture 05](/en/05-supervised-learning-classification/) [@hand2001naivebayes] applies the very same principle: it starts from the class frequency $P(y = 1)$ in the training set and multiplies in the individual feature likelihoods $P(x_1 \mid y=1) \cdots P(x_p \mid y=1)$ step by step. *(Probability foundations are reviewed in [Appendix B](/en/appendix-b-mathematics/).)*
:::

#### Interactive Lab 1: Bayes' Theorem & Rapid COVID-19 Tests

In the first lab, you explore the **Base-Rate Fallacy** directly via natural frequencies on 10,000 individuals: switch between the rare diagnosis (1.0%) and the **rapid COVID-19 test in summer (0.5%) vs. winter (15.0%)**, or drag sensitivity and specificity in fine 0.1% increments all the way up to 99.9%:

:::marimo{title="Lab 1: Bayes' Theorem & Rapid COVID-19 Tests" source="/notebooks/en/marimo/06_bayes_rapid_test.py" description="Compare medical screening (1% prevalence) and rapid COVID-19 tests at summer (0.5%) vs. winter incidence (15%) on 10,000 people, and inspect how much a 2nd confirmatory test boosts the hit rate."}
:::

:::slides-only{minutes="2.5" subtitle="Live Experiment · Bayes' Theorem"}
### Live Demo (Lab 1): Bayes' Theorem & Rapid COVID-19 Tests
<iframe src="/marimo/en/06_bayes_rapid_test/index.html?embed=slide" title="Interactive simulator for Bayes' Theorem and rapid COVID-19 tests on 10,000 people" class="ml-demo-iframe"></iframe>

> **Try it out:** Use the preset selector to toggle between *Rapid COVID-19 Test Summer* (0.5% → 11.8% hit rate) and *Winter* (15.0% → 82.5%), then slide specificity up to 99.9% and watch false alarms plummet!
<!-- notes -->
Switch directly in the dropdown from Summer (0.5% -> 11.8%) to Winter (15% -> 82.5%), then show why for rare events it is above all ultra-high specificity (e.g., 99.9% for PCR) or a 2nd confirmatory test that makes the breakthrough.
:::

---

## Case Study

*Level 2: Complete Real-World Detective Case with an Open UCI Dataset*

:::slides-only{layout="section" minutes="0.5"}
# Case Study: Bank Direct Marketing
## 41,188 Calls Across the Accuracy Paradox, Data Leakage, Financial Crisis & Euro Profit
:::

### Starting Point and the 88.7% Majority Baseline

In our case study, we analyze a real-world business dataset: the **direct marketing campaigns of a Portuguese bank** collected by **Sérgio Moro, Paulo Cortez, and Paulo Rita** (`datasets/bank_marketing.csv`, 41,188 phone contacts between **May 2008 and November 2010**, license **CC BY 4.0** [@moro2014bank; @moro2014bankdataset]).

Before placing each call, a classification model must predict from 20 features (age, job, marital status, education, loan status, prior contacts, and macroeconomic interest-rate and employment indicators such as the 3-month Euribor `euribor3m`) whether a customer will **subscribe to a term deposit (`y = yes`, Class 1)** or decline (`y = no`, Class 0).

The target distribution exposes the **Accuracy Paradox** immediately:
- Out of 41,188 contacted individuals, **36,548 (88.73%)** declined; only **4,640 (11.27%)** subscribed.
- A `DummyClassifier(strategy="most_frequent")` that recommends **calling nobody** immediately achieves **88.73% test accuracy**, yet generates **€0 campaign profit** (Recall = 0.0%). Any useful model must therefore prove itself on PR-AUC and real euro profit.

:::slides-only{minutes="2.5" subtitle="Real-World Dataset (Moro, Cortez & Rita)"}
### Bank Direct Marketing Case Study: 41,188 Calls & the 88.7% Baseline
<div class="ml-cols">
<div class="ml-card">
<strong>The UCI Bank Marketing Dataset [@moro2014bank; @moro2014bankdataset]</strong>
<ul>
<li><strong>Scope:</strong> 41,188 phone contacts of a Portuguese bank (CC BY 4.0), ordered chronologically from <strong>May 2008 to November 2010</strong>.</li>
<li><strong>Features:</strong> Client profile (age, job, education, loans), prior contacts, &amp; macro indicators (<code>euribor3m</code>, employment).</li>
<li><strong>Target <code>y</code>:</strong> Term-deposit subscription (<code>yes</code> = 1) or refusal (<code>no</code> = 0).</li>
</ul>
</div>
<div class="ml-card">
<strong>Starting Point: The Accuracy Paradox</strong>
<ul>
<li><strong>88.73%</strong> decline (36,548); only <strong>11.27%</strong> subscribe (4,640).</li>
<li>A <code>DummyClassifier</code> (<em>"call nobody"</em>) immediately hits <strong>88.73% accuracy</strong> with <strong>0% Recall</strong> and <strong>€0 profit</strong>.</li>
<li><strong>Mission:</strong> Audit for leaks, analyze the timeline, and optimize <strong>euro profit</strong>.</li>
</ul>
</div>
</div>

> **What makes this case study special:** On a single dataset, we can examine **class imbalance, target leakage, temporal drift, and asymmetric costs** together.
<!-- notes -->
Tie back to student project submissions on this dataset: looking at 90% accuracy without a baseline makes a model seem very strong, even though doing nothing already delivers 88.73%!
:::

### Error Analysis: The `duration` Leak and the Financial-Crisis Interest-Rate Drop

If you train a `HistGradientBoostingClassifier` ensemble unchecked on all 20 columns of the dataset, it achieves a seemingly very high **ROC-AUC of 0.950** (PR-AUC = 0.675, 91.85% accuracy, Figure 11 left), with the column **`duration`** clearly dominating Feature Importance.

This is textbook **Target Leakage** [@moro2014bank; @kaufman2012leakage]: `duration` records the **length of the phone call in seconds**. If someone hangs up after 10 seconds, `y = no`; if a consultation lasts 12 minutes, a subscription frequently follows. Before the call center dials a number tomorrow morning, however, `duration` is unknown! Once we drop this future column (`df.drop(columns=["y", "duration"])`), the metrics settle to the true pre-call predictive performance (Figure 11 center): **ROC-AUC = 0.812** and **PR-AUC = 0.488** (at threshold 0.50, Recall is 24.2%).

At the same time, the dataset captures the impact of the **2008–2010 global financial crisis** (Figure 11 right): replacing the random 70/30 split with a **temporal split** (first 70% of rows through summer 2009 for training, final 30% through late 2010 as a future test) causes **ROC-AUC to plunge from 0.812 to 0.565** (Recall at 0.50: 0.0%). During the training period, the 3-month Euribor averaged **4.69%** with a **5.57%** subscription rate; after central-bank rate cuts, it dropped to **1.14%** in the test period (**Data Drift**), while the subscription rate rose to **24.55%** (**combined Data and Concept Drift** [@gama2014drift]):

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

# 1. Remove future column 'duration' before modeling
bm = pd.read_csv("datasets/bank_marketing.csv", sep=";")
y, X_clean = (bm["y"] == "yes").astype(int).to_numpy(), bm.drop(columns=["y", "duration"])
cat_c = X_clean.select_dtypes(include=["object", "string"]).columns.tolist()
num_c = X_clean.select_dtypes(exclude=["object", "string"]).columns.tolist()
prep = ColumnTransformer([("num", StandardScaler(), num_c),
                          ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_c)])
pipe = make_pipeline(prep, HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, max_iter=200, random_state=42))

# 2. Random split (same market regime) vs. Temporal split (financial crisis 2008->2010)
X_train, X_test, y_train, y_test = train_test_split(X_clean, y, test_size=0.30, random_state=42, stratify=y)
s = int(len(bm) * 0.70)
print("Random-Split PR-AUC:", round(average_precision_score(y_test, pipe.fit(X_train, y_train).predict_proba(X_test)[:, 1]), 3),
      "| Time-Split PR-AUC:", round(average_precision_score(y[s:], pipe.fit(X_clean.iloc[:s], y[:s]).predict_proba(X_clean.iloc[s:])[:, 1]), 3))
```

Without `duration`, PR-AUC reaches 0.488 within the same market regime (more than four times the 0.113 base rate), whereas the interest-rate shift across 2009 makes regular retraining on recent data essential.

:::slides-and-book{minutes="3.5" subtitle="Target Leakage & Drift on Real Data" title="Direct Marketing Analysis: Target Leakage (duration) & Financial-Crisis Drift"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/06-bank-leakage-und-drift.png" alt="Grouped bar chart of ROC-AUC (blue) and PR-AUC (green) across three scenarios on the bank-marketing dataset: 1. With duration column (Target Leakage, red warning box Mirage accuracy): ROC-AUC = 0.950, PR-AUC = 0.675; 2. Without duration on clean random split (green box Real pre-call performance): ROC-AUC = 0.812, PR-AUC = 0.488; 3. Without duration on temporal split 2008/09 to 2010 (yellow box Euribor falls from 4.69% to 1.14%, retraining needed): ROC-AUC = 0.565, PR-AUC = 0.294" />
<span class="ml-caption"><strong>Figure 11:</strong> Three evaluations of the same dataset: keeping <code>duration</code> creates unusable mirage performance (ROC-AUC = 0.950, left); dropping <code>duration</code> yields 0.812 / PR-AUC = 0.488 (center), yet without retraining the model loses substantial discrimination after the financial-crisis rate drop (0.565, right) [@moro2014bank; @kapoor2023leakage; @gama2014drift].</span>
</div>

> **Two findings:** `duration` must be removed as **Target Leakage**, and macroeconomic features like interest rates require ongoing **drift monitoring with retraining** in production.
<!-- notes -->
All three pairs of bars reflect real project experience: on the left, a model that cannot be deployed before dialing because `duration` does not exist yet; in the middle, genuine predictive power under stable conditions; on the right, the drop in performance when a 2008 interest-rate model keeps running unchanged in the low-rate year 2010.
:::

### From Probability Score to Euro Profit: Finding the Optimal Threshold

Let us now evaluate our leak-free model commercially within a current market regime (12,357 test customers, including 1,392 actual subscribers):
- Each phone call costs **€8** ($C_{\text{FP}} = 8\,\text{EUR}$ for a wasted call).
- Each signed term-deposit contract yields **€80** in gross contribution margin, leaving **+€72 net revenue** per True Positive after subtracting the €8 call cost (those exact €72 are what the bank foregoes on a missed buyer: $C_{\text{FN}} = 72\,\text{EUR}$).

Plugging these amounts into our threshold formula, a call already pays off starting at an estimated subscription probability of:
$$\tau_{\text{theor}}^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{8\,\text{EUR}}{8\,\text{EUR} + 72\,\text{EUR}} = \frac{8\,\text{EUR}}{80\,\text{EUR}} = \mathbf{0.10\;(10\,\%)}$$
Starting at a 10% chance of success, the expected revenue ($0.10 \times 80\,\text{EUR} = 8\,\text{EUR}$) already covers the cost of the call. Evaluating $\text{Profit}(\tau) = \text{TP}(\tau)\cdot 72\,\text{EUR} - \text{FP}(\tau)\cdot 8\,\text{EUR}$ across all thresholds (Figure 12), the default threshold $\tau = 0.50$ brings in only +€22,984. Around $\tau = 0.10$ (+€53,648) to **$\tau^* = 0.125$**, by contrast, the campaign reaches its highest profit of **+€54,384** with 2,292 targeted calls. *(In production projects, you fix $\tau^*$ without leakage via the cost formula or 5-fold cross-validation on `X_train` before evaluating `X_test`; in the companion notebook, `cross_val_predict` yields exactly $\tau^* = 0.100$ and achieves +€53,648 on `X_test`, almost identical to the test peak.)*

:::slides-and-book{minutes="3.5" subtitle="Business Decision Under Error Costs" title="Profit Curve on 12,357 Bank Customers: Cost Optimum Near 0.125 vs. Default 0.50"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/06-bank-gewinnkurve.png" alt="Profit curve in thousands of euros across decision threshold τ from 0.00 to 0.80 on 12,357 test customers at €8 cost per call and €80 revenue per contract: horizontal at €0 sits the majority dummy (0 calls, 88.7% accuracy); on the left at τ = 0.00 (calling all 12,357 blindly) only +€12,504 remains; the green curve climbs steeply to its peak at cost optimum τ* = 0.125 with +€54,384 profit from 2,292 targeted calls and falls on the right to only +€22,984 at default threshold τ = 0.50" />
<span class="ml-caption"><strong>Figure 12:</strong> Commercial evaluation on 12,357 test customers (€8 call cost, €80 revenue per contract): a threshold near 8 / 80 = 0.10 (τ* = 0.125) more than doubles profit compared to the default threshold of 0.50 [@moro2014bank].</span>
</div>

> **Economic takeaway:** At €8 per call and €80 per contract, the optimal threshold sits near **8 / 80 = 0.10 ($\tau^* = 0.125$)**: with just **18.5% of the calls**, the campaign generates **+€54,384 profit** versus +€22,984 at $\tau = 0.50$ and +€12,504 from calling everyone indiscriminately.
<!-- notes -->
The curve shows directly how Profit(τ) = TP(τ) · €72 − FP(τ) · €8 behaves: on the right at τ = 0.50, accuracy is highest (90.17%), yet far too few prospects are called; on the left at τ = 0.125, euro profit peaks.
:::

The table below compares all four strategies across the **12,357 test customers** (including 1,392 actual subscribers; economics: €8 cost per call, €80 revenue per contract):

:::slides-and-book{minutes="3" subtitle="Case Study Bottom Line" title="Four Direct-Marketing Strategies Compared (12,357 Customers)"}
| Strategy | Calls | Contracts (TP) | Recall | Precision | Accuracy | Profit |
|---|---:|---:|---:|---:|---:|---:|
| **1. Call nobody** (`Dummy`, τ&nbsp;>&nbsp;1) | 0 | 0 | 0.0% | 0.0% | 88.7% | **€0** |
| **2. Call everyone** (τ&nbsp;=&nbsp;0.00) | 12,357 | 1,392 | 100.0% | 11.3% | 11.3% | **+€12,504** |
| **3. Default threshold** (τ&nbsp;=&nbsp;0.50) | 497 | 337 | 24.2% | 67.8% | **90.2%** | **+€22,984** |
| **4. Cost optimum** (τ*&nbsp;=&nbsp;0.125) | **2,292** | **909** | **65.3%** | **39.7%** | 84.9% | **+€54,384** |

> **Core message of the table:** The most profitable strategy (+€54,384) has a **lower accuracy (84.9%) than doing nothing (88.7%)**, while cutting call volume by 81.5% compared to calling everyone. Models estimate probabilities; the cost-based threshold turns them into good decisions.
<!-- notes -->
Important practical conclusion: if management held a team strictly to maximizing accuracy, Strategy 3 would win (90.2% accuracy, yet over €31,000 less profit than Strategy 4).
:::

*For hands-on practice, verified companion notebooks are available at [`06_direct_marketing_evaluation.ipynb`](/notebooks/en/exercises/06_direct_marketing_evaluation.ipynb) (exercise) and [`06_direct_marketing_evaluation_solution.ipynb`](/notebooks/en/solutions/06_direct_marketing_evaluation_solution.ipynb) (complete solution).*

#### Interactive Lab 2: Confusion Matrix, Threshold & Profit Curve

In the second lab, you control the **decision threshold $\tau$ from 0.00 to 1.00** directly on the real data of both case studies: on the **Emergency Room (1,324 patients)**, the right panel displays the actual **Recall, Precision, and Accuracy curves** with an adjustable clinical minimum Recall; switching to **Bank Direct Marketing (12,357 customers)** updates the right panel to the commercial **profit curve in euros**:

:::marimo{title="Lab 2: Confusion Matrix, Threshold & Profit Curve" source="/notebooks/en/marimo/06_threshold_profit_curve.py" description="Control threshold τ ∈ [0.00, 1.00] on the real data of the emergency room (1,324 patients: Recall, Precision & missed emergencies) and bank direct marketing (12,357 customers: euro profit curve)."}
:::

:::slides-only{minutes="3" subtitle="Live Experiment · Threshold & Profit Curve"}
### Live Demo (Lab 2): Confusion Matrix, Threshold & Profit Curve
<iframe src="/marimo/en/06_threshold_profit_curve/index.html?embed=slide" title="Interactive simulator for confusion matrix, clinical recall control, and euro profit curve" class="ml-demo-iframe"></iframe>

> **Try it out:** On *Emergency Room*, lower the threshold from 0.50 to 0.30 (189 → 93 missed emergencies), then switch to *Bank Direct Marketing*: the euro profit curve peaks around $\tau^* \approx 0.12\text{–}0.13$ (test the boundary values $\tau = 0.00$ and $\tau = 1.00$ as well!).
<!-- notes -->
Briefly demonstrate both datasets: on Emergency Room, you see Recall, Precision, and Accuracy in percent on the right and FN cut in half at τ = 0.30; switching to Bank Direct Marketing flips the right chart to the profit curve in euros!
:::

---

## Summary

*Level 2: Practical Checklist Before Deploying Any Model*

:::slides-only{layout="section" minutes="0.5"}
# Summary & Outlook
## Practical Checklist, Cloud Operations (MLOps) & Outlook to Part III
:::

### Practical Checklist: Seven Audit Points Before Every Model Deployment

Before signing off on a model in your term project ([Appendix D](/en/appendix-d-term-project/)), a thesis, or industry practice, verify these **seven points**:

1. **Did it beat the baseline?** Does the model clearly outperform both the `Dummy` baseline *and* a simple linear or logistic reference on the domain-appropriate primary metric [@ng2018yearning]?
2. **Does the split match the data structure?** Were timestamps split chronologically, repeated records per individual grouped (`GroupKFold`), and standard tables split with stratification (`StratifiedKFold`) [@kohavi1995cv]?
3. **Is every column free of future knowledge (*Target Leakage*)?** Was every feature value already known *before* prediction time [@kaufman2012leakage; @kapoor2023leakage]?
4. **Is preprocessing wrapped inside a `Pipeline`?** Why not do it manually? Because during 5-fold cross-validation, `X_train` is split five times internally, and only a `Pipeline` guarantees that scaling and imputation are fit exclusively on the four active training folds in each run!
5. **Did the held-out test set remain untouched during tuning?** Were model selection and hyperparameters (`RandomizedSearchCV` [@bergstra2012randomsearch]) decided solely via cross-validation on `X_train`?
6. **Does the metric fit the class distribution?** For rare target classes (< 15–20%), did you rely on the confusion matrix and **PR-AUC** rather than bare Accuracy or ROC-AUC [@saito2015pr], and did you keep probabilities unresampled and calibrated [@vandengoorbergh2022imbalance]?
7. **Are threshold $\tau$, base rate (Bayes), and drift accounted for?** Was $\tau$ tuned to real error costs (`predict_proba >= τ`), was the hit rate checked against true prevalence [@gigerenzer1995frequencies], and is monitoring against drift planned [@gama2014drift]?

:::slides-only{minutes="2.5" subtitle="Summary · For Your Term Project"}
### Practical Checklist: 7 Audit Points Before Every Model Deployment
<div class="ml-cols">
<div class="ml-card">
<strong>Data &amp; Leak Protection (Phases 1–3)</strong>
<ol>
<li><strong>Baseline beaten?</strong> Clear margin over <code>Dummy</code> &amp; simple reference.</li>
<li><strong>Matching split?</strong> Temporal for time series, grouped for repeated subjects, otherwise stratified.</li>
<li><strong>No future knowledge?</strong> Every column known <em>before</em> the decision (no <code>duration</code> leak).</li>
<li><strong>Preprocessing in <code>Pipeline</code>?</strong> Prevents fold leaks inside 5-fold CV; <code>X_test</code> stays untouched until the end.</li>
</ol>
</div>
<div class="ml-card">
<strong>Decision &amp; Operations (Phases 4–5)</strong>
<ol start="5">
<li><strong>Right curve chosen?</strong> For rare classes, <strong>PR-AUC</strong> instead of bare Accuracy / ROC-AUC [@saito2015pr].</li>
<li><strong>Threshold τ set by costs?</strong> Via <code>predict_proba &gt;= τ</code> instead of fixed 0.50 (without breaking calibration [@vandengoorbergh2022imbalance]).</li>
<li><strong>Prevalence &amp; drift checked?</strong> Base rate (Bayes) verified &amp; live monitoring planned.</li>
</ol>
</div>
</div>

> **Key takeaway:** A solid standard model with sound evaluation delivers more reliable results in practice than a complex model with an unnoticed data leak.
<!-- notes -->
These seven questions work directly as a pre-submission checklist for the students' own term projects (Appendix D).
:::

---

## Outlook

*Beyond Lecture Scope: MLOps in the Cloud & Launch into Part III*

What does it take for an evaluated model like our **system examples from [Lecture 01](/en/01-introduction-and-overview/)** to run reliably in ongoing cloud operations (Amazon Web Services, Google Cloud, or Microsoft Azure)?

**D. Sculley et al.** at Google Research showed in *Hidden Technical Debt in Machine Learning Systems* that the actual ML model code often accounts for only about **5%** of a production system [@sculley2015debt]. The surrounding building blocks are grouped under **MLOps (*Machine Learning Operations*)**. Figure 13 shows a real cloud reference architecture for fraud detection [@aws2020frauddetection] with three color-framed functional zones:

1. **Zone 1: Real-Time Interface & Orchestration (*Amazon API Gateway + AWS Lambda*):** Checks permissions and authentication for incoming requests (such as a card payment at checkout), invokes the models via a lightweight serverless function, and returns the result within milliseconds without keeping expensive training servers running around the clock.
2. **Zone 2: Model Inference & Model/Data Storage (*Amazon SageMaker + Amazon S3*):** Object storage (*S3*) holds historical training data along with **versioned model artifacts (*Model Registry*)**. Notable for our course: in this reference architecture, an **unsupervised anomaly detector** (*Random Cut Forest* by Guha et al. [@guha2016rcf] for novel outliers, cf. [Lecture 03](/en/03-unsupervised-learning/)) and a **supervised tree ensemble** (*XGBoost* [@chen2016xgboost] for known fraud patterns, [Lecture 05](/en/05-supervised-learning-classification/)) operate in parallel!
3. **Zone 3: Continuous Logging & Drift Monitoring (*Amazon Kinesis Data Firehose + S3 Results + Amazon QuickSight*):** Every single model call, along with its input features and risk score, is logged persistently via a data stream (*Kinesis*) and tracked on a dashboard (*QuickSight*). When input distributions shift (**Data Drift**, like `euribor3m` in 2009) or hit rates decline (**Concept Drift** [@gama2014drift]), **automated retraining** on recent data is triggered. Monitoring must also watch for **Feedback Loops** [@sculley2015debt; @suresh2021harm]: if the system blocks certain payment types automatically, it can only discover whether it is wrongly blocking legitimate customers through targeted sampling or customer appeals (covered in [Lecture 09](/en/09-explainable-ai-fairness/)).
4. **Controlled Rollout via A/B Testing & Additional MLOps Components:** A newly trained model almost never replaces the existing live system at 100% overnight. Instead, teams run an **online A/B test**: the incumbent model (*Variant A*) continues serving, say, 90% of traffic while the new model (*Variant B*) handles 10% of randomly assigned real-time requests in parallel. Only after Variant B outperforms Variant A with statistical confidence over a defined evaluation window on real business and error metrics (such as actual fraud losses and response latency) is full traffic switched over (backed by a *Feature Store* for consistent features between training and live API, plus automated *rollback* mechanisms on failure).

:::slides-and-book{minutes="3" subtitle="Phase 5: Production Cloud Operations" title="From Notebook to Cloud: Real-Time Inference & Drift Monitoring (MLOps)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/06-aws-referenzarchitektur-annotiert.png" alt="Cloud reference architecture for fraud detection on Amazon Web Services with three color-framed functional zones: Zone 1 Real-Time API and Orchestration (Amazon API Gateway and AWS Lambda), Zone 2 Model Inference and Model/Data Storage (Amazon SageMaker running Random Cut Forest for anomaly detection and XGBoost for fraud classification alongside Amazon S3 for models and training data), Zone 3 Continuous Logging and Drift Monitoring (Amazon Kinesis Data Firehose, results S3 bucket, and Amazon QuickSight)" style="background:#ffffff;padding:4px;border-radius:6px;" />
<span class="ml-caption"><strong>Figure 13:</strong> Cloud reference architecture for fraud detection (<em>Fraud Detection Using Machine Learning</em>, Amazon Web Services [@aws2020frauddetection]; scientific quotation, § 51 German Copyright Act / UrhG; Google Cloud &amp; Azure analogous) combining Random Cut Forest [@guha2016rcf], XGBoost [@chen2016xgboost], and drift monitoring [@sculley2015debt].</span>
</div>

> **Core MLOps principle:** Production systems need **(1) a real-time API**, **(2) versioned models** (*Model Registry* for fast *rollback*), and **(3) drift monitoring, retraining, and live A/B tests** (e.g., starting on 10% of traffic) [@sculley2015debt; @gama2014drift].
<!-- notes -->
Walk through the three color-framed zones in full screen one by one: 1. Blue = gatekeeper and orchestration (API Gateway + Lambda in milliseconds); 2. Green = the two parallel models (unsupervised Random Cut Forest from Lecture 03 + supervised XGBoost from Lecture 05) plus versioned S3 storage; 3. Orange = operational memory (Kinesis + S3 + QuickSight), logging every call, surfacing Data/Concept Drift, and gating rollout with a 10% A/B test.
:::

That concludes **Part II (Classical Machine Learning)**: for structured tabular data, you now know the full path from regression ([Lecture 04](/en/04-supervised-learning-regression/)) through classification and tree ensembles ([Lecture 05](/en/05-supervised-learning-classification/)) to methodologically sound evaluation under real error costs (Lecture 06). Next week opens **Part III (Deep Learning & Responsibility)**: in [Lecture 07 (Neural Networks & Deep Learning Fundamentals)](/en/07-neural-networks/), we examine how simple artificial neurons, activation functions, multi-layer networks, and backpropagation build powerful models capable of processing unstructured data such as images, audio, and text.

:::slides-only{minutes="2.5" subtitle="Outlook & Launch into Part III"}
### Outlook: From Part II to Lecture 07 (Neural Networks)
<div class="ml-cols">
<div class="ml-card">
<strong>Recap of Parts I &amp; II (Lectures 01–06)</strong>
<ul>
<li><strong>Part I (Lectures 01–03):</strong> Exploratory data analysis, scaling, K-Means, Isolation Forest &amp; embeddings.</li>
<li><strong>Lectures 04–05:</strong> Linear &amp; Logistic Regression, loss functions, Gradient Descent, Decision Trees, <strong>Random Forest &amp; Boosting</strong>.</li>
<li><strong>Lecture 06:</strong> Cross-validation, leak-proof pipelines, Confusion Matrix, <strong>PR Curve, cost threshold τ* &amp; Bayes' Theorem</strong>.</li>
</ul>
</div>
<div class="ml-card">
<strong>Preview of Lecture 07 (Start of Part III)</strong>
<ul>
<li><strong>Limit of classical tabular models:</strong> Unstructured data such as images, audio signals, and text.</li>
<li><strong>Neural Networks &amp; Deep Learning Fundamentals:</strong> Artificial neurons (building directly on Logistic Regression from Lecture 05), multi-layer networks, activation functions, forward pass, backpropagation &amp; overfitting protection.</li>
</ul>
</div>
</div>

> **Part II conclusion:** For tabular data, you now command both the core model families and the evaluation methods needed to assess their reliability and economic value realistically.
<!-- notes -->
Smooth bridge into next week: a single artificial neuron in Lecture 07 is mathematically identical to our Logistic Regression from Lecture 05 (weighted sum + bias + activation function), trained with Gradient Descent from Lecture 04 and monitored with the validation curves from Lecture 06!
:::

---

## Self-Test and Exercises

*Levels 1 to 3: Comprehension, Application & Deep-Dive Challenge*

**Level 1: Comprehension Questions (answerable without code)**

1. A vendor advertises a machine-failure prediction model (true failure rate: 0.5% per day) with **99.3% test accuracy**. Why is this number insufficient, what accuracy does the majority baseline already achieve, and which two metrics do you demand instead?
2. Explain why manually scaling `X_train_scaled = StandardScaler().fit_transform(X_train)` *before* calling `cross_val_score(clf, X_train_scaled, y_train, cv=5)` causes **Data Leakage**, and how `make_pipeline(StandardScaler(), clf)` fixes the issue.
3. Suppose a rapid COVID-19 antigen test has **80% sensitivity** and **97% specificity**. Using 10,000 people, calculate the share of truly infected individuals among all positive rapid tests when current prevalence is (a) **0.5%** in summer (50 infected) and (b) **15%** in winter (1,500 infected).

**Level 2: Application and Interpretation Tasks**

4. In the emergency-room study, our Random Forest produced $\text{TP} = 346$, $\text{FN} = 189$, $\text{FP} = 129$, $\text{TN} = 660$ at $\tau = 0.50$, versus $\text{TP} = 442$, $\text{FN} = 93$, $\text{FP} = 352$, $\text{TN} = 437$ at $\tau = 0.30$. What is the single line of Python for $\tau = 0.30$, what are Recall, Precision, and Specificity, and above what cost ratio $C_{\text{FN}} / C_{\text{FP}}$ does $\tau = 0.30$ pay off?
5. Open **Lab 2** (`notebooks/en/marimo/06_threshold_profit_curve.py`), switch to **"2. Bank Direct Marketing,"** and compare a contract revenue of **€24 (3× call cost)** against **€120 (15× call cost)**. How does the profit-maximizing threshold $\tau^*$ shift, and why does that align with $\tau^* \approx \text{Cost} / \text{Revenue}$?

**Level 3: Deep-Dive Challenge (Temporal Drift & Retraining in the Notebook)**

6. Open [`06_direct_marketing_evaluation.ipynb`](/notebooks/en/exercises/06_direct_marketing_evaluation.ipynb): on the temporal 70/30 split (`s = int(len(df) * 0.70)`, high-rate regime → low-rate regime), ROC-AUC fell to 0.565 (PR-AUC = 0.294). Test two countermeasures: (a) drop the five heavily drifting macro columns (`euribor3m`, `emp.var.rate`, `nr.employed`, `cons.price.idx`, `cons.conf.idx`), and (b) simulate **retraining** that includes the first 15% of the future window (`s2 = s + int(0.15 * (len(df) - s))`) in training. How do ROC-AUC and PR-AUC change on the remaining 10,504 future contacts?

:::vertiefung{title="Solution Hints for the Self-Test (all 6 exercises)"}
- **On 1:** The majority baseline (*"never trigger a maintenance alarm"*) already reaches **99.5% accuracy**; at 99.3%, the model performs worse than doing nothing. Meaningful metrics are the **Confusion Matrix** (**Recall** and **Precision**) and **PR-AUC** compared against the 0.005 base rate.
- **On 2:** Scaling all of `X_train` manually folds all five subsets into the mean and standard deviation, so in every one of the five CV runs information from the validation fold is already inside the scaler. Inside `make_pipeline(StandardScaler(), clf)`, by contrast, `cross_val_score` fits the scaler freshly on only the four active training folds in each run.
- **On 3:** **(a) Summer (0.5% of 10,000):** 50 infected $\rightarrow 0.80 \cdot 50 = \mathbf{40}$ true hits (TP); 9,950 uninfected $\rightarrow 0.03 \cdot 9{,}950 = \mathbf{298.5}$ false alarms (FP). Hit rate: $40 / (40 + 298.5) \approx \mathbf{11.8\,\%}$. **(b) Winter (15% of 10,000):** 1,500 infected $\rightarrow \mathbf{1{,}200}$ true hits (TP); 8,500 uninfected $\rightarrow 0.03 \cdot 8{,}500 = \mathbf{255}$ false alarms (FP). Hit rate: $1{,}200 / (1{,}200 + 255) \approx \mathbf{82.5\,\%}$.
- **On 4:** Code line: `y_pred = (rf.predict_proba(X_test)[:, 1] >= 0.30).astype(int)`. Metrics: $\text{Recall} = 442 / 535 = \mathbf{82.6\,\%}$, $\text{Precision} = 442 / 794 = \mathbf{55.7\,\%}$, $\text{Specificity} = 437 / 789 = \mathbf{55.4\,\%}$. Catching $189 - 93 = \mathbf{96}$ additional emergencies incurs $352 - 129 = \mathbf{223}$ extra exams (2.32 per additional emergency caught); thus $\tau = 0.30$ pays off whenever $C_{\text{FN}} > 2.32 \cdot C_{\text{FP}}$.
- **On 5:** At €24 revenue (€8 cost), the threshold sits near $8/24 \approx \mathbf{0.33}$ ($\tau^*$ shifts right, fewer calls). At €120 revenue, a roughly $8/120 \approx \mathbf{0.07}$ chance of success suffices ($\tau^*$ shifts left, far more customers are called).
- **On 6:** Dropping the five macro columns raises ROC-AUC on the 70/30 temporal split from 0.565 to **0.643** (PR-AUC: 0.294 → 0.350). **Retraining** with the first 15% of the new rate regime (`s2 = 30684`) lifts ROC-AUC on the remaining 10,504 future contacts to **0.702** and **PR-AUC from 0.294 to 0.484** (five-step rolling retraining across the entire 30% future window reaches **ROC-AUC = 0.749** / **PR-AUC = 0.485**; full code in [`06_direct_marketing_evaluation_solution.ipynb`](/notebooks/en/solutions/06_direct_marketing_evaluation_solution.ipynb)).
:::

---

## References and Further Reading

*Levels 2/3: Primary Sources, Textbooks & Interactive Resources*

### References

<!-- bibliography -->

### Annotated Reading Recommendations & Further Links

#### Annotated Reading Recommendations

- **A. Ng, *Machine Learning Yearning* [@ng2018yearning] & G. James et al., *An Introduction to Statistical Learning (ISLP)*, Chapter 5 (*Resampling Methods*) [@james2023islp]:** Both works explain concisely and practically how to set up baselines, Train/Validation/Test splits, and cross-validation in projects (ISLP is freely available as a PDF with Python code).
- **S. Kapoor & A. Narayanan, *Leakage and the reproducibility crisis in machine-learning-based science* [@kapoor2023leakage]:** Accessible open-access review in *Patterns* that systematizes recurring data-leakage patterns in scientific studies and provides an audit checklist.
- **T. Fawcett, *An introduction to ROC analysis* [@fawcett2006roc], T. Saito & M. Rehmsmeier, *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets* [@saito2015pr], and R. van den Goorbergh et al., *The harm of class imbalance corrections for risk prediction models* [@vandengoorbergh2022imbalance]:** Foundational papers on confusion matrices, thresholds, PR curves, and why artificial balancing (SMOTE/oversampling) harms probability calibration.
- **G. Gigerenzer & U. Hoffrage, *How to Improve Bayesian Reasoning Without Instruction: Frequency Formats* [@gigerenzer1995frequencies]:** Shows clearly how natural frequencies help people interpret conditional probabilities and medical test results without error.
- **J. Gama et al., *A Survey on Concept Drift Adaptation* [@gama2014drift] & D. Sculley et al., *Hidden Technical Debt in Machine Learning Systems* [@sculley2015debt]:** Standard references on detecting Data/Concept Drift and designing the technical architecture of production ML systems.

#### Further Verified Links

- **MLU-Explain (Amazon Machine Learning University): Interactive visual articles on *Precision & Recall*, *ROC & AUC*, and *Bias-Variance Tradeoff*:** [https://mlu-explain.github.io/](https://mlu-explain.github.io/)
- **3Blue1Brown (Grant Sanderson): *Bayes theorem, the geometry of changing beliefs* (visual derivation via areas and set diagrams):** [https://www.youtube.com/watch?v=HZGCoVF3YvM](https://www.youtube.com/watch?v=HZGCoVF3YvM)
- **AWS reference architecture for fraud detection using machine learning:** [https://aws.amazon.com/solutions/implementations/fraud-detection-using-machine-learning/](https://aws.amazon.com/solutions/implementations/fraud-detection-using-machine-learning/)
- **Original case study dataset (*UCI Bank Marketing Dataset*, Moro, Cortez & Rita 2014, CC BY 4.0):** [https://doi.org/10.24432/C5K306](https://doi.org/10.24432/C5K306)
