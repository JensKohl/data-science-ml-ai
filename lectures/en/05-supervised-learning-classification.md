---
id: "05"
order: 5
act: 2
title: "Supervised Learning II: Classification"
subtitle: "Logistic Regression, Decision Trees & Ensembles"
leitfrage: "How do models learn to assign data reliably to discrete categories?"
duration: "90 min"
hasSlides: true
status: "ready"
---

## Overview and Relevance

*Level 1: Getting Started*

In [Lecture 04](/en/04-supervised-learning-regression/), we learned how a supervised model computes a prediction formula from historical examples $(X, y)$ for **continuous numerical values** ($y \in \mathbb{R}$), such as a house price in dollars or a travel time in minutes, where the exact magnitude of the error matters. Many important decisions in everyday life, medicine, psychology, and business, however, do not ask for an arbitrary decimal number in the end, but for a **clear judgment among discrete, meaning finitely many (countable), categories** ($y \in \{0, 1, \dots, K-1\}$):

- **Emergency room and clinical triage:** Based on blood test results and age, must a patient be **admitted for inpatient care** (class 1), or is **outpatient treatment** sufficient (class 0) [@sadikin2020ehr]? We will model this exact medical use case step by step in today's Case Study on 4,412 patient records.
- **Payments and fraud detection:** When you pay with your card abroad, a model decides within a few dozen milliseconds between a *legitimate payment* (0) and *credit card fraud: block card* (1).
- **Communication and higher education:** Your email inbox continuously separates *important messages* from *spam and phishing*; universities and advising offices use early-warning models on academic progress data to support *students at risk of dropping out* in time.
- **Lending, HR, and customer retention:** Whether a loan application is approved, whether a subscriber cancels next month (*churn prediction*), or which risk tier an insurance claim falls into: all of these are **classification** problems [@james2023islp].

:::slides-only{minutes="3" subtitle="Motivation & Everyday Relevance"}
### From Numbers to Decisions: Where Classification Guides Your Day
- **Recap Lecture 04 (Regression):** Predicting a **continuous number** $y \in \mathbb{R}$ (rent, delivery time), where the **size of the gap matters** (a €10 error is far better than a €500 error).
- **Today in Lecture 05 (Classification):** Assigning observations to **discrete (finitely many) categories** $y \in \{0, 1, \dots\}$ along with a probability:
  - **Clinic & medicine:** Inpatient admission (1) or outpatient care (0) from lab values [@sadikin2020ehr]?
  - **Finance & security:** Distinguishing legitimate card payments from fraud attempts in milliseconds.
  - **Everyday life & university:** Spam and phishing filters; early-warning systems against student dropout.
  - **Business:** Creditworthiness, customer churn, or quality inspection in manufacturing.

> While regression asks *"How much?"*, classification answers *"Which category, and with what probability?"*
<!-- notes -->
Start with an everyday situation: everyone in the lecture hall has already triggered several classifiers this morning (email spam filter, smartphone unlock, fraud check during contactless payment). Emphasize the contrast with Lecture 04: in regression, numerical distance in euros or minutes mattered; in classification, there is no arbitrary intermediate number like "0.37 cat", only discrete classes and probabilities!
:::

At the same time, this fifth chapter clears up a widespread misconception. Anyone reading news about Artificial Intelligence today can easily get the impression that deep neural networks have replaced all earlier methods. For images, audio, and language, that is indeed true (**Parts III & IV** starting in [Lecture 07](/en/07-neural-networks/)). As soon as data come as a **structured table with rows and domain-named columns** (*tabular data*), however, research paints a different picture: there, **tree-based ensemble methods**, especially **Random Forests** [@breiman2001randomforest] and **Gradient Boosting** (`XGBoost`, `LightGBM`, `HistGradientBoosting`) [@chen2016xgboost; @ke2017lightgbm], remain the practical standard and regularly outperform deep neural networks on typical table sizes in accuracy, training speed, and robustness [@grinsztajn2022tabular].

Figure 1 shows how the methods from the past three weeks and today's classifiers fit into a single selection map adapted from **Stefan Gröner and Stephanie Heinecke** [@groener2019kollege]:

:::slides-and-book{minutes="3" subtitle="Method Map" title="Which Algorithm for What? Placing Today in the Course"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/diagrams/en/05-algorithmen-kompass.drawio.svg" alt="Algorithm selection decision diagram adapted from Gröner and Heinecke: without labeled data, paths lead to clustering and dimensionality reduction; with labeled data, the path branches to regression for numerical predictions or to classification for categories, covering Logistic Regression, Decision Tree, Naive Bayes, k-NN, Support Vector Machine, and Decision Tree Ensembles" />
<span><strong>Figure 1:</strong> Algorithm selection map across the course, own illustration adapted from S. Gröner &amp; S. Heinecke [@groener2019kollege].</span>
</div>
<div class="ml-card">
<strong>Our Path Through the Map &amp; Two Poles on Tabular Data</strong>
<ul>
<li><strong>Course arc:</strong> No labels (Lecture 03: Unsupervised Learning, Clustering &amp; PCA) → y as continuous number (Lecture 04: Regression) → <strong>y as categorical value (today, Lecture 05: Classification)</strong>.</li>
<li><strong>Two poles on tables:</strong> <em>Simple &amp; readable</em> (Logistic Regression, shallow tree) vs. <em>highest accuracy</em> (Random Forest, Gradient Boosting [@grinsztajn2022tabular]).</li>
</ul>
</div>
</div>

> **Through-line:** From **Logistic Regression** through the classical methods and **Decision Trees** to **Random Forest & Gradient Boosting**.
<!-- notes -->
The overview diagram above shows students at a glance how Lecture 03 (green box top left), Lecture 04 (regression top right), and Lecture 05 (classification below) connect, and where the two poles of readability vs. accuracy sit.
:::

After this fifth chapter, you will be able to:
1. Explain how the **sigmoid function** translates our linear equation $w^\top x + b$ from Lecture 04 into a probability between 0 and 1 (**Logistic Regression**), why **Binary Cross-Entropy (Log Loss)** is minimized instead of MSE, and where purely linear decision boundaries fail.
2. Compare **seven core classification algorithms** (**Logistic Regression**, **Naive Bayes**, **k-NN**, **Support Vector Machine**, **Decision Tree**, **Random Forest**, and **Gradient Boosting**) by how they work, their **decision boundaries**, their scaling requirements, and their strengths and weaknesses.
3. Trace how a **Decision Tree** selects the best yes/no question step by step to split a dataset, and why too many splits lead to memorization (**overfitting**).
4. Distinguish the two major principles of **Ensemble Learning**: **Bagging $\rightarrow$ Random Forest** (parallel, equally weighted randomized trees reduce variance) vs. **Boosting $\rightarrow$ Gradient Boosting / XGBoost / LightGBM** (sequential trees specifically learn the residual errors of their predecessors).
5. Build a complete classification pipeline on a published anonymized hospital dataset (`krankenhaus.csv`, 4,412 patient records) including a **stratified split**, a **majority-class baseline**, and **feature importance**, and critically evaluate why overall **accuracy** alone can be misleading in medical decisions.

---

## Quick Introduction

*Level 1: Getting Started*

:::slides-only{layout="section" minutes="0.5"}
# Quick Introduction
## 5-Phase Workflow, Probabilities, Baseline & Core Ideas
:::

### Fitting Into the 5-Phase Supervised Learning Workflow

Just like regression in [Lecture 04](/en/04-supervised-learning-regression/), every clean classification project follows the same end-to-end **5-phase workflow** (Figure 2): after exploratory data analysis (**Phase 1**, Lecture 02), today centers on clean data splitting with `stratify=y` and pipeline preparation (**Phase 2**) as well as training and comparing our seven classification algorithms (**Phase 3**). Systematic evaluation of the frozen model on `X_test`, error-cost thresholds (**Phase 4**), and MLOps in production (**Phase 5**) form the focus of [Lecture 06](/en/06-model-evaluation/).

:::slides-and-book{minutes="2" subtitle="Orientation in Part II" title="The 5-Phase Workflow in Supervised Machine Learning"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/04-ml-lebenszyklus-5-phasen.drawio.svg" alt="Five-phase supervised machine learning workflow diagram: 1. Data and EDA with raw data, quality checks, and target definition (Lecture 02); 2. Preparation and split into training, validation, and held-out test sets inside a pipeline; 3. Training and tuning with open weights via forward pass, loss function, and parameter updates (core of Lectures 04 and 05); 4. Evaluation and decision with frozen weights on X_test, metrics, and threshold (core of Lecture 06); 5. Live production with API inference, monitoring, and controlled retraining" />
<span class="ml-caption">Figure 2: Unified 5-phase workflow across Part II (Lectures 04–06), own illustration adapted from CRISP-DM (Chapman et al. [@chapman2000crispdm]) and Amershi et al. [@amershi2019se4ml]. In this lecture, we focus primarily on <strong>Phase 2</strong> (stratified split &amp; pipeline) and <strong>Phase 3</strong> (training seven classification algorithms).</span>
</div>

> **Orientation:** As long as weights, splits, or hyperparameters are being adjusted, you are in **Phase 3**; the **test data from Phase 2** remain untouched until the final evaluation (**Phase 4**).
<!-- notes -->
Briefly revisit the same 5-phase workflow from Lecture 04: today we deepen Phase 2 (stratified split instead of random split) and Phase 3 (seven classification methods), before Lecture 06 next week focuses on Phase 4 (evaluation, error costs, Bayes' theorem) and common pitfalls across all 5 phases.
:::

### Classes, Probabilities, Data Splitting, and the Majority-Class Baseline

In classification, the target variable $y$ takes finitely many discrete values. When there are exactly two outcomes, we speak of **binary classification** ($y \in \{0, 1\}$, such as 0 = outpatient, 1 = inpatient); with three or more categories, we speak of **multiclass classification** (such as ten handwritten digits 0 to 9 or three plant species).

One core idea right up front: **modern classifiers do not internally jump straight to a bare class label 0 or 1; they first estimate a probability** $\hat{p}_i = P(y_i = 1 \mid x_i)$ between 0 (0%) and 1 (100%). Only in the second step does a **decision threshold $\tau$ (default $\tau = 0.50$)** assign the case to a concrete class (class 1 at or above threshold $\tau$, otherwise class 0; `scikit-learn`'s `.predict()` breaks exact ties at 0.50 in favor of class 0 via `argmax`). This intermediate step is very useful in practice: an emergency room evaluates an estimated admission probability of 0.96 very differently from a borderline 0.51, and in [Lecture 06](/en/06-model-evaluation/) we will adjust this threshold $\tau$ deliberately whenever a missed illness is far costlier than a precautionary follow-up exam.

Before any training begins, two methodological ground rules govern data splitting and the comparison benchmark:

1. **Stratified train/test split (`stratify=y`) and choosing the split ratio:**
   When splitting into training and test sets, `stratify=y` ensures that the class proportions remain identical in both parts (for instance, 40.4% inpatient cases in both training and test sets). Two common practical questions come up immediately:
   - *When should you choose 70:30 (or 60:20:20), and when 80:20 or 95:5?* That depends primarily on the **total number of rows**: for small to medium tables (500 to 10,000 rows, like our 4,412 patient records), **70:30 or 80:20** is standard (or **60:20:20** when you also need a dedicated validation set for hyperparameter tuning) so that enough cases of each class land in the test set for a reliable evaluation. If a company or deep-learning project has **1,000,000 rows**, by contrast, **95:5 or 98:2** is often sufficient, because even 2% already provides 20,000 test cases.
   - *What if you do not know the exact true class proportion in the real world?* As a rule, the dataset at hand is your best estimate of reality; `stratify=y` then ensures that the training and test sets come from the same distribution and are fairly comparable. If, however, the dataset was **deliberately constructed artificially** (for example, 500 fraud cases and 500 normal payments for training even though fraud accounts for only 0.2% of real-world transactions), the test set must **not** remain artificially balanced at 50:50; it must reflect the real-world base rate (or the estimated probabilities must be recalibrated afterward to the true base rate, see [Lecture 06](/en/06-model-evaluation/)).

2. **Coin flip (50%) vs. Majority-Class Baseline (`DummyClassifier`):**
   How good is pure guessing with two classes? If you **flip a fair coin without looking at the data**, you are indeed right **50.0%** of the time on average for two categories. As soon as the two classes occur with **unequal frequency**, however, there is an even simpler strategy that every real machine learning model must beat: the **majority-class baseline**. Because 59.6% of patients in our hospital dataset are outpatient (0) and 40.4% are inpatient (1), a program that ignores all blood values and simply predicts the most frequent training class every time (*"everyone outpatient"*) already achieves **59.6% accuracy** (and with 99% legitimate card payments, it achieves 99.0%!). Therefore, the true minimum bar is never 50%, but always the **share of the most frequent class** [@james2023islp].

:::slides-only{minutes="3" subtitle="Core Concepts & Methodological Ground Rules"}
### What a Classifier Estimates (and the Minimum Bar)
<div class="ml-cols">
<div class="ml-card">
<strong>Probabilities Rather Than Bare Class Labels</strong>
<ul>
<li><strong>Binary:</strong> y ∈ {0, 1} (e.g., <em>outpatient / inpatient</em>); <strong>Multiclass:</strong> y ∈ {0, …, K−1}.</li>
<li>Models first estimate a probability <strong>p = P(y = 1 | x) ∈ [0, 1]</strong>.</li>
<li>Only then does a threshold (default 0.50) assign <strong>class 0 or class 1</strong>.</li>
</ul>
</div>
<div class="ml-card">
<strong>Splitting &amp; Comparison Benchmark</strong>
<ul>
<li><strong>Stratified split (<code>stratify=y</code>):</strong> Identical class ratios in train &amp; test (typically 70:30 or 80:20 for ~4,000 rows).</li>
<li><strong>Coin flip vs. majority baseline:</strong> Blind coin flipping hits 50%; when 59.6% are outpatient, always predicting <em>"class 0"</em> (<code>DummyClassifier</code>) already hits <strong>59.6% accuracy</strong>!</li>
</ul>
</div>
</div>

> **Key takeaway:** Always judge a classifier's accuracy against the share of the largest class (the majority-class baseline)!
<!-- notes -->
Clearly highlight the difference between a 50% coin flip and the 59.6% majority-class baseline: with an exact 50:50 split, both coincide. As soon as one class is more common (e.g., 60:40 in the hospital or 99:1 in credit card fraud), a model with 58% or 98% accuracy would actually be worse than the DummyClassifier that always names the most frequent class!
:::

### Two Core Ideas: Geometric Boundaries vs. If-Then Rules

How does a computer separate classes based on features? Picture a two-dimensional coordinate plane: each measured feature forms an axis, say platelets (*thrombocytes*) horizontally and white blood cells (*leukocytes*) vertically. Every patient is a point in this chart, blue for outpatient (0) and orange for inpatient (1). Most methods in this lecture follow one of two core ideas (while *Naive Bayes* takes a complementary, purely probabilistic route using per-column probabilities):

- **Geometric equations and distances (*Logistic Regression, SVM, k-NN*):** These methods compute directly with coordinates and distances in the feature space. A mathematical equation like $w_1 x_1 + w_2 x_2 + b = 0$ defines a **continuous straight line**, while more complex distance functions (as in SVM or k-NN) form a **curved boundary** dividing the space into an "outpatient" and an "inpatient" region (the **decision boundary**). Because a column with large numbers (such as income in euros) would dominate every distance calculation, these methods strictly require **standardization (`StandardScaler`)** from Lectures 03 and 04.
- **If-then decision trees (*Decision Tree, Random Forest, Gradient Boosting*):** A decision tree does not compute diagonal lines across multiple columns at once. Instead, it asks a sequence of simple threshold questions on **one single column** at a time: *"Are platelets below 145? If no: are leukocytes above 12.5?"* Because each question splits only one axis at a fixed numerical value, the chart gets a **vertical or horizontal cut** that divides the plane step by step into **rectangular regions (boxes)**. Since the answer to *Age > 50 years?* does not change if you express age in months, trees need **no feature scaling at all** [@breiman1984cart; @james2023islp]. If a single tree asks far too many questions in a row, however, it fences in individual random points with tiny mini-rectangles (**memorization / overfitting**); combining many trees into an **ensemble** is what solves this problem.

:::slides-only{minutes="3" subtitle="Mental Model"}
### Two Core Ideas: Geometry vs. If-Then Rules
<div class="ml-cols">
<div class="ml-card">
<strong>Geometry &amp; Distances</strong><br />
<em>Logistic Regression, SVM, k-NN</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Each feature is a coordinate axis → equations or distances separate point clouds with a <strong>straight line or curve</strong>.</li>
<li class="ml-pm-plus">Well suited for smooth transitions between groups.</li>
<li class="ml-pm-minus"><strong>Scaling required:</strong> Without <code>StandardScaler</code>, large measurement units distort distances!</li>
</ul>
</div>
<div class="ml-card">
<strong>If-Then Decision Trees</strong><br />
<em>Decision Tree, Random Forest, Gradient Boosting</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Each question tests a threshold in <strong>one column</strong> (e.g., leukocytes &gt; 12?) → horizontal &amp; vertical cuts form <strong>rectangular regions</strong>.</li>
<li class="ml-pm-plus"><strong>No scaling needed;</strong> ideal for mixed tabular columns.</li>
<li class="ml-pm-minus">A deep single tree easily memorizes random noise (<strong>overfitting</strong>) → combining many trees (<strong>ensemble</strong>) solves this!</li>
</ul>
</div>
</div>

> **Quick summary:** Geometric models separate classes with lines or curves (**scaling required**); decision trees partition data with if-then questions into rectangular boxes (**no scaling needed**).
<!-- notes -->
Sketch these two mental pictures on the board or in the air: on the left, a diagonal line or curve sweeping through the point cloud; on the right, horizontal and vertical cuts like dividing a plot of land into rectangular parcels! Also note that Naive Bayes works probabilistically by multiplying per-column probabilities directly.
:::

---

## In Detail

*Level 2: All seven classification methods in a unified structure (intuition, mechanics, strengths & weaknesses) plus visual comparison*

:::slides-only{layout="section" minutes="0.5"}
# In Detail I: Classical Methods
## Logistic Regression, Naive Bayes, k-NN & Support Vector Machine
:::

### 1. Logistic Regression: Sigmoid Function and Binary Cross-Entropy (Log Loss)

Let us pick up right where [Lecture 04](/en/04-supervised-learning-regression/) left off. There, multiple linear regression first computed a weighted sum from the features $x = (x_1, \dots, x_p)$:

$$z = w_1 x_1 + w_2 x_2 + \dots + w_p x_p + b = w^\top x + b$$

Why can we not apply this straight line unchanged to 0/1 classes (0 = outpatient, 1 = inpatient)? Figure 3 reveals the problem immediately: for small values of $z$, a straight line produces outputs below 0 (such as −0.25, an impossible "negative probability"), and for large values of $z$, numbers above 1 (+1.30). Moreover, extreme cases far out on the edges flatten the entire line and shift the critical crossover point at 0.50.

The British statistician **David R. Cox (1958)** [@cox1958logistic] formulated the solution: in the first step, we compute the exact same linear score $z = w^\top x + b \in (-\infty, +\infty)$ as in Lecture 04, and in the second step we map it through an S-shaped curve into a valid probability between 0 and 1, the **sigmoid function** (also called the *logistic function*):

$$\hat{p} = P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

Despite its name, **Logistic Regression** is **not a regression method for arbitrary numbers, but a classifier**. Three example values make the behavior of the sigmoid curve in Figure 3 and the 3-step workflow in Figure 4 immediately concrete:
- **Large positive score ($z = +5$):** Since $e^{-5} \approx 0.0067$, we get $\sigma(+5) = \frac{1}{1 + 0.0067} \approx 0.993$, or a **99.3% probability for class 1**.
- **Large negative score ($z = -5$):** Since $e^{-(-5)} = e^{5} \approx 148.4$, we get $\sigma(-5) = \frac{1}{1 + 148.4} \approx 0.007$, only a **0.7% probability for class 1** (almost certainly class 0).
- **Right in the middle ($z = 0$):** Since $e^{0} = 1$, we get $\sigma(0) = \frac{1}{1 + 1} = 0.50$ (**50:50 undecided**). At the default threshold of 0.50, the **decision boundary** therefore lies exactly where $w^\top x + b = 0$, geometrically a **straight line** (with 2 features) or a flat **hyperplane** (with $p$ features) [@james2023islp].

:::slides-and-book{minutes="2.5" subtitle="Sigmoid Instead of a Line" title="Why a Straight Line Fails for Classes: Line vs. Sigmoid Curve"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/en/05-gerade-vs-sigmoid.png" class="ml-book-tall" alt="Comparison of a dashed red linear regression line with the green S-shaped sigmoid curve on 0/1 class data over the linear score z = w times x plus b: the straight line shoots below 0 (p less than 0) on the left and above 1 (p greater than 1) on the right, while the sigmoid curve stays smoothly between 0 and 1 and forms the boundary between class 0 and class 1 at p = 0.50 (z = 0)" style="max-height:248px;width:auto;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Figure 3:</strong> Linear regression line (red dashed) vs. exact sigmoid curve $\sigma(z)$ (green) on 0/1 classes [@cox1958logistic].</span>
</div>
<div class="ml-card">
<strong>What the Chart Shows Step by Step</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Red line fails:</strong> Produces impossible values below 0% (p &lt; 0) and above 100% (p &gt; 1).</li>
<li class="ml-pm-plus"><strong>Green sigmoid curve σ(z):</strong> Guarantees every prediction stays between 0 and 1 [@cox1958logistic].</li>
<li class="ml-pm-plus"><strong>Threshold p = 0.50 (at z = 0):</strong> Left of it predicts <em>class 0</em>, right predicts <em>class 1</em>.</li>
</ul>
</div>
</div>

> A straight line shoots below 0 and above 1; only the S-shaped **sigmoid curve** turns the linear score $z = w^\top x + b$ into a valid probability between 0% and 100%.
<!-- notes -->
Point to the two red-shaded forbidden zones on the left chart: a probability of minus 25% or plus 125% makes no sense. The green sigmoid curve flattens smoothly toward 0% and 100% and has its steepest transition right at 50% (z = 0).
:::

:::slides-and-book{minutes="3" subtitle="Seamless Bridge From Lecture 04" title="How Logistic Regression Works in Three Steps"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/05-sigmoid-logistische-regression.drawio.svg" alt="Three-step architecture diagram of Logistic Regression: Step 1 computes the familiar linear sum z = w1 x1 + ... + wp xp + b from the input features, ranging from minus infinity to plus infinity; Step 2 passes z through the S-shaped sigmoid curve sigma(z) = 1 / (1 + exp(-z)) with value 0.50 at z = 0; Step 3 outputs the probability p = P(y = 1 | x) between 0 and 1 and assigns class 1 for p >= 0.50 and class 0 below, while Log Loss updates the weights via Gradient Descent below" />
<span class="ml-caption">Figure 4: Step 1 reuses the linear formula from Lecture 04 unchanged; Step 2 translates the score $z$ via the S-shaped sigmoid curve into a probability between 0 and 1, from which Step 3 assigns the class at threshold 0.50 [@cox1958logistic].</span>
</div>

> **Core principle:** Logistic Regression first computes a score $z = w^\top x + b$ just like in Lecture 04, then converts it with the S-shaped sigmoid curve into a probability between 0 and 1.
<!-- notes -->
Walk through the three boxes calmly from left to right: 1. On the left, a score z is computed for each patient (positive favors inpatient, negative favors outpatient). 2. In the middle, the S-curve gently squashes this score between 0 and 1, with z = 0 corresponding to exactly 50%. 3. On the right, anything at or above 50% goes to class 1, and below to class 0.
:::

Which loss function does Logistic Regression use to learn its weights $w$ and $b$ via **Gradient Descent**? If you plugged the sigmoid probability directly into the squared error **MSE** from Lecture 04, the error curve would become nearly flat at the tails of the S-curve: the model could be completely wrong yet receive almost no slope to correct itself.

Classification therefore uses **Binary Cross-Entropy (Log Loss)**, which traces back to Claude Shannon's information theory (1948) [@shannon1948entropy]. For a data point with true class $y_i \in \{0, 1\}$ and predicted probability $\hat{p}_i$, it is defined as:

$$\mathcal{L}_{\text{Log}}(y_i, \hat{p}_i) = -\Bigl[\, y_i \ln(\hat{p}_i) + (1 - y_i) \ln(1 - \hat{p}_i) \,\Bigr]$$

Because $y_i$ can only be 1 or 0, only one of the two halves survives for any given case (Figure 5):
- **True class is 1 ($y_i = 1$):** The loss reduces to $-\ln(\hat{p}_i)$. If the model accurately estimates $\hat{p}_i = 0.95$, the penalty $-\ln(0.95) \approx 0.05$ is nearly zero. If it is undecided ($\hat{p}_i = 0.50$), the loss sits moderately at 0.69. If, however, it wrongly predicts only **$\hat{p}_i = 0.08$ (8% risk for class 1)** for a sick patient, the penalty shoots up steeply to $-\ln(0.08) \approx 2.53$ (and approaches infinity as $\hat{p}_i \to 0$).
- **True class is 0 ($y_i = 0$):** The loss reduces to $-\ln(1 - \hat{p}_i)$ and conversely penalizes a false alarm with a falsely high probability near 1.0 very heavily.

Averaged across all training points, Log Loss once again forms a **single smooth error valley with no local side dips**, in which Gradient Descent reliably finds the optimal weights [@james2023islp].

:::slides-and-book{minutes="2.5" subtitle="Classification Loss Function" title="How Log Loss Penalizes Wrong Probabilities"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/en/05-logloss-kurve.png" class="ml-book-tall" alt="Binary Cross-Entropy (Log Loss) error curve for a true positive case y = 1 over predicted probability p from 0 to 1 with three marked example points: point 1 far off at p = 0.08 with very high loss 2.53; point 2 uncertain 50:50 at p = 0.50 with moderate loss 0.69; point 3 nearly right at p = 0.95 with loss near zero at 0.05" style="max-height:248px;width:auto;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Figure 5:</strong> Binary Cross-Entropy (Log Loss) for a true class 1 case (<em>ill</em>) [@shannon1948entropy].</span>
</div>
<div class="ml-card">
<strong>Example: Patient Truly Belongs to Class 1</strong>
<ol>
<li><strong>Far off (p = 0.08, red):</strong> Predicted only 8% despite illness → <strong>heavy penalty (2.53)</strong>!</li>
<li><strong>Uncertain (p = 0.50, amber):</strong> Model predicts 50:50 → <strong>moderate loss (0.69)</strong>.</li>
<li><strong>Nearly right (p = 0.95, green):</strong> Model predicts 95% → <strong>loss near zero (0.05)</strong>.</li>
</ol>
</div>
</div>

> The farther the predicted probability strays from the true class, the more steeply **Log Loss** climbs, forcing Gradient Descent to make a strong weight correction.
<!-- notes -->
Walk through the three points on the green curve from right to left: the patient truly needs hospital admission (class 1). If the model estimates 95%, the loss is nearly 0. If it hedges at 50:50, the loss is 0.69. If it wrongly predicts just 8%, the loss shoots sharply up to 2.53!
:::

On standardized features, the sign of each weight $w_j$ directly indicates its direction of influence ($w_j > 0$ raises and $w_j < 0$ lowers the probability of class 1). At the same time, the straight decision boundary $w^\top x + b = 0$ hits a structural limit with **two-sided risk thresholds**: for body temperature (34 °C hypothermia = emergency, 36.8 °C = healthy, 40.5 °C high fever = emergency) or for **platelets (thrombocytes)** in the blood (normal range roughly 150–400 thousand/µl; both severely low and severely elevated values are warning signs), "healthy" sits in the middle; a single straight line can never separate both outer ends as class 1 at the same time.

:::slides-and-book{minutes="2.5" subtitle="Assessment · Logistic Regression" title="Strengths and Weaknesses of Logistic Regression"}
<div class="ml-cols">
<div class="ml-card">
<strong>Strengths of Logistic Regression [@cox1958logistic]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Fast benchmark:</strong> Trains in milliseconds and is guaranteed to find the unique loss minimum.</li>
<li class="ml-pm-plus"><strong>Realistic probabilities (calibration):</strong> A value p = 0.80 from <code>predict_proba()</code> corresponds to roughly 80% actual class 1 frequency.</li>
<li class="ml-pm-plus"><strong>Readable direction of effect:</strong> On scaled columns, w<sub>j</sub> &gt; 0 raises the probability of class 1, while w<sub>j</sub> &lt; 0 lowers it.</li>
</ul>
</div>
<div class="ml-card">
<strong>Weaknesses of Logistic Regression</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Two-sided risk thresholds:</strong> For body temperature or platelets, <em>too low</em> <strong>and</strong> <em>too high</em> are both critical; a straight line cuts off only one side.</li>
<li class="ml-pm-minus"><strong>Combined conditions:</strong> Interactions like <em>"critical only when fever is high AND leukocytes are low"</em> are not detected automatically.</li>
<li class="ml-pm-minus"><strong>Scaling required:</strong> Needs <code>StandardScaler</code> inside a <code>Pipeline</code> for stable optimization and regularization.</li>
</ul>
</div>
</div>

> **Rule of thumb:** Use **Logistic Regression** (with `StandardScaler`) in every classification project as a **fast, transparent first comparison model** right after the majority-class baseline!
<!-- notes -->
The temperature and platelet examples make it immediately obvious why we need non-linear classifiers and decision trees next: whenever "healthy" or "optimal" is a corridor in the middle, a single straight line hits its geometric limit.
:::

### 2. Naive Bayes (`GaussianNB` and `MultinomialNB`)

Instead of drawing a geometric boundary through space, **Naive Bayes** (pioneered for automatic document classification by **M. E. Maron, 1961** [@maron1961indexing] and systematically analyzed by **David J. Hand and Keming Yu, 2001** [@hand2001naivebayes]) examines the training data **column by column for each class separately** and applies **Bayes' Theorem** *(which we will derive in detail in [Lecture 06](/en/06-model-evaluation/))*:

- *How does this work in practice?* For every single column, the model asks: *"How likely is this measurement for an inpatient, and how likely is it for an outpatient?"* For **continuous numerical values** (such as blood values or age), **`GaussianNB`** estimates the mean and standard deviation of a Gaussian bell curve per column and per class. For **text documents** (such as emails in a spam filter), **`MultinomialNB`** instead counts how frequently specific words (*"prize"*, *"password"*, *"lecture"*) appear in spam emails compared to normal emails.
- *Why is the method called "naive"?* To combine all individual columns into one overall verdict, the algorithm multiplies the per-column evidence together. Mathematically, it acts **as if all columns were conditionally independent of one another**. For word counts in a spam filter, this simplification works surprisingly well and very fast; when data contain **multiple closely linked columns** (like *hematocrit*, *hemoglobin*, and *erythrocytes* in a blood count), however, Naive Bayes counts the same biological signal multiple times and produces distorted probabilities.

<div class="ml-cols">
<div class="ml-card">
<strong>Strengths of Naive Bayes [@maron1961indexing; @hand2001naivebayes]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Very fast &amp; lightweight:</strong> Needs minimal compute, no scaling, and works even on very small training sets.</li>
<li class="ml-pm-plus"><strong>Strong on high-dimensional text:</strong> Classic, robust quick start for spam filters and document classification (<code>MultinomialNB</code>).</li>
<li class="ml-pm-plus"><strong>Almost no hyperparameters:</strong> Runs out of the box without costly tuning as a transparent probabilistic reference.</li>
</ul>
</div>
<div class="ml-card">
<strong>Weaknesses of Naive Bayes</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Independence assumption violated:</strong> Strongly correlated columns (like the 6 red blood cell metrics) are counted multiple times, hurting accuracy.</li>
<li class="ml-pm-minus"><strong>Poor probability calibration:</strong> Multiplying many factors pushes estimated probabilities too close to 0 or 1.</li>
<li class="ml-pm-minus"><strong>Fixed distribution shape:</strong> <code>GaussianNB</code> assumes a symmetric bell curve per column and fits skewed or multimodal columns poorly.</li>
</ul>
</div>
</div>

### 3. k-Nearest Neighbors Classifier (k-NN)

The **k-Nearest Neighbors classifier**, introduced by **Evelyn Fix and Joseph L. Hodges (1951)** [@fix1951discriminatory] and given its theoretical foundation by **Thomas M. Cover and Peter E. Hart (1967)** [@cover1967knn], works just like k-NN regression from Lecture 04: the model learns no global formula, but stores all labeled training points. For a new patient, it measures the distance to all training cases in the **standardized** feature space, picks the $k$ most similar neighbors (e.g., $k = 7$), and lets them decide by **majority vote** (5 inpatient, 2 outpatient $\Rightarrow \hat{p} = 5/7 \approx 0.71$). A small $k$ (such as $k = 1$) reacts hypersensitively to noisy points (**overfitting**), whereas a very large $k$ blurs fine-grained groups (**underfitting**).

<div class="ml-cols">
<div class="ml-card">
<strong>Strengths of k-NN [@fix1951discriminatory; @cover1967knn]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Intuitive &amp; locally flexible:</strong> Makes no fixed assumption about the boundary shape; adapts directly to curved or multi-part point clouds.</li>
<li class="ml-pm-plus"><strong>No iterative training:</strong> New training cases can be added directly to the stored dataset without a full retraining run.</li>
</ul>
</div>
<div class="ml-card">
<strong>Weaknesses of k-NN</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Scaling required &amp; curse of dimensionality:</strong> Strictly depends on <code>StandardScaler</code>; many irrelevant extra columns dilute distances.</li>
<li class="ml-pm-minus"><strong>Slow prediction on large tables:</strong> Must compute distances to all training rows for every new query and keep the entire dataset in memory.</li>
</ul>
</div>
</div>

### 4. Support Vector Machine (SVM)

The **Support Vector Machine** rests on three historical milestones: the maximum-margin hyperplane principle by **Vladimir N. Vapnik and Alexey Ya. Chervonenkis (1974)** [@vapnik1974pattern], the introduction of non-linear boundaries via the **kernel trick** by **Bernhard E. Boser, Isabelle M. Guyon, and Vladimir N. Vapnik (1992)** [@boser1992optimalmargin], and the error-tolerant *soft-margin* standard form by **Corinna Cortes and Vladimir Vapnik (1995)** [@cortes1995svm].

Imagine you have to draw a straight line on a sheet of paper between blue and orange dots, and many different lines separate the two groups. Which one is the safest? Figuratively speaking, an SVM lays down the **widest possible empty street** between the two point clouds. The **centerline of this street** is the decision boundary, the width of the street is the **margin**, and the few boundary-hugging points of both classes sitting right on the left and right "curbs" that anchor the street's position are called **support vectors**. When the groups (like the half-moons below) cannot be separated by a straight street, the **kernel trick** (usually `kernel="rbf"`) implicitly transforms distances into a higher-dimensional space, yielding a smooth, curved boundary with maximum margin back in the original chart.

<div class="ml-cols">
<div class="ml-card">
<strong>Strengths of Support Vector Machines [@boser1992optimalmargin; @cortes1995svm]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Sharp, smooth decision boundaries:</strong> Highly discriminative on cleanly scaled small to medium datasets (up to roughly 20,000–50,000 rows).</li>
<li class="ml-pm-plus"><strong>Strong generalization stability:</strong> Maximizing the safety margin protects effectively against overfitting, especially with many features.</li>
</ul>
</div>
<div class="ml-card">
<strong>Weaknesses of Support Vector Machines</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Scaling &amp; tuning required:</strong> Strictly requires <code>StandardScaler</code> plus careful tuning of <code>C</code> (error tolerance) and <code>gamma</code> (curvature).</li>
<li class="ml-pm-minus"><strong>Compute cost &amp; readability:</strong> Scales quadratically to cubically with row count (slow above 50,000 rows) and does not yield directly calibrated probabilities without an extra step.</li>
</ul>
</div>
</div>

:::slides-only{minutes="3" subtitle="Classification Compass"}
### Three Classical Methods Compared: Naive Bayes, k-NN & SVM
<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.55rem;">
<div class="ml-card">
<strong>2. Naive Bayes [@maron1961indexing; @hand2001naivebayes]</strong><br />
<em>Evaluates each column separately via Bayes' theorem (bell curve or word counts).</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Very fast, no scaling, strong on small data &amp; text/spam.</li>
<li class="ml-pm-minus">Treats columns as independent → double-counts correlated blood values!</li>
</ul>
</div>
<div class="ml-card">
<strong>3. k-NN Classifier [@fix1951discriminatory; @cover1967knn]</strong><br />
<em>Majority vote of the k most similar training points.</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">No fixed curve shape; adapts flexibly to local clusters.</li>
<li class="ml-pm-minus">Scaling required; slow with many rows &amp; sensitive to extra columns.</li>
</ul>
</div>
<div class="ml-card">
<strong>4. SVM (RBF Kernel) [@boser1992optimalmargin; @cortes1995svm]</strong><br />
<em>Places the "widest empty street" (margin) with the kernel trick between both classes.</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Very precise, smooth curved boundaries on medium datasets.</li>
<li class="ml-pm-minus">Scaling + tuning (<code>C</code>, <code>gamma</code>) required; slow above 50,000 rows.</li>
</ul>
</div>
</div>

> **Interim takeaway:** On mixed tables (numbers + categories + outliers + irrelevant columns), these methods demand careful preprocessing; that is precisely where **Decision Trees & Ensembles** shine next!
<!-- notes -->
Anchor the three mental images: Naive Bayes = each column on its own like counting spam words; k-NN = polling the 7 nearest neighbors; SVM = laying down the widest street between both groups (with the kernel trick by Boser, Guyon & Vapnik 1992 and soft margin by Cortes & Vapnik 1995)!
:::

:::slides-only{layout="section" minutes="0.5"}
# In Detail II: Trees & Ensembles
## From a Single Decision Tree to Random Forest & Gradient Boosting
:::

### 5. Decision Trees (CART): If-Then Questions, Purity, and Overfitting

How can an algorithm discover both two-sided blood-value thresholds and combined conditions like *"No home ownership AND income > €5,000"* on its own without any scaling? The **CART algorithm (Classification and Regression Trees)**, introduced in 1984 by **Leo Breiman, Jerome Friedman, Richard Olshen, and Charles Stone** [@breiman1984cart] (alongside **J. Ross Quinlan's ID3 algorithm** in 1986 [@quinlan1986id3]), builds a tree of simple *yes/no* questions from top to bottom (Figure 6):
1. **Root node:** At the very top, all training cases start together in one mixed initial group.
2. **Internal decision nodes (*splits*):** At each level, the computer checks every column and every possible threshold (e.g., *Age > 50 years?*) and splits the group into a left (*Yes*) and a right (*No*) branch.
3. **Leaf nodes:** Where splitting stops, the terminal leaf outputs the class proportion of the training cases that landed there as a probability, along with the majority class as the decision.

:::slides-and-book{minutes="2.5" subtitle="Core Tree Principle" title="Decision Tree at a Glance: Step-by-Step Splitting via Yes/No Questions"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/05-entscheidungsbaum-kredit.drawio.svg" alt="Vector diagram of a loan approval decision tree: the root node asks Age > 50 years; Yes leads to University degree (Yes leads to Loan Approved, No to Loan Denied); No leads to Home ownership (Yes leads directly to Loan Approved, No checks Monthly income > €5,000 with Loan Approved for Yes and Loan Denied for No)" />
<span class="ml-caption">Figure 6: Example of a decision tree for loan approval, own illustration adapted from S. Gröner &amp; S. Heinecke [@groener2019kollege].</span>
</div>

> A decision tree splits data step by step through simple if-then questions into groups that are as uniform as possible, discovering multi-step combinations on its own.
<!-- notes -->
Point to the example tree: on the right, "Age ≤ 50 → Home ownership: No → Income > €5,000: Yes" leads to "Loan: Yes". The tree discovers such multi-step combinations fully automatically from the training data, with no scaling at all!
:::

:::slides-and-book{minutes="2" subtitle="Assessment · Decision Tree" title="Strengths and Weaknesses of a Single Decision Tree"}
<div class="ml-cols">
<div class="ml-card">
<strong>Strengths of a Decision Tree [@breiman1984cart]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Easy to follow:</strong> Every path from top to bottom is a clear <em>if-then</em> rule that domain experts can inspect directly.</li>
<li class="ml-pm-plus"><strong>No scaling needed:</strong> Whether income is in euros or thousands of euros does not change a single threshold question.</li>
<li class="ml-pm-plus"><strong>Automatic combinations &amp; thresholds:</strong> Lower questions apply in the context of upper ones and naturally capture two-sided risk thresholds.</li>
</ul>
</div>
<div class="ml-card">
<strong>Weaknesses of a Single Tree</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Unstable (high variance):</strong> Even small changes in the training data can flip the top root question and reshape the entire tree.</li>
<li class="ml-pm-minus"><strong>Severe overfitting without a stopping rule:</strong> Without a depth limit (<code>max_depth</code>), the tree memorizes individual random cases.</li>
<li class="ml-pm-minus"><strong>Axis-aligned staircases:</strong> Smooth diagonal boundaries must be approximated with many rectangular steps.</li>
</ul>
</div>
</div>

> **Takeaway:** A shallow decision tree (`max_depth=3..5`) is remarkably readable, yet too unstable for top predictive performance; that is the exact problem **tree ensembles** solve next.
<!-- notes -->
Keep both sides clearly separated: on the left, the reasons business and clinical teams love shallow trees (a rulebook on one page, no scaling). On the right, the two major limitations of a single tree (instability and overfitting), which lead directly to the Gini criterion, depth limits, and ensembles.
:::

By what mathematical criterion does the computer decide which question at a node is "the best"? The goal of every question is to split a mixed group into two subgroups that are each as **uniform ("pure")** as possible, meaning they predominantly contain only *one* class. To measure this, the algorithm computes the **impurity** of a node using one of two closely related metrics (Figure 7):

1. **Gini Impurity (default in `scikit-learn` / CART [@breiman1984cart]):**
   Picture a tree node as a box holding **10 patient records**. You draw one record blindly and guess its class at random according to the mix in that box. How often are you wrong on average?
   - If the box holds **10 inpatient and 0 outpatient** records (100% one class, shares $p_1 = 1.0$ and $p_0 = 0.0$), you always guess inpatient and are **never wrong**: the **Gini impurity is 0.00 (perfectly pure)**.
   - If the box holds **5 inpatient and 5 outpatient** records mixed evenly (50:50, shares $p_1 = 0.5$ and $p_0 = 0.5$), you are wrong **half the time**: the **Gini impurity reaches its maximum of 0.50 (maximum mixture)**.
   - In general, for $K$ classes with shares $p_1, \dots, p_K$, the formula computes this exact misclassification probability:
     $$G = 1 - \sum_{k=1}^{K} p_k^2 \quad \text{(for 2 classes with } p = p_1\text{: } G(p) = 1 - p^2 - (1-p)^2 = 2p(1 - p)\text{)}$$
     Plugging in our examples immediately gives $G(1.0) = 2 \cdot 1 \cdot 0 = 0.00$ and $G(0.5) = 2 \cdot 0.5 \cdot 0.5 = 0.50$.

2. **Entropy and Information Gain (used in ID3/C4.5 [@quinlan1986id3; @shannon1948entropy]):**
   Following Claude Shannon, **entropy** measures the **degree of uncertainty (or surprise)** in a node: if a node consists 100% of a single class, there is zero uncertainty (**entropy $H = 0$**); if the classes stand 50:50, the outcome is wide open and uncertainty is at its peak (**entropy $H = 1.0$** for two classes):
   $$H = -\sum_{k=1}^{K} p_k \log_2(p_k)$$
   The **information gain** of a question is the difference: *uncertainty before the question minus weighted uncertainty after the question*, meaning how much clearer the classification became through that question. In practice, Gini impurity and entropy yield nearly identical tree structures in over 95% of cases [@james2023islp].

Why does the tree not average the two new subgroups with an unweighted 50:50 mean, but instead compute their **size-weighted average impurity**? A quick numerical example shows why: suppose you have 100 mixed patients (50 inpatient, 50 outpatient, $G_{\text{before}} = 0.50$). A nitpicky question like *Age > 97 years?* peels off **2 patients** on the left who are both inpatient ($G_{\text{left}} = 0.00$, perfectly pure), yet leaves **98 patients** on the right almost unchanged and thoroughly mixed ($G_{\text{right}} \approx 0.50$). Without weighting, $(0.00 + 0.50) / 2 = 0.25$ would look like major progress even though nothing was clarified for 98 out of 100 people. Weighting fairly by group shares, $\frac{2}{100} \cdot 0.00 + \frac{98}{100} \cdot 0.50 = 0.49$, immediately tells the computer that this split barely helps overall, steering it instead toward a question that creates **large and noticeably purer subgroups**.

:::slides-and-book{minutes="2.5" subtitle="Splitting Criterion in a Tree" title="How Does a Decision Tree Pick the Best Question? (Purity / Gini)"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/en/05-baum-gini-reinheit.png" class="ml-book-tall" alt="Arch curve of Gini impurity G(p) = 2p(1-p) and halved entropy H(p)/2 over class share p from 0% to 100% with three visual dot groups: on the left at 0%, six blue dots with Gini = 0.00 (pure); at the top center at 50:50, three blue and three orange dots with highest disorder Gini = 0.50; on the right at 100%, six orange dots with Gini = 0.00 (pure)" style="max-height:248px;width:auto;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Figure 7:</strong> Impurity of a tree node from 0% to 100% [@breiman1984cart; @quinlan1986id3].</span>
</div>
<div class="ml-card">
<strong>Principle of the Best Yes/No Question</strong>
<ul>
<li><strong>Goal:</strong> Each question should split a mixed group into two subgroups that are as <strong>uniform ("pure")</strong> as possible.</li>
<li><strong>Gini = 0.00 (left &amp; right):</strong> Only a single class in the group → perfectly uniform.</li>
<li><strong>Gini = 0.50 (center, 50:50):</strong> Maximum mixture → the tree picks the question that pushes weighted Gini closest to 0!</li>
</ul>
</div>
</div>

> At every node, a decision tree tests all candidate threshold questions and picks the one after which the two subgroups are least mixed (**Gini as close to 0 as possible**).
<!-- notes -->
Point to the three dot boxes in the figure: at the top center (50:50), blue and orange cases are thoroughly mixed (Gini = 0.50, maximum disorder). The tree searches for the exact question (e.g., platelets < 140?) that sorts the data as far as possible toward the bottom left (almost all blue, Gini near 0) and bottom right (almost all orange, Gini near 0)!
:::

:::vertiefung{title="Deep Dive 1: Computing Gini Impurity & Information Gain by Hand on 10 Patients"}
Let us work through a complete tree split by hand on **$n = 10$ patients**, of whom **6 are outpatient (0)** and **4 are inpatient (1)**, so $p_0 = 0.6$ and $p_1 = 0.4$:

- **Initial impurity in the parent node:**
  $$G_{\text{parent}} = 1 - (0.6^2 + 0.4^2) = 1 - (0.36 + 0.16) = \mathbf{0.480}$$
  $$H_{\text{parent}} = -\bigl(0.6 \log_2 0.6 + 0.4 \log_2 0.4\bigr) \approx \mathbf{0.971}$$

The computer compares two candidate splitting questions:
1. **Question A (*Platelets < 140?*):** On the left (*Yes*, $n_L = 4$) land **3 inpatient** and **1 outpatient** case ($p_1 = 0.75 \Rightarrow G_L = 1 - (0.75^2 + 0.25^2) = 0.375$). On the right (*No*, $n_R = 6$) land **1 inpatient** and **5 outpatient** cases ($p_1 = 1/6 \Rightarrow G_R = 1 - ((1/6)^2 + (5/6)^2) \approx 0.278$).
   - Weighted impurity after Question A: $G_{\text{after A}} = \frac{4}{10} \cdot 0.375 + \frac{6}{10} \cdot 0.278 = 0.150 + 0.167 = \mathbf{0.317}$.
   - **Purity gain from Question A:** $\Delta G_A = 0.480 - 0.317 = \mathbf{+0.163}$ (information gain $\Delta H_A \approx +0.256$).
2. **Question B (*Sex = female?*):** Both left ($n_L = 5$) and right ($n_R = 5$) receive 2 inpatient and 3 outpatient cases each ($G_L = G_R = 0.480$).
   - Weighted impurity after Question B: $G_{\text{after B}} = 0.480 \Rightarrow \Delta G_B = \mathbf{0.000}$ (no improvement at all).

The algorithm clearly selects **Question A**. *(For a refresher on logarithm and probability rules, see [Appendix B](/en/appendix-b-mathematics/).)*
:::

What happens, however, if you let a single tree keep splitting without any stopping rule (`max_depth=None`)? Figure 8 shows the result on our **hospital dataset**: with every extra layer of questions, the tree carves out smaller bespoke leaves for individual training patients until its training accuracy hits **100.0%** at depth 20, while its test accuracy on unseen patients steadily drops from its peak at **depth 5 (73.9%)** all the way down to **66.1%**. A single decision tree therefore always needs a **complexity limit**, primarily through the maximum question depth `max_depth` or a minimum leaf size `min_samples_leaf`.

:::slides-and-book{minutes="2.5" subtitle="Limit of a Single Tree" title="When a Single Decision Tree Grows Too Deep (Overfitting)"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/en/05-baum-tiefe-overfitting.png" class="ml-book-tall" alt="Training and test accuracy curves of a single decision tree across question depth max_depth from 1 to 20 with three zones: Too shallow (1 to 2), Good balance with best test result at 5 sequential questions (73.9%), and Too deep (from 7 questions onward) with memorization, where the red training curve climbs to 100.0% at depth 20 while the blue test curve drops to 66.1%" style="max-height:248px;width:auto;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Figure 8:</strong> Training vs. test accuracy of a single tree across <code>max_depth</code> [@sadikin2020ehr].</span>
</div>
<div class="ml-card">
<strong>Three Zones of Tree Depth (<code>max_depth</code>)</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Too shallow (1–2 questions):</strong> Too coarse; key patterns are missed (<em>underfitting</em>).</li>
<li class="ml-pm-plus"><strong>Good balance (~5 questions):</strong> Best performance on new cases (<strong>73.9% test accuracy</strong>).</li>
<li class="ml-pm-minus"><strong>Too deep (&gt; 6 questions):</strong> Leaves isolate single individuals → <strong>100.0% train</strong> (by depth 20), yet plunges to <strong>66.1% test</strong>!</li>
</ul>
</div>
</div>

> A single decision tree must have its question depth capped (`max_depth`), or it memorizes random noise; better still, combine many trees into an **ensemble**!
<!-- notes -->
The widening scissors gap in the plot speaks for itself: up to 5 questions, both curves learn genuine patterns together. Starting at question 6, only the red training curve keeps climbing to 100.0%, while the blue test curve on unseen patients bends back downward. That exact weakness of a single tree motivates Ensemble Learning next!
:::

### Ensemble Learning: Combining Many Trees (Bagging and Boosting)

A single decision tree faces a dilemma: if we cap it at very few questions (`max_depth=2`), it stays stable yet misses finer relationships (**underfitting**); if we let it grow deep, it becomes highly sensitive to random outliers in the training set (**high variance / overfitting**).

**Ensemble Learning** resolves this trade-off by not letting *one* tree decide alone, but **combining many trees mathematically**. There are two fundamentally different blueprints for doing so (Figure 9): **Bagging (parallel)** and **Boosting (sequential)**.

:::slides-and-book{minutes="3" subtitle="Two Ensemble Strategies" title="Ensemble Learning: Bagging (Parallel) vs. Boosting (Sequential)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/05-bagging-vs-boosting.drawio.svg" alt="Two-part architecture diagram: on the left, Bagging (Random Forest) trains many independent deep trees in parallel on random row samples with random feature subsets and combines them via equally weighted majority voting, reducing random variance; on the right, Boosting (Gradient Boosting / XGBoost) trains shallow trees sequentially, where Tree 2 learns the residual error r1 of Tree 1 and all corrections are added with a damped learning rate eta" />
<span class="ml-caption">Figure 9: Comparing the two core ensemble strategies: <strong>Bagging</strong> trains independent trees in parallel and averages their predictions [@breiman1996bagging; @breiman2001randomforest]; <strong>Boosting</strong> builds shallow correction trees one after another [@friedman2001gbm; @chen2016xgboost].</span>
</div>

> **Core difference:** **Bagging (Random Forest)** trains many trees independently in parallel and averages their predictions with equal weight (reducing random fluctuations). **Boosting** trains shallow trees sequentially, with each new tree targeting the errors left behind by the previous ones.
<!-- notes -->
Contrast the two sides clearly: on the left, 200 trees work independently side by side (can be computed across many CPU cores simultaneously) and every vote counts equally. On the right, Tree 2 builds directly on Tree 1's errors, so boosting trees must be trained one after another!
:::

#### 6. Random Forest (Bagging)

For a vote across 200 decision trees to add value, those 200 trees must **not all look identical** (since 200 copies of the same tree make the same mistake 200 times). **Leo Breiman** therefore combined two deliberate sources of randomness into the **Random Forest** [@breiman1996bagging; @breiman2001randomforest] (Figure 9 left and Figure 10):
1. **Random data rows per tree (*bootstrap sample / bagging*, 1996):** If the training table has $n$ rows, each tree draws $n$ rows **at random with replacement** before training. Every tree thus sees a slightly different training mix (roughly 63.2% of the original rows, with some repeated).
2. **Random feature columns per node (*feature subsampling*, 2001):** Varying only the rows leaves a snag: if one column is especially strong (like *platelets* in our hospital table), almost every tree would still ask about platelets right at the top, making all trees look very similar. A Random Forest therefore gives each tree **only a small, freshly drawn subset of $m \approx \sqrt{p}$ columns to choose from at every individual node** (with $p = 10$ columns, just 3 random columns per split). Whenever platelets are not among those 3, the tree must uncover independent patterns in *leukocytes*, *hematocrit*, or *age*.

In the end, all $B$ trees (e.g., 200 trees) cast their vote with **equal weight**. Because the individual trees now make their outlier mistakes in different places, those random errors cancel one another out in the average (**strong variance reduction**): adding more trees to a Random Forest does **not** cause new overfitting, but stabilizes the prediction.

:::slides-and-book{minutes="3" subtitle="Ensemble Method 1 · Diversity Against Overfitting" title="Random Forest: Double Randomness"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/diagrams/en/05-random-forest-prinzip.drawio.svg" alt="Diagram of a Random Forest: from the original 10-column table, Tree 1, Tree 2 through Tree 200 each receive their own random row sample (bootstrap) and only 3 randomly drawn columns (square root of 10) at each node; at the end, all 200 individual votes are averaged with equal weight to p = 0.74 for class 1" />
<span><strong>Figure 10:</strong> Double randomness in a Random Forest (bootstrap rows + random columns per node) with equally weighted voting [@breiman1996bagging; @breiman2001randomforest].</span>
</div>
<div class="ml-card">
<strong>Why Must the Trees Be Different?</strong>
<ul>
<li><strong>Randomness 1 (rows) [@breiman1996bagging]:</strong> Each tree trains on its own random sample drawn with replacement (<em>bootstrap</em>).</li>
<li><strong>Randomness 2 (columns) [@breiman2001randomforest]:</strong> Only √p random columns are available per node → prevents one dominant column from making every tree alike; all B votes count equally at the end.</li>
</ul>
</div>
</div>

> **Major practical advantage:** A `RandomForestClassifier(n_estimators=200)` often delivers very strong results **without extensive hyperparameter tuning** and trains completely in parallel!
<!-- notes -->
Walk through the concrete numbers in the diagram: at a given node, Tree 1 can only choose from {Platelets, Age, MCV}, while Tree 2 chooses from {Leukocytes, Hematocrit, Sex}. Each tree thus discovers different facets, and in the end 148 trees vote "Inpatient" and 52 vote "Outpatient" → probability p = 148/200 = 0.74!
:::

<div class="ml-cols">
<div class="ml-card">
<strong>Strengths of Random Forest [@breiman2001randomforest]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Low-maintenance all-rounder:</strong> Usually delivers strong results right out of the box with default settings (<code>n_estimators=200</code>), with no scaling needed.</li>
<li class="ml-pm-plus"><strong>Resistant to overfitting from extra trees:</strong> Adding more trees reduces variance rather than memorizing noise; fully parallelizable.</li>
</ul>
</div>
<div class="ml-card">
<strong>Weaknesses of Random Forest</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Loss of direct readability:</strong> 200 deep trees can no longer be read on a single page (explained via Feature Importance / SHAP in Lecture 09).</li>
<li class="ml-pm-minus"><strong>Memory &amp; accuracy ceiling:</strong> Large forests of deep trees consume more memory and often trail carefully tuned Gradient Boosting slightly on very large tables.</li>
</ul>
</div>
</div>

#### 7. Gradient Boosting: `XGBoost`, `LightGBM`, and `HistGradientBoosting`

**Gradient Boosting**, introduced in 2001 by **Jerome H. Friedman** [@friedman2001gbm], achieves its accuracy from the opposite direction (Figure 9 right and Figure 11): instead of many deep independent trees, it uses **shallow, cautious trees** (typically `max_depth=3` to 5) that **sequentially** correct the remaining errors of their predecessors *(illustrated on the probability scale in Figure 11 for intuition; internally, the model adds corrections on the log-odds score $F_m$ before applying the sigmoid function $\sigma(F_m)$, see Deep Dive 2)*:
- **Step 0 (Base starting estimate):** The model begins with a rough baseline estimate for all cases, such as the overall hospital admission rate $p_0 = 0.40$. For a genuinely sick patient ($y = 1.00$), that leaves a **residual error (*pseudo-residual*)** of $1.00 - 0.40 = +0.60$.
- **Step 1 (Shallow Tree 1):** The first small tree no longer learns the raw class $y$, but **specifically tries to predict this residual error**. To avoid overshooting the target, the model adds the tree's proposed correction damped by a small **learning rate $\eta$** (e.g., 0.05, *shrinkage*), raising the estimate for our patient from 0.40 to, say, 0.65 (leaving a smaller residual of +0.35).
- **Steps 2 through $M$:** Each additional shallow tree focuses specifically on the cases where the running sum $F_m(x) = F_0 + \eta h_1(x) + \dots + \eta h_m(x)$ is still off the mark.

Three closely related implementations dominate tabular machine learning in practice today:
- **`XGBoost` (Tianqi Chen & Carlos Guestrin, 2016 [@chen2016xgboost]):** Extended Gradient Boosting with built-in weight regularization (analogous to Ridge and Lasso from Lecture 04) and an automatically learned branch direction for missing values (`NaN`).
- **`LightGBM` (Guolin Ke et al., 2017 [@ke2017lightgbm]) & `HistGradientBoostingClassifier` (built directly into `scikit-learn`):** With 100,000 patients, a classical tree has to test thousands of exact decimal values per column as candidate split thresholds. **Histogram-based boosting** groups each numeric column before training into at most **255 fixed value bins (histogram buckets)** and checks splits only at those 255 bin edges. Training runs **10 to 20 times faster**, uses far less memory, and handles missing values (`NaN`) and categorical columns natively without manual conversion.

:::slides-and-book{minutes="3" subtitle="Ensemble Method 2 · Sequential Correction" title="Gradient Boosting: Step-by-Step Error Correction"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/diagrams/en/05-gradient-boosting-prinzip.drawio.svg" alt="Diagram of Gradient Boosting on a sick patient with true target y = 1.00: Step 0 starts at base rate p0 = 0.40 (error +0.60 remaining); Shallow Tree 1 corrects damped by learning rate eta by +0.25 to p1 = 0.65 (residual +0.35); Shallow Trees 2 to M refine further to pm = 0.88 (class 1 hit), shown schematically on the probability scale" />
<span><strong>Figure 11:</strong> Step-by-step error correction in Gradient Boosting (shown schematically on the probability scale; internally summed in log-odds $F_m$) [@friedman2001gbm].</span>
</div>
<div class="ml-card">
<strong>Principle &amp; Production Libraries [@friedman2001gbm; @chen2016xgboost; @ke2017lightgbm]</strong>
<ul>
<li>Shallow trees (depth 3–5) learn <strong>residual errors sequentially</strong> (y − p) with a small learning rate η (~0.05) and <em>early stopping</em>.</li>
<li><strong>XGBoost</strong> (regularization &amp; <code>NaN</code> paths) plus <strong>LightGBM / <code>HistGradientBoosting</code></strong> (255 histogram bins → 10–20× faster).</li>
</ul>
</div>
</div>

> **Random Forest vs. Gradient Boosting:** **Random Forest** is the low-maintenance all-rounder with little tuning; **Gradient Boosting** with a tuned learning rate $\eta$ and shallow depth usually achieves the highest accuracy on tabular data!
<!-- notes -->
Walk through the numerical example: the patient truly needs hospital admission (target 1.00). Starting value is 0.40 (error +0.60). Tree 1 nudges carefully by +0.25 to 0.65; subsequent shallow trees push the remainder to 0.88. Rather than one big leap, many small corrective steps reach the target safely!
:::

<div class="ml-cols">
<div class="ml-card">
<strong>Strengths of Gradient Boosting [@friedman2001gbm; @chen2016xgboost; @ke2017lightgbm]</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Top accuracy on tables:</strong> Systematically reduces error (<em>bias</em>) and captures sharp thresholds and feature interactions precisely.</li>
<li class="ml-pm-plus"><strong>Fast &amp; <code>NaN</code>-aware:</strong> Modern histogram implementations (<code>LightGBM</code>, <code>HistGradientBoosting</code>, <code>XGBoost</code>) handle missing values natively and scale to large tables.</li>
</ul>
</div>
<div class="ml-card">
<strong>Weaknesses of Gradient Boosting</strong>
<ul class="ml-pm-list">
<li class="ml-pm-minus"><strong>Overfitting risk without guardrails:</strong> Too many steps at too high a learning rate η will memorize random noise → requires a small learning rate, shallow depth, and <em>early stopping</em>.</li>
<li class="ml-pm-minus"><strong>Sequential training &amp; tuning:</strong> Trees depend on earlier trees (less trivially parallel across trees than Random Forest) and require more careful hyperparameter selection.</li>
</ul>
</div>
</div>

:::vertiefung{title="Deep Dive 2: Why Is It Called Gradient Boosting? Pseudo-Residuals as Gradient Descent in Function Space"}
The name **Gradient Boosting** builds a direct mathematical bridge to **Gradient Descent** from [Lecture 04](/en/04-supervised-learning-regression/) [@friedman2001gbm]: instead of updating individual weights $w_j$, Gradient Boosting updates the **prediction score $F(x_i)$ directly at each training point $x_i$**. Substituting $\hat{p}_i = \sigma(F_i) = \frac{1}{1 + e^{-F_i}}$ into Log Loss yields:

$$\mathcal{L}\bigl(y_i, F_i\bigr) = -y_i \ln \sigma(F_i) - (1 - y_i) \ln\bigl(1 - \sigma(F_i)\bigr) = \ln(1 + e^{F_i}) - y_i F_i$$

Differentiating this loss with respect to the current score $F_i$ (using the chain rule, see [Appendix B](/en/appendix-b-mathematics/)), almost everything cancels out:

$$\frac{\partial \mathcal{L}(y_i, F_i)}{\partial F_i} = \frac{e^{F_i}}{1 + e^{F_i}} - y_i = \sigma(F_i) - y_i = \hat{p}_i - y_i$$

The **negative derivative** (the exact downhill direction into the error valley) for each training point is therefore simply the difference between the true class and the current probability:

$$r_{i,m} = -\frac{\partial \mathcal{L}\bigl(y_i, F_{m-1}(x_i)\bigr)}{\partial F_{m-1}(x_i)} = y_i - \hat{p}_{i,m-1}$$

In round $m$, a small regression tree $h_m(x)$ is trained on precisely these **pseudo-residuals** $(x_i, r_{i,m})$ and added with learning rate $\eta$: $F_m(x) = F_{m-1}(x) + \eta \, h_m(x)$. (`XGBoost` [@chen2016xgboost] also uses the second derivative $\hat{p}_i(1 - \hat{p}_i)$, computing a precise *Newton step* per leaf.)
:::

:::slides-only{layout="section" minutes="0.5"}
# In Detail III: All Seven Methods Compared
## Decision Boundaries, Tabular Advantage & Feature Importance
:::

### All Seven Classification Algorithms in Direct Visual & Interactive Comparison

Now that we have met all seven classification methods individually, let us place them side by side on the exact same data. Every algorithm brings its own built-in assumption about **what shape a decision boundary is allowed to take** (known in the literature as *inductive bias* [@domingos2012]): Logistic Regression allows only a straight line, Naive Bayes fits per-column bell curves, k-NN adapts locally to nearest neighbors, SVM with an RBF kernel forms smooth arcs, and decision trees carve the plane into right-angled steps (Figure 12). Pay special attention to Panel 5 (bottom center) for the unconstrained single tree: it fences in every noisy training point with narrow rectangular strips (Train 100.0%), yet falls even behind the simple straight line on unseen test points (83.0%).

:::slides-and-book{minutes="3" subtitle="Decision Boundaries Compared" title="Six Classification Algorithms on the Same Data: Train vs. Test Accuracy"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/05-entscheidungsgrenzen-vergleich.png" alt="Six-panel grid on the same noisy half-moon data with blue and orange training points and white or red decision boundaries: 1. Logistic Regression with rigid diagonal straight line (Train 88.0%, Test 84.8%); 2. Gaussian Naive Bayes with gently curved boundary (Train 88.0%, Test 83.9%); 3. k-NN with k=7 and local neighborhood contour (Train 89.4%, Test 86.6%); 4. SVM with RBF kernel and smooth S-shaped boundary (Train 88.5%, Test 88.4%); 5. Unconstrained single tree with sharp red noise strips (Train 100.0%, Test 83.0%, Overfit!); 6. Random Forest of 100 trees with smoothed staircase contour (Train 97.1%, Test 85.7%)" />
<span class="ml-caption">Figure 12: Same data, six different ways of separating classes with decision boundaries. The unconstrained single tree (bottom center) hits 100.0% in training, yet performs worst on test data (83.0%) [@domingos2012; @james2023islp].</span>
</div>

> Trying to classify every (potentially noisy) training point correctly (training accuracy near 100%) memorizes random noise and leads to worse decisions on new cases in real deployment!
<!-- notes -->
Spell out the practical consequence clearly: if an outlier patient in training happened to be admitted with a headache, the unconstrained tree builds a private mini-island around those exact blood values and will later wrongly admit similar patients who only needed outpatient care!
:::

In this lecture's first interactive lab, you can explore all **seven classification algorithms** (including **Gradient Boosting**) live on two datasets: the **noisy half-moons** and a **2D slice of the hospital dataset** (*platelets vs. leukocytes*, 195 stratified patients [@sadikin2020ehr]). For Random Forest and Gradient Boosting, you can dial the number of trees all the way down to the single-tree baseline $B = 1$ or $M = 1$:

:::marimo{title="Lab 1: Decision Boundaries of Seven Classifiers" source="/notebooks/en/marimo/05_classification_decision_boundaries.py" description="Compare Logistic Regression, Naive Bayes, k-NN, SVM (RBF), Decision Tree, Random Forest, and Gradient Boosting on half-moons and hospital blood values (including the single-tree baseline B = 1)."}
:::

The following Python snippet shows how uniformly all seven classification algorithms are defined in `scikit-learn`; methods relying on distances or weights receive an upstream `StandardScaler()`:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

# Distance- and weight-based models receive StandardScaler; trees stay unscaled
classifiers = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression()),
    "Gaussian Naive Bayes": GaussianNB(),
    "k-NN (k=7)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    "SVM (RBF Kernel)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0)),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_depth=5, random_state=42),
}
```

All seven models are then trained with the exact same `clf.fit(X_train, y_train)` call and evaluated on `X_test`.

:::slides-only{minutes="3.5" subtitle="Live Experiment · Lab 1"}
### Live Demo: Decision Boundaries of Seven Classifiers
<iframe src="/marimo/en/05_classification_decision_boundaries/index.html?embed=slide" title="Interactive comparison of decision boundaries across seven classification algorithms on half-moons and hospital blood values" class="ml-demo-iframe"></iframe>

> **What you see here:** Logistic Regression draws only a straight line, a deep single tree memorizes random points as small islands (**overfitting**), while **ensembles** and **SVM** capture the underlying pattern.
<!-- notes -->
Click through briefly in class: 1. Logistic Regression (rigid straight line cuts through both arcs) → 2. SVM with RBF kernel (curved boundary cleanly separates both half-moons) → 3. Decision Tree depth 4 vs. depth 12 (red mini-islands around individual noise points) → 4. Random Forest B = 1 vs. B = 35 (outlier islands vanish) → 5. Switch top left to "Hospital 2D".
:::

### Why Tree Ensembles Lead on Tabular Data & What Feature Importance Shows

To wrap up the theory, let us pin down two findings of major practical importance separately:

1. **Why do tree ensembles still beat deep neural networks on tabular data?**
   At NeurIPS **2022**, **Léo Grinsztajn, Edouard Oyallon, and Gaël Varoquaux** benchmarked modern deep learning architectures against `RandomForest`, `XGBoost`, and `HistGradientBoosting` across 45 real-world tabular datasets with extensive hyperparameter tuning for every method [@grinsztajn2022tabular]. Tree ensembles came out clearly ahead, and the authors experimentally demonstrated **three causes**:
   - *Sharp thresholds instead of smooth transitions:* Neural networks favor mathematically smooth, gentle curves. Tabular data from business, law, and medicine, however, often contain abrupt steps (tax brackets, pricing tiers, clinical lab cutoffs) that an if-then split hits exactly.
   - *Resilience to uninformative extra columns:* When a table contains 20 irrelevant columns alongside 8 important ones, a neural network initially mixes all columns into its weights and noticeably loses test performance. A tree checks purity gain at every split: if a column brings no gain, it is **never queried**.
   - *Each column carries its own meaning:* Slightly rotating the pixels of a photograph still shows the same object; mixing *age in years* and *hemoglobin in g/dl* in a table into a rotated linear combination destroys the direct domain meaning of the individual column axes.

:::slides-only{minutes="2.5" subtitle="Research Finding"}
### Why Tree Ensembles Beat Deep Nets on Tabular Data
<div class="ml-cols">
<div class="ml-card">
<strong>NeurIPS Benchmark Across 45 Datasets [@grinsztajn2022tabular]</strong>
<ul>
<li>On structured tables (~1,000 to 100,000 rows), <strong>XGBoost, LightGBM &amp; Random Forest</strong> outperform even heavily tuned deep neural networks.</li>
<li>Tree ensembles also train on standard CPU hardware in seconds rather than hours.</li>
</ul>
</div>
<div class="ml-card">
<strong>The 3 Structural Reasons</strong>
<ol>
<li><strong>Abrupt thresholds:</strong> Trees capture hard step rules exactly; neural nets artificially smooth them out.</li>
<li><strong>Protection against irrelevant columns:</strong> Useless columns yield no purity gain and get ignored.</li>
<li><strong>Distinct column meaning:</strong> Each table column (<em>age</em>, <em>income</em>, <em>lab value</em>) acts along its own axis.</li>
</ol>
</div>
</div>

> **Practical guidance:** For **images, audio & text**, Deep Learning wins (starting in Lecture 07); for **tabular data**, **Random Forest & Gradient Boosting** are your strongest default choice!
<!-- notes -->
This dedicated slide takes away the pressure to jump straight to a deep neural network for every spreadsheet or database table: the right tool always depends on the data structure!
:::

2. **How does an ensemble of 200 trees reveal which columns mattered (*Feature Importance*)?**
   A single small decision tree of depth 3 can be printed out and read branch by branch; with 200 trees in a Random Forest or Gradient Boosting model, that is impossible. As a compact summary, `model.feature_importances_` therefore computes **feature importance**: for each column, it sums across every split of all 200 trees **how much that column reduced Gini impurity in total**, normalized to percentages (summing to 100%).
   - *Why this is useful:* You see at a glance whether the model relies on domain-plausible primary drivers (or accidentally exploits a sequential customer ID / data leak).
   - *Two limitations you must know:* First, feature importance carries **no sign** (it shows, for example, 21.6% importance for *platelets*, yet does not by itself tell you whether *high* or *low* values raise risk). Second, this Gini sum favors columns with many distinct numerical values over simple 0/1 columns, and when two columns are strongly correlated (such as *hemoglobin* and *hematocrit*), it splits their percentage points across both. More accurate, sign-preserving explanation methods (**Permutation Importance** and **SHAP**) are covered in [Lecture 09 (Explainable AI)](/en/09-explainable-ai-fairness/).

:::slides-only{minutes="2.5" subtitle="Model Explainability"}
### Feature Importance: Which Features Drive a Tree Ensemble?
<div class="ml-cols">
<div class="ml-card">
<strong>How <code>feature_importances_</code> Is Computed</strong>
<ul>
<li>200 trees can no longer be read individually on paper.</li>
<li>For each column, the model sums across all splits in all trees <strong>how much that column reduced impurity</strong> (normalized to 100%).</li>
<li>Immediately yields a ranked list of the strongest drivers.</li>
</ul>
</div>
<div class="ml-card">
<strong>Two Important Interpretation Limits</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Sanity check:</strong> Are domain-sensible features at the top (or a suspicious ID column)?</li>
<li class="ml-pm-minus"><strong>No sign:</strong> Shows <em>how strongly</em> a column matters, not in which direction.</li>
<li class="ml-pm-minus"><strong>Correlation effect:</strong> Closely linked columns split their percentage share among themselves (→ <em>SHAP</em> in Lecture 09).</li>
</ul>
</div>
</div>

> **Practical tip:** After training any ensemble, inspect the **Feature Importance** bar chart together with domain experts first to check domain plausibility!
<!-- notes -->
Giving this its own slide pays off immediately in the Case Study: when we look at the real emergency room feature importance chart in a moment, students already understand why the six correlated red blood cell columns split their percentage share among themselves!
:::

---

## Case Study

*Level 2: End-to-End Applied Case Study on a Hospital Dataset*

:::slides-only{layout="section" minutes="0.5"}
# Case Study: Hospital Admission
## Outpatient or Inpatient Across 4,412 Patient Records
:::

### Starting Point: Initial Triage From a Routine Blood Count

Put yourself in a hospital admissions unit: every day, numerous patients are examined and routinely given a complete blood count. Inpatient beds are scarce; at the same time, no seriously ill person may be sent home untreated. Even a first glance at platelets (*thrombocytes*) in Figure 13 reveals the typical non-linear risk pattern in the raw data. Our question is: **How accurately can we predict from eight standard blood values, age, and sex alone whether inpatient admission (`in` = 1) was ordered or outpatient care (`out` = 0) sufficed?**

For this, we use the anonymized hospital dataset published under **CC BY 4.0** (*EHR Dataset for Patient Treatment Classification*) by **Mujiono Sadikin (2020)** [@sadikin2020ehr] (`datasets/krankenhaus.csv`, kept under its original German filename for cross-edition reproducibility) with **4,412 patient records** and zero missing entries:
- **Red blood cell count & oxygen transport (6 columns):** `HAEMATOCRIT` (cell share of blood volume in %), `HAEMOGLOBINS` (red blood pigment in g/dl), `ERYTHROCYTE` (red blood cells in millions/µl), plus the three closely related indices `MCV` (mean corpuscular volume), `MCH` (hemoglobin per cell), and `MCHC` (hemoglobin concentration). *Key EDA finding:* these six values describe the same transport system and correlate strongly biologically.
- **Immune defense & blood clotting (2 columns):** `LEUCOCYTE` (white blood cells in thousands/µl, typically elevated in inflammation and infection) and `THROMBOCYTE` (platelets in thousands/µl for clotting; here both severely low and severely high values are clinical warning signs).
- **Demographics & target class:** `AGE` (age from 1 to 99 years), `SEX` (`F` / `M`), and the recorded decision `SOURCE` with **2,628 outpatient cases (`out` = 0, 59.6%)** and **1,784 inpatient admissions (`in` = 1, 40.4%)**.

:::slides-only{minutes="2" subtitle="Applied Case Study · Dataset"}
### Emergency Room Case Study: 4,412 Patient Records & 8 Blood Values
<div class="ml-cols">
<div class="ml-card">
<strong>Dataset (<code>krankenhaus.csv</code>, n = 4,412) [@sadikin2020ehr]</strong>
<ul>
<li><strong>Target class <code>SOURCE</code>:</strong> 59.6% outpatient (2,628 cases) vs. 40.4% inpatient (1,784 cases); 0 missing entries.</li>
<li><strong>Demographics:</strong> <code>AGE</code> (1–99 years) &amp; <code>SEX</code> (<code>F</code> / <code>M</code>).</li>
<li><strong>Majority baseline:</strong> Always predicting "outpatient" already hits <strong>59.6%</strong>.</li>
</ul>
</div>
<div class="ml-card">
<strong>8 Complete Blood Count Lab Values</strong>
<ul>
<li><strong>Red blood count (6 strongly correlated columns):</strong> <code>HAEMATOCRIT</code>, <code>HAEMOGLOBINS</code>, <code>ERYTHROCYTE</code>, <code>MCV</code>, <code>MCH</code>, <code>MCHC</code>.</li>
<li><strong>Immune defense:</strong> <code>LEUCOCYTE</code> (white blood cells).</li>
<li><strong>Blood clotting:</strong> <code>THROMBOCYTE</code> (platelets, two-sided risk threshold!).</li>
</ul>
</div>
</div>

> **Task:** Predict from 8 blood values, age, and sex across 4,412 patients whether inpatient admission is needed (40.4%) or outpatient care suffices (59.6%).
<!-- notes -->
Briefly frame the three main blood groups for non-medical students: red blood count = oxygen transport, leukocytes = immune defense in inflammation, thrombocytes = platelets for clotting.
:::

:::slides-and-book{minutes="2.5" subtitle="Non-Linear Risk in the Raw Data" title="Platelet U-Curve: Why a Straight Line Fails Here"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/05-thrombozyten-u-kurve.png" alt="Bar chart of inpatient admission rates across seven platelet intervals on 4,412 patient records: below 100 thousand/µl the rate is 86.6%, drops to 30.6% in the normal 200 to 349 thousand/µl range, and rises again to 50.0% at 600 thousand/µl and above (U-shape); a dashed line marks the 40.4% overall average and a dashed red curve illustrates why Logistic Regression misses the right-hand rise from 600 thousand/µl onward" />
<span class="ml-caption">Figure 13: Inpatient admission rate by platelet interval on <code>krankenhaus.csv</code> (n = 4,412, CC BY 4.0) [@sadikin2020ehr].</span>
</div>

> **Finding in the raw data:** In the normal range (200–349 thousand/µl), the admission rate is **30.6%**; both low (&lt; 100: **86.6%**) and strongly elevated values (≥ 600: **50.0%**) drive risk up, a U-shape that a single straight line cannot capture!
<!-- notes -->
Connect directly back to the weakness of Logistic Regression from In Detail I: the dashed red curve keeps falling stubbornly and completely misses the renewed jump in risk at 600 thousand/µl and above. Decision trees and ensembles effortlessly place one split on the left and one on the right of the normal range!
:::

### Three Essential Preparation Steps Before Training

Before training the first classifier, we perform three targeted transformations, each with a concrete technical reason:
1. **Convert text columns to numbers (`SEX` and `SOURCE`):** Mathematical algorithms compute products $w_j x_j$, distances, or magnitude comparisons $x_j \le s$ and cannot operate directly on text strings like `"F"`, `"M"`, `"in"`, or `"out"`. We therefore map them unambiguously to 0 and 1 (`.map({"F": 1, "M": 0})` and `.map({"in": 1, "out": 0})`).
2. **Stratified 70% training (3,088 records) / 30% test (1,324 records) split (`stratify=y`):** With 4,412 rows, a 70/30 split yields 1,324 test patients (including 535 true inpatient cases) for a statistically solid test set, and `stratify=y` guarantees the exact same 40.4% inpatient share in both subsets.
3. **Bake standardization (`StandardScaler`) directly into the model pipeline:** In the raw data, `THROMBOCYTE` averages around 258 (typically 200–400), whereas `ERYTHROCYTE` averages only about 4.5 (a ~57× scale gap). Without scaling, the platelet column alone dominates every distance calculation (causing an unscaled `SVC` to miss nearly 60% of all inpatient cases!) and `LogisticRegression` fails to converge with a `ConvergenceWarning`. Wrapping both inside `make_pipeline(StandardScaler(), ...)` fixes both issues and computes the mean and standard deviation strictly on `X_tr`:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

# 1. Map text columns to 0/1 numbers and 2. perform a stratified 70/30 split
df = pd.read_csv("datasets/krankenhaus.csv")
df["SEX"] = df["SEX"].map({"F": 1, "M": 0})
y = df["SOURCE"].map({"in": 1, "out": 0})
X = df.drop(columns=["SOURCE"])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

# 3. Train baseline, scaled Logistic Regression, and tree ensembles
base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr)
hgb = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.05, random_state=42).fit(X_tr, y_tr)
print("Baseline:", round(accuracy_score(y_te, base.predict(X_te)), 3), "| LogReg:", round(accuracy_score(y_te, logreg.predict(X_te)), 3))
print("RF Test-Acc:", round(accuracy_score(y_te, rf.predict(X_te)), 3), "| RF AUC:", round(roc_auc_score(y_te, rf.predict_proba(X_te)[:, 1]), 3))
```

*(For the external `xgboost` package, the analogous call is `xgb.XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05).fit(X_tr, y_tr)` [@chen2016xgboost].)*

:::slides-only{minutes="2.5" subtitle="Data Preparation"}
### Three Essential Preparation Steps on `krankenhaus.csv`
<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.55rem;">
<div class="ml-card">
<strong>1. Text → Numbers</strong>
<ul>
<li>Equations &amp; distances cannot compute on text (<code>"F"</code>, <code>"in"</code>).</li>
<li>Unambiguous mapping to 0 and 1 via <code>.map(...)</code>.</li>
</ul>
</div>
<div class="ml-card">
<strong>2. Stratified 70/30 Split</strong>
<ul>
<li>3,088 training &amp; 1,324 test records (535 inpatient test cases).</li>
<li><code>stratify=y</code> locks in exactly 40.4% inpatient cases in both splits.</li>
</ul>
</div>
<div class="ml-card">
<strong>3. <code>StandardScaler</code> in Pipeline</strong>
<ul>
<li><code>THROMBOCYTE</code> (~258) is ~57× larger than <code>ERYTHROCYTE</code> (~4.5).</li>
<li>Unscaled <code>SVC</code> misses <strong>nearly 60%</strong> of sick patients; trees need no scaling.</li>
</ul>
</div>
</div>

> **Key takeaway:** Always bind `StandardScaler()` and your classifier together via `make_pipeline(...)` so scaling parameters are learned only on training data and applied identically at test time.
<!-- notes -->
Emphasize briefly: none of these three steps is cosmetic. Without step 1, Python immediately throws a ValueError; without step 2, the test class ratio fluctuates at random; and without step 3, Logistic Regression and SVM fail technically on the differing units!
:::

### All Classification Algorithms Compared Head-to-Head

Let us now compare all seven algorithms (in ten variants total, including the baseline and tree-depth contrast) on the exact same **3,088 training records** and **1,324 unseen test patients**. Alongside overall **Test Accuracy**, we examine two additional practically vital columns that we will develop systematically next week in [Lecture 06](/en/06-model-evaluation/):
- **Inpatient Recall (hit rate on sick patients / sensitivity):** Answers the clinically crucial question: *"Of all 535 test patients who truly needed inpatient admission ($y = 1$), what percentage did the model actually catch using the default `.predict()` (threshold 0.50)?"*
- **ROC-AUC (ranking quality of probabilities from 0.50 to 1.00):** Measures, independent of any single threshold, how cleanly the model assigns higher probabilities to inpatient cases than to outpatient cases (0.50 = blind coin flip, 1.00 = perfect risk ranking).

| Classification Algorithm | Train Accuracy | Test Accuracy | Inpatient Recall<br />(caught hospital cases) | ROC-AUC | Domain Assessment of the Result |
|---|---:|---:|---:|---:|---|
| **0. Majority Baseline (`DummyClassifier`)** | 59.6% | **59.6%** | 0.0% | 0.500 | Always predicts "outpatient": nearly 60% hits, yet catches **not a single** inpatient case! |
| **1. Single Tree (unconstrained)** | **100.0%** | **66.1%** | 58.7% | 0.649 | **Memorization (overfitting):** Hits 100% in training, drops sharply on unseen cases. |
| **2. Gaussian Naive Bayes** | 69.8% | **68.7%** | 50.3% | 0.743 | Counts the 6 correlated red blood cell columns multiple times and loses accuracy as a result [@hand2001naivebayes]. |
| **3. Logistic Regression (scaled)** | 72.1% | **71.7%** | 51.0% | 0.761 | Stable with no overfitting, yet a straight line cannot capture two-sided blood-value thresholds. |
| **4. k-NN (k = 11, scaled)** | 76.9% | **73.6%** | 58.7% | 0.784 | Local neighborhood comparison beats the straight line by +1.9 percentage points. |
| **5. Single Tree (`max_depth=5`)** | 75.6% | **73.9%** | 59.8% | 0.775 | **Depth limit:** Capping at 5 questions forces generalizable groups (+7.8 percentage points). |
| **6. SVM (RBF kernel, scaled)** | 78.4% | **74.9%** | 56.4% | 0.800 | Curved boundary achieves strong ranking quality (AUC 0.800), yet catches fewer sick patients at 0.50. |
| **7. `HistGradientBoosting` (`max_depth=5`)** | 85.6% | **75.2%** | 62.6% | 0.805 | Pre-bins numeric values into 255 intervals (histograms): trains very fast with strong performance [@ke2017lightgbm]. |
| **8. Gradient Boosting (`max_depth=3`)** | 79.6% | **75.8%** | 61.7% | **0.815** | Best risk ranking of all methods (AUC 0.815) with a small gap between training and test [@friedman2001gbm]. |
| **9. Random Forest (200 trees)** | 100.0% | **76.0%** | **64.7%** | 0.808 | Highest Test Accuracy (76.0%) and highest Recall at threshold 0.50 (+9.9 percentage points over single tree) [@breiman2001randomforest]. |

Based on these numbers, what would be the **ideal workflow if a hospital wants both high overall accuracy and high recall on inpatient cases**? The answer comes in three clear stages:
1. **Pick the strongest base model by ROC-AUC:** First, choose one of the two leading tree ensembles (**Gradient Boosting** at AUC = 0.815 or **Random Forest** at AUC = 0.808), because their estimated probabilities $\hat{p}$ rank sick and healthy patients most reliably across the full spectrum.
2. **Lower the decision threshold deliberately for higher recall ([Lecture 06](/en/06-model-evaluation/)):** On these same ten blood values, outpatient and inpatient populations overlap biologically. On a fixed dataset, overall accuracy and recall therefore face an **unavoidable trade-off** past a certain point: lowering our Random Forest's decision threshold from 0.50 to **$\tau = 0.30$** raises **Recall from 64.7% to 82.6%** (cutting missed emergencies in half, from 189 down to 93), while overall accuracy dips to **66.4%** due to extra precautionary checks (for Gradient Boosting, $\tau = 0.30$ achieves **80.7% Recall** at **72.5% Accuracy**; mere class reweighting via `class_weight="balanced"` in Random Forest raises recall only modestly to 68.6% at 76.1% accuracy).
3. **Collect stronger clinical features to push both above 90% simultaneously:** No algorithm in the world, however sophisticated, can infer a bone fracture, shortness of breath, or an abnormal ECG from a routine blood count alone. If you want *both* above 90% accuracy and above 90% recall at once, the biggest lever is not switching models, but adding richer input features (chief complaint, blood pressure, oxygen saturation, CRP inflammation marker).

:::slides-only{minutes="3.5" subtitle="Results on 1,324 Test Patients"}
### All Classification Algorithms Compared Head-to-Head

| Algorithm (3,088 Train → 1,324 Test) | Train Acc | Test Acc | Inpat. Recall | ROC-AUC | Assessment |
|---|---:|---:|---:|---:|---|
| **Majority Baseline** | 59.6% | 59.6% | 0.0% | 0.50 | Minimum bar ("all outpatient") |
| **Single Tree (unconstrained)** | **100.0%** | **66.1%** | 58.7% | 0.65 | **Severe overfitting!** |
| **Logistic Regression** | 72.1% | 71.7% | 51.0% | 0.76 | Straight line (Naive Bayes: 68.7%) |
| **k-NN (k = 11, scaled)** | 76.9% | 73.6% | 58.7% | 0.78 | Local neighborhood comparison |
| **Single Tree (`max_depth=5`)** | 75.6% | **73.9%** | 59.8% | 0.78 | +7.8 pp from depth limit |
| **SVM (RBF Kernel)** | 78.4% | 74.9% | 56.4% | 0.80 | Smooth non-linear boundary |
| **Gradient Boosting (`depth=3`)** | 79.6% | **75.8%** | 61.7% | **0.82** | Highest AUC (HistGB: 75.2%) |
| **Random Forest (200 trees)** | 100.0% | **76.0%** | **64.7%** | 0.81 | **Best Test Acc &amp; Recall!** |

> An unconstrained single tree drops back to 66.1% due to overfitting; capping it at 5 questions (73.9%) and especially **Random Forest (76.0%)** and **Gradient Boosting (75.8%)** deliver the most accurate predictions on unseen patients.
<!-- notes -->
Connect the three tree rows together: unconstrained single tree = 66.1% → single tree capped at 5 questions = 73.9% → 200 trees in a Random Forest = 76.0%! And point out the answer to "How do we push Recall well above 64.7%?": keep the ensemble and lower the decision threshold from 0.50 to 0.30 → 82.6% Recall, cutting missed cases in half (Lecture 06)!
:::

### Key Lab Values, Interactive Ensemble Explorer, and Bridge to Lecture 06

Figure 14 summarizes the model ranking across all ten variants (left) and the **Feature Importance** of our Random Forest (right). By a clear margin, the most important feature in the model is **platelets (`THROMBOCYTE`, 21.6%)**, followed by **leukocytes (12.3%)**, **hematocrit (11.7%)**, **erythrocytes (10.2%)**, and **age (9.8%)**, while **sex (1.8%)** has almost no influence on admission.

A look at the raw data confirms our exact observation from Logistic Regression about why non-linear tree ensembles win here. With low platelets (< 150 thousand/µl), **78.2%** of patients require inpatient admission; in the middle normal range (200–349 thousand/µl), the admission rate drops to **30.6%**, then climbs noticeably again at strongly elevated values (> 450 thousand/µl: **38.9%**, and from 600 thousand/µl onward even **50.0%**, see Figure 13). We also see the correlation effect in feature importance confirmed: the six biologically tightly linked red blood cell columns split their large combined contribution of roughly 55% across six individual bars between 7.7% and 11.7%.

:::slides-and-book{minutes="3.5" subtitle="Model Ranking & Key Features" title="Test Accuracy Comparison & Most Important Blood Values in Random Forest"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/05-krankenhaus-case-study.png" alt="Two-panel bar chart on the hospital dataset: on the left, horizontal ranking of test accuracy across all ten model variants from Majority Baseline at 59.6% through unconstrained single tree (66.1%, red), Naive Bayes (68.7%), Logistic Regression (71.7%), k-NN with k=11 (73.6%), Single Tree depth 5 (73.9%), SVM (74.9%), HistGradientBoosting (75.2%), and Gradient Boosting (75.8%) up to Random Forest at 76.0%; on the right, Random Forest Feature Importance led by Platelets (21.6%), followed by Leukocytes (12.3%), Hematocrit (11.7%), Erythrocytes (10.2%), Age (9.8%) down to Sex (1.8%)" />
<span class="ml-caption">Figure 14: Left: test comparison of all ten model variants on 1,324 patients; right: relative decision contribution (<em>Feature Importance</em>) of the ten features in the Random Forest [@sadikin2020ehr; @breiman2001randomforest].</span>
</div>

> The most important features in the Random Forest are **platelets (thrombocytes, 21.6%)**, **white blood cells (leukocytes, 12.3%)**, and **hematocrit (11.7%)**, while **sex (1.8%)** plays almost no role in the admission decision.
<!-- notes -->
Read the right-hand bar chart concretely: platelets lead clearly at 21.6% (because both too few and too many platelets are critical), followed by immune response (leukocytes 12.3%) and the six closely related red blood cell metrics.
:::

In the second interactive lab, you can test directly on all **4,412 patient records** how the overfitting scissors gap opens up past depth 5 for a single tree (**Mode A**) and how Random Forest and Gradient Boosting climb steadily starting from a single tree ($B = 1$) as the number of trees grows (**Mode B**):

:::marimo{title="Lab 2: Tree Depth & Ensemble Effect on 4,412 Patients" source="/notebooks/en/marimo/05_tree_depth_and_ensembles.py" description="Mode A: Vary tree depth max_depth (1 to 20) for a single tree vs. Random Forest on krankenhaus.csv. Mode B: Compare Random Forest and Gradient Boosting from the single-tree baseline B = 1 up to B = 200."}
:::

Our Case Study thus closes with an important warning for responsible AI deployment: although Random Forest and Gradient Boosting beat the majority baseline by more than 16 percentage points, even the Random Forest at `rf.predict()` (default threshold 0.50) still misses **35.3% of patients requiring inpatient care** (189 out of 535 cases in the test set). Sending an acutely ill person home carries far greater medical harm than ordering a precautionary second check. Next week in [Lecture 06](/en/06-model-evaluation/), we will see how to separate these two error types cleanly in a **confusion matrix** and steer them deliberately via the **decision threshold $\tau$**.

:::slides-only{minutes="2.5" subtitle="Critical Assessment & Bridge to Lecture 06"}
### Why 76% Accuracy Alone Is Not Enough in a Clinic
<div class="ml-cols">
<div class="ml-card">
<strong>1. Missing Information in the Dataset</strong>
<ul>
<li>A routine blood count cannot show a bone fracture, shortness of breath, or an abnormal ECG.</li>
<li>Reaching &gt; 90% accuracy <em>and</em> recall simultaneously requires <strong>additional clinical features</strong> (vitals, reason for visit), not merely more complex algorithms.</li>
</ul>
</div>
<div class="ml-card">
<strong>2. Unequal Error Costs at Threshold 0.50</strong>
<ul>
<li>With <code>rf.predict()</code> (threshold 0.50), Random Forest catches 64.7% of inpatient cases, yet <strong>misses 35.3% (189 sick patients!)</strong>.</li>
<li>Sending an emergency home is far worse than an extra check → <strong>lower threshold to τ = 0.30 (82.6% Recall) in Lecture 06!</strong></li>
</ul>
</div>
</div>

> **Bridge to Lecture 06:** Our tree ensembles deliver strong probabilities (ROC-AUC = 0.815); next week you will learn how to turn them into safe decisions under real **error costs**!
<!-- notes -->
Direct bridge to Week 6: today was about how models learn the strongest possible probabilities from tabular data. Next week is about how to evaluate models reliably, prevent data leakage, and set the decision threshold according to real error costs!
:::

*To reproduce the complete hospital case study yourself, companion notebooks are available at [`05_hospital_classification.ipynb`](/notebooks/en/exercises/05_hospital_classification.ipynb) (exercise) and [`05_hospital_classification_solution.ipynb`](/notebooks/en/solutions/05_hospital_classification_solution.ipynb) (solution).*

---

## Summary

*Level 2: Practical Decision Compass*

:::slides-only{layout="section" minutes="0.5"}
# Summary & Outlook
## Decision Compass, TabPFN & Preview of Lecture 06
:::

### Practical Decision Compass: Which Classifier When?

For your own tabular classification projects, this tiered **Decision Compass** has proven reliable across science and industry:

| Your Project Situation | Recommended First Choice | Mandatory Prep & Key Pitfall |
|---|---|---|
| **0. Before any modeling (always!)** | `DummyClassifier(strategy="most_frequent")` on a stratified split (`stratify=y`) | Sets the majority-class minimum bar (e.g., 59.6%), which is stricter than a 50% coin flip. |
| **1. Fast benchmark & readable effect directions** | **Logistic Regression** (`LogisticRegression`) [@cox1958logistic] | `StandardScaler()` in a `Pipeline` is mandatory; misses two-sided risk thresholds without engineered features. |
| **2. Simple rulebook to print and discuss** | **Shallow Decision Tree** (`max_depth=3..5`) [@breiman1984cart] | No scaling needed; **never** run unconstrained (`max_depth=None`), or it immediately memorizes noise! |
| **3. Robust default on tabular data (little tuning)** | **Random Forest** (`n_estimators >= 200`) [@breiman2001randomforest] | No scaling needed, parallelizable; interpret Feature Importance cautiously on correlated columns. |
| **4. Highest accuracy on medium to large tables** | **Gradient Boosting** (`HistGradientBoosting`, `LightGBM`, `XGBoost`) [@chen2016xgboost; @ke2017lightgbm] | Combine a small learning rate (0.03–0.10), shallow trees (`max_depth=3..6`), and *early stopping*. |
| **5. Very small data / word-count text vs. smooth geometry** | **Naive Bayes** (text / small data) [@maron1961indexing; @hand2001naivebayes] or **SVM with RBF kernel** ($n < 30{,}000$) [@boser1992optimalmargin; @cortes1995svm] | Avoid Naive Bayes with strongly correlated numeric columns; SVM requires `StandardScaler` plus tuning of `C` and `gamma`. |

:::slides-only{minutes="3" subtitle="Summary · For Practice"}
### Decision Compass: Which Classifier for Your Table?

| Situation / Goal | First Choice | What to Watch Out For |
|---|---|---|
| **0. Mandatory start** | `DummyClassifier` (`stratify=y`) | Largest class as minimum bar (stricter than 50%!) |
| **1. Fast benchmark** | **Logistic Regression** [@cox1958logistic] | `StandardScaler` required; misses U-shaped thresholds |
| **2. Rules on paper** | **Shallow Tree** (`max_depth=3..5`) | Unconstrained causes immediate memorization (100% train) |
| **3. Robust all-rounder** | **Random Forest** (200+ trees) [@breiman2001randomforest] | No scaling; equal-weight voting reduces variance |
| **4. Highest accuracy** | **Gradient Boosting** (`HistGB` / `XGBoost`) | Small learning rate $\eta$ + shallow depth + *early stopping* |

> **Proven workflow on tabular data:** `DummyClassifier` $\rightarrow$ Logistic Regression (scaled) $\rightarrow$ Random Forest / `HistGradientBoosting`!
<!-- notes -->
This compact table gives students a clear roadmap for their own term projects: baseline first, then linear benchmark, then tree ensemble!
:::

---

## Outlook

*Beyond Lecture Level & Preview of Lecture 06*

Two current developments build directly on top of today's tree ensembles:
- **Tabular Foundation Models (`TabPFN`, Noah Hollmann, Frank Hutter et al., *Nature* 2025 [@hollmann2025tabpfn]):** Conventional neural networks start from scratch on every new small table and often lose ground to noise or irrelevant columns [@grinsztajn2022tabular]. A research team led by the University of Freiburg therefore took a different path: they pre-trained a **Transformer** (the architecture behind modern language models, [Lecture 10](/en/10-sequences-transformers-llms/)) once on **millions of synthetically generated tabular datasets** featuring diverse thresholds, outliers, and missing entries. When you pass a new table of up to 10,000 rows to this pre-trained model (`TabPFN v2`), it delivers predictions **in roughly one second without traditional retraining**, often outperforming heavily tuned `XGBoost` ensembles on small tables. On very large tables with hundreds of thousands of rows or under strict real-time latency constraints, however, `LightGBM` and `XGBoost` remain the leaders.
- **Automated model combination (*AutoML*, e.g., `AutoGluon` [@erickson2020autogluon] and `FLAML` [@wang2021flaml]):** Production systems today frequently combine a `LightGBM`, an `XGBoost`, a `RandomForest`, and a linear model automatically inside a higher-level meta-learner (*stacking*, introduced by **David H. Wolpert, 1992** [@wolpert1992stacked]).
- **Preview of [Lecture 06 (Model Evaluation, Generalization & Practical Pitfalls)](/en/06-model-evaluation/):** Next week we resolve the exact dilemma from our emergency room study. You will learn to separate error types cleanly in the **confusion matrix** (*Precision, Recall, Specificity, F1, ROC-AUC*) and set the **decision threshold $\tau$** deliberately according to real **error costs**. You will also safeguard models against **data leakage** using **k-Fold Cross-Validation** and calculate with **Bayes' Theorem** (*base-rate fallacy*) why even a test with "99% accuracy" can produce mostly false alarms for rare events.

:::slides-only{minutes="3" subtitle="Research & Preview of Lecture 06"}
### Outlook: Tabular Foundation Models (`TabPFN`) & Lecture 06
<div class="ml-cols">
<div class="ml-card">
<strong>Current Research: TabPFN (<em>Nature</em>, 2025) [@hollmann2025tabpfn]</strong>
<ul>
<li>Transformer pre-trained once on <strong>millions of synthetic tables</strong> (University of Freiburg / Prior Labs).</li>
<li>Delivers predictions on small tables (≤ 10,000 rows) <strong>in ~1 second</strong>, often outperforming tuned <code>XGBoost</code>.</li>
<li>Above 100,000 rows, <strong>LightGBM &amp; XGBoost</strong> remain the standard (often combined via <code>AutoGluon</code> / <code>FLAML</code> [@erickson2020autogluon; @wang2021flaml]).</li>
</ul>
</div>
<div class="ml-card">
<strong>Next Week in Lecture 06</strong>
<ul>
<li><strong>Why 99% accuracy can mislead:</strong> Confusion matrix, <strong>Precision vs. Recall</strong>, F1 &amp; ROC-AUC.</li>
<li><strong>Threshold &amp; error costs:</strong> How do we systematically cut the 35.3% missed hospital cases?</li>
<li><strong>k-Fold Cross-Validation, Data Leakage</strong> &amp; <strong>Bayes' Theorem</strong>!</li>
</ul>
</div>
</div>

> **Takeaway for Lecture 05:** On tabular data, **Logistic Regression** (as a fast benchmark) plus **Random Forest** and **Gradient Boosting** form your strongest modeling foundation; in **Lecture 06**, you will learn to evaluate these models without pitfalls!
<!-- notes -->
A clean full-circle closing: from Fix/Hodges (1951), Cox (1958), and Boser/Guyon/Vapnik (1992) through Breiman (1984/2001) and XGBoost/LightGBM all the way to the Freiburg Nature paper TabPFN (2025). Next week we wrap up Part II with evaluation!
:::

---

## Self-Test and Exercises

*Levels 1 to 3: Understanding, Application & Deep-Dive Challenge*

**Level 1: Conceptual Questions (answerable without code)**

1. A teammate trains a model on a credit card fraud dataset (where 99.2% of all payments are legitimate) and celebrates **99.0% test accuracy**. Why should you push back immediately, and which comparison number do you check first?
2. Why do `LogisticRegression` and `SVC(kernel="rbf")` strictly require a `StandardScaler()` before training, whereas a `DecisionTreeClassifier` or `RandomForestClassifier` makes the exact same decisions whether a column is *monthly salary in euros* or *monthly salary in thousands of euros*?
3. Explain the difference between **Random Forest (Bagging)** and **Gradient Boosting**: why does a Random Forest typically use *deep* individual trees in an equally weighted vote, whereas Gradient Boosting uses *shallow* trees (`max_depth=3..5`) with a small learning rate $\eta$?

**Level 2: Application and Interpretation Tasks**

4. In the hospital comparison, an unconstrained decision tree achieved 100.0% training accuracy and 66.1% test accuracy; a Random Forest of 200 equally deep trees also had 100.0% training accuracy, yet reached **76.0%** on the test set. Why does the Random Forest not collapse on unseen cases the way a single tree does, and what role does random column selection $m \approx \sqrt{p}$ per node play?
5. Open **Lab 1** (`notebooks/en/marimo/05_classification_decision_boundaries.py`), switch to **"2. Hospital 2D (Platelets / Leukocytes)"**, and compare **Logistic Regression**, **Decision Tree (depth 12)**, and **Random Forest** (B = 1 vs. B = 35). Why can the straight line of Logistic Regression not cleanly separate inpatient cases at very low platelets *and* strongly elevated values at the same time?

**Level 3: Deep-Dive Challenge (Transfer to Mammography Data)**

6. Open [`05_hospital_classification.ipynb`](/notebooks/en/exercises/05_hospital_classification.ipynb) (or additionally load the classic *UCI Mammographic Masses* breast cancer screening dataset by **Matthias Elter et al., 2007** [@elter2007mammographic] with features BI-RADS, age, shape, margin, and density). Compare `HistGradientBoostingClassifier` directly on data **with missing values (`NaN`)** against a `Pipeline` of `SimpleImputer(strategy="median")`, `StandardScaler()`, and `LogisticRegression()`. Which method achieves the higher ROC-AUC, and which features are most important?

:::vertiefung{title="Solution Hints for the Self-Test (all 6 exercises)"}
- **On 1:** A simple `DummyClassifier(strategy="most_frequent")` that labels every payment as legitimate (0) without checking anything already achieves **99.2% accuracy**, yet catches 0% of fraud cases! At 99.0%, the teammate's model actually sits *below* this majority-class baseline.
- **On 2:** Regularized linear models and RBF kernel distances depend directly on the numerical scale of each axis (a €1,000 difference drowns out a 1-year age difference). A decision tree, by contrast, checks only the ordering within one column at a time: the group *salary > €3,500* contains the exact same people as *salary_in_k > 3.5* (Gini impurity and tree structure remain identical).
- **On 3:** In a **Random Forest**, trees are averaged in parallel with equal weight: averaging independent trees reduces random fluctuations (**variance**), yet cannot fix an overly coarse base shape, so each individual tree is allowed to grow deep. In **Gradient Boosting**, trees are **added sequentially** to chip away at residual errors step by step; if the trees were deep and $\eta$ were large, the very first tree would already memorize training noise.
- **On 4:** In a single tree, one random outlier branch dictates the prediction. In a Random Forest, each tree receives different bootstrap rows *and* only $\sqrt{p} \approx 3$ random columns per node: as a result, the random errors of the 200 trees occur in different places and largely cancel out in the vote, while the genuine clinical signal stays stable.
- **On 5:** Both very low platelets (left) and high leukocytes/platelets (top/right) indicate inpatient admission, while normal cases lie in between. A straight line cuts the plane only once; the deep single tree (depth 12) or a single randomized tree (B = 1) shatters into many tiny noise rectangles (**overfitting**), whereas the Random Forest with B = 35 trees smoothly outlines the risk region.
- **On 6:** `HistGradientBoostingClassifier` automatically learns at each node which branch missing values (`NaN`) should follow, and on mixed medical tables with missing entries it typically outperforms median-imputed Logistic Regression in ROC-AUC by 3 to 5 percentage points (on our 10%-NaN hospital data, 0.795 vs. 0.760).
:::

---

## References and Further Reading

*Levels 2/3: Primary Sources, Textbooks & Interactive Resources*

### References

<!-- bibliography -->

### Annotated Reading Recommendations & Further Links

#### Annotated Reading Recommendations

- **G. James, D. Witten, T. Hastie, R. Tibshirani & J. Taylor (2023), *An Introduction to Statistical Learning with Applications in Python (ISLP)*, Chapter 4 (*Classification*) & Chapter 8 (*Tree-Based Methods*) [@james2023islp]:** Freely available as a PDF at [statlearning.com](https://www.statlearning.com/); explains Logistic Regression, Naive Bayes, Decision Trees, Bagging, Random Forests, and Boosting clearly with runnable Python code.
- **L. Breiman (2001), *Random Forests* [@breiman2001randomforest] & T. Chen, C. Guestrin (2016), *XGBoost: A Scalable Tree Boosting System* [@chen2016xgboost]:** Two of the most influential original papers in machine learning; Breiman's article is very accessible and shows clearly how variance and tree independence interact.
- **L. Grinsztajn, E. Oyallon & G. Varoquaux (2022), *Why do tree-based models still outperform deep learning on tabular data?* [@grinsztajn2022tabular]:** Recommended reading for anyone wanting the original paper behind the three structural reasons tree ensembles excel on tabular data (freely available on arXiv).
- **N. Hollmann, S. Müller, L. Purucker, F. Hutter et al. (2025), *Accurate predictions on small data with a tabular foundation model (TabPFN)* [@hollmann2025tabpfn]:** Shows clearly how pre-trained Transformer models are now becoming practical for smaller tabular datasets as well.

#### Further Verified Links

- **R2D3: A Visual Introduction to Machine Learning (interactive scroll-through of Decision Trees):** [https://r2d3.us/visual-intro-to-machine-learning-part-1/](https://r2d3.us/visual-intro-to-machine-learning-part-1/)
- **MLU-Explain (Amazon Machine Learning University): Interactive articles on Logistic Regression, Decision Trees & Random Forest:** [https://mlu-explain.github.io/](https://mlu-explain.github.io/)
- **Official `scikit-learn` documentation on Ensembles & `HistGradientBoostingClassifier`:** [https://scikit-learn.org/stable/modules/ensemble.html](https://scikit-learn.org/stable/modules/ensemble.html)
- **Original Case Study dataset (*EHR Dataset for Patient Treatment Classification*, CC BY 4.0):** [https://doi.org/10.17632/7kv3rctx7m.1](https://doi.org/10.17632/7kv3rctx7m.1)
