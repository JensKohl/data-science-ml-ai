---
id: "04"
order: 4
act: 2
title: "Supervised Learning I: Regression"
subtitle: "Loss Functions, Gradient Descent & Regularization"
leitfrage: "How does a model learn on its own from examples and its own errors to make accurate predictions without memorizing the data?"
duration: "90 min"
hasSlides: true
status: "ready"
---

## Overview and Relevance

*Level 1: Getting Started*

In the first three weeks of this course, we did not yet have a single target outcome known in advance from which a machine could learn a prediction formula: in [Lecture 02](/en/02-data-science-fundamentals/), *humans* explored datasets with summary statistics and charts; in [Lecture 03](/en/03-unsupervised-learning/), for the first time, the *algorithm* grouped unlabeled features $X$ on its own by distances, densities, and neighborhoods. With **Part II (Classical Machine Learning)**, we take the step today that powers most business, medical, and engineering AI applications in everyday life: for every historical data point $x_i$, we now also know the actual answer $y_i$ (the *label* or *target variable*).

This marks the start of **Supervised Learning**, beginning with its oldest and most foundational discipline: **Regression**, the prediction of **continuous numerical values** ($y \in \mathbb{R}$). Whenever an everyday application estimates a concrete number rather than a category, a regression model is working behind the scenes:
- **Housing and real estate valuation:** When property portals, banks, or municipalities compute an expected purchase price or rent in euros or dollars from living area, year built, geographic coordinates, and neighborhood income, they are solving a regression problem [@pace1997california].
- **Delivery time and arrival forecasts (ETA):** When navigation or delivery apps display *"Arriving in 17 minutes,"* a regression model trained on millions of past trips estimates the remaining travel time in seconds from route distance, time of day, weather, and current traffic density.
- **Power grid and demand planning:** Utilities forecast electricity consumption as well as solar and wind generation over the next 24 hours in megawatts so power plants and storage systems can be regulated in time; bakeries and retail chains estimate daily sales of perishable goods to avoid overproduction.
- **Medicine and psychology:** From individually tailored medication dosages in milligrams to predicting clinical stress or test scores on continuous scales, regression models form the backbone of quantitative research [@james2023islp].

Why should you master the mechanics of this chapter even if you later work with deep neural networks or large language models? Because the three building blocks we introduce today on a simple, transparent model, namely the **prediction function**, the **loss function**, and **Gradient Descent**, drive the training of modern deep learning systems in nearly identical form. Once you understand on a simple straight line how a model measures its own errors, how the **learning rate $\eta$** guides the descent to the error minimum, and how **regularization** reins in the memorization of random noise, you understand the core mechanism behind almost every learning machine.

:::slides-only{minutes="3" subtitle="Motivation & Everyday Relevance"}
### Welcome to Part II: Where Regression Models Predict Numbers Every Day
- **Bridge from Lectures 01 to 03:** Previously we worked with features $X$ without a target value $y$; now the algorithm learns from pairs **$(X, y)$ with a known target $y$** (*Supervised Learning*).
- **Regression means predicting a continuous number ($y \in \mathbb{R}$):**
  - **Real estate & rents:** Expected market price from floor area, age, income, and location [@pace1997california].
  - **Navigation & logistics:** Estimated Time of Arrival (ETA) down to the minute.
  - **Energy & retail:** Power load in megawatts for tomorrow; daily sales volume of fresh food.
  - **Medicine & psychology:** Individualized drug dosage or continuous test scores [@james2023islp].

> Rather than programming rules by hand, a regression model learns a formula on its own from historical examples $(X, y)$ to estimate a concrete numerical value for new cases.
<!-- notes -->
Deliberately mark the transition into Part II: in Lecture 03, K-Means formed groups, yet did not know whether a group meant "expensive" or "affordable." Starting today, we give the algorithm historical examples together with the true answer y (such as actual sale prices) and ask for a prediction formula for new, unseen cases.
:::

### Supervised vs. Unsupervised Learning Side by Side

Figure 1 summarizes the fundamental difference between unsupervised learning from last week and supervised learning (adapted from Gröner & Heinecke [@groener2019kollege]): supervised learning delivers precise, directly verifiable predictions and clear error metrics, yet requires reliable target values (*labeling*) that are often expensive to collect. Moreover, a supervised model can only generalize relationships within the value and feature space actually covered by the training data.

:::slides-and-book{minutes="3" subtitle="Framing Part II" title="Supervised vs. Unsupervised Learning Side by Side"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/diagrams/en/04-supervised-vs-unsupervised.drawio.svg" alt="Side-by-side table comparing supervised and unsupervised learning across input, suitability, workflow, output, main applications, and pros and cons" />
<span><strong>Figure 1:</strong> Comparison of supervised and unsupervised learning, own illustration adapted from S. Gröner &amp; S. Heinecke [@groener2019kollege].</span>
</div>
<div class="ml-card">
<strong>Benefits &amp; Costs of Supervised Learning</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Clear evaluation &amp; targeted forecasting:</strong> Every prediction ŷ is compared directly against the true target y, for concrete numbers (Regression, Lecture 04) or classes (Classification, Lecture 05).</li>
<li class="ml-pm-minus"><strong>Labeling cost &amp; blind spot outside training range:</strong> Reliable targets y cost time, money, or real-world measurements; patterns absent from the training data are hard to extrapolate cleanly.</li>
</ul>
</div>
</div>

> In unsupervised learning, the algorithm searches for structure without a right-or-wrong yardstick; in supervised learning, the measured error between $\hat{y}$ and $y$ drives every learning step.
<!-- notes -->
Walk through the comparison table at the top in detail, then sharpen the practical takeaway below: as soon as a true target y exists, we can compute errors directly in euros, minutes, or points and automatically minimize that exact error number.
:::

After completing this fourth chapter, you will be able to:
1. Distinguish **regression problems** cleanly from classification tasks, set up the **end-to-end workflow** with a strict **train/test split** and a **mean baseline**, and tell model parameters apart from hyperparameters.
2. Explain the historical and mathematical idea of **Least Squares** (Gauss 1795/1809, Legendre 1805) and choose intentionally among **MAE**, **MSE**, **RMSE**, and **$R^2$** based on outlier behavior.
3. Trace **Gradient Descent** both intuitively and formally, diagnose the impact of too-small, well-chosen, and too-large **learning rates $\eta$**, and justify the role of **feature scaling**.
4. Compare different regression model families (**Linear Regression**, **Polynomial Regression**, **k-NN Regressor**, **Decision Tree**) on the noisy sine curve and expose why a perfect **Train $R^2 = 1.00$** can be a dangerous illusion.
5. Rein in **overfitting** with **Ridge ($L_2$)** and **Lasso ($L_1$) regularization**, and build and critically interpret a multi-stage valuation model on the real **California Housing dataset**.

---

## Quick Introduction

*Level 1: Getting Started*

:::slides-only{layout="section" minutes="0.5"}
# Quick Introduction
## Regression, Workflow & the Model Learning Cycle
:::

### Predicting Numbers Instead of Separating Classes (and When Regression Fails)

Within supervised learning, the **data type of the target variable $y$** alone determines which of the two main tasks you are facing [@james2023islp]:
- **Regression (focus of this lecture):** The target $y$ is a **continuous numerical value**, such as monthly net rent in euros (€1,180), property value in dollars (\$245,000), temperature in degrees Celsius (18.4 °C), or delivery duration in minutes. Arbitrarily fine intermediate values between any two points make sense, and a prediction error of €10 is objectively better than an error of €500.
- **Classification (focus of [Lecture 05](/en/05-supervised-learning-classification/)):** The target $y$ is a **discrete category or class**, such as *Spam / Not Spam*, *Loan Repaid Yes / No*, or *Handwritten Digit 0 to 9*. There is no natural "almost right halfway between cat and dog," only class memberships and probabilities; next week we start there with **Logistic Regression** as the simplest linear classifier.

At least as important as the formal definition is an early reality check: **not every sequence of numbers can be predicted meaningfully with regression.** A classic example is trying to forecast tomorrow's stock price solely from past days' closing prices via regression. On historical training charts, such a curve often looks deceptively accurate because the model simply learns to carry today's price forward as its estimate for tomorrow. On genuine future price movements, however, the forecast breaks down regularly: in largely efficient financial markets, known information is already reflected in the current price, so short-term price changes follow an almost unpredictable *random walk*. A regression model can generalize only where a **stable, persistent relationship** connects the features $X$ to the target $y$ and the signal outweighs random noise [@domingos2012].

:::slides-only{minutes="3" subtitle="Distinction & Reality Check"}
### Regression vs. Classification (and Where Regression Fails)
<div class="ml-cols">
<div class="ml-card">
<strong>Regression (today, Lecture 04): Number y ∈ ℝ</strong>
<ul>
<li>Target variable is <strong>continuously measurable</strong> (euros, minutes, megawatts, milligrams).</li>
<li>Distance counts directly: €20 off is far better than €400 off.</li>
<li>Models fit a <strong>smooth or stepped function</strong> f(X) ≈ y through feature space.</li>
</ul>
</div>
<div class="ml-card">
<strong>Classification (Lecture 05): Class y ∈ {0, 1, …}</strong>
<ul>
<li>Target variable is a <strong>discrete label</strong> (<em>Sick / Healthy</em>, <em>Buy / No Buy</em>).</li>
<li>Models place a <strong>decision boundary</strong> between categories (starting in Lecture 05: <em>Logistic Regression</em>).</li>
<li><strong>Random-walk warning:</strong> Where true signal is missing (e.g., raw daily stock prices), even the best regression only learns spurious patterns!</li>
</ul>
</div>
</div>

> **Core Principle:** Before building any model, verify the data type of $y$ and ask whether the features $X$ genuinely share a domain-grounded, stable relationship with $y$ [@james2023islp].
<!-- notes -->
The stock-price warning from the original slides always resonates with students: many want to predict Bitcoin or stock prices from charts for their term project. Make it clear right away: without real causal or structural signal in X, no algorithm can guess the future.
:::

### The Supervised ML Workflow: Train/Test Split and the Mandatory Baseline

In practice, supervised learning never consists solely of calling `model.fit(X, y)`. As Figure 2 illustrates, training with open weights is only **Phase 3**, sitting between data work and EDA (**Phase 1**, [Lecture 02](/en/02-data-science-fundamentals/)), clean preprocessing and splitting (**Phase 2**), one-time testing with a frozen model on the held-out test vault (**Phase 4**, covered in depth in [Lecture 06](/en/06-model-evaluation/)), and live production operations and monitoring (**Phase 5**: classical MLOps in [Lecture 06](/en/06-model-evaluation/), production agent stacks in [Lecture 12](/en/12-agentic-ai/)).

To prevent our model from fooling us during evaluation, two ironclad ground rules apply from today through the rest of the course:
1. **Strict separation into training and test data (`train_test_split`):** Picture preparing for the written driving exam. If the examiner hands you the exact same 30 practice sheets on test day that you memorized word for word with the answer key the night before, you score zero penalty points, yet in real traffic you still fail at the first unfamiliar intersection. That is why, before **any** training, we lock away a slice of the data (typically **20%**) in a vault as an untouched **test set**. The model (including every scaler!) may learn exclusively from the **80% training data**; it proves its true capability only on the unseen test data [@james2023islp].
2. **Always beat a trivial baseline first:** Before celebrating complex methods, compute the simplest conceivable estimate using no features $X$ at all: for every new item, blindly predict the **mean $\bar{y}_{\text{Train}}$ of the training targets** (for instance, the average apartment price across all training listings). Any machine learning model that does not predict noticeably more accurately on the test data than this simple average has no practical value.

:::slides-and-book{minutes="3" subtitle="Workflow & Ground Rules" title="5-Phase Workflow, Train/Test Split & Mean Baseline"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/diagrams/en/04-ml-lebenszyklus-5-phasen.drawio.svg" alt="Five-phase supervised machine learning workflow: 1. Data and EDA (Lecture 02); 2. Preprocessing and split into training, validation, and held-out test data with pipeline; 3. Training and tuning with open weights (core of Lectures 04 and 05); 4. Evaluation and verdict with frozen weights on X_test (core of Lecture 06); 5. Live operations with API inference, monitoring, and retraining" />
<span><strong>Figure 2:</strong> Unified 5-phase workflow (Part II): Data &amp; EDA (Lecture 02) → Split → Training (Lectures 04–05) → Frozen evaluation &amp; MLOps (Lecture 06) → Operations (Lecture 12), own illustration adapted from CRISP-DM (Chapman et al. [@chapman2000crispdm]) and Amershi et al. [@amershi2019se4ml].</span>
</div>
<div class="ml-card">
<strong>Two Ironclad Rules: Train/Test Split &amp; Mean Baseline</strong>
<ul>
<li><strong>Rule 1: Train/Test Split (driving-exam principle):</strong> Scalers and weights learn only on the <strong>80% training data</strong>; the <strong>20% test data</strong> remain sealed until final evaluation and measure genuine <em>generalization</em>.</li>
<li><strong>Rule 2: Mean baseline ȳ<sub>Train</sub>:</strong> Simplest benchmark without features (always guess the training average ŷ = ȳ). Only a model that clearly beats this baseline on the <strong>test set</strong> has learned anything!</li>
</ul>
</div>
</div>

> **Practical Rule:** Testing on the same data you trained on does not measure comprehension; it measures photographic memory.
<!-- notes -->
The driving-exam analogy lands immediately: nobody would pass a student driver just for recognizing memorized practice sheets. Likewise, an ML model must never be graded on training data. And the mean baseline stops us from celebrating an RMSE that a pocket-calculator average could have matched.
:::

In Python with `scikit-learn`, this clean scaffolding including the baseline takes just a few lines:

```python
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
model = LinearRegression().fit(X_train, y_train)
```

Notice the order: `train_test_split` comes **before** every `.fit(...)`. The parameter `random_state=42` fixes the starting seed of the pseudorandom number generator so the 80/20 split comes out identically every time you run the code and is therefore **reproducible** (the number 42 itself is technically arbitrary, a lighthearted computer science convention referencing *The Hitchhiker's Guide to the Galaxy*). `DummyRegressor(strategy="mean")` merely stores the average of `y_train` and serves as a sober yardstick against which `LinearRegression` and all later methods must prove themselves on `X_test, y_test`.

Three key concepts hinge on this separation between practice and exam data; they will stay with us through every remaining lecture and are contrasted in Figure 3 [@domingos2012; @james2023islp]:
- **Underfitting:** Like a test taker who barely studied, the model is **too simple** to capture the real underlying relationship; it performs poorly on the training data and equally poorly on the test data (barely better than the mean baseline).
- **Overfitting:** Like a test taker who memorizes old practice sheets down to the typos, an overly complex model bends to random quirks in the training data; it shines with near-zero error on the training set, yet collapses on new test data.
- **Generalization:** The true goal of every machine learning model. It captures the underlying pattern accurately enough to beat the mean baseline decisively and deliver reliable predictions on **unseen test data** (we return to this tension in depth under regularization below as well as in [Lecture 05](/en/05-supervised-learning-classification/) and [Lecture 06](/en/06-model-evaluation/)).

:::slides-and-book{minutes="3" subtitle="The Core Dilemma" title="Underfitting, Optimal Fit & Overfitting"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/figures/en/04-underfit-optimal-overfit.png" alt="Three-panel chart with dashed horizontal mean baseline (R2 = 0.00), blue training points, and hollow white test points: 1. Underfit with an overly simple straight line (Train R2 0.43, Test R2 0.54); 2. Optimal with a smooth curve (Train R2 0.92, Test R2 0.89); 3. Overfit with 11 degrees of freedom hitting every training point exactly (Train R2 1.00) while swinging wildly on test points and boundaries (Test R2 0.76)" />
<span><strong>Figure 3:</strong> Underfit, optimal generalization, and overfit compared against the mean baseline ȳ (Own illustration adapted from ISLP [@james2023islp]).</span>
</div>
<div class="ml-card">
<strong>Diagnosis via Baseline, Train &amp; Test</strong>
<ul>
<li><strong>Underfit (too simple):</strong> Barely captures reality; both training and test scores stay near the baseline ȳ.</li>
<li><strong>Optimal (generalization):</strong> Both training and test scores sit well above ȳ and at roughly the same level.</li>
<li><strong>Overfit (too many unconstrained degrees of freedom):</strong> Hits training points almost perfectly (Train R² = 1.00) yet drops on test data. Remedies: more data or <strong>regularization</strong>!</li>
</ul>
</div>
</div>

> **Rule of Thumb:** A model generalizes cleanly only when training **and** test performance are both well above the mean baseline and roughly equal (a small gap between train and test).
<!-- notes -->
In the three-panel figure above, point first to the dashed horizontal line: that is our mean baseline ȳ (R² = 0.00). On the left, the straight line is too simple for the arc (underfit). On the right, the polynomial has 11 free weights for 12 blue training points: it hits every blue point 100% (Train R² = 1.00!), yet misses the white test points in between and shoots steeply off at the edges.
:::

### The Simplest Model and Its Learning Cycle: Prediction, Residual, Correction

Let us start with a single input feature $x$, such as an apartment's floor area in square meters, and search for a formula predicting monthly net rent $y$ in euros. **Simple Linear Regression** assumes that the relationship can be approximated by a straight line [@james2023islp]:

$$\hat{y}_i = w \cdot x_i + b$$

Every symbol in this compact equation carries a fixed meaning that will stay with us throughout the course:
- **$x_i$ (input feature):** The measured value of the $i$-th apartment, for example $60\,\text{m}^2$.
- **$\hat{y}_i$ (pronounced "y-hat," model prediction):** What our line estimates for this apartment, as distinct from the actually observed rent $y_i$.
- **$w$ (weight / slope):** By how many euros does estimated rent rise per additional square meter? Geometrically, $w$ rotates the tilt of the line. (Classical statistics often writes $\beta_1$; machine learning and deep learning almost universally write $w$.)
- **$b$ (intercept / bias):** The baseline value of the line at $x = 0$ (statistically $\beta_0$), intuitively a base rent independent of floor area in our housing example; geometrically, $b$ shifts the entire line vertically up or down without changing its slope.
- **$e_i = y_i - \hat{y}_i$ (residual / prediction error):** The deviation between the actually observed value $y_i$ and our model prediction $\hat{y}_i$. If an apartment lies €120 above the line, its residual is +€120.

> **Note: Why does even the simplest model strictly need both parameters $w$ and $b$?**
> - **Without an intercept $b$** ($\hat{y} = w \cdot x$), every line would be forced rigidly through the origin $(0, 0)$. Whenever a real-world phenomenon has a fixed base offset or shifted scale (such as €250 base rent or human body temperature around 37 °C), a forced origin line tilts crookedly across the data cloud.
> - **Without a weight $w$** ($\hat{y} = b$), the model collapses into a flat horizontal line at the height of the mean baseline $\bar{y}$ and ignores the input feature $x$ completely. Only the interplay of **vertical shift ($b$)** and **slope ($w$)** lets the line match the level and trend of the data independently.

Draw a sharp distinction here between two terms that are frequently confused in exams and workplace discussions:
- **Model parameters (here $w$ and $b$):** Internal tuning knobs of the model that the algorithm learns **automatically from the data** during `.fit(X_train, y_train)`. A small rent model has two parameters; a large language model has billions of such weights $w$.
- **Hyperparameters (e.g., learning rate $\eta$, polynomial degree $d$, neighbor count $k$, or penalty factor $\alpha$):** Higher-level design and training choices that **you as a human set before training** and tune using validation data.

:::slides-only{minutes="3" subtitle="Core Concepts"}
### Anatomy of a Regression Model: Equation, Residual & Parameters
<div class="ml-cols">
<div class="ml-card">
<strong>The linear model equation: ŷ = w · x + b</strong>
<ul>
<li><strong>x:</strong> Input feature (e.g., floor area in m²).</li>
<li><strong>ŷ ("y-hat"):</strong> Target value estimated by the model.</li>
<li><strong>w (weight / slope):</strong> Strength and direction of x's effect; rotates the line (e.g., +€13.50/m²).</li>
<li><strong>b (bias / intercept):</strong> Starting level without x; shifts the line up or down.</li>
<li><strong>Residual e<sub>i</sub> = y<sub>i</sub> − ŷ<sub>i</sub>:</strong> Difference between actual value y<sub>i</sub> and prediction ŷ<sub>i</sub>.</li>
</ul>
</div>
<div class="ml-card">
<strong>Model Parameters vs. Hyperparameters</strong>
<ul>
<li><strong>Model parameters (w, b):</strong> Learned <em>automatically from the data during training</em> by the algorithm.</li>
<li><strong>Hyperparameters (η, degree d, neighbors k, α):</strong> Set by the <em>human before training</em> as external configuration!</li>
</ul>
</div>
</div>

> **Key Takeaway:** Here, learning means adjusting parameters $w$ and $b$ step by step so that the gaps between predictions and actual values become as small as possible.
<!-- notes -->
Anchor the parameter vs. hyperparameter distinction firmly: the computer searches for w and b itself; how deep a tree may grow (max_depth) or how large the learning steps η are is something we engineers dial in from the outside.
:::

How does the computer move step by step from completely wrong initial values of $w$ and $b$ to the best line? Figure 4 illustrates the **universal learning cycle of supervised learning**: after setting aside the test data once at the start (Step 0), training runs a feedback loop consisting of **computing predictions** (Step 1), **aggregating the total deviation between predictions $\hat{y}_i$ and true targets $y_i$ into a single loss number $\mathcal{L}$** (Step 2), and **adjusting the weights opposite to the error direction** (Step 3). This pass through Steps 1 to 3 does not run just once; it repeats over many passes (**epochs**) until the loss can scarcely fall any further. Only at the very end is the finished formula tested once on the unseen test data (Step 4).

:::slides-and-book{minutes="3" subtitle="The Learning Engine" title="How Does a Model Actually Learn? The 4-Step Learning Cycle"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/04-supervised-lernzyklus.drawio.svg" alt="Workflow diagram of the supervised learning cycle: on the left, Step 0 with labeled data (X, y), 80/20 train/test split, and mean baseline; in the center, the training loop of 1. Compute prediction y-hat, 2. Measure error via loss function L, and 3. Adjust weights via Gradient Descent; on the right, Step 4 with the one-time generalization check on unseen test data" />
<span class="ml-caption">Figure 4: The closed feedback loop of supervised learning across multiple training passes (epochs, center) and the strictly separated final exam on the test data (right).</span>
</div>

> **Core Message:** Every supervised training loop repeats three questions: *What does my model currently predict? How far off is it overall from the true targets $y$? And which way must I turn the weights so that this deviation shrinks?*
<!-- notes -->
Trace the center loop with your finger: 1. Guess with current w and b → 2. Compute error (loss) → 3. Find the direction of lower error (gradient) and nudge w, b accordingly. The exact same loop trains PyTorch neural networks in Lecture 07 and Transformers in Lecture 10!
:::

---

## In Detail

*Level 2: Application & Methodology (with optional Level 3 Deep Dives)*

:::slides-only{layout="section" minutes="0.5"}
# Loss Functions & Evaluation Metrics
## How a Model Measures Its Own Errors
:::

### From Gauss and Legendre to Modern Loss Functions: MAE, MSE, and RMSE

If our line lies €80 too low on some of ten apartments (residual +€80) and €80 too high on others (residual −€80), we cannot simply sum the raw residuals $e_i = y_i - \hat{y}_i$: positive and negative errors would cancel out to zero, making even a completely useless flat horizontal line appear mathematically "error-free." We must turn every residual positive before averaging.

Astronomers faced this exact problem at the end of the 18th century when computing the orbits of comets and newly discovered celestial bodies from noisy telescope measurements. The first printed publication of the **Method of Least Squares** came from French mathematician **Adrien-Marie Legendre** in 1805 (*"Sur la Méthode des moindres quarrés"*) [@legendre1805]. Independently, an eighteen-year-old **Carl Friedrich Gauss** had already developed and applied the same principle in Göttingen in 1795, gaining fame through his accurate rediscovery of the dwarf planet *Ceres* in 1801; Gauss published his full probabilistic justification in 1809 in *Theoria motus corporum coelestium* [@gauss1809]. Gauss and Legendre squared every individual error $e_i^2$ because a sum of squares is smoothly differentiable everywhere and possesses a unique minimum.

In modern machine learning practice, you will encounter three closely related error measures across $n$ observations:

1. **Mean Absolute Error (MAE):**
   $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} \lvert y_i - \hat{y}_i \rvert$$
   MAE takes the absolute magnitude of each error and averages it directly in the original unit of the target variable (for example, euros). An error of €200 weighs exactly twice as much as an error of €100. This makes MAE **immediately interpretable** and **robust against individual extreme outliers**.
2. **Mean Squared Error (MSE):**
   $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
   The classical Gauss-Legendre loss function [@legendre1805; @gauss1809] squares each individual error before summing and averaging, making it the **default loss function during model training**. Its smooth parabolic shape with a continuous derivative everywhere gives automated learning two major advantages. First, a parabola has exactly **one** unique valley with no distracting secondary dips. Second, unlike the absolute value $\lvert e \rvert$, it has no sharp kink at zero and instead flattens out smoothly toward the minimum; the optimizer knows the exact downhill direction everywhere and slows down gently as it approaches the target. At the same time, squaring penalizes large deviations disproportionately: an error of €1,000 counts not ten times, but **one hundred times** as heavily as an error of €100 ($1{,}000^2 = 1{,}000{,}000$ versus $100^2 = 10{,}000$).
3. **Root Mean Squared Error (RMSE):**
   $$\text{RMSE} = \sqrt{\text{MSE}} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$
   Taking the square root of MSE at the end brings the total error back onto the same scale as the target $y$ (such as euros, minutes, or dollars) while preserving the steep penalty on large individual errors. That is why RMSE, alongside MAE, is the most commonly reported evaluation metric in reports and benchmarks.

:::slides-only{minutes="3" subtitle="Measuring Error"}
### From Gauss (1795/1809) & Legendre (1805) to MAE, MSE & RMSE
- **Historical origin:** Method of Least Squares, first published in **1805** by **A.-M. Legendre** [@legendre1805]; already used in **1795** by **C. F. Gauss** and given a probabilistic foundation in **1809** [@gauss1809].
- **How the three standard error metrics aggregate errors across $n$ points:**
  - **MAE** $= \frac{1}{n}\sum \lvert y_i - \hat{y}_i \rvert$: Averages the raw absolute magnitudes of all deviations $\rightarrow$ linear weighting, **robust to outliers**.
  - **MSE** $= \frac{1}{n}\sum (y_i - \hat{y}_i)^2$: Squares every individual error before summing $\rightarrow$ **smooth curve without a kink** (unambiguous slope everywhere for optimization!), penalizes large errors quadratically.
  - **RMSE** $= \sqrt{\text{MSE}}$: Takes the square root of MSE $\rightarrow$ readable directly on the original scale of $y$, remains sensitive to large outliers.

> **Rule of Thumb:** When a single large miss would be commercially catastrophic (e.g., structural engineering, power grids), use **MSE/RMSE**; when noisy outliers sit in the data (e.g., a luxury penthouse in a rent index), **MAE** protects your model!
<!-- notes -->
Briefly mention the history of Gauss and Legendre: Gauss already computed with the method at age 18 (1795) but only published in 1809, four years after Legendre (1805), sparking one of the most famous priority disputes in the history of science. Practically speaking: MSE for smooth optimization, RMSE and MAE for interpretation in euros!
:::

Figure 5 illustrates what this quadratic weighting does on real data using ten regular rental apartments: on the left, the least-squares line minimizes the total area of the yellow error squares $(y_i - \hat{y}_i)^2$. On the right, a single extreme data point enters the dataset: a luxury penthouse of $98\,\text{m}^2$ renting for €3,450 per month. Because a single gap of €1,900 enters the squared error sum as $1{,}900^2 = 3.61\,\text{million}$, the dashed MSE line tilts steeply upward to appease that one point, worsening predictions for all regular apartments in the process. A line optimized for **MAE** (green), by contrast, stays firmly anchored inside the regular rental market. This connects directly back to [Lecture 02](/en/02-data-science-fundamentals/): exploratory data analysis reveals first whether an extreme point is a typo or a genuine special case; you then choose the appropriate loss function deliberately.

:::slides-and-book{minutes="3" subtitle="Outlier Sensitivity" title="Least Squares vs. Outliers: MSE Against MAE"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/04-mse-vs-mae-ausreisser.png" alt="Two-panel chart of rental apartments (monthly net rent vs. floor area): on the left, ten regular apartments with the least-squares line and shaded yellow squared residuals; on the right, the same ten apartments plus one luxury penthouse at 98 square meters and 3,450 euros, pulling the dashed MSE line sharply upward while the green MAE line remains stable through the ten regular apartments" />
<span class="ml-caption">Figure 5: Geometric interpretation of squared residuals after Legendre [@legendre1805] and Gauss [@gauss1809] (left) and the effect of a single outlier on MSE versus MAE (right).</span>
</div>

> **Decision Rule:** Choosing between MSE and MAE is not a cosmetic formula preference; it decides whether your model chases extreme exceptions or represents the typical majority.
<!-- notes -->
Point to the yellow squares on the left: that is literally where the name "Least Squares" comes from, because the line rotates until the combined area of all yellow squares is minimized. On the right, students see immediately what one huge square at €3,450 does!
:::

### When Is an Error Small Enough? Coefficient of Determination $R^2$ and Adjusted $R^2$

Suppose your model reports a test RMSE of 420. Is that excellent or unusable? Without knowing the scale of the target variable, you cannot answer that question: for monthly net rents around €1,000, an error of €420 would be dismal; for apartment building sale prices around €2,500,000, an error of €420 would be nearly flawless. For this exact reason, the **Coefficient of Determination ($R^2$)** compares our model's squared error directly against the squared error of the simple **mean baseline $\bar{y}$** [@james2023islp]:

$$R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2} = 1 - \frac{\text{MSE}_{\text{Model}}}{\text{MSE}_{\text{Baseline}}}$$

As a dimensionless ratio, $R^2$ makes models comparable across completely different units:
- **$R^2 = 1.00$:** Every residual is zero ($\hat{y}_i = y_i$); the model hits every point exactly *(caution: on training data, this is almost always a red flag for memorization!)*.
- **$R^2 = 0.70$:** The model explains **70% of the variance** in the target variable that merely guessing the mean $\bar{y}$ would leave unexplained.
- **$R^2 = 0.00$:** The model is no more accurate than the constant average $\bar{y}$.
- **$R^2 < 0$ (entirely possible on unseen test data!):** The model's predictions on new data are even farther off than the simple average $\bar{y}$, a textbook symptom of severe overfitting.

**Background note (*Adjusted $R^2$*):** On **training data**, ordinary $R^2$ has a blind spot: if you add ten completely meaningless random columns to a linear regression (such as the real estate agent's shoe size or today's lottery numbers), training $R^2$ can mathematically **never decrease**; instead, it creeps slightly upward due to spurious chance correlations. To correct this self-deception when comparing models on training data, **Adjusted $R^2$** penalizes every extra feature $p$ that contributes no genuine explanatory power [@james2023islp]:

$$R^2_{\text{adj}} = 1 - (1 - R^2) \cdot \frac{n - 1}{n - p - 1}$$

Even more reliable than any formula adjustment on training data in machine learning, however, is checking **Test $R^2$** (or cross-validation in [Lecture 06](/en/06-model-evaluation/)): on unseen data, useless extra features expose themselves immediately because the test error rises.

:::slides-only{minutes="3" subtitle="Model Quality Relative to Baseline"}
### Is Our Error Small? Coefficient of Determination $R^2$
<div class="ml-cols">
<div class="ml-card">
<strong>Why R² instead of raw RMSE?</strong>
<ul>
<li>An error of 500 is tiny for house purchases, huge for monthly rents.</li>
<li><strong>R² compares our model directly with the mean baseline ȳ</strong> [@james2023islp]:<br />
R² = 1 − (MSE<sub>Model</sub> / MSE<sub>Baseline</sub>)</li>
<li><strong>Test R² is what counts:</strong> On training data, R² rises even with useless extra columns; only test data measure real generalization.</li>
</ul>
</div>
<div class="ml-card">
<strong>How do you read the R² value?</strong>
<ul>
<li><strong>R² = 1.00:</strong> Zero error (on training data, often an overfitting alarm!).</li>
<li><strong>R² = 0.70:</strong> 70% of variance explained relative to guessing the mean.</li>
<li><strong>R² = 0.00:</strong> No more accurate than the mean ȳ.</li>
<li><strong>R² &lt; 0 (on test data):</strong> Worse than always guessing the average ȳ!</li>
</ul>
</div>
</div>

> **Key Takeaway:** $R^2$ answers in a single number: *By what percentage did we beat the squared error of the simple mean baseline?*
<!-- notes -->
Students are often surprised when sklearn `r2_score(y_test, y_pred)` suddenly prints -0.35 because "squared" in R² sounds like "always positive." Point to the formula: on test data, the numerator can exceed the denominator, which simply means you would have been better off always guessing the mean!
:::

:::slides-only{layout="section" minutes="0.5"}
# Gradient Descent
## The Universal Engine of Machine Learning
:::

### Down the Foggy Mountain: How Gradient Descent Finds the Error Minimum

Once we pick a loss function such as $\mathcal{L}(w, b) = \text{MSE}(w, b)$, "learning" turns into a clean optimization problem: *find the weights $(w^*, b^*)$ where the loss landscape reaches its lowest point.* While a closed-form matrix formula does exist for simple linear regression (we derive it below after regularization in *Deep Dive 1*), every direct formula breaks down once you face millions of features, robust loss functions, or deep neural networks with billions of weights.

That is why modern machine learning relies on an iterative descent method whose core idea **Augustin-Louis Cauchy** first proposed in 1847 for solving astronomical systems of equations [@cauchy1847gradient]: **Gradient Descent**. Imagine standing on a mountainside in dense fog, trying to hike down to the lowest point in the valley when you can only sense the ground right beneath your boots (Figure 6):
1. You feel with your foot which direction slopes **most steeply uphill**. Mathematically, that direction of steepest ascent is the **gradient** $\nabla \mathcal{L}$ (for a single weight, simply the derivative or tangent slope $\frac{\partial \mathcal{L}}{\partial w}$).
2. You take a controlled step in the **exact opposite direction** (hence the minus sign!), meaning downhill:
   $$w_{\text{new}} = w_{\text{old}} - \eta \cdot \frac{\partial \mathcal{L}}{\partial w}, \qquad b_{\text{new}} = b_{\text{old}} - \eta \cdot \frac{\partial \mathcal{L}}{\partial b}$$
3. At your new position, you check the slope again. Because an MSE parabola flattens out toward the valley floor, the derivative $\frac{\partial \mathcal{L}}{\partial w}$ shrinks automatically toward zero near the minimum: the steps grow progressively smaller on their own until the procedure comes to rest at the bottom.

On massive datasets with millions of rows, averaging errors across all millions of data points just to take one small step (*Batch Gradient Descent*) would be far too expensive. Building on the stochastic approximation work of **Herbert Robbins and Sutton Monro (1951)** [@robbins1951stochastic], practitioners instead estimate the gradient on small random chunks of data (*mini-batches* of, say, 32 or 256 rows): this **Stochastic or Mini-Batch Gradient Descent (SGD)** performs thousands of times more rapid updates per second and scales effortlessly to datasets of any size. One complete pass through all training mini-batches is called an **Epoch**.

:::slides-and-book{minutes="3" subtitle="Optimization Principle" title="Gradient Descent: Stepping Down to the Minimum"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/diagrams/en/04-gradient-descent-vorzeichen.drawio.svg" class="ml-book-tall" alt="Loss parabola L(w) with tangent slopes: left of the valley floor the slope is negative and the update moves right; right of the valley floor the slope is positive and the update moves left; right at the valley floor w* the slope is zero" style="max-height:270px;width:auto;" />
<span style="font-size:0.73rem;line-height:1.22;"><strong>Figure 6:</strong> The sign of the tangent slope automatically points toward the valley floor w* from either side [@cauchy1847gradient].</span>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Update Rule (Cauchy [@cauchy1847gradient])</strong>
<ul>
<li>w<sub>new</sub> = w<sub>old</sub> − η · (∂L / ∂w)</li>
<li><strong>Left of valley:</strong> Slope &lt; 0 → −η · (−) pushes w to the <strong>right</strong>.</li>
<li><strong>Right of valley:</strong> Slope &gt; 0 → −η · (+) pushes w to the <strong>left</strong>.</li>
<li><strong>At valley floor:</strong> Slope = 0 → weight stops on its own.</li>
</ul>
</div>
<div class="ml-card">
<strong>Large Datasets (Robbins &amp; Monro [@robbins1951stochastic])</strong>
<p><strong>Mini-Batch SGD</strong> estimates the slope quickly on small packets (e.g., 64 rows); 1 full pass = <strong>1 epoch</strong>.</p>
</div>
</div>
</div>

> **Core Idea:** The slope shows which direction lowers the error; the learning rate $\eta$ controls how strongly the weight adjusts for the next iteration. Step by step, it walks downhill to the lowest point of the valley (the error minimum).
<!-- notes -->
Have students read the sign straight off the graphic on the left: left of the valley, the curve slopes downward to the right (negative slope), minus times minus gives plus, so we move right. Right of the valley, the curve rises (positive slope), so the minus sign in the formula sends us back left.
:::

### The Most Important Training Hyperparameter: The Learning Rate $\eta$

In the update rule, the hyperparameter **$\eta$ (Greek *eta*, the learning rate)** controls the step size of each update. Figure 7 shows the three characteristic behaviors you will also encounter later in every deep learning training run:
- **$\eta$ far too small (left):** Each step shifts $w$ only marginally. The loss decreases monotonically, yet training crawls at a snail's pace, wastes compute time, and stalls well short of the valley floor under a fixed epoch budget (or gets trapped in shallow local basins in the non-convex landscapes of deep networks).
- **$\eta$ well chosen (center):** Early steps on the steep slope are decisive; as the parabola flattens toward the bottom, the steps grow finer until the global minimum $w^*$ is reached accurately in just a few iterations.
- **$\eta$ too large (right):** The jump is so wide that it overshoots the valley floor and lands on the **opposite, even higher wall of the parabola** (*overshooting*). There the slope is even steeper than before, flinging the next jump back in the opposite direction even higher up: the loss zigzags out of control and explodes to `NaN` (**divergence**).

:::slides-and-book{minutes="3" subtitle="Step-Size Control" title="The Role of Learning Rate η: Crawl, Convergence, or Explosion"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/04-gradient-descent-lernrate.drawio.svg" alt="Three-panel diagram of the same loss parabola L(w) under three learning rates: on the left with too small a learning rate, many tiny steps stall high on the left slope; in the center with an optimal learning rate, four smooth steps descend directly into the global minimum w*; on the right with too large a learning rate, zigzag jumps overshoot from wall to opposite higher wall and diverge upward" />
<span class="ml-caption">Figure 7: Impact of the learning rate <i>&eta;</i> on Gradient Descent along the same loss parabola <i>L</i>(<i>w</i>) following Cauchy's descent principle [@cauchy1847gradient].</span>
</div>

> **Practical Diagnosis:** If your training loss suddenly spikes after the first few steps or jumps to `NaN`, the **learning rate $\eta$ is almost always too large** (or an unscaled feature is producing extreme gradients)!
<!-- notes -->
Highlight the red zigzag panel on the right: this is not a theoretical edge case, it is the single most frequent training failure in practice. Right on the next slide, we can drag η > 1.00 in the live simulator and watch this exact explosion happen live!
:::

In the interactive **Gradient Descent Simulator** below, you can dial the learning rate $\eta$ smoothly from 0.00 to 1.10, trace the path step by step along the loss curve, and toggle a checkbox to observe firsthand how a single outlier (the 98 m² luxury penthouse at €3,450) affects **MSE** versus **MAE**:

:::marimo{title="Gradient Descent Simulator (Learning Rate η & MSE vs. MAE)" source="/notebooks/en/marimo/04_gradient_descent.py" description="Adjust the learning rate η from 0.00 to 1.10 (including standstill at 0.00 and divergence above 1.00), compare MSE and MAE, and test the impact of a single outlier."}
:::

:::slides-only{minutes="2.5" subtitle="Live Experiment · Optimization"}
### Live Demo: Learning Rate $\eta$ & MSE vs. MAE in Gradient Descent
<iframe src="/marimo/en/04_gradient_descent/index.html?embed=slide" title="Interactive Gradient Descent simulator for learning rate eta and MSE versus MAE under outliers" class="ml-demo-iframe"></iframe>

> **Live Observation:** At $\eta = 0.25$, the weight glides smoothly into the valley in a few steps; above $\eta > 1.00$, the point zigzags past the minimum. Next, enable the outlier and switch from **MSE** to **MAE**!
<!-- notes -->
Demonstrate three clicks live in the lecture hall: 1) Preset Optimal (0.25) + 20 steps → smooth landing at the minimum. 2) Preset Explosion (1.07) + several clicks of Next Step → zigzag divergence. 3) Check the Outlier box and compare MSE against MAE!
:::

:::slides-only{layout="section" minutes="0.5"}
# Models in Comparison
## Noisy Sine Curve: Approximation vs. Memorization
:::

### Interactive Experiment & Model Comparison on the Noisy Sine Curve

What happens when the true relationship in nature is **not a straight line**, but a curved wave? Let us examine a classic controlled experiment (taken straight from the companion notebook of this lecture): let the true law be the smooth sine curve $y = \sin(x)$ on the interval $x \in [0, 5]$. In reality, we never know this true formula; instead, we observe only **80 training points**, every fifth of which has been **deliberately shifted upward or downward by noticeable measurement noise** so that a flexible model cannot simply read off the clean sine function trivially, and instead must separate signal from noise just as on real-world data.

In the interactive experiment below, you unleash **five fundamentally different regression methods** (including **Support Vector Regression, SVR**, with an adjustable $\varepsilon$-tolerance tube!) on these exact 80 noisy training points. Watch closely for the gap between **Train $R^2$** (measured on the 80 noisy points) and **True Test $R^2$** (measured against the true curve $\sin(x)$): try *k-NN with distance weighting (1/distance)* or an unregularized *degree $d = 12$ polynomial with $\alpha = 0.00$*, then compare both against *Polynomial Degree 4 + Ridge* and *SVR*!

:::marimo{title="Noisy Sine Curve: Five Regression Models Compared" source="/notebooks/en/marimo/04_regression_sine_gradient.py" description="Compare Linear Regression, Polynomial + Ridge, k-NN, Decision Tree, and Support Vector Regression (SVR with ε-tolerance tube) on 80 noisy sine points (Train R² vs. True Test R²)."}
:::

```python
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

models = {
    "Linear Regression": LinearRegression(),
    "Polynomial Degree 4 + Ridge": make_pipeline(StandardScaler(), PolynomialFeatures(4), Ridge(alpha=0.1)),
    "k-NN (1/distance)": KNeighborsRegressor(n_neighbors=5, weights="distance"),
    "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=0),
    "SVR (RBF Kernel)": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=4.0, epsilon=0.10)),
}
```

In these few lines of `scikit-learn`, all five model families follow the exact same uniform `.fit(X_tr, y_tr)` and `.predict(X_test)` interface; note that both Polynomial Regression with Ridge and kernel-based **Support Vector Regression (`SVR`)** strictly require a preceding `StandardScaler()` inside a `Pipeline`.

:::slides-only{minutes="3.5" subtitle="Live Experiment · Model Comparison"}
### Live Demo: Five Regression Methods on the Noisy Sine Curve
<iframe src="/marimo/en/04_regression_sine_gradient/index.html?embed=slide" title="Interactive comparison of five regression models including SVR on the noisy sine curve" class="ml-demo-iframe"></iframe>

> **What You See Here:** Overly simple models miss the curve (**underfitting**), overly complex ones learn random noise (**overfitting**), and balanced models like **Polynomial + Ridge** or **SVR** capture the true pattern.
<!-- notes -->
Step through all five live in the lecture hall: 1. Linear Regression (straight line, underfitting, Test R² = 0.62) → 2. Polynomial d=4, α=0.10 (smooth, Test R² = 0.98!) → 3. k-NN distance (spikes through every noisy point: Train R² = 1.00, yet Test R² drops to 0.91!) → 4. Decision Tree (staircase steps) → 5. SVR with ±ε tolerance tube (smoothly ignores noise, Test R² = 0.99!).
:::

Let us also capture the four-way comparison statically (Figure 8) and examine the working principle, strengths, and weaknesses of each model family in detail:

1. **Linear Regression (*Ordinary Least Squares*, top left):** Fits a single straight line $\hat{y} = w x + b$ through the point cloud. Because a line cannot bend into a wave, this is textbook **underfitting (high bias)**: both Train $R^2$ (0.43) and True Test $R^2$ (0.62) remain weak.
   - *Strengths:* Extremely fast, stable, requires little data, and yields directly interpretable slope weights.
   - *Weaknesses:* Blind to curved relationships and thresholds unless you engineer nonlinear features yourself.
2. **Polynomial Regression with Ridge Regularization (top right):** Cleverly, this model remains **a linear regression at its core**! We simply expand the input column $x$ ahead of time with its powers $x^2, x^3, x^4$ and learn $\hat{y} = w_1 x + w_2 x^2 + w_3 x^3 + w_4 x^4 + b$ (*linear in the weights $w_j$*, yet curved in $x$!). At degree $d = 4$ with gentle Ridge regularization, the green curve ignores the 16 noisy outliers effortlessly: its Train $R^2$ is a modest 0.78 (precisely because it does *not* chase the 16 noisy points!), yet its **True Test $R^2$ on $\sin(x)$ reaches 0.98**.
   - *Strengths:* Captures smooth curvature using the same fast equation solvers as linear regression.
   - *Weaknesses:* High polynomial degrees oscillate wildly near the boundaries without regularization; with many input features, the number of cross-product terms explodes quickly.
3. **k-Nearest Neighbors Regressor (*k-NN Regressor*, Cover & Hart [@cover1967knn], bottom left):** This nonparametric method learns no algebraic formula at all and instead stores every training point. For a new query $x$, it looks up the $k$ closest training points (using the exact distance logic from [Lecture 03](/en/03-unsupervised-learning/)!) and averages their $y$-values. Weighting all $k$ neighbors equally (`weights="uniform"`) yields a smoothed curve. Weighting by inverse distance (`weights="distance"`), however, gives each training point infinite weight at its own location because its distance is 0: the red curve shoots sharp spikes to every single noisy point, reports an apparently spotless **Train $R^2 = 1.00$**, and loses accuracy on the true sine curve (Test $R^2 = 0.91$). That is the **in-sample evaluation trap** in its purest form!
   - *Strengths:* No assumption about functional form required; adapts immediately to local structure.
   - *Weaknesses:* Strictly requires **feature scaling**, slow on large datasets, vulnerable in high dimensions (*curse of dimensionality*: with every added feature dimension, volume grows exponentially so even the nearest neighbors lie far away and distances lose discriminatory power), and unable to project trends beyond the range of the training data (no extrapolation).
4. **Decision Tree Regressor (CART after Breiman et al. [@breiman1984cart], bottom right):** Splits the $x$-axis via *if-then* thresholds (such as `x <= 2.35`) into regions and predicts a constant average inside each leaf, creating a characteristic **step function**. By depth `max_depth = 5`, the tree carves out narrow custom steps for individual noise outliers (Train $R^2 = 0.95$, while True Test $R^2$ drops to 0.74).
   - *Strengths:* Needs **no scaling**, captures abrupt jumps and feature interactions automatically, and forms the building block for powerful tree ensembles (*Random Forest*, *Gradient Boosting*) in [Lecture 05](/en/05-supervised-learning-classification/).
   - *Weaknesses:* A single deep tree overfits very easily (*high variance*), produces jagged staircases, and can only extend the outermost boundary value flatly outside the observed range.

:::slides-and-book{minutes="3.5" subtitle="Model Comparison on Identical Data" title="Four Methods on the Sine Curve: Train R² vs. True Test R²"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/04-sinus-modellvergleich.png" alt="Four-panel comparison on the same 80 noisy training points from sin(x): 1. Linear Regression as a rigid straight line (Train R2 0.43, True Test R2 0.62, underfitting); 2. Polynomial Degree 4 with Ridge as a smooth sine fit (Train R2 0.78, True Test R2 0.98, optimal); 3. k-NN with k=5 and distance weighting spiking through every noise point (Train R2 1.00, True Test R2 0.91, in-sample trap); 4. Decision Tree with max_depth=5 as a jagged step curve (Train R2 0.95, True Test R2 0.74)" />
<span class="ml-caption">Figure 8: The same dataset of 80 noisy points, four regression models. The winner is not the highest Train <i>R</i><sup>2</sup> (1.00, bottom left), but the model that keeps signal and ignores noise (0.98, top right) [@james2023islp; @domingos2012].</span>
</div>

> **Key Insight (Core Thesis of the Course):** On noisy data, a good model *must not* reach Train $R^2 = 1.00$; hitting 100% of training points means memorizing random noise!
<!-- notes -->
This four-panel figure often creates the biggest lightbulb moment in the first half of the course: in the original notebook without a test split, k-NN(distance) with R² = 1.00 looked like the clear winner. Only comparing against the true function sin(x) exposes those spikes as memorized measurement errors!
:::

:::slides-only{minutes="3.5" subtitle="Method Compass · Principle, Strengths & Weaknesses"}
### Regression Methods at a Glance
<div class="ml-cols-compact">
<div class="ml-card">
<strong>1. Linear Regression (OLS)</strong><br />
<em>Global line / hyperplane via Least Squares.</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Fast, stable, directly interpretable weights.</li>
<li class="ml-pm-minus">Underfits curved relationships.</li>
</ul>
</div>
<div class="ml-card">
<strong>2. Polynomial Regression (+ Ridge/Lasso)</strong><br />
<em>Linear model on power features x, x², …, x<sup>d</sup>.</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Models smooth curves very accurately.</li>
<li class="ml-pm-minus">Severe overshooting at high degrees without a penalty term.</li>
</ul>
</div>
<div class="ml-card">
<strong>3. k-NN Regressor (Neighborhood [@cover1967knn])</strong><br />
<em>Averages y-values of the k nearest training points.</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">No functional form needed, locally flexible.</li>
<li class="ml-pm-minus">Requires scaling, slow for large n, curse of dimensionality, no extrapolation.</li>
</ul>
</div>
<div class="ml-card">
<strong>4. Decision Tree Regressor [@breiman1984cart]</strong><br />
<em>Partitions space via if-then thresholds into step leaves.</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">No scaling required, captures jumps &amp; interactions.</li>
<li class="ml-pm-minus">Blocky staircase steps; deep single trees overfit heavily (→ Ensembles in Lecture 05!).</li>
</ul>
</div>
</div>

> **Selection Rule:** On tabular data, always start with **Linear Regression / Ridge** as a transparent benchmark before pitting nonlinear methods or tree ensembles (Lecture 05) against it!
<!-- notes -->
These four cards hand students a clean toolkit: every method leaves a distinct geometric "signature," whether a straight line, smooth arc, local neighborhood average, or staircase.
:::

Beyond these four core families, you will encounter four important extensions for regression tasks in `scikit-learn` and industry practice:
- **Support Vector Regression (SVR, introduced by Harris Drucker, Vladimir Vapnik et al., 1997 [@drucker1997svr]):** Rather than penalizing every tiny residual, SVR wraps an error-tolerant tube of width $\varepsilon$ around the curve (*$\varepsilon$-insensitive tube*): points inside the tube incur zero loss, while points outside are penalized only linearly. Via the *kernel trick* (such as `SVR(kernel="rbf")`), SVR models smooth nonlinear curves like our sine wave very accurately and resists outliers well, though it requires feature scaling and slows down relative to linear or tree-based models once datasets reach tens of thousands of rows.
- **Tree Ensembles (*Random Forest Regressor* & *Gradient Boosting* such as `XGBoost`, `LightGBM`, `HistGradientBoostingRegressor`):** Combine hundreds of decision trees so that the jagged staircase steps and single-tree overfitting vanish; today they remain the accuracy benchmark on large tabular datasets ([Lecture 05](/en/05-supervised-learning-classification/)).
- **Elastic Net & Robust Regression (`HuberRegressor`):** **Elastic Net** (Zou & Hastie [@zou2005elasticnet]) combines Ridge and Lasso penalties; **`HuberRegressor`** (based on the robust loss function of Peter J. Huber [@huber1964robust]) treats small errors quadratically like MSE and large outliers beyond a threshold linearly like MAE.
- **Neural Networks (*Multi-Layer Perceptrons*, MLP) & Gaussian Processes:** Deep networks ([Lecture 07](/en/07-neural-networks/)) shine on massive datasets as well as images, audio, and text, while *Gaussian Process Regressors* deliver calibrated uncertainty intervals alongside every point prediction on smaller scientific datasets.

:::slides-only{layout="section" minutes="0.5"}
# Multiple Regression & Regularization
## Taming Many Features with Scaling, Ridge & Lasso
:::

### Multiple Regression, Scaling, Categories, and Interpretation Pitfalls

In real applications, an apartment price naturally depends not only on floor area, but simultaneously on year built, room count, neighborhood income level, and geographic location. With $p$ input features, the line generalizes to **Multiple Linear Regression** (geometrically a flat hyperplane in $p$-dimensional space) [@james2023islp]:

$$\hat{y}_i = w_1 x_{i,1} + w_2 x_{i,2} + \dots + w_p x_{i,p} + b$$

To train and interpret this model properly, four practical rules matter:
1. **Why feature scaling (`StandardScaler`) matters here too:** For the exact closed-form solution of an unregularized linear regression, rescaling kilometers to meters does not change predictions. As soon as you train with **Gradient Descent** or apply **regularization (Ridge/Lasso)**, however, standardization to mean 0 and standard deviation 1 is mandatory! Without scaling, features spanning vastly different numeric ranges (such as floor area 20–150 alongside annual income 15,000–120,000) stretch the loss surface into an extremely narrow, elongated canyon: Gradient Descent bounces back and forth in zigzags off the steep canyon walls, and a single shared penalty factor $\alpha$ would penalize the weights completely unfairly. Standardization also makes the magnitudes of learned weights $\lvert w_j \rvert$ directly comparable across features (*effect per $+1$ standard deviation*). *(Golden rule against data leakage: run `scaler.fit_transform(X_train)`, and on the test data run exclusively `scaler.transform(X_test)`!)*
2. **Preparing categorical features properly (*Merging*, *Ordinal*, & *One-Hot Encoding*):** Regression equations cannot multiply directly by text values such as `"Pre-war"`, `"New build"`, or 80 separate postal districts. Before converting a text column blindly, it often pays to **merge or group rare levels** into domain categories or a catch-all `"Other"` bucket so you avoid dozens of nearly empty columns. If categories carry a natural order (e.g., `"unrenovated" < "partially renovated" < "fully renovated"`), a single ordered numeric column suffices (0, 1, 2; *Ordinal Encoding*). For unordered categories with no ranking (e.g., `"Munich"`, `"Hamburg"`, `"Cologne"`), **One-Hot Encoding** creates a dedicated 0/1 indicator column (*dummy variable*) for each category, dropping one reference category (`drop="first"`) in unregularized linear regression to avoid redundant column dependence *(modern tree ensembles in Lecture 05 can often handle categorical columns directly without expanding them)*.
3. ***Ceteris paribus* interpretation and multicollinearity:** In multiple regression, a weight $w_j$ means: *"By how much does $\hat{y}$ change when feature $x_j$ increases by one unit **while all other features included in the model are held constant** (ceteris paribus)?"* This is precisely where surprising sign flips arise when two features measure almost the same thing (**multicollinearity**, such as *total rooms* and *bedrooms*): holding floor area and total rooms mathematically fixed while raising *only* the bedroom count implies smaller, more chopped-up rooms, which can push one weight negative and the other positive! Strongly correlated features severely destabilize unregularized OLS weights [@hoerl1970ridge].
4. **Regression weights do not prove causality:** Just as in [Lecture 02](/en/02-data-science-fundamentals/), if a model predicts company revenue from the number of fire-department calls or coffee machines in an office building, $w_j$ describes a **statistical predictive association** inside the observed data, not a causal lever (buying more coffee machines will not double company revenue).

:::slides-only{minutes="3" subtitle="Practical Rules for Multiple Regression"}
### Multiple Regression: Scaling, Categories & Interpretation Traps
<div class="ml-cols">
<div class="ml-card">
<strong>Scaling &amp; Categories for ŷ = w₁x₁ + … + wₚxₚ + b</strong>
<ul>
<li><strong>StandardScaler is mandatory</strong> before Gradient Descent &amp; regularization: without scaling, narrow zigzag canyons form, and features on small numeric scales get huge weights w<sub>j</sub> that Ridge/Lasso crush disproportionately!</li>
<li><strong>Anti-leakage:</strong> <code>fit_transform</code> only on <code>X_train</code>, <code>transform</code> on <code>X_test</code>.</li>
<li><strong>Categories:</strong> Merge rare values first, encode ordered levels ordinally, and encode unordered categories via <strong>One-Hot Encoding</strong> (0/1).</li>
</ul>
</div>
<div class="ml-card">
<strong>Two Interpretation Traps with Weights w<sub>j</sub> [@james2023islp]</strong>
<ul>
<li><strong>Multicollinearity (ceteris paribus!):</strong> When two columns correlate closely (e.g., floor area &amp; room count), their signs can swing in opposite directions.</li>
<li><strong>Correlation ≠ Causation:</strong> A large weight w<sub>j</sub> aids prediction, yet proves no causal lever in the real world.</li>
</ul>
</div>
</div>

> **Key Takeaway:** Standardized weights show how heavily the model relies on a feature *jointly with the other columns* to predict $y$, not what happens causally when you intervene.
<!-- notes -->
Be sure to walk briefly through the floor-area vs. room-count example: on its own, house price rises with room count (+). Yet when floor area is also in the model, "more rooms for the same floor area" suddenly means tiny cramped rooms (−)! Anyone who forgets ceteris paribus wrongly assumes the model is broken.
:::

### From Overfitting to a Complexity Brake: Ridge ($L_2$) & Lasso ($L_1$)

With our expanded toolkit, let us revisit **Figure 3** (Underfit, Optimal, Overfit) [@domingos2012; @james2023islp]: in the right panel of Figure 3, the model has **too many unconstrained degrees of freedom** relative to the number of training points (such as twelve freely adjustable polynomial weights $w_1 \dots w_{12}$ for a dozen data points). Like a bendable wire, the curve twists through every single random training point using gigantic, competing weights ($w_3 =$ +48,000, $w_4 =$ −47,995): Train $R^2$ climbs to 1.00, yet on new test points and at the edges, predictions collapse back toward the baseline (or even below it, $R^2 < 0$).

That exact observation, namely that wildly oscillating polynomials or collinear features almost always betray themselves through **unnaturally inflated weights $w_j$**, motivates one of the most elegant ideas in statistics and machine learning: **Regularization**. Instead of discarding polynomial terms by hand, we simply augment the $\text{MSE}$ loss function with a **penalty term on large weights** *(never penalizing the intercept $b$, so the curve remains free to shift vertically along the $y$-axis)*:

1. **Ridge Regression ($L_2$ regularization, introduced by Arthur E. Hoerl and Robert W. Kennard, 1970 [@hoerl1970ridge]):**
   $$\mathcal{L}_{\text{Ridge}}(w, b) = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} w_j^2$$
   Ridge adds the sum of **squared weights** multiplied by the hyperparameter $\alpha \ge 0$. At $\alpha = 0$ we recover ordinary linear regression; the larger $\alpha$ grows, the more evenly Ridge pulls all weights toward zero (**shrinkage**), disarming strongly correlated features while typically keeping all features in the model with small non-zero values. *(In deep learning and PyTorch, you will meet this exact same $L_2$ penalty starting in [Lecture 07](/en/07-neural-networks/) under the name **Weight Decay**!)*
2. **Lasso Regression ($L_1$ regularization, *Least Absolute Shrinkage and Selection Operator*, introduced by Robert Tibshirani, 1996 [@tibshirani1996lasso]):**
   $$\mathcal{L}_{\text{Lasso}}(w, b) = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} \lvert w_j \rvert$$
   Replacing the square with the **absolute value $\lvert w_j \rvert$** produces something remarkable: Lasso does not merely shrink unimportant or redundant weights down to 0.003; it drives them **to exactly 0**. In doing so, Lasso performs automatic **feature selection** during training and produces compact, readable models (*sparsity*).

Figure 9 demonstrates this difference on a **degree-12** polynomial fitted to just 28 noisy sine points. Without a penalty ($\alpha = 0$, dashed red), the twelfth-degree polynomial swings wildly at the boundaries. Both Ridge (blue) and Lasso (green) tame those exact same twelve polynomial terms into a calm, smooth curve, yet they do so in completely different ways (right bar chart). Ridge spreads the prediction evenly across small, damped weights over all powers $x^1 \dots x^{12}$; **Lasso, by contrast, sets 11 of the 12 weights to exactly zero** and expresses almost the entire curve parsimoniously through the cubic term $x^3$!

:::slides-and-book{minutes="3.5" subtitle="Regularization Against Overfitting" title="Ridge Shrinks, Lasso Selects"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/04-ridge-vs-lasso.png" alt="Two-panel chart for a degree-12 polynomial on 28 noisy sine points: on the left, the unregularized degree-12 polynomial (dashed red) overshoots wildly, whereas Ridge (blue) and Lasso (green) follow the true sin(x) curve smoothly; on the right, a bar chart of standardized weights w1 through w12 shows Ridge keeping all twelve weights small while Lasso sets eleven of twelve weights to exactly zero and keeps only x cubed" />
<span class="ml-caption">Figure 9: An unpenalized degree-12 polynomial overfits immediately (left); Ridge [@hoerl1970ridge] damps all weights smoothly, whereas Lasso [@tibshirani1996lasso] switches 11 of 12 terms off to exact zero (right).</span>
</div>

> **Rule of Thumb for Practice:** Use **Ridge ($L_2$)** as your robust default when many features contribute small pieces jointly; use **Lasso ($L_1$)** when you want to filter a few driving features automatically out of dozens of candidates!
<!-- notes -->
Have students inspect the bar chart on the right closely: both curves on the left look similarly smooth, yet under the hood Ridge kept 12 small numbers while Lasso tidied up and deleted 11 columns completely!
:::

In `scikit-learn`, you combine scaling, optional polynomial features, and regularization cleanly in a `Pipeline`, guaranteeing that means and standard deviations are computed exclusively on `X_train`:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, Lasso

ridge_pipe = make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=10.0))
lasso_pipe = make_pipeline(StandardScaler(), Lasso(alpha=0.03))

ridge_pipe.fit(X_train, y_train)
test_r2 = ridge_pipe.score(X_test, y_test)
```

:::vertiefung{title="Deep Dive 1: Analytical Normal Equation vs. Partial Derivatives in Gradient Descent"}
The **design matrix $X \in \mathbb{R}^{n \times (p+1)}$** is simply the full numeric table of all input features ($n$ rows for observations, $p$ columns for features), augmented with a leading column of ones ($x_{i,0} = 1$) so the intercept $b$ can be carried conveniently as the first weight $w_0$ inside the parameter vector $w \in \mathbb{R}^{p+1}$. The prediction vector then reads compactly as $\hat{y} = X w$, and the MSE loss becomes:

$$\mathcal{L}(w) = \frac{1}{n} \lVert y - X w \rVert_2^2 = \frac{1}{n} (y - X w)^\top (y - X w)$$

**1. The gradient for Gradient Descent:** Differentiating $\mathcal{L}(w)$ with respect to the vector $w$ via the matrix calculus chain rule yields the exact update direction across all features simultaneously:

$$\nabla_w \mathcal{L}(w) = -\frac{2}{n} X^\top (y - X w) = \frac{2}{n} X^\top (\hat{y} - y)$$

For a single weight $w_j$, this is simply $\frac{\partial \mathcal{L}}{\partial w_j} = \frac{2}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i) x_{i,j}$, i.e., the average of *current prediction error times input feature*. One gradient step therefore costs only $\mathcal{O}(n \cdot p)$ operations (and for a mini-batch of size $B$, only $\mathcal{O}(B \cdot p)$!).

**2. The closed-form Normal Equation:** Setting the gradient to zero directly for the global minimum ($\nabla_w \mathcal{L}(w) = 0$) gives $X^\top X w = X^\top y$. Whenever $X^\top X$ is invertible (no feature is an exact linear combination of other columns and $n > p$), we obtain the famous **Normal Equation**:

$$\hat{w}_{\text{OLS}} = (X^\top X)^{-1} X^\top y, \qquad \hat{w}_{\text{Ridge}} = (X^\top X + n\alpha \tilde{I})^{-1} X^\top y, \quad \tilde{I} = \mathrm{diag}(0, 1, \dots, 1)$$

The leading zero in $\tilde{I} = \mathrm{diag}(0, 1, \dots, 1)$ ensures that the intercept $w_0 = b$ is **not** penalized, just as required above *(practical note: internally, `scikit-learn`'s `Ridge(alpha=...)` minimizes the unscaled sum of squares $\sum (y_i - \hat{y}_i)^2 + \alpha \sum w_j^2$ without the $\frac{1}{n}$ prefactor, so the factor $n$ is already absorbed into the chosen `alpha` in `scikit-learn`)*.

Notice an important algebraic side effect of $\hat{w}_{\text{Ridge}}$ pointed out by Hoerl & Kennard [@hoerl1970ridge]: even when the feature submatrix is singular due to severe multicollinearity or $p > n$, adding $n\alpha$ along the feature diagonal entries renders the system nonsingular and numerically stable for every $\alpha > 0$! Why do we still use Gradient Descent at all? Because forming and solving the $(p \times p)$ system $(X^\top X)$ requires $\mathcal{O}(n p^2 + p^3)$ compute and $\mathcal{O}(p^2)$ memory: for $p = 20$ columns (as in our case study), `LinearRegression` solves the system exactly in milliseconds; for $p = 1{,}000{,}000$ features or nonlinear neural networks, only (Mini-Batch) Gradient Descent is computationally feasible.
:::

:::vertiefung{title="Deep Dive 2: Why Does Lasso (L₁) Produce Exact Zeros While Ridge (L₂) Does Not?"}
Minimizing $\text{MSE}(w) + \alpha \lVert w \rVert$ can be reformulated equivalently as a constrained optimization problem: *minimize $\text{MSE}(w)$ subject to a fixed weight budget*, namely $w_1^2 + w_2^2 \le s$ for **Ridge ($L_2$)** versus $\lvert w_1 \rvert + \lvert w_2 \rvert \le s$ for **Lasso ($L_1$)** [@tibshirani1996lasso; @james2023islp]:
- **Geometric view:** In the $(w_1, w_2)$ plane, the contour lines of equal error $\text{MSE}(w) = \text{const.}$ form concentric ellipses around the unconstrained OLS optimum $\hat{w}_{\text{OLS}}$. The feasible Ridge budget $w_1^2 + w_2^2 \le s$ is a **smooth circular disk**: as the error ellipses expand outward from the OLS point, they almost certainly touch the round boundary at some smooth point where both $w_1 \neq 0$ and $w_2 \neq 0$. The feasible Lasso budget $\lvert w_1 \rvert + \lvert w_2 \rvert \le s$, by contrast, is a **sharp diamond**, whose corners sit directly on the coordinate axes (at $(0, \pm s)$ and $(\pm s, 0)$). When an expanding error ellipse hits one of those protruding corners, one of the coordinates is **identically zero**!
- **Gradient view:** The $L_2$ penalty $\alpha w_j^2$ has derivative $2\alpha w_j$. The closer a weight gets to zero, the weaker the restoring pull ($2\alpha \cdot 0.001 \approx 0$), so the weight coasts gently without ever quite reaching zero. The $L_1$ penalty $\alpha \lvert w_j \rvert$, however, exerts a **constant restoring pull** $\pm \alpha$ everywhere away from zero: as soon as a weak feature's contribution to lowering MSE drops below the threshold $\alpha$, that constant pull $\alpha$ pushes the weight uncompromisingly to exact 0 and pins it there (*soft-thresholding*). *(In practice, combining both penalties as $\alpha_1 \lVert w \rVert_1 + \alpha_2 \lVert w \rVert_2^2$ yields **Elastic Net** [@zou2005elasticnet], which selects groups of correlated features stably together.)*
:::

---

## Case Study

*Level 2: End-to-End Real-World Case Study*

:::slides-only{layout="section" minutes="0.5"}
# Case Study: California Housing
## Property Valuation Across 20,640 California Census Districts
:::

### Starting Point: Modeling the California Housing Data from Lecture 01

Remember the California map from [Lecture 01](/en/01-introduction-and-overview/), where we first explored the fundamental contrast between rigid *if-then* rules and machine learning (Figure 10)? On that exact dataset, we now build a complete valuation model step by step. The classic **California Housing dataset** by **R. Kelley Pace and Ronald P. Barry (1997)** [@pace1997california], drawn from the 1990 US Census, contains **20,640 census block groups** (*districts*, typically 600 to 3,000 residents) with **eight numerical input features**:
- `MedInc`: Median household income in the district (in \$10,000 units; a value of 3.87 corresponds to \$38,700 in annual income).
- `HouseAge`: Median building age in the district (in years).
- `AveRooms` and `AveBedrms`: Average number of total rooms and bedrooms per household.
- `Population` and `AveOccup`: District population and average household occupancy (residents per household).
- `Latitude` and `Longitude`: Geographic latitude and longitude of the district center.

Our continuous target variable is `MedHouseVal`: the **median house value of the district** (stored in the dataset in units of \$100,000; we convert all error metrics directly into intuitive **US dollars**). Before any analysis, we strictly split **80% training districts ($n_{\text{Train}} = 16{,}512$)** from **20% untouched test districts ($n_{\text{Test}} = 4{,}128$)** using `random_state=42`.

Inspecting the training data with the EDA tools from [Lecture 02](/en/02-data-science-fundamentals/) immediately uncovers two real-world quirks that a blind `.fit(...)` would miss:
1. **Extreme ratio outliers in vacation areas:** A handful of resort districts with few permanent resident households arithmetically average out in the census to over 140 rooms per resident household (`AveRooms = 141.9`) or over 1,200 people per group quarters (`AveOccup = 1,243.3`). If you blindly generated quadratic polynomial terms ($1{,}243^2 > 1.5\,\text{million}$) from such rows, single points would blow up test predictions!
2. **Official cap on the target variable at \$500,000:** On the 1990 census form, all property values above half a million dollars were lumped together into the top bracket of \$500,001 (*right censoring*). Fully **965 districts** sit pinned at this artificial ceiling, for example in Beverly Hills, Santa Monica, and around the San Francisco Bay.

:::slides-and-book{minutes="3" subtitle="Real-World Dataset" title="California Housing Data (Pace & Barry, 1997)"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/en/01-california-housing-karte.png" class="ml-book-tall" alt="Geographic map of California showing 20,640 census districts: point size indicates population and the viridis color scale shows median house value with clear price peaks along the Pacific coast around San Francisco and Los Angeles" style="max-height:252px;width:auto;background:#ffffff;padding:4px;border-radius:6px;" />
<span style="font-size:0.72rem;line-height:1.2;"><strong>Figure 10:</strong> 20,640 California census districts (1990 Census), own illustration adapted from Pace &amp; Barry [@pace1997california].</span>
</div>
<div class="ml-card">
<strong>Dataset &amp; Two EDA Findings Before Training (Lecture 02)</strong>
<ul>
<li><strong>Target y &amp; split:</strong> Median house value in US dollars (16,512 train / 4,128 test).</li>
<li><strong>8 features X:</strong> Income (<code>MedInc</code>), house age, rooms, bedrooms, population, occupancy, latitude &amp; longitude.</li>
<li><strong>Resort outliers:</strong> Up to 142 rooms/household or 1,243 residents/unit.</li>
<li><strong>Questionnaire cap:</strong> Values above &#36;500,000 were recorded flatly as &#36;500,001 in the census (965 districts).</li>
</ul>
</div>
</div>

> **Practical Link to Lecture 02:** A quick EDA check before `.fit(...)` exposes extreme ratio outliers and measurement caps before they distort your model.
<!-- notes -->
A great callback to the very first lecture hour: back then we looked at this exact California map and asked how to replace thousands of rules with learning. Today we build the real model on it and see firsthand why Lecture 02 (EDA) was not dry busywork!
:::

### Four Model Stages in Systematic Test Comparison

Let us now build the valuation model just as a professional data science team would, advancing step by step from the trivial benchmark to a regularized nonlinear model, always measured on the exact same **4,128 unseen test districts**:

| Model Stage | Features & Method Used | Test RMSE | Test MAE | Test $R^2$ | Domain Assessment |
|---|---|---:|---:|---:|---|
| **0. Mean Baseline** | No features: always predicts $\bar{y}_{\text{Train}}$ (\$207,195) | \$114,486 | \$90,607 | 0.000 | The zero mark: blindly guessing the average misses by almost \$91,000 (MAE) on average. |
| **1. Simple Regression** | Only 1 feature: median income `MedInc` | \$84,209 | \$62,991 | 0.459 | A single feature already explains **46% of price variance** (+\$41,934 in house value per +\$10,000 in household income). |
| **2. Multiple Regression (OLS)** | All 8 features linearly | \$74,558 | \$53,320 | 0.576 | Location (`Latitude`, `Longitude`), house age, and building structure cut MAE by nearly another \$10,000 to **58% explained variance**. |
| **3. Polynomial Degree 2 + Ridge** | Training outlier filter (`AveRooms < 25`, `AveOccup < 15`) + StandardScaler + all squares & pairwise interactions (44 terms) + Ridge ($\alpha = 50$) + prediction clipping (\$15,000–\$550,000) | **\$63,076** | **\$44,499** | **0.696** | Interactions (e.g., `Latitude × Longitude` for coastal proximity and `MedInc × location`) lift Test $R^2$ to **70%** and cut MAE in half versus the baseline! |

Notice three instructive details in Stage 3. First, extreme resort and group-quarters outliers (`AveRooms >= 25` or `AveOccup >= 15`, fewer than 0.5% of rows) were filtered **exclusively out of the training data**, leaving all 4,128 test districts completely untouched; nobody may make an exam artificially easier by deleting awkward test cases! Second, `PolynomialFeatures(degree=2)` expands 8 base features into **44 features** (including valuable product terms such as `Latitude * Longitude`, because in California neither "north alone" nor "west alone" is expensive, but rather the diagonal Pacific coastline running from the Bay Area to San Diego), and `Ridge(alpha=50)` reliably stops those 44 tightly correlated polynomial columns from destabilizing one another. Third, we bound test predictions via `np.clip(..., 15_000, 550_000)` to realistic real estate prices so isolated extreme ratio outliers in the uncleaned test set (such as `AveOccup > 500`) cannot send quadratic terms skyrocketing.

:::slides-only{minutes="3.5" subtitle="Model Comparison on 4,128 Test Districts"}
### Stepwise Model Building: From the Baseline to $R^2 = 0.70$

| Stage | Model (`X_train`, 16,512 districts) | Test RMSE | Test MAE | Test $R^2$ | Assessment |
|---|---|---:|---:|---:|---|
| **0. Baseline** | Constant mean $\bar{y}_{\text{Train}}$ (\$207,195) | \$114,486 | \$90,607 | 0.00 | Reference point |
| **1. Simple** | Linear regression with `MedInc` only | \$84,209 | \$62,991 | 0.46 | 1 column explains 46% |
| **2. Multiple** | Linear regression with all 8 features | \$74,558 | \$53,320 | 0.58 | + Geography & housing stock |
| **3. Nonlinear** | Train filter + Polynomial Degree 2 (44 terms) + **Ridge ($\alpha = 50$)** + clipping | **\$63,076** | **\$44,499** | **0.70** | **MAE cut in half!** |

- **Clean test methodology (no cherry-picking):** Extreme ratio outliers (`AveRooms >= 25`, `AveOccup >= 15`) were removed **only in training**; all **4,128 test districts** stayed untouched (predictions clipped to \$15,000–\$550,000).
- **Why does degree 2 help so much?** California's coast runs diagonally $\rightarrow$ only the `Latitude × Longitude` interaction captures coastal proximity!

> **Practical Lesson:** Clean handling of training outliers plus a regularized linear interaction model beats blindly throwing algorithms at raw data every time.
<!-- notes -->
Let the table sink in row by row: down from 90,607 USD mean absolute error to 44,499 USD using only today's methods! Stay grounded at the same time: why do we stop at R² = 0.70 rather than 0.83? Because sharp coastal and neighborhood boundaries are not smooth polynomials; that is exactly where tree ensembles (Gradient Boosting / Random Forest) will push much further in Lecture 05!
:::

### Error Diagnosis and Inspecting Learned Weights (OLS vs. Lasso)

To wrap up the case study, let us inspect in Figure 11 **where** our model predicts accurately, **where** it errs systematically, and **which features** drive the linear prediction:
- **Predicted vs. Actual (left):** Along the green ideal line ($\hat{y} = y$), the vast majority of the 4,128 test districts cluster tightly between \$80,000 and \$350,000. On the right edge at exactly **\$500,000** (red dashed line), dozens of points line up vertically: on the 1990 census form, the top checkbox simply read *"\$500,000 or more,"* so every pricier luxury district was truncated at \$500,001 in the database. For many of these districts, our model predicts between \$350,000 and \$540,000 while the true market price was often much higher yet capped in the dataset. A noticeable share of the remaining Test RMSE therefore stems not from algorithmic flaws, but from this reporting ceiling on the target variable.
- **Standardized weights of OLS vs. Lasso (right):** On standardized features (units: price change in thousands of dollars per $+1$ standard deviation of the feature), **median income `MedInc` (+\$85.4k)** is the strongest positive driver. Behind it sit two large negative weights for **`Latitude` (−\$89.7k)** and **`Longitude` (−\$87.0k)**: given California's diagonal geography, *simultaneously lower latitude (farther south) and lower, more negative longitude (farther west toward the Pacific)* maps out the exact move from the arid interior to the expensive Pacific coast! Notice also how **Lasso ($\alpha = 0.03$ on the \$100,000 native scale of `MedHouseVal`, equivalent to $\alpha = 3{,}000$ in US dollars; green bars)** resolves the collinear seesaw between `AveRooms` (−\$29.4k under OLS) and `AveBedrms` (+\$33.9k under OLS): Lasso pushes `AveRooms` and `Population` to **exact 0.0** and keeps only the load-bearing signals!

:::slides-and-book{minutes="3.5" subtitle="Diagnosis & Interpretation" title="California Model: Test Predictions & Feature Weights"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/04-california-housing-case.png" alt="Two-panel chart for the California Housing test set: on the left, a scatter plot of predicted versus actual median house value across 4,128 test districts tightly clustered along the green ideal line with a red dashed marker at the 500k dollar census cap; on the right, a horizontal bar chart of standardized weights for OLS (blue) and Lasso at alpha=0.03 on the 100k scale or 3,000 USD (green), where income is strongly positive, latitude and longitude are strongly negative, and Lasso zeroes out AveRooms and Population" />
<span class="ml-caption">Figure 11: Left: Stage-3 test predictions vs. ground truth with the census cap; right: standardized weights of OLS vs. Lasso (<i>&alpha;</i> = 0.03 on the 100k scale = 3,000 USD) [@tibshirani1996lasso; @pace1997california].</span>
</div>

> **Preview of Lecture 05:** Smooth polynomials hit a natural ceiling around Test $R^2 = 0.70$ because property prices **jump abruptly** across coastlines and city borders; that is exactly where **Decision Trees & Ensembles** excel in Lecture 05!
<!-- notes -->
On the left, point to the cloud hugging the ideal line (including the luxury districts stacked up along the right edge at 500k USD due to the questionnaire cap). On the right, show Lasso doing exactly what theory promised: it untangles the collinear seesaw between total rooms (−29) and bedrooms (+34), setting AveRooms and Population cleanly to 0!
:::

You can reproduce the entire four-stage comparison in Python in fifteen crisp lines:

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import root_mean_squared_error, r2_score

X_tr, X_te, y_tr, y_te = train_test_split(X, y * 100_000, test_size=0.20, random_state=42)
clean = (X_tr["AveRooms"] < 25) & (X_tr["AveOccup"] < 15)

ols = LinearRegression().fit(X_tr, y_tr)
poly_ridge = make_pipeline(
    StandardScaler(), PolynomialFeatures(degree=2, include_bias=False), Ridge(alpha=50.0)
).fit(X_tr[clean], y_tr[clean])
pred_poly = np.clip(poly_ridge.predict(X_te), 15_000, 550_000)

print("OLS Test R²:", round(r2_score(y_te, ols.predict(X_te)), 3))
print("Polynomial+Ridge Test RMSE ($):", round(root_mean_squared_error(y_te, pred_poly)))
```

> **Companion `uv` & Colab Notebook (Hands-on Regression):** Reproduce the complete four-stage build, residual diagnostics, and OLS vs. Ridge vs. Lasso & `HuberRegressor` comparison yourself in the exercise notebook ([`04_california_housing_regression.ipynb`](/notebooks/en/exercises/04_california_housing_regression.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/exercises/04_california_housing_regression.ipynb)) and compare your results with the sample solution ([`04_california_housing_regression_solution.ipynb`](/notebooks/en/solutions/04_california_housing_regression_solution.ipynb) · [Solution in Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/solutions/04_california_housing_regression_solution.ipynb)). Locally, running `uv sync && uv run jupyter lab` in the project directory is all you need.

---

## Summary

*Level 2: Synthesis & Practical Rules*

:::slides-only{layout="section" minutes="0.5"}
# Summary & Outlook
## From Continuous Numbers to Classification in Lecture 05
:::

### Critical Recap and Five Rules for Practice

Looking back over this fourth lecture, the core thesis of our course comes into sharp focus: a regression model learns by measuring the gap between its prediction $\hat{y}$ and the known targets $y$ via a **loss function**, then adjusting its weights (analytically or iteratively via **Gradient Descent**) so that loss falls. Yet minimizing training error alone is never enough: only the combination of **unseen test data**, an **appropriate error metric (MSE vs. MAE)**, and **complexity control (Ridge / Lasso)** separates durable signal from random sample noise [@domingos2012].

Take these five concise guardrails into every future regression project:

1. **Split & Mean Baseline Before Your First Model**
   *Problem:* You celebrate seemingly small error figures or leak test information into scaling. *Practical rule:* Run `train_test_split` first, record the test error of the simple training mean $\bar{y}_{\text{Train}}$ immediately afterward, and fit every `StandardScaler` or outlier filter exclusively on `X_train`.
2. **Choose the Loss Function Based on Outlier Reality (MSE vs. MAE)**
   *Problem:* Isolated extreme values or reporting errors pull the least-squares line away from all typical cases. *Practical rule:* Inspect the tails of $X$ and $y$ via EDA (including artificial caps like \$500,000!). Use MAE or the hybrid *Huber loss* [@huber1964robust] whenever outliers must not dominate the model.
3. **Never Fall for Training $R^2$**
   *Problem:* Flexible methods like `k-NN(weights="distance")`, deep trees, or high-degree polynomials effortlessly reach Train $R^2 \approx 1.00$ by memorizing noise spikes. *Practical rule:* Always inspect training and test metrics side by side; a wide gap immediately flags overfitting.
4. **Always Standardize Before Gradient Descent, k-NN, Ridge, and Lasso**
   *Problem:* Large-scale features dominate distances, deform the loss parabola into narrow zigzag canyons, and make a shared penalty $\alpha$ unfair. *Practical rule:* Bake `StandardScaler()` firmly as the first step of your `scikit-learn` `Pipeline`.
5. **Read Coefficients Jointly (*Ceteris Paribus*) and Never Causally**
   *Problem:* With correlated columns, OLS signs flip seemingly paradoxically, or predictive weights get misread as causal levers. *Practical rule:* Check correlations beforehand, stabilize weights with Ridge or Lasso, and draw causal conclusions only from domain experiments (A/B tests).

:::slides-only{minutes="3"}
### 5 Practical Rules for Every Regression Project
1. **Split & baseline first:** Run `train_test_split` before any training and compute the test error of the simple mean $\bar{y}_{\text{Train}}$ as your minimum bar.
2. **Pick your loss deliberately:** **MSE/RMSE** when large individual misses matter heavily; **MAE** (or *Huber* [@huber1964robust]) when outliers lurk in the data.
3. **Check the train-vs.-test gap:** On noisy data, Train $R^2 = 1.00$ is no triumph; it is almost certainly **overfitting** (see *k-NN distance*!).
4. **Always scale inside a `Pipeline`:** Before Gradient Descent, k-NN, Ridge, and Lasso, `StandardScaler()` belongs strictly ahead of the model (*fitted on `X_train` only!*).
5. **Interpret weights with care:** $w_j$ holds only *ceteris paribus* inside the feature group and on its own proves **no causality**.

> **Key Takeaway:** In practice, a clean linear or regularized model paired with a sound test split almost always outperforms a complex model without systematic evaluation!
<!-- notes -->
These five rules serve as a direct checklist for students' own term projects whenever they need to predict a numerical target.
:::

---

## Outlook

*Beyond Lecture Level & Bridge to Lecture 05*

Beyond today's foundation, three compelling directions lead directly into research, industry practice, and our upcoming chapters:
- **From plain Gradient Descent to Adam in Deep Learning ([Lecture 07](/en/07-neural-networks/) & [Lecture 10](/en/10-sequences-transformers-llms/)):** A single fixed learning rate $\eta$ shared across all weights quickly hits limits in deep neural networks, because some layers exhibit steep gradients while others are nearly flat. In 2015 at the International Conference on Learning Representations (ICLR), **Diederik P. Kingma and Jimmy Ba** introduced **Adam (*Adaptive Moment Estimation*)** [@kingma2015adam]. For each individual weight, Adam tracks two moving averages: the past descent direction (*momentum*, like a heavy ball keeping inertia so it oscillates less in narrow canyons) and the typical magnitude of past gradients. From those two statistics, the algorithm adapts the effective step size **automatically per weight**. With well over one hundred thousand citations, Adam and **AdamW** with decoupled $L_2$ weight decay (Loshchilov & Hutter [@loshchilov2019adamw]) are today the standard optimizers for training almost all deep neural networks and large language models.
- **Intervals instead of point estimates (*Quantile Regression*, Koenker & Bassett [@koenker1978quantile]):** In logistics, financial risk, or energy trading, a single expected average $\hat{y}$ is often not enough; a grid operator needs to know the peak demand that **will not be exceeded with 95% probability**. Using a slightly asymmetric absolute loss (*pinball loss*), **Quantile Regression** estimates the 10th and 90th percentiles directly, delivering actionable uncertainty bands rather than bare point forecasts.
- **What comes next week in [Lecture 05](/en/05-supervised-learning-classification/)?** Today our target $y$ was a continuous number. In [Lecture 05 (Supervised Learning II: Classification, Decision Trees & Ensembles)](/en/05-supervised-learning-classification/), we switch to predicting discrete decisions (*Buy / No Buy*, *Loan Default Yes / No*, *Disease Detected / Not Detected*). We pick up seamlessly from today's linear equation $w^\top x + b$: passing it through an S-shaped sigmoid function converts it into a probability between 0 and 1, giving us **Logistic Regression** as the simplest linear classifier. We then pit all major **classification model families** (Logistic Regression, k-NN, Decision Trees, **Random Forests**, and **Gradient Boosting**) directly against one another. On tabular datasets in particular, tree ensembles outperform the smooth polynomials from today's case study by yet another clear margin!

:::slides-only{minutes="3" subtitle="Deeper Threads & Preview of Lecture 05"}
### Adam, Quantile Regression & the Step to Classification
<div class="ml-cols">
<div class="ml-card">
<strong>Beyond Lecture Level</strong>
<ul>
<li><strong>Adaptive optimizers (Adam [@kingma2015adam] / AdamW [@loshchilov2019adamw], Lectures 07 &amp; 10):</strong> Automatic per-weight step sizes plus momentum &amp; decoupled weight decay.</li>
<li><strong>Quantile Regression (<em>Pinball Loss</em> [@koenker1978quantile]):</strong> Estimates 10th and 90th percentile uncertainty bands directly instead of a single average.</li>
<li><strong>Looking ahead to Deep Learning:</strong> The same loop of loss + Gradient Descent later trains millions of weights.</li>
</ul>
</div>
<div class="ml-card">
<strong>Next Week in Lecture 05</strong>
<ul>
<li><strong>From numbers to decisions:</strong> Instead of y ∈ ℝ, we predict discrete classes &amp; probabilities (<em>Classification</em>).</li>
<li><strong>Seamless starting point:</strong> We pass our linear sum w · x + b through a sigmoid curve → <strong>Logistic Regression</strong> as our first classifier!</li>
<li><strong>Head-to-head comparison:</strong> Logistic Regression vs. k-NN vs. Decision Trees vs. <strong>Random Forest &amp; Gradient Boosting</strong>.</li>
</ul>
</div>
</div>

> **Common Thread:** Keep the equation $w^\top x + b$ in mind: next week a single S-curve turns this regression model into our very first classifier!
<!-- notes -->
Emphasize the seamless handoff into Lecture 05: nothing from today was "just for regression." The formula w·x + b turns directly into Logistic Regression in the first ten minutes of Lecture 05, and today's tree idea grows there into Random Forests and XGBoost/Gradient Boosting!
:::

---

## Self-Test and Exercises

*Levels 1 to 3: Comprehension, Application & Deep-Dive Challenge*

**Level 1: Comprehension Questions (answerable without code)**

1. A colleague trains a `KNeighborsRegressor(n_neighbors=3, weights="distance")` on 200 historical store revenues, immediately computes `r2_score(y, model.predict(X))` on those same 200 stores, and celebrates $R^2 = 1.00$. Explain to them in two sentences why this result is worthless and what they must measure instead.
2. You are forecasting parcel delivery times. On 99% of days, travel times fall between 15 and 50 minutes, yet on three winter days highway closures left vans stuck for 9 hours (540 minutes). How do regression lines trained with **MSE** and **MAE** differ, and which metric reflects typical everyday delivery times better?
3. During training with Gradient Descent, your MSE loss jumps after five epochs from 1,200 to 48,000 to 9,400,000 and then to `inf`. Which two causes do you check first?

**Level 2: Application and Interpretation Tasks**

4. In Stage 2 of the California Housing model (multiple regression on standardized features), `AveBedrms` (bedrooms per household) had a weight of +\$33.9k, whereas `AveRooms` (total rooms per household) had −\$29.4k. Why does the negative sign **not** mean that larger houses in California are cheaper, and why does Lasso ($\alpha = 0.03$ on the 100k scale, i.e., $\alpha = 3{,}000$ in USD) push `AveRooms` down to 0.0?
5. Open the interactive sine-curve experiment (or `notebooks/en/marimo/04_regression_sine_gradient.py`), set *Polynomial Regression* to degree $d = 12$ with $\alpha = 0.00$, and then raise the Ridge penalty step by step from 0.00 through 0.10 to 2.00. Record how **Train $R^2$** and **True Test $R^2$** move in opposite directions!

**Level 3: Deep-Dive Challenge**

6. Open the companion notebook [`04_california_housing_regression.ipynb`](/notebooks/en/exercises/04_california_housing_regression.ipynb) and, inside our four-stage script, replace `LinearRegression()` first with `HuberRegressor()` (which treats small errors quadratically like MSE and large outliers linearly like MAE) and then with `Lasso(alpha=5000)` (corresponding to $\alpha = 0.05$ on the \$100,000 scale) on the 44 standardized degree-2 polynomial features. How many of the 44 interaction and squared terms does Lasso keep non-zero, and what Test $R^2$ does this sparser model achieve?

:::vertiefung{title="Solution Hints for the Self-Test (all 6 exercises)"}
- **On 1:** Under `weights="distance"`, querying a training point at its own coordinates gives distance 0, hence full weight $1/\max(0,\varepsilon)$, reproducing its exact label $y_i$ including every random noise fluctuation (Train $R^2 = 1.00$ by construction!). True predictive quality appears only after an upfront `train_test_split` on unseen test stores.
- **On 2:** Under MSE, a 500-minute error contributes $500^2 =$ 250,000 min², weighing a thousand times heavier than a normal 15.8-minute error (250 min²), pulling predictions noticeably upward. An MAE regression targets the conditional median and captures typical daily delivery times far more robustly.
- **On 3:** First, the **learning rate $\eta$ is too large** (overshooting the valley and diverging); second, people often forget to scale input features upfront with `StandardScaler`, causing features in the tens of thousands to produce huge gradients.
- **On 4:** Because of the *ceteris paribus* condition, the weight of `AveRooms` measures the effect *while holding bedrooms and income fixed* (and vice versa); since both columns correlate strongly (multicollinearity), they split their shared signal artificially with opposite signs. Lasso zeroes out the redundant column `AveRooms` cleanly and consolidates the signal stably.
- **On 5:** At $d = 12, \alpha = 0.00$, the polynomial hugs the noisy points tightly (higher Train $R^2$, lower Test $R^2$ due to boundary oscillations). Turning $\alpha$ on (from 0.00 to 0.10 and 2.00) lowers Train $R^2$ slightly while **True Test $R^2$ rises substantially** because the shrunk weights smooth out the overshooting.
- **On 6:** Across the 44 standardized polynomial terms, `Lasso(alpha=5000)` retains exactly **15 of 44 terms** non-zero (including `MedInc`, `AveOccup`, `Latitude`, `HouseAge`, `Longitude`, `Latitude²`, `AveOccup²`, and `MedInc · AveOccup`), achieving a **Test $R^2 = 0.593$** (Test RMSE = \$73,020, Test MAE = \$53,947) with a much more compact, interpretable model structure (full code in [`04_california_housing_regression_solution.ipynb`](/notebooks/en/solutions/04_california_housing_regression_solution.ipynb)).
:::

---

## References and Further Reading

*Levels 2/3: Primary Sources, Textbooks & Interactive Resources*

### References

<!-- bibliography -->

### Annotated Reading Recommendations & Further Links

#### Annotated Reading Recommendations

- **G. James, D. Witten, T. Hastie, R. Tibshirani & J. Taylor (2023), *An Introduction to Statistical Learning with Applications in Python (ISLP)*, Chapter 3 (*Linear Regression*) & Chapter 6 (*Linear Model Selection and Regularization*) [@james2023islp]:** The world's leading introductory textbook, freely available at [statlearning.com](https://www.statlearning.com/); explains simple and multiple regression, $R^2$, interaction terms, multicollinearity, and the geometry of Ridge and Lasso with clear graphics and ready-to-run Python code.
- **P. Domingos (2012), *A Few Useful Things to Know about Machine Learning* [@domingos2012]:** Twelve timeless pages on the central role of generalization, overfitting, and the triad of *Representation + Evaluation (Loss) + Optimization (Gradient Descent)*.
- **A.-M. Legendre (1805) [@legendre1805] & C. F. Gauss (1809, developed 1795) [@gauss1809]:** The original historical works on the Method of Least Squares, both freely digitized online (Gallica BnF and Göttinger Digitalisierungszentrum); a fascinating glimpse into how astronomical error calculus laid the foundation for modern loss functions over 220 years ago.
- **A. E. Hoerl & R. W. Kennard (1970) [@hoerl1970ridge] and R. Tibshirani (1996) [@tibshirani1996lasso]:** The two foundational papers behind Ridge and Lasso regression; Tibshirani's 1996 article is one of the most cited statistics papers ever published and already presents the diamond-and-circle diagram explaining automatic feature selection.
- **D. P. Kingma & J. Ba (2015), *Adam: A Method for Stochastic Optimization* [@kingma2015adam]:** For anyone eager to see right away how today's Gradient Descent extends to adaptive step sizes for training deep neural networks (Lecture 07).

#### Further Verified Links

- **Free ISLP textbook & Python labs (Chapters 3 & 6):** [https://www.statlearning.com/](https://www.statlearning.com/)
- **Official `scikit-learn` guide to linear models, Ridge & Lasso:** [https://scikit-learn.org/stable/modules/linear_model.html](https://scikit-learn.org/stable/modules/linear_model.html)
- **Interactive Google ML Crash Course on Linear Regression, Loss & Learning Rate:** [https://developers.google.com/machine-learning/crash-course/linear-regression](https://developers.google.com/machine-learning/crash-course/linear-regression)
- **California Housing dataset documentation in `scikit-learn`:** [https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
