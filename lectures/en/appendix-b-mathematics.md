---
id: "B"
order: 15
act: 5
title: "Mathematical Toolkit"
subtitle: "Introduction and Optional Deep Dive into the Required Mathematics by Lecture Week"
leitfrage: "Which mathematical foundations help you understand machine learning, and in which week do you encounter them first?"
duration: "Reference (~30 min)"
hasSlides: false
status: "ready"
---

## Overview and Relevance

Machine learning can be understood conceptually without dense walls of equations; that is exactly what the core track of this course builds on. However, as soon as you want to understand *why* a gradient descent step moves downhill, *why* missing feature scaling breaks K-Means, *why* rare diseases produce so many false alarms, or *how* attention matrices, big-O complexity, and GRPO advantages interlock mathematically, a small set of recurring mathematical building blocks becomes a remarkably useful toolkit.

This appendix organizes every formula in the course strictly by the **lecture week of its first appearance**. Each formula stands centered on its own and is explained right beneath it using the same two-part structure: first **How the formula computes** (all symbols and calculation steps) and then **Why this exact form?** (the mathematical and practical rationale as well as the limits of alternatives). All symbols follow the binding course notation: $t$ always denotes the time or sequence step, $\tau$ the decision threshold, $\eta$ the learning rate, and $\theta$ the model weights.

| First Week | Core Mathematical Concept | Direct Use in the Course |
|---|---|---|
| **[Week&nbsp;02](/en/02-data-science-fundamentals/)** | Location & spread measures (IQR), correlation, distributions & $p$-value | Exploratory Data Analysis (EDA), outliers, *Anscombe's Quartet* |
| **[Week&nbsp;03](/en/03-unsupervised-learning/)** | Vectors, norms, distances, cosine similarity & silhouette | `StandardScaler`, K-Means, PCA, embeddings |
| **[Week&nbsp;04](/en/04-supervised-learning-regression/)** | Error metrics, $R^2$, derivatives, gradients & matrices | MAE/MSE/RMSE, Gradient Descent, Ridge ($L_2$) & Lasso ($L_1$) |
| **[Week&nbsp;05](/en/05-supervised-learning-classification/)** | Sigmoid, log loss, logarithms, Gini & entropy | Logistic Regression, decision trees, boosting |
| **[Week&nbsp;06](/en/06-model-evaluation/)** | Conditional probability, Bayes' theorem & cost threshold | Base-rate fallacy, confusion matrix, optimal $\tau^*$ |
| **[Week&nbsp;07](/en/07-neural-networks/)** | Chain rule, Softmax & cross-entropy | Backpropagation, MLP layers, activations |
| **[Week&nbsp;08](/en/08-computer-vision-cnn/)** | Discrete 2D convolution & tensor dimensions | `nn.Conv2d`, padding/stride, parameter budgets |
| **[Week&nbsp;09](/en/09-explainable-ai-fairness/)** | Shapley values, Grad-CAM & fairness identity | SHAP, visual heatmaps, impossibility theorem |
| **[Week&nbsp;10](/en/10-sequences-transformers-llms/)** | Information theory, KL divergence, attention & big-O notation | Next-token loss, Self-Attention, temperature, $\mathcal{O}(n^2)$ |
| **[Week&nbsp;11](/en/11-generative-ai-in-practice/)** | Hybrid RAG (RRF), diffusion (DDPM/CFG) & Flow Matching | BM25 + vector search, image diffusion, Rectified Flow |
| **[Week&nbsp;12](/en/12-agentic-ai/)** | Independent success probabilities (`pass@k` vs. `pass^k`) | Agent evals, multi-step reliability |
| **[Week&nbsp;13](/en/13-reinforcement-learning/)** | MDP, Bellman equation, PPO clipping & GRPO advantage | Q-Learning, Policy Gradients, DPO & RLVR |

---

## Week 2: Descriptive Statistics, Correlation & Core Distributions

In [Lecture 02](/en/02-data-science-fundamentals/), we first condense raw tables into a handful of summary statistics. For $n$ measurements $x_1, \dots, x_n$, the following definitions hold:

### Arithmetic Mean vs. Median

$$
\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i
$$

**How the formula computes:** The summation sign $\sum_{i=1}^{n}$ adds up all $n$ individual values $x_1 + x_2 + \dots + x_n$ and divides the sum by the sample size $n$. Geometrically, $\bar{x}$ is the center of mass on which the data points balance.

**Why this exact form?** The mean uses every single measurement with full weight and serves as the foundation for variance, regression, and many statistical tests. That is also its main weakness: a single extreme outlier (such as a billionaire in an income sample) pulls $\bar{x}$ sharply upward. We therefore pair it with the **median** (the middle value of the sorted sequence, or 50th percentile), which depends only on rank order and remains robust on skewed distributions such as incomes or housing prices.

### Sample Variance and Standard Deviation

$$
s^2 = \frac{1}{n - 1} \sum_{i=1}^{n} (x_i - \bar{x})^2, \qquad s = \sqrt{s^2}
$$

**How the formulas compute:** For each point $x_i$, we measure its deviation from the center $(x_i - \bar{x})$, square that difference, sum across all $n$ points, and divide by $n - 1$ (for $n \ge 2$). The standard deviation $s$ then takes the square root of the variance $s^2$.

**Why this exact form?**

1. **Squaring instead of simply summing:** Unsquared deviations $\sum (x_i - \bar{x})$ always equal exactly $0$ by definition because positive and negative deviations cancel out. Squaring makes every term non-negative, penalizes large outliers more heavily, and unlike the absolute value $|x_i - \bar{x}|$, stays smoothly differentiable everywhere (crucial for optimization in Week 4).
2. **Denominator $n - 1$ (*Bessel's correction*):** Because we replace the unknown true population mean $\mu$ with the sample mean $\bar{x}$, the observed data points sit slightly closer on average to $\bar{x}$ than to $\mu$. Dividing by $n$ would systematically underestimate the true spread; dividing by $n - 1$ corrects for losing one *degree of freedom* and makes $s^2$ an unbiased estimator.
3. **Square root $s = \sqrt{s^2}$:** Squaring gives $s^2$ an unintuitive unit (such as $\text{euros}^2$); taking the square root brings us back to the original unit (euros).

### Interquartile Range (IQR)

$$
\text{IQR} = \text{Q75} - \text{Q25}
$$

**How the formula computes:** We sort all measurements in ascending order, determine the lower quartile $\text{Q25}$ (the 25% mark) and the upper quartile $\text{Q75}$ (the 75% mark), and take their difference. The **Interquartile Range (IQR)** measures the exact width of the middle 50% of the data.

**Why this exact form?** Just as the median is the robust counterpart to the mean, the IQR is the **outlier-resistant counterpart** to standard deviation $s$ and total range ($\max - \min$). Because the outermost 25% at both ends are ignored completely, the IQR stays stable under extreme measurement errors or salary spikes and directly powers the classic boxplot outlier rule (values beyond $1.5 \cdot \text{IQR}$ outside the box).

### Pearson Correlation Coefficient $r$

$$
r_{xy} = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2} \cdot \sqrt{\sum_{i=1}^{n} (y_i - \bar{y})^2}} \in [-1, +1]
$$

**How the formula computes:** For each observation $i$, the **numerator** multiplies the deviation in $x$ by the deviation in $y$ (*covariation*): when both values lie above their averages at the same time (plus times plus) or below together (minus times minus), they contribute positively; when they move in opposite directions, they contribute negatively. The **denominator** forms the product of the total spreads of $x$ and $y$.

**Why this exact form?** Without the denominator, the result would depend on measurement units (switching from meters to centimeters would multiply the numerator by 100). Dividing by both spreads makes $r_{xy}$ **scale-invariant and dimensionless** on $[-1, +1]$ ($+1$ = perfect positive line, $-1$ = perfect negative line). Because $r_{xy}$ measures strictly **linear** co-movement, a perfect parabola $y = x^2$ (symmetric around $0$) still produces $r_{xy} = 0$. Furthermore, $r \approx 1$ never proves causation, since a hidden third variable (*confounder*) can drive both quantities together (cf. [Appendix F](/en/appendix-f-research-frontiers/)).

:::vertiefung{title="Foundational Probability Distributions & the p-Value in Hypothesis Testing"}
In [Lecture 02](/en/02-data-science-fundamentals/), you encounter three central distributions that underpin statistical tests and ML loss functions:

#### Normal Distribution $\mathcal{N}(\mu, \sigma^2)$ (continuous, Gaussian bell curve)

$$
f(x) = \frac{1}{\sigma \sqrt{2\pi}} \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right), \qquad \mathbb{E}[X] = \mu, \qquad \text{Var}(X) = \sigma^2
$$

**How the formula computes:** For any value $x \in \mathbb{R}$, $(x - \mu)^2$ measures the squared distance from the mean $\mu$; the minus sign ensures that the density peaks at $x = \mu$ and decays symmetrically to the left and right in a bell shape. The standard deviation $\sigma > 0$ in the denominator $2\sigma^2$ controls the width of the bell, and the prefactor $\frac{1}{\sigma\sqrt{2\pi}}$ normalizes the total area under the curve to exactly $1$ (100%).

**Why this exact form?** By the *Central Limit Theorem*, the sum of many small, independent random influences (measurement errors, biological traits) naturally approaches this exact curve. In machine learning, assuming normally distributed residuals is mathematically equivalent to minimizing MSE (Week 4).

#### Poisson Distribution $\text{Poisson}(\lambda)$ (discrete counts $k \in \{0, 1, 2, \dots\}$)

$$
P(X = k) = \frac{\lambda^k \, e^{-\lambda}}{k!}, \qquad \mathbb{E}[X] = \lambda, \qquad \text{Var}(X) = \lambda
$$

**How the formula computes:** The parameter $\lambda > 0$ is the average number of events in a fixed time or space interval (e.g., hotline calls per minute). As $k$ grows, the numerator $\lambda^k$ rises, yet the factorial $k! = 1 \cdot 2 \cdots k$ in the denominator grows faster than any power and pushes extreme counts rapidly toward zero; the factor $e^{-\lambda}$ normalizes the sum of probabilities over $k = 0, 1, 2, \dots$ to exactly $1$.

**Why this exact form?** It emerges as the exact limit of many rare, mutually independent events occurring at a constant average rate $\lambda$. A hallmark property is that its expectation and variance are identical ($\lambda$).

#### Exponential Distribution $\text{Exp}(\lambda)$ (continuous waiting times $x \ge 0$)

$$
f(x) = \lambda \, e^{-\lambda x}, \qquad \mathbb{E}[X] = \frac{1}{\lambda}, \qquad \text{Var}(X) = \frac{1}{\lambda^2}
$$

**How the formula computes:** The density starts at its maximum value $\lambda > 0$ at waiting time $x = 0$ and decays monotonically as $e^{-\lambda x}$. Doubling the event rate $\lambda$ cuts the average waiting time $\mathbb{E}[X] = 1/\lambda$ in half.

**Why this exact form?** It is the continuous counterpart to the Poisson distribution for the **waiting time until the next event**. Because of the exponential function, it is *memoryless*: how long you have already waited does not change the probability distribution of the remaining wait.

#### Hypothesis Test and $p$-Value

$$
p = P\bigl(|T| \ge |t_{\text{obs}}| \;\big|\; H_0\bigr)
$$

**How the formula computes:** Under the **null hypothesis $H_0$** ("there is no true effect, e.g., $\rho = 0$"), you compute a test statistic $t_{\text{obs}}$ from the sample and ask for the probability that a random variable $T$ under $H_0$ generates a value at least as extreme as your observation.

**Why this exact form?** The $p$-value quantifies how unusual the observed data would be under the chance assumption $H_0$ and guards against jumping to conclusions on tiny samples. Two limitations are essential [@spiegelhalter2019art]: first, $p$ is **not** equal to $P(H_0 \mid \text{data})$ (inverting the conditional probability requires Bayes' theorem from Week 6); second, when $n$ is very large (e.g., 90,000 songs in [Lecture 02](/en/02-data-science-fundamentals/)), even a practically tiny effect becomes highly significant ($p < 0.001$). Always evaluate both statistical significance **and** practical effect size.
:::

---

## Week 3: Vectors, Norms, Distances & Scaling

In [Lecture 03](/en/03-unsupervised-learning/), every observation (customer, song, document) is represented as a **vector** $x = (x_1, \dots, x_p)^\top \in \mathbb{R}^p$ in $p$-dimensional feature space. Stacked row by row, all $n$ observations form the **data matrix** $X \in \mathbb{R}^{n \times p}$.

### Standardization (z-Score)

$$
z_{i,j} = \frac{x_{i,j} - \bar{x}_j}{s_j}
$$

**How the formula computes:** For each column $j$, we first subtract the column mean $\bar{x}_j$ (*centering* to mean $0$) and then divide by the column standard deviation $s_j$ (*scaling* to spread $1$, assuming $s_j > 0$). Intuitively, a value of $z_{i,j} = +2.0$ means: "This observation sits exactly two standard deviations above the average."

**Why this exact form?** Distance-based algorithms (K-Means, k-nearest neighbors, Principal Component Analysis), regularized models, and neural networks compare numeric values directly. If column 1 measures annual income in euros (range 20,000 to 120,000) and column 2 measures age in years (20 to 70), income dominates every distance calculation by over 99.9% and makes age invisible. Converting to z-scores gives both features equal weight. In supervised learning, $\bar{x}_j$ and $s_j$ are strictly estimated **only on the training data** so that no information leaks from the test set (*data leakage*).

### $L_1$ and $L_2$ Norms of a Vector

$$
\|x\|_1 = \sum_{j=1}^{p} |x_j| \quad \text{(Manhattan length)}, \qquad \|x\|_2 = \sqrt{\sum_{j=1}^{p} x_j^2} \quad \text{(Euclidean length)}
$$

**How the formulas compute:** Both norms assign a non-negative length from the origin to a vector $x \in \mathbb{R}^p$. The **$L_1$ norm** sums the absolute values of all coordinates; the **$L_2$ norm** squares each coordinate, sums them, and takes the square root.

**Why this exact form?** Geometrically, the $L_1$ norm measures travel distance along a rectangular street grid (like a taxi in Manhattan), whereas the $L_2$ norm generalizes the Pythagorean theorem to $p$ dimensions and measures straight-line distance. This exact same distinction shapes regularization in Week 4: because $L_2$ penalizes large individual components quadratically, it strongly shrinks outlier weights; because $L_1$ pulls linearly all the way down to zero, it drives unimportant weights to exactly $0$.

### Euclidean Distance

$$
d_2(x, y) = \|x - y\|_2 = \sqrt{\sum_{j=1}^{p} (x_j - y_j)^2}
$$

**How the formula computes:** For each dimension $j$, we take the difference $(x_j - y_j)$ between two data points $x$ and $y$ and compute the $L_2$ norm of that difference vector.

**Why this exact form?** K-Means minimizes the sum of squared Euclidean distances to the cluster centers (*centroids*). For this exact distance metric, the optimal center of a cluster is mathematically the arithmetic mean of its points, which allows Lloyd's algorithm to converge quickly and monotonically downward.

### Dot Product and Cosine Similarity

$$
x^\top y = \sum_{j=1}^{p} x_j y_j, \qquad \cos(\varphi) = \frac{x^\top y}{\|x\|_2 \, \|y\|_2} \in [-1, +1]
$$

**How the formulas compute:** The **dot product** $x^\top y$ multiplies corresponding coordinates of two vectors and sums them: if both point in a similar direction, the result is a large positive number; if they are perpendicular, it equals $0$; if they point in opposite directions, it is negative. **Cosine similarity** divides this dot product by the product of both lengths (for $\|x\|_2, \|y\|_2 > 0$) and returns the exact cosine of the enclosed angle $\varphi$ (also denoted $\theta$ in [Lecture 03](/en/03-unsupervised-learning/); here we use $\varphi$ so $\theta$ stays reserved unambiguously for model weights across this toolkit).

**Why this exact form?** In text embeddings and Retrieval-Augmented Generation (RAG, [Lecture 11](/en/11-generative-ai-in-practice/)), a long article about the same topic as a short paragraph often has larger vector entries and therefore a large Euclidean distance. Because dividing by $\|x\|_2 \|y\|_2$ normalizes both vectors to unit length $1$, only the **thematic direction** (the angle $\varphi$) counts, regardless of document length. *(Note: In [Lecture 03](/en/03-unsupervised-learning/) and [Lecture 11](/en/11-generative-ai-in-practice/), this angle is traditionally written $\theta$; here we use $\varphi$ so that $\theta$ stays unambiguously reserved for model weights throughout this toolkit.)*

### Silhouette Coefficient $s(i)$

$$
s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}} \in [-1, +1]
$$

**How the formula computes:** For each data point $i$, we compute two mean distances (Rousseeuw [@rousseeuw1987silhouettes]): the **intra-cluster distance $a(i)$**, defined as the mean distance to all other points in its own cluster, and the **nearest-cluster distance $b(i)$**, defined as the smallest mean distance to the points of any foreign cluster. We then divide the difference $b(i) - a(i)$ by the larger of the two values $\max\{a(i), b(i)\}$.

**Why this exact form?** The sum of squared errors (SSE) drops mechanically with every extra cluster $k$ and rewards excessive fragmentation. The silhouette coefficient instead weighs **internal compactness** (small $a(i)$) directly against **external separation** (large $b(i)$) and normalizes scale-free onto $[-1, +1]$: values near $+1$ indicate cleanly separated clusters, values near $0$ sit on the boundary, and negative values flag likely misassigned points. *(Limitation: favors compact, spherical clusters such as K-Means over curved shapes such as DBSCAN.)*

:::vertiefung{title="Covariance Matrix and Principal Component Analysis (PCA)"}
The column-centered data matrix $\tilde{X} \in \mathbb{R}^{n \times p}$ has the empirical **covariance matrix**:

$$
\Sigma = \frac{1}{n - 1} \tilde{X}^\top \tilde{X} \in \mathbb{R}^{p \times p}
$$

**How the formula computes:** Each entry $\Sigma_{j,l}$ measures the joint spread of features $j$ and $l$; the main diagonal holds the individual feature variances. Projecting all data onto a unit direction vector $w_k$ ($\|w_k\|_2 = 1$) leaves a projected variance of exactly $w_k^\top \Sigma w_k$.

**Why this exact form?** **Principal Component Analysis (PCA)** (Pearson [@pearson1901pca]) rotates the $p$ original axes so that just a few new axes preserve as much information (variance) of the point cloud as possible. Maximizing $w_k^\top \Sigma w_k$ subject to pairwise orthogonality yields the **eigenvectors** of $\Sigma$ as the exact solution, ordered by descending **eigenvalues** $\lambda_1 \ge \lambda_2 \ge \dots \ge 0$; the share of total variance explained by the $k$-th axis is $\lambda_k / \sum_j \lambda_j$. For a full derivation, see *Mathematics for Machine Learning* [@deisenroth2020mml].
:::

---

## Week 4: Error Metrics, $R^2$, Matrices, Gradients & Regularization

In [Lecture 04](/en/04-supervised-learning-regression/), a linear model predicts $\hat{y} = w^\top x + b$ for a single data point, or $\hat{y} = Xw + b\mathbf{1}$ as a matrix-vector product for all $n$ rows simultaneously. Here $w \in \mathbb{R}^p$ holds the feature weights and $b \in \mathbb{R}$ is the intercept (*bias*).

### Error Metrics (MAE, MSE, RMSE) and Coefficient of Determination ($R^2$, $R^2_{\text{adj}}$)

For true values $y_i$, predictions $\hat{y}_i$, and residuals $e_i = y_i - \hat{y}_i$, we define:

$$
\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} |y_i - \hat{y}_i|, \qquad \text{MSE} = \frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}
$$

$$
R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2} = 1 - \frac{\text{MSE}_{\text{model}}}{\text{MSE}_{\text{baseline}}}, \qquad R^2_{\text{adj}} = 1 - (1 - R^2) \cdot \frac{n - 1}{n - p - 1}
$$

**How the formulas compute:**

- The **Mean Absolute Error (MAE)** averages the absolute distances and directly answers: "By how many euros or units is the model off on average?"
- The **Mean Squared Error (MSE)** squares each individual error and averages it; the **Root Mean Squared Error (RMSE)** takes the square root to return to the original unit.
- The **coefficient of determination $R^2$** divides the sum of squared errors of our model by that of the simplest mean baseline ($\hat{y}_i = \bar{y}$) and subtracts this ratio from $1$. Adjusted $R^2_{\text{adj}}$ (for $n > p + 1$) additionally multiplies the remaining error $(1 - R^2)$ by $\frac{n - 1}{n - p - 1}$.

**Why this exact form?**

1. **MAE vs. MSE/RMSE:** An error of 100 counts ten times as much as an error of 10 in MAE, but **one hundred times** as much in MSE ($100^2 = 10,000$ vs. $10^2 = 100$). Consequently, MAE remains robust to outliers, whereas MSE/RMSE penalize large misses harshly while staying smoothly differentiable everywhere (ideal as a training loss function).
2. **Dimensionless $R^2$:** An RMSE of 500 can be outstanding for house prices and disastrous for daily sales. Normalizing by the mean baseline makes performance comparable across scales: $R^2 = 1.00$ means perfect predictions, $R^2 = 0.00$ means no better than always guessing $\bar{y}$, and on test data $R^2 < 0$ warns that the model is worse than the simple average.
3. **Degrees-of-freedom penalty in $R^2_{\text{adj}}$:** On training data, ordinary $R^2$ can never decrease when you add arbitrary random columns. The factor $\frac{n - 1}{n - p - 1}$ grows with every added feature $p$ and lowers $R^2_{\text{adj}}$ whenever an extra column fails to bring genuine explanatory power.

### Partial Derivative and Gradient

To improve weights automatically, a **loss function** $\mathcal{L}(w, b)$ measures total error (such as $\mathcal{L}_{\text{MSE}}$). The partial derivative $\frac{\partial \mathcal{L}}{\partial w_j}$ measures the slope along a single weight $w_j$ while holding all other weights fixed. The **gradient** collects all $p$ partial derivatives into one vector:

$$
\nabla_w \mathcal{L}(w, b) = \begin{pmatrix} \frac{\partial \mathcal{L}}{\partial w_1} \\ \vdots \\ \frac{\partial \mathcal{L}}{\partial w_p} \end{pmatrix}
$$

**How the formula computes:** Each component $j$ indicates how strongly and with what sign the total error responds when we nudge weight $w_j$ upward by a tiny amount. Taken together, the $p$ entries form a direction vector in $p$-dimensional parameter space.

**Why this exact form?** With millions of parameters, blind trial and error is hopeless. In a single local computation, the gradient supplies exactly two pieces of information: its **direction** points toward the **steepest ascent** of the error surface, and its **magnitude** measures how steep the slope currently is.

### Gradient Descent

$$
w_{\text{new}} = w_{\text{old}} - \eta \, \nabla_w \mathcal{L}(w_{\text{old}}, b_{\text{old}})
$$

**How the formula computes:** We start from the current weight vector $w_{\text{old}}$ and subtract $\eta$ times the gradient (Cauchy [@cauchy1847gradient]; analogously for the bias: $b_{\text{new}} = b_{\text{old}} - \eta \frac{\partial \mathcal{L}}{\partial b}$).

**Why this exact form?** Because $\nabla_w \mathcal{L}$ always points **uphill**, whereas we want to **minimize** the error, the minus sign turns the step deliberately downhill into the valley. The learning rate $\eta > 0$ governs the step size: on a steep slope the algorithm makes large strides, and near the valley floor the gradient shrinks toward zero so motion settles smoothly. Too small an $\eta$ slows convergence; too large an $\eta$ overshoots the minimum and causes the loss to explode.

### Regularization: Ridge ($L_2$) vs. Lasso ($L_1$)

$$
\mathcal{L}_{\text{Ridge}} = \mathcal{L}_{\text{MSE}} + \alpha \|w\|_2^2, \qquad \mathcal{L}_{\text{Lasso}} = \mathcal{L}_{\text{MSE}} + \alpha \|w\|_1
$$

**How the formulas compute:** We add a penalty on the size of the feature weights $w$ to the error function $\mathcal{L}_{\text{MSE}}$ (Ridge after Hoerl & Kennard [@hoerl1970ridge], Lasso after Tibshirani [@tibshirani1996lasso]). The hyperparameter $\alpha \ge 0$ sets the braking strength ($\alpha = 0$ recovers unregularized regression).

**Why this exact form?**

- During *overfitting*, weights often blow up to extreme opposing values just to fit random noise. The penalty enforces small, stable weights. The bias $b$ is intentionally **not** penalized because it only shifts the overall level and does not cause overfitting.
- In **Ridge** ($\sum w_j^2$), the derivative $2\alpha w_j$ shrinks continuously near $0$: very large weights are damped heavily, while small weights are rarely pushed all the way to exactly $0$.
- In **Lasso** ($\sum |w_j|$), the pull toward zero stays constant ($\pm \alpha$) no matter how small a weight already is (geometrically, a diamond with sharp corners on the coordinate axes). Unimportant features therefore land exactly at $w_j = 0$ (*sparsity*, automatic feature selection).

:::vertiefung{title="Matrix Multiplication & Normal Equation at a Glance (Lectures 04, 07 & 10)"}
#### Matrix Multiplication

The product of two matrices $A \in \mathbb{R}^{m \times k}$ and $B \in \mathbb{R}^{k \times n}$ is defined if and only if the **inner dimension $k$ matches**; the result $C = AB$ has shape $(m \times n)$:

$$
C_{i, j} = \sum_{r=1}^{k} A_{i, r} \, B_{r, j}
$$

**How the formula computes:** Each entry $C_{i,j}$ is the dot product of the $i$-th row of $A$ and the $j$-th column of $B$.

**Why this exact form?** Modern GPUs compute millions of such dot products in massive parallel batches. With the single dimension rule $(m \times k) \cdot (k \times n) \to (m \times n)$, you can trace linear layers (`X @ W.T + b`) and Transformer attention (`Q @ K.T`) without shape bugs.

#### Closed-Form Normal Equation (OLS & Ridge)

For linear regression with an augmented design matrix $X$ (first column of ones for the bias), setting the gradient $\nabla_w \mathcal{L} = 0$ gives (left without penalty, right for Ridge from [Lecture 04](/en/04-supervised-learning-regression/)):

$$
\hat{w}_{\text{OLS}} = (X^\top X)^{-1} X^\top y, \qquad \hat{w}_{\text{Ridge}} = \bigl(X^\top X + n\alpha \tilde{I}\bigr)^{-1} X^\top y, \quad \tilde{I} = \mathrm{diag}(0, 1, \dots, 1)
$$

**How the formulas compute:** $X^\top X$ gathers all pairwise feature dot products and $X^\top y$ captures their alignment with the target $y$. The factor $n\alpha$ comes directly from the $\frac{1}{n}$ prefactor in MSE ($\mathcal{L}_{\text{MSE}} = \frac{1}{n}\|y - Xw\|_2^2$), and the leading $0$ on the diagonal of $\tilde{I}$ leaves the bias unpenalized.

**Why this exact form?** It yields the global optimum in a single step without a learning rate. However, when columns are strongly correlated (*multicollinearity*), $X^\top X$ becomes nearly singular and $\hat{w}_{\text{OLS}}$ explodes; adding $n\alpha\tilde{I}$ restores safe invertibility. Because forming and inverting $X^\top X$ costs $\mathcal{O}(np^2 + p^3)$, we switch to Gradient Descent ($\mathcal{O}(np)$ per epoch) when there are many features.
:::

---

## Week 5: Sigmoid, Log Loss, Logarithms, Gini & Entropy

In [Lecture 05](/en/05-supervised-learning-classification/), we no longer predict arbitrary continuous numbers, but class probabilities $\hat{p} \in (0, 1)$ and discrete categories.

### Sigmoid Function and Log-Odds (Logistic Regression)

$$
\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad z = w^\top x + b = \ln\!\left(\frac{\hat{p}}{1 - \hat{p}}\right) \quad \text{(log-odds)}
$$

**How the formulas compute:** A linear score (*logit*) $z = w^\top x + b \in (-\infty, +\infty)$ is passed into the sigmoid function (Cox [@cox1958logistic]):

- For strongly positive $z \to +\infty$, $e^{-z} \to 0$, so $\sigma(z) \to \frac{1}{1 + 0} = 1$.
- For $z = 0$, $e^0 = 1$, giving exactly $\sigma(0) = \frac{1}{1 + 1} = 0.50$ (the 50/50 boundary).
- For strongly negative $z \to -\infty$, $e^{-z} \to +\infty$, so $\sigma(z) \to 0$.

**Why this exact form?** An ordinary regression line $\hat{y} = w^\top x + b$ outputs invalid probabilities such as $-0.4$ or $+1.8$ for extreme inputs. The smooth S-curve squeezes every real number strictly monotonically and differentiably into the open interval $(0, 1)$. At the same time, the inverse formula $z = \ln(\frac{\hat{p}}{1-\hat{p}})$ keeps the weights directly interpretable: each weight $w_j$ shifts the log-odds (*odds* = success probability divided by failure probability) additively.

### Binary Cross-Entropy (Log Loss)

$$
\mathcal{L}_{\text{BCE}}(y, \hat{p}) = \mathcal{L}_{\text{Log}}(y, \hat{p}) = -\Bigl[y \ln(\hat{p}) + (1 - y)\ln(1 - \hat{p})\Bigr]
$$

**How the formula computes:** Because the true label $y$ is only $1$ or $0$, the equation acts like a **binary switch**:

- If the case is positive ($y = 1$), $(1-y)\ln(1-\hat{p})$ drops out completely, leaving $-\ln(\hat{p})$. If the model confidently predicts $\hat{p} = 0.99$, the loss is nearly zero ($-\ln(0.99) \approx 0.01$); if it wrongly claims $\hat{p} = 0.01$, the penalty spikes to $-\ln(0.01) \approx 4.61$ (and diverges to $+\infty$ as $\hat{p} \to 0$).
- If the case is negative ($y = 0$), symmetrically only $-\ln(1 - \hat{p})$ applies, penalizing confident false alarms.

**Why this exact form?** First, applying MSE on top of the S-curve $\sigma(z)$ creates a non-convex error surface with flat plateaus where gradient descent stalls; with log loss, $\mathcal{L}(w, b)$ for logistic regression remains a **smooth, convex bowl** with a unique global optimum. Second, the logarithm punishes overconfident mistakes (99% certain yet wrong) far more harshly than undecided 50/50 estimates and drives well-calibrated probabilities.

### Quick Logarithm Cheat Sheet (for Log Loss & Entropy)

$$
\ln(a \cdot b) = \ln(a) + \ln(b), \qquad \ln\!\left(\frac{a}{b}\right) = \ln(a) - \ln(b), \qquad \log_2(x) = \frac{\ln(x)}{\ln(2)}, \qquad \ln(1) = 0
$$

**How the formulas compute:** Logarithms turn multiplications into additions and divisions into subtractions. The constant factor $\ln(2) \approx 0.693$ converts between the natural logarithm $\ln$ (*nats*) and the base-2 logarithm $\log_2$ (*bits*), and for a certain event $p = 1$ we get $\ln(1) = 0$.

**Why this exact form?** The joint probability of many independent observations is a product $p_1 \cdot p_2 \cdots p_n$. Multiplying just 1,100 probabilities like $0.5$ causes numeric underflow even in 64-bit floating-point arithmetic ($0.5^{1100} \approx 10^{-331} \to 0.0$). Taking the logarithm converts that fragile product into a numerically stable **sum**, while its strict monotonicity leaves the location of the optimum unchanged.

### Impurity Measures for Decision Trees (Gini & Entropy)

For a tree node (*Classification and Regression Trees*, CART [@breiman1984cart]) with class proportions $p_1, \dots, p_K$ ($\sum_{k=1}^{K} p_k = 1$), we define **Gini impurity** and **Shannon entropy** [@shannon1948entropy] (using the convention $0 \log_2 0 = 0$):

$$
G(p) = 1 - \sum_{k=1}^{K} p_k^2, \qquad H(p) = -\sum_{k=1}^{K} p_k \log_2(p_k)
$$

**How the formulas compute:**

- In **Gini**, $\sum p_k^2$ is the probability that two points drawn at random (with replacement) from the node belong to the **same** class; thus $1 - \sum p_k^2$ is directly the **misclassification probability** under random assignment following the node's distribution. For two classes, $G = 0$ at complete purity (100% / 0%) and peaks at $G = 0.50$ under maximum mixing (50% / 50%).
- In **entropy**, $-\log_2(p_k)$ measures the surprise of class $k$ in bits; averaged by class share, $H(p)$ gives the expected number of yes/no questions needed to identify a point's class ($0$ bits when pure, at most $1$ bit at 50% / 50%).

**Why this exact form?** Scoring splits solely by majority-class *accuracy* would make valuable intermediate splits invisible (whenever both child nodes keep the same majority class even though one becomes much purer). Because Gini and entropy form strictly curved (concave) functions, they reward **every** step toward purer subsets. In practice, both yield nearly identical trees; Gini computes slightly faster because it avoids logarithms.

---

## Week 6: Conditional Probability, Bayes' Theorem & Cost Threshold $\tau^*$

In [Lecture 06](/en/06-model-evaluation/), we explain why even an accurate test produces surprisingly many false alarms for rare events and how asymmetric business costs determine the optimal threshold.

### Conditional Probability

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)} \qquad \bigl(P(B) > 0\bigr)
$$

**How the formula computes:** Instead of considering all conceivable cases, we restrict the sample space to the exact subset where $B$ has already occurred (dividing by $P(B)$) and measure the fraction within that subset where $A$ also holds ($P(A \cap B)$).

**Why this exact form?** It re-normalizes the restricted subset $B$ back to 100% and enforces the crucial distinction in conditioning direction: in general, $P(A \mid B) \neq P(B \mid A)$! The probability of testing positive given sickness $P(+ \mid S)$ is completely different from the probability of actually being sick given a positive test $P(S \mid +)$.

### Bayes' Theorem

$$
P(S \mid +) = \frac{P(+ \mid S) \cdot P(S)}{P(+ \mid S)\cdot P(S) + P(+ \mid \neg S)\cdot \bigl(1 - P(S)\bigr)}
$$

**How the formula computes:** It cleanly reverses a conditional probability (Bayes [@bayes1763essay]):

- The **numerator** gives the fraction of all people who are both sick ($P(S)$, *prior / prevalence*) and test positive (*sensitivity* $P(+ \mid S)$), i.e., the *true positives*.
- The **denominator** gives the total probability $P(+)$ of receiving any positive test result: true detections plus false alarms (*false positive rate* $P(+ \mid \neg S)$ times the healthy share $1 - P(S)$).

**Why this exact form?** Only weighting by the base rate $P(S)$ prevents the **base-rate fallacy**. For a test with 99% sensitivity and a 5% false positive rate applied to a rare disease with 1% prevalence ($P(S) = 0.01$), 99% of everyone tested is healthy ($1 - P(S) = 0.99$). Those 5% false alarms hit this huge majority ($0.05 \cdot 0.99 = 0.0495$), producing five times as many false alarms as true detections ($0.99 \cdot 0.01 = 0.0099$). The positive predictive value (*precision*) $P(S \mid +)$ therefore drops to $0.0099 / 0.0594 = 16.7\%$.

### Optimal Decision Threshold $\tau^*$ Under Asymmetric Error Costs

$$
\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}
$$

**How the formula computes:** We divide the cost of a false alarm ($C_{\text{FP}}$) by the sum of false-alarm cost and the cost of a missed positive case ($C_{\text{FN}}$). Given a well-calibrated model probability $\hat{p} = P(Y = 1 \mid x)$, we trigger an alarm precisely when $\hat{p} \ge \tau^*$.

**Why this exact form?** It follows directly from the **cost equilibrium** of both actions:

- **Trigger an alarm ($\hat{y} = 1$):** With probability $1 - \hat{p}$, the case is negative; the expected false-alarm cost is $(1 - \hat{p}) \cdot C_{\text{FP}}$.
- **Do not trigger an alarm ($\hat{y} = 0$):** With probability $\hat{p}$, you miss a true positive case; the expected cost is $\hat{p} \cdot C_{\text{FN}}$.

Raising an alarm is cheaper than looking away precisely when $(1 - \hat{p}) \cdot C_{\text{FP}} \le \hat{p} \cdot C_{\text{FN}}$; solving for $\hat{p}$ produces exactly $\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$. The default threshold $\tau = 0.50$ is optimal only in the symmetric special case $C_{\text{FP}} = C_{\text{FN}}$. In the course example `examples/tabular_autoresearch/`, a missed loan default weighs five times as heavily as an unnecessary review ($C_{\text{FN}} = 5$, $C_{\text{FP}} = 1$), immediately yielding $\tau^* = \frac{1}{1 + 5} = \frac{1}{6} \approx 0.1667$.

---

## Week 7: Chain Rule, Backpropagation & Softmax

### Chain Rule and Backpropagation

When an output quantity $y = f(g(x))$ depends on an input $x$ via an intermediate step $u = g(x)$, **Gottfried Wilhelm Leibniz (1676)** already wrote down the **chain rule** [@leibniz1676chainrule]:

$$
\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx} \qquad \text{or in function notation} \qquad \bigl(f(g(x))\bigr)' = f'(g(x)) \cdot g'(x)
$$

**How the formula computes:** If a small nudge in $x$ scales the intermediate stage $u$ by a factor of $\frac{du}{dx}$ and the outer function amplifies that change by a further factor of $\frac{dy}{du}$, then the overall sensitivity is exactly the **product** of both factors (just like coupled gears in a drivetrain).

**Why this exact form?** A neural network is a deep composition of many such stages. **Backpropagation** (Linnainmaa, master's thesis 1970, published [@linnainmaa1976autodiff]; Werbos [@werbos1974backprop]; Rumelhart et al. [@rumelhart1986backprop]) applies this multiplication systematically **from back to front** and caches intermediate derivatives for reuse. That way, a single backward pass computes millions of weight gradients at once instead of re-evaluating the network separately for every weight.

### Elementary Derivatives and the *Vanishing Gradients* Problem

$$
\text{Linear } (z = wx + b)\text{: } \frac{\partial z}{\partial w} = x,\; \frac{\partial z}{\partial b} = 1,\; \frac{\partial z}{\partial x} = w
$$

$$
\text{ReLU } \bigl(a = \max(0, z)\bigr)\text{: } \frac{da}{dz} = \begin{cases} 1 & \text{for } z > 0 \\ 0 & \text{for } z < 0 \end{cases}, \qquad \text{Sigmoid } \bigl(a = \sigma(z)\bigr)\text{: } \frac{da}{dz} = \sigma(z)\bigl(1 - \sigma(z)\bigr) \in (0,\, 0.25]
$$

**How the formulas compute:** In a linear layer, the gradient for weight $w$ is directly proportional to its input $x$, the gradient for bias $b$ is $1$, and the factor passed backward to the previous layer is $w$. With ReLU, the gradient flows through undamped with factor $1$ for positive values ($z > 0$) and is blocked for negative values ($z < 0$; at $z = 0$, frameworks set the subgradient to $0$). With Sigmoid, $\sigma(z)(1 - \sigma(z))$ reaches its maximum of $0.25$ right at $z = 0$ and falls toward zero in the saturation regions.

**Why this exact form?** Because the chain rule **multiplies** the derivatives of all layers together, the gradient product under Sigmoid across 20 layers shrinks to at most $0.25^{20} \approx 10^{-12}$ (**vanishing gradients**): early layers stop learning. That is precisely why **ReLU** (with constant slope $1$ for $z > 0$) replaced Sigmoid in the hidden layers of deep networks.

### Softmax for $K$ Classes (and Next-Token Prediction)

$$
\text{Softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
$$

**How the formula computes:** Each entry $z_k$ of the raw output score (*logit vector* $z \in \mathbb{R}^K$) is first passed through the exponential function $e^{z_k}$ and then divided by the sum of all $K$ exponentiated scores.

**Why this exact form?** Raw scores $z_k$ can be negative; simply dividing $z_k / \sum z_j$ could yield negative "probabilities" or division by zero. The exponential $e^{z_k}$ guarantees every entry is strictly positive ($> 0$), preserves ranking strictly monotonically, smoothly emphasizes the strongest candidate (*soft max*), and stays differentiable everywhere. Dividing by the total sum guarantees $\sum_{k=1}^K \text{Softmax}(z)_k = 1$ exactly.

---

## Week 8: Discrete 2D Convolution and Output Sizes in CNNs

### Discrete 2D Convolution (`nn.Conv2d`)

For a single-channel image $I \in \mathbb{R}^{H_{\text{in}} \times W_{\text{in}}}$ (padded beforehand with $p$ rows and columns of zeros when padding $p > 0$) and a square filter kernel $K \in \mathbb{R}^{k \times k}$, an `nn.Conv2d` layer in a **Convolutional Neural Network (CNN)** ([Lecture 08](/en/08-computer-vision-cnn/)) computes the shifted dot product at every output position $(r, c)$ (without flipping the kernel in deep learning libraries, so formally **2D cross-correlation**):

$$
Z_{r, c} = b + \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} I_{\,r \cdot s + u,\, c \cdot s + v} \cdot K_{u, v}
$$

**How the formula computes:** The $k \times k$ filter kernel $K$ (local indices $u, v \in \{0, \dots, k-1\}$) is placed with *stride* $s$ at image position $(r \cdot s,\, c \cdot s)$, multiplied pixel by pixel with the underlying image patch, summed, and shifted by the learnable *bias* $b$. When the local image pattern matches the filter (e.g., an edge), $Z_{r,c}$ becomes large.

**Why this exact form?** A fully connected MLP would need over 150 million weights in its very first layer for a $224 \times 224$ color image and would have to relearn an edge from scratch if it moved from the top left to the bottom right. Because the same small $3 \times 3$ filter slides across the entire image (*weight sharing*), the parameter budget drops by orders of magnitude and the network detects patterns regardless of position (*translation equivariance*).

### Spatial Output Size and Parameter Budget

Given input dimensions $H_{\text{in}} \times W_{\text{in}}$, kernel size $k$, zero *padding* $p$, stride $s$, and $C_{\text{in}}$ input and $C_{\text{out}}$ output channels (with `bias=True`):

$$
H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1, \qquad \text{Parameter count (}\texttt{nn.Conv2d}\text{): } \bigl(C_{\text{in}} \cdot k^2 + 1\bigr) \cdot C_{\text{out}}
$$

**How the formulas compute:**

- **Output height $H_{\text{out}}$:** Adding a border of $p$ zero rows at the top and bottom increases the height to $H_{\text{in}} + 2p$. Since the filter itself spans $k$ pixels, $H_{\text{in}} + 2p - k$ pixels remain to slide across after the first placement; at stride $s$, $\lfloor (H_{\text{in}} + 2p - k)/s \rfloor$ steps fit, plus $1$ for the starting position (identical for $W_{\text{out}}$).
- **Parameter count:** Each of the $C_{\text{out}}$ output filters looks simultaneously through all $C_{\text{in}}$ input channels (e.g., red, green, blue) and therefore holds $C_{\text{in}} \cdot k^2$ weights plus $1$ bias term.

**Why this exact form?** $H_{\text{out}}$ lets you size every CNN architecture accurately ahead of time (for instance, a $3 \times 3$ filter with $p = 1, s = 1$ preserves the exact input size because $2 \cdot 1 - 3 = -1$ cancels $+1$). Meanwhile, the parameter formula reveals the secret behind CNN efficiency: the image resolution $H_{\text{in}} \times W_{\text{in}}$ does not even appear in it!

---

## Week 9: Shapley Formula, Grad-CAM & the Fairness Impossibility Theorem

### Shapley Value (SHAP)

For a set $P = \{1, \dots, p\}$ of features, the **Shapley value** (Shapley [@shapley1953value]; *SHapley Additive exPlanations*, SHAP, Lundberg & Lee [@lundberg2017shap]) computes the fair contribution $\phi_j(x)$ of feature $j$:

$$
\phi_j(x) = \sum_{S \subseteq P \setminus \{j\}} \frac{|S|!\,(p - |S| - 1)!}{p!}\,\Bigl(v\bigl(S \cup \{j\}\bigr) - v(S)\Bigr), \qquad f(x) = \phi_0 + \sum_{j=1}^{p} \phi_j(x)
$$

**How the formulas compute:** The difference $v(S \cup \{j\}) - v(S)$ measures the pure **marginal contribution** triggered when feature $j$ joins an existing group of features (*coalition*) $S$ (where $v(S)$ is the expected model output given $S$). The weight $\frac{|S|!\,(p - |S| - 1)!}{p!}$ is the exact fraction among all $p!$ possible arrival orderings in which the $|S|$ features of $S$ appear first (in $|S|!$ ways), followed by $j$, and then the remaining $p - |S| - 1$ features.

**Why this exact form?** When features are correlated, a feature's apparent contribution depends heavily on the order in which features are inspected. Only the exact average over all $p!$ orderings simultaneously satisfies all four game-theoretic fairness axioms, especially the **local efficiency (additivity) guarantee** on the right: starting from the base value $\phi_0 = \mathbb{E}[f(X)]$ (average prediction), the $\phi_j(x)$ decompose the specific individual prediction $f(x)$ completely with zero remainder. Because the sum traverses $2^{p-1}$ subsets per feature ($2^p$ coalitions in total), practice relies on fast tree-specific algorithms such as `TreeSHAP` ([Lecture 09](/en/09-explainable-ai-fairness/)).

### Grad-CAM (*Gradient-weighted Class Activation Mapping*)

For a target class $c$ (pre-Softmax logit $y^c$) and the $K$ spatial feature maps $A^k \in \mathbb{R}^{U \times V}$ of the last convolutional layer (Selvaraju et al. [@selvaraju2017gradcam]):

$$
\alpha_k^c = \frac{1}{U \cdot V} \sum_{u=1}^{U} \sum_{v=1}^{V} \frac{\partial y^c}{\partial A_{u,v}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_{k=1}^{K} \alpha_k^c \, A^k\right)
$$

**How the formulas compute:** On the left, $\alpha_k^c$ averages the gradient of target class $c$ across all $U \cdot V$ spatial positions of feature map $A^k$ (*global average pooling* of gradients): a large positive $\alpha_k^c$ indicates that map $k$ argues strongly for class $c$. On the right, all $K$ maps are combined using their weights $\alpha_k^c$ and filtered through $\text{ReLU}(\cdot) = \max(0, \cdot)$.

**Why this exact form?** Early CNN layers capture only edges without object-level meaning, whereas fully connected layers discard all spatial layout; the final convolutional layer is the unique spot that unites high-level semantics (e.g., "parasite") with preserved 2D geometry. The `ReLU` cutoff deliberately suppresses negative regions supporting *other* classes, producing a heatmap strictly of positive evidence *for* class $c$.

### Identity Behind the Fairness Impossibility Theorem

Between base rate $\pi = P(Y = 1) \in (0, 1)$, false positive rate $\text{FPR}$, true positive rate $\text{TPR}$, and positive predictive value $\text{PPV} = P(Y = 1 \mid \hat{Y} = 1) > 0$ (at threshold $\tau$), the following exact algebraic identity holds (Chouldechova [@chouldechova2017fair]):

$$
\text{FPR} = \frac{\pi}{1 - \pi} \cdot \frac{1 - \text{PPV}}{\text{PPV}} \cdot \text{TPR}
$$

**How the formula computes:** It follows purely by rearranging confusion-matrix definitions ($\text{FP}/\text{TP} = (1-\text{PPV})/\text{PPV}$). The false positive rate is necessarily the product of three factors: the **group base-rate odds** $\frac{\pi}{1-\pi}$, the **error-to-hit ratio** of positive alerts $\frac{1-\text{PPV}}{\text{PPV}}$, and the **detection rate** $\text{TPR}$.

**Why this exact form?** This single line proves the fairness impossibility theorem: whenever two groups $A$ and $B$ have different real-world base rates ($\pi_A \neq \pi_B$) and the classifier is not error-free ($\text{PPV} < 1$), enforcing equal calibration ($\text{PPV}_A = \text{PPV}_B$) and equal detection rate ($\text{TPR}_A = \text{TPR}_B$) at the same time necessarily produces unequal false positive rates ($\text{FPR}_A \neq \text{FPR}_B$), because $\frac{\pi_A}{1-\pi_A} \neq \frac{\pi_B}{1-\pi_B}$. Fairness trade-offs therefore cannot be "coded away"; they require a deliberate domain and societal decision.

---

## Week 10: Information Theory, Attention & Big-O Notation

In [Lecture 10](/en/10-sequences-transformers-llms/), three mathematical tools tie **Large Language Models (LLMs)** directly to the core thesis of the course (compression) and to their real compute bottlenecks.

### Entropy, Cross-Entropy, and KL Divergence

For a true discrete distribution $P$ and a model distribution $Q$ over vocabulary $\mathcal{V}$, the following relations hold (Shannon [@shannon1948entropy]; Kullback & Leibler [@kullback1951kl]):

$$
H(P) = -\sum_{v \in \mathcal{V}} P(v) \log P(v)
$$

$$
H(P, Q) = -\sum_{v \in \mathcal{V}} P(v) \log Q(v) = H(P) + D_{\text{KL}}(P \,\|\, Q)
$$

$$
D_{\text{KL}}(P \,\|\, Q) = \sum_{v \in \mathcal{V}} P(v) \log \frac{P(v)}{Q(v)} \ge 0
$$

**How the formulas compute:**

- **Entropy $H(P)$:** The term $-\log P(v)$ is the **surprise** (information content) of token $v$ ($\log_2$ yields bits as in [Lecture 10](/en/10-sequences-transformers-llms/), while the natural logarithm $\ln$ yields nats as in PyTorch). A nearly certain word ($P(v) = 0.99$) needs a tiny code, whereas a rare word ($P(v) = 0.001$) needs many bits. $H(P)$ averages these minimum required code lengths weighted by $P(v)$.
- **Cross-entropy $H(P, Q)$:** The weights $P(v)$ come from the true world, while the code lengths $-\log Q(v)$ come from our model's estimated probabilities $Q$.
- **Kullback-Leibler divergence $D_{\text{KL}}(P \| Q)$:** It is exactly the difference $H(P, Q) - H(P)$, i.e., the **extra wasted bits** caused by mismatch between $Q$ and $P$. Only under exact agreement ($Q = P$) do we have $\log(P(v)/Q(v)) = \log(1) = 0$ and thus $D_{\text{KL}} = 0$. It is asymmetric ($D_{\text{KL}}(P \| Q) \neq D_{\text{KL}}(Q \| P)$).

**Why this exact form?** Because true language entropy $H(P)$ is a fixed constant of the world, **next-token pre-training** (cross-entropy loss) mathematically minimizes the exact KL divergence $D_{\text{KL}}(P \| Q)$ and aligns the language model as closely as possible with real language (compression = generalization). In [Lecture 13](/en/13-reinforcement-learning/), the very same formula returns as a "rubber band" $\beta \cdot D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$ so that a model does not forget its language knowledge during **Reinforcement Learning from Human Feedback (RLHF)** or GRPO.

### Scaled Dot-Product Self-Attention & Temperature

For an input sequence of $n$ token vectors $X \in \mathbb{R}^{n \times d_{\text{model}}}$, each attention head produces three linear projections $Q = X W_Q$ (*Query*), $K = X W_K$ (*Key*), and $V = X W_V$ (*Value*, each $\in \mathbb{R}^{n \times d_k}$) and computes (Vaswani et al. [@vaswani2017attention]):

$$
\text{Attention}(Q, K, V) = \text{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V
$$

**How the formula computes:**

1. **Similarity matrix $Q K^\top \in \mathbb{R}^{n \times n}$:** Each row of $Q$ (a token's search query) takes the dot product with every column of $K^\top$ (what all other tokens offer). Entry $(i, j)$ measures how strongly token $i$ attends to token $j$.
2. **Scaling $/\,\sqrt{d_k}$:** Divides all raw scores by the square root of the head dimension $d_k$.
3. **Causal mask $+ M$:** Adds the $n \times n$ mask matrix $M$ to block future tokens in decoder LLMs.
4. **$\text{Softmax}(\dots) \cdot V$:** Softmax normalizes each row into positive percentage weights summing to $1$; multiplying by $V$ blends the matching content vectors together.

**Why this exact form?** Computing $X X^\top$ directly would force similarity to be symmetric, causing most words to attend most strongly to themselves. Only the three separate learned projections $Q, K, V$ allow asymmetric relationships (for example, a pronoun sends a query searching for a matching noun via keys and retrieves its contextual meaning via values).

:::vertiefung{title="Why Scaling by √dₖ, the Causal Mask M, and Temperature T Are Necessary"}
- **Scaling by $\sqrt{d_k}$:** If the components of $q$ and $k$ are independent with mean $0$ and variance $1$, the variance of the dot product $q^\top k = \sum_{r=1}^{d_k} q_r k_r$ grows linearly to $d_k$ (and its standard deviation to $\sqrt{d_k}$). For large head dimensions (e.g., $d_k = 128$), large raw scores would push Softmax into saturated $0/1$ regions with vanishing gradients; dividing by $\sqrt{d_k}$ brings the variance right back to $1$.
- **Causal mask $M_{i,j} = -\infty$ for $j > i$:** During training, the decoder sees the entire sentence in parallel, yet at position $i$ it must never peek at later positions $j > i$. Because $e^{-\infty} = 0$, adding $-\infty$ before Softmax forces every future weight to exactly $0$.
- **Temperature scaling $T > 0$ during sampling:** Before Softmax, the LLM divides all logits by $T$: $P_T(v) = \text{Softmax}(z / T)_v$. As $T \to 0^+$, $z/T$ magnifies even tiny leads so all probability mass collapses onto the single most likely token (*greedy decoding*); for $T > 1$, gaps shrink and the distribution becomes flatter and more creative.
:::

### Big-O / Landau Notation (Asymptotic Complexity)

To compare runtime and memory usage of algorithms independently of specific hardware, computer science uses **big-O (Landau) notation** ($\mathcal{O}$, after Bachmann and Landau in the modern computer-science convention of Knuth [@knuth1976bigomicron]):

$$
f(n) = \mathcal{O}\bigl(g(n)\bigr) \quad \Longleftrightarrow \quad \exists\, c > 0,\; n_0 \in \mathbb{N} \text{ such that } 0 \le f(n) \le c \cdot g(n) \text{ for all } n \ge n_0
$$

**How the formula computes:** A function $f(n)$ (such as the exact number of compute steps at input length $n$) belongs to $\mathcal{O}(g(n))$ if there exist a constant $c > 0$ and a threshold size $n_0$ such that from $n_0$ onward, $f(n)$ **never grows faster** than $c \cdot g(n)$. For example, an algorithm with exactly $3n^2 + 50n + 12$ operations falls cleanly into $\mathcal{O}(n^2)$, because for large $n$ the quadratic term $n^2$ dominates all others.

**Why this exact form?** A faster computer may cut the constant factor $c$ in half, yet changes nothing about **how steeply cost explodes as inputs scale**. Expanding a context window 100-fold from 1,000 to 100,000 tokens costs 100 times as much at $\mathcal{O}(n)$, but **10,000 times** as much at $\mathcal{O}(n^2)$; no hardware constant can permanently offset a worse growth order. At the same time, $\mathcal{O}(\cdot)$ hides constant factors and **hardware parallelism**: during training, Transformers beat serial $\mathcal{O}(n)$ RNNs despite $\mathcal{O}(n^2)$ operations because they process all $n$ positions in parallel on GPUs (sequential depth $\mathcal{O}(1)$); during **inference** on very long texts, however, they still pay the full quadratic price $\mathcal{O}(n^2)$ ([Lecture 10](/en/10-sequences-transformers-llms/)).

| Complexity Class | Meaning | Effect of Doubling ($n \to 2n$) | Concrete Use in the Course |
|---|---|---|---|
| **$\mathcal{O}(1)$** | Constant (independent of $n$) | $1\times$ (stays the same) | Inference state memory of an RNN/LSTM; sequential training depth of a Transformer ([Lec&nbsp;10](/en/10-sequences-transformers-llms/)) |
| **$\mathcal{O}(\log n)$** | Logarithmic | $+1$ extra step | Binary search; path length in a balanced decision tree ([Lec&nbsp;05](/en/05-supervised-learning-classification/)) |
| **$\mathcal{O}(n)$** | Linear | $2\times$ (twice as much) | RNN/LSTM inference runtime; growing KV cache memory in a Transformer ([Lec&nbsp;10](/en/10-sequences-transformers-llms/)); one Gradient Descent epoch ($\mathcal{O}(np)$, [Lec&nbsp;04](/en/04-supervised-learning-regression/)) |
| **$\mathcal{O}(n \log n)$** | Quasilinear | just above $2\times$ | Sorting feature values when building classical decision trees |
| **$\mathcal{O}(n^2)$** | Quadratic | **$4\times$** (four times as much) | Self-Attention matrix $Q K^\top$ at sequence length $n$ ([Lec&nbsp;10](/en/10-sequences-transformers-llms/)); unpruned multi-turn agent token costs ($\propto k^2$, [Lec&nbsp;12](/en/12-agentic-ai/)) |
| **$\mathcal{O}(2^p)$** | Exponential | already doubles at **$p \to p + 1$** | Exact Shapley values across all $2^p$ feature subsets ([Lec&nbsp;09](/en/09-explainable-ai-fairness/)); motivates fast approximations like `TreeSHAP` |

---

## Week 11: Hybrid RAG (RRF), Diffusion & Flow Matching

In [Lecture 11](/en/11-generative-ai-in-practice/), three compact mathematical building blocks join text language models: rank fusion in hybrid retrieval and the equations behind modern diffusion and flow-matching image generators.

### Reciprocal Rank Fusion (RRF)

$$
\text{RRF}(d) = \frac{1}{k + r_{\text{BM25}}(d)} + \frac{1}{k + r_{\text{vector}}(d)} \qquad (\text{typically } k = 60)
$$

**How the formula computes:** A document or text chunk $d$ receives rank $r_{\text{BM25}}(d) \in \{1, 2, \dots\}$ in lexical keyword search (BM25 [@robertson2009bm25]) and rank $r_{\text{vector}}(d)$ in semantic vector search. Both reciprocals $\frac{1}{k + r}$ are summed (Cormack et al. [@cormack2009rrf]); documents ranking near the top in *both* retrievers collect the highest combined score.

**Why this exact form?** BM25 scores (unbounded positive numbers) and cosine similarities (in $[-1, +1]$) live on completely incompatible scales and cannot simply be added. Because RRF uses only **ranks** instead of raw scores, fusion is immediately scale-free and robust. The smoothing constant $k = 60$ prevents a single rank-1 outlier from dominating the combined list on its own ($1/61$ vs. $1/62$ instead of $1/1$ vs. $1/2$).

### Diffusion Forward Process (DDPM) and Classifier-Free Guidance (CFG)

$$
z_t = \sqrt{\bar{\alpha}_t}\,z_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)
$$

$$
\hat{\varepsilon}_{\text{CFG}} = \hat{\varepsilon}_{\varnothing} + w \cdot \bigl(\hat{\varepsilon}_c - \hat{\varepsilon}_{\varnothing}\bigr)
$$

**How the formulas compute:**

- **Forward process (DDPM, Ho et al. [@ho2020ddpm]):** Starting from a clean image latent $z_0$ and standard Gaussian noise $\varepsilon$, the cumulative signal share $\bar{\alpha}_t \in (0, 1]$ produces the noisy state $z_t$ directly at any timestep $t$. As $t \to 0$, $\bar{\alpha}_t \to 1$ ($z_t \approx z_0$); for large $t$, $\bar{\alpha}_t \to 0$ ($z_t \approx \varepsilon$, pure noise). The denoiser network $\varepsilon_\theta(z_t, t)$ learns to predict the mixed-in $\varepsilon$ via MSE $\|\varepsilon - \hat{\varepsilon}_\theta\|_2^2$.
- **Classifier-Free Guidance (CFG, Ho & Salimans [@ho2022cfg]):** During image generation, the network estimates noise twice per step: once *without* a prompt ($\hat{\varepsilon}_{\varnothing}$) and once *with* the text condition $c$ ($\hat{\varepsilon}_c$). The difference $(\hat{\varepsilon}_c - \hat{\varepsilon}_{\varnothing})$ points directly in the prompt direction and is amplified by factor $w > 1$ (typically $w \approx 5\text{–}7$ for image diffusion).

**Why this exact form?** Because a sum of independent Gaussians is again Gaussian, the closed-form formula $z_t$ allows **training in a single direct jump** to any $t$ (without sequentially noising through 1,000 steps first); the square roots $\sqrt{\bar{\alpha}_t}$ and $\sqrt{1 - \bar{\alpha}_t}$ keep total variance constant ($(\sqrt{\bar{\alpha}_t})^2 + (\sqrt{1-\bar{\alpha}_t})^2 = 1$). CFG strengthens prompt adherence without a separate classifier network; if $w$ is set too high (e.g., $w > 12$), however, extrapolation overshoots and produces oversaturated artifacts.

### Flow Matching and Rectified Flow

$$
z_t = (1 - t)\,z_0 + t\,\varepsilon \quad \Longrightarrow \quad v = \frac{\mathrm{d}z_t}{\mathrm{d}t} = \varepsilon - z_0
$$

**How the formula computes:** Instead of curved square-root schedules, **Flow Matching / Rectified Flow** (Lipman et al. [@lipman2023flow]; Liu et al. [@liu2023rectifiedflow]) connects the clean image $z_0$ (at $t = 0$) and pure noise $\varepsilon$ (at $t = 1$) along a **straight line** $(1 - t)z_0 + t\varepsilon$. Differentiating with respect to $t$ yields the constant target velocity field $v = \varepsilon - z_0$, which the network learns to predict directly.

**Why this exact form?** Curved DDPM trajectories require many tiny corrective steps during generation so the sampler does not drift off the curve. Along nearly straight paths, the direction $v$ stays almost constant from start to finish, allowing modern image models (such as Flux or Stable Diffusion 3) to generate sharp images in very few inference steps.

---

## Week 12: Multi-Step Agent Reliability (`pass@k` vs. `pass^k`)

In [Lecture 12](/en/12-agentic-ai/) (and in greater depth in [Appendix E2](/en/appendix-e2-productionalizing-agents/)), we evaluate stochastic agents across $k$ independent repetitions of the same task [@anthropic2026evals].

### Success Probability: `pass@k` vs. `pass^k`

If a single run succeeds with probability $p \in [0, 1]$, we distinguish two complementary reliability metrics:

$$
\text{pass@}k = 1 - (1 - p)^k \quad \text{(at least 1 success in } k \text{ trials)}, \qquad \text{pass}^k = p^k \quad \text{(all } k \text{ trials error-free)}
$$

**How the formulas compute:**

- **`pass@k` (complement rule):** A single run fails with probability $1 - p$. Across $k$ independent runs, *all* $k$ trials fail together with probability $(1 - p)^k$. The complement $1 - (1 - p)^k$ is the exact probability of at least one success (at $p = 0.85$ and $k = 3$, already $1 - 0.15^3 = 99.7\%$).
- **`pass^k` (product rule):** If all $k$ executions in a row must succeed without a single failure, the individual probabilities multiply directly to $p \cdot p \cdots p = p^k$ (at $p = 0.85$, `pass^3` drops to 61.4% and `pass^5` to 44.4%).

**Why this exact form?** `pass@k` applies only when a human or an automated compiler picks the one working output out of several attempts (such as code suggestions). In production customer-facing systems or autonomous workflows, however, the agent must work reliably **every single time**: only `pass^k` reveals why even an 85% agent is unusable in production without hard code guardrails.

---

## Week 13: Markov Decision Processes, Bellman Equation, PPO & GRPO

In [Lecture 13](/en/13-reinforcement-learning/), an agent learns by interacting with an environment modeled as a **Markov Decision Process (MDP)** $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ (Bellman [@bellman1957dp]; Sutton & Barto [@sutton2018rl]), consisting of state space $\mathcal{S}$, action space $\mathcal{A}$, transition probabilities $P$, reward function $R$, and discount factor $\gamma$.

### Discounted Return ($G_t$)

$$
G_t = \sum_{k=0}^{\infty} \gamma^k \, R_{t+k+1} \qquad \Bigl(\text{for finite episodes up to step } T\text{: } G_t = \sum_{k=0}^{T - t - 1} \gamma^k \, R_{t+k+1}\Bigr)
$$

**How the formula computes:** Starting at timestep $t$, we sum the immediate next reward $R_{t+1}$ (weighted by $\gamma^0 = 1$), the following one weighted by $\gamma^1$, the one after that by $\gamma^2$, and so on.

**Why this exact form?** First, $\gamma \in [0, 1)$ prevents the sum from diverging to infinity on ongoing tasks (the geometric series stays finite). Second, $\gamma$ controls the planning horizon: at $\gamma = 0$, only the immediate reward counts (*myopic*); near $\gamma = 0.99$, the agent accepts short-term detours (e.g., taking a running start before an obstacle) to earn larger rewards later.

### Bellman Optimality Equation and Q-Learning

$$
Q^*(s, a) = \mathbb{E}\!\left[R_{t+1} + \gamma \max_{a' \in \mathcal{A}} Q^*(S_{t+1}, a') \,\middle|\, S_t = s, A_t = a\right]
$$

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \cdot \underbrace{\Bigl(r + \gamma \max_{a'} Q(s', a') - Q(s, a)\Bigr)}_{\text{TD error } \delta_t}
$$

**How the formulas compute:** The upper **Bellman equation** recursively decomposes the optimal long-term value $Q^*(s, a)$ of taking action $a$ in state $s$ into two pieces: the expected immediate reward $R_{t+1}$ plus the best value $\max_{a'} Q^*(S_{t+1}, a')$ achievable from the next state $S_{t+1}$, discounted by $\gamma$. The lower **Q-Learning update** (Watkins & Dayan [@watkins1992qlearning]) takes a real transition $(s, a \to r, s')$, compares the current estimate $Q(s, a)$ with the new target estimate $r + \gamma \max_{a'} Q(s', a')$ (*temporal-difference error* $\delta_t$), and nudges $Q(s, a)$ toward reality with step size $\alpha \in (0, 1]$.

**Why this exact form?** Rather than simulating every possible future trajectory to the end of the game or knowing the world's transition physics $P$, the recursive Bellman decomposition lets a single real experience step deliver a useful update: if the outcome beat expectations ($\delta_t > 0$), $Q(s, a)$ rises; if it fell short ($\delta_t < 0$), $Q(s, a)$ drops.

### Proximal Policy Optimization (PPO Clipping)

$$
L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \Bigl[\min\!\bigl(r_t(\theta)\hat{A}_t,\; \text{clip}\bigl(r_t(\theta),\, 1 - \varepsilon,\, 1 + \varepsilon\bigr)\hat{A}_t\bigr)\Bigr], \qquad r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}
$$

**How the formula computes:** Instead of maintaining a value table, **PPO** (Schulman et al. [@schulman2017ppo]) optimizes the policy $\pi_\theta(a \mid s)$ directly. The probability ratio $r_t(\theta)$ measures by what factor the new policy makes action $a_t$ more likely ($r_t > 1$) or less likely ($r_t < 1$) than the old one. The *advantage* $\hat{A}_t$ indicates whether the action turned out better ($\hat{A}_t > 0$) or worse ($\hat{A}_t < 0$) than average. The function $\text{clip}(\cdot, 1 - \varepsilon, 1 + \varepsilon)$ (typically $\varepsilon = 0.2$) confines $r_t(\theta)$ to the corridor $[0.8,\, 1.2]$.

**Why this exact form?** In reinforcement learning, the policy collects its own training data. One oversized update can plunge it into a catastrophic region where it experiences only bad data and never recovers. The conservative $\min(\cdot)$ caps any incentive to push the policy beyond $[1 - \varepsilon, 1 + \varepsilon]$ in a single update, while leaving harmful moves in the wrong direction unclipped so the optimizer corrects them immediately.

### Group Relative Policy Optimization (GRPO Group Advantage)

$$
A_i = \frac{r_i - \mu_r}{\sigma_r + \varepsilon} \qquad \text{with } \quad \mu_r = \text{mean}(r_1, \dots, r_G), \quad \sigma_r = \text{std}(r_1, \dots, r_G)
$$

**How the formula computes:** For the same prompt, **GRPO** (Shao et al. [@shao2024deepseekmath]) has the language model generate a group of $G$ full completions $\{o_1, \dots, o_G\}$, scores each completion with a deterministic verifier to obtain $\{r_1, \dots, r_G\}$, and computes the exact **z-score from Week 3** within that group. Completions above the group mean $\mu_r$ receive $A_i > 0$ (reinforced), while weaker completions receive $A_i < 0$ (suppressed), always tethered by the KL penalty toward the reference policy $\pi_{\text{ref}}$. The tiny constant $\varepsilon > 0$ (e.g., $10^{-8}$, distinct from PPO's clipping $\varepsilon \approx 0.2$) prevents division by zero.

**Why this exact form?** Classic PPO requires a second neural network nearly as large as the language model itself (the *critic*) just to estimate the expected baseline value of a state. GRPO replaces that entire critic network with the empirical group mean $\mu_r$ across $G$ parallel completions, cutting GPU memory requirements in half. At the same time, the formula exposes the **GRPO zero-variance trap**: if a prompt is too easy or too hard so that all $G$ completions are simultaneously right or simultaneously wrong, then $r_i = \mu_r$ and $\sigma_r = 0$, giving $A_i = 0$ for every $i$; the group produces zero learning signal.

---

## References and Further Reading

### References

<!-- bibliography -->

### Verified Open-Access Learning Resources for Math in ML

- **Deisenroth, Faisal & Ong: *Mathematics for Machine Learning* (Open-Access PDF):** The globally trusted companion covering linear algebra, calculus, probability, and optimization with direct ties to ML algorithms: [mml-book.com](https://mml-book.com/) [@deisenroth2020mml].
- **3Blue1Brown: *Essence of Linear Algebra* & *Essence of Calculus* (YouTube / Website):** Visually outstanding intuition for vectors, matrices, eigenvalues, derivatives, and Bayes' theorem: [3blue1brown.com](https://www.3blue1brown.com/).
- **Seeing Theory (Brown University):** Interactive web visualizations for conditional probability, distributions, and statistical inference: [seeing-theory.brown.edu](https://seeing-theory.brown.edu/).
- **Khan Academy (Statistics & Linear Algebra):** Free, bite-sized practice exercises for targeted refreshers on specific gaps: [khanacademy.org](https://www.khanacademy.org/).
