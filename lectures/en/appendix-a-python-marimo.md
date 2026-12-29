---
id: "A"
order: 14
act: 5
title: "Overview: Programming and Development Environment"
subtitle: "Python, uv, Google Colab, Jupyter & Marimo for a Fast Hands-On Start"
leitfrage: "How do you read, run, and reproduce Python code, Google Colab notebooks, and interactive Marimo labs reliably throughout this course?"
duration: "Reference (~15–20 min)"
hasSlides: false
status: "ready"
---

## Overview and Relevance

You need **no prior programming experience** for this course. At the same time, basic Python reading fluency helps tremendously, because every lecture comes with short code snippets, interactive browser labs, and runnable exercise notebooks. This appendix serves as a compact quickstart (~15 to 20 minutes of reading) and a reference across all four parts of the course (**Part I** through **Part IV**):

- **Section 1 (Getting started with no prerequisites):** The four working environments used in this course (browser labs, Google Colab, local Jupyter, and Marimo) plus reproducible Python environments with **`uv`**.
- **Section 2 (Reading Python in 5 minutes):** Variables, lists, dictionaries, loops, functions, and *list comprehensions* condensed so you can immediately read every code snippet in the book.
- **Section 3 (The Data Science & ML stack):** The five core libraries **NumPy**, **pandas**, **Matplotlib**, **scikit-learn**, and **PyTorch** (including the course-wide 3-tier device selection `cuda → mps → cpu`).
- **Section 4 (Deep dive & verified open-access resources):** Reproducibility, common beginner pitfalls, and freely accessible standard references.

---

## 1. Your Four Working Environments: Browser, Colab, Jupyter & Marimo

You do not need to install everything locally right away. Simply pick the option that fits your current task:

| Environment | When to Use? | Installation Needed? | Course Files |
|---|---|---|---|
| **Marimo in the Webbook (WebAssembly, WASM)** | Concept sliders, visualizations, interactive labs directly inside each chapter | **No** (runs right in the browser) | All embedded labs (Lec&nbsp;01–13) |
| **Google Colab** | Exercise and solution notebooks (`.ipynb`), including a free cloud GPU | **No** (just a Google account in the browser) | `notebooks/en/exercises/*.ipynb` & `notebooks/en/solutions/*.ipynb` (Lec&nbsp;02–13 & E1) |
| **Local with `uv` + Jupyter** | Your own experiments, data privacy (local data), term project, agents | One-time `uv` install (~2&nbsp;min) | Full repository, `examples/` |
| **Local with `uv run marimo`** | Interactive reactive Python notebooks without hidden cell state | One-time `uv` install | `notebooks/en/marimo/*.py` |

### Why This Course Uses `uv` Instead of Raw Individual Installs

A classic frustration in Python projects is *"It worked on my laptop yesterday"*: mismatched Python versions and library conflicts ruin reproducible results. The modern package and project manager **`uv`** (developed by Astral, written in Rust) solves this problem in seconds:

1. **`pyproject.toml`** declares which Python version and libraries a project requires.
2. **`uv.lock`** freezes the exact tested versions of all dependencies.
3. **`uv sync`** automatically builds an isolated virtual environment (`.venv`) matching that lockfile without cluttering your operating system.
4. **`uv run ...`** executes scripts or notebooks directly inside that environment.

**One-time local setup (open a terminal):**

<div class="os-tabs" style="margin:0.8rem 0 1rem;border:1px solid #cbd5e1;border-radius:10px;overflow:hidden;background:#0f172a;">
  <div style="display:flex;gap:4px;padding:6px 8px;background:#1e293b;border-bottom:1px solid #334155;">
    <button type="button" onclick="var p=this.closest('.os-tabs');p.querySelector('[data-os=unix]').style.display='block';p.querySelector('[data-os=win]').style.display='none';this.style.background='#0f5c6e';this.style.color='#fff';this.nextElementSibling.style.background='transparent';this.nextElementSibling.style.color='#cbd5e1';" style="border:none;border-radius:6px;padding:5px 12px;font-size:0.82rem;font-weight:700;cursor:pointer;background:#0f5c6e;color:#fff;">macOS / Linux (zsh / bash)</button>
    <button type="button" onclick="var p=this.closest('.os-tabs');p.querySelector('[data-os=unix]').style.display='none';p.querySelector('[data-os=win]').style.display='block';this.style.background='#0f5c6e';this.style.color='#fff';this.previousElementSibling.style.background='transparent';this.previousElementSibling.style.color='#cbd5e1';" style="border:none;border-radius:6px;padding:5px 12px;font-size:0.82rem;font-weight:700;cursor:pointer;background:transparent;color:#cbd5e1;">Windows (PowerShell)</button>
  </div>
  <pre data-os="unix" style="margin:0;padding:12px 14px;color:#e2e8f0;font-size:0.86rem;line-height:1.5;overflow-x:auto;"><code># Install uv once (macOS / Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh
# Alternative on macOS with Homebrew:
# brew install uv</code></pre>
  <pre data-os="win" style="display:none;margin:0;padding:12px 14px;color:#e2e8f0;font-size:0.86rem;line-height:1.5;overflow-x:auto;"><code># Install uv once (Windows PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"</code></pre>
</div>

**Then launch inside the course repository (identical on macOS, Linux, and Windows):**

```bash
git clone https://github.com/JensKohl/data-science-ml-ai.git
cd data-science-ml-ai

# 1. Create the complete course environment reproducibly
uv sync

# 2. Launch Jupyter Lab for all .ipynb notebooks
uv run jupyter lab

# 3. Or open an interactive Marimo lab locally in the same environment
uv run marimo edit notebooks/en/marimo/06_threshold_profit_curve.py

# 4. Standalone example projects (e.g., wiki_research_agent, tabular_autoresearch)
cd examples/wiki_research_agent
uv run agent.py --mock research "How do ReAct agents reduce hallucinations?"
```

*(Note: For standalone Marimo files with embedded dependencies outside the course repository, you can also use `uvx marimo edit --sandbox ...`; inside the cloned course repository, `uv run marimo edit ...` directly accesses all libraries installed by `uv sync`.)*

### Jupyter vs. Marimo: Why Reactivity Prevents Bugs

Classic **Jupyter notebooks** (`.ipynb`) store cells as a JSON file and let you run cells in any order. That frequently creates *hidden state*: you edit cell 2, forget to re-run cell 3, and get seemingly good results in cell 5 computed on stale variables. **Marimo**, by contrast, stores notebooks as plain, Git-friendly `.py` files and constructs a directed acyclic dependency graph (DAG) across all cells: whenever you change a variable or slider, all dependent cells recompute automatically and deterministically. That is why we use **Marimo** for interactive browser labs and **`.ipynb` (Jupyter / Google Colab)** for step-by-step exercises and GPU notebooks.

---

## 2. Learning to Read Python in Five Minutes

Most code blocks in this book rely on just six language building blocks. Once you understand the compact example below, you can read almost every snippet in Lectures 01 through 13:

```python
# 1. Variables & basic types (int, float, str, bool)
threshold = 0.30              # Decision threshold tau (floating-point number)
model_name = "RandomForest"   # Text string
is_calibrated = True          # Boolean value

# 2. Lists (ordered, index starts at 0!) and dictionaries (key -> value)
scores = [0.72, 0.85, 0.19, 0.64]
first_score = scores[0]       # 0.72 (first entry always has index 0)
costs = {"FP": 8, "FN": 80}   # Lookup table for error costs

# 3. Define a function (4-space indentation defines the block)
def classify(probabilities: list[float], tau: float = 0.50) -> list[int]:
    """Convert probabilities at or above tau into class 1."""
    return [1 if p >= tau else 0 for p in probabilities]  # List comprehension

# 4. Function call & formatted output (f-string)
preds = classify(scores, tau=threshold)
print(
    f"{model_name} (tau={threshold:.2f}): "
    f"predictions = {preds}, FN cost = {costs['FN']} EUR"
)
```

Watch out for four details that trip up beginners most often:

1. **Indentation replaces curly braces:** Everything indented by four spaces underneath `def`, `if`, or `for` belongs to that block.
2. **Zero-based indexing:** The first element of a list `scores` is `scores[0]`, and the last is `scores[-1]`. A *slice* `scores[0:2]` contains indices 0 and 1 (the right endpoint is excluded).
3. **Keyword arguments:** Calls like `classify(scores, tau=0.30)` name parameters explicitly, which makes ML code (such as `max_depth=5`, `random_state=42`) self-documenting.
4. **Type hints (`list[float]`, `-> list[int]`):** They document what data goes in and comes out without slowing down execution.

---

## 3. The Five Core Libraries of the Course

Throughout the course, you will work with five libraries that build on one another:

### 3.1 NumPy: Vectorized Computing on Arrays

Plain Python loops over millions of numbers are slow. **NumPy** [@harris2020numpy] stores homogeneous numerical *arrays* contiguously in memory and executes math operations in compiled C code all at once (*vectorization*):

```python
import numpy as np

# Reproducible random number generator (always set a seed!)
rng = np.random.default_rng(42)
x = np.array([1.0, 2.0, 3.0, 4.0])
y = np.array([2.1, 3.9, 6.2, 7.8])

# Vectorized computation of predictions and MSE without a Python loop
w, b = 1.95, 0.10
y_hat = w * x + b
mse = np.mean((y - y_hat) ** 2)
print(f"Shape: {x.shape}, dot product: {x @ y:.2f}, MSE: {mse:.4f}")
```

In Python, NumPy, and PyTorch, the `@` operator denotes the **dot product** or **matrix multiplication** (see [Appendix B](/en/appendix-b-mathematics/)). Whenever you hit a *shape mismatch*, the `.shape` attribute immediately tells you how many rows and columns an array actually has.

### 3.2 pandas: Tabular Data (DataFrames)

As soon as data mixes different column types (numbers, categories, timestamps, text), we use **pandas** [@mckinney2010pandas; @vanderplas2016pdsh]. A table is called a `DataFrame`, and a single column is a `Series`:

```python
import pandas as pd

# Typical EDA routine (as in Lecture 02)
df = pd.read_csv("datasets/titanic3.csv")
print(df.shape)                      # (rows, columns)
print(df.isna().sum())               # Missing values per column
summary = (
    df.groupby(["pclass", "sex"], observed=True)["survived"]
      .agg(["count", "mean"])
      .round(3)
)
print(summary)
```

Keep four quick commands in mind for debugging: `df.head()` (first 5 rows), `df.info()` (data types & missing values), `df.describe()` (distributions & outliers), and `df.loc[row_condition, ["col_a", "col_b"]]` for clean filtering without warnings.

### 3.3 Matplotlib (and Seaborn): Clear Visualizations

For reproducible charts, we use **Matplotlib** [@hunter2007matplotlib] with the object-oriented pattern `fig, ax = plt.subplots(...)`, because it keeps axis labels, titles, and multi-panel figures cleanly under control:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.hist(df["age"].dropna(), bins=25, color="#156082", edgecolor="white")
ax.axvline(df["age"].median(), color="#d96b5c", linestyle="--", label="Median")
ax.set_title("Age Distribution in the Dataset")
ax.set_xlabel("Age (years)")
ax.set_ylabel("Number of people")
ax.legend()
fig.tight_layout()
plt.show()
```

### 3.4 scikit-learn: Unified API and Leak-Free Pipelines

The strength of **scikit-learn** [@pedregosa2011sklearn] lies in just **three methods** that stay identical across almost every classical ML algorithm from [Lecture 03](/en/03-unsupervised-learning/) through [06](/en/06-model-evaluation/):

- **`.fit(X_train, y_train)`:** Learns parameters (such as scaling means, weights, or tree splits) **exclusively** on the training data.
- **`.transform(X)`:** Applies learned preprocessing (scaling, imputation, one-hot encoding) consistently to training or test data.
- **`.predict(X_test)` / `.predict_proba(X_test)`:** Produces class predictions or estimated class probabilities for unseen data.

By bundling preprocessing and the model inside a **`Pipeline`** with a **`ColumnTransformer`**, you reliably prevent *preprocessing data leakage* ([Lecture 06](/en/06-model-evaluation/)) by construction:

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Strict split BEFORE any computation (stratify preserves class proportions)
X = df[["pclass", "sex", "age", "fare"]]
y = df["survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 2. Encapsulate column-specific preprocessing inside a Pipeline
num_pipe = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("sc", StandardScaler()),
])
cat_pipe = Pipeline([
    ("imp", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("num", num_pipe, ["pclass", "age", "fare"]),
    ("cat", cat_pipe, ["sex"]),
])
pipe = Pipeline([("pre", preprocessor), ("clf", LogisticRegression(max_iter=1000))])

# 3. Fit ONLY on X_train; test data passes through the exact same transformation
pipe.fit(X_train, y_train)
test_probs = pipe.predict_proba(X_test)[:, 1]
```

### 3.5 PyTorch: Tensors, Autograd, and 3-Tier Device Selection

Starting in [Lecture 07](/en/07-neural-networks/), we work with **PyTorch** [@paszke2019pytorch]. PyTorch tensors behave much like NumPy arrays, with two key additions: (a) they can compute on GPUs, and (b) **Autograd** automatically calculates derivatives for backpropagation.

Across all PyTorch notebooks (from [Lecture 07](/en/07-neural-networks/) onward), we use a **uniform 3-tier device selection** (`cuda → mps → cpu`). The exact same code therefore runs unmodified on NVIDIA GPUs (Linux, Windows, Google Colab), on Apple Silicon Macs (M-series via Metal Performance Shaders `mps`), and on any standard CPU (`cpu`):

```python
import torch
import torch.nn as nn

# Standard 3-tier hardware selection across all PyTorch notebooks
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    else "cpu"
)
print("Active compute device:", device)

# Move model and data onto the same device together
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# The 5-line standard training step (Lecture 07)
x_batch = torch.randn(16, 10, device=device)
y_batch = torch.randint(0, 2, (16,), device=device)

model.train()                      # Enables dropout / BatchNorm updates
optimizer.zero_grad()              # 1. Clear old gradients!
logits = model(x_batch)            # 2. Forward pass (no Softmax before CrossEntropyLoss!)
loss = criterion(logits, y_batch)  # 3. Compute loss
loss.backward()                    # 4. Backpropagation (populate gradients)
optimizer.step()                   # 5. Update weights

# During evaluation, ALWAYS switch modes and disable gradients:
model.eval()
with torch.no_grad():
    val_logits = model(x_batch)
```

---

## 4. Deep Dive: Common Pitfalls & Reproducibility

:::vertiefung{title="The Five Most Common Python & ML Pitfalls (and Their Instant Diagnosis)"}
1. **Unfixed random seeds:** Without `random_state=42` (scikit-learn), `np.random.default_rng(42)` (NumPy), or `torch.manual_seed(42)`, your results change on every run. Set seeds at the top of every notebook, yet still check important results across multiple seeds (*seed variance*, cf. [Lecture 13](/en/13-reinforcement-learning/)).
2. **`SettingWithCopyWarning` in pandas:** If you modify a filtered slice `sub = df[df["pclass"] == 1]`, you may be writing to an unsafe view instead of a copy. Always call `.copy()` explicitly (`sub = df[df["pclass"] == 1].copy()`).
3. ***Shape mismatch* (`(N,)` vs. `(N, 1)`):** `scikit-learn` expects features `X` as a 2D matrix `(n_samples, n_features)`, whereas the target variable `y` is usually a 1D vector `(n_samples,)`. Double brackets `df[["age"]]` return 2D; single brackets `df["age"]` return 1D.
4. **Forgotten `optimizer.zero_grad()` or `model.eval()` in PyTorch:** Without `zero_grad()`, PyTorch accumulates gradients across batches; without `model.eval()`, dropout stays active during test evaluation and distorts your metrics.
5. **Double Softmax before `nn.CrossEntropyLoss()`:** `CrossEntropyLoss` expects raw logits and applies numerically stable `log_softmax` internally. Adding an extra `nn.Softmax()` at the end of your model severely degrades training.
:::

:::vertiefung{title="Reproducible Project Structure for Seminar Papers and Theses"}
When setting up your own data or ML project after this course, a lean, clear folder layout modeled on `examples/tabular_autoresearch/` is all you need:

```text
my-ml-project/
├── pyproject.toml       # Dependencies & Python version (managed via uv)
├── uv.lock              # Exact lockfile for 100% reproducibility
├── data/                # Immutable raw data (large files listed in .gitignore)
├── notebooks/           # Exploratory analyses (.ipynb or Marimo .py)
├── src/                 # Reusable pipeline, training & eval scripts
└── README.md            # Research question, data source + license, launch command (uv run ...)
```

With `uv init my-ml-project` and `uv add pandas scikit-learn matplotlib`, you can scaffold this environment cleanly on any operating system in under ten seconds.
:::

---

## References and Further Reading

### References

<!-- bibliography -->

### Verified Open-Access Courses & References

- **Jake VanderPlas: *Python Data Science Handbook* (Open Access):** Complete online textbook covering NumPy, pandas, Matplotlib, and scikit-learn as directly runnable notebooks: [jakevdp.github.io/PythonDataScienceHandbook](https://jakevdp.github.io/PythonDataScienceHandbook/) [@vanderplas2016pdsh].
- **Official Python Documentation (Tutorial):** Concise, free introductory tutorial from the Python Software Foundation: [docs.python.org/3/tutorial](https://docs.python.org/3/tutorial/).
- **Astral `uv` Documentation:** Compact reference for virtual environments, `uv run`, `uv sync`, and `uvx`: [docs.astral.sh/uv](https://docs.astral.sh/uv/).
- **Marimo Documentation & Online Playground:** Try reactive Python notebooks directly in the browser: [docs.marimo.io](https://docs.marimo.io/).
- **scikit-learn User Guide:** Exceptionally clear theoretical and practical guides on pipelines, metrics, and models: [scikit-learn.org/stable/user_guide.html](https://scikit-learn.org/stable/user_guide.html) [@pedregosa2011sklearn].
- **PyTorch Beginner Tutorials:** Step-by-step introduction to tensors, `DataLoader`, Autograd, and `nn.Module`: [pytorch.org/tutorials/beginner/basics/intro.html](https://pytorch.org/tutorials/beginner/basics/intro.html) [@paszke2019pytorch].
