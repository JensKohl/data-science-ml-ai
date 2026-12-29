---
id: "09"
order: 9
act: 3
title: "Explainable AI (XAI), Bias, Fairness & AI Regulation"
subtitle: "How to Understand ML Decisions, Audit Them for Fairness, and Deploy Them Legally"
leitfrage: "Why does a model make a particular decision? Are such decisions fair and legal? What are the challenges, and how can we address them?"
duration: "90 min"
hasSlides: true
status: "ready"
---

## Overview and Relevance

*Level 1: Getting Started*

Picture three concrete real-world situations: after graduating, you apply for your first installment loan to fund a move, and the bank's online portal rejects your application in two seconds without giving any substantive reason. A recruiting platform automatically filters out your résumé before your first human interview. Or our fine-tuned image network from **[Lecture 08](/en/08-computer-vision-cnn/)** reports on a microscope image of a blood cell: *"96.5% test accuracy on malaria cells"* [@rajaraman2018malaria]. Would you trust such a verdict if nobody could explain **why** the system decided that way?

At the end of **[Lecture 08](/en/08-computer-vision-cnn/)**, `MobileNetV2` and `EfficientNet-B0` reached 96.5% patient-level test accuracy, our custom `CompactMalariaCNN` reached 95.3%, and the Vision Transformer `ViT-Tiny` even reached 96.6% accuracy (97.0% recall). In the two layer X-ray demos `08_cnn_layer_xray` and `08_vit_layer_xray`, we already inspected initial intermediate activations and attention maps. Yet high accuracy alone usually does not reveal *which features* the model relied on. Does our `MobileNetV2` genuinely focus on the purple *Plasmodium* parasite inside the cell, or does it exploit a deceptive shortcut along the outer cell edge? And even if a credit model predicts correctly 75.2% of the time on average: does it systematically judge young career starters without a long credit history more harshly than established customers?

Just as central is the second part of our guiding question: when is an automated decision **legal, meaning compliant with applicable law**? Deploying Machine Learning in Europe requires meeting **four binding legal requirements**:
1. **No prohibited AI practice (Art. 5 EU AI Act):** The system must not perform any legally banned practice, such as general *social scoring* of citizens, subliminal manipulation, or emotion recognition in the workplace or educational institutions [@eu2024aiact].
2. **Compliance with High-Risk AI System obligations (Art. 6, Art. 9–15 EU AI Act):** Whenever a model affects sensitive areas of life such as **creditworthiness assessment**, **recruitment**, **university admissions**, or **medical diagnostics**, the law requires documented data and bias audits, technical documentation, transparency about system limitations, and effective human oversight (*Human-in-the-Loop*) [@eu2024aiact; @eu2026omnibus].
3. **Protection against purely automated decisions without recourse (Art. 22 GDPR):** For decisions producing legal or similarly significant economic effects (such as a loan rejection), affected individuals must not be subjected without recourse to a solely automated individual decision; they have the right to meaningful information about the decision logic, to express their own point of view, and to obtain human review [@eu2016gdpr].
4. **Compliance with anti-discrimination law (e.g., the German General Equal Treatment Act, AGG, and EU directives):** Protected groups must not be unlawfully disadvantaged, either directly or indirectly via proxy features.

With this ninth chapter, we conclude **Part III (*Deep Learning & Responsibility*)** and connect methodology, domain practice, and law across three building blocks:
1. **Explainable AI (XAI):** We make the reasoning of complex models transparent and measure quantitatively **which input features or image regions drove a prediction and by how much**. For **tabular data**, we use **Permutation Feature Importance** [@breiman2001randomforest; @fisher2019mcr], **LIME** [@ribeiro2016lime], **SHAP** and **`TreeSHAP`** [@shapley1953value; @strumbelj2014shapley; @lundberg2017shap; @lundberg2020treeshap], and **Counterfactual Explanations** [@wachter2017counterfactual]; for **deep image networks**, we work with **Feature Maps**, **Grad-CAM** [@selvaraju2017gradcam], and **Multi-Head Self-Attention** [@dosovitskiy2021vit; @oquab2024dinov2].
2. **Algorithmic Bias & Fairness:** We trace step by step how distortions enter data and models [@suresh2021harm; @zech2018pneumonia], why simply deleting sensitive columns can fail due to correlated **Proxy Variables**, and why three intuitive fairness criteria mathematically contradict one another whenever base rates differ (**Fairness Impossibility Theorem** [@chouldechova2017fair; @kleinberg2017tradeoffs]).
3. **Legal Framework & Two Complete Use Cases (each with its own live lab):** We classify the four risk tiers of the **EU AI Act (Regulation (EU) 2024/1689)** [@eu2024aiact] together with the amendments from the **Digital Omnibus on AI (Regulation (EU) 2026/1744)** [@eu2026omnibus] as well as **Article 22 GDPR** [@eu2016gdpr; @eugh2023schufa]. We then run two hands-on audits on our **NIH Malaria cells** (including the interactive **Vision XAI Explorer** for `MobileNetV2`, `CompactMalariaCNN`, and `ViT-Tiny`) and on the **UCI Statlog German Credit dataset** [@hofmann1994germancredit] (including the **Fairness Explorer** and a copy-ready Python function `run_practical_audit`).

:::slides-only{minutes="2.5" subtitle="Why high accuracy alone is often not enough for real-world deployment"}
### When Models Decide Without Reasons: Four Tasks for XAI & Fairness
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Typical ML Decisions in Practice</strong>
<ul>
<li><strong>Credit &amp; Hiring:</strong> A portal rejects a loan application or résumé in seconds; without an explanation, you cannot tell whether a valid risk factor or a data error caused it.</li>
<li><strong>Medical Image Diagnosis (Lecture 08):</strong> Our <code>MobileNetV2</code> (96.5%) and <code>ViT-Tiny</code> (96.6%) are right very often, yet the percentage alone does not reveal <em>which image region</em> drove the call.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Four Tasks of Explainability &amp; Audits</strong>
<ol>
<li><strong>Expose spurious shortcuts:</strong> Check whether the model uses true domain features instead of image borders or device logos [@lapuschkin2019cleverhans; @zech2018pneumonia].</li>
<li><strong>Targeted debugging:</strong> Identify which cases or subgroups the model systematically gets wrong.</li>
<li><strong>Domain trust:</strong> Provide clinicians, auditors, and customers with comprehensible reasons [@molnar2025iml].</li>
<li><strong>Ensure fairness &amp; legality:</strong> Check for unfair discrimination and satisfy GDPR Art. 22 [@eu2016gdpr] and the EU AI Act [@eu2024aiact].</li>
</ol>
</div>
</div>
</div>

> High test accuracy tells you *how often* a model is right on average; only **Explainable AI and fairness audits** show *for what reasons* it decides and *who* bears the cost of its errors.
<!-- notes -->
Direct bridge from Lecture 08: last week our fine-tuned vision models (MobileNetV2, EfficientNet-B0, and ViT-Tiny) achieved around 96.5% to 96.6% accuracy on malaria cells. Today we inspect those exact networks with Grad-CAM, a sanity check, and Multi-Head Attention, and then apply the same rigor to a real credit scoring model.
:::

After this ninth chapter, you will be able to:
1. Distinguish between **intrinsically interpretable models (*Glass-Box*)** and **post-hoc explanation methods (*Post-hoc XAI*)**, as well as between **global** and **local explainability**, and justify **Cynthia Rudin's (2019)** inspection rule [@rudin2019stop].
2. Apply **Permutation Feature Importance** [@breiman2001randomforest; @fisher2019mcr], **LIME** [@ribeiro2016lime], **SHAP** / **`TreeSHAP`** [@lundberg2017shap; @lundberg2020treeshap], and **Counterfactual Explanations** [@wachter2017counterfactual] to tabular models, and explain why high SHAP values do **not** prove causality.
3. Interpret **Feature Maps**, **Pixel Saliency** [@simonyan2014saliency] (including the **Sanity Check** by **Adebayo et al., 2018** [@adebayo2018sanity]), **Grad-CAM** [@selvaraju2017gradcam] in PyTorch, and **Multi-Head Self-Attention** [@schmidhuber1992fastweights; @dosovitskiy2021vit; @oquab2024dinov2] for deep vision models.
4. Explain how **measurement/hardware, selection, label, and proxy bias** arise, why deleting a column (*Fairness through Unawareness*) can fail due to proxy features, and what the **Fairness Impossibility Theorem** [@chouldechova2017fair; @kleinberg2017tradeoffs] means in practice.
5. Classify AI applications legally into the **four risk tiers of the EU AI Act** [@eu2024aiact; @eu2026omnibus] (including bias-auditing data under Art. 4a, prohibited practices under Art. 5, and data-subject rights under Art. 22 GDPR), and transfer the reusable audit template `run_practical_audit` to your own datasets.

---

## Quick Introduction: Core Problem and Model Selection

*Level 1: Getting Started*

:::slides-only{layout="section" minutes="0.5"}
# 1. Core Problem & Model Selection
## Glass-Box vs. Black-Box, Clever Hans Shortcuts & the XAI Landscape
:::

### Glass-Box vs. Black-Box and Cynthia Rudin's Rule

In the previous chapters, we encountered two fundamentally different model families:
- **Intrinsically interpretable models (*Glass-Box models*):** In a **Linear or Logistic Regression** (**Lectures 04 & 05**) with ten standardized features or a shallow **Decision Tree** of depth 3, the entire decision logic sits open in the model structure. You can read off every single weight $w_j$ together with its sign directly, or trace the three yes/no questions from root to leaf step by step [@molnar2025iml].
- **Complex *Black-Box* models:** A **Gradient Boosting ensemble** of 150 trees (**Lecture 05**), a deep **MLP** with 328,000 weights (**Lecture 07**), or a `MobileNetV2` with 3.5 million parameters (**Lecture 08**) combines thousands of non-linear intermediate steps. Although all weights sit in memory as numbers, no human can read off from millions of individual parameters why a specific loan application was rejected. **Making such a model explainable therefore means:** using mathematical audit tools to reveal *which input features or image regions pushed the prediction up or down, and by how much*.

Older textbooks frequently claim as a blanket rule that more accurate models are *inevitably* less interpretable. Computer scientist and statistician **Cynthia Rudin** challenged this blanket assumption in **2019** in a foundational paper in *Nature Machine Intelligence* [@rudin2019stop]: whether a black box is even more accurate than a glass box depends decisively on the **data type** (Figure 1):
- **On structured tables (e.g., credit, clinical, or administrative records),** each individual column already carries clear domain meaning (checking account balance, loan duration, age). Here, carefully prepared transparent models often achieve nearly the same predictive accuracy as complex tree ensembles or deep networks. On today's **UCI German Credit dataset** (1,000 real loan applications [@hofmann1994germancredit]), transparent **Logistic Regression** achieves a test ROC-AUC of **77.0%**, whereas **Gradient Boosting** reaches **79.3%** and **Random Forest** reaches **80.4%** (Figure 1, left panel). Whether a gap of 2.3 to 3.4 percentage points justifies giving up direct inspectability must be carefully weighed and justified in high-stakes applications [@rudin2019stop].
- **On unstructured raw signals (images, audio, free text),** by contrast, an individual pixel carries no standalone domain meaning at all. On our NIH Malaria cells (**Lecture 08**, strict patient-level split with 3,585 test cells), shallow glass-box models on raw pixels reach only **64.2%** (Logistic Regression) to **64.4%** (Decision Tree of depth 3), and even a fully connected **Pixel-MLP** (3.18 million parameters) stalls at **67.9%**. Deep vision architectures jump instead to **95.3%** (`CompactMalariaCNN`), **96.5%** (`MobileNetV2` / `EfficientNet-B0`), and **96.6%** (`ViT-Tiny`, Figure 1, right panel). Only deep layers forge meaningful concepts out of raw pixels (**Representation Learning, Lectures 07 & 08**). That is precisely where complex networks have no substitute and **Post-hoc XAI** becomes indispensable.

<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/en/09-rudin-check-spektrum.png" alt="Two-panel bar comparison for the empirical Rudin check: Left structured credit table UCI German Credit (Test ROC-AUC: Tree depth 3 73.6%, Logistic Regression 77.0%, Gradient Boosting 79.3%, Random Forest 80.4%); Right unstructured raw images NIH Malaria from Lecture 08 on 3,585 patient test cells (Test Accuracy: Tree depth 3 64.4%, Logistic Regression 64.2%, Pixel-MLP 67.9% versus CompactCNN 95.3%, MobileNetV2 Phase 2 96.5%, and ViT-Tiny 96.6%)" />
<span class="ml-caption"><strong>Figure 1:</strong> Empirical <strong>Rudin Check</strong> [@rudin2019stop] on our course datasets: on structured credit tables [@hofmann1994germancredit] (left), directly inspectable Logistic Regression (77.0% AUC) sits close behind tree ensembles (79.3% to 80.4%); on raw microscope images [@rajaraman2018malaria] (right), deep vision networks (95.3% to 96.6%) beat shallow models on raw pixels (64.2% to 67.9%) by more than 30 percentage points.</span>
</div>

:::slides-only{minutes="2.5" subtitle="When do we actually need a black box?"}
### Glass-Box vs. Black-Box and Rudin's Rule (2019)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Intrinsically Interpretable ("Glass-Box") [@molnar2025iml]</strong>
<ul>
<li><strong>Examples:</strong> Linear / Logistic Regression, shallow Decision Tree (depth ≤ 3), short rule lists.</li>
<li><strong>Strength:</strong> Decision path is <strong>100% directly readable</strong>; no secondary approximation needed.</li>
<li><strong>Credit tables (UCI German Credit [@hofmann1994germancredit]):</strong> Logistic Regression (77.0% AUC) is <strong>nearly as accurate</strong> as Gradient Boosting (79.3% AUC, only a 2.3 pp gap).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Complex Black-Box + Post-hoc XAI [@rudin2019stop]</strong>
<ul>
<li><strong>Examples:</strong> Random Forest, Gradient Boosting (150+ trees), deep MLPs, CNNs &amp; Vision Transformers.</li>
<li><strong>Essential for raw signals (Lecture 08):</strong> On malaria cells, <code>MobileNetV2</code> (<strong>96.5%</strong>) and <code>ViT-Tiny</code> (<strong>96.6%</strong>) beat shallow raw-pixel models (64.2% to 67.9%) by over 30 pp.</li>
<li><strong>Consequence:</strong> Here, tools must reveal the reasons <strong>after training (post-hoc)</strong>.</li>
</ul>
</div>
</div>
</div>

> **Rudin's rule [@rudin2019stop]:** On high-stakes tabular data, always train a transparent glass-box model first as a baseline; switch to a black box plus post-hoc XAI only when the test-set accuracy gain is demonstrably meaningful.
<!-- notes -->
This distinction protects students from two opposite mistakes: you should neither blindly throw a deep network at an 18-column loan form without a transparent baseline, nor try to diagnose microscope slides with a linear equation on raw pixels.
:::

### The Clever Hans Effect: When Models Learn the Wrong Thing for High Test Scores

Why is even a cleanly separated test set with 95% accuracy not enough to trust a complex model blindly? The name of the phenomenon comes from early 20th-century psychology: the Berlin horse **"Clever Hans"** seemed able to add, subtract, and calculate fractions by tapping out the answer with its hoof. Only a systematic series of experiments by psychologist **Oskar Pfungst (1907)** [@pfungst1907klugehans] revealed that the horse was not doing arithmetic at all: it watched tiny, unconscious head and eyebrow movements of its questioner as soon as the right tap count was reached, and failed immediately whenever the questioner did not know the answer [@lapuschkin2019cleverhans].

Exactly such **Clever Hans predictors (*Shortcut Learning*)** arise in Machine Learning whenever training and test data were collected under the same external conditions (for example, in the same hospital, with the same scanner type, or from the same photo archive) and therefore **both** share the same incidental artifact. Because that spurious signal correlates reliably with the target label in both training and test data, even the unseen test set rewards the wrong shortcut:
1. **The photographer watermark on horse photos (*Lapuschkin et al., Nature Communications 2019* [@lapuschkin2019cleverhans]):** A well-known image classifier on the Pascal VOC benchmark recognized the class *"horse"* with high test accuracy. A heatmap analysis revealed, however, that roughly one-fifth of the horse photos carried the same copyright tag from a photo portal in the bottom-left corner. Pasting that tiny watermark onto a photo of a red sports car caused the model to classify the car as *"horse"* with high confidence.
2. **Wolf or husky via the snowy background (*Ribeiro, Singh & Guestrin, KDD 2016* [@ribeiro2016lime]):** An image classifier tasked with separating wolves from huskies achieved seemingly strong test scores because almost all wolf photos were taken on snow and almost all husky photos on grass. Once an explanation tool highlighted the regions used by the model, test subjects saw immediately that the network ignored the animal's face entirely and simply looked for **snow in the background**.
3. **The burned-in `PORTABLE` scanner tag on chest X-rays (*Zech et al., PLOS Medicine 2018* [@zech2018pneumonia]):** A deep CNN for pneumonia detection achieved strong test AUC inside its training hospital, yet dropped noticeably when deployed at external clinics. The cause: intensive care units with especially severe cases used mobile X-ray scanners that imprinted the metal label `PORTABLE` in the corner of the image. The network had learned to read the device tag as a convenient risk shortcut instead of evaluating lung tissue alone.

Notice the methodological punchline behind the hospital example: there was **no data leakage** in the usual sense; training and test patients were strictly separated (**Lecture 06**). Because both splits came from the same hospital using the same fleet of scanners, however, the `PORTABLE` tag sat inside both training **and** test sets, keeping the internal test error deceptively low.

:::slides-only{minutes="2.5" subtitle="Why even a cleanly separated test set often misses spurious artifacts"}
### The Clever Hans Effect: Right Prediction for the Wrong Reasons
- **Origin ("Clever Hans", 1904/1907):** The horse appeared to solve arithmetic problems, but actually read unconscious body cues from its questioner [@pfungst1907klugehans; @lapuschkin2019cleverhans].
- **Horse watermark [@lapuschkin2019cleverhans]:** Image model recognized "horse" via a photographer tag in the bottom-left corner; pasting that watermark onto a car turned the car into a "horse".
- **Wolf vs. husky [@ribeiro2016lime]:** Classifier decided based on **snow in the background** rather than the animal itself.
- **Hospital X-ray scanner [@zech2018pneumonia]:** Pneumonia CNN read the burned-in `PORTABLE` device tag of mobile ICU scanners instead of the lungs and lost substantial accuracy at other hospitals.

> **Key takeaway:** When training and test data come from the same environment (such as the same hospital), **both** contain the same incidental artifacts (e.g., scanner logos); internal test error stays low, and only **XAI** or an **external site test** exposes the shortcut!
<!-- notes -->
The chest X-ray study by Zech et al. (2018) vividly shows why evaluation (Lecture 06) and XAI (Lecture 09) belong together: despite a clean patient-level test split, the shortcut stayed invisible on the internal test set because train and test shared the same fleet of scanners.
:::

### The XAI Landscape: Three Core Questions to Classify Any Method

To help you pick the right tool immediately from the wide array of published XAI methods, we organize every method using **three simple questions** (Figure 2 [@molnar2025iml]):
1. **When does explainability arise? Intrinsic (*built in from the start via a simple glass-box model*) vs. Post-hoc (*applied after training to an already fitted complex model*).**
2. **What is being explained? Global (*Which features drive the overall model on average across all data points?*) vs. Local (*Why did the model decide this way for this one specific person $x_i$ or this single microscope image?*).** Developers usually need global views to spot systematic errors, whereas a rejected loan applicant or a clinician reviewing an individual case needs a precise local explanation.
3. **Does the method look inside the model architecture? Model-agnostic (*treats the model from the outside as a black box, so it works identically on an SVM, Random Forest, or neural network*) vs. Model-specific (*uses internal components such as tree splits in `TreeSHAP` or convolutional layers and gradients in `Grad-CAM`, often making it much faster and more accurate*).**

**Crucial caveat upfront:** No XAI method proves a real-world **cause-and-effect relationship on its own (recap Lecture 02: correlation $\neq$ causality)**! XAI precisely answers the question *"Which features does our model's mathematical formula rely on?"*, not automatically *"What causes the phenomenon in the real world?"*.

:::slides-and-book{minutes="3.0" subtitle="Systematic classification of all explanation methods" title="The XAI Landscape: Intrinsic vs. Post-hoc and Global vs. Local"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/09-xai-taxonomie.drawio.svg" alt="Two-dimensional overview table of Explainable AI (XAI) with two columns (Left: Intrinsically interpretable / Glass-Box by design; Right: Post-hoc explanation applied after training to a Black-Box) and two rows (Top GLOBAL: Which rules does the overall model use on average? Bottom LOCAL: Why was this specific single case decided this way?), plus Rudin's inspection rule for high-stakes tables in the footer" />
<span class="ml-caption"><strong>Figure 2:</strong> Taxonomy of key <strong>Explainable AI (XAI)</strong> methods adapted from <strong>Molnar</strong> [@molnar2025iml] and <strong>Rudin</strong> [@rudin2019stop] along the axes <strong>Intrinsic vs. Post-hoc</strong> and <strong>Global vs. Local</strong>.</span>
</div>

> **Roadmap for Section 2:** We start at the top right with **global importance (Permutation Importance)**, move to the bottom right for **local single-case tabular explanations (`LIME`, `TreeSHAP`, counterfactuals)**, and then examine **deep vision networks (Feature Maps, `Grad-CAM`, Self-Attention)**.
<!-- notes -->
This 2x2 matrix gives students a clear mental grid for the entire methods section: every method occupies one unambiguous cell.
:::

---

## In Detail: Explainable AI Methods

*Level 2: Step-by-Step Mechanics, Worked Numerical Examples, Strengths & Limits*

:::slides-only{layout="section" minutes="0.5"}
# 2. Explainable AI Methods
## Tabular XAI (Permutation, LIME, SHAP) & Visual XAI (Grad-CAM, Attention)
:::

### Tabular XAI I: Why Tree Gini Misleads and Permutation Feature Importance Gives an Unbiased Measure

Let us begin in the top-right cell of our XAI landscape with **global feature importance**: *which columns genuinely support the model on new, unseen cases?*

From **Lecture 05**, you already know the default `.feature_importances_` attribute of Decision Trees and Random Forests in `scikit-learn` (**Gini or Impurity Importance**). It sums across all nodes of all trees how much Gini impurity decreased at splits on a given feature. However, this convenient default metric suffers from **two serious design flaws** [@breiman2001randomforest; @molnar2025iml]:
1. **It measures purely on the training data:** When a deep tree memorizes pure random noise (**overfitting**), training impurity drops at every one of those noisy splits, and the noise feature is falsely declared important.
2. **It favors columns with many distinct values (*High-Cardinality Bias*):** To expose this effect on our credit dataset, we appended a 19th completely meaningless column `zufalls_antrags_nr` (**Random Application ID**) to the 18 real credit features (a randomly drawn six-digit integer between 100,000 and 999,999 with zero link to repayment). Because a six-digit number offers handy split thresholds for memorization at almost every node, the Gini importance of an unconstrained Random Forest assigns this completely useless random ID **8.0% importance**, nearly as much as the real loan duration (8.4%, Figure 3, red bar at the top).

How can we get an unbiased measure of global importance for any model family instead? **Leo Breiman** introduced the solution in **2001** [@breiman2001randomforest], and **Aaron Fisher, Cynthia Rudin, and Francesca Dominici (2019)** generalized it across arbitrary model classes [@fisher2019mcr]: **Permutation Feature Importance** on the held-out **test data**.

Let us trace the principle step by step on a concrete **mini-slice of four test applicants** for the column `checking_status` (**Checking Account Balance**):

| Test applicant | Duration | Credit amount | Checking account (**Original**) | Checking account (**randomly permuted**) | True outcome $y$ |
|---|---|---|---|---|---|
| **Person 1** | 18&nbsp;mo. | 1,049&nbsp;DM | **< 0&nbsp;DM** *(overdrawn)* | ≥ 200&nbsp;DM *(came from Person 2)* | Default (1) |
| **Person 2** | 12&nbsp;mo. | 2,100&nbsp;DM | **≥ 200&nbsp;DM** *(positive balance)* | < 0&nbsp;DM *(came from Person 1)* | Repaid (0) |
| **Person 3** | 24&nbsp;mo. | 3,500&nbsp;DM | **no checking account** | 0 to 200&nbsp;DM *(came from Person 4)* | Repaid (0) |
| **Person 4** | 36&nbsp;mo. | 6,200&nbsp;DM | **0 to 200&nbsp;DM** | no checking account *(came from Person 3)* | Default (1) |

What happens during this targeted shuffling of a single column?
1. **Step 1 (Measure the baseline score of the finished model):** We take the already trained model untouched and measure its predictive performance on the original test set (for the unconstrained Random Forest with the random ID, test ROC-AUC is 0.814).
2. **Step 2 (Shuffle exactly one column across the test rows):** We leave all 18 other columns of each test applicant untouched and randomly permute **only the entries of `checking_status` (Checking Account Balance)** across the test rows (column 5 of the table). Notice **three crucial properties** of this trick:
   - **The realistic value distribution of the column stays 100% intact:** The exact same account statuses appear with the exact same frequencies after shuffling (identical mean, identical variance, identical category proportions; no artificial out-of-distribution values are invented).
   - **Every genuine link to the individual applicant is severed:** Person 1 randomly receives Person 2's positive balance, while Person 2 receives Person 1's overdraft. For each person, the column now carries pure uninformative noise.
   - **The model is deliberately NOT retrained:** We evaluate the *existing, frozen* model on the table with the shuffled column. Why? Because we want to know how strongly **this specific deployed model** relies on the checking account balance. If we retrained a new model after shuffling, the new model would fall back onto correlated neighboring columns (such as savings balance), the error would remain small, and we would falsely conclude that the original model had barely used the checking account balance.
3. **Step 3 (Performance drop = true importance):** We now measure test ROC-AUC again (and repeat the shuffling 80 times for a stable average):
   - Shuffling **Checking Account Balance (`checking_status`)** causes test ROC-AUC to plunge by **0.152 points** (56.9% of total model importance, Figure 3, teal bar): without the true account status, the model loses its main compass.
   - Shuffling the **Random Application ID (`zufalls_antrags_nr`)**, by contrast, shifts test performance by only about 0.011 AUC points (**3.9% minor sampling noise** across 250 test cases instead of 8.0% spurious Gini importance, while checking account balance jumps from 10.4% Gini to **56.9%**, Figure 3 top).

<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/en/09-permutation-vs-gini.png" alt="Bar chart comparing Tree Gini Importance (on training splits) and Permutation Feature Importance (on unseen test data) on the UCI German Credit dataset including an artificial six-digit random application ID: while Tree Gini rates the completely worthless random ID at 8.0%, nearly as high as the real loan duration (8.4%, highlighted in red), Permutation Importance pushes it down to 3.9% residual noise and reveals Checking Account Balance (56.9%), Loan Duration (10.0%), Credit Amount (6.3%), Credit History (5.8%), and Purpose (5.7%) as the true generalization drivers" />
<span class="ml-caption"><strong>Figure 3:</strong> Resolving the <strong>Gini trap</strong> from Lecture 05 on the <strong>UCI German Credit dataset</strong> [@hofmann1994germancredit]: Gini importance computed on training splits falls for the artificial <code>zufalls_antrags_nr</code> (8.0%, nearly tied with loan duration at 8.4%), whereas <strong>Permutation Feature Importance</strong> [@breiman2001randomforest; @fisher2019mcr] on test data clearly identifies checking account balance (56.9%) as the primary driver.</span>
</div>

*(Methodological caveat for strongly correlated twin features: if a dataset contains both floor area in square meters and number of rooms and you shuffle only floor area, implausible rows such as "22 m² with 6 rooms" arise and importance splits across both columns. For tightly coupled features, it is therefore useful to permute related feature groups jointly as an additional check [@molnar2025iml].)*

:::slides-only{minutes="2.5" subtitle="Solving the Gini problem from Lecture 05"}
### Global Importance: Gini Trap vs. Permutation Feature Importance
<div class="ml-cols-wide">
<div class="ml-stack">
<div class="ml-card ml-img-card">
<img src="/figures/en/09-permutation-vs-gini.png" alt="Comparison of Tree Gini Importance on training data (overestimates random application ID at 8.0%) versus Permutation Feature Importance on test data (reduces random ID to 3.9% residual noise and highlights Checking Account Balance at 56.9%)" />
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Workflow &amp; Finding on UCI German Credit [@breiman2001randomforest; @fisher2019mcr]</strong>
<ol>
<li><strong>Freeze the model:</strong> Keep the trained model untouched (no retraining!).</li>
<li><strong>Shuffle one column:</strong> Randomly permute the entries of a single column across the test rows.</li>
<li><strong>Measure test AUC drop:</strong> Large drop = true driver (Checking Account: 56.9%); the worthless random ID falls from <strong>8.0% Gini</strong> to mere noise (3.9%)!</li>
</ol>
</div>
</div>
</div>

> **Practical rule:** Never rely blindly on `.feature_importances_` (training Gini) in tree models; always verify **Permutation Importance on unseen validation or test data**!
<!-- notes -->
The big chart on the left delivers the key aha moment: the six-digit random application ID has zero relation to loan repayment, yet gets 8.0% Gini importance in an unconstrained Random Forest! Simply shuffling that column on the test set immediately shows that test performance (ROC-AUC) barely notices its loss.
:::

---

### Tabular XAI II: Local Single-Case Explanations with LIME, SHAP, and Counterfactuals

A global ranking is of little help to a rejected customer: even if checking account balance is the most important feature on average across 1,000 applicants, **her specific application** might have failed because of loan duration or age. For the bottom-right corner of our XAI landscape (**local post-hoc explanations**), we therefore examine the exact same real individual case from our test set through all three modern tools:

> **Our running audit case: 21-year-old career starter loan application (`X_test[4]` from `UCI German Credit`):** A 21-year-old career starter applies for 1,049 DM (historical Deutsche Mark from the 1994 dataset) over an 18-month duration (furniture/equipment), **rents** his home, currently has an overdrawn **checking account < 0 DM** and < 100 DM in savings, yet has always repaid earlier credit obligations at other institutions on time (and in reality repaid this loan on time as well, `y_true = 0`!). Our Gradient Boosting model predicts a **56.8% default risk** for him and **rejects the application** (decision threshold $\tau = 0.50$, Greek *tau* to distinguish it cleanly from the time index $t$ from Lecture 10 onward). *Why?*

#### 1. LIME (*Local Interpretable Model-agnostic Explanations*, Ribeiro, Singh & Guestrin 2016 [@ribeiro2016lime])

The core idea of **LIME** corresponds to a geometric tangent line (Figure 4, left): even when the global decision boundary of an ensemble or neural network is highly curved, it can be approximated **within a small neighborhood around the single point $x^*$** by a simple straight line. LIME proceeds in three steps:
1. **Generate synthetic neighbors (*Perturbation*):** Around our **21-year-old career starter loan application**, LIME randomly generates, say, 500 slightly modified neighbor applications: in some neighbors, age = 21 stays fixed while checking balance flips to ≥ 200 DM; in others, loan duration or housing status changes (for text, LIME analogously drops individual words; for images, it grays out small *superpixel* patches).
2. **Query the black box and weight by proximity:** The finished Gradient Boosting model computes the predicted default probability for all 500 synthetic neighbors. Neighbors very close to the application receive a high weight via a bell curve with neighborhood width $\sigma$; distant neighbors receive a small weight.
3. **Fit a local linear surrogate model:** On these 500 weighted neighbor points, LIME fits a simple, regularized **Linear Regression**, whose coefficients are returned as the local explanation [@ribeiro2016lime].

**Concrete numerical experiment on the 21-year-old career starter application (true model risk 56.8%):** Running this exact local LIME regression twice with different random seeds and neighborhood radii $\sigma$ on our Gradient Boosting model shows both the value and the systematic weakness of the method:
- **LIME Run 1 (500 random neighbors, narrow radius $\sigma = 2.2$):** The linear surrogate estimates a local risk of 58.3% (deviating by +1.5 percentage points from the true model output of 56.8%) and reports as top drivers: **1. Age = 21 yrs (+13.7%)**, **2. Checking account < 0 DM (+13.1%)**, **3. On-time prior credits (−11.4%)**, **4. Housing = Rent (+6.5%)**.
- **LIME Run 2 (500 new random neighbors, slightly wider radius $\sigma = 3.8$) for the exact same application:** The surrogate now lands at 55.0% local risk, and **rank 1 and rank 2 swap places**: **1. Checking account < 0 DM (+10.4%)**, **2. Age = 21 yrs (+8.7%, a five-percentage-point jump!)**, **3. On-time prior credits (−8.4%)**, and rank 4 suddenly switches to **Employment < 1 year (−5.1%)**.

**When is LIME still useful in practice, and when is it not?**
- **Still useful today:** Whenever you can query an external model **only from the outside through a closed API** (with no access to tree structures or gradients), especially for quick sanity checks on **text** (which masked words flip the classification?) and **images** (which grayed-out superpixels make the class disappear, as in the wolf-vs.-husky snow test [@ribeiro2016lime]).
- **Superseded for your own tabular and tree models:** For a legally auditable credit or hiring decision, the explanation for the exact same application must not change just because the random number generator rolled differently or $\sigma$ shifted slightly [@molnar2025iml]. Moreover, LIME weights do not sum exactly to the true model prediction (58.3% or 55.0% instead of 56.8%). **SHAP** closes both of these gaps.

:::slides-only{minutes="2.5" subtitle="Local single-case explanation via synthetic neighborhoods"}
### LIME (Ribeiro et al., 2016): Approximating Complex Models Locally with a Line
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>The 3-Step Principle at Instance <em>x</em><sup>*</sup> [@ribeiro2016lime]</strong>
<ol>
<li><strong>Sample synthetic neighbors:</strong> Create 500 slightly perturbed variants around application <em>x</em><sup>*</sup> (or mask words / image superpixels).</li>
<li><strong>Query black box &amp; weight:</strong> Obtain model predictions for all neighbors; points close to <em>x</em><sup>*</sup> count heavily, distant ones weakly.</li>
<li><strong>Fit local line:</strong> Train a simple linear equation (tangent) on the weighted neighbors.</li>
</ol>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Strengths &amp; Limits in Practice [@molnar2025iml]</strong>
<ul style="list-style:none;padding-left:0;margin-left:0;">
<li><strong>+ Pure black-box API suffices:</strong> Works without inspecting internals; handy for word and image superpixel checks.</li>
<li><strong>− Radius &amp; sampling instability:</strong> For the <strong>21-year-old career starter</strong>, Age = 21 jumps from +13.7% to +8.7% depending on radius σ!</li>
<li><strong>− No exact sum:</strong> The surrogate line matches the true prediction (56.8%) only approximately.</li>
</ul>
</div>
</div>
</div>

> **Practical takeaway:** LIME is handy for quick tests on closed text and image APIs; on your own **tabular and tree-based models**, **`TreeSHAP`** [@lundberg2020treeshap] is preferred today because it computes exact attributions with zero random variance.
<!-- notes -->
The geometric tangent analogy makes LIME click immediately: globally the Earth is a sphere, yet the sports field outside your door is well described locally by a flat plane, as long as you do not stretch the radius across a whole continent!
:::

#### 2. SHAP (*SHapley Additive exPlanations*): Game-Theoretically Exact Attribution

Suppose a team of three people jointly generates a project profit, and their skills amplify one another. How do you divide the total profit **uniquely and fairly** among the individual team members? The future Economics Nobel laureate **Lloyd S. Shapley** solved this foundational problem of cooperative game theory back in **1953** [@shapley1953value]. **Erik Štrumbelj and Igor Kononenko (2010 / 2014)** transferred Shapley's solution to Machine Learning model predictions [@strumbelj2014shapley]. **Scott M. Lundberg and Su-In Lee (NeurIPS 2017)** unified the approach into the **SHAP** framework (including model-agnostic `KernelSHAP`) [@lundberg2017shap], and **Scott M. Lundberg, Gabriel Erion, Su-In Lee, and colleagues (2020, *Nature Machine Intelligence*)** built the fast, exact tree algorithm **`TreeSHAP`** on top of it [@lundberg2020treeshap].

Let us translate this game-theoretic principle step by step into our credit model:
- **Who are the "players"?** The $p = 18$ input features of a specific application (Age = 21 yrs, Checking account < 0 DM, Duration = 18 mo., ...).
- **What is the average baseline risk $\phi_0$ (26.1%)?** Before the model knows even a single feature of a new applicant, its neutral starting point is the **average of all model predictions across all 750 training applications**: $\phi_0 = \mathbb{E}[f(X)] = \frac{1}{750}\sum_{i=1}^{750} f(x_i) = \mathbf{26.1\%}$ (this value sits close to the overall default rate in the training data).
- **Why does game theory speak of a "payout" (+30.7 percentage points) to distribute?** In Shapley's original 1953 economic game, a team might jointly earn €56,800 whereas without collaboration only a base amount of €26,100 would arise; the surplus to divide fairly is therefore the jointly created **extra payout of +€30,700**. Transferred to Machine Learning, "payout" does **not** mean money, but purely mathematically the **prediction difference to be explained** between the specific individual prediction ($f(x_4) = \mathbf{56.8\%}$) and the overall baseline risk ($\phi_0 = \mathbf{26.1\%}$), which here is exactly **+30.7 percentage points**. For the **21-year-old career starter loan application**, some features push that difference upward (positive sign) while others pull it downward (negative sign); summed together, all 18 individual contributions equal exactly +30.7 percentage points.
- **How does SHAP measure the contribution $\phi_j(x_i)$ of a single feature?** SHAP considers every possible subset (*coalition*) of the remaining features and asks each time: *by how much does the expected model prediction shift when feature $j$ enters that subset with this person's concrete value?* The weighted average of that marginal change across all joining orders is the **SHAP value $\phi_j(x_i)$** [@shapley1953value; @lundberg2017shap].

As the **only** additive attribution method, this allocation simultaneously satisfies four mathematical guarantees (axioms [@shapley1953value; @lundberg2017shap]):
1. **Local Accuracy (*Efficiency / Sum Guarantee*):** The baseline value plus all $p$ SHAP contributions equal the model prediction **exactly, with zero rounding gap**:
   $$f(x_i) = \phi_0 + \sum_{j=1}^{p} \phi_j(x_i)$$
2. **Null Player (*Dummy*):** A feature that never changes the model output in any coalition is guaranteed to receive $\phi_j = 0$.
3. **Symmetry:** Two features that have the identical effect in every coalition receive the exact same SHAP value.
4. **Consistency (*Monotonicity*):** If you modify a model so that a feature's marginal contribution stays the same or increases in every coalition, its SHAP value can never decrease.

:::slides-only{minutes="3.0" subtitle="Unique and gap-free decomposition of every single prediction"}
### SHAP: Game-Theoretically Fair Attribution for Every Prediction
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Example: 21-Year-Old Career Starter Application [@lundberg2017shap]</strong>
<ul>
<li><strong>Profile (<code>X_test[4]</code>):</strong> Age 21, 1,049 DM loan, 18 mo. duration, overdrawn checking account (actually repaid on time!).</li>
<li><strong>Baseline risk φ<sub>0</sub> = 26.1% → Prediction 56.8%:</strong> Model rates his default risk <strong>+30.7 pp</strong> above the customer average (rejection).</li>
<li><strong>Fair split:</strong> SHAP distributes those +30.7 pp across all feature coalitions onto the 18 application fields.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Three Guarantees over LIME [@shapley1953value; @lundberg2020treeshap]</strong>
<ol>
<li><strong>Exact sum:</strong> Baseline + sum of all SHAP values = model prediction (exact to 6 decimal places!).</li>
<li><strong>Reproducible:</strong> No random radius σ; the same application always gets the exact same explanation.</li>
<li><strong>Fast on trees:</strong> <code>TreeSHAP</code> [@lundberg2020treeshap] computes exact values for ensembles in milliseconds.</li>
</ol>
</div>
</div>
</div>

> **Reading rule for SHAP values:** The **sign** shows the direction (+ pushes default risk up, − pushes it down), and the **magnitude** shows the strength in percentage points!
<!-- notes -->
The team-payout intuition clicks right away: between the average customer (26.1%) and our concrete application (56.8%), there is an exact gap of +30.7 percentage points. SHAP allocates those +30.7 points across the 18 application fields without a single tenth of a point left unaccounted for.
:::

Let us inspect the result in Figure 4 (right) using the **`TreeSHAP` waterfall plot** for our **21-year-old career starter loan application**: starting from the baseline risk of **26.1%**, the main upward drivers are **Age = 21 yrs (+13.2%)**, **Checking account < 0 DM (+12.8%)**, **Housing = Rent (+4.6%)**, **Savings < 100 DM (+4.4%)**, and **Loan duration = 18 mo. (+3.9%)**, while **on-time prior external credits** (historically coded as `A34`, "critical account / other credits existing", stored as `kritisches_konto` in `german_credit.csv`) pull the risk down by **−8.6%**. Summed together, we land with zero discrepancy at exactly **56.8%** (across all 250 test cases, the maximum sum error is 0.000000).

:::slides-and-book{minutes="3.0" subtitle="Single-case explanation on real credit data" title="LIME Tangent vs. Exact TreeSHAP Waterfall on a Real Loan Application"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/09-lime-vs-shap-mechanik.png" alt="Two-panel comparison: Left 1. LIME on a non-linear 2D decision boundary with the explained star point x*, locally weighted neighbor points, and two sharply tilted linear surrogate lines depending on radius sigma (0.19 vs. 0.58); Right 2. Exact TreeSHAP waterfall for the 21-year-old career starter loan application from UCI German Credit: starting at baseline E(f(X)) = 26.1%, Age = 21 yrs (+13.2%), Checking account < 0 DM (+12.8%), on-time credit history (−8.6%), Rent (+4.6%), Savings < 100 DM (+4.4%), Duration 18 mo. (+3.9%), remaining 12 features (+0.3%) up to final value f(x) = 56.8% -> Rejected" />
<span class="ml-caption"><strong>Figure 4:</strong> Local tangent approximation of <strong>LIME</strong> [@ribeiro2016lime] including its sensitivity to the neighborhood radius σ (left); exact <code>TreeSHAP</code> waterfall [@lundberg2020treeshap] for the <strong>21-year-old career starter loan application</strong> (<code>X_test[4]</code>) from the <strong>UCI German Credit dataset</strong> [@hofmann1994germancredit] (right).</span>
</div>

> **Concrete reading (26.1% → 56.8%):** Loan officers and applicants see the decisive feature values immediately: **Age = 21 yrs (+13.2%)**, **Checking account < 0 DM (+12.8%)**, and **Housing = Rent (+4.6%)** push the risk above the 50% threshold, even though **on-time prior credits (−8.6%)** pull against it.
<!-- notes -->
Point out the interaction in the waterfall plot on the right: neither young age alone (26.1 + 13.2 = 39.3%) nor the overdrawn checking account alone (26.1 + 12.8 = 38.9%) would have pushed the application over the 50% rejection threshold; only the combination of both values produces 56.8%.
:::

:::vertiefung{title="Mathematical & Technical Deep Dive 1: The Shapley Formula Worked Out by Hand on a Concrete 2-Feature Example"}
How does the Shapley formula compute a fair contribution when two features interact non-linearly? Let $P = \{1, \dots, p\}$ be the set of all features and $v(S)$ the expected model prediction when **only the features in subset $S \subseteq P$** are known for person $x$ (unknown features outside $S$ are averaged over). Then **Lloyd Shapley's (1953)** formula [@shapley1953value; @lundberg2017shap] reads:

$$\phi_j(x) = \sum_{S \subseteq P \setminus \{j\}} \frac{|S|!\,(p - |S| - 1)!}{p!}\,\Bigl(v\bigl(S \cup \{j\}\bigr) - v(S)\Bigr)$$

**Concrete worked example with $p = 2$ features (A = Checking account < 0 DM, B = Age 21 yrs):**
- With no known application features ($S = \emptyset$), the baseline risk is $v(\emptyset) = \mathbf{26\%}$.
- Knowing only A raises the prediction to $v(\{A\}) = \mathbf{40\%}$ (+14 points); knowing only B raises it to $v(\{B\}) = \mathbf{38\%}$ (+12 points).
- When **both appear together** ($S = \{A, B\}$), they reinforce each other non-linearly in the tree ensemble to $v(\{A, B\}) = \mathbf{58\%}$ (an extra $+6\%$ synergy effect!).
- There are $2! = 2$ possible joining orders into the team:
  1. Order *(A first, then B)*: A contributes $40 - 26 = +14\%$; B contributes upon joining $58 - 40 = +18\%$.
  2. Order *(B first, then A)*: B contributes $38 - 26 = +12\%$; A contributes upon joining $58 - 38 = +20\%$.
- **Average across both orders:** $\phi_A = \frac{14 + 20}{2} = \mathbf{+17\%}$ and $\phi_B = \frac{18 + 12}{2} = \mathbf{+15\%}$. The non-linear synergy of $+6\%$ is split evenly ($+3\%$ per feature), and $\phi_0 + \phi_A + \phi_B = 26 + 17 + 15 = \mathbf{58\%}$ recovers the model prediction with zero remainder!
- **Computational cost in practice:** In general model-agnostic `KernelSHAP`, the number of subsets $S$ grows as $2^p$ (for $p = 30$, over a billion subsets, which is why sampling approximations are used there [@strumbelj2014shapley; @lundberg2017shap]). For Decision Trees, Random Forests, and Gradient Boosting, **`TreeSHAP`** exploits the tree branching structure directly and computes **exact** Shapley values in polynomial time $\mathcal{O}(T L D^2)$ within milliseconds (**Lundberg et al., 2020** [@lundberg2020treeshap]; formula summary also in **Appendix B**).
:::

#### From Single Case to Overall Model: SHAP Beeswarm & Counterfactual Explanations

A single waterfall plot (Figure 4, right) explains only **one** application at a time. When we compute local `TreeSHAP` values for **all 250 unseen test applications** in our credit dataset and plot them together, however, 250 individual explanations merge into a complete X-ray of the entire model (**Figure 5** [@lundberg2020treeshap]). Unlike a simple importance ranking, this plot shows not only *how strongly* a feature acts on average, but also *in which direction* high or low feature values shift the risk estimate:

:::slides-and-book{minutes="2.5" subtitle="Aggregating local points into a global overview" title="From Single Case to Whole Model: SHAP Beeswarm & Counterfactual Explanation"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/09-shap-beeswarm-german-credit.png" alt="Two-panel TreeSHAP global evaluation across all 250 test applications of UCI German Credit: Left 1. Global magnitude as a bar chart of mean absolute contribution mean(|SHAP|) in percentage points (Checking Account Balance 9.0%, Loan Duration 6.0%, Credit Amount 5.3%, Savings Balance 4.3%, Loan Purpose 4.0%, Credit History 3.2%, Age 3.0%, Employment Duration 2.6%); Right 2. SHAP Beeswarm dot cloud per feature with color scale from blue (low value / Cat. A) to amber (high value / Cat. B), showing direction and spread for every single test case" />
<span class="ml-caption"><strong>Figure 5:</strong> Global <code>TreeSHAP</code> analysis [@lundberg2020treeshap] across all 250 test applications of the <strong>UCI German Credit dataset</strong> [@hofmann1994germancredit]: average magnitude mean(|φ<sub>j</sub>|) (left) and the <strong>Beeswarm plot</strong> (right), combining magnitude, sign (left of the zero line lowers risk, right raises risk), and feature value (blue = low, amber = high) for all 250 individual cases.</span>
</div>

> **How SHAP and counterfactuals work together [@wachter2017counterfactual]:** SHAP explains retrospectively *"Why does the model estimate my **loan default probability** at 56.8% (rejection)?"*; the **counterfactual explanation** answers concretely *"With a 12-month instead of an 18-month duration, the estimated default risk drops to 31.4% (below $\tau = 50\%$ → approval)"*.
<!-- notes -->
In the beeswarm plot on the right, compare two rows directly: for Loan Duration (row 2), amber dots (long duration) sit on the right in the risk-increasing zone; for Age (row 7), blue dots (young age) sit on the right of the zero line!
:::

Let us read both halves of Figure 5 step by step:
1. **Left bar chart (Global magnitude $\text{mean}(|\phi_j|)$):** For each feature, the absolute values of all 250 SHAP values are averaged. You see the average unsigned influence at a glance (Checking Account Balance leads at 9.0 percentage points ahead of Loan Duration at 6.0% and Credit Amount at 5.3%), but the left chart alone does not yet show *which feature values* raise or lower default risk.
2. **Right dot cloud (SHAP Beeswarm):** Each row holds 250 individual dots (one per test application; where many applications cluster at the same horizontal position, the dots stack vertically like a swarm of bees). The vertical **zero line (0%)** separates contributions that **lower** estimated default risk (left, negative) from contributions that **raise** default risk (right, positive).
3. **Color scale (Blue to Amber):** Color encodes the *feature value* of each application (blue = low numeric value such as short duration or young age; amber = high numeric value such as long duration or older age).
4. **Concrete reading of two rows:** For Loan Duration (row 2), the **amber dots** (long durations) lie far to the right in the risk-increasing region; for Age (row 7), the pattern reverses: the **blue dots** (low age = young career starters) lie to the right of the zero line and increase the model's estimated default risk.

#### 3. Counterfactual Explanations (Wachter et al., 2018 [@wachter2017counterfactual])

While SHAP breaks down retrospectively *how the estimated default probability of 56.8% came about*, a rejected customer immediately asks a forward-looking question: **"What specifically would have to change in my application for the loan to be approved?"**

That is precisely the question answered by a **Counterfactual Explanation** (*what-if explanation*, **Sandra Wachter, Brent Mittelstadt, and Chris Russell, 2018** [@wachter2017counterfactual]): it searches for a nearby neighbor point $x'$ that differs from the original application $x$ in **as few features as possible** while bringing the model prediction below the decision threshold $\tau = 0.50$ ($f(x') < \tau$). In practice, distinguishing between **actionable** and **immutable (non-actionable)** features is essential [@wachter2017counterfactual; @molnar2025iml]:

| Tested change on the **21-year-old career starter application** (`X_test[4]`: 1,049&nbsp;DM, 18&nbsp;mo., Checking < 0&nbsp;DM) | New model risk $f(x')$ | New decision | Practically actionable for the applicant? |
|---|---|---|---|
| *Unchanged (Age = 21&nbsp;yrs, Checking < 0&nbsp;DM, Duration = 18&nbsp;mo.)* | **56.8%** | Rejected | Starting state (actually repaid on time) |
| *Change only Age from 21 to 30&nbsp;years* | 49.7% | Approved (< 50%) | **No (*immutable*):** A person cannot change their age; completely useless as advice! |
| **Option A:** Bring checking account to **≥ 200&nbsp;DM** before applying | **46.5%** | **Approved (< 50%)** | **Yes (*actionable*):** e.g., wait until after the first paycheck arrives |
| **Option B:** Shorten loan duration from 18 to **12&nbsp;months** | **31.4%** | **Approved (< 50%)** | **Yes (*actionable*):** higher monthly payment with shorter commitment |
| **Option A + B combined** (Checking ≥ 200&nbsp;DM **and** 12&nbsp;months duration) | **23.2%** | **Clear direct approval** | **Yes (*actionable*):** cuts estimated default risk by more than half |

A well-designed counterfactual system freezes immutable features such as age or past credit history during the search and proposes only **realistic, actionable options** like Option A or Option B that affected individuals can actually change [@wachter2017counterfactual].

In Python, a complete `TreeSHAP` audit including verification of the local sum guarantee takes only a few lines:

```python
import numpy as np
import shap

# 1. Create an exact TreeExplainer for the trained Gradient Boosting model
explainer = shap.TreeExplainer(
    gb_pipeline.named_steps["clf"],
    X_train_encoded,
    model_output="probability",  # Contributions directly in percentage points instead of logits!
)

# 2. Compute SHAP values for all unseen test applications
shap_values = explainer.shap_values(X_test_encoded)
base_risk = float(np.mean(explainer.expected_value))

# 3. Sum check (Local Accuracy): baseline + sum of all SHAP values == model prediction
p_pred = gb_pipeline.predict_proba(X_test)[:, 1]
assert np.allclose(base_risk + shap_values.sum(axis=1), p_pred, atol=1e-5)
```

The argument `model_output="probability"` is particularly valuable for reports to business stakeholders: without it, `TreeExplainer` outputs Gradient Boosting attributions in hard-to-read **log-odds (logits, Lecture 05)**; passing the background sample `X_train_encoded` converts every single contribution directly into **percentage points**, whose exact sum is verified against `predict_proba` on the final line.

#### 4. Mandatory Warning for Every Practical Presentation: SHAP $\neq$ Causality!

Clear as SHAP charts are, project reports routinely misread them as causal proof [@molnar2025iml]:
1. **SHAP describes the model's calculation logic, not cause and effect in the world:** If a hospital model learns that patients receiving a certain ICU emergency drug die more often (simply because only critically ill patients receive that emergency drug!), the drug gets a strongly positive risk SHAP value. Withholding the drug would be fatal: it is a **severity indicator (*Confounder*, Lecture 02)**, not a cause of harm. Likewise, a positive risk SHAP value for a 36-month loan duration does not mean a bank will halve defaults by forcing every customer into 12-month contracts (which would triple monthly installments and push many borrowers into default).
2. **Strongly correlated columns split importance:** If a table includes both monthly income and annual income, a tree ensemble splits the effect across both columns or relies mostly on one of them. A small SHAP value means only *"this model barely used this column"*, not *"the quantity is irrelevant in reality"*.
3. **Implausible feature combinations under independent perturbation:** Model-agnostic methods (`KernelSHAP`, `LIME`, Permutation Importance) sometimes shuffle column values independently and query the model at unrealistic "ghost points" such as age 19 combined with ≥ 7 years of employment [@molnar2025iml].

:::slides-only{minutes="2.5" subtitle="Three common reasoning errors when interpreting XAI charts"}
### Crucial Limit: SHAP Explains the *Model*, Never Automatically *Causality*!
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. Not a Cause-and-Effect Claim (Lecture 02)</strong>
<ul>
<li><strong>Hospital example:</strong> An emergency drug gets a high risk SHAP value because only critically ill patients receive it.</li>
<li><strong>Credit example:</strong> Forcing customers from 36 down to 12 months triples the monthly payment and can actually <em>increase</em> defaults!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>2. Correlation &amp; Implausible Pairs [@molnar2025iml]</strong>
<ul>
<li><strong>Split attribution:</strong> Two tightly correlated columns (e.g., monthly &amp; annual income) split the SHAP effect between them.</li>
<li><strong>Synthetic test points:</strong> Independent shuffling sometimes evaluates impossible pairs (19 years old + 10 years of work experience).</li>
</ul>
</div>
</div>
</div>

> **Communication rule:** Never write *"Feature $X$ causes +13% risk"*; always state precisely *"For **this model**, feature $X$ shifts the risk estimate by +13 percentage points"*!
<!-- notes -->
That single difference in phrasing separates rigorous data science from dangerous advice in medicine, human resources, and finance.
:::

---

:::slides-only{layout="section" minutes="0.5"}
# 2b. Visual XAI for Image Networks
## Feature Maps, Sanity Checks & Grad-CAM in PyTorch
:::

### Visual XAI for Deep Vision Networks: Feature Maps, Sanity Check, and Grad-CAM

Let us switch from the 18-column credit table to our microscope image from **[Lecture 08](/en/08-computer-vision-cnn/)** with $224 \times 224 \times 3 = 150,528$ color channel values: a SHAP waterfall across 150,528 individual pixels would be completely unreadable. For **Convolutional Neural Networks (CNNs)**, we need explanations in the form of a **two-dimensional attention map (*Heatmap*)** overlaid directly on the original image to highlight which region triggered the class prediction. Let us trace the three stages leading there:

#### 1. Looking Into Intermediate Layers: Raw Feature Maps (Early vs. Middle vs. Deep)

**What is a Feature Map, and how is it visualized?** Every convolutional layer in a CNN slides a fixed bank of learned filters across the input image; the two-dimensional output image of a single filter after convolution and `ReLU` is called a **Feature Map** (bright pixels mean that filter fires strongly at that location). Visualizing Feature Maps requires only a pure **forward pass** with no backward gradients: in PyTorch, you attach `register_forward_hook` to capture the output tensor of any intermediate layer directly (compare the CNN layer X-ray demo `08_cnn_layer_xray` in Lecture 08).

Passing an infected blood cell (224 × 224 pixels) through our `MobileNetV2` reveals a fundamental dilemma between spatial resolution and semantic meaning:
- **Early convolutional layer (`features[1]`, 112 × 112 pixels, 16 channels, Figure 6, Panels 2 & 3):** The maps crisply outline the cell rim and the color contrast of the parasite spot. Yet an early layer does not yet know whether that edge contributes to the diagnosis *"Infected"* or gets discarded later.
- **Middle convolutional layer (`features[6]`, 28 × 28 pixels, 32 channels):** The filters assemble initial cell and spot textures, yet remain unrated with respect to the final class.
- **Deep convolutional layer (`features[-1]`, 7 × 7 cells, 1,280 channels, Figure 6, Panel 4):** Right before the classifier sits rich semantic class knowledge, yet no human can look at 1,280 tiny 7×7 blocky grids and tell *which* of those 1,280 maps decided the verdict *"Infected"*.

#### 2. Pixel Saliency and Why a Sanity Check (Randomization Test) Is Mandatory

**What is Pixel Saliency, and how does it work?** Rather than inspecting raw intermediate maps, **Vanilla Pixel Saliency** asks specifically how individual input pixels affect target class $c$: building on **gradient sensitivity analysis** developed for non-linear systems in the 1970s (**Linnainmaa, 1970/1976** [@linnainmaa1976autodiff]; **Werbos, 1974** [@werbos1974backprop]), you use backpropagation (**Lecture 07**) to compute the partial derivative of class score $y^c$ all the way back to each input pixel (**Simonyan et al., 2014** [@simonyan2014saliency]: $\left|\partial y^c / \partial x_{u,v}\right|$). Pixels with large derivatives alter the score most strongly. Because raw pixel derivatives in deep networks yield noisy speckling (Figure 6, Panel 5), visually crisp variants such as **Guided Backpropagation** (**Springenberg et al., 2015** [@springenberg2015guided]), which zero out negative gradients at every `ReLU` layer during the backward pass, became very popular.

In **2018**, however, **Julius Adebayo, Ian Goodfellow, Moritz Hardt, Been Kim, and colleagues** posed a foundational test question at NeurIPS (**Sanity Checks for Saliency Maps** [@adebayo2018sanity]):
> **What is a Sanity Check (randomization test)?** An explanation method is supposed to show *what the model learned from the training data*. If you wipe out all learned knowledge in a network by replacing every weight with **pure random numbers** (so the network only guesses blindly!), the explanation heatmap **must** change fundamentally and lose its focus on the target object.

The outcome of this randomization test on our malaria cell is a textbook lesson in scientific skepticism (Figure 6, bottom row): even though the randomized network in **Panel 6** has never seen a single training image, **Guided Backpropagation** still traces the outline of the blood cell with razor sharpness! Why? Because clipping negative values in both the forward and backward passes behaves mathematically almost like a **data-independent Sobel edge detector** from Lecture 08: the graphic looks impressively crisp to the human eye, yet largely reflects input image edges rather than the model's actual decision logic [@adebayo2018sanity]. **Grad-CAM**, by contrast, passes this exact randomization test cleanly: on the trained network it locks directly onto the parasite inside the cell (Panel 7), whereas on the randomized network it loses that focus completely (Panel 8).

:::slides-and-book{minutes="3.0" subtitle="Why early filters are incomplete and sharp pixel maps can deceive" title="Early vs. Deep Feature Maps & the Sanity Check by Adebayo et al. (2018)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/09-malaria-featuremaps-sanity.png" alt="Eight-panel PyTorch overview on a real infected NIH blood cell (224x224): Top row shows 1. Input image with purple parasite on the right, 2. and 3. crisp early Feature Maps (112x112, cell contour and color contrast), and 4. coarse deep Feature Map (7x7, abstract); Bottom row shows the Sanity Check: 5. Raw Pixel Saliency on the trained network (noisy), 6. Guided Backprop on a completely randomized network (still traces the cell edge sharply!), 7. Grad-CAM on the trained Phase 2 network (hits the parasite accurately), and 8. Grad-CAM on the randomized network (loses focus completely, Sanity Check passed)" />
<span class="ml-caption"><strong>Figure 6:</strong> Early (112×112) vs. deep (7×7) Feature Maps in <code>MobileNetV2</code> (top); the <strong>Sanity Check</strong> [@adebayo2018sanity] (bottom): <code>Guided Backprop</code> [@springenberg2015guided] still highlights crisp cell edges even on random weights (Panel 6), whereas <code>Grad-CAM</code> [@selvaraju2017gradcam] passes the test (Panel 7 vs. 8).</span>
</div>

> **Why this randomization test (*Sanity Check*) [@adebayo2018sanity]?** It tests whether a heatmap actually shows *learned model knowledge* or merely traces light and dark image edges. Replacing all network weights with **random numbers** (the network only guesses!) makes **`Grad-CAM` immediately lose focus on the parasite** (Panel 7 → 8), while **`Guided Backprop` still sharply outlines the cell edge even in a random network** (Panel 6: deceptive edge detector!).
<!-- notes -->
Panel 6 in the bottom middle convinces a lecture hall immediately: this network operates with purely random weights, yet Guided Backpropagation produces a seemingly clever edge image of the cell! That is why we test explanation methods for model faithfulness rather than visual sharpness alone.
:::

#### 3. How Grad-CAM Works (*Selvaraju et al., ICCV 2017* [@selvaraju2017gradcam])

How does **Grad-CAM** (*Gradient-weighted Class Activation Mapping*, **Selvaraju et al., 2017** [@selvaraju2017gradcam], generalizing `CAM` by **Zhou et al., 2016** [@zhou2016cam]) combine high semantic class meaning with spatial location? It hooks directly into the **very last convolutional layer** of the CNN (Figure 7), the final point in the network where data still lives on a two-dimensional spatial grid $U \times V$ (e.g., 7 × 7 cells across $K = 1,280$ feature maps $A^1, \dots, A^K$) before Global Average Pooling collapses all spatial coordinates:

1. **Step 1 (Forward pass to target class $c$):** We feed the image through the CNN, save the $K$ feature maps $A^1, \dots, A^K$ of the last convolutional layer, and read off the unscaled raw class score (**logit $y^c$ *before* Softmax**, e.g., for class $c = \text{Infected}$) at the output. *(Why before Softmax? After Softmax normalization, a probability of 99.9% depends on competing classes as well and has a nearly flat slope close to 0; the raw logit $y^c$ directly measures the undamped evidence for class $c$.)*
2. **Step 2 (Compute importance weight $\alpha_k^c$ per feature map):** Using backpropagation, we compute the partial derivative $\frac{\partial y^c}{\partial A_{u,v}^k}$ of the class score with respect to every cell $(u, v)$ of every map $A^k$ and average across all $U \cdot V$ grid cells (**Global Average Pooling of the gradients**). This gives exactly one number $\alpha_k^c$ for each of the $K$ maps: *how strongly does the score for "Infected" rise when feature map $k$ activates more strongly?*
3. **Step 3 (Weighted sum, `ReLU` filter, and upsampling):** We multiply each map $A^k$ by its weight $\alpha_k^c$, sum across all $K$ maps, clip negative sums to 0 via `ReLU`, and smoothly upsample the resulting 7 × 7 map to the original image size of 224 × 224 [@selvaraju2017gradcam]:

$$
\alpha_k^c = \frac{1}{U \cdot V}\sum_{u=1}^{U}\sum_{v=1}^{V} \frac{\partial y^c}{\partial A_{u,v}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_{k=1}^{K} \alpha_k^c \, A^k\right)
$$

Let us read both formulas symbol by symbol:
- **$A_{u,v}^k$** is the activation value in row $u$, column $v$ of the $k$-th feature map in the last convolutional layer (e.g., a 7 × 7 grid).
- **$\alpha_k^c$** is the average gradient weight of map $k$ for target class $c$ (positive when map $k$ supports class $c$; negative when it argues against class $c$).
- **$\text{ReLU}(\cdot) = \max(0, \cdot)$** retains only image regions with a **net positive influence** on class $c$ (regions supporting the opposite class *"Uninfected"* are zeroed out).

:::slides-and-book{minutes="3.0" subtitle="The standard method for explainable convolutional networks" title="How Grad-CAM Works (Selvaraju et al., 2017)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/09-gradcam-prinzip.drawio.svg" alt="Four-step architectural diagram of Grad-CAM with proper superscripts and subscripts: 1. Input image (blood cell 224x224x3) flows forward into the CNN; 2. Last convolutional layer outputs Feature Maps A^1 through A^K (e.g., 7x7), which still preserve spatial position; 3. Forward to class score y^c (raw logit before Softmax) and backward via derivative dy^c/dA^k + mean over 7x7 to one importance weight alpha_k^c per map; 4. Weighted sum + ReLU -> L_Grad-CAM^c = ReLU(sum_k alpha_k^c * A^k), upsampled from 7x7 to 224x224 as a color attention heatmap" />
<span class="ml-caption"><strong>Figure 7:</strong> Workflow of <strong>Grad-CAM</strong> adapted from <strong>Selvaraju et al.</strong> [@selvaraju2017gradcam] (generalizing <strong>CAM</strong> [@zhou2016cam]): the last convolutional layer unites object semantics with spatial location without modifying the network architecture.</span>
</div>

> **Grad-CAM takeaway:** Works on any convolutional network (regardless of which classification head follows) and shows as a heatmap (**Red/Yellow = strong support for the class**, **Blue = minimal influence**) which image region triggered the prediction. Limitation: fine spatial detail is bounded by the coarse grid of the last convolutional layer (e.g., 7 × 7).
<!-- notes -->
An important detail in Box 3: we always differentiate the raw logit y^c BEFORE the Softmax function! After Softmax, at 99.99% confidence the slope flattens almost to 0, whereas the raw logit y^c preserves full sensitivity to every feature map.
:::

How do you implement this formula in **PyTorch**? Rather than modifying a prebuilt `torchvision` model, you register two small observer functions (*hooks*) on the last convolutional layer (`last_conv_layer`, i.e., `model.features[-1]` for `MobileNetV2`) that capture the `feature_maps` during the forward pass and their `gradients` during the backward pass. Without cryptic one-liners, the complete copy-ready function reads clearly step by step:

```python
import torch
import torch.nn.functional as F

def gradcam_pytorch(model, image_batch, last_conv_layer, target_class: int):
    model.eval()
    saved = {}

    # Two simple helper hooks capture maps A (forward) and gradients G (backward)
    def save_activations(_module, _inputs, output):
        saved["feature_maps"] = output

    def save_gradients(_module, _grad_in, grad_out):
        saved["gradients"] = grad_out[0]

    h_fwd = last_conv_layer.register_forward_hook(save_activations)
    h_bwd = last_conv_layer.register_full_backward_hook(save_gradients)

    # 1. Forward pass (requires_grad_ ensures gradient flow even with a frozen backbone!)
    x_in = image_batch.detach().requires_grad_(True)
    model.zero_grad()
    logits = model(x_in)

    # 2. Backward pass for the raw score y^c of the desired target class
    logits[0, target_class].backward()
    h_fwd.remove()  # Unregister hooks immediately (prevents memory leaks on GPU/MPS)
    h_bwd.remove()

    # 3. Importance weight alpha per map = mean of gradients over height & width (7x7)
    A = saved["feature_maps"][0]          # Shape: [K channels, 7, 7]
    G = saved["gradients"][0]             # Shape: [K channels, 7, 7]
    alpha = G.mean(dim=(1, 2))            # Shape: [K channels] -> 1 weight per map

    # 4. Weighted sum of all K maps + ReLU + normalization to [0, 1]
    weighted_sum = torch.zeros_like(A[0]) # Starts with an empty 7x7 map
    for k in range(A.shape[0]):
        weighted_sum = weighted_sum + alpha[k] * A[k]

    cam = F.relu(weighted_sum).detach()
    return cam / cam.max().clamp(min=1e-8)
```

Notice how transparent the loop in Step 4 is: each of the $K$ feature maps `A[k]` is multiplied by its scalar weight `alpha[k]` and added into the 7 × 7 sum map before `F.relu` clips negative contributions and the final line normalizes values to $[0, 1]$ (in the notebook, you can of course also write this loop compactly as a vectorized product).

:::slides-only{minutes="2.5" subtitle="The four computation steps laid out cleanly in PyTorch"}
### Grad-CAM in PyTorch: Four Clear Steps from Feature Map to Heatmap
<div class="ml-cols">
<div class="ml-stack">

```python
# 1. Forward pass to raw score (logit) of target class c
logits = model(x_in)

# 2. Backward pass: collect gradients at last conv layer
model.zero_grad()
logits[0, target_class].backward()

# 3. Mean over 7x7 cells -> 1 weight alpha[k] per map
alpha = gradients.mean(dim=(1, 2))

# 4. Weighted sum of all maps A[k] + ReLU
cam = sum(alpha[k] * feature_maps[k] for k in range(K))
cam = torch.relu(cam)
```

</div>
<div class="ml-stack">
<div class="ml-card">
<strong>What Happens in the Four Steps?</strong>
<ol>
<li><strong>Forward pass:</strong> Captures the 7 × 7 <code>feature_maps</code> of the last convolutional layer.</li>
<li><strong>Backward pass:</strong> Uses <code>.backward()</code> to measure how sensitive class <em>c</em> is to each map.</li>
<li><strong>Spatial average:</strong> Condenses each gradient map into one channel weight <code>alpha[k]</code>.</li>
<li><strong>Weighted sum + ReLU:</strong> Adds the weighted maps and keeps only positive drivers.</li>
</ol>
</div>
</div>
</div>

> **Universally applicable:** For `MobileNetV2`, pick `model.features[-1]`; for `ResNet50`, pick `model.layer4[-1]`. The complete function including PyTorch hooks is ready to copy in the book and notebook!
<!-- notes -->
Laid out this cleanly, everyone in the lecture hall sees the one-to-one mapping between our 4-box diagram on the previous slide and the PyTorch code: Forward -> Backward -> Average -> ReLU Sum!
:::

---

## Algorithmic Bias, Fairness, and Legal Framework

*Level 2: Sources of Bias, Proxy Variables, Impossibility Theorem & EU AI Act*

:::slides-only{layout="section" minutes="0.5"}
# 3. Bias, Fairness & AI Regulation
## How Distortions Arise, Why Dropping Columns Can Fail & the EU AI Act
:::

### How Distortions Enter Models: Four Structural Entry Points

As soon as an XAI method reveals what a model relies on, the next audit question follows immediately: **are those learned patterns domain-appropriate and fair?**

In everyday conversation, people associate "bias" with personal intent. In Machine Learning, however, **algorithmic bias** is a structural mechanism: an optimization algorithm holds no moral opinion; it simply compresses the statistical patterns of its training data into model weights with as little loss as possible (**our core thesis**). If data collection, measurement hardware, or the chosen target variable contain historical skews, the model reproduces and scales those exact skews across thousands of decisions per second [@suresh2021harm; @barocas2023fairml]. Along the ML pipeline (**Lecture 06**), **Harini Suresh and John Guttag (2021)** [@suresh2021harm] distinguish **four primary entry points**:

1. **Measurement & Hardware Bias:** Different sites collect data using different devices, lighting conditions, or laboratory protocols. In the chest X-ray study by **Zech et al. (2018)** [@zech2018pneumonia], the model coupled its severity prediction to mobile ICU scanners; in microscopy, differing staining protocols between small rural clinics and university hospitals produce systematically higher error rates on external samples.
2. **Selection & Reject-Inference Bias (Recap Lecture 02):** A historical credit dataset records true repayment behavior exclusively for people **to whom the bank previously granted a loan**. Anyone turned away ten years ago by rigid house rules (such as career starters or freelancers) never had the chance to prove their reliability through on-time repayment and is systematically missing from the positive side of the training dataset.
3. **Label / Proxy-Target Bias:** Often the true domain objective (*"What is the actual medical treatment need or technical maintenance need?"*) cannot be read directly as a number, so teams train instead on a convenient proxy such as *"historical spending in euros"*. If a rural region historically had worse access to medical specialists or field technicians, lower costs accrued there, and the model falsely classifies that underserved region as *"low need"* [@suresh2021harm; @barocas2023fairml].
4. **Feedback Loops in Production:** Once a model runs in production, its predictions shape future training data: sites or customer segments filtered out by the model today generate no positive success records tomorrow, causing an initial imbalance to amplify itself from one model generation to the next.

:::slides-only{minutes="2.5" subtitle="Four structural entry points following Suresh & Guttag (2021)"}
### How Distortions Enter Models: Four Structural Entry Points
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. Data &amp; Measurement Level [@suresh2021harm]</strong>
<ul>
<li><strong>Hardware &amp; site bias:</strong> Differing X-ray scanners (<code>PORTABLE</code> [@zech2018pneumonia]), microscopes, or staining protocols across sites.</li>
<li><strong>Selection bias (<em>Reject Inference</em>):</strong> Banks know true repayment only for <strong>previously approved</strong> borrowers, never for rejected ones (Lecture 02)!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>2. Target-Label &amp; Production Level [@barocas2023fairml]</strong>
<ul>
<li><strong>Biased target variable (<em>Label Bias</em>):</strong> Model predicts historical <em>spending</em> rather than actual <em>need</em> (penalizing underserved groups).</li>
<li><strong>Feedback loop (<em>Self-Amplification</em>):</strong> If a model rejects nearly all young applicants today, that group generates no new repayment records; the next model trains almost exclusively on established cohorts and intensifies rejections of young applicants further.</li>
</ul>
</div>
</div>
</div>

> **Core insight:** Algorithmic bias almost never stems from "malicious code", but from an optimizer faithfully compressing **one-sided samples or mismatched proxy targets** [@suresh2021harm].
<!-- notes -->
All four mechanisms affect every discipline equally: business (credit reject inference), medicine (scanner fleets & spending proxies), and engineering (maintenance feedback loops).
:::

### Why Dropping a Column (*Fairness through Unawareness*) Can Fail Due to Proxy Variables

Suppose a bank discovers that its model treats young career starters (Age ≤ 25 years) harshly and wants to ensure that applicants are not penalized solely because of their age. Many teams reach immediately for the most obvious fix: *"Let's simply delete the `age_years` column from the table before training!"* In the literature, this strategy is called **Fairness through Unawareness** [@barocas2023fairml].

**Why can this simple step fail in practice?** Whether omitting a column actually removes its effect depends on how strongly the remaining columns correlate with the deleted feature:
- If the deleted feature were statistically independent of all remaining columns, dropping it would indeed suffice.
- In real economic, social, and health data, however, features are tightly interwoven. Even without the `age_years` column, our credit form contains numerous **Proxy Variables** that correlate closely with age: short employment tenure (< 1 year), renting instead of owning a paid-off home, low savings (< 100 DM), having no dependents, or typical first-household loan purposes.

Let us measure quantitatively how strong this proxy effect is on our **UCI German Credit dataset** [@hofmann1994germancredit]:
1. If we train a separate audit model **completely without the `age_years` column**, it can still predict from the remaining 17 factual application fields alone whether an applicant is 25 or younger with **ROC-AUC = 0.80**.
2. Removing `age_years` from our actual credit risk model does reduce the false-rejection rate of genuinely reliable career starters (FPR) at threshold $\tau = 0.50$ from 37.0% to **22.2%** (so dropping the column removes the *direct* age penalty), yet through the proxy columns it remains **two and a half times higher** than for reliable established customers (**8.8%**).
3. Even worse would be deleting the attribute from the entire evaluation dataset: without the group column in the audit test set, the organization can **no longer even measure** whether one group is wrongly rejected twice or three times as often! *(For this exact reason, the European legislature used the **Digital Omnibus on AI, Regulation (EU) 2026/1744**, to repeal the earlier narrow Art. 10(5) and replace it with the new, broader **Art. 4a EU AI Act**: it explicitly authorizes both providers and deployers to process special categories of data strictly for bias detection and correction under stringent security and deletion safeguards [@eu2024aiact; @eu2026omnibus].)*

:::slides-only{minutes="2.5" subtitle="Why correlated companion features partially replace dropped columns"}
### Why "Dropping the Column" (*Fairness through Unawareness*) Can Fail Due to Proxies
- **The obvious idea:** To avoid penalizing career starters (≤ 25 yrs) for their age, the team removes the `age_years` column before training.
- **Why this can fail (Proxy Variables [@barocas2023fairml]):** Whenever remaining columns correlate strongly **with age**, ensembles and networks indirectly reconstruct group membership through proxies such as employment < 1 year, renting, savings < 100 DM, or lack of property ownership.
- **Measurement on UCI German Credit [@hofmann1994germancredit]:** The remaining 17 columns predict Age ≤ 25 with **ROC-AUC = 0.80**; false rejections of reliable young payers fall from 37.0% to **22.2%**, yet stay **2.5× higher** than for established borrowers (**8.8%**)!

> **Key audit rule (backed by Art. 4a EU AI Act [@eu2026omnibus]):** Sensitive attributes should not be fed uncritically into model training as inputs, yet must remain available for measurement in **independent fairness audits on the test set** under strict purpose limitation!
<!-- notes -->
Highlight the nuance: dropping the age column does shrink the gap (from 37.0% down to 22.2%), yet nowhere near eliminates it because of correlated proxy features. Teams that drop a column without running a follow-up subgroup audit lull themselves into a false sense of security.
:::

### What Does "Fair" Mean? Three Criteria and the Impossibility Theorem

To audit a decision system rigorously for group fairness, we evaluate the **Confusion Matrix from Lecture 06** separately for Group $A$ (e.g., Career Starters ≤ 25 yrs) and Group $B$ (Established Borrowers > 25 yrs). Let $Y = 1$ denote an actual loan default ($Y = 0$: on-time repayment) and $\hat{Y} = 1$ the model warning *"high risk $\rightarrow$ application rejected"* ($\hat{Y} = 0$: *"loan approved"*). Across research, business, and law, **three fairness requirements** stand at the center [@chouldechova2017fair; @kleinberg2017tradeoffs; @barocas2023fairml]:

| Fairness criterion | Intuitive requirement in the credit example | Mathematical condition (Confusion Matrix, Lecture 06) | Underlying perspective |
|---|---|---|---|
| **1. Demographic Parity** (*Statistical Parity*) | *"Both groups should receive loan approvals at the same percentage rate!"* | Equal approval rate: $P(\hat{Y}=0 \mid A) = P(\hat{Y}=0 \mid B)$ | Participation & quota perspective (independent of historical default rates) |
| **2. Equal Opportunity / Equalized Odds** (*Error-Rate Parity*) | *"Someone who **actually repays reliably** ($Y=0$) must not be falsely rejected more often in Group $A$ than in Group $B$!"* | Equal false-rejection rate $\text{FPR}_A = \text{FPR}_B$ (*Equalized Odds* additionally requires equal default detection $\text{TPR}_A = \text{TPR}_B$) | **Equal opportunity for reliable individuals** of equal creditworthiness |
| **3. Calibration / Predictive Parity** (*Equal Risk Standard*) | *"Among all applicants rejected by the model ($\hat{Y}=1$), the share of actual defaults must be equally high in both groups!"* | Equal positive predictive value $\text{PPV}_A = \text{PPV}_B$, i.e., $P(Y=1 \mid \hat{Y}=1, A) = P(Y=1 \mid \hat{Y}=1, B)$ | **Uniform risk standard** for a bank or insurer |

:::slides-only{minutes="3.0" subtitle="Three intuitive requirements built on the Confusion Matrix (Lecture 06)"}
### What Does "Fair" Mean? Three Mathematical Group Criteria [@barocas2023fairml]

| Criterion | Intuitive requirement in the credit example | Metric (Lecture 06) |
|---|---|---|
| **1. Demographic Parity** (*Equal Approval Rate*) | Career starters and established borrowers receive loan approvals at the **same percentage rate** | Equal approval rate $P(\hat{Y}=0)$ |
| **2. Equal Opportunity / Equalized Odds** (*Error-Rate Parity*) | Reliable payers ($Y=0$) are **falsely rejected equally rarely** in both groups | Equal false rejection $\text{FPR}$ (&amp; equal $\text{TPR}$) |
| **3. Predictive Parity / Calibration** (*Equal Risk Standard*) | Among rejected applicants ($\hat{Y}=1$), the **share of actual defaults** is the same in both groups | Equal risk precision $\text{PPV}$ |

> Each of these three demands sounds fair on its own: **(1)** equal approval rate, **(2)** equal chance for reliable payers, **(3)** equal risk standard per rejection.
<!-- notes -->
Take a quick show of hands in the lecture hall on which criterion sounds most convincing, then pose the pivotal question: "Why don't we just program our model to satisfy ALL THREE criteria at the same time?"
:::

Why do we not simply require a good model to satisfy **all three** conditions simultaneously? In **2017**, **Alexandra Chouldechova** [@chouldechova2017fair] and independently **Jon Kleinberg, Sendhil Mullainathan, and Manish Raghavan** [@kleinberg2017tradeoffs] proved a fundamental theorem: **the Fairness Impossibility Theorem**.

> **Theorem (Incompatibility under Unequal Base Rates [@chouldechova2017fair; @kleinberg2017tradeoffs]):** Whenever two groups differ in their real **base rate** of the target event ($\pi_A = P(Y=1 \mid A) \neq \pi_B = P(Y=1 \mid B)$; in our credit dataset: **42.1%** actual default rate among career starters ≤ 25 yrs versus **27.2%** among established borrowers > 25 yrs) and the model is not 100% error-free, **no algorithm in the world** can simultaneously satisfy **1. Demographic Parity (equal approval rates)**, **2. Equalized Odds (equal error rates)**, and **3. Predictive Parity / Calibration (uniform risk standard)**.

Let us see why with a straightforward thought experiment without a single equation:
- Suppose our model's risk score is cleanly **calibrated** for both groups (Criterion 3 holds: among rejected applicants in each group, say 65% are genuine defaults).
- Because the younger group actually has a higher proportion of defaults (42.1% versus 27.2%), a calibrated model must issue high-risk warnings more frequently in that group overall (so Criterion 1, equal approval rate, is already violated).
- Since no model separates good and bad payers perfectly, those more frequent warnings in the higher-base-rate group inevitably push **a higher percentage of reliable payers above the rejection threshold by mistake** ($\text{FPR}_{\text{Young}} > \text{FPR}_{\text{Established}}$, so Criterion 2 is violated too).
- Conversely, if we raise the rejection threshold $\tau_{\text{Young}}$ for young applicants (for example, rejecting only above $\tau_{\text{Young}} = 0.65$ instead of $\tau = 0.50$) until good young payers are falsely rejected no more often than established borrowers (Criterion 2 satisfied), the smaller set of rejected young applicants now consists almost exclusively of extreme-risk cases: as a result, positive predictive value (PPV) shifts sharply, and uniform calibration (Criterion 3) breaks down. *Domain experts, ethicists, and legal teams must therefore decide and document upfront which of the three fairness goals takes priority in the specific use case.*

:::slides-only{minutes="3.0" subtitle="Why fairness is not a purely technical optimization problem"}
### The Fairness Impossibility Theorem (Chouldechova 2017; Kleinberg et al. 2017)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>The Mathematical Theorem [@chouldechova2017fair; @kleinberg2017tradeoffs]</strong>
<ul>
<li><strong>Premise:</strong> Two groups have different real default rates (German Credit overall: <strong>42.1% vs. 27.2%</strong>), and no model is 100% error-free.</li>
<li><strong>Provable result:</strong> No model can simultaneously achieve <strong>1. equal approval rates</strong>, <strong>2. equal false rejection of good payers (FPR)</strong>, and <strong>3. an equal risk standard (PPV)</strong>!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>What This Means in Practice [@barocas2023fairml]</strong>
<ul>
<li><strong>No "fairness switch" in Python:</strong> Pushing one gap to 0% via threshold τ inevitably widens one of the other gaps.</li>
<li><strong>Deliberate choice required:</strong> <strong>Domain experts</strong>, ethicists, and legal counsel must <strong>define and document upfront</strong> which fairness objective takes priority for the deployment.</li>
</ul>
</div>
</div>
</div>

> **Practical consequence:** As soon as two groups experience the risk event at different rates (42.1% vs. 27.2%), no algorithm can satisfy all three fairness goals at once. Humans must make a justified decision on whether equal approval rates, equal opportunity for reliable payers, or a uniform risk standard comes first.
<!-- notes -->
This result is critical for business, public administration, and law: you cannot simply tell an engineering team "make the model fair in every respect!"; the organization must transparently decide and document which competing criterion takes priority.
:::

:::vertiefung{title="Mathematical & Technical Deep Dive 2: The Three-Line Algebraic Proof of the Impossibility Theorem (Chouldechova 2017)"}
Why do unequal base rates $\pi = P(Y = 1)$ strictly rule out equal calibration ($\text{PPV}$) together with equal error rates ($\text{FPR}, \text{TPR}$)? Write down the Confusion Matrix rates from **Lecture 06** for a group with default share $\pi$ and repayment share $(1 - \pi)$:
- Among the $\pi$ actual defaults, the model catches fraction $\text{TPR}$, giving $\pi \cdot \text{TPR}$ true positives overall.
- Among the $(1 - \pi)$ reliable payers, the model falsely rejects fraction $\text{FPR}$, giving $(1 - \pi) \cdot \text{FPR}$ false positives overall.
- The **positive predictive value (*Predictive Parity*)** is the share of true defaults among all rejected applicants:

$$\text{PPV} = \frac{\pi \cdot \text{TPR}}{\pi \cdot \text{TPR} + (1 - \pi) \cdot \text{FPR}}$$

Solving this fraction for the **false-rejection rate $\text{FPR}$** (**Chouldechova, 2017, Equation 2.6** [@chouldechova2017fair]) yields the exact identity:

$$\text{FPR} = \frac{\pi}{1 - \pi} \cdot \frac{1 - \text{PPV}}{\text{PPV}} \cdot \text{TPR}$$

Read this equation factor by factor:
- If we require **equal calibration** ($\text{PPV}_A = \text{PPV}_B$, with $0 < \text{PPV} < 1$) and **equal default-detection rate** ($\text{TPR}_A = \text{TPR}_B > 0$), then the last two factors are **identical** for Group $A$ and Group $B$.
- Whenever the two groups differ in their real base rate ($\pi_A \neq \pi_B$; in our dataset $\frac{0.421}{0.579} = 0.727$ for career starters versus $\frac{0.272}{0.728} = 0.374$ for established borrowers), however, the leading odds factor $\frac{\pi}{1-\pi}$ is nearly **twice as large** in the younger group! Consequently, $\text{FPR}_A$ **must** also be nearly twice as high as $\text{FPR}_B$: $\text{FPR}_A = \text{FPR}_B$ is mathematically impossible (see also **Appendix B**).
:::

---

### Legal Framework in Europe: EU AI Act & GDPR Article 22

In the European Union, explainability, bias control, and human oversight are binding law. In practice, two regulations interlock directly:

#### 1. The EU Artificial Intelligence Act (*EU AI Act*, Regulation (EU) 2024/1689 [@eu2024aiact] + *Digital Omnibus on AI*, Regulation (EU) 2026/1744 [@eu2026omnibus])

Published on July 12, 2024 and in force since August 1, 2024, the **EU AI Act** does **not regulate a specific mathematical formula** (a Decision Tree and a deep neural network face the exact same legal standard); instead, it classifies systems into four risk tiers according to their **intended purpose and risk of harm to fundamental rights, health, and safety** (Figure 8):

- **Tier 1: Unacceptable Risk (Prohibited AI Practices, Art. 5, applicable since February 2, 2025, with expansion since December 2, 2026):** Which AI practices are explicitly banned in the EU? Article 5 prohibits:
  1. *Subliminal, purposefully manipulative, or deceptive techniques* that materially distort a person's behavior and cause significant harm,
  2. *Exploitation of vulnerabilities of vulnerable groups* due to age, disability, or a specific social or economic situation,
  3. *General social scoring* (evaluating individuals based on social behavior or inferred personality characteristics with detrimental treatment in unrelated contexts),
  4. *Individual criminal-offense risk prediction* based solely on profiling or personality traits rather than objective, verifiable criminal conduct,
  5. *Untargeted bulk scraping of facial images* from the internet or CCTV footage to build facial recognition databases,
  6. *Emotion recognition in the workplace and educational institutions* (including schools and universities, except for strictly medical or safety reasons),
  7. *Biometric categorization* to deduce sensitive attributes (such as political opinions, religion, or sexual orientation) as well as *real-time remote biometric identification in publicly accessible spaces* for law enforcement (outside narrowly defined judicial exceptions for the most serious crimes or imminent threats to life),
  8. *Generation or manipulation of non-consensual intimate imagery* (*deepfake abuse*) as well as *child sexual abuse material (CSAM)* (added by Regulation (EU) 2026/1744, applicable since December 2, 2026 [@eu2026omnibus]).
  *(In parallel, **Art. 4**, as refined by Regulation (EU) 2026/1744, obligates providers and deployers to foster role- and context-specific **AI Literacy** among their staff without imposing a rigid formal certification requirement [@eu2024aiact; @eu2026omnibus].)*
- **Tier 2: High-Risk AI Systems (permitted only under strict obligations, Art. 6, Annex I & Annex III):** This tier covers both safety components of regulated products (**Annex I**, e.g., **medical devices and in-vitro diagnostics** such as clinical malaria screening, elevators, aviation, and vehicles) and standalone AI systems in eight fundamental-rights-sensitive areas (**Annex III**): including **recruitment, promotion, and task allocation (HR)**, **admissions and exam grading in schools and universities**, **creditworthiness evaluation and credit scoring of natural persons (Annex III No. 5(b))**, risk assessment in health and life insurance, critical infrastructure, justice, and migration. *Current compliance timeline:* While obligations for **General-Purpose AI (GPAI) models (Chapter V)** took effect on August 2, 2025, the European legislature used the **Digital Omnibus on AI (Regulation (EU) 2026/1744 of July 2026)** [@eu2026omnibus] to set the binding application date for **Annex III High-Risk AI Systems to December 2, 2027** (and for **Annex I product-embedded AI to August 2, 2028**) so that harmonized European conformity standards are ready in time.
- **Tier 3: Limited Risk (Specific Transparency Obligations, Art. 50, fully applicable since August 2 / December 2, 2026):** Systems interacting directly with people (such as customer-service chatbots) must clearly disclose that the user is interacting with an AI system; artificially generated or manipulated audio, image, and video content (*deepfakes*) must be marked in a machine-readable format as synthetic (the grace period for legacy systems under Art. 50(2) / Art. 111(4) also expired on December 2, 2026; more on this in **Lecture 11**).
- **Tier 4: Minimal Risk (no additional AI Act approval obligations):** The vast majority of everyday business and industrial applications (spam filters, product recommendations, inventory and demand forecasting, predictive machine maintenance without safety risk to people) sit in this unrestricted base tier.

:::slides-and-book{minutes="3.0" subtitle="Four risk tiers by intended purpose & timeline 2025 to 2028" title="The EU AI Act at a Glance: Risk Pyramid & Legal Status (Reg. 2024/1689 + 2026/1744)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/09-eu-ai-act-risikopyramide.drawio.svg" alt="Four-tier risk pyramid of the EU AI Act (Regulation (EU) 2024/1689 + Digital Omnibus Regulation (EU) 2026/1744): Top 1. Unacceptable Risk PROHIBITED (Art. 5, since Feb 2, 2025, incl. social scoring, manipulation, emotion recognition in workplace & education, facial scraping, plus AI Literacy duty Art. 4); Tier 2. High-Risk AI Systems STRICT OBLIGATIONS (Art. 6, Annex I & III: credit scoring, HR, education, medical devices; duties for data governance, documentation, logging, transparency & Human-in-the-Loop Art. 14; timeline under Reg. 2026/1744: Annex III from Dec 2, 2027, Annex I from Aug 2, 2028); Tier 3. Limited Risk TRANSPARENCY OBLIGATIONS (Art. 50, since Aug 2, 2026, GPAI since Aug 2, 2025: chatbots & deepfake labeling); Base 4. Minimal Risk UNRESTRICTED USE (spam filters, inventory forecasts, recommendations; general law such as GDPR Art. 22 still applies)" />
<span class="ml-caption"><strong>Figure 8:</strong> The four risk tiers of the <strong>EU Artificial Intelligence Act</strong> [@eu2024aiact] including the updated compliance dates from the <strong>Digital Omnibus on AI</strong> [@eu2026omnibus]. Classification always depends on the <strong>intended use case</strong>, never on the mathematical model type.</span>
</div>

> **Classification of our two use cases:** Both a clinical **malaria diagnostic system** (medical device, Annex I) and a **creditworthiness scoring system** (Annex III No. 5(b)) fall into **Tier 2 (High-Risk AI Systems)** when deployed in practice!
<!-- notes -->
Important practical update for the 2026/27 term: older 2024 summaries still quote August 2026 across the board for High-Risk AI. With Amending Regulation (EU) 2026/1744 (Digital Omnibus on AI), students know the actual current timeline: prohibited practices (Art. 5), AI literacy (Art. 4), GPAI, and transparency (Art. 50) already apply; Annex III High-Risk AI Systems must be fully compliant by December 2, 2027.
:::

#### 2. What Follows Technically from High-Risk Obligations (Art. 9 to 15 AI Act) and GDPR Article 22?

For engineers and business teams, the statutory articles translate directly into the tools of this chapter:
- **Risk Management, Data Governance & Bias-Auditing Data (Art. 9, Art. 10 & new Art. 4a EU AI Act):** Training, validation, and test datasets must be representative of the target population and undergo documented checks for **systematic biases and subgroup errors**. To prevent data-protection law from blocking those audits, **Art. 4a EU AI Act** (inserted by Regulation (EU) 2026/1744 in place of the repealed Art. 10(5)) gives providers and deployers an explicit legal basis to process special categories of personal data strictly for bias detection and correction, subject to strict security, access-control, and deletion safeguards [@eu2026omnibus].
- **Technical Documentation, Logging & Transparency for Deployers (Art. 11 to 13 EU AI Act):** Deployers must be able to see which input features the system uses, how accuracy and error rates break down **separately across relevant subgroups**, and in which situations the system cannot be trusted.
- **Effective Human Oversight (Art. 14 EU AI Act):** High-Risk AI Systems must be designed so that trained humans can understand, challenge, and override suggestions at any time. The statute explicitly warns against **Automation Bias**, the psychological tendency to rubber-stamp machine recommendations under time pressure: without an intelligible XAI view (such as `Grad-CAM` on a microscope image or a `TreeSHAP` waterfall on a loan application), human oversight degenerates into an empty formality.
- **Article 22 GDPR & CJEU SCHUFA Judgment (already binding today for every personal scoring system!) [@eu2016gdpr; @eugh2023schufa]:** Regardless of EU AI Act transition dates, Art. 22 GDPR has protected every person since 2018 from being subject to a **solely automated individual decision (including profiling)** with legal or similarly significant effects (such as an automatic loan rejection, a decisive credit-bureau score under **CJEU judgment C-634/21 (SCHUFA, 2023)** [@eugh2023schufa], or unchecked ad profiling as in the Xandr case from **Lecture 03** [@keegan2023xandr]). Wherever the law exceptionally permits automated screening, the controller must guarantee **three data-subject rights** (reinforced by the right of access under **Art. 15(1)(h) GDPR**): **(1)** meaningful information about the logic involved, **(2)** the right to express one's point of view, and **(3)** the right to contest the decision and obtain genuine human review [@eu2016gdpr; @wachter2017counterfactual].

:::slides-only{minutes="2.5" subtitle="What developers and business teams must implement in practice"}
### High-Risk Obligations (Art. 9–15 AI Act) & GDPR Article 22
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>5 Core Obligations for High-Risk AI [@eu2024aiact]</strong>
<ol>
<li><strong>Risk management (Art. 9):</strong> Continuous risk assessment across the full lifecycle.</li>
<li><strong>Data governance (Art. 10 &amp; 4a):</strong> Representative splits &amp; documented <strong>bias audits</strong> [@eu2026omnibus].</li>
<li><strong>Docs &amp; logging (Art. 11/12):</strong> Complete traceability of data &amp; model versions.</li>
<li><strong>Transparency (Art. 13):</strong> Disclosure of subgroup error rates &amp; system limits.</li>
<li><strong>Human oversight (Art. 14):</strong> <em>Human-in-the-Loop</em> + safeguards against rubber-stamping (<em>Automation Bias</em>).</li>
</ol>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>GDPR Art. 22 (already applies to every scoring system!) [@eu2016gdpr]</strong>
<ul>
<li><strong>Principle:</strong> No purely automated decisions with major legal or life impact (e.g., loan rejection, résumé filtering, profiling [@keegan2023xandr; @eugh2023schufa]).</li>
<li><strong>Where permitted, 3 mandatory rights for individuals:</strong><br/>1. <strong>Meaningful info on the decision logic</strong> (SHAP / counterfactuals [@wachter2017counterfactual]),<br/>2. <strong>Express one's point of view</strong>,<br/>3. <strong>Genuine review by a human</strong>!</li>
</ul>
</div>
</div>
</div>

> **Practical takeaway:** XAI tools (`Grad-CAM`, `TreeSHAP`, counterfactuals) and subgroup audits are not academic extras; they are the concrete **engineering instruments** for complying with **Art. 10 to 14 EU AI Act** and **Art. 22 GDPR**!
<!-- notes -->
Important point on Art. 14 EU AI Act ("Automation Bias"): it is legally NOT sufficient for a clerk to approve 300 unexplained AI rejections per hour by tapping Enter every few seconds. Genuine human oversight requires the software to present the reasons behind a recommendation clearly to the human reviewer.
:::

---

## Case Study: Two Practical Use Cases in Medicine and Credit Scoring

*Level 2: End-to-End Application with Diagnosis, Live Labs, Trade-offs & Legally Compliant Solution*

:::slides-only{layout="section" minutes="0.5"}
# 4. Two Practical Use Cases
## Use Case 1: Feature Maps, Grad-CAM & ViT Attention · Use Case 2: German Credit SHAP & Fairness Audit
:::

Let us now bring all tools from this chapter together in **two complementary real-world case studies**: first on our **Computer Vision models from Lecture 08** (`MobileNetV2`, `CompactMalariaCNN`, and `ViT-Tiny` on NIH Malaria [@rajaraman2018malaria]), and then on a **High-Risk credit scoring system** under EU AI Act Annex III No. 5(b) (`UCI Statlog German Credit` [@hofmann1994germancredit]).

### Use Case 1 (Computer Vision): Does Our `MobileNetV2` Look at the Malaria Parasite or at the Cell Rim?

Let us settle the open trust question from **[Lecture 08](/en/08-computer-vision-cnn/)**. There, we trained an ImageNet-pretrained `MobileNetV2` [@sandler2018mobilenetv2] in two phases on NIH blood cells (alongside `EfficientNet-B0`, our custom `CompactMalariaCNN`, and `ViT-Tiny`):
- **Finding in Phase 1 (*Feature Extraction*, frozen backbone):** All convolutional filters from ImageNet stayed untouched (`requires_grad = False`), and only the new linear classification head was trained at 224 × 224 resolution. On the compact Grad-CAM evaluation set (300 test cells from `nih_malaria_patients_mini.npz`; on the full patient test split from **Lecture 08** with 3,585 cells, Phase 2 reached 96.5%), even this fast model achieves **90.3% accuracy** and classifies the infected blood cell in Figure 9 (Panel 1, showing a clear purple *Plasmodium* parasite on the right inside the cytoplasm) as "Infected" with **84.6% probability**.
- **What `Grad-CAM` reveals (Panel 2):** When we run our PyTorch function `gradcam_pytorch` on the last convolutional layer `model.features[-1]` (7 × 7 grid) of the Phase 1 model, the attention hotspot spreads broadly along the outer right **cell contour** (76.2% mean activation on the parasite). The explanation makes immediate sense: the frozen ImageNet filters were optimized on everyday photos (dogs, cars, mugs), where outer object contours matter most.
- **Sharpening via Phase 2 Fine-Tuning (Panels 3 & 4):** Once we unfreeze the upper feature blocks (`features[12:]`) with a small learning rate ($\eta = 1.5 \cdot 10^{-4}$) for the microscopy domain, the internal representation shifts markedly. On the mini test set, accuracy rises by +5.3 percentage points (**90.3% → 95.7%**), and **`Grad-CAM` focus directly on the purple parasite jumps from 76.2% to 96.1%**. Only the visual audit reveals this qualitative leap from broad rim orientation to targeted parasite localization.

:::slides-and-book{minutes="3.0" subtitle="Use Case 1 (Vision): Resolving our trust question from Lecture 08" title="Use Case 1: PyTorch Grad-CAM Audits MobileNetV2 (Phase 1 vs. Phase 2)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/09-malaria-gradcam-vergleich.png" alt="Four-panel PyTorch Grad-CAM audit on a real infected NIH test cell (224x224): 1. Original cell with purple parasite visible on the right; 2. Phase 1 frozen backbone (prediction 84.6% Infected, broad rim focus 76.2%); 3. Phase 2 upper blocks unfrozen (prediction 69.0% Infected, precise parasite focus 96.1%); 4. Bar comparison showing mini test accuracy rising from 90.3% to 95.7% (+5.3 pp) and Grad-CAM parasite focus jumping from 76.2% to 96.1%" />
<span class="ml-caption"><strong>Figure 9:</strong> Visual audit of our <code>MobileNetV2</code> from <strong>Lecture 08</strong> with <strong>PyTorch Grad-CAM</strong> [@selvaraju2017gradcam; @sandler2018mobilenetv2] at 224×224 resolution (7×7 grid): only <strong>Phase 2 Fine-Tuning</strong> (Panel 3) concentrates focus squarely on the pathogen (76.2% → 96.1%) while lifting mini test accuracy from 90.3% to 95.7%.</span>
</div>

> **Lesson from Use Case 1:** A correct class prediction ("Infected") alone is not enough; only **Grad-CAM** reveals how accurately the fine-tuned network actually locks onto the pathogen!
<!-- notes -->
This exact result shows why accuracy tables alone are insufficient for vision models: a right class prediction does not by itself prove the network decided for the right clinical reason.
:::

Can we sharpen the coarse 7 × 7 resolution of `Grad-CAM` on `MobileNetV2` even further? In **[Lecture 08](/en/08-computer-vision-cnn/)**, alongside `CompactMalariaCNN` (16 × 16 resolution in Block 3), we already trained the **Vision Transformer (`ViT-Tiny`)** [@dosovitskiy2021vit] on the exact same strict patient split (96.6% test accuracy, 97.0% recall, inspectable live in `08_vit_layer_xray`). Before we derive the mathematics of the **Transformer architecture in Lecture 10**, a direct visual comparison on **the exact same infected blood cell** suffices here (Figure 10):
1. **Splitting the image into fine patches:** Rather than sliding small 3 × 3 filters across neighboring pixels like a CNN, `ViT-Tiny` slices the 224 × 224 cell image into a checkerboard of **14 × 14 = 196 image patches of 16 × 16 pixels each** (self-supervised Vision Foundation Models such as **`DINOv2`** [@oquab2024dinov2], trained on 142 million images without human labels, follow the same principle with even finer 14 × 14-pixel patches).
2. **Attention weights across all patches (*Self-Attention*):** In every layer, the network compares each image patch directly against every other patch (the mathematical key/value principle of such dynamic *Fast-Weight* links was introduced by **Jürgen Schmidhuber in 1991/1992** [@schmidhuber1992fastweights], before **Vaswani et al., 2017** [@vaswani2017attention] shaped it into the modern Softmax Transformer) and computes for the classification token `[CLS]` how strongly each patch feeds into the overall verdict.
3. **Multiple parallel spotlights (*Multi-Head Self-Attention*) and 12-Block Rollout:** In the final layer (Block 12), **three parallel attention heads (`Head 1` through `Head 3`)** capture complementary visual contrasts (Figure 10, Panels 2 to 4). Combining attention flow across all 12 Transformer blocks into the **12-Block Attention Rollout** (Panel 5) illuminates the deep-red focus squarely over the purple *Plasmodium* inclusion (prediction: **97.3% Infected**).

Because these attention maps are not estimated post-hoc via gradients, but arise directly inside the forward pass, Figure 10 also builds a seamless bridge to **Lecture 10 (*Sequential Data, Transformers & LLMs*)**.

:::slides-and-book{minutes="2.5" subtitle="CNN vs. Vision Transformer contrast & bridge to Lecture 10" title="Sharper Than 7×7 Grad-CAM: Multi-Head Self-Attention with ViT-Tiny (Lecture 08)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/09-vit-attention-heads.png" alt="Five-panel visualization of our ViT-Tiny from Lecture 08 (96.6% patient test accuracy) on the exact same infected malaria blood cell as in Figure 9: 1. Original cell 224x224; 2. through 4. the three parallel Self-Attention heads (Head 1 to Head 3) in Block 12 on 14x14 patches; 5. the 12-Block Attention Rollout with pinpoint red focus on the purple parasite (prediction 97.3% Infected)" />
<span class="ml-caption"><strong>Figure 10:</strong> Direct visualization of <strong>Multi-Head Self-Attention</strong> (Block 12, <code>Head 1</code> to <code>Head 3</code>) and the <strong>12-Block Attention Rollout</strong> of our <code>ViT-Tiny</code> [@dosovitskiy2021vit] from <strong>Lecture 08</strong> (96.6% patient test accuracy, 97.0% recall) on the exact same malaria cell as in Figure 9 (extended self-supervised in <code>DINOv2</code> [@oquab2024dinov2]).</span>
</div>

> **Bridge to Lecture 10:** The exact same **Multi-Head Self-Attention mechanism** that lets `ViT-Tiny` (and self-supervised foundation models like `DINOv2` [@oquab2024dinov2]) cleanly separate the parasite from the cytoplasm here enables Large Language Models next week to link grammar, references, and domain context across long sentences!
<!-- notes -->
Compare the sharpness of the 12-Block Attention Rollout on 14×14 patches directly with the 7×7 Grad-CAM map from MobileNetV2 on the exact same cell: both methods come from completely different architectures and independently confirm the same parasite spot on the right inside the cell!
:::

#### Overview: The Four Visual XAI Methods of This Lecture Side by Side

Before you test all four vision methods yourself in the interactive lab, the following table summarizes **what** each method shows and **how** it works internally:

| Visual method | What does it show? | How does it work? | Strength & limit |
|---|---|---|---|
| **1. Raw Feature Maps** (CNN intermediate layers) | Activation map of individual convolutional filters (early 112×112, middle 28×28, deep 7×7) | Pure **forward pass** (`register_forward_hook`), no gradients needed | Clearly reveals the hierarchy from edges to textures; early maps are not class-specific, deep ones spread across 1,280 channels |
| **2. Pixel Saliency & Sanity Check** [@simonyan2014saliency; @adebayo2018sanity] | Sensitivity of the class score to every single input pixel | **Backward pass** to the input ($\lvert\partial y^c / \partial x_{u,v}\rvert$); randomization test verifies model faithfulness | Pixel-precise, yet very noisy in raw form; smoothed variants like `Guided Backprop` often mislead as mere edge detectors |
| **3. `Grad-CAM`** [@selvaraju2017gradcam] | Class-specific attention heatmap overlaid on the original image | Weights all deep feature maps by their mean **backward gradient** $\alpha_k^c$ and applies `ReLU` | Passes the randomization test and runs on any CNN (`MobileNetV2`, `CompactMalariaCNN`); resolution bounded by the final grid (7×7 or 16×16) |
| **4. ViT Multi-Head Self-Attention & Rollout** [@dosovitskiy2021vit] | Which 14×14 image patches the `[CLS]` token attends to for its verdict | **Forward attention weights** of parallel heads (Block 12) or chained across all 12 blocks (*Rollout*) | Built directly into the Transformer and sharper than 7×7 Grad-CAM; specific to Transformer architectures |

*Orientation beyond this lecture:* In advanced vision XAI projects, you will also encounter perturbation and path-integral methods such as **Occlusion Sensitivity** (systematically masking small image windows and measuring the score drop [@zeiler2014visualizing]), **Integrated Gradients** (accumulating pixel gradients along a path from a black baseline image to the input image [@sundararajan2017ig]), and **Layer-wise Relevance Propagation (LRP)** (redistributing the class score layer by layer back to input pixels [@bach2015lrp]). For everyday practice with CNNs and Vision Transformers, the four methods in the table already cover the essential core.

#### Interactive Experiment for Use Case 1: Vision XAI X-Ray Lab (`MobileNetV2`, `CompactMalariaCNN` & `ViT-Tiny`)

Now trace **which exact layer XAI hooks into** using the familiar layer-by-layer design from Lecture 08 (`08_cnn_layer_xray` and `08_vit_layer_xray`) on **the exact same unseen malaria test cells** (plus our demo cell from Use Case 1): choose one of the three models at the top (`MobileNetV2`, `CompactCNN`, or `ViT-Tiny`). The upstream preprocessing layers from Lecture 08 appear **hatched in gray**; only the XAI steps in the **very last layer** (`features[-1]` 7×7 for `MobileNetV2`, `Block 3` 16×16 for `CompactCNN`, `Block 12` 14×14 for `ViT-Tiny`) are active and clickable, each concluded by the **Occlusion test** for that exact model:

:::marimo{title="Interactive Vision XAI X-Ray Lab: MobileNetV2, CompactCNN & ViT-Tiny (NIH Malaria)" source="/notebooks/en/marimo/09_vision_xai_explorer.py" height="635" description="Switch independently between MobileNetV2 (7x7), CompactMalariaCNN (16x16), and ViT-Tiny (14x14) on the exact same malaria test cells as in Lecture 08: upstream layers are hatched in gray, while the active steps inspect the final-layer XAI calculations plus a model-agnostic occlusion check."}
:::

:::slides-only{minutes="3.5" subtitle="Continuation of Lecture 08: preprocessing hatched in gray, final XAI layer active"}
### Vision XAI X-Ray Lab: MobileNetV2, CompactCNN & ViT-Tiny
<iframe src="/marimo/en/09_vision_xai_explorer/index.html?embed=slide" title="Interactive Vision XAI X-Ray Lab for MobileNetV2, CompactMalariaCNN, and ViT-Tiny on the NIH Malaria cells from Lecture 08" class="ml-demo-iframe"></iframe>

> **Three aha clicks in the lab:** **(1)** The gray-hatched layers show immediately where Lecture 08 preprocesses and from which **final layer** XAI starts (`7×7` vs. `16×16` vs. `Block 12`). **(2)** In `MobileNetV2` and `CompactCNN`, click **`▶ Step by Step`** through `Aᵏ → α → α·A → Σ → ReLU → Occlusion`. **(3)** Switch to `ViT-Tiny` at the top for `Block 12 (3 Heads) → 12-Block Rollout → Occlusion`!
<!-- notes -->
Crystal-clear continuation of 08_cnn_layer_xray and 08_vit_layer_xray: the exact same unseen blood cells, three cleanly separated models without mixing. Upstream layers from Lecture 08 are gray-hatched; only the final layer where Grad-CAM or Self-Attention hooks in is active, plus the occlusion check as a cross-test.
:::

---

### Use Case 2 (Credit Scoring): SHAP, Proxy, and Fairness Audit on `UCI Statlog German Credit`

Let us now turn to finance: a bank wants to pre-screen consumer loan applications using 18 factual financial, contract, and personal-circumstance features. Our dataset is the official **UCI Statlog German Credit dataset** by **Hans Hofmann (University of Hamburg, 1994, CC BY 4.0 license)** [@hofmann1994germancredit] containing **1,000 real loan contracts** (700 repaid on time, 300 defaults; historical gender and foreign-worker codes were removed upfront). In his documentation, Hofmann specified an **asymmetric 5 : 1 cost matrix**: a missed default costs the bank five times as much as the lost margin from wrongly rejecting a good borrower (**Lecture 06**).

Legally, this system falls under **Tier 2 (High-Risk AI System under EU AI Act Annex III No. 5(b), binding transition deadline December 2, 2027)** and already today directly under **Article 22 GDPR (protection against solely automated individual decisions with significant effects without explanation, right to contest, and human review)** [@eu2024aiact; @eu2026omnibus; @eu2016gdpr; @eugh2023schufa]. Let us run the audit systematically in four steps:

#### 1. Starting Point and Rudin Check on the Test Set

On a stratified 75 / 25 split (750 training cases, 250 unseen test cases), we first follow **Rudin (2019)** [@rudin2019stop] and compare our transparent baseline against the tree ensemble:
- **Logistic Regression (*Glass-Box*):** 72.8% overall accuracy, **ROC-AUC = 0.770**.
- **Gradient Boosting (*Black-Box*, 150 trees of depth 3):** **75.2% overall accuracy**, **ROC-AUC = 0.793**.

If the bank chooses Gradient Boosting for those +2.3 AUC points, `TreeSHAP` (Figures 4 and 5) gives the exact breakdown across all 18 feature contributions for every individual case. Yet is a solid overall accuracy of 75.2% enough to approve deployment?

#### 2. Surprising Subgroup Finding: What the Overall Average Hides

When we split the test set for the mandatory audit under **Art. 10, Art. 13 & Art. 4a EU AI Act** into **Career Starters (Age ≤ 25 years)** and **Established Borrowers (Age > 25 years)** (default base rates in the 250-case test split: **42.6% vs. 27.1%**; in the full $n = 1,000$ dataset: **42.1% vs. 27.2%**), the confusion matrix at the uniform default threshold $\tau = 0.50$ exposes a dramatic disparity (Figure 11, Panel 1):
- **Approval rate (*Demographic Parity*):** Only **57.4%** of young applicants receive an approval, compared with **85.7%** of established borrowers (−28.3 percentage points).
- **False rejection of reliable payers (FPR / *Equal Opportunity*):** Among young applicants who **actually repay their loan on time (`y_true = 0`)**, **37.0%** are wrongly rejected as default risks, compared with only **5.4%** among reliable established borrowers (**almost seven times higher!**).
- If the bank lowers the risk threshold uniformly for everyone to $\tau = 0.35$ because of Hofmann's 5 : 1 cost matrix, false rejections of creditworthy career starters climb to **48.1%** (almost every second solid young customer is turned away).

:::slides-only{minutes="2.5" subtitle="Use Case 2 (Tabular): High-Risk credit scoring under EU AI Act Annex III No. 5(b)"}
### Use Case 2 (Credit Scoring): What Overall Accuracy Hides on UCI German Credit
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Setup &amp; Model Choice [@hofmann1994germancredit]</strong>
<ul>
<li><strong>Dataset:</strong> 1,000 real loan contracts (18 factual features, 70% repaid / 30% default, 750 / 250 split).</li>
<li><strong>Rudin Check [@rudin2019stop]:</strong> Logistic Regression reaches AUC 0.770; Gradient Boosting reaches <strong>AUC 0.793</strong> (75.2% overall accuracy).</li>
<li><strong>Legal tier:</strong> High-Risk AI (Annex III No. 5(b)) + GDPR Art. 22.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Subgroup Audit at Threshold τ = 0.50 (Test Set n = 250)</strong>
<ul>
<li><strong>Default base rate:</strong> 42.6% (≤ 25 yrs) vs. 27.1% (&gt; 25 yrs) in test split (full n = 1,000: 42.1% vs. 27.2%).</li>
<li><strong>Approval rate:</strong> 57.4% (Young) vs. 85.7% (Established).</li>
<li><strong>False rejection of good payers (FPR):</strong> <strong>37.0%</strong> of reliable career starters are rejected vs. <strong>5.4%</strong> of established borrowers (<strong>nearly 7× higher!</strong>).</li>
</ul>
</div>
</div>
</div>

> **Core diagnosis:** A respectable overall accuracy of 75.2% conceals the fact that more than one-third of genuinely creditworthy career starters fall through the cracks!
<!-- notes -->
Direct callback to Lecture 06: global averages mask error concentrations inside smaller subgroups. Only separate confusion matrices by age group expose this sevenfold gap.
:::

#### 3. Proxy and Threshold Experiment: Why Simple Fixes Fall Short

Figure 11 summarizes our two technical repair attempts on the dataset:
1. **Dropping `age_years` from the model (Panels 1 & 2, test split $n = 250$):** Without `age_years`, false rejection of good young payers at $\tau = 0.50$ drops from 37.0% to **22.2%**, yet remains **2.5 times higher** than for established borrowers (8.8%). The reason: employment duration, housing status (rent), job qualification, dependents, and credit amount indirectly reconstruct age with **ROC-AUC = 0.80**.
2. **Shifting the group threshold $\tau_{\text{Young}}$ (Panel 3, 5-fold CV on all $n = 1,000$ cases for smooth curves):** Across all thresholds $\tau_{\text{Young}} \in [0.32,\,0.80]$ (holding $\tau_{\text{Established}} = 0.50$ fixed), we plot all **three fairness gaps** simultaneously: **(1) approval-rate gap** ($|\Delta\,\text{Approval}|$, blue), **(2) false-rejection gap among good payers** ($|\Delta\,\text{FPR}|$, teal), and **(3) calibration gap among rejected applicants** ($|\Delta\,\text{PPV}|$, amber). The Impossibility Theorem appears in textbook form: raising $\tau_{\text{Young}}$ to around 0.65 drives both the approval and false-rejection gaps near 0%, yet right there the calibration gap $|\Delta\,\text{PPV}|$ opens up to roughly 15 percentage points.

:::slides-and-book{minutes="3.0" subtitle="Empirical proof of proxy reconstruction and the Impossibility Theorem" title="Results of the Fairness & Proxy Audit on UCI German Credit"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/09-fairness-proxy-audit.png" alt="Three-panel evaluation on UCI German Credit: 1. Bar comparison of false rejection of good payers (FPR) at threshold tau = 0.50 for Career Starters <=25 yrs vs. Established >25 yrs on the 250-case test set (with age column: 37.0% vs. 5.4%; after dropping age column: 22.2% vs. 8.8%, still 2.5 times higher); 2. Strongest proxy features reconstructing the dropped age column with ROC-AUC = 0.80 (Employment +6.5%, Housing +6.2%, Job qualification +3.9%, Dependents +3.3%, Credit amount +2.6%, Credit history +2.0%); 3. All three fairness gaps (5-fold CV, n = 1,000) across risk thresholds tau_Young: where Approval and FPR gaps drop toward 0 near tau_Young approx. 0.65, the calibration gap |Delta PPV| climbs sharply" />
<span class="ml-caption"><strong>Figure 11:</strong> Three-stage audit on <strong>UCI German Credit</strong> [@hofmann1994germancredit]: <strong>1.</strong> Without <code>age_years</code>, a 2.5× higher false-rejection rate for good young payers persists on the test set (n = 250); <strong>2.</strong> proxy features reconstruct age with AUC = 0.80; <strong>3.</strong> under 5-fold CV (n = 1,000), no threshold τ<sub>Young</sub> brings all three fairness gaps (Approval, FPR, PPV) to 0 simultaneously [@chouldechova2017fair; @kleinberg2017tradeoffs].</span>
</div>

> **Finding:** Neither simply deleting the age column (a 2.5× gap persists via proxies) nor picking a single threshold $\tau$ closes all three gaps (**Approval**, **False Rejection**, **Calibration**) at once; what is needed is a **tiered decision workflow combining model scores, human review in borderline cases, and clear feedback**.
<!-- notes -->
Panel 3 on the right makes all three gaps readable at a glance: blue = approval-rate gap, teal = gap in false rejections of reliable payers (FPR), amber = gap in default precision among rejected applicants (PPV). Right where blue and teal drop to 0 at tau_Young = 0.65, amber shoots upward!
:::

#### Interactive Experiment for Use Case 2: Verify the Proxy Effect, Impossibility Theorem & Three-Zone Triage Yourself

Verify every effect from Figure 11 directly on the **250 real test applications of our UCI German Credit model** (250-case test split: 42.6% vs. 27.1%; full dataset $n = 1,000$: 42.1% vs. 27.2%): the color legend at the top of the chart distinguishes **Career Starters ≤ 25 yrs (Orange)** and **Established Borrowers > 25 yrs (Teal)**; a **green badge** marks a balanced criterion ($|\Delta| \le 2.5\%$), while an **amber badge** flags an active fairness gap. Both threshold sliders span the full interval from **0.00 to 1.00** (including the boundary cases 0.00 and 1.00). Toggle on the left between the model **with the Age column** and **without the Age column**, test the four fairness presets, and compare them directly against the **5th preset "Three-Zone Triage (< 0.30 / Gray Zone / ≥ 0.65)"**:

:::marimo{title="Interactive Fairness, Proxy & Threshold Explorer (UCI German Credit)" source="/notebooks/en/marimo/09_fairness_threshold_explorer.py" height="640" description="Test on 250 real credit applications (Orange = Career Starters <= 25 yrs, Teal = Established > 25 yrs) across the full range 0.00 to 1.00 why dropping age_years still leaves a 2.5x false-rejection gap, why no threshold pair turns all three fairness criteria green at once, and how Three-Zone Triage catches the 21-year-old career starter application."}
:::

:::slides-only{minutes="3.5" subtitle="Empirical threshold, proxy, and three-zone test on 250 loan applications"}
### Fairness, Proxy & Threshold Explorer (UCI German Credit)
<iframe src="/marimo/en/09_fairness_threshold_explorer/index.html?embed=slide" title="Interactive Fairness, Proxy, and Threshold Explorer on 250 real test cases of the UCI German Credit dataset" class="ml-demo-iframe"></iframe>

> **Three core findings in the experiment:** **(1)** Even without `age_years`, false rejection of good young payers at $\tau = 0.50$ stays **2.5× higher** (22.2% vs. 8.8%). **(2)** You can **never turn all 3 of 3 fairness criteria green simultaneously**. **(3)** **Three-Zone Triage** catches the **21-year-old career starter application** in the gray zone via `TreeSHAP`!
<!-- notes -->
Demonstrable live in 30 seconds: the color legend sits right in the top bar (Orange = Career Starters, Teal = Established). Click "Equal FPR" on the left: τ_Young jumps to 0.74 and Criteria 1 and 2 turn green, yet Criterion 3 (PPV / calibration) stays amber and TPR drops to 20% vs. 38.2%! Clicking button 5 shows the immediate impact of Three-Zone Triage across all 250 cases.
:::

#### 4. Legally and Commercially Sound Solution: Three Decision Zones & Counterfactual Feedback

How does a bank turn this diagnostic finding into a system that is both commercially viable and compliant with **EU AI Act Art. 10 to 14** and **GDPR Art. 22**? Instead of splitting every application automatically into "Yes" or "No" along a single hard 50% knife edge, **four concrete building blocks** work together:

1. **Three decision zones instead of a hard 50% automation cliff (*Three-Zone Triage with Human-in-the-Loop*):** We divide the model's estimated default probability $\hat{p}$ into three clearly governed zones (the 30% and 65% boundaries align directly with the cost matrix and the model's uncertainty region):
   - **Zone 1 (Clear low risk, $\hat{p} < 0.30$):** Fast direct approval with zero wait time (freeing loan officers from the bulk of routine low-risk applications).
   - **Zone 2 (Uncertain gray zone, $0.30 \le \hat{p} < 0.65$):** **No automatic rejection!** Every application in this transition band (including our reliably paying **21-year-old career starter application** at 56.8%) is routed together with its **`TreeSHAP` waterfall** to a trained credit specialist (**Art. 14 EU AI Act**). The specialist immediately sees that only the combination of young age and a short-term overdraft pushed the score up, and can check, for example, whether the overdraft merely came from a security deposit on a first apartment after graduation.
   - **Zone 3 (High risk, $\hat{p} \ge 0.65$):** Rejection proposal, paired with the statutory right under **Art. 22 GDPR** to state one's point of view and request a human second review.
2. **More informative direct features instead of coarse age proxies:** For career starters without a ten-year credit history, current cash-flow evidence (regular salary deposits and on-time rent payments over the past 12 months, or a guarantor) is far more accurate than blunt age and residence-tenure proxies.
3. **Actionable counterfactual feedback (*What would have to change in the application?*):** Whenever an applicant does not receive instant approval, instead of an opaque score the system provides concrete, **actionable options** [@wachter2017counterfactual]; for our **21-year-old career starter application**, for instance: *"With a shortened duration of 12 instead of 18 months, the risk estimate drops from 56.8% to 31.4%, or after bringing your checking account to ≥ 200 DM it drops to 46.5%."*
4. **Ongoing subgroup monitoring in production:** Monthly tracking of false-rejection rates (FPR), approval rates, and top SHAP drivers broken down by age and customer cohorts so creeping data drift is caught and corrected early (**Lecture 06**).

#### 5. Copy-Ready Python Template: `run_practical_audit` for Your Own Projects

To let you drop this four-stage audit (**Rudin check**, **test-set Permutation Importance**, **exact `TreeSHAP` verification**, and **group fairness at threshold $\tau$**) straight into your own seminar, thesis, and real-world projects without rebuilding it from scratch (see also the project guide in **Appendix D**), the following function packages all four checks for any binary `scikit-learn` pipeline:

```python
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, roc_auc_score

def run_practical_audit(
    blackbox_pipe, glassbox_pipe, X_train, X_test, y_test, group_mask_test, tau: float = 0.50
) -> dict:
    """Complete 4-stage practical audit (Rudin, Permutation, TreeSHAP, Group Fairness)."""
    # 1. Rudin Check: how close does the transparent Glass-Box come to the Black-Box?
    p_bb = blackbox_pipe.predict_proba(X_test)[:, 1]
    p_gb = glassbox_pipe.predict_proba(X_test)[:, 1]
    rudin = {
        "glassbox_auc": round(float(roc_auc_score(y_test, p_gb)), 4),
        "blackbox_auc": round(float(roc_auc_score(y_test, p_bb)), 4),
    }

    # 2. Global Permutation Feature Importance on the test set (no retraining!)
    perm = permutation_importance(
        blackbox_pipe, X_test, y_test, scoring="roc_auc", n_repeats=30, random_state=42
    )
    top_perm = (
        pd.Series(perm.importances_mean, index=X_test.columns)
        .sort_values(ascending=False).head(5)
    )

    # 3. Local & global TreeSHAP decomposition incl. exact sum check
    # Note: dense conversion & 3D guard for RandomForestClassifier (returns 2 classes)
    prep, clf = blackbox_pipe.named_steps["prep"], blackbox_pipe.named_steps["clf"]
    X_tr_enc = prep.transform(X_train)
    X_te_enc = prep.transform(X_test)
    if hasattr(X_tr_enc, "toarray"):
        X_tr_enc, X_te_enc = X_tr_enc.toarray(), X_te_enc.toarray()
    explainer = shap.TreeExplainer(clf, X_tr_enc, model_output="probability")
    sv = explainer.shap_values(X_te_enc)
    if isinstance(sv, list):
        sv = sv[1]
    elif np.ndim(sv) == 3:
        sv = sv[:, :, 1]
    ev = explainer.expected_value
    base_val = float(ev[1] if np.ndim(ev) > 0 and len(ev) > 1 else np.mean(ev))
    assert np.allclose(base_val + sv.sum(axis=1), p_bb, atol=1e-5)

    # 4. Group fairness audit at decision threshold tau
    fairness_rows = []
    groups = [("Group_A_Audit", group_mask_test), ("Group_B_Reference", ~group_mask_test)]
    for name, mask in groups:
        y_hat = (p_bb[mask] >= tau).astype(int)  # 1 = risk flag / rejection
        tn, fp, fn, tp = confusion_matrix(y_test[mask], y_hat, labels=[0, 1]).ravel()
        fairness_rows.append({
            "group": name, "n": int(mask.sum()), "base_rate": round(float(y_test[mask].mean()), 3),
            "approval_rate": round(float((y_hat == 0).mean()), 3),  # 1. Demographic Parity
            "fpr_good_payers": round(float(fp / max(fp + tn, 1)), 3),  # 2. Equal Opportunity
            "ppv_risk": round(float(tp / (tp + fp)), 3) if (tp + fp) > 0 else None,  # 3. Predictive Parity
        })
    return {"rudin_auc": rudin, "top_permutation_auc_drop": top_perm.round(4).to_dict(),
            "fairness_at_tau": pd.DataFrame(fairness_rows)}
```

**Try it yourself (locally with `uv sync` on GPU / Apple Silicon `MPS` or on Google Colab):**
- **Exercise Notebook (Malaria Grad-CAM + German Credit SHAP & Fairness):** [`notebooks/en/exercises/09_xai_gradcam_shap_fairness.ipynb`](/notebooks/en/exercises/09_xai_gradcam_shap_fairness.ipynb) ([Open directly in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/exercises/09_xai_gradcam_shap_fairness.ipynb))
- **Complete Solution Notebook:** [`notebooks/en/solutions/09_xai_gradcam_shap_fairness_solution.ipynb`](/notebooks/en/solutions/09_xai_gradcam_shap_fairness_solution.ipynb) ([Open solution in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/solutions/09_xai_gradcam_shap_fairness_solution.ipynb))

:::slides-only{minutes="2.5" subtitle="How model, human review, and clear feedback combine legally"}
### From Diagnosis to Solution: Three Decision Zones & Counterfactual Feedback
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. Three Decision Zones Instead of a Hard 50% Cliff</strong>
<ul>
<li><strong>Zone 1 (Low risk, p̂ &lt; 30%):</strong> Fast direct approval for clear routine cases.</li>
<li><strong>Zone 2 (Uncertain gray zone, 30% ≤ p̂ &lt; 65%):</strong> <strong>No automatic rejection</strong>; human specialist reviews <strong>with SHAP waterfall</strong> (Art. 14 AI Act [@eu2024aiact]).</li>
<li><strong>Zone 3 (High risk, p̂ ≥ 65%):</strong> Rejection proposal with right to contest and human review (GDPR Art. 22 [@eu2016gdpr]).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>2. Counterfactual Feedback &amp; Better Features</strong>
<ul>
<li><strong>What is counterfactual feedback [@wachter2017counterfactual]?</strong> Concrete guidance on the <strong>smallest actionable change</strong> leading to approval (21-year-old career starter: duration 18 → 12 mo. cuts risk from 56.8% to 31.4%).</li>
<li><strong>Direct data &amp; monitoring:</strong> Current salary/rent cash flows instead of age proxies; monthly FPR tracking per subgroup.</li>
</ul>
</div>
</div>
</div>

> **Practical payoff:** Our reliably paying **21-year-old career starter application** (56.8%) is no longer automatically rejected in two seconds, but lands in **Zone 2** with a transparent `TreeSHAP` profile in front of a credit specialist!
<!-- notes -->
This slide brings together math, business logic, and law cleanly: the three zones prevent blind automation in borderline cases, and counterfactual feedback gives rejected customers concrete, actionable levers.
:::

---

## Summary

*Level 2: 6-Point Practical Checklist for Trustworthy ML Projects*

:::slides-only{layout="section" minutes="0.5"}
# 5. Summary & Outlook
## 6-Point Practical Checklist & Bridge to Part IV (Transformers & LLMs)
:::

### 6-Point Practical Checklist: Trustworthy ML Projects from Day 1

Use the following checklist (together with the `run_practical_audit` Python template and `gradcam_pytorch` vision function above) as a binding audit framework for your own seminar, thesis, and real-world projects (**[Appendix D](/en/appendix-d-term-project/)**):

| Audit step | Concrete guiding question for your project | Matching tool from Lecture 09 |
|---|---|---|
| **1. Clarify legal & risk tier** | Is the intended use **prohibited under Art. 5 EU AI Act** (*subliminal manipulation, exploiting vulnerabilities, social scoring, emotion recognition at work/university, untargeted facial scraping, real-time remote biometric ID, profiling-only crime prediction, non-consensual intimate deepfakes/CSAM*)? Or does it qualify as **High-Risk** (Annex I: e.g., medical devices; Annex III: HR, education, credit scoring) or fall under **GDPR Art. 22**? | Risk pyramid [@eu2024aiact; @eu2026omnibus], Three-Zone Triage with *Human-in-the-Loop* (Art. 14) & appeal workflow under Art. 22 GDPR [@eu2016gdpr; @eugh2023schufa] |
| **2. Audit data & target variable** | Are historically rejected cohorts missing (*Reject Inference*)? Are we measuring past spending instead of real need (*Label Bias*)? Are site or device markers present (`PORTABLE` [@zech2018pneumonia])? | Exploratory subgroup analysis (Lecture 02), purpose-bound audit data under Art. 4a AI Act [@eu2026omnibus] & site/patient split (Lectures 06/08) |
| **3. Run a Rudin Check before a black box** | On structured tables, how close does a directly readable **Logistic Regression** or shallow tree come to the complex ensemble? | Fair test-set comparison of Glass-Box vs. Black-Box in `run_practical_audit` (Stage 1) [@rudin2019stop] |
| **4. Model-faithful XAI + randomization test** | Do global drivers and individual decisions rely on genuine domain features, or is the model exploiting a **Clever Hans shortcut**? | Tables: **Permutation Importance** + **`TreeSHAP`** in `run_practical_audit` [@lundberg2020treeshap]; Images: **`Grad-CAM`** (`gradcam_pytorch`) [@selvaraju2017gradcam] / Attention + Sanity Check [@adebayo2018sanity] |
| **5. Measure subgroup & proxy fairness** | How widely do approval rate, false rejection (FPR), and calibration (PPV) differ across groups at threshold $\tau$, and which **proxy columns** keep acting indirectly? | Separate group rates in `run_practical_audit` (Stage 4) + documented priority choice by domain experts [@chouldechova2017fair; @barocas2023fairml] |
| **6. Communicate actionably** | Do we phrase findings strictly about the model rather than making false causal claims, and do we offer affected individuals **actionable** options they can control? | *"For this model, feature X shifts..."* + **actionable counterfactual explanation** [@wachter2017counterfactual] |

:::slides-only{minutes="2.5" subtitle="Summary for university, research, and professional practice"}
### 6-Point Checklist for Trustworthy ML Projects

| # | Audit step | Concrete action |
|---|---|---|
| **1** | **Check bans &amp; risk tier** | Verify **Art. 5 bans** (social scoring, manipulation, emotion recognition at work/university, facial scraping), **High-Risk** (Annex I/III [@eu2024aiact; @eu2026omnibus]) &amp; **GDPR Art. 22** [@eu2016gdpr] before project start |
| **2** | **Audit data &amp; target** | Check for selection bias (*Reject Inference*), skewed proxy labels, and hardware artifacts [@zech2018pneumonia] |
| **3** | **Run Rudin Check** | On tables, always train a **Glass-Box model** first as a transparent reference [@rudin2019stop] |
| **4** | **Expose shortcuts via XAI** | Tables: **Permutation Importance + `TreeSHAP`** [@lundberg2020treeshap]; Images: **`Grad-CAM`** [@selvaraju2017gradcam] + Sanity Check [@adebayo2018sanity] |
| **5** | **Measure subgroup errors** | Do not blindly drop columns; measure approval rate, FPR &amp; PPV per group and justify the priority [@chouldechova2017fair] |
| **6** | **Include humans &amp; feedback** | Route borderline cases in the **gray zone** to specialists and provide **actionable counterfactuals** [@wachter2017counterfactual] |

> **End of Part III:** You now know both how to build deep networks in PyTorch (Lectures 07/08) and how to audit their decisions methodically, ethically, and legally!
<!-- notes -->
These six steps distill the full practical payoff of Lecture 09 and serve at the same time as the quality rubric for every student term project (Appendix D).
:::

---

## Outlook

*Beyond lecture level: Concept-based XAI, Mechanistic Interpretability & Differential Privacy*

Where is current research on explainable and trustworthy AI heading, especially looking ahead to **Part IV (*Generative AI, Language Models & Agents*, starting in [Lecture 10](/en/10-sequences-transformers-llms/))**?

1. **Concept-based Explanations (`TCAV`, Kim et al., ICML 2018 [@kim2018tcav]):** Clinicians and engineers do not think in individual pixels or channel indices, but in human domain concepts (*"ring structure inside the cell"*, *"deformed cell membrane"*). **Testing with Concept Activation Vectors (`TCAV`)** learns a direction for a domain concept straight inside the network's activation space from a handful of example images and measures quantitatively how sensitive a class prediction is to that concept [@kim2018tcav].
2. **Mechanistic Interpretability of Large Language Models (Templeton et al. / Anthropic 2024 [@templeton2024monosemanticity]):** In Large Language Models (**[Lecture 10](/en/10-sequences-transformers-llms/) & [11](/en/11-generative-ai-in-practice/)**) with hundreds of billions of weights, a single artificial neuron often fires for multiple completely unrelated topics at once (*polysemanticity*). Using **Sparse Autoencoders (SAEs)**, researchers in **2024** succeeded for the first time on a large production language model (*Claude 3 Sonnet*) in uncovering millions of cleanly separated, human-interpretable **internal semantic features (*Monosemantic Features*)**, such as concepts for security vulnerabilities in code, deception, or specific academic domains, and experimentally amplifying or suppressing them [@templeton2024monosemanticity].
3. **Provable Privacy Protection (*Differential Privacy*, Dwork, McSherry, Nissim & Smith 2006 [@dwork2006dp]):** Very large models can memorize rare training examples (such as an unusual patient record) almost verbatim. **Differential Privacy** injects mathematically calibrated random noise into queries or directly into Gradient Descent (`DP-SGD`), providing a formal guarantee that inspecting the trained model cannot reveal whether a specific individual's data was part of the training set [@dwork2006dp].

With this, we enter **Part IV (*Generative AI, Agents & Practice*)** next week and explore in **[Lecture 10 (*Sequential Data, Transformers & How LLMs Are Built*)](/en/10-sequences-transformers-llms/)** how machines process order, context, and language, and how early *Fast-Weight* ideas (**Schmidhuber, 1991/1992** [@schmidhuber1992fastweights]) and the **Transformer architecture** (**Vaswani et al., 2017** [@vaswani2017attention]) gave rise to today's Large Language Models.

:::slides-only{minutes="2.5" subtitle="Current research & transition to Part IV (Generative AI & LLMs)"}
### Outlook & Bridge to Lecture 10: From Pixel Heatmaps to the Inside of LLMs
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Three Active Research Frontiers</strong>
<ul>
<li><strong>Concept-based XAI (<code>TCAV</code> [@kim2018tcav]):</strong> Explains models directly in human domain concepts (<em>"ring structure"</em>) rather than individual pixels.</li>
<li><strong>Mechanistic Interpretability [@templeton2024monosemanticity]:</strong> <em>Sparse Autoencoders</em> uncover millions of distinct semantic features inside billion-parameter LLMs.</li>
<li><strong>Differential Privacy [@dwork2006dp]:</strong> Calibrated noise provably prevents inferring whether any single individual was in the training set.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Starting Part IV Next Week: Lecture 10</strong>
<ul>
<li><strong>New data type, sequences:</strong> Language, time series, music &amp; code, where <strong>order</strong> determines meaning.</li>
<li><strong>Self-Attention &amp; Transformers:</strong> From early <em>Fast Weights</em> (1992 [@schmidhuber1992fastweights]) to the Transformer (2017 [@vaswani2017attention]), tokenization &amp; embeddings (Lecture 03).</li>
<li><strong>How an LLM is built:</strong> Pre-Training → Fine-Tuning → RLHF → Inference &amp; Temperature.</li>
</ul>
</div>
</div>
</div>

> **Next week in Lecture 10:** We will see how the exact same **Self-Attention** that localized the malaria parasite in `ViT-Tiny` today forms the core engine of modern Large Language Models!
<!-- notes -->
A satisfying arc across the course: Part I (Data & Unsupervised Learning), Part II (Supervised Learning & Evaluation), and Part III (Deep Learning & Responsibility) are complete; starting next week we build Transformers, LLMs, RAG, and AI Agents on top of them!
:::

---

## Self-Test and Exercises

*Levels 1 to 3: Comprehension, Application & Deep-Dive Challenge*

#### Level 1: Comprehension Questions (answerable without code)

1. A project team trains a deep neural network with five hidden layers (test ROC-AUC = 0.81) on 14 tabular administrative features to predict university student dropouts and plans to explain its decisions afterward with LIME. What methodological objection does **Cynthia Rudin (2019)** [@rudin2019stop] raise against this approach, and what concrete first step should you take instead?
2. Explain precisely: why does the built-in **Gini Feature Importance** of an unconstrained Random Forest often assign high weight (8.0%) to a completely random six-digit application ID, whereas **Permutation Feature Importance** on the test set measures only a negligible performance drop (approx. 0.011 AUC points or 3.9% residual noise on 250 cases), and why must you **not** retrain the model when computing Permutation Importance [@breiman2001randomforest; @fisher2019mcr]?
3. Your colleague writes in the executive summary of a SHAP analysis: *"The SHAP beeswarm proves that longer loan durations causally increase defaults; if we cap all customers at a 12-month duration, we will cut our defaults in half."* Explain what fallacy is being committed here and rewrite the finding accurately.

#### Level 2: Application and Interpretation Tasks (with Calculation & Notebook Reference)

4. Compute by hand both **SHAP values** $\phi_{\text{M1}}$ and $\phi_{\text{M2}}$ in a simplified two-feature credit model (M1 = positive checking balance, M2 = guarantor present): without information, the approval probability is $v(\emptyset) = 50\%$; with M1 alone, $v(\{\text{M1}\}) = 70\%$; with M2 alone, $v(\{\text{M2}\}) = 66\%$; with both together, $v(\{\text{M1}, \text{M2}\}) = 90\%$. Afterward, verify the local sum guarantee $\phi_0 + \phi_{\text{M1}} + \phi_{\text{M2}} = v(\{\text{M1}, \text{M2}\})$.
5. Open the exercise notebook [`09_xai_gradcam_shap_fairness.ipynb`](/notebooks/en/exercises/09_xai_gradcam_shap_fairness.ipynb): in Task 1, implement the two missing lines of the PyTorch function `compute_gradcam` (`alpha` as the mean of gradients over height and width, and the `ReLU`-weighted sum of the feature maps) and compare the heatmap of an infected blood cell between the frozen Phase 1 and fine-tuned Phase 2 `MobileNetV2` (as well as against `CompactMalariaCNN` and `ViT-Tiny` in the interactive **Vision XAI Explorer**).

#### Level 3: Deep-Dive Challenge (Fairness & EU AI Act)

6. Classify the following four planned systems with justification into the **four risk tiers of the EU AI Act** [@eu2024aiact; @eu2026omnibus] and state the main legal consequence for each: **(a)** software that continuously detects fatigue and boredom of individual students via webcam during a university lecture; **(b)** a system that automatically pre-screens applications for a trainee program; **(c)** a customer-service chatbot on a website; **(d)** an ML model forecasting daily bread-roll demand for a bakery chain. In addition, check in the interactive **Fairness Explorer** which risk threshold $\tau_{\text{Young}}$ for career starters in the `UCI German Credit` test set matches the false-rejection rate (FPR) of established borrowers ($\tau_{\text{Established}} = 0.50$), and observe what happens to calibration (PPV) and default detection (TPR)!

:::vertiefung{title="Solution Hints for the Self-Test (all 6 exercises)"}
- **On 1 (Rudin Check on tables):** On structured administrative and business tables with a modest number of clear domain features, intrinsically interpretable *Glass-Box* models (Logistic Regression, shallow Decision Tree, GAM / short rule lists) often achieve virtually the same test AUC as deep networks without inserting a post-hoc, sampling-dependent LIME approximation between model and human [@rudin2019stop]. In addition, dropout prediction tied to interventions touches education (**High-Risk under EU AI Act Annex III No. 3**). **Concrete first step:** Train a cleanly preprocessed **Logistic Regression** (plus a shallow tree of depth 3) on the exact same train/test split; if the glass box reaches, say, AUC = 0.80 versus 0.81, prefer the directly inspectable model.
- **On 2 (Gini trap vs. Permutation Importance without retraining):** Gini importance sums impurity reductions on the **training data**; a six-digit random ID provides thousands of candidate split thresholds at deep nodes, allowing unconstrained trees to memorize random noise (**High-Cardinality & Overfitting Bias**). **Permutation Importance**, by contrast, shuffles the column on the **unseen test data**: because the random number has no genuine link to the target on new cases, test AUC barely budges when it is shuffled (0.011 AUC points of sampling noise, or 3.9% relative share, versus a 0.152 AUC drop / 56.9% for checking account balance). **Why no retraining?** We are auditing how much the *existing, frozen* model relies on that column. If you retrained after shuffling, the new model would substitute correlated neighboring columns, test error would stay small, and you would falsely conclude the original model barely used the column.
- **On 3 (SHAP $\neq$ causality):** SHAP measures solely how much a feature shifts *this specific model's* prediction formula based on historical correlations; it does not prove a causal intervention effect (**confounding**: borrowers with tight budgets or large loan amounts self-select into longer durations). If the bank forced every borrower into a maximum 12-month term, a 36-month loan's monthly installment would triple, which could dramatically raise actual default rates. **Accurate phrasing:** *"For this Gradient Boosting model, a longer requested loan duration in the historical dataset is associated on average with a higher estimated default probability ($\text{mean}(|\text{SHAP}|) = 6.0$ pp)."*
- **On 4 (Hand calculation of Shapley values for M1 and M2):** Baseline $\phi_0 = v(\emptyset) = 50\%$. There are $2! = 2$ orders:
  1. Order *(M1 first, then M2)*: M1 contributes $v(\{\text{M1}\}) - v(\emptyset) = 70 - 50 = +20\%$; M2 contributes upon joining $v(\{\text{M1}, \text{M2}\}) - v(\{\text{M1}\}) = 90 - 70 = +20\%$.
  2. Order *(M2 first, then M1)*: M2 contributes $v(\{\text{M2}\}) - v(\emptyset) = 66 - 50 = +16\%$; M1 contributes upon joining $v(\{\text{M1}, \text{M2}\}) - v(\{\text{M2}\}) = 90 - 66 = +24\%$.
  - **Result (average across both orders):** $\phi_{\text{M1}} = \frac{20 + 24}{2} = \mathbf{+22\%}$ and $\phi_{\text{M2}} = \frac{20 + 16}{2} = \mathbf{+18\%}$ (the shared $+4\%$ synergy is split evenly in half).
  - **Sum check:** $\phi_0 + \phi_{\text{M1}} + \phi_{\text{M2}} = 50\% + 22\% + 18\% = \mathbf{90\%} = v(\{\text{M1}, \text{M2}\})$ (holds exactly!).
- **On 5 (PyTorch Grad-CAM in the notebook):** The two lines are `alpha = G.mean(dim=(1, 2))` (channel weight via averaging across the 7 × 7 spatial grid) and `cam = F.relu((alpha[:, None, None] * A).sum(dim=0))` (or an explicit `for` loop across all channels `k` followed by `F.relu`). In comparison, the fine-tuned Phase 2 model concentrates focus squarely on the purple *Plasmodium* inclusion (96.1% focus versus 76.2% in the frozen Phase 1 model; full code in [`09_xai_gradcam_shap_fairness_solution.ipynb`](/notebooks/en/solutions/09_xai_gradcam_shap_fairness_solution.ipynb)).
- **On 6 (EU AI Act classification & Fairness Explorer):**
  - **(a) Webcam fatigue/emotion recognition in a lecture:** **Tier 1: Unacceptable Risk (Prohibited AI Practice under Art. 5(1)(f) EU AI Act, since February 2, 2025)**, because emotion recognition in educational institutions and workplaces is banned outside strictly medical or safety purposes.
  - **(b) Automated application pre-screening for trainees:** **Tier 2: High-Risk AI System (Annex III No. 4(a): employment & recruitment; plus GDPR Art. 22)** $\rightarrow$ strict obligations under Art. 9 to 15 as well as bias auditing under Art. 4a safeguards (binding AI Act compliance date under Reg. 2026/1744: December 2, 2027, while **GDPR Art. 22** already prohibits purely automated rejections today).
  - **(c) Customer-service chatbot:** **Tier 3: Limited Risk / Specific Transparency Obligations (Art. 50(1), since August 2, 2026)** $\rightarrow$ clear disclosure duty informing users that they are interacting with an AI system.
  - **(d) Bread-roll demand forecast without personal data:** **Tier 4: Minimal Risk** $\rightarrow$ free of special AI Act approval obligations.
  - **Fairness Explorer (250-case test set):** In the model **with Age**, only raising the threshold to **$\tau_{\text{Young}} \approx 0.74$** (at $\tau_{\text{Established}} = 0.50$) aligns false rejections of good payers (FPR 7.4% vs. 5.4%, difference 2.0 pp), yet a 5.7 pp PPV gap remains (66.7% vs. 72.4%) and default detection (TPR) among young applicants collapses to 20.0% (vs. 38.2%)! In the model **without Age**, $\tau_{\text{Young}} \approx 0.65$ aligns FPR to 7.4% vs. 8.8% (at $\tau_{\text{Young}} = 0.67$: FPR 3.7% vs. 8.8%, while PPV jumps to 80.0% vs. 67.5%), vividly confirming the Impossibility Theorem.
:::

---

## References and Further Reading

*Levels 2/3: Verified Primary Sources, Standard Works & Interactive Resources*

### References

<!-- bibliography -->

### Annotated Reading Recommendations & Further Links

#### Annotated Reading Recommendations

- **Christoph Molnar (2025):** *Interpretable Machine Learning: A Guide for Making Black Box Models Explainable* (3rd ed.) [@molnar2025iml] · [Free full online edition (`christophm.github.io/interpretable-ml-book`)](https://christophm.github.io/interpretable-ml-book/). The clearest freely readable browser reference on glass-box models, Permutation Importance, LIME, SHAP, and counterfactual explanations.
- **Cynthia Rudin (2019):** *Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead*, Nature Machine Intelligence 1(5), 206–215 [@rudin2019stop] · [Publisher link (DOI: `10.1038/s42256-019-0048-x`)](https://doi.org/10.1038/s42256-019-0048-x) · [Free open-access full text on arXiv (`1811.10154`)](https://arxiv.org/abs/1811.10154). Incisive foundational article explaining why high-stakes decisions on structured tabular data always warrant trying a transparent model first.
- **Scott M. Lundberg & Su-In Lee (2017)** [@lundberg2017shap] ([NeurIPS full text on arXiv](https://arxiv.org/abs/1705.07874)), **Scott M. Lundberg et al. (2020)** [@lundberg2020treeshap] (*Nature Machine Intelligence*, `TreeSHAP`), **Lloyd S. Shapley (1953)** [@shapley1953value], and **Erik Štrumbelj & Igor Kononenko (2014)** [@strumbelj2014shapley]. The four key publications behind **SHAP** and **`TreeSHAP`**.
- **Marco Tulio Ribeiro, Sameer Singh & Carlos Guestrin (2016):** *"Why Should I Trust You?": Explaining the Predictions of Any Classifier* [@ribeiro2016lime] · [Free full text on arXiv (`1602.04938`)](https://arxiv.org/abs/1602.04938). The original **LIME** paper including the wolf-vs.-husky snow experiment.
- **Ramprasaath R. Selvaraju et al. (2017):** *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization* [@selvaraju2017gradcam] ([arXiv full text](https://arxiv.org/abs/1610.02391)), **Julius Adebayo et al. (2018):** *Sanity Checks for Saliency Maps* [@adebayo2018sanity] ([arXiv full text](https://arxiv.org/abs/1810.03292)), and **Sebastian Lapuschkin et al. (2019):** *Unmasking Clever Hans predictors* [@lapuschkin2019cleverhans] ([Open Access at Nature Communications](https://doi.org/10.1038/s41467-019-08987-4)). The methodological foundation for rigorous visual debugging of deep networks.
- **Solon Barocas, Moritz Hardt & Arvind Narayanan (2023):** *Fairness and Machine Learning: Limitations and Opportunities* (MIT Press) [@barocas2023fairml] · [Free full online edition (`fairmlbook.org`)](https://fairmlbook.org/), together with **Alexandra Chouldechova (2017)** [@chouldechova2017fair] ([arXiv full text](https://arxiv.org/abs/1703.00056)) and **Jon Kleinberg, Sendhil Mullainathan & Manish Raghavan (2017)** [@kleinberg2017tradeoffs] ([arXiv full text](https://arxiv.org/abs/1609.05807)). The authoritative references on bias sources, proxy variables, and the mathematical Impossibility Theorem.
- **European Parliament & Council (2024 / 2026 / 2016):** *Regulation (EU) 2024/1689 (EU Artificial Intelligence Act)* [@eu2024aiact] ([Official full text on EUR-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)), *Amending Regulation (EU) 2026/1744 (Digital Omnibus on AI)* [@eu2026omnibus] ([EUR-Lex](https://eur-lex.europa.eu/eli/reg/2026/1744/oj)), and *GDPR (Regulation (EU) 2016/679, esp. Art. 22)* [@eu2016gdpr] ([EUR-Lex](https://eur-lex.europa.eu/eli/reg/2016/679/oj)).

#### Interactive Browser Tools & Documentation

- **Google PAIR Explorables (Measuring Fairness):** [pair.withgoogle.com/explorables/measuring-fairness](https://pair.withgoogle.com/explorables/measuring-fairness/) (clear interactive browser simulation of confusion matrices and competing fairness metrics).
- **Official SHAP Documentation & Gallery:** [shap.readthedocs.io](https://shap.readthedocs.io/) (Python reference for `TreeExplainer`, waterfall, beeswarm, and text/image explanations).
