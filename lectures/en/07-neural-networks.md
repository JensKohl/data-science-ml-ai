---
id: "07"
order: 7
act: 3
title: "Neural Networks & Deep Learning Fundamentals"
subtitle: "From the Artificial Neuron and Backpropagation to Your First PyTorch Model"
leitfrage: "How do neural networks work, and why do they solve problems where classical models fail?"
duration: "90 min"
hasSlides: true
status: "ready"
---

## Overview and Relevance

*Level 1: Getting Started*

When your smartphone automatically detects during a run whether you are jogging on flat ground, climbing stairs, or lying motionless on the ground after a fall, it evaluates hundreds of raw readings from its accelerometer and gyroscope in real time [@anguita2013har]. Your phone does not receive a ready-made spreadsheet with a column labeled "climbing stairs"; instead, it receives a continuous stream of hundreds of individual acceleration and angular velocity measurements every second.

Why do the classical models from **[Lecture 04](/en/04-supervised-learning-regression/) through [06](/en/06-model-evaluation/)** hit a wall here? In **[Lecture 05](/en/05-supervised-learning-classification/)**, we saw that decision trees, Random Forests, and Gradient Boosting still often remain the first choice on **structured, heterogeneous tables** (such as patient records, loan applications, or marketing campaigns) [@grinsztajn2022tabular; @mcelfresh2023tabzilla]: each individual column (such as *Age = 68 years* or *Platelets < 150*) already carries a clear domain meaning, so a handful of if-then splits suffice. On **raw sensor signals, audio recordings, or high-dimensional dense feature spaces**, however, a single measurement (*"acceleration at time $t = 0.42\,\text{s}$ equals $+0.13\,g$"*) tells you almost nothing on its own. Only the interplay of hundreds of neighboring readings forms a meaningful pattern such as step cadence, motion energy, or body posture.

In the past, domain experts had to craft such features manually over weeks of work (**feature engineering**, see **[Lecture 02](/en/02-data-science-fundamentals/)**). **Artificial Neural Networks (ANNs)** and **Deep Learning** take a fundamentally different path: their intermediate layers build the required features (*internal representations*) **on their own, layer by layer, directly from raw data** [@rumelhart1986backprop] (for an overview of its historical development, see Jürgen Schmidhuber [@schmidhuber2015deeplearning]). This automatic feature formation is known as **Representation Learning**, and it marks the beginning of **Part III (Deep Learning & Responsibility)** of our course:

- **Health, sports & psychology:** Wearable sensors, ECG/EEG recordings, and voice profiles produce continuous signal streams in which multi-layer networks recognize movement patterns, sleep stages, or cardiac arrhythmias without engineers having to hand-code every waveform as a formula [@anguita2013har].
- **Business, platforms & recommender systems:** As soon as millions of rows arrive continuously in **mini-batches** and numerical features are combined with learned **embeddings ([Lecture 03](/en/03-unsupervised-learning/))** (as in the two-stage ranking of Instagram and YouTube from **[Lecture 01](/en/01-introduction-and-overview/)** [@covington2016youtube; @meta2023instagram]), deep networks show their full scalability.
- **Foundation for all modern AI systems:** Every system we cover in the coming weeks, from specialized image networks (**[Lecture 08](/en/08-computer-vision-cnn/)**) through **Transformers and Large Language Models ([Lecture 10](/en/10-sequences-transformers-llms/) and [11](/en/11-generative-ai-in-practice/))** to **AI Agents ([Lecture 12](/en/12-agentic-ai/))**, is built at its core from the exact same building blocks you will learn today.

:::slides-only{minutes="2.5" subtitle="Entering Part III: Deep Learning"}
### Why Neural Networks? When Raw Data Has No Ready-Made Features
- **Recap Lectures 04 to 06:** On structured tables (*age, lab value, interest rate*), each column already carries a fixed domain meaning; **tree ensembles** excel there [@grinsztajn2022tabular].
- **Challenge with sensors, audio & text:** A smartphone sensor outputs hundreds of raw measurements per second [@anguita2013har]; a single reading on its own carries almost no signal.
- **Core idea of Deep Learning:** Rather than hand-crafting features (*feature engineering*), a multi-layer network learns **suitable intermediate features directly from data** [@schmidhuber2015deeplearning].
- **Foundation for the rest of the course:** The same building blocks power Computer Vision (Lecture 08) as well as Transformers, LLMs, and AI Agents (Lectures 10 to 12).

> A neural network combines weighted sums, loss functions, Gradient Descent, and validation (Lectures 04 to 06) so that it can learn complex patterns directly from raw data.
<!-- notes -->
Start with the smartphone in your pocket: how does the device know whether you are sitting, standing, or climbing stairs? On 1,152 raw acceleration values, our Logistic Regression from Lecture 05 drops to around 58% accuracy, whereas in today's lecture a small multi-layer network reaches over 90%, completely without hand-crafted frequency formulas.
:::

How does **Deep Learning** fit alongside the methods we have already studied? Empirical comparison studies by **Léo Grinsztajn, Edouard Oyallon, and Gaël Varoquaux (2022)** [@grinsztajn2022tabular] and the broad **TabZilla** benchmark by **Duncan McElfresh et al. (2023)** [@mcelfresh2023tabzilla] show a clear, practical picture: on classical, irregular tables with mixed categories, skewed distributions, and sharp threshold effects, Gradient Boosting and Random Forests remain ahead surprisingly often even on larger sample sizes. Neural networks, by contrast, systematically pull ahead where **(1)** dense, continuous, or unstructured raw signals are present, **(2)** massive data streams are processed incrementally in **mini-batches** and combined with embeddings, or **(3)** multiple data modalities (*multimodal*: numbers, signals, text, images) are learned jointly inside a single end-to-end model.

:::slides-only{minutes="2.5" subtitle="Positioning After Part II"}
### Where Do We Stand? Classical Tabular ML vs. Neural Networks
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Strengths of Tree Ensembles (Lecture 05) [@grinsztajn2022tabular; @mcelfresh2023tabzilla]</strong>
<ul>
<li><strong>Heterogeneous tables:</strong> Mixed columns, outliers &amp; sharp if-then thresholds.</li>
<li><strong>Low setup cost:</strong> Hardly any scaling needed, fast training on CPU.</li>
<li><strong>Uninformative columns:</strong> Easily ignored by trees during splitting.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Strengths of Neural Networks (from Lecture 07) [@goodfellow2016deeplearning; @prince2023udl]</strong>
<ul>
<li><strong>Representation learning:</strong> Hidden layers form suitable intermediate features directly from raw signals, audio, text &amp; images.</li>
<li><strong>Scaling &amp; streaming:</strong> Trains in <em>mini-batches</em> on millions of rows &amp; GPUs.</li>
<li><strong>Modular design:</strong> Freely composable with embeddings (Lecture 03) &amp; multimodal inputs.</li>
</ul>
</div>
</div>
</div>

> **Perspective:** Deep Learning does not blindly replace the methods from Part II; it unlocks the exact data domains where individual raw columns only gain meaning through learned combinations.
<!-- notes -->
Set expectations clearly right at the start: students should not leave believing that Deep Learning automatically beats XGBoost on every small spreadsheet. Both approaches have clear domains where they excel.
:::

After this seventh chapter, you will be able to:
1. Explain how a single **artificial neuron (perceptron)** is structured, why with a Sigmoid activation it is mathematically identical to our **Logistic Regression** from **Lecture 05**, and why the popular brain analogy is misleading [@mcculloch1943neuron; @rosenblatt1958perceptron].
2. Use the historical **XOR problem** [@minsky1969perceptrons] to explain why a single neuron can only draw a straight line, why a multi-layer network **without** a non-linear activation function algebraically collapses back into a single line, and why adding a **non-linear activation** in the hidden layer makes arbitrary functions approximable [@cybenko1989approximation; @leshno1993multilayer].
3. Determine the architecture of a **Multi-Layer Perceptron (MLP)** including its parameter count, the most important activation functions (**ReLU** [@fukushima1969relu; @nair2010relu], **GELU** [@hendrycks2016gelu], **Sigmoid**, **Tanh**, **Softmax**), and the right output layer for regression, binary classification, and multi-class classification.
4. Apply the **4-step training cycle** (**Forward Pass → Compute Loss → Backpropagation → Weight Update**) [@linnainmaa1976autodiff; @werbos1974backprop; @rumelhart1986backprop], the interplay of **batch size, epochs, learning rate, and optimizers (SGD vs. AdamW)** [@kingma2015adam; @loshchilov2019adamw], and countermeasures against typical failure modes (**vanishing gradients, dead ReLUs, overfitting → Dropout & Early Stopping** [@hanson1990stochastic; @srivastava2014dropout]).
5. Implement and evaluate your own `nn.Module` in **PyTorch** [@paszke2019pytorch] with a clean training and evaluation loop (`model.train()` vs. `model.eval()`) on **1,152 raw smartphone sensor readings** (UCI HAR [@anguita2013har]).

---

## Quick Introduction

*Level 1: Getting Started*

:::slides-only{layout="section" minutes="0.5"}
# 1. Quick Introduction
## From a Single Neuron to the Power of Non-Linearity
:::

### Opening the Black Box: You Already Know the Artificial Neuron

The term *Neural Network* sounds like neuroscience and a mysterious thinking machine. Yet when we open a single node of such a network, we get an immediate surprise: **you already know this entire building block from Lecture 04 and Lecture 05.**

For an input vector $x = (x_1, x_2, \dots, x_p)$, a single **artificial neuron** (often also called a **perceptron**) performs just two elementary calculations (Figure 1):
1. **Weighted sum plus bias:** Each input $x_j$ is multiplied by a learnable **weight** $w_j$ (which controls how strongly and in which direction this feature influences the node), and a **bias** $b$ is added as a baseline offset so the node can still fire when all inputs are zero:
   $$z = w_1 x_1 + w_2 x_2 + \dots + w_p x_p + b = w^\top x + b$$
   That is literally the linear equation from **Lecture 04**.
2. **Activation function $\phi(z)$:** The intermediate score $z$ is then passed through a non-linear function that shapes the node's output $a = \phi(z)$. If we choose the S-shaped **Sigmoid function** $\sigma(z) = 1 / (1 + e^{-z})$ for $\phi(z)$, we recover **Logistic Regression from Lecture 05** identically [@cox1958logistic].

Just as important is a clear boundary around **what an artificial neuron is *not***: when neurophysiologist **Warren McCulloch** and logician **Walter Pitts** formulated the first mathematical threshold neuron in **1943** [@mcculloch1943neuron], and psychologist **Frank Rosenblatt** developed the trainable **Perceptron** from it in **1958** [@rosenblatt1958perceptron], both drew inspiration from nerve cells in the brain. Modern artificial networks, however, do **not** imitate a biological brain: real neurons communicate via precisely timed electrochemical voltage spikes, hundreds of neurotransmitters, and complex local structural remodeling. An artificial neuron, by contrast, is a simple, smoothly differentiable mathematical function, which is precisely why graphics cards can evaluate billions of them in parallel.

:::slides-only{minutes="2.5" subtitle="Mental Anchor"}
### From a Linear Model to an Artificial Neuron: What Is Inside?
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>What an Artificial Neuron Actually Computes</strong>
<ol>
<li><strong>Weighted sum (Lecture 04):</strong> Multiplies inputs <em>xⱼ</em> by weights <em>wⱼ</em> and adds the bias <em>b</em> to produce the score <em>z = wᵀx + b</em>.</li>
<li><strong>Activation (Lecture 05):</strong> Passes <em>z</em> through a non-linear function <em>a = φ(z)</em>.</li>
<li><strong>Key insight:</strong> With <em>φ = Sigmoid</em>, a single neuron is <strong>identical to Logistic Regression!</strong></li>
</ol>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>What It Is NOT (Distinction from Biology)</strong>
<ul>
<li><strong>Historical inspiration:</strong> McCulloch &amp; Pitts (1943) [@mcculloch1943neuron] and Rosenblatt (1958) [@rosenblatt1958perceptron].</li>
<li><strong>No biology:</strong> No electrochemical spikes, no synaptic biochemistry, no "thinking."</li>
<li><strong>Pure algebra:</strong> Differentiable compute nodes optimized with Gradient Descent (Lecture 04).</li>
</ul>
</div>
</div>
</div>

> A single artificial neuron computes a weighted sum plus bias followed by an activation function: with Sigmoid, it is identical to Logistic Regression from Lecture 05.
<!-- notes -->
This is the moment where much of the mystique around the phrase "Neural Network" disappears for students: a single node is not magic, just our familiar linear equation followed by a simple bend or S-curve.
:::

:::slides-and-book{minutes="3.0" subtitle="Weighted Sum, Bias & Activation" title="Anatomy of an Artificial Neuron (Perceptron)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/07-neuron-anatomie.drawio.svg" alt="Overview of an artificial neuron from left to right: on the left, inputs x_1, x_2 through x_p with connection arrows labeled by learnable weights w_1, w_2 through w_p; in the middle, Step 1 Weighted Sum plus Bias b yields the linear score z = w_1 x_1 + ... + w_p x_p + b (identical to Lectures 04 and 05); to its right, Step 2 Activation Function phi(z) such as ReLU or Sigmoid creates the non-linear bend producing output a, which passes to the next layer or the final prediction y_hat" />
<span class="ml-caption"><strong>Figure 1:</strong> Overview of an artificial neuron (perceptron). While <strong>weights <em>w<sub>j</sub></em></strong> and <strong>bias <em>b</em></strong> are the model parameters learned during training, the <strong>activation function <em>φ(z)</em></strong> is what lets connected nodes go beyond a single straight line [@rosenblatt1958perceptron; @goodfellow2016deeplearning].</span>
</div>

> **Role of weight and bias:** The weights $w_j$ control how strongly each input acts; the bias $b$ shifts the activation threshold (just like the intercept at $x = 0$ in **Lecture 04**).
<!-- notes -->
Anchor the three elements on the diagram: 1. weights w_j = dials for influence strength and sign; 2. bias b = baseline threshold even at x = 0; 3. activation function phi(z) = the crucial non-linear building block whose importance we see immediately on the next slide with the XOR problem.
:::

### Why a Single Neuron Fails and Why Non-Linearity Is Mandatory

Because a single neuron corresponds to Logistic Regression, it shares its fundamental limitation: it can cut the feature space **only with a single straight line** (or hyperplane).

In **1969**, **Marvin Minsky and Seymour Papert** proved mathematically in their famous book *Perceptrons* that a single-layer perceptron therefore fails even on seemingly trivial logical operations, notably **Exclusive-OR (XOR)** [@minsky1969perceptrons]. Under XOR, the answer is *"Yes" (Class 1)* if and only if **either** feature $x_1$ **or** feature $x_2$ is high, **not both at once** (everyday analogy: a medication works only if compound A *or* compound B is given; if both are absent nothing happens, and together they cancel each other out). Plotting these four cases in a coordinate system (Figure 2, left) places two orange triangles at top-left and bottom-right and two blue circles at bottom-left and top-right, diagonally across from each other. Place a ruler anywhere on that plot: **no single straight line in the world can separate the two groups.** A single neuron cannot beat ~50% guessing. This insight contributed heavily to the first "AI Winter" in the late 1960s (**Lecture 01**).

To overcome the limit of a single straight line, it is natural to stack multiple layers of artificial neurons one after another. Yet stacking layers alone is still mathematically insufficient: if you omit a non-linear activation function (or set $\phi(z) = z$), chaining two linear layers algebraically collapses back into a single linear layer:

$$h = W_1 x + b_1 \quad \Longrightarrow \quad \hat{y} = W_2 h + b_2 = W_2 (W_1 x + b_1) + b_2 = \underbrace{(W_2 W_1)}_{W_{\text{total}}}\, x + \underbrace{(W_2 b_1 + b_2)}_{b_{\text{total}}}$$

The product of two matrices is just another single matrix. **Even if you stack 100 linear layers without an activation function, the entire deep network algebraically collapses into a single straight line** (Figure 2, far left).

:::slides-only{minutes="2.5" subtitle="Why Depth Alone Is Not Enough"}
### The XOR Barrier & Why Non-Linearity Is Mandatory
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. The XOR Problem (Minsky &amp; Papert 1969) [@minsky1969perceptrons]</strong>
<ul>
<li><strong>Exclusive-OR:</strong> Class 1 holds for "A <em>or</em> B, but not both at once" (points lie diagonally opposite).</li>
<li><strong>Hard limit for 1 neuron:</strong> No single straight line can separate the four quadrants (~50% accuracy).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>2. Why Non-Linearity Is Required</strong>
<ul>
<li><strong>Without activation (<em>φ(z) = z</em>):</strong> <em>W₂(W₁x + b₁) + b₂ = W_new · x + b_new</em>.</li>
<li><strong>Consequence:</strong> Even 100 stacked linear layers reduce back to <strong>a single straight line</strong>!</li>
<li><strong>Solution:</strong> Only a non-linear "hinge function" (such as <strong>ReLU</strong>) between layers enables curved or piecewise-linear boundaries.</li>
</ul>
</div>
</div>
</div>

> **Fundamental law of Deep Learning:** Depth (many layers) only takes effect when paired with a **non-linear activation function** after every hidden layer.
<!-- notes -->
The short equation on the right is one of the biggest aha moments of the entire lecture: a linear function of a linear function is always linear. Only the small kink in ReLU prevents all layers from multiplying together into a single matrix.
:::

As soon as we place a non-linear activation function between layers, the picture changes immediately (Figure 2). Classical S-curves such as **Sigmoid** or **Tanh** wrap smooth, rounded contours around the quadrants. The modern **Rectified Linear Unit (ReLU)**, $\text{ReLU}(z) = \max(0, z)$, clips negative values to zero and passes positive values through unchanged [@fukushima1969relu; @nair2010relu]; it forms crisp, piecewise-linear bent edges and cleanly separates all four XOR quadrants with **100.0%** accuracy.

:::slides-and-book{minutes="3.0" subtitle="Effect of the Activation Function in PyTorch" title="XOR & Activation Functions: Linear vs. Sigmoid vs. Tanh vs. ReLU"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/07-xor-und-raumfaltung.png" alt="Four-panel decision boundary comparison of an MLP (1 hidden layer with 16 nodes) on 180 noisy XOR data points: 1. No Activation (Linear) collapses to a single straight line and reaches only 50.6% accuracy; 2. MLP with Sigmoid forms a smooth curved boundary with 100.0% accuracy; 3. MLP with Tanh forms symmetrically rounded curved boundaries with 100.0% accuracy; 4. MLP with ReLU forms sharp piecewise-linear bent edges around the four quadrants with 100.0% accuracy" />
<span class="ml-caption"><strong>Figure 2:</strong> Four networks of identical width (16 hidden nodes) trained in PyTorch on the same XOR point clouds: without an activation function (left), the network collapses to a straight line (50.6%); <strong>Sigmoid</strong> and <strong>Tanh</strong> form smooth curves, while <strong>ReLU</strong> (right) cleanly separates all four quadrants via sharp piecewise-linear hinges (100.0%) [@minsky1969perceptrons; @fukushima1969relu; @nair2010relu].</span>
</div>

> **Core takeaway of the chart:** Without non-linear activation, every network stays a straight line; the choice of activation function determines whether the decision boundary is built from smooth curves (Sigmoid, Tanh) or fast linear hinges (ReLU).
<!-- notes -->
All four models have the exact same architecture (2 -> 16 -> 1, i.e., 65 parameters). Only the activation function after the 16 nodes changes: on the left without activation, the network fails at 50.6%; next to it you immediately see how Sigmoid/Tanh draw smooth transitions while ReLU partitions the coordinate plane with straight bent edges.
:::

---

## In Detail

*Level 2: Application & Mechanics*

:::slides-only{layout="section" minutes="0.5"}
# 2. Anatomy of a Multi-Layer Perceptron
## Layers, Activation Functions & Output Heads
:::

### From a Single Node to the Multi-Layer Perceptron (MLP)

When we connect many artificial neurons in successive layers, we obtain a **Multi-Layer Perceptron (MLP)**, also known as a **fully connected feedforward network** (Figure 3, left). Historically, **Alexey Ivakhnenko and Valentin Lapa** already developed the first working learning procedures for deep multi-layer feedforward networks in **1965** (*Group Method of Data Handling*, reaching eight learned layers by 1971 [@ivakhnenko1965cybernetic; @schmidhuber2022history]), long before the term **Deep Learning** became established in the 2000s for networks with multiple hidden layers. Every MLP consists of three types of layers:

1. **Input Layer:** Receives the $p$ features $x_1, \dots, x_p$ of a data point and passes them along unchanged. No computation happens here, so there are no learnable weights. Concretely, each individual input feature gets its own input node (10 inputs for a 10-column table, 1,152 inputs for our 1,152 sensor readings, and initially one input per color channel of each pixel for images in **Lecture 08**).
2. **Hidden Layers:** One or more intermediate layers between input and output. When every node in a layer connects to every node in the preceding layer, we call it a **Fully Connected Layer** (`nn.Linear` in PyTorch; also called a *Dense Layer* in older libraries). This is where **Representation Learning** takes place: the first hidden layers combine raw features into simple sub-patterns, and deeper layers assemble those sub-patterns into increasingly informative intermediate features [@rumelhart1986backprop; @prince2023udl].
3. **Output Layer:** Produces the network's final output $\hat{y}$. Its number of nodes is dictated strictly by your task: 1 node for regression or binary yes/no classification, and $K$ nodes for classification into $K$ categories (such as the 6 everyday activities in our smartphone case study).

:::slides-and-book{minutes="3.0" subtitle="Architecture & Protection Against Memorization" title="Multi-Layer Perceptron (MLP): Fully Connected Layers & Dropout"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/07-mlp-architektur-und-dropout.drawio.svg" alt="Two-part architecture diagram: Left a) Fully connected feedforward network (MLP) with Input Layer (passes features x_1, x_2 through x_p without weights), two hidden ReLU layers (Hidden Layer 1 with nodes h_1^(1) to h_4^(1) and Hidden Layer 2 with nodes h_1^(2) to h_3^(2)), and Output Layer (y_hat_1 to y_hat_k); Right b) Dropout during training (e.g., p = 0.3), where 30% of hidden nodes are randomly crossed out in red and silenced per mini-batch, while in evaluation mode model.eval() all nodes remain active" />
<span class="ml-caption"><strong>Figure 3:</strong> Left: core architecture of a fully connected <strong>Multi-Layer Perceptron (MLP)</strong> with layer-wise notation <em>h<sub>j</sub><sup>(l)</sup></em> for node <em>j</em> in hidden layer <em>l</em>; right: the regularization technique <strong>Dropout</strong> (precursor: <em>Stochastic Delta Rule</em> [@hanson1990stochastic]; modern formulation [@hinton2012dropout; @srivastava2014dropout]), which we will use shortly to prevent overfitting.</span>
</div>

> **Architecture rule of thumb:** **Width** (nodes per layer) controls how many sub-patterns are extracted in parallel; **depth** (number of hidden layers) controls how hierarchically those sub-patterns build on one another.
<!-- notes -->
Clarify the direction of information flow on the left: feedforward means strictly left to right with no loops; h_j^(l) denotes the activation of node j in hidden layer l. On the right, briefly preview Dropout: because fully connected layers quickly accumulate hundreds of thousands of weights, randomly silencing individual nodes during training becomes our main safeguard against memorization.
:::

How many learnable parameters $(w, b)$ does such a network have? Between a layer with $n_{\text{in}}$ inputs and a subsequent layer with $n_{\text{out}}$ nodes, each of the $n_{\text{out}}$ target nodes needs exactly $n_{\text{in}}$ connection weights plus 1 bias of its own, totaling **$(n_{\text{in}} + 1) \cdot n_{\text{out}}$ parameters**. In our upcoming smartphone case study (1,152 raw signals → 256 → 128 → 6 classes), that already adds up to $(1{,}152 + 1)\cdot 256 + (256 + 1)\cdot 128 + (128 + 1)\cdot 6 = \mathbf{328{,}838}$ learnable numbers.

This also closes the loop back to the XOR problem: while a network *without* non-linear activation stays linear even with 100 layers, **George Cybenko (1989)** proved with the **Universal Approximation Theorem** [@cybenko1989approximation] (later generalized by **Moshe Leshno et al. (1993)** to any non-polynomial activation such as ReLU [@leshno1993multilayer]) that **with a non-linear activation function**, theoretically **a single sufficiently wide hidden layer** can approximate any continuous function on a bounded domain to arbitrary precision. Why do we still build **deep** networks with several moderately wide layers in practice instead of one gigantic layer? Because a single layer would require exponentially many nodes and would hopelessly memorize noise, whereas multiple stacked layers **compactly reuse** recurring substructures (our **core thesis of compression** from **Lecture 01**) [@goodfellow2016deeplearning; @prince2023udl].

:::slides-only{minutes="2.5" subtitle="Parameter Count & Theoretical Reach"}
### Parameter Counting & the Universal Approximation Theorem
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>How Many Parameters Does a Layer Learn?</strong>
<ul>
<li><strong>Formula per <code>nn.Linear(n_in, n_out)</code>:</strong> (<em>n</em><sub>in</sub> · <em>n</em><sub>out</sub>) weights + <em>n</em><sub>out</sub> biases.</li>
<li><strong>Case study example (1,152 → 256 → 128 → 6):</strong>
  <ul>
  <li>Layer 1: 1,152 × 256 + 256 = 295,168</li>
  <li>Layer 2: 256 × 128 + 128 = 32,896</li>
  <li>Output: 128 × 6 + 6 = 774 ⇒ <strong>328,838</strong> parameters!</li>
  </ul>
</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Universal Approximation Theorem [@cybenko1989approximation; @leshno1993multilayer]</strong>
<ul>
<li><strong>Non-linearity prerequisite:</strong> Only <em>with</em> non-linear activation (such as Sigmoid or ReLU) can <em>one</em> sufficiently wide hidden layer assemble any continuous curve from simple pieces to arbitrary precision (no contradiction with linear collapse without φ!).</li>
<li><strong>Why still use multiple layers (depth)?</strong> <em>One</em> huge layer would need enormously many nodes and memorize noise; <strong>several narrower layers combine sub-patterns far more compactly</strong> [@prince2023udl].</li>
</ul>
</div>
</div>
</div>

> A fully connected network often has hundreds of thousands of free weights: this gives it immense expressive power, yet makes targeted **regularization against overfitting** indispensable.
<!-- notes -->
Walk through the arithmetic briefly: the first layer alone consumes nearly 90% of all parameters (295,168 out of 328,838). That exact observation will also immediately explain next week why you cannot unleash a fully connected MLP on 48-megapixel photographs.
:::

### Choosing Activation Functions and the Right Output Layer

Which activation function $\phi(z)$ belongs in the **hidden layers**, and which belongs in the **output layer**? Separating these two roles pays off, because they serve completely different purposes (Figure 4 and Figure 5):

1. **Classical S-curves (Sigmoid and Tanh):** For decades, practitioners used $\sigma(z) = 1/(1 + e^{-z}) \in (0, 1)$ or the zero-centered hyperbolic tangent $\tanh(z) \in (-1, 1)$ in every layer. Their serious drawback in deep networks appears at the tails (Figure 4, left): once $|z| > 3$, the curve flattens almost horizontally; its derivative $\sigma'(z)$ reaches at most **0.25** even at its steepest point $z = 0$ and drops to nearly **0.00** near the edges. When backpropagation multiplies many such factors $\le 0.25$ across five or ten layers, the error signal fades away almost completely (**Vanishing Gradients**, first mathematically analyzed and proved by **Sepp Hochreiter in 1991** in his diploma thesis supervised by **Jürgen Schmidhuber** [@hochreiter1991untersuchungen; @schmidhuber2022history]).
2. **Modern standards for hidden layers (ReLU and GELU):** The **Rectified Linear Unit** $\text{ReLU}(z) = \max(0, z)$ was already introduced in **1969** by **Kunihiko Fukushima** in multi-layer analog networks [@fukushima1969relu; @schmidhuber2022history] and rediscovered in **2010** by **Vinod Nair and Geoffrey Hinton** as a major advance for modern deep learning [@nair2010relu]. Its strength (Figure 4, right): for all positive inputs ($z > 0$), its **slope is strictly constant at 1**, allowing error signals to flow undamped through many layers, and evaluating `max(0, z)` costs almost no compute. Modern language models (**Lecture 10**) frequently use **GELU (Gaussian Error Linear Unit, Hendrycks & Gimpel 2016)** [@hendrycks2016gelu], a smoothly rounded relative of ReLU without a hard kink at $z = 0$.

:::slides-and-book{minutes="2.5" subtitle="Side-by-Side Comparison for Hidden Layers" title="Activation Functions for Hidden Layers: Sigmoid & Tanh vs. ReLU & GELU"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/07-aktivierungsfunktionen-hidden.png" alt="Two-panel chart of activation functions for hidden layers: Left 1. Classical S-Curves Sigmoid in (0, 1) and Tanh in (-1, 1) with red dashed derivative sigma'(z) less than or equal to 0.25 and red-shaded saturation zones on the left and right (slope near 0, Vanishing Gradients); Right 2. Modern Standards for Hidden Layers ReLU = max(0, z) with constant slope 1 for z > 0 and smoothly rounded GELU curve, plus annotation showing output and slope 0 for z < 0" />
<span class="ml-caption"><strong>Figure 4:</strong> Why <strong>ReLU</strong> [@fukushima1969relu; @nair2010relu] and <strong>GELU</strong> [@hendrycks2016gelu] (right) have replaced Sigmoid and Tanh (left) in hidden layers: for <em>z</em> &gt; 0, the derivative remains constant at 1 instead of vanishing in flat saturation zones (<strong>Vanishing Gradients</strong> [@hochreiter1991untersuchungen]).</span>
</div>

> **Rule of thumb for practice:** Put **ReLU** (or **GELU**) in **all hidden layers** by default; in the **output layer**, use a **linear output $\hat{y} = z$** (regression), **Sigmoid** (2 classes), or **Softmax** ($K$ classes) depending on the task.
<!-- notes -->
Show both halves side by side: on the left, you immediately see why Sigmoid networks stop learning after a few layers (maximum slope 0.25, near 0 at the edges). On the right, ReLU keeps the slope strictly at 1 for all active nodes.
:::

3. **The Output Layer (Linear, Sigmoid, or Softmax):** At the end of the network, we no longer want to build intermediate features; we want to output the exact value format required by the task:
   - **Regression ($y \in \mathbb{R}$, e.g., housing price or temperature from Lecture 04):** The output layer consists of a single fully connected node (`nn.Linear(n_last, 1)`) that computes a weighted sum plus bias just like Linear Regression: $\hat{y} = w_{\text{out}}^\top h + b_{\text{out}}$. It is followed by the **identity function** $\phi(z) = z$ (**no bounding curve like Sigmoid or ReLU**), so the output can predict any positive or negative number from $-\infty$ to $+\infty$ *(with Sigmoid, every price prediction would be trapped between 0 and 1; with ReLU, negative values like −5 °C would be impossible)*. Matching loss function: **`nn.MSELoss()`** or **`nn.L1Loss()`** (MAE).
   - **Binary classification ($y \in \{0, 1\}$, e.g., inpatient yes/no from Lecture 05):** 1 output with **Sigmoid** produces a probability $\hat{p} \in (0, 1)$; loss function: **Binary Cross-Entropy** (combined in PyTorch into the numerically stable **`nn.BCEWithLogitsLoss()`** applied directly to the raw score $z$).
   - **Multi-class classification ($K \ge 3$ categories, e.g., 6 smartphone activities):** $K$ output nodes first emit unnormalized raw scores (**logits**) $z_1, \dots, z_K \in \mathbb{R}$, which can also be negative (Figure 5, left). The **Softmax function** converts this vector via the exponential function into positive class probabilities $\hat{p}_k \in (0, 1)$ that are guaranteed to sum to **1.0 (100%)** (Figure 5, right):

     $$\hat{p}_k = \text{Softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

     In PyTorch, **`nn.CrossEntropyLoss()`** performs both the Softmax conversion and the cross-entropy loss in a single, numerically stable step *(which is why your PyTorch model must **not** put a second `nn.Softmax()` before `nn.CrossEntropyLoss()`)*.

:::slides-and-book{minutes="2.0" subtitle="Output Layer for Multi-Class Tasks" title="Softmax in the Output Layer: From Raw Scores to Probabilities"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/07-softmax-ausgabeschicht.png" alt="Two-panel illustration of the Softmax output layer using the 6 smartphone activities: Left 1. Before Softmax shows unnormalized positive and negative raw scores (logits z_k: Walking +3.1, Upstairs +1.4, Downstairs +0.5, Standing -0.9, Sitting -1.2, Laying -2.1); Right 2. After Softmax converts them via the exponential function into positive class probabilities summing to exactly 100.0% (Walking 77.3%, Upstairs 14.1%, Downstairs 5.7%, Standing 1.4%, Sitting 1.0%, Laying 0.4%)" />
<span class="ml-caption"><strong>Figure 5:</strong> How the <strong>Softmax output layer</strong> works for <em>K</em> = 6 target classes: arbitrary positive and negative raw scores <em>z<sub>k</sub></em> (left) are converted via <em>e<sup>z<sub>k</sub></sup></em> / Σ<sub><em>j</em></sub> <em>e<sup>z<sub>j</sub></sup></em> into a valid probability distribution summing to 100.0% (right; individual values rounded to one decimal place) [@goodfellow2016deeplearning; @prince2023udl].</span>
</div>

> **Why Softmax belongs in the output layer:** Unlike ReLU, Softmax does not act on each node in isolation; it couples all $K$ output nodes together so their probabilities sum to exactly 100%.
<!-- notes -->
Point out on the left that the final linear layer also outputs negative numbers such as -1.2 or -2.1. Exponentiating e to the power of z_k makes every value strictly positive, amplifies clear leads (like +3.1 for Walking), and dividing by the total sum makes all bars on the right add up to exactly 100%.
:::

:::slides-only{minutes="2.5" subtitle="Toolkit for Your Models"}
### Guide: Which Output Layer & Loss Function for Which Task?

| Task | Output Nodes | Output Activation | Loss Function (Theory) | Canonical Choice in PyTorch |
|---|---:|---|---|---|
| **Regression** (e.g., price, temperature, Lecture&nbsp;04) | 1 | **Linear / Identity** ($\hat{y} = z \in \mathbb{R}$) | MSE or MAE | Raw output + `nn.MSELoss()` |
| **Binary classification** (Yes / No, Lecture&nbsp;05) | 1 | **Sigmoid** $\sigma(z) \in (0, 1)$ | Binary Cross-Entropy (Log Loss) | 1 raw logit + **`nn.BCEWithLogitsLoss()`** |
| **Multi-class** ($K \ge 3$ categories) | $K$ | **Softmax** ($\sum \hat{p}_k = 1$) | Multi-Class Cross-Entropy | $K$ raw logits + **`nn.CrossEntropyLoss()`** |

> **Important PyTorch pitfall:** `nn.BCEWithLogitsLoss()` and `nn.CrossEntropyLoss()` already compute Sigmoid and Softmax **internally** in a numerically stable way. The final layer of your `nn.Module` therefore always returns the **raw, unmodified scores (logits)**!
<!-- notes -->
Underline this practical tip heavily: nearly every PyTorch beginner accidentally adds `nn.Softmax()` at the end of the network and passes the result into `nn.CrossEntropyLoss()`, which applies Softmax twice and severely slows down learning.
:::

---

:::slides-only{layout="section" minutes="0.5"}
# 3. How a Neural Network Learns
## Backpropagation, Hyperparameters, Pitfalls & PyTorch
:::

### The 4-Step Training Cycle and the Intuition Behind Backpropagation

How does a network find suitable numerical values for **328,838 weights and biases** at the same time? Just as in Linear Regression from **Lecture 04**, by repeatedly trying, measuring the error, and stepping opposite to the steepest error slope (**Gradient Descent** [@cauchy1847gradient; @robbins1951stochastic]). For each small packet of data (**mini-batch**, e.g., 64 time windows), the network executes exactly **four steps** (Figure 6):

1. **Forward Pass:** The mini-batch $X_{\text{batch}}$ flows layer by layer from left to right through the network until the current predictions $\hat{y}$ appear at the output layer. At the start of training, the weights are randomly initialized, so the first prediction is pure guessing.
2. **Compute Loss:** The loss function compares $\hat{y}$ with the true target values $y_{\text{batch}}$ and condenses all errors in the batch into a single error number $\mathcal{L}$ (in the literature, the per-example error is often called *loss* and the dataset average *cost*; in PyTorch, the batch average is uniformly called `loss`).
3. **Backpropagation:** Now comes the core problem of **credit assignment**: *which of the 328,838 weights deep inside the network was responsible for what share of this error?* **Backpropagation** answers this directly: by repeatedly applying the **chain rule of calculus** (first written in differential notation in **1676** by **Gottfried Wilhelm Leibniz** [@leibniz1676chainrule]) from back to front, the algorithm computes in a single backward pass the exact numerical value of the partial derivative $\frac{\partial \mathcal{L}}{\partial w}$ for **every** weight $w$ in the entire network.
4. **Weight Update (Optimizer Step):** From those gradients, the optimizer computes the numerical correction delta $\Delta w$ (scaled by the **learning rate $\eta$**) and subtracts it from each weight so that the loss decreases (in the simplest case, $w \leftarrow w - \eta \cdot \frac{\partial \mathcal{L}}{\partial w}$).

Here too, a closer look at the chronological development is worthwhile [@schmidhuber2015deeplearning; @schmidhuber2022history]: the underlying mathematical algorithm, **reverse-mode automatic differentiation**, was already described with working program code in **1970** by Finnish computer scientist **Seppo Linnainmaa** in his master's thesis [@linnainmaa1976autodiff]. **Paul Werbos** first proposed in his **1974** Harvard dissertation to apply this exact procedure to train artificial neural networks [@werbos1974backprop]. Backpropagation then gained worldwide prominence in **1986** through the *Nature* paper by **David Rumelhart, Geoffrey Hinton, and Ronald Williams**, who demonstrated how hidden layers develop meaningful internal feature representations through it [@rumelhart1986backprop].

:::slides-and-book{minutes="3.0" subtitle="The Heart of Every Training Run" title="The 4-Step Training Cycle of a Neural Network (per Mini-Batch)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/07-trainingszyklus-backprop.drawio.svg" alt="Circular 4-step diagram of the training cycle per mini-batch with the corresponding PyTorch commands: 1. Forward Pass (blue): mini-batch X_batch flows left to right to prediction y_hat (logits = model(X_batch)); 2. Compute Loss (amber): loss function compares y_hat with y_batch to produce error number L (loss = criterion(logits, y_batch)); 3. Backpropagation (slate blue): chain rule decomposes the error backward into gradients dL/dw for every weight (optimizer.zero_grad(); loss.backward()); 4. Weight Update / Optimizer Step (green): optimizer adjusts all weights opposite to the error slope (optimizer.step()) before the next mini-batch starts; center note: 1 pass over all batches = 1 epoch" />
<span class="ml-caption"><strong>Figure 6:</strong> The four-step learning cycle per mini-batch and its direct 1:1 translation into five lines of PyTorch code (historical development of backpropagation: Linnainmaa, master's thesis 1970 / article [@linnainmaa1976autodiff]; Werbos [@werbos1974backprop]; Rumelhart, Hinton &amp; Williams [@rumelhart1986backprop]).</span>
</div>

> **Efficiency of Backpropagation:** To compute the correction deltas $\Delta w$ for all 328,838 weights, backpropagation (`loss.backward()`) uses the chain rule to deliver the exact gradient $\frac{\partial \mathcal{L}}{\partial w}$ for every weight in **a single backward pass** (instead of probing each weight individually); `optimizer.step()` then subtracts each delta from its weight.
<!-- notes -->
Make the efficiency gain concrete: without backpropagation, training a 7-billion-parameter language model would require running the entire text forward 7 billion times just to take a single learning step. With backpropagation, the backward pass costs roughly the same compute as a single forward pass.
:::

How does the **chain rule** work intuitively in this backward error attribution? Picture a **bicycle drivetrain with multiple gears**: if your pedal crank turns the middle gear **twice** as fast ($2\times$), and that middle gear drives the rear wheel **three times** as fast ($3\times$), then the rear wheel turns **$2 \times 3 = 6$ times** as fast as your crank [@leibniz1676chainrule]. Following that exact gear-ratio principle, backpropagation multiplies the local sensitivities of stacked layers from back to front (you can find a concise refresher on derivatives in **[Appendix B](/en/appendix-b-mathematics/)**):

$$\frac{\partial \mathcal{L}}{\partial w_1} = \underbrace{\frac{\partial \mathcal{L}}{\partial \hat{y}}}_{\text{error at output}} \cdot \underbrace{\frac{\partial \hat{y}}{\partial a_1}}_{\text{weight to output}} \cdot \underbrace{\frac{\partial a_1}{\partial z_1}}_{\text{slope of activation}} \cdot \underbrace{\frac{\partial z_1}{\partial w_1}}_{\text{input } x}$$

If a path was switched off to zero during the forward pass (such as an inactive ReLU neuron with $z_1 < 0$ and slope 0), the entire product becomes 0: that node did not contribute to the current error and receives **no update**. Conversely, if a node contributed heavily to the output error via a large weight, its weight receives a correspondingly large correction.

:::slides-only{minutes="3.0" subtitle="Intuition & History"}
### Backpropagation Intuitively: Error Attribution via the Chain Rule
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>The Chain Rule (Leibniz 1676) [@leibniz1676chainrule]</strong>
<ul>
<li><strong>Gear-ratio principle:</strong> Just like gears (2× times 3× = 6×), sensitivities multiply from back to front: <em>∂L/∂w₁ = (∂L/∂ŷ) · (∂ŷ/∂a₁) · (∂a₁/∂z₁) · (∂z₁/∂w₁)</em>.</li>
<li><strong>Direct consequences for learning:</strong> Input = 0 or inactive ReLU → no update; flat Sigmoid curve → barely any signal; large share of error → strong update.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Historical Priority [@schmidhuber2022history]</strong>
<ol>
<li><strong>Seppo Linnainmaa (1970 / 1976):</strong> Reverse-mode automatic differentiation including program code [@linnainmaa1976autodiff].</li>
<li><strong>Paul Werbos (1974):</strong> First application of the method to artificial neural networks [@werbos1974backprop].</li>
<li><strong>Rumelhart, Hinton &amp; Williams (1986):</strong> Showed in <em>Nature</em> how hidden layers learn their own features with it [@rumelhart1986backprop].</li>
</ol>
</div>
</div>
</div>

> **Key takeaway on Backpropagation:** The chain rule passes the prediction error backward through every layer and determines for each weight the exact share it contributed to the output error.
<!-- notes -->
From this single product of four factors, you can also immediately see the vanishing gradient problem: if every middle factor for Sigmoid is at most 0.25, then after eight layers only 0.25 to the 8th power = 0.000015 remains, so the first layer feels nothing of the error.
:::

:::vertiefung{title="Mathematical Deep Dive 1: A Complete Backpropagation Step with Concrete Numbers"}
Let us work through one full cycle by hand on a tiny **2-layer mini-network** (for a refresher on derivatives and the chain rule, see **[Appendix B](/en/appendix-b-mathematics/)**):
- **Given:** One data point $x = 2.0$ with true target $y = 1.0$ and squared loss $\mathcal{L} = \frac{1}{2}(\hat{y} - y)^2$.
- **Initial parameters:** Hidden neuron with $w_1 = 0.5$, $b_1 = 0.0$, and ReLU activation $a_1 = \max(0, z_1)$; output neuron (linear) with $w_2 = -0.4$, $b_2 = 0.2$, learning rate $\eta = 0.1$.

1. **Forward Pass (from left to right):**
   $$z_1 = w_1 x + b_1 = 0.5 \cdot 2.0 + 0.0 = \mathbf{1.0} \quad \Longrightarrow \quad a_1 = \text{ReLU}(1.0) = \mathbf{1.0}$$
   $$\hat{y} = w_2 a_1 + b_2 = (-0.4)\cdot 1.0 + 0.2 = \mathbf{-0.2}$$
2. **Compute loss $\mathcal{L}$:**
   $$\mathcal{L} = \frac{1}{2}(-0.2 - 1.0)^2 = \frac{1}{2}(-1.2)^2 = \mathbf{0.72}$$
3. **Backpropagation (from right to left via the chain rule):**
   - Derivative at the output: $\frac{\partial \mathcal{L}}{\partial \hat{y}} = \hat{y} - y = \mathbf{-1.2}$ (prediction is too low by 1.2).
   - Gradients of the **output layer**:
     $$\frac{\partial \mathcal{L}}{\partial w_2} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot a_1 = (-1.2)\cdot 1.0 = \mathbf{-1.2}, \qquad \frac{\partial \mathcal{L}}{\partial b_2} = \mathbf{-1.2}$$
   - Pass the error signal back into the **hidden layer** (since $z_1 = 1.0 > 0$, the ReLU slope is $\text{ReLU}'(z_1) = 1$):
     $$\frac{\partial \mathcal{L}}{\partial a_1} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot w_2 = (-1.2)\cdot (-0.4) = \mathbf{+0.48} \quad \Longrightarrow \quad \frac{\partial \mathcal{L}}{\partial z_1} = +0.48 \cdot 1 = \mathbf{+0.48}$$
     $$\frac{\partial \mathcal{L}}{\partial w_1} = \frac{\partial \mathcal{L}}{\partial z_1} \cdot x = 0.48 \cdot 2.0 = \mathbf{+0.96}, \qquad \frac{\partial \mathcal{L}}{\partial b_1} = \mathbf{+0.48}$$
4. **Weight Update ($\theta_{\text{new}} = \theta - \eta \cdot \text{gradient}$ with $\eta = 0.1$):**
   $$w_2^{\text{new}} = -0.4 - 0.1\cdot(-1.2) = \mathbf{-0.28}, \quad b_2^{\text{new}} = 0.2 - 0.1\cdot(-1.2) = \mathbf{+0.32}$$
   $$w_1^{\text{new}} = 0.5 - 0.1\cdot 0.96 = \mathbf{0.404}, \quad b_1^{\text{new}} = 0.0 - 0.1\cdot 0.48 = \mathbf{-0.048}$$
   *Check on the next forward pass:* $z_1^{\text{new}} = 0.404 \cdot 2 - 0.048 = 0.76 \Rightarrow \hat{y}^{\text{new}} = -0.28 \cdot 0.76 + 0.32 = \mathbf{+0.107}$. In a single step, the loss $\mathcal{L}$ dropped almost by half, from **0.72 to 0.399**!
   `loss.backward()` in PyTorch performs this exact calculation automatically for hundreds of thousands of weights.
:::

### The Four Core Tuning Knobs (Hyperparameters) of Training

While weights and biases are learned by the network itself, you set four interrelated **hyperparameters** before training starts that control speed, stability, and generalization (Figure 7):

1. **Batch Size:** Determines how many training examples pass through the network together as a packet before one weight update takes place.
   - *Full-Batch* (all 5,858 time windows at once): performs only **a single** update per epoch, consumes lots of memory, and makes painfully slow progress (Figure 7, right, red dashed line).
   - *Pure single-example SGD (Batch Size = 1)*: updates after every single data point, but bounces around noisily and underutilizes parallel hardware.
   - *Mini-Batch (32, 64, or 128, the practical standard)*: combines fast hardware parallelization with many targeted updates per epoch (92 updates per epoch at Batch Size = 64), and the mild sampling noise even helps the network find flatter, better-generalizing minima [@goodfellow2016deeplearning].
2. **Number of Epochs:** One **epoch** means the network has seen **the entire training dataset once** (split into its mini-batches). Too few epochs cause **underfitting**; training for too many epochs without **Early Stopping** or regularization (**Dropout**, **Weight Decay**) lets the network memorize the training data (**overfitting**). In practice, you pick a generous upper limit (e.g., 40 to 100 epochs) and stop automatically via **Early Stopping** at the best validation point.
3. **Learning Rate ($\eta$):** By far the most important hyperparameter. If $\eta$ is far too small, training barely crawls forward; if $\eta$ is too large (e.g., $\eta = 0.025$ with AdamW in Figure 7, left), the optimizer overshoots the valley and the loss oscillates wildly. A reliable starting value for Adam / AdamW is **0.001** ($10^{-3}$) to **0.0005** ($5 \cdot 10^{-4}$); advanced runs gently lower $\eta$ toward the end of training (*Learning Rate Decay / Cosine Annealing* [@loshchilov2017sgdr]).
4. **Optimizer (SGD vs. Adam / AdamW):** Classical **Stochastic Gradient Descent (SGD)** applies the same rigid step size to all 328,838 weights and progresses slowly in narrow ravines; **Momentum** (Polyak 1964 [@polyak1964momentum]) smooths the direction like a heavy rolling ball. **Adam (Adaptive Moment Estimation, Kingma & Ba 2015)** [@kingma2015adam] combines this directional memory with an **individually adapted step size for every single weight**. **Ilya Loshchilov and Frank Hutter (2019)** showed at ICLR that classical $L_2$ weight penalties are distorted inside Adam's adaptive scaling and cleanly decoupled the shrinkage step as **AdamW (Adam with Decoupled Weight Decay)** [@loshchilov2019adamw], which is the reliable default optimizer in PyTorch and modern language models.

:::slides-only{minutes="2.5" subtitle="Pacing Training Efficiently"}
### Epochs & Mini-Batches: Why Batch Size 32–128 Is the Standard

| Strategy | Updates per Epoch (at 5,858&nbsp;rows) | Compute Speed & Hardware | Learning Behavior & Generalization |
|---|---:|---|---|
| **Single-example SGD (Batch&nbsp;=&nbsp;1)** | 5,858&nbsp;updates | Slow (no matrix parallelism) | Heavily noisy jumps |
| **Mini-Batch (32 to 128)** | **46 to 184&nbsp;updates** | **Fast** (ideal for CPU &amp; GPU) | **Best trade-off:** stable + helpful noise |
| **Large Batch (512+)** | 12&nbsp;updates | Fast epoch, high memory use | Few steps per epoch, often sharper minima |
| **Full-Batch (5,858)** | Only 1&nbsp;update! | Sluggish on large datasets | Exact gradient, needs very many epochs |

> **Terminology anchor:** **1 Epoch** = one full pass over the entire training set; **1 Iteration (Step)** = one forward/backward update on exactly **one mini-batch**.
<!-- notes -->
Clarify a classic exam and comprehension question: if 6,400 training rows are trained with Batch Size 64 over 10 epochs, how many times are the weights updated? 100 batches per epoch = 100 updates, so over 10 epochs that is 1,000 weight updates in total.
:::

:::slides-and-book{minutes="3.0" subtitle="Real PyTorch Measurement on Our Sensor Data" title="Optimizer, Learning Rate & Batch Size in a Direct PyTorch Comparison"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/07-optimizer-und-batchsize.png" alt="Two-panel PyTorch experiment chart on the smartphone sensor data (UCI HAR): Left 1. Optimizer and learning rate comparison over 20 epochs: AdamW with too high a learning rate 0.025 (red dashed) oscillates unstably above 1.0; plain SGD at 0.008 (amber) drops only slowly; SGD with momentum 0.9 (blue) and AdamW with moderate learning rate 0.0005 (green) reach low validation losses below 0.25 after just a few epochs; Right 2. Effect of batch size at equal epoch count: Mini-Batch 64 (92 updates/epoch, green) and Mini-Batch 16 (blue) quickly reach high validation accuracy, whereas Full-Batch 5,858 (only 1 update/epoch, red dashed) catches up much more slowly" />
<span class="ml-caption"><strong>Figure 7:</strong> Real PyTorch training runs of a three-layer MLP on the smartphone dataset: left, the effect of optimizer and learning rate <em>η</em> [@polyak1964momentum; @kingma2015adam; @loshchilov2019adamw]; right, the difference between 92 mini-batch updates (Batch Size = 64) and a single full-batch update per epoch.</span>
</div>

> **Proven starter recipe for almost any new MLP:** **AdamW** with learning rate **$\eta = 0.001$** (or $5 \cdot 10^{-4}$), **Batch Size = 64**, and monitoring validation loss for **Early Stopping**.
<!-- notes -->
Both panels show real measurements from our PyTorch script over 20 epochs: on the left you immediately see how a learning rate 50x too large (0.025, red dashed) completely destabilizes training, while AdamW with eta = 0.0005 drops into the valley in just a few epochs. On the right you see why Full-Batch falls hopelessly behind at the same epoch count: over 20 epochs, Full-Batch only got to take 20 steps, whereas Mini-Batch 64 took 1,840 steps.
:::

### Systematic Challenges When Training Deep Networks & Countermeasures

Because deep networks multiply hundreds of thousands of coupled weights across many layers, four **typical systematic failure modes** arise that you can recognize from clear symptoms and fix systematically (Figure 8):

1. **Unscaled inputs & poor initial weights:** If features span wildly different orders of magnitude (or if you accidentally set all initial weights to exactly 0), the intermediate sums $z$ either explode to `NaN` errors or every node in a layer learns the exact same thing due to identical symmetry. *Countermeasure:* Always normalize inputs with a `StandardScaler` fit solely on `X_train` (**Lectures 03 & 06**) and pick a random initialization matched to the activation function (**Kaiming He initialization** for ReLU [@he2015delving], **Xavier/Glorot initialization** for Tanh/Sigmoid [@glorot2010understanding]; see Deep Dive 2 for details on PyTorch's defaults).
2. **Vanishing Gradients (Hochreiter 1991 [@hochreiter1991untersuchungen; @schmidhuber2022history]):** In Sigmoid or Tanh chains, the backpropagated error signal shrinks toward zero layer by layer, leaving early layers virtually frozen. *Countermeasure:* Use **ReLU** [@fukushima1969relu; @nair2010relu] or **GELU** [@hendrycks2016gelu] in hidden layers (and add normalization and skip connections in very deep architectures, see Outlook).
3. **Dead ReLUs:** If an overly large update pushes a ReLU node's bias so far negative that $z < 0$ for *every* training point, the node outputs only 0, and because its slope to the left of zero is also 0, no gradient ever flows through it again. *Countermeasure:* Moderate learning rate ($\eta \le 10^{-3}$) with AdamW, or smooth/leaky variants such as GELU [@hendrycks2016gelu] or LeakyReLU [@maas2013leakyrelu].
4. **Severe Overfitting (Memorization):** With 328,838 parameters, an MLP can easily memorize the individual quirks of specific training subjects; training loss drops toward 0.00 while **validation loss climbs back up** (**Lecture 06**). *Three complementary countermeasures:*
   - **Dropout:** During each training batch, `nn.Dropout(p)` randomly sets a fraction $p$ (typically 0.2 to 0.4) of hidden nodes temporarily to 0 (and automatically scales up the remaining nodes by $\frac{1}{1-p}$ via *inverted dropout*). No node can blindly rely on a specific neighbor (*co-adaptation* is broken), so the network behaves like an ensemble of many thinned sub-networks. Conceptually, this stochastic masking during learning dates back to **Stephen J. Hanson's *Stochastic Delta Rule* (1990)** [@hanson1990stochastic; @schmidhuber2022history]; **Geoffrey Hinton et al. (2012)** coined the name **Dropout** [@hinton2012dropout], and **Nitish Srivastava et al. (2014)** established it as a standard Deep Learning tool [@srivastava2014dropout].
   - **Decoupled Weight Decay (AdamW):** Keeps weight magnitudes moderate, analogous to Ridge regularization from **Lecture 04** [@loshchilov2019adamw].
   - **Early Stopping:** Saves the model state (`state_dict`) after each epoch whenever validation loss reaches a new low, and halts training once validation loss fails to improve for several *patience* epochs.

:::slides-and-book{minutes="3.0" subtitle="Systematic Diagnosis & Remedies" title="Four Typical Failure Modes of Deep Networks & Their Countermeasures"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/07-fallstricke-und-gegenmassnahmen.drawio.svg" alt="Four-column overview of systematic deep learning failure modes with red symptom cards on top and green countermeasures below: 1. Unscaled Inputs (z in extreme ranges, loss oscillates or becomes NaN -> StandardScaler fit on X_train only plus targeted He/Xavier init such as nn.init.kaiming_normal_); 2. Vanishing Gradients (Sigmoid/Tanh tails have slope at most 0.25, early layers stop learning -> ReLU or GELU in hidden layers, plus Skip Connections and BatchNorm in very deep nets); 3. Dead ReLUs / Instability (excessive learning rate pushes nodes permanently into z < 0 with slope 0 -> AdamW with moderate learning rate around 0.001, scheduler, or GELU / LeakyReLU); 4. Severe Overfitting (train loss drops toward 0, val loss rises again -> Dropout p = 0.2 to 0.4, Weight Decay in AdamW, and Early Stopping at the validation minimum)" />
<span class="ml-caption"><strong>Figure 8:</strong> The four most common sources of failure when training multi-layer networks and their direct technical countermeasures [@glorot2010understanding; @he2015delving; @maas2013leakyrelu; @hanson1990stochastic; @srivastava2014dropout; @loshchilov2019adamw].</span>
</div>

> **Practical rule of thumb:** When a neural network fails to learn or generalizes poorly, the cause almost always lies in one of these four places: **scaling**, **activation**, **learning rate**, or **missing regularization**.
<!-- notes -->
These four columns serve as a practical debugging checklist for students: before blindly adding more layers, check in order: 1. Are my inputs scaled? 2. Is ReLU/GELU in the hidden layers? 3. Is the learning rate around 0.001? 4. Are Dropout and Early Stopping active?
:::

:::slides-only{minutes="2.5" subtitle="Safeguard Against Memorization"}
### Stopping Overfitting in the Network: Dropout, Weight Decay & Early Stopping
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. Dropout (<code>nn.Dropout(p=0.3)</code>)</strong>
<ul>
<li><strong>Principle:</strong> Randomly silences 30% of nodes per training batch, preventing blind reliance on neighbors (<em>co-adaptation</em>).</li>
<li><strong>History [@schmidhuber2022history]:</strong> Precursor <em>Stochastic Delta Rule</em> (Hanson 1990 [@hanson1990stochastic]) → coined &amp; popularized by Hinton et al. (2012) [@hinton2012dropout] &amp; Srivastava et al. (2014) [@srivastava2014dropout].</li>
<li><strong>Important:</strong> During evaluation (<code>model.eval()</code>), <strong>all</strong> nodes are active again!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>2. Weight Decay (AdamW) &amp; Early Stopping</strong>
<ul>
<li><strong>Weight Decay [@loshchilov2019adamw]:</strong> Gently shrinks overly large weights at every step (like the Ridge penalty in Lecture 04).</li>
<li><strong>Early Stopping:</strong> Checks the <strong>validation loss</strong> after every epoch (with no gradient update!).</li>
<li><strong>Save checkpoint:</strong> Once validation loss climbs back up, restore the weights from the best epoch.</li>
</ul>
</div>
</div>
</div>

> **Mandatory mode switch in PyTorch:** Before training, call **`model.train()`** (Dropout on); before every validation and test pass, call **`model.eval()`** (Dropout off)!
<!-- notes -->
Emphasizing `model.train()` vs. `model.eval()` saves students hours of debugging in practice: if you forget `model.eval()` during testing, Dropout keeps randomly dropping nodes during inference and unnecessarily degrades test accuracy.
:::

:::slides-only{minutes="2.5" subtitle="Reading Learning Curves Reliably"}
### Diagnostic Compass: Reading Training and Validation Curves Properly

| Observation in the Loss Plot (Train Loss vs. Val Loss) | Diagnosis | Concrete Next Step |
|---|---|---|
| **Both losses stay high** and barely decrease | **Underfitting** (or $\eta$ far too small) | Add nodes/layers, train longer, or raise learning rate $\eta$ slightly |
| **Loss jumps wildly up and down** or turns `NaN` | **Instability** ($\eta$ too large / unscaled) | Check `StandardScaler` and cut learning rate by a **factor of 5 to 10** |
| **Train Loss $\to 0$, while Val Loss rises after epoch $k$** | **Overfitting** (memorization!) | **Early Stopping** at epoch $k$, raise **Dropout** (0.2&nbsp;→&nbsp;0.4), `weight_decay` |
| **Train Loss slightly above Val Loss**, both drop steadily | **Normal with active Dropout!** | Not a bug: part of the network is muted in training, while all nodes help under `model.eval()` |

> **Evaluating learning curves:** Compare training and validation loss at every epoch: once validation loss rises again, stop via Early Stopping. With Dropout active, validation loss can initially lie below training loss because all nodes participate again under `model.eval()`.
<!-- notes -->
The fourth row answers a question that comes up in every hands-on course: "Why is my validation error suddenly lower than my training error? Do I have data leakage?" No: with Dropout active, training loss is measured with throttled nodes, whereas validation loss under `model.eval()` uses the full network.
:::

:::vertiefung{title="Mathematical & Technical Deep Dive 2: Why Kaiming He Initialization Keeps Variance Stable Across Many Layers"}
Why must you **never set all initial weights to exact 0**, yet also not draw them from a standard normal distribution $\mathcal{N}(0, 1)$?
- **The symmetry problem at $W = 0$:** If all nodes in a hidden layer start with identical weights of 0, they compute the exact same value in the forward pass and receive the exact same gradient in the backward pass: all 256 nodes would remain identical clones of a single neuron forever.
- **The variance problem with overly large or small random numbers:** If a layer has $n_{\text{in}}$ uncorrelated inputs with mean 0 and variance 1 (e.g., $n_{\text{in}} = 1{,}152$), the variance of the sum $z = \sum_{j=1}^{n_{\text{in}}} w_j x_j$ is:
  $$\text{Var}(z) = n_{\text{in}} \cdot \text{Var}(w) \cdot \text{Var}(x)$$

  Drawing $w \sim \mathcal{N}(0, 1)$ inflates the variance by a factor of 1,152 in the very first layer (overflowing to `Inf`/`NaN` after just a few layers). For symmetric activations like Tanh, **Xavier Glorot and Yoshua Bengio (2010)** derived **Xavier initialization** ($\text{Var}(w) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$) [@glorot2010understanding]. Because a following **ReLU activation** clips the negative half of signals to 0 on average (halving the variance), **Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun (2015)** [@he2015delving] showed that variance stays constant near 1 across arbitrarily many ReLU layers precisely when:
  $$\text{Var}(w) = \frac{2}{n_{\text{in}}} \quad \Longleftrightarrow \quad \text{standard deviation } \sigma_w = \sqrt{\frac{2}{n_{\text{in}}}}$$

  **Important PyTorch practical note:** For historical compatibility reasons, `nn.Linear` in PyTorch defaults to `nn.init.kaiming_uniform_(weight, a=math.sqrt(5))`. With $a = \sqrt{5}$, that corresponds to a uniform distribution on $[-1/\sqrt{n_{\text{in}}},\, +1/\sqrt{n_{\text{in}}}]$ with variance $\text{Var}(w) = \frac{1}{3\,n_{\text{in}}}$, which is **6 times smaller** than the theoretical He-ReLU optimum $\frac{2}{n_{\text{in}}}$. For shallow 2- to 3-layer MLPs, this default works fine in practice; for deeper ReLU architectures, however, it is good practice to initialize weights explicitly with `nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")` (or `nn.init.xavier_uniform_(layer.weight)` for Tanh/Sigmoid). See **[Appendix B](/en/appendix-b-mathematics/)** for details on expectation and variance of linear sums.
:::

:::slides-only{layout="section" minutes="0.5"}
# 3b. PyTorch & Live Lab
## From the `nn.Module` Blueprint to the 5-Line Training Loop
:::

### Your First Complete Neural Network in PyTorch

From this chapter onward, we use **PyTorch** (**Adam Paszke et al., NeurIPS 2019** [@paszke2019pytorch]) for all deep learning models. It has become the standard in both research and industry because every model reads like ordinary, line-by-line traceable Python code (*define-by-run* [@raschka2022pytorch; @zhang2023d2l]).

The following code block shows how cleanly a three-layer MLP with ReLU and Dropout is defined as a subclass of `nn.Module`:

```python
import torch
import torch.nn as nn

class ActivityMLP(nn.Module):
    def __init__(self, in_features: int = 1152, num_classes: int = 6, dropout: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),  # Hidden Layer 1
            nn.ReLU(),                    # Non-linear activation
            nn.Dropout(dropout),          # Random masking during training
            nn.Linear(256, 128),          # Hidden Layer 2
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),  # Output layer: 6 raw scores (logits)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)                # Forward pass from left to right
```

Instead of NumPy arrays, PyTorch operates on **`torch.Tensor` objects**, which can be accelerated via `.to(device)` using a three-tier device selection (`cuda` for NVIDIA GPUs → `mps` for Apple Silicon → `cpu` as fallback) without changing a single line of model logic, while automatically recording their entire computation graph for `loss.backward()` (*Autograd*).

:::slides-only{minutes="3.0" subtitle="Step 1 in PyTorch: Define the Network Architecture as a Class"}
### Defining a Complete MLP in PyTorch (`nn.Module`)

```python
import torch.nn as nn

class ActivityMLP(nn.Module):
    def __init__(self, in_features: int = 1152, num_classes: int = 6, dropout: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256), nn.ReLU(), nn.Dropout(dropout),  # Hidden Layer 1
            nn.Linear(256, 128),         nn.ReLU(), nn.Dropout(dropout),  # Hidden Layer 2
            nn.Linear(128, num_classes),  # Output layer: 6 raw scores (logits, NO Softmax!)
        )

    def forward(self, x):
        return self.net(x)
```

> PyTorch cleanly separates structure from execution: in `__init__` you declare the layers, and in `forward` only the path of data from input to output layer. PyTorch computes all derivatives for learning automatically [@paszke2019pytorch; @raschka2022pytorch].
<!-- notes -->
Point out how readable this is compared to older frameworks: at a glance you see the dimension chain 1152 -> 256 -> 128 -> 6, ReLU and Dropout between layers, and deliberately no Softmax layer at the end because `CrossEntropyLoss` handles it.
:::

Just as cleanly, the training loop in PyTorch always follows the same **5-line pattern per mini-batch**, paired with a separate validation block inside `with torch.no_grad():` (which turns off gradient tracking for faster, lower-memory evaluation):

```python
from torch.utils.data import TensorDataset, DataLoader

# 3-tier device selection: NVIDIA GPU (cuda) -> Apple Silicon (mps) -> CPU
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

train_loader = DataLoader(TensorDataset(X_tr_tensor, y_tr_tensor), batch_size=64, shuffle=True)
model = ActivityMLP(in_features=1152, num_classes=6, dropout=0.35).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)

for epoch in range(1, 41):
    model.train()   # Training mode: weights are updated in the loop (Dropout active)
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()                   # 1. Reset old gradients to 0!
        logits = model(X_batch)                 # 2. Forward pass
        loss = criterion(logits, y_batch)       # 3. Compute loss
        loss.backward()                         # 4. Backpropagation (chain rule)
        optimizer.step()                        # 5. Update weights

    model.eval()    # Evaluation mode: model frozen, no weight updates (Dropout off)
    with torch.no_grad():                       # No learning on validation data!
        val_loss = criterion(model(X_val_tensor.to(device)), y_val_tensor.to(device)).item()
```

Why is line 1 (`optimizer.zero_grad()`) indispensable in every batch? Because PyTorch **accumulates** new gradients onto existing ones by default (useful when splitting large batches into micro-batches on smaller GPUs). Without `zero_grad()`, old and new error slopes would mix together and corrupt the step size.

:::slides-only{minutes="3.0" subtitle="Step 2 in PyTorch: Instantiate and Train ActivityMLP"}
### PyTorch Cycle: `train()` vs. `eval()`

```python {10-14}
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
model = ActivityMLP(in_features=1152, num_classes=6, dropout=0.35).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)

for epoch in range(1, 41):
    model.train()           # Training mode: weights are updated (Dropout active)
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()               # 1. Clear old gradients!
        logits = model(X_batch)             # 2. Forward pass (calls ActivityMLP.forward)
        loss = criterion(logits, y_batch)   # 3. Compute loss
        loss.backward()                     # 4. Backpropagation (dL/dw)
        optimizer.step()                    # 5. Update weights
    model.eval()            # Eval mode: frozen, no updates (Dropout off)
    with torch.no_grad():
        val_loss = criterion(model(X_val_tensor.to(device)), y_val_tensor.to(device)).item()
```

> **These five lines stay the same for the rest of the course**, whether you train an MLP on sensor data today, an image network next week, or a Transformer in Lecture 10!
<!-- notes -->
Direct bridge to our 5-phase lifecycle from Lecture 06: at the top under `model.train()`, weights are open for updates; at the bottom under `model.eval()` and `with torch.no_grad()`, the network is strictly frozen for validation.
:::

### Interactive Experiment: Decision Boundaries and Training in the MLP Playground

Before switching to our high-dimensional smartphone dataset, test how all these components interact in two dimensions in the **interactive MLP Playground** below. Switch between **XOR**, **concentric circles**, and **two intertwined spirals**, and compare *1 Neuron (Logistic Regression)* against a multi-layer network. In particular, try the **NONE / Linear** setting: you will see live how even a wide network of 20 → 16 nodes collapses into a rigid straight line without a non-linear activation (and stays completely frozen at learning rate $\eta = 0.000$):

:::marimo{title="Interactive MLP & Backpropagation Playground" source="/notebooks/en/marimo/07_mlp_playground.py" description="Train a Multi-Layer Perceptron live in the browser on XOR, concentric circles, and spirals: adjust architecture, activation function (ReLU, Tanh, Sigmoid, Linear), learning rate (from 0.000), and Dropout, and watch the decision boundary alongside training and validation loss in real time."}
:::

:::slides-only{minutes="4.0" subtitle="Interactive Live Experiment"}
### Live Demo: Interactive MLP Playground
<iframe src="/marimo/en/07_mlp_playground/index.html?embed=slide" title="Interactive MLP and Backpropagation Playground for XOR, circles, and spirals with selectable architecture, activation function, learning rate, and Dropout" class="ml-demo-iframe"></iframe>

> **Try live in class:** 1. On *XOR*, select *1 Neuron* (~50% limit) → 2. Switch to *Deep MLP (12 → 8)* with *NONE / Linear* (still just 1 straight line!) → 3. Switch to **ReLU** (all 4 quadrants separate immediately) → 4. Switch to *Two Spirals* and click **▶ Train** live!
<!-- notes -->
These four clicks in 90 seconds make the theory of the past 40 minutes unforgettable: first everyone sees the single straight line fail, then the collapse without an activation function, and upon switching to ReLU the closed decision boundary forms around the points live before their eyes.
:::

---

## Case Study

*Level 2: End-to-End Practical Case Study with PyTorch on Real Raw Smartphone Signals*

:::slides-only{layout="section" minutes="0.5"}
# 4. Case Study
## Activity Recognition from Raw Smartphone Sensor Data (UCI HAR)
:::

### Starting Point: Recognizing Everyday Activities Directly from Raw Smartphone Sensors (UCI HAR)

Let us test on a real, interdisciplinary dataset what a **Multi-Layer Perceptron in PyTorch** achieves when we **forgo all manual feature engineering**. We use the well-known **UCI Human Activity Recognition Using Smartphones Dataset** by **Davide Anguita et al. (2013)** [@anguita2013har; @anguita2013hardataset] (CC BY 4.0 license):

- **Experimental setup:** 30 volunteers aged 19 to 48 wore a standard smartphone at their waist and performed six everyday activities: **Walking, Upstairs, Downstairs, Sitting, Standing**, and **Laying**.
- **Raw input data (1,152 measurements per time window):** The accelerometer and gyroscope sampled at 50 Hz across all three spatial axes ($x, y, z$). Each 2.56-second window spans 128 consecutive time steps across 9 sensor channels (body acceleration, total acceleration including Earth's gravity, and angular velocity in $x, y, z$), totaling **9 × 128 = 1,152 raw continuous sensor values** per row (10,299 time windows in total). Figure 9 shows representative traces of raw total acceleration (`total_acc_x`, `total_acc_y`, `total_acc_z`) for Walking, Sitting, and Laying.
- **Strict subject-based split (preventing Data Leakage, Lecture 06):** If you randomly shuffled all 10,299 windows with `train_test_split`, second 1 and second 3 of the same person would land in both training and test sets (**group data leakage**, **Lecture 06** [@kapoor2023leakage]). The network would merely recognize that individual's gait instead of learning general movement patterns. The dataset therefore splits strictly **by person**: 21 subjects (7,352 windows) are available for model development, while **9 completely unseen subjects (2,947 windows)** are held out until the very end for a single final evaluation. From the 21 development subjects, we likewise split off 4 subjects (1,494 windows) strictly as our **validation set**, and fit `StandardScaler` exclusively on the remaining 17 training subjects (5,858 windows).

:::slides-only{minutes="2.5" subtitle="Experimental Setup & Subject-Based Split"}
### Case Study: Activity Recognition with Smartphone Sensors
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1,152 Raw Sensor Values (UCI HAR [@anguita2013har])</strong>
<ul>
<li><strong>30 participants</strong> with a waist-mounted smartphone, <strong>6 activities:</strong> <em>Walking, Upstairs, Downstairs, Sitting, Standing, Laying</em>.</li>
<li><strong>Raw signals (50 Hz, 2.56 s):</strong> 9 axes (accelerometer &amp; gyroscope in <em>x, y, z</em>) × 128 time steps = <strong>1,152 raw readings per window</strong>.</li>
<li><strong>Challenge:</strong> Individual time points oscillate around 0; only non-linear combinations reveal motion &amp; posture!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Strict Subject Split (No Data Leakage, Lecture 06!)</strong>
<ul>
<li><strong>Training (17 subjects, 5,858 windows):</strong> Fit <code>StandardScaler</code> &amp; learn network weights.</li>
<li><strong>Validation (4 subjects, 1,494 windows):</strong> Select Dropout &amp; <strong>Early Stopping epoch</strong>.</li>
<li><strong>Test (9 unseen subjects, 2,947 windows):</strong> Single frozen final evaluation (<code>model.eval()</code>).</li>
</ul>
</div>
</div>
</div>

> To ensure the network learns genuine movement patterns rather than individual people, training (17 subjects), validation (4 subjects), and test (9 new subjects) come from completely separate participants.
<!-- notes -->
Briefly emphasize why this dataset is so instructive: if we mixed with a random split, apparent accuracy would jump above 97% right away because the model recognizes Subject 7's individual gait. Performing well on completely unseen people is the only reliable real-world test.
:::

:::slides-and-book{minutes="2.0" subtitle="A Look Inside the Raw Acceleration Readings (50 Hz)" title="What Do the 1,152 Raw Sensor Values Look Like for Walking, Sitting, and Laying?"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/07-har-rohsignale-streifen.png" alt="Three-panel time-series chart of raw total acceleration total_acc_x, total_acc_y, and total_acc_z from 0 to 2.54 seconds (50 Hz) from the UCI HAR dataset: 1. Walking shows strong rhythmic step oscillations around 1 g; 2. Sitting runs flat with Earth's gravity on the vertical x-axis (nearly identical to Standing on a waist belt); 3. Laying also runs flat, but with the gravity vector tilted 90 degrees onto the y- and z-axes" />
<span class="ml-caption"><strong>Figure 9:</strong> Own illustration of raw smartphone total acceleration (<code>total_acc_x/y/z</code>, 0–2.54 s) from <code>uci_har_smartphones.npz</code> (CC BY 4.0) [@anguita2013har]: during <strong>Walking</strong>, rhythmic oscillations supply the signal for the ReLU layers; during <strong>Laying</strong>, gravity unmistakably tilts by 90°, whereas <strong>Sitting</strong> and <strong>Standing</strong> exhibit nearly the same quiet vertical orientation on a waist belt.</span>
</div>

> **Physical preview before training:** During **Walking**, the sensor oscillates rhythmically up and down; during **Laying**, gravity tilts by 90°. **Sitting** and **Standing**, however, look nearly identical on a waist belt!
<!-- notes -->
These three strips make the entire case study intuitively clear in 60 seconds: on the left you see the oscillation problem for linear models (up and down average out to zero), on the right you see why Laying is recognized 100% accurately, and in the middle you already anticipate the main confusion between Sitting and Standing.
:::

### Observing Overfitting on Unseen Subjects and Stopping It with Dropout + Early Stopping

When we train our PyTorch model `ActivityMLP` (1,152 → 256 → 128 → 6, 328,838 parameters) for 40 epochs on the 17 training subjects once **without any regularization** (`dropout=0.0`, no weight decay) and once **with regularization** (`dropout=0.35`, AdamW with `weight_decay=0.02`, saving the best validation checkpoint), Figure 10 reproduces the textbook pattern from **Lecture 06**:

- **Without regularization (Figure 10, left):** The blue training loss plunges to **0.016** within a few epochs (~99.6% training accuracy). The network memorizes the individual gait quirks of the 17 training subjects down to the finest detail. On the 4 unseen validation subjects, the red loss hits its minimum (0.273) as early as epoch 2 and then climbs steadily past **0.42**, because the network generalizes person-specific quirks with ever-growing overconfidence.
- **With Dropout ($p = 0.35$) + AdamW + Early Stopping (Figure 10, right):** Randomly muting 35% of nodes in each batch keeps training loss deliberately higher, while the green **validation loss** drops much lower to **0.196** (epoch 4, marked by the amber dot) and stays far flatter overall. We restore this exact saved best state (`best_state_dict`) for our final test.

:::slides-and-book{minutes="3.0" subtitle="Regularization in Action" title="Learning Curves on Raw Smartphone Signals: Overfitting vs. Dropout + Early Stopping"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/07-har-lernkurven-dropout.png" alt="Two-panel loss trajectory over 40 epochs on the 1,152 raw smartphone signals: Left 1. Without Regularization (no Dropout, Adam): the blue training loss drops near zero (~0.016), while the red validation loss on the 4 unseen subjects climbs steeply above 0.40 up to 0.54 from epoch 2 onward (red-shaded overfitting zone: network memorizes the 17 training subjects); Right 2. With Dropout (p = 0.35) plus AdamW plus Early Stopping: the green validation loss reaches a much lower minimum of 0.196 at epoch 4 (amber dashed line: best model saved) and stays flatter" />
<span class="ml-caption"><strong>Figure 10:</strong> Real PyTorch loss curves on 1,152 raw smartphone signals: without regularization (left), the 328,838-parameter network memorizes the 17 training subjects; <strong>Dropout (<em>p</em> = 0.35)</strong>, <strong>Weight Decay (AdamW)</strong>, and <strong>Early Stopping</strong> (right) lower validation loss from 0.273 to <strong>0.196</strong> [@srivastava2014dropout; @loshchilov2019adamw].</span>
</div>

> **Notice epochs 1 to 4 on the right:** Because 35% of nodes are muted by Dropout during training, the green validation loss (`model.eval()`, all nodes active) initially sits *below* the blue training loss!
<!-- notes -->
Show on the left how deceptive looking only at training loss would be: after 40 epochs the unregularized network proudly reports nearly 0.000 training error, yet grows less reliable on unseen people with every passing epoch. On the right, Early Stopping captures the exact point of best generalization.
:::

### Model Comparison on 9 Completely Unseen Subjects & Physical Error Analysis

Let us now evaluate all classical models from **Lecture 05** alongside our frozen **PyTorch MLP** on the exact same 1,152 raw sensor values from the **9 unseen test subjects (2,947 time windows)** (Figure 11 and table). Alongside overall **Test Accuracy**, we report the **Macro-Averaged F1 Score (Macro-F1)**: we first compute the F1 score from **Lecture 06** (the balanced trade-off between Precision and Recall) separately for each of the six activities, and then average it equally across all six classes so that every activity carries the exact same weight:

| Model on 1,152&nbsp;Raw Sensor Readings (No Hand-Crafted Features) | Test Accuracy (9&nbsp;New Subjects) | Macro-F1 | Assessment of the Result |
|---|---:|---:|---|
| **1. Majority Baseline (`DummyClassifier`)** | 18.2% | 5.1% | Always guesses *Laying* (537&nbsp;/&nbsp;2,947&nbsp;cases) |
| **2. Logistic Regression (linear, Lecture&nbsp;05)** | **57.8%** | 54.8% | **Fails on raw oscillations** (mean of a wave around 0 stays 0!) |
| **3. Single Decision Tree (`max_depth=12`, Lecture&nbsp;05)** | 73.4% | 72.5% | Single time-step splits $x_t \le c$ do not capture motion energy |
| **4. Random Forest (200&nbsp;trees, Lecture&nbsp;05)** | 86.0% | 85.7% | Ensemble smooths noise, yet needs hundreds of single-point cuts |
| **5. Gradient Boosting (`HistGradientBoostingClassifier`, Lecture&nbsp;05)** | 90.5% | 90.3% | Strongest classical model via sequential error correction |
| **6. PyTorch MLP *without* Regularization (40&nbsp;epochs)** | 89.3% | 89.4% | Memorizes training subjects (overfitting) |
| **7. PyTorch MLP *with* Dropout (0.35) + AdamW + Early Stopping** | **90.9%** | **90.8%** | **Best model on raw signals:** learns its own internal signal features! |

Two results in this table deserve special attention:
1. **Why does Logistic Regression drop to 57.8% (even though it exceeds 94% on the 561 engineer-crafted frequency and energy features of the exact same dataset)?** Because walking swings the accelerometer alternately upward (+0.8 g) and downward (−0.8 g) (Figure 9, left), and the exact moment within the 2.56-second window when a step begins is random. A single weighted sum $w^\top x$ cannot compute motion intensity (such as squares $x_t^2$ or magnitudes $|x_t|$). The hidden **ReLU layers** of our MLP, by contrast, learn such rectification and energy features entirely on their own.
2. **Where does even our best PyTorch MLP still make mistakes (Figure 11, right)?** Inspecting the **6×6 confusion matrix** reveals a remarkably clear pattern: **Laying** is recognized with **100.0% accuracy (537 out of 537 windows)** because gravity passes horizontally through the phone (Figure 9, right). The three walking activities are also separated cleanly at roughly 90% to 99%. Out of all 269 misclassifications across the entire test set, **152 errors (82 + 70 = 56.5% of all errors) stem from a single confusion: Sitting ↔ Standing** (outlined in red). Why? Because participants wore the phone **at the waist**, and a waist belt hangs almost motionless and vertical in Earth's gravity field whether you are standing still or sitting upright (Figure 9, center).

:::slides-and-book{minutes="3.0" subtitle="Real-World Test on Unseen Subjects" title="Model Comparison on 1,152 Raw Signals & 6×6 Confusion Matrix"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/07-har-modellvergleich-konfusion.png" alt="Two-panel result chart on the 2,947 test windows from 9 unseen subjects: Left 1. Bar chart of test accuracy without hand-crafted features: Majority Baseline 18.2%, Logistic Regression 57.8% (red), Decision Tree 73.4%, Random Forest 86.0%, PyTorch MLP without Dropout 89.3%, Gradient Boosting 90.5%, and PyTorch MLP with Dropout, AdamW, and Early Stopping in the lead at 90.9%; Right 2. High-contrast dark 6x6 confusion matrix of the PyTorch MLP: Laying is recognized perfectly (537/537), Walking (462), Upstairs (422), and Downstairs (414) very reliably, while the red-dashed Sitting vs. Standing block accounts for 82 plus 70 = 152 confusions, over half of all errors" />
<span class="ml-caption"><strong>Figure 11:</strong> Final evaluation on 9 completely unseen subjects (2,947 time windows, 1,152 raw signals with no hand-crafted features): while linear Logistic Regression drops to 57.8%, the regularized <strong>PyTorch MLP reaches 90.9%</strong> (left); over half of all remaining errors come from the physically near-indistinguishable waist posture <strong>Sitting ↔ Standing</strong> (right) [@anguita2013har].</span>
</div>

> **Two central lessons:** **(1)** Deep ReLU layers learn missing signal features on their own (+33 percentage points over Logistic Regression); **(2)** where the sensor data itself lacks the information (*waist phone for Sitting vs. Standing*), any neural network hits a physical ceiling.
<!-- notes -->
Point to the red dashed square on the right: Laying has 537 hits and 0 errors! Yet between Sitting and Standing on a waist belt, the knee angle is missing, a wonderful example of how confusion matrices from Lecture 06 tell us when we do not need an even deeper network, but a sensor on the thigh or wrist.
:::

:::slides-only{minutes="2.5" subtitle="What Error Analysis Teaches Us"}
### What the Network Learns from Raw Signals and Where Its Limit Lies
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Why the MLP Wins (+33 Percentage Points vs. Log. Reg.)</strong>
<ul>
<li><strong>Raw oscillation around 0:</strong> A stride swings between +0.8 g and −0.8 g with random starting phase; a single linear sum cancels out (57.8%).</li>
<li><strong>Representation learning:</strong> Hidden ReLU layers form new intermediate features such as motion intensity &amp; axis coupling directly from the 1,152 raw readings (90.9%)!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Why Sitting ↔ Standing (56.5% of All Errors) Remains</strong>
<ul>
<li><strong>Laying (537 / 537 = 100%):</strong> Gravity vector tilts by 90°, unmistakably visible in the sensor.</li>
<li><strong>Sitting vs. Standing (82 + 70 errors):</strong> A smartphone <em>at the waist</em> hangs quietly and vertically in both postures.</li>
<li><strong>Engineering takeaway:</strong> No network, however deep, can replace missing sensor information!</li>
</ul>
</div>
</div>
</div>

> **Engineering conclusion:** Deep Learning saves you tedious hand-crafted feature engineering on raw signals, while **error analysis via a confusion matrix (Lecture 06)** reveals where the physical limit of your input data lies.
<!-- notes -->
Nice callback to Lecture 02 ("Garbage in, garbage out" / information content of data): if a product team spent three months training ever larger networks here instead of moving the sensor to the wrist or front thigh pocket, they would be pulling the wrong lever.
:::

*To code along and experiment independently, you can use the verified PyTorch notebooks at [`07_smartphone_activity_pytorch.ipynb`](/notebooks/en/exercises/07_smartphone_activity_pytorch.ipynb) (exercise notebook with fill-in blanks) and [`07_smartphone_activity_pytorch_solution.ipynb`](/notebooks/en/solutions/07_smartphone_activity_pytorch_solution.ipynb) (complete reference solution, ready to run locally and in Google Colab).*

---

## Summary

*Level 2: Practical Compass & Myth vs. Reality*

:::slides-only{layout="section" minutes="0.5"}
# 5. Summary & Outlook
## Practical Compass, Myths & Preview of Computer Vision
:::

### Practical Compass & Myth vs. Reality: When Is a Neural Network Worth It?

To weigh the tree ensembles from **[Lecture 05](/en/05-supervised-learning-classification/)** against a neural network on sound grounds in your own projects (such as your term project in **[Appendix D](/en/appendix-d-term-project/)**), we summarize the core decision rules alongside five persistent everyday myths:

| Question / Criterion | Tree Ensemble (Random Forest, XGBoost) | Neural Network / Deep Learning |
|---|---|---|
| **Typical data shape** | Structured, heterogeneous tables (categories, age, amounts, missing values) [@grinsztajn2022tabular] | Raw signals, sensors, audio, images (Lecture&nbsp;08), text/sequences (Lecture&nbsp;10) &amp; multimodal data |
| **Feature engineering** | Columns already carry domain meaning; hand-crafted features needed on raw signals | **Learns internal representations automatically** inside hidden layers |
| **Dataset size &amp; streaming** | Very strong from 200 to 500,000+&nbsp;table rows [@mcelfresh2023tabzilla] | Scales via **mini-batches** &amp; **embeddings** to millions of rows and live data streams |
| **Preprocessing &amp; tuning** | Hardly any scaling needed, few robust default parameters | **Scaling mandatory**, more sensitive to learning rate $\eta$, architecture &amp; Dropout |
| **Compute cost &amp; explainability** | Seconds on CPU; direct tree structure / Feature Importance | Higher training cost (benefits strongly from GPUs); requires XAI methods (**Lecture&nbsp;09**) |

:::slides-only{minutes="2.5" subtitle="Decision Aid for Practice"}
### Practical Compass: When Tree Ensemble (Lecture 05), When Neural Network (Lecture 07)?

| Criterion | Tree Ensemble (XGBoost, Random Forest) | Neural Network (PyTorch) |
|---|---|---|
| **Data structure** | Classical, heterogeneous tables [@grinsztajn2022tabular; @mcelfresh2023tabzilla] | Raw signals, audio, images (Lecture&nbsp;08), language (Lecture&nbsp;10), multimodal |
| **Features** | Individual columns already carry domain meaning | **Automatic representation learning** directly from coupled raw values |
| **Scaling &amp; streaming** | Fits in memory, extremely strong up to hundreds of thousands of rows | **Mini-batch training** on millions of rows + learnable embeddings |
| **Effort &amp; upkeep** | Hardly any scaling needed, fast on CPU | `StandardScaler`, learning rate $\eta$, Dropout &amp; Early Stopping mandatory |

> **Recommendation:** On classical tables, always start with a simple baseline and a tree ensemble; reach for neural networks as soon as raw signals, unstructured data, embeddings, or very large data streams are involved.
<!-- notes -->
This table links Part II and Part III into one coherent toolkit: a strong data scientist does not treat one model as a hammer for every nail, but matches the model to the structure of the data.
:::

It is equally helpful to separate five widespread **myths about neural networks** from technical reality:

1. **Myth 1:** *"Neural networks work like the human brain."* → **Reality:** Only the name stems from a historical analogy from 1943 [@mcculloch1943neuron]; technically, they consist of matrix multiplications, simple hinge functions (ReLU), and the chain rule of calculus (Backpropagation).
2. **Myth 2:** *"More layers always produce a better result."* → **Reality:** Without non-linear activation, 100 layers do nothing (everything collapses to a straight line), and on limited data an oversized network without regularization simply **overfits** faster.
3. **Myth 3:** *"Deep Learning beats classical ML on every dataset."* → **Reality:** On irregular tabular data, Gradient Boosting and Random Forests often stay ahead and train in a fraction of the time [@grinsztajn2022tabular; @mcelfresh2023tabzilla].
4. **Myth 4:** *"With Deep Learning, data preprocessing is unnecessary."* → **Reality:** Manual construction of frequency or edge features often drops away, yet **scaling (`StandardScaler`)**, **clean group/time splits against Data Leakage (Lecture 06)**, and **data quality (Lecture 02)** remain mandatory.
5. **Myth 5:** *"A training loss of 0.000 proves a perfect model."* → **Reality:** A training loss near zero paired with a rising validation loss is the textbook warning sign of **memorization** (Figure 10, left).

:::slides-only{minutes="2.5" subtitle="Five Common Misconceptions Debunked"}
### Myth vs. Reality in Deep Learning
- **Myth 1: "Works like a biological brain"** → **Reality:** Purely algebraic chains of $w^\top x + b$, ReLU, and the chain rule (Backpropagation) [@rumelhart1986backprop].
- **Myth 2: "More layers are automatically better"** → **Reality:** Without non-linearity, everything collapses to a line; oversized nets without Dropout immediately overfit.
- **Myth 3: "Beats classical ML everywhere"** → **Reality:** On heterogeneous tables, XGBoost &amp; Random Forest often remain superior and far faster [@grinsztajn2022tabular; @mcelfresh2023tabzilla].
- **Myth 4: "Preprocessing is no longer needed"** → **Reality:** Hand-crafted features often disappear, yet **scaling** and **clean group/time splits against Data Leakage (Lecture 06)** remain mandatory!
- **Myth 5: "Training loss 0.00 = perfect model"** → **Reality:** Only the minimum of **validation loss** (*Early Stopping*) plus evaluation on unseen test data counts.

> **Takeaway:** Good hidden layers compress thousands of potentially noisy raw values into a few robust patterns; an unregularized network memorizes coincidences and fails on new people.
<!-- notes -->
Each of these five points distills a core section of today's lecture into a single memorable contrast.
:::

---

## Outlook

*Beyond lecture level: how networks with hundreds of layers became trainable*

With ReLU, Dropout, AdamW, and PyTorch, you now master the foundation of modern neural networks. Three further building blocks from the mid-2010s onward made it possible to scale networks from a handful of layers to **hundreds of layers** and **billions of parameters**:

1. **Normalization layers (Batch Normalization & Layer Normalization):** Even when we cleanly normalize the input data $X$ up front with `StandardScaler`, the distributions of intermediate activations *inside the network* keep shifting after every weight update. **Sergey Ioffe and Christian Szegedy (2015)** therefore introduced **Batch Normalization (`nn.BatchNorm1d`)** [@ioffe2015batchnorm], which re-centers intermediate activations inside the network per mini-batch to mean 0 and variance 1 (with two learnable parameters for scaling and shifting). This stabilizes training substantially and allows larger learning rates; in language models (**[Lecture 10](/en/10-sequences-transformers-llms/)**), the closely related **Layer Normalization (`nn.LayerNorm`, Ba, Kiros & Hinton 2016)** [@ba2016layernorm] fills this role.
2. **Skip / Residual Connections:** Stacking 50 or 100 layers makes it difficult even with ReLU to carry signals and gradients cleanly across the entire network. As a direct consequence, when that error signal weakens on the way back, early layers receive barely any useful weight updates, so a conventional network beyond a certain depth actually learns **worse** than a shallower one despite having more layers. **Rupesh Kumar Srivastava, Klaus Greff, and Jürgen Schmidhuber** broke through this barrier in **May 2015** with **Highway Networks** [@srivastava2015highway; @schmidhuber2022history]: via learned pass-through gates (inspired by LSTM memory cells), information could flow unimpeded across **more than 100 layers** for the first time. A few months later (**December 2015 / CVPR 2016**), **Kaiming He et al.** simplified this principle into open, ungated additive bridges $y = F(x) + x$ (**Residual Networks / ResNet** [@he2016resnet]): each layer then only has to learn the small *change (the residual)* $F(x)$ added to the passed-through input $x$, a core principle embedded today in nearly every deep model and every Transformer.
3. **Hardware acceleration on GPUs and preview of Lecture 08:** Why do graphics cards (GPUs, **[Lecture 01](/en/01-introduction-and-overview/)**) speed up neural networks by orders of magnitude? Because `nn.Linear(1152, 256)` on a mini-batch of 64 examples is nothing more than **a single dense matrix multiplication** $(64 \times 1{,}152) \cdot (1{,}152 \times 256)$, whose thousands of dot products a GPU executes simultaneously across thousands of cores. For specialized data with fixed spatial neighborhoods such as high-resolution photographs, however, a fully connected MLP would still be wasteful and blind to shifts in position. That is precisely why you will learn specialized image architectures in **[Lecture 08 (Computer Vision & Transfer Learning)](/en/08-computer-vision-cnn/)**.

:::slides-only{minutes="2.5" subtitle="Beyond Lecture Level & Preview"}
### Outlook: What Made Ultra-Deep Networks Possible & Preview of Lecture 08
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Three Keys to Hundreds of Layers</strong>
<ul>
<li><strong>1. In-network normalization:</strong> <em>BatchNorm</em> (Ioffe &amp; Szegedy 2015 [@ioffe2015batchnorm]) &amp; <em>LayerNorm</em> (Ba et al. 2016 [@ba2016layernorm]) keep intermediate values stable around 0.</li>
<li><strong>2. Skip / Residual Connections:</strong> <em>Highway Networks</em> (Srivastava, Greff &amp; Schmidhuber, May 2015 [@srivastava2015highway]) &amp; <em>ResNet</em> (<em>y = F(x) + x</em>, He et al. 2016 [@he2016resnet]) route gradients directly across 100+ layers.</li>
<li><strong>3. GPU parallelism (Lecture 01):</strong> An entire mini-batch layer is <em>one</em> highly parallel matrix multiplication.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Preview of Lecture 08 (Computer Vision)</strong>
<ul>
<li><strong>Achieved today:</strong> You understand neurons, ReLU, Softmax, Backpropagation, Dropout, AdamW, and the PyTorch training loop.</li>
<li><strong>Open limit on photos:</strong> A smartphone photo has millions of pixels with fixed spatial neighborhoods.</li>
<li><strong>Next week:</strong> How machines efficiently "see" images and how we reuse pretrained models via <strong>Transfer Learning</strong>!</li>
</ul>
</div>
</div>
</div>

> **Conclusion for Lecture 07:** A neural network learns complex relationships through the interplay of weighted sums, non-linear activation functions, Backpropagation, and targeted regularization against overfitting.
<!-- notes -->
Close on a calm arc: every PyTorch tool students learned today (`nn.Module`, `DataLoader`, `CrossEntropyLoss`, `AdamW`, `loss.backward()`, `Dropout`, Early Stopping) carries over one-to-one into next week.
:::

---

## Self-Test and Exercises

*Levels 1 to 3: Comprehension, Application & Deep-Dive Challenge*

#### Level 1: Comprehension Questions (answerable without code)

1. Someone on your project team builds a very deep network out of five consecutive `nn.Linear` layers (100 → 64 → 64 → 32 → 16 → 1), but forgets every `nn.ReLU()` call in between. What kind of decision boundary can this network learn at most, and why?
2. Compute the exact number of learnable parameters (weights plus biases) of an MLP with 20 input features, one hidden ReLU layer of 50 nodes, and an output layer for 4 target classes. Which loss function do you pick in PyTorch, and why is there no `nn.Softmax()` before it in the model?
3. Explain why, when using `nn.Dropout(p=0.35)`, you must call `model.eval()` before validation, and why validation loss in the first few epochs can even end up lower than training loss.

#### Level 2: Application and Interpretation Tasks

4. A training dataset contains 12,800 examples. You train with `batch_size=64` for 30 epochs. How many forward/backward weight updates (`optimizer.step()`) does PyTorch execute in total? What happens if you forget `optimizer.zero_grad()` inside the loop?
5. Open the interactive **MLP Playground** (or [`notebooks/en/marimo/07_mlp_playground.py`](/notebooks/en/marimo/07_mlp_playground.py)), select **"3. Two Intertwined Spirals"** and *Deep MLP (12 → 8)*. Compare **Sigmoid** and **ReLU** over 200 epochs at learning rate 0.020. Why does the Sigmoid network struggle much more to learn the inner spiral arms?

#### Level 3: Deep-Dive Challenge (PyTorch Experiment in the Smartphone Notebook)

6. Open [`07_smartphone_activity_pytorch.ipynb`](/notebooks/en/exercises/07_smartphone_activity_pytorch.ipynb): our two-hidden-layer `ActivityMLP` (1,152 → 256 → 128 → 6, `dropout=0.35`) reached **90.9% Test Accuracy** on the 9 new subjects. Test two targeted extensions from the Outlook: (a) insert an **`nn.BatchNorm1d`** layer after each `nn.Linear` layer (before `nn.ReLU()`), and (b) replace `nn.ReLU()` with **`nn.GELU()`**. How do best validation loss, training stability, and the number of confusions between *Sitting* and *Standing* change?

:::vertiefung{title="Solution Hints for the Self-Test (all 6 exercises)"}
- **On 1:** The network can learn **only a single linear hyperplane (straight line)**, exactly like a single neuron. Because $W_5(W_4(\dots(W_1 x + b_1)\dots)) = W_{\text{total}} x + b_{\text{total}}$, any chain of purely linear maps without a non-linear activation collapses into a single linear layer.
- **On 2:** Layer 1 (20 → 50): $20 \times 50 + 50 = \mathbf{1{,}050}$ parameters; output layer (50 → 4): $50 \times 4 + 4 = \mathbf{204}$ parameters; total **1,254 parameters** (ReLU itself has 0 learnable parameters). In PyTorch, you choose **`nn.CrossEntropyLoss()`**; since this function computes `LogSoftmax` internally in a numerically stable way, placing `nn.Softmax()` in front of it would apply normalization twice and distort the gradients.
- **On 3:** In training mode (`model.train()`), Dropout randomly turns off 35% of nodes on every pass. If Dropout stayed active during testing, predictions would be stochastic and less accurate; `model.eval()` re-enables 100% of nodes. For that exact reason, the full network during validation is often already more accurate in early epochs than the artificially throttled network during training.
- **On 4:** Each epoch has $12{,}800 / 64 = \mathbf{200}$ mini-batches (so 200 weight updates); across 30 epochs, PyTorch performs $200 \times 30 = \mathbf{6{,}000}$ weight updates in total. Without `optimizer.zero_grad()`, PyTorch adds the new gradients onto those from all previous batches, causing updates to overshoot uncontrollably.
- **On 5:** Sigmoid has a maximum derivative of 0.25 (and nearly 0 in the tails). Across two hidden layers, only a heavily attenuated error signal reaches the first layer (*Vanishing Gradients*), whereas ReLU passes the full slope of 1 through all active nodes ($z > 0$) and separates the tight spiral turns much faster.
- **On 6:** With `nn.BatchNorm1d` and `nn.GELU()`, validation loss progresses even more smoothly and Test Accuracy on the 9 unseen subjects typically rises by another 0.5 to 1.2 percentage points; the underlying physical confusion *Sitting ↔ Standing*, however, remains the main source of error because a waist-mounted phone does not capture knee angle (full code in [`07_smartphone_activity_pytorch_solution.ipynb`](/notebooks/en/solutions/07_smartphone_activity_pytorch_solution.ipynb)).
:::

---

## References and Further Reading

*Levels 2/3: Primary Sources, Open-Access Textbooks & Interactive Resources*

### References

<!-- bibliography -->

### Annotated Reading Recommendations & Further Links

#### Annotated Reading Recommendations

- **S. J. D. Prince (2023), *Understanding Deep Learning* (MIT Press) [@prince2023udl]:** Exceptionally well-illustrated modern textbook officially provided by the author as a **free PDF alongside interactive Python notebooks**, spanning cleanly from shallow networks and backpropagation to Transformers.
- **A. Zhang, Z. C. Lipton, M. Li & A. J. Smola (2023), *Dive into Deep Learning* (Cambridge University Press) [@zhang2023d2l] & S. Raschka, Y. Liu, V. Mirjalili (2022), *Machine Learning with PyTorch and Scikit-Learn* [@raschka2022pytorch]:** Two first-rate practical books for clean PyTorch code (*Dive into Deep Learning* is completely free with executable notebooks at [d2l.ai](https://d2l.ai/)).
- **I. Goodfellow, Y. Bengio & A. Courville (2016), *Deep Learning* (MIT Press) [@goodfellow2016deeplearning]:** The classic mathematical reference on feedforward networks, optimization, and regularization (freely readable in the browser at [deeplearningbook.org](https://www.deeplearningbook.org/)).
- **J. Schmidhuber (2015), *Deep Learning in Neural Networks: An Overview* (*Neural Networks*, Vol. 61; arXiv:1404.7828) [@schmidhuber2015deeplearning]:** Comprehensive survey (over 880 references) that systematically summarizes Deep Learning, its applications, and its historical development.
- **D. E. Rumelhart, G. E. Hinton & R. J. Williams (1986), *Learning representations by back-propagating errors* [@rumelhart1986backprop] & J. Schmidhuber (2022), *Annotated History of Modern AI and Deep Learning* [@schmidhuber2022history]:** The historic four-page *Nature* article on representation learning paired with Schmidhuber's source-critical chronology of original discoveries (Ivakhnenko 1965, Fukushima 1969, Linnainmaa 1970, Werbos 1974, Hanson 1990, Highway Networks 2015).

#### Further Verified Links

- **TensorFlow Playground (Daniel Smilkov & Shan Carter): visual browser sandbox for layers, nodes, and activation functions:** [https://playground.tensorflow.org/](https://playground.tensorflow.org/)
- **3Blue1Brown (Grant Sanderson): *But what is a neural network?* & *What is backpropagation really doing?* (visual video introduction):** [https://www.3blue1brown.com/topics/neural-networks](https://www.3blue1brown.com/topics/neural-networks)
- **Simon J. D. Prince: *Understanding Deep Learning* (free book PDF & interactive Colab notebooks):** [https://udlbook.github.io/udlbook/](https://udlbook.github.io/udlbook/)
- **Official PyTorch Beginner Tutorials (*Learn the Basics*):** [https://pytorch.org/tutorials/beginner/basics/intro.html](https://pytorch.org/tutorials/beginner/basics/intro.html)
- **Original Case Study dataset (*UCI Human Activity Recognition Using Smartphones*, Anguita et al. 2013, CC BY 4.0):** [https://doi.org/10.24432/C54S4K](https://doi.org/10.24432/C54S4K)
