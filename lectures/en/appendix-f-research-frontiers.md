---
id: "F"
order: 20
act: 5
title: "Research Frontiers"
subtitle: "Five Deep Research and Engineering Directions Beyond the 13-Week Core Curriculum"
leitfrage: "Which fundamental scientific bottlenecks of today's AI systems remain unsolved, why are these five directions strategically important, and where do they still fall short?"
duration: "Deep Dive (~20–25 min)"
hasSlides: false
status: "ready"
---

## Overview and Relevance

The thirteen lectures of this course establish a durable foundation: from Exploratory Data Analysis and Gradient Boosting through CNNs, XAI, and Transformers to agents and Reinforcement Learning. At the same time, active AI research is moving fast. To separate short-lived product hype from genuine scientific breakthroughs, it helps to examine the **structural bottlenecks** that still constrain even the strongest systems available today.

For this appendix, we deliberately selected **five deep research frontiers**, because each one directly attacks a specific limitation from our 13 course weeks. For every topic, we answer four questions: **Why did we select it? How does the core idea work (with a diagram)? What concrete value does it deliver? And what remains the biggest obstacle today?**

| Research Frontier | Which Concrete Course Bottleneck Does It Address? | Course Bridge |
|---|---|---|
| **1. Recursive / Looped Transformers & Latent Test-Time Compute** | Fixed computation depth per token; costly, rigid text chains of thought | [Lecture 10](/en/10-sequences-transformers-llms/) & [Lecture 13](/en/13-reinforcement-learning/) |
| **2. Causal Machine Learning** | Correlation and SHAP cannot answer intervention questions (*What happens if we act?*) | [Lecture 02](/en/02-data-science-fundamentals/) & [Lecture 09](/en/09-explainable-ai-fairness/) |
| **3. World Models & Physical / Embodied AI** | Pure language models lack physics and a body; pixel prediction wastes capacity | [Lecture 08](/en/08-computer-vision-cnn/), [Lecture 11](/en/11-generative-ai-in-practice/) & [Lecture 13](/en/13-reinforcement-learning/) |
| **4. Mechanistic Interpretability & Scalable Oversight** | Post-hoc XAI stays on the surface; how do we oversee systems that surpass us on subtasks? | [Lecture 09](/en/09-explainable-ai-fairness/) & [Lecture 13](/en/13-reinforcement-learning/) |
| **5. On-Device & Post-Transformer Efficiency** | Quadratic attention $\mathcal{O}(n^2)$, KV-cache memory, and data-center energy demand | [Lecture 10](/en/10-sequences-transformers-llms/) & [Appendix E2](/en/appendix-e2-productionalizing-agents/) |

---

## 1. Recursive / Looped Transformers & Latent Test-Time Compute

### Why Did We Choose This Topic?
In [Lecture 10](/en/10-sequences-transformers-llms/), you saw that a standard decoder-only Transformer has a rigid architecture: every single token passes through the exact same number of layers $L$ (for example, 28 blocks in `Qwen3-0.6B`), regardless of whether the model is predicting a trivial filler word (*"and"*) or working through a nested logical deduction. In [Lecture 13](/en/13-reinforcement-learning/), reasoning models (*DeepSeek-R1* [@guo2025deepseekr1]) broke this rigidity for the first time by investing extra compute at inference time (*Test-Time Compute*) to emit long, explicit **Chain-of-Thought** text traces. That immediately raises a fundamental question: *Must a neural network squeeze every intermediate step through the narrow bottleneck of discrete text tokens, or can it "think" flexibly inside continuous vector space?*

### Core Idea and Architectural Comparison
Rather than stacking ever more unique layers for deeper reasoning (parameter explosion) or generating thousands of text tokens, **Recursive / Looped Transformers** decouple **parameter count** from **computational depth** (Figure 1):

- **Universal Transformers & Looped Transformers:** As early as 2019, Dehghani et al. [@dehghani2019universal] already proposed applying the same Transformer block with shared weights adaptively multiple times in sequence (*weight sharing across depth*). Giannou et al. [@giannou2023looped] proved formally that a looped Transformer can act like a programmable computer running iterative algorithms.
- **Latent reasoning (e.g., *Huginn*):** Geiping et al. [@geiping2025huginn] scaled this principle to large language models with **recurrent depth**. A compact core block processes the input across $r = 2$, $r = 8$, or $r = 32$ internal loops in continuous vector space depending on task difficulty, before emitting a single output token at the end.

![Comparison of Standard Transformer vs. Chain-of-Thought vs. Recursive/Looped Transformer](/figures/en/anhang-f-01-recursive-depth.png)

*Figure 1: Three ways to scale computation: (A) fixed depth for every token, (B) explicit text chains of thought with a discrete token bottleneck, and (C) looping the same core block repeatedly in continuous vector space. Own illustration adapted from Dehghani et al. [@dehghani2019universal], Giannou et al. [@giannou2023looped], and Geiping et al. [@geiping2025huginn].*

### Concrete Value
- **More intelligence per parameter:** A compact model (suitable for local hardware) can dynamically invest extra compute loops on tough math, planning, or coding problems without keeping gigantic weight files in memory.
- **Parallelism in vector space:** Whereas a text token always commits to a single path, a high-dimensional latent state can represent and progressively refine multiple hypotheses in parallel.

### Current Obstacles & Open Questions
- **Loss of inspectability:** With explicit Chain-of-Thought, a human (or a guardrail) can read along with the intermediate reasoning; with purely latent reasoning in vector space, that visible trace disappears completely.
- **Harder training & halting criteria:** How does the model reliably decide whether $r = 4$ loops are enough or $r = 32$ are needed (*Adaptive Computation Time*)? Moreover, training and gradient flow through very deep loops are numerically more demanding than in shallow networks.

---

## 2. Causal Machine Learning: From Prediction to Intervention

### Why Did We Choose This Topic?
One sobering warning ran through the entire course: in [Lecture 02](/en/02-data-science-fundamentals/), confounders created spurious correlations in *ice cream vs. drowning* and *Simpson's Paradox*; in [Lecture 09](/en/09-explainable-ai-fairness/), we saw that even **SHAP** explains only the predictive model, never the true causal mechanism. In medicine, business, psychology, and public policy, however, the highest-stakes decisions are almost always **intervention questions**: *Does a 10% discount actually reduce churn, or is it mostly claimed by customers who would have stayed anyway? Does a new therapy improve survival odds, or were healthier patients assigned to it?* Classical Supervised ML optimizes $P(Y \mid X)$ and systematically gives the wrong answer to these questions.

### Core Idea: Pearl's Ladder of Causation & Double/Debiased ML
Modern causal inference combines graphical domain models with the flexibility of ML algorithms (Figure 2):

1. **Pearl's *Ladder of Causation* & DAGs [@pearl2009causality]:** Judea Pearl strictly separates three rungs: (1) **Association** ($P(Y \mid X)$, observing = classical ML), (2) **Intervention** ($P(Y \mid do(T = t))$, actively intervening), and (3) **Counterfactuals** (*What would have happened to this exact patient had she received drug A instead of B?*). Using directed acyclic graphs (**DAGs**), domain experts explicitly specify which variables are **confounders** (must be controlled for) and which are **colliders** (common effects of treatment and outcome: mistakenly conditioning on them *creates* a spurious correlation!).
2. **Double / Debiased Machine Learning (DML) [@chernozhukov2018dml]:** Where randomized experiments (A/B tests, double-blind clinical trials) are impossible, too costly, or unethical, **DML** cleanly splits the problem into two cross-fitted steps: one flexible ML model (such as a Random Forest or Gradient Boosting) partials out high-dimensional confounders $Z$ from treatment $T$ ($\tilde{T} = T - \hat{T}(Z)$), while a second ML model partials out $Z$ from outcome $Y$ ($\tilde{Y} = Y - \hat{Y}(Z)$). Regressing those two cleaned residuals against each other then yields the unbiased causal treatment effect $\hat{\theta}$.

![Causal Graph (DAG) and Double/Debiased Machine Learning (DML)](/figures/en/anhang-f-02-causal-ml-dag.png)

*Figure 2: Left: a causal graph (DAG) showing how a confounder $Z$ biases the relationship between treatment $T$ and outcome $Y$, while a collider $C$ must never be conditioned on. Right: Double/Debiased Machine Learning (DML) uses two cross-fitted ML models to partial out $Z$ from both sides and cleanly estimate the causal effect $\hat{\theta}$. Own illustration adapted from Pearl [@pearl2009causality] and Chernozhukov et al. [@chernozhukov2018dml].*

### Concrete Value
- **Uplift & treatment targeting:** Instead of spending budgets on customers who would buy anyway (*Sure Things*), Causal ML identifies the subgroups where an intervention genuinely creates incremental positive impact (*Heterogeneous Treatment Effects*).
- **Robust models under distribution shift:** Causal mechanisms remain stable when environments change, whereas pure correlation shortcuts (*Clever Hans*, [Lecture 09](/en/09-explainable-ai-fairness/)) collapse at the first environment shift.

### Current Obstacles & Open Questions
- **Unobserved confounders:** No algorithm can guarantee from observational data alone that no crucial, unmeasured confounder is missing. Domain knowledge and explicit causal assumptions (DAGs, instrumental variables, natural experiments) remain indispensable.
- **Difficult evaluation:** Unlike classical ML, no directly observable counterpart exists for an individual unit (*Fundamental Problem of Causal Inference*: the same patient cannot simultaneously be treated and untreated at the same point in time), making validation substantially harder.

---

## 3. World Models & Physical / Embodied AI

### Why Did We Choose This Topic?
The language models in [Lectures 10](/en/10-sequences-transformers-llms/) and [11](/en/11-generative-ai-in-practice/) produce remarkably fluent text, yet have no genuine physical understanding of gravity, friction, occlusion, or the consequences of their own actions in three-dimensional space. At the same time, [Lecture 13](/en/13-reinforcement-learning/) showed how data-hungry classical model-free Reinforcement Learning is (PPO on *Sonic 2*: ~10 million steps). If AI is to step off the screen and reliably control assistive robots, industrial manipulators, or safe autonomous vehicles (**Physical / Embodied AI**), it needs internal **World Models** that predict how the physical world evolves in response to an action.

### Core Idea & Historical Lineage: From Schmidhuber's World Models & PMAX (1990–1993) to JEPA and VLA
A careful historical view pays off here, because today's architectures build on more than thirty years of foundational research (Figure 3):

1. **Neural World Models (Schmidhuber → Ha & Schmidhuber):** The core idea that a learning agent builds an internal, differentiable predictive model of its environment and plans action sequences inside it ahead of time goes back to **Jürgen Schmidhuber** (*Making the World Differentiable* [@schmidhuber1990worldmodels]). **Ha & Schmidhuber** (*World Models* [@ha2018worldmodels]) later combined a Variational Autoencoder (VAE) with a recurrent dynamics model so an agent could train a full driving policy inside the compressed "dream space" of its world model (similar to the planning approach in *MuZero* [@schrittwieser2020muzero]).
2. **Predicting in abstract representation space instead of raw pixels (Schmidhuber & Prelinger PMAX → LeCun's JEPA / V-JEPA 2):** Generative video models spend much of their capacity on unpredictable details such as individual leaves rustling in the wind or camera noise. The alternative is to predict **abstract internal representations** rather than **future raw pixels**:
   - This non-generative principle was already formulated by **Jürgen Schmidhuber and Daniel Prelinger** in ***Discovering Predictable Classifications* (PMAX)** [@schmidhuber1993pmax] (complementary to Schmidhuber's *Predictability Minimization* [@schmidhuber1992predictability]): two neural encoders process different input patches without external labels and learn abstract internal codes that reliably predict each other, while explicit anti-collapse constraints prevent both encoders from trivially outputting the same constant.
   - **Yann LeCun** (*A Path Towards Autonomous Machine Intelligence* [@lecun2022jepa]) revived this exact principle of non-generative latent prediction under the name **JEPA** (*Joint-Embedding Predictive Architecture*) and positioned it as a counter-paradigm to pure next-token and pixel prediction. With **V-JEPA** (Bardes et al. [@bardes2024vjepa]) and **V-JEPA 2** (Assran et al. [@assran2025vjepa2]), the approach was scaled to over one million hours of video plus robot trajectories, enabling the model to predict the physical consequences of grasping and pushing actions and plan ahead directly in abstract *latent space* via a planner (*Model Predictive Control*, MPC).
3. **Vision-Language-Action (VLA) models for dexterous robotics:** In parallel, **VLA models** such as **$\pi_0$** (Black et al. [@black2024pi0]) pair a pre-trained *Vision-Language Model* (VLM backbone for semantic world knowledge and natural-language instructions) with a **Flow Matching action head** (mathematically closely related to image diffusion in [Lecture 11](/en/11-generative-ai-in-practice/) [@lipman2023flow]). This enables them to generate high-frequency, smooth motor trajectories for real household and industrial tasks (folding laundry, clearing tables, assembling boxes) across diverse robot embodiments.

![World Models: Pixel Reconstruction vs. Latent Prediction (PMAX to JEPA / V-JEPA 2 with MPC planner) and parallel VLA path](/figures/en/anhang-f-03-world-models-jepa.png)

*Figure 3: Top: generative pixel prediction wastes capacity on irrelevant details. Middle: non-generative prediction in abstract representation space (historically rooted in Schmidhuber & Prelinger's PMAX, scaled in modern form as JEPA / V-JEPA 2) forecasts action-conditioned target states directly in latent space for an MPC (Model Predictive Control) planner. Bottom: as a parallel path, VLA models ($\pi_0$) couple a VLM (Vision-Language Model) backbone via Flow Matching directly to smooth robot trajectories. Own illustration adapted from Schmidhuber & Prelinger [@schmidhuber1993pmax], LeCun [@lecun2022jepa], Assran et al. [@assran2025vjepa2], and Black et al. [@black2024pi0].*

### Concrete Value
- **Dramatically higher sample efficiency:** An agent that simulates outcomes inside an internal world model does not have to collide or drop objects thousands of times in the physical world.
- **Generalization to new tasks and environments:** A robot equipped with pre-trained semantic and physical world understanding should pick up new manipulation skills from a handful of demonstrations rather than being hand-programmed for every single bolt.

### Current Obstacles & Open Questions
- **Data scarcity in the physical world:** The internet offers trillions of text tokens and millions of videos, but only tiny amounts of real, diverse robotic force, tactile, and grasping data.
- **Sim-to-real gap & safety:** Deformable objects (cloth, liquids, cables), unexpected friction, and safe operation right next to humans (liability, emergency stop, guaranteed force limits) remain deeply challenging.

---

## 4. Mechanistic Interpretability & Scalable Oversight

### Why Did We Choose This Topic?
In [Lecture 09](/en/09-explainable-ai-fairness/), you encountered post-hoc XAI tools like **SHAP** and **Grad-CAM**, which show *which input* influenced a model, but not *what internal computational mechanism* ran inside it. Meanwhile, [Lecture 12](/en/12-agentic-ai/) (autonomous agents) and [Lecture 13](/en/13-reinforcement-learning/) (RLHF / RLVR) make clear that as model outputs grow longer and more complex (such as thousand-line security audits or novel mathematical proofs), humans find it increasingly hard to verify reliably whether the system is acting safely and honestly. This defines the two most important safety frontiers of the coming years: **looking inside networks** (*Mechanistic Interpretability*) and **scaling supervision** (*Scalable Oversight*).

### Core Idea: From Polysemantic Neurons to Circuits & Weak-to-Strong
Both research agendas complement each other directly (Figure 4):

1. **Mechanistic Interpretability (Sparse Autoencoders & Attribution Graphs):** A single neuron in an LLM typically fires for dozens of completely unrelated concepts at once (*polysemanticity*), because a network stores more concepts in superposition than it has neurons. **Sparse Autoencoders (SAEs)** (*Scaling Monosemanticity*, Templeton et al. [@templeton2024monosemanticity]) decompose these superimposed activations into millions of far cleaner individual *features*. In *On the Biology of a Large Language Model* (Lindsey et al. [@lindsey2025biology]), researchers went a step further using **Attribution Graphs** and *Cross-Layer Transcoders* to trace concrete internal computation paths (**circuits**) through a production frontier language model. They directly demonstrated how the model chains multi-hop facts internally (*"Dallas" → "Texas" → "Austin"*), plans rhyming words in advance, or triggers hallucinations via misfiring familiarity circuits.
2. **Scalable Oversight & *Weak-to-Strong Generalization*:** Classical RLHF assumes human evaluators fully understand the model's domain output. What happens, though, when a model one day produces more complex code or subtler strategies than a human reviewer can audit in a short time? **Burns et al.** [@burns2023weaktostrong] studied this question empirically via an analogy: a weak model (e.g., GPT-2 class) provides noisy training labels for a much stronger pre-trained model (e.g., GPT-4 class). Result: the strong model does not blindly copy every mistake of the weak teacher, but significantly outperforms it (**Weak-to-Strong Generalization**). Yet without additional techniques (such as an *Auxiliary Confidence Loss*, debate protocols, or formal verifiers), it still fails to close the full remaining gap to the true performance ceiling.

![Mechanistic Interpretability (SAE / Attribution Graphs) and Weak-to-Strong Generalization](/figures/en/anhang-f-04-mech-interp-oversight.png)

*Figure 4: Left: Mechanistic Interpretability decomposes polysemantic neurons via Sparse Autoencoders / Transcoders into traceable internal circuits. Right: schematic illustration of the Weak-to-Strong oversight gap (strong model trained only on labels from a weak supervisor). Own illustration adapted from Templeton et al. [@templeton2024monosemanticity], Lindsey et al. [@lindsey2025biology], and Burns et al. [@burns2023weaktostrong].*

### Concrete Value
- **True failure and safety diagnostics:** Instead of testing hallucinations, jailbreaks, or covert deception only symptomatically at the surface, researchers can inspect and causally test the underlying internal mechanisms directly.
- **Future-proof AI governance:** *Scalable Oversight* provides concrete tools (AI-assisted reviewers, debates, verifier chains) so human oversight stays effective as agent tasks grow ever more complex.

### Current Obstacles & Open Questions
- **Reconstruction and completeness gap:** Today's Attribution Graphs often capture only part of a model's full computation; whether they can exhaustively expose targeted, very rare failure modes (*worst-case risks*) remains open.
- **No substitute for hard external verifiers:** Wherever formal verifiers exist (unit tests, type checkers, proof assistants, cf. RLVR in [Lecture 13](/en/13-reinforcement-learning/)), they remain the most reliable safeguard; for open-ended, ethically complex value judgments, however, no universal verification procedure exists yet.

---

## 5. On-Device & Post-Transformer Efficiency

### Why Did We Choose This Topic?
In [Lectures 01](/en/01-introduction-and-overview/) and [10](/en/10-sequences-transformers-llms/), you saw the flip side of scaling: modern frontier models consume vast amounts of electricity, cooling water, and data-center GPUs, and standard Self-Attention scales unfavorably in both compute and memory on long contexts ($\mathcal{O}(n^2)$ compute and a linearly growing KV cache). At the same time, demand is growing across Europe and worldwide for **data sovereignty, offline capability, low latency, and sustainable cost** (cf. the deployment trade-off in [Appendix E2](/en/appendix-e2-productionalizing-agents/)). That makes the push for efficiency one of the most economically consequential research lines of the coming years.

### Core Idea: Sub-Quadratic Architectures & Native 1.58-Bit Weights
Two complementary breakthroughs attack both the compute and memory bottlenecks simultaneously (Figure 5):

1. **Sub-quadratic sequence models and hybrids ($\mathcal{O}(n)$ instead of $\mathcal{O}(n^2)$):** Modern State Space Models such as **Mamba** (Gu & Dao [@gu2024mamba]) and redesigned recurrent networks such as **xLSTM** (Beck et al. [@beck2024xlstm]) compress the past into a continuously updated fixed-size state. Processing long sequences (books, genomic sequences, long audio/video streams) therefore scales linearly in $\mathcal{O}(n)$ with constant state memory. Because pure state models can lag full attention on exact verbatim recall across very long distances (*Needle-in-a-Haystack*), **hybrid architectures** that mix many cheap linear layers with a few global attention layers are increasingly winning out in practice.
2. **Native 1.58-bit models (*BitNet b1.58*, Ma et al. [@ma2024bitnet]):** Traditionally, models were trained in 16-bit floating point (FP16) and squeezed down to 4 bits afterward with accuracy loss (*Post-Training Quantization*). **BitNet b1.58**, by contrast, trains every weight from scratch using exactly **three ternary values $\{-1, 0, +1\}$** ($\log_2(3) \approx 1.585$ bits per parameter). The payoff is doubly dramatic: first, the raw weight memory of a 70-billion-parameter model shrinks from **140.0 GB** (FP16) to just **13.9 GB** (more than 10× smaller; even with its context memory, it fits onto an ordinary 24 GB laptop or a single consumer GPU!). Second, almost every expensive floating-point multiplication turns into an ultra-low-energy **addition or subtraction**.

![Context scaling O(n^2) vs. O(n) and weight memory of a 70-billion-parameter model down to BitNet b1.58](/figures/en/anhang-f-05-efficiency-scaling.png)

*Figure 5: Left: normalized compute of the attention matrix across context lengths from 1k to 128k tokens ($\mathcal{O}(n^2)$ grows by a factor of 16,384×, linear models by only 128×). Right: exact weight memory of a 70-billion-parameter model by bit width ($70\text{B} \times \text{bits} / 8$); with native ternary weights ($\log_2(3) \approx 1.585$ bits), memory drops below the 24 GB ceiling of a laptop. Own calculation adapted from Gu & Dao [@gu2024mamba], Beck et al. [@beck2024xlstm], and Ma et al. [@ma2024bitnet].*

### Concrete Value
- **Data-sovereign AI directly on edge devices:** Smartphones, laptops, cars, clinical instruments, and industrial machinery can run capable assistants locally, without cloud latency, recurring token fees, or data egress.
- **Dramatically smaller energy and cost footprint:** When per-query inference becomes orders of magnitude leaner, complex agent loops and local Test-Time Compute become economically viable at broad scale.

### Current Obstacles & Open Questions
- **Hardware and software ecosystem:** Existing GPUs have been heavily optimized for 16-bit and 8-bit matrix multiplications for a decade. Realizing the full energy and speed potential of 1.58-bit additions requires specialized kernels and upcoming low-bit accelerator chips.
- **Exact-recall quality trade-off:** Pure linear state models still do not match full attention on every long-context retrieval task; finding the optimal layer mix in hybrid architectures remains an active area of research.

---

## A Critical Compass for New AI Headlines

No matter which new headlines you read after this course, four timeless diagnostic questions from our thirteen weeks will reliably protect you against hype:

1. **Compression or memorization?** Was performance measured on cleanly separated, unseen test data free of leakage and benchmark contamination?
2. **Which baseline was actually beaten?** Does the work compare against strong, simpler alternatives (such as Gradient Boosting on tables, Seasonal Naïve on time series, or a deterministic workflow before an autonomous agent)?
3. **What costs and failure modes remain?** How do compute, memory, latency, `pass^k` reliability, bias risks, and data privacy stack up against real-world value?
4. **Where is the objective anchor to reality?** Does the system rest on verifiable sources, hard verifiers, or causal identification, or merely on plausible-sounding extrapolation?

---

## References and Further Reading

### References

<!-- bibliography -->
