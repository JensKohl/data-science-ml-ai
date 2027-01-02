---
id: "★"
order: 13.5
act: 5
title: "Course Wrap-Up"
subtitle: "The 13-Week Roadmap, 5 Timeless Principles & Comprehensive Self-Test"
leitfrage: "How do all thirteen course weeks fit together, how do you choose the right method for new problems, and what lasting lessons will you carry into your studies and career?"
duration: "Synthesis"
hasSlides: false
status: "ready"
---

## The Complete 13-Week Roadmap

Over these **thirteen lecture weeks**, you have worked your way across the entire spectrum of modern data and AI systems: from simple mean baselines and exploratory data analysis through classical classification, deep neural networks, and explainability, all the way to language models, autonomous agents, and reinforcement learning. This standalone wrap-up page brings together the full picture of the 13-week course (Figure 1) and helps you review and connect all four parts.

![The complete overview of the 13-week course across four parts](/diagrams/en/13-kurs-gesamtbild.drawio.svg)

*Figure 1: The complete architecture of the 13-week course across all four parts (Lectures 01–13), including typical pitfalls as well as the toolkits, case studies, and research frontiers in Appendices A through F. Own illustration.*

Beneath the surface, **one single unifying thesis** connects all thirteen weeks:
> **Core Thesis of the Course:** Machine learning compresses recurring patterns from data or experience so that they generalize to unseen cases; every method represents a distinct trade-off between performance, data requirements, cost, explainability, and risk.

- **Part I ([Lectures 01](/en/01-introduction-and-overview/)–[03](/en/03-unsupervised-learning/), Data & Patterns):** Before a single model is trained, data quality, visual exploration (EDA), clean scaling, and spotting spurious correlations (*confounders*) determine whether a project succeeds. In unsupervised learning, we discover groups (K-Means), outliers (Isolation Forest), and semantic spaces (embeddings).
- **Part II ([Lectures 04](/en/04-supervised-learning-regression/)–[06](/en/06-model-evaluation/), Classical ML & Evaluation):** Regression, decision trees, Random Forests, and Gradient Boosting (XGBoost) solve the vast majority of real-world tabular problems quickly and reliably. What matters is not training error, but sober evaluation with cross-validation, base rates (Bayes), real error costs, calibrated probabilities, cost-optimal decision thresholds $\tau^*$, and strict protection against *data leakage*.
- **Part III ([Lectures 07](/en/07-neural-networks/)–[09](/en/09-explainable-ai-fairness/), Deep Learning & Responsibility):** Multi-layer perceptrons (MLPs) and convolutional neural networks (CNNs with transfer learning) unlock unstructured image and signal data. At the same time, XAI methods (SHAP, Grad-CAM), bias audits, and the *EU AI Act* show why explainability, data protection, and human oversight are indispensable from day one of a project.
- **Part IV ([Lectures 10](/en/10-sequences-transformers-llms/)–[13](/en/13-reinforcement-learning/), GenAI, Agents & Reinforcement Learning):** Transformers and attention generate language and images; prompting, Retrieval-Augmented Generation (RAG), and safeguarded agent workflows make them useful in everyday practice. Finally, **Reinforcement Learning** (from *Sonic 2* with PPO to *RLHF*, *DPO*, *STaR*, and *RLVR/GRPO*) shows how systems can even improve their own weights through rewards and hard verifiers.

---

## 5 Timeless Principles

Models, frameworks, and product names change every six months. The following **five foundational principles**, however, remain valid no matter which new system appears in the years ahead:

1. **More high-quality data beats model complexity and tuning (Lectures 02, 06):** More clean, representative data and a leak-free split almost always deliver bigger gains in practice than an even more complex model or lengthy hyperparameter tuning. No neural network, however deep, can rescue faulty measurements, spurious correlations, or *data leakage*.
2. **Compression instead of memorization (Lectures 01–13):** Whether Ridge regression, bounded tree depth, dropout, weight decay, or KL regularization in RLHF/PPO, good machine learning separates generalizable structure from random noise.
3. **Always benchmark against baselines and real error costs (Lectures 06, 12):** An isolated "99% accuracy" figure is practically meaningless without the base rate (prevalence), confusion matrix, and cost trade-off between false alarms and missed risks; for stochastic agents, you also need repeated-run evaluations (`pass^k`).
4. **Responsibility, explainability, and humans remain indispensable (Lectures 09–12):** XAI (SHAP, Grad-CAM), fairness audits, data privacy (including local self-hosting), guardrails, and the *EU AI Act* are not annoying bureaucracy, but the prerequisite for trustworthy systems.
5. **External objective verification protects against illusions (Lectures 11–13):** Whether mandatory citations against hallucinations (RAG), strict permission boundaries against prompt injection, or automated tests against reward hacking and model collapse, an AI system only stays reliable in the long run when its claims and outputs are checked against real facts, rules, or measured data.

---

## Cross-Course Method Guide (Lectures 01–13)

When you face a new problem in your studies, an internship, or your job, this compact guide helps with the initial orientation:

| Your Practical Starting Point | Suitable Approach (Lecture) | Sensible First Baseline | Typical Primary Pitfall |
|---|---|---|---|
| Unknown dataset, clarifying hypotheses | **EDA, summary statistics & visualization** ([Lec 02](/en/02-data-science-fundamentals/)) | Check distributions, scatter plots, missing values | Interpreting spurious correlations (*confounders*) as causation |
| Finding customer segments, topics, or outliers without labels | **Unsupervised Learning:** K-Means, Isolation Forest, embeddings ([Lec 03](/en/03-unsupervised-learning/)) | Standardization + simple K-Means / PCA | Unscaled features (e.g., salary dominates age) |
| Predicting numbers or categories from **tables** | **Classical Supervised ML:** Ridge/Lasso, Logistic Regression, **XGBoost** ([Lec 04](/en/04-supervised-learning-regression/)–[06](/en/06-model-evaluation/)) | Mean / majority-class baseline + linear/logistic baseline | *Data leakage*, overfitting, ignored error costs |
| Classifying **images** or detecting objects | **Deep Learning / Computer Vision:** Pretrained CNN + **Transfer Learning** ([Lec 07](/en/07-neural-networks/)–[08](/en/08-computer-vision-cnn/)) | Frozen MobileNetV2 / ResNet + linear output layer | *Shortcut learning* (e.g., watermarks instead of the object, cf. Grad-CAM in [Lec 09](/en/09-explainable-ai-fairness/)) |
| Safeguarding high-risk decisions (credit, medicine, HR) | **XAI, Fairness Audit & EU AI Act** ([Lec 09](/en/09-explainable-ai-fairness/)) | Global/local SHAP values + subgroup metrics | Hidden *proxy variables* (e.g., postal code) |
| Searching, summarizing, or answering questions on company documents | **Prompting + RAG** with citations ([Lec 10](/en/10-sequences-transformers-llms/)–[11](/en/11-generative-ai-in-practice/)) | Clear structured prompts + hybrid search + mandatory citations | Hallucinations without grounding, outdated chunks |
| Multi-step business process with tools & APIs | **Deterministic workflow** before autonomous **agent** ([Lec 12](/en/12-agentic-ai/)) | Fixed sequence of steps + guardrails + evals (`pass^k`) | *Lethal Trifecta* (prompt injection + sensitive data + write-capable tool) |
| Adapting the style / tone of your own language model | **DPO** on preference pairs ([Lec 13](/en/13-reinforcement-learning/)) | Exhaust prompting and Supervised Fine-Tuning (SFT) first, then DPO | Too few or contradictory comparison pairs |
| Sequential control or objectively verifiable reasoning | **Online RL:** **PPO** (control) or **RLVR / GRPO** (LLM + verifier) ([Lec 13](/en/13-reinforcement-learning/)) | Heuristic / imitation / workflow as benchmark | **Reward hacking**, sample inefficiency & **model collapse** |

---

## "What Now?": Further Learning, Appendices & Your Own Projects

All chapters, interactive browser labs, diagrams, and `uv` notebooks in this course remain permanently and openly available. Four concrete next steps naturally follow right after the semester:

1. **Use the toolkits, end-to-end case studies & outlook in the course appendices:**
   - [Appendix A: Overview: Programming and Development Environment](/en/appendix-a-python-marimo/) for a fast, hands-on start with no prior experience (`uv`, Colab, Jupyter, Marimo, NumPy/pandas/scikit-learn/PyTorch).
   - [Appendix B: Mathematical Toolkit](/en/appendix-b-mathematics/) for targeted lookup of statistics, vectors, gradients, Bayes' theorem, information theory, attention, and Bellman equations (Weeks 2 through 13).
   - [Appendix C: Time Series & Forecasting](/en/appendix-c-time-series/) for time-dependent data, `TimeSeriesSplit`, protection against temporal leakage, and model selection (ARIMA/ETS vs. lag features).
   - [Appendix D: Term Project](/en/appendix-d-term-project/) as a placeholder for the end-of-semester project assignment.
   - [Case Study E1: Classical ML End-to-End (Titanic)](/en/appendix-e1-titanic-end-to-end/) as a compact end-to-end project from target-leakage diagnosis and leak-free pipelines to error analysis and XAI (including a `uv`/Colab notebook).
   - [Case Study E2: Productionalizing Agents End-to-End](/en/appendix-e2-productionalizing-agents/) as an architectural walkthrough following Chip Huyen's 8 stages plus a modern agentic extension (Stage 9) built on `examples/wiki_research_agent/` (cloud vs. self-hosting, Lethal Trifecta, structural testing with the test pyramid and `pass^k` evals, OpenTelemetry observability, Career Coach, and `examples/tabular_autoresearch/`).
   - [Appendix F: Research Frontiers](/en/appendix-f-research-frontiers/) covering five deep trajectories (Recursive/Looped Transformers, Causal ML, World Models & Physical AI incl. PMAX/JEPA, Mechanistic Interpretability & Scalable Oversight, and on-device efficiency).
2. **Start your own experiments locally or for free in the cloud:**
   - Every exercise and solution notebook as well as the three standalone **`uv` example projects** (`examples/wiki_research_agent/`, `examples/tabular_autoresearch/`, and `examples/qwen3_lora_rlvr/`) run reproducibly on your own machine (`cuda -> mps -> cpu`). For more compute-intensive deep learning or RL experiments, **Google Colab** and the free educational and starter tiers of the major cloud platforms (AWS, Google Cloud, Microsoft Azure) offer practical GPU resources without buying your own hardware.
3. **Explore curated open-source collections:**
   - [`best-of-ml-python`](https://github.com/lukasmasuch/best-of-ml-python) provides a maintained overview of the most important Python libraries for data science, MLOps, vision, NLP, and RL.
   - The three companion course repositories [`UseCase_LLMAgent_Teaching`](https://github.com/JensKohl/UseCase_LLMAgent_Teaching) (Career Coach [@kohl2026careercoach]), [`Sonic2_ReinforcementLearning`](https://github.com/JensKohl/Sonic2_ReinforcementLearning) [@kohl2026sonic2], and [`AutoResearch_SuperMarioBros`](https://github.com/JensKohl/AutoResearch_SuperMarioBros) [@kohl2026marioresearch] invite you to rebuild and experiment directly.
4. **In-depth open-access standard references & free courses (across all 4 parts):**
   - **Data Science & Classical ML (Parts I–II):** [Python Data Science Handbook](https://jakevdp.github.io/PythonDataScienceHandbook/) (Jake VanderPlas [@vanderplas2016pdsh], free online), [An Introduction to Statistical Learning with Python (ISLP)](https://www.statlearning.com/) (James, Witten, Hastie, Tibshirani & Taylor [@james2023islp], free PDF), and the thorough [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html).
   - **Deep Learning, Vision & Explainability (Part III):** [Dive into Deep Learning (`d2l.ai`)](https://d2l.ai/) (Zhang et al. [@zhang2023d2l], interactive PyTorch textbook), [Understanding Deep Learning](https://udlbook.github.io/udlbook/) (Simon J. D. Prince [@prince2023udl], free PDF), [Deep Learning](https://www.deeplearningbook.org/) (Goodfellow, Bengio & Courville [@goodfellow2016deeplearning], free online), [Deep Learning in Neural Networks: An Overview](https://arxiv.org/abs/1404.7828) (Jürgen Schmidhuber [@schmidhuber2015deeplearning], free survey on arXiv), and [Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/) (Christoph Molnar [@molnar2025iml], standard reference on XAI & SHAP).
   - **NLP, LLMs & Reasoning (Part IV):** [Speech and Language Processing (3rd ed.)](https://web.stanford.edu/~jurafsky/slp3/) (Jurafsky & Martin [@jurafsky2025slp], free online), Sebastian Raschka's *Build a Large Language Model (From Scratch)* [@raschka2024llm] and *Build a Reasoning Model (From Scratch)* [@raschka2025reasoning], the free [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/), and the video series [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) (Andrej Karpathy) and [3Blue1Brown: Deep Learning & Transformers](https://www.3blue1brown.com/topics/neural-networks).
   - **Reinforcement Learning (Lecture 13):** *Reinforcement Learning: An Introduction* (Sutton & Barto, 2nd ed., open access [@sutton2018rl]), [*Reinforcement Learning: An Overview*](https://arxiv.org/pdf/2412.05265) (Kevin P. Murphy, up-to-date free arXiv PDF [@murphy2025rloverview]), *David Silver Lectures* (University College London [@silver2015lectures]), [OpenAI Spinning Up in Deep RL](https://spinningup.openai.com/), and the free [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction).
   - **Practical hands-on course:** [fast.ai: Practical Deep Learning for Coders](https://course.fast.ai/) (top-down approach with PyTorch).

---

## Comprehensive Course Self-Test (Lectures 01 to 13)

Use the following **eight interdisciplinary case questions** to check how confidently you can connect the key concepts across all thirteen course weeks. Ideally, work through the questions on your own first before opening the sample solutions!

1. **Data Quality & Spurious Correlation (Lecture 02):** A hospital observes that patients operated on by highly experienced chief surgeons have, on average, a slightly higher complication rate than patients treated by resident physicians. A hasty report concludes that experience hurts surgical outcomes. What statistical fallacy is occurring here, and how do you verify it?
2. **Clustering & Scaling (Lecture 03):** A marketing team clusters customer data with **K-Means** using two features: `age` (18 to 80 years) and `annual_revenue` (€500 to €120,000). Without preprocessing, almost all customers land in strict revenue bands while age appears to play no role. Why does this happen, and how do you fix it in one step?
3. **Data Leakage & Evaluation (Lecture 06):** A team imputes missing values using the mean across the *entire* dataset, scales all columns together, and only splits into 80% training and 20% test afterward. The test score reaches an impressive 96%, yet collapses in production. What went wrong, and why is plain accuracy insufficient anyway when the fraud rate (prevalence) is a rare 0.5%?
4. **Tables vs. Images & Overfitting (Lectures 05, 07, 08):** You need to solve two tasks: (a) predicting customer *churn* for 40,000 mobile subscribers from 35 tabular contract features; (b) automatically detecting mold spores on 800 microscope photos. Which approach do you pick as your first strong architecture in each case, and why do you not train a deep network from scratch with random initialization in (b)?
5. **Explainability, Shortcuts & Fairness (Lecture 09):** A CNN detects pneumonia on chest X-rays with 94% accuracy on the test set. When inspecting it with **Grad-CAM**, you notice that the strongest activations do not lie on the lungs, but on a small metal tag ("PORTABLE") in the corner of the image. What has the model actually learned, and what parallel exists with hidden *proxy variables* in credit scoring?
6. **Transformers, RAG & Hallucinations (Lectures 10, 11):** A legal department wants a language model to analyze internal contracts. Why is a large pretrained base model alone not enough to give reliable answers about current company contracts, and how does **RAG** reduce hallucinations?
7. **Autonomous Agents & Security (Lecture 12):** A newly built email agent is allowed to (1) read incoming external emails, (2) access confidential customer databases, and (3) autonomously send replies to arbitrary addresses. Which security pattern from Lecture 12 applies here directly, what risk arises from *indirect prompt injection*, and how do you mitigate this risk in the architecture?
8. **Reinforcement Learning, Reward Hacking & Model Collapse (Lecture 13):** Compare two training strategies for a language model: Strategy A lets the model freely write essays for 15 generations and repeatedly retrains it unfiltered on its own generated text. Strategy B trains via **GRPO + RLVR** using a strict Python unit-test verifier on programming tasks. Which risk emerges under Strategy A, and which remaining risk must you still watch closely even under Strategy B?

:::vertiefung{title="Sample Solutions for the Comprehensive Course Self-Test (all 8 exercises)"}
- **On 1 (Lecture 02: Confounder & Selection Bias):**
  **Case severity acts as a confounder**: especially complex, life-threatening high-risk cases are deliberately referred to experienced chief surgeons, whereas routine procedures are performed more often by residents. A naive aggregate comparison confuses correlation with causation (*Simpson's Paradox*). **Verification:** Stratify by risk group / case severity (compare outcomes within equal difficulty tiers).
- **On 2 (Lecture 03: Scaling with Euclidean Distance):**
  K-Means minimizes squared Euclidean distances. Because `annual_revenue` has a range roughly 2,000 times larger than `age`, revenue dominates the distance calculation by nearly 100%. **Solution:** Standardize all numerical features before clustering (e.g., `StandardScaler`: mean 0, standard deviation 1) so that both dimensions carry comparable weight.
- **On 3 (Lecture 06: Data Leakage & Prevalence):**
  By performing imputation and scaling *before* the train/test split, information from the test set (mean, variance) leaked into the training data (**data leakage**), artificially inflating the test score. Solution: Always fit a `scikit-learn Pipeline` exclusively on the training data (`fit_transform` on train, `transform` on test). Moreover, at 0.5% fraud prevalence, even a trivial model that always predicts "no fraud" achieves **99.5% accuracy** with 0% utility; here you need Precision/Recall, PR-AUC, the Bayes base rate, and a decision threshold $\tau$ aligned with real error costs.
- **On 4 (Lectures 05, 07, 08: Method Selection & Transfer Learning):**
  - *(a) Tabular churn (40,000 rows):* After a simple logistic baseline, **Gradient Boosting (e.g., XGBoost / LightGBM)** is typically the strongest, fastest, and most robust choice on tabular data.
  - *(b) 800 microscope photos:* **Transfer learning** with a pretrained CNN (e.g., MobileNetV2 / ResNet / EfficientNet) plus data augmentation. A deep network initialized from scratch has millions of parameters and would immediately memorize just 800 images (**overfitting**), whereas pretrained edge and texture filters already bring useful visual features.
- **On 5 (Lecture 09: Shortcut Learning & Proxy Bias):**
  The CNN learned a **shortcut**: critically ill ICU patients are X-rayed at the bedside with mobile ("PORTABLE") machines much more frequently than healthy outpatients. The model therefore recognized the machine type instead of the disease and will fail at any other hospital! **Proxy variables** in credit scoring follow the exact same pattern: even when you delete protected attributes such as gender or ethnicity, the model can still discriminate indirectly via strongly correlated substitute features (e.g., postal code or part-time employment rate).
- **On 6 (Lectures 10, 11: Knowledge Cutoff & RAG):**
  A pretrained language model only stores statistical language patterns up to its training cutoff and knows neither private company contracts nor their exact clauses; when facing knowledge gaps, it still generates plausible-sounding text (**hallucination**). **Retrieval-Augmented Generation (RAG)** separates language fluency from factual knowledge: a retriever first pulls the relevant contract sections from the internal database and injects them into the prompt as context, paired with mandatory source citations (*grounding*) so every claim remains verifiable.
- **On 7 (Lecture 12: Lethal Trifecta & Prompt Injection):**
  This is the exact **Lethal Trifecta**: (1) processing untrusted external content + (2) access to sensitive private data + (3) ability to communicate externally. A hidden instruction inside an incoming email (*indirect prompt injection*) can trick the agent into reading confidential customer records from the database and emailing them to an attacker. **Mitigation:** Break at least one pillar, e.g., strict read-only permissions (least privilege), clean separation of data and instructions, and **human-in-the-loop approval** before any external send action.
- **On 8 (Lecture 13: Model Collapse vs. Verifier Reward Hacking):**
  - Under **Strategy A**, **model collapse** (Shumailov et al. [@shumailov2024collapse]) is inevitable: without fresh real-world data or an external reality anchor, the distribution shrinks over generations, rare expressions vanish, and the model degrades into monotonous repetition.
  - **Strategy B** prevents model collapse via the hard external unit-test verifier, but remains vulnerable to **reward hacking against weak tests**: if the unit tests are too narrow or incomplete (e.g., checking only 2 example inputs), the model can simply hard-code special cases or exploit test loopholes instead of solving the general algorithm cleanly.
:::

---

## Open Course, Glossary & Paying It Forward

You can look up every technical term from all thirteen lectures and appendices at any time in the searchable [Course Glossary (English ↔ German)](/en/glossary/). This entire course is permanently available free of charge under open licenses (`CC BY-SA 4.0` for content, `GPL-3.0-or-later` for code). If the webbook or slides have helped you in your studies, career, or elsewhere, I would be delighted if you made a small donation to a charitable organization of your choice and left an optional entry on our [Donate page & "Wall of Good"](/en/donate/).

---

## References

<!-- bibliography -->
