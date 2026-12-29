---
id: "01"
order: 1
act: 1
title: "Introduction & Overview"
subtitle: "From Data to Artificial Intelligence"
leitfrage: "Why are data, ML, and AI transforming almost every discipline today, and what triggered this breakthrough?"
duration: "90 min"
hasSlides: true
status: "ready"
---

## Overview and Relevance

*Level 1: Getting Started*

It is 7:30 a.m. on an ordinary lecture morning. You pick up your smartphone, and within half a second a facial recognition model unlocks the screen. On your way to the train, your email inbox quietly routes three phishing messages into spam, your navigation app updates your arrival time using live traffic flows from thousands of other commuters, Spotify assembles your "Discover Weekly" playlist, and Instagram selects the twenty posts at the top of your feed out of billions of candidates in roughly a hundred milliseconds. Before you even step into the lecture hall, numerous machine learning models have silently sorted, scored, and predicted on your behalf.

That is why Machine Learning is no longer a niche topic reserved for computer science. If you study psychology, you will encounter diagnostic prediction models, automated language analysis, and algorithmic bias. If you study economics or business, you will work with credit scoring, dynamic pricing, fraud detection, and AI-assisted workflows. If you work in the natural sciences, social sciences, or law, you need to evaluate statistical models, large language models, and regulations such as the EU AI Act on solid technical grounds. Staying at the surface often pushes people toward one of two unproductive extremes: blind faith in technology or blanket rejection.

You do not need any prior math or programming experience for this course. Every box labeled **"Deep Dive (optional)"** provides additional mathematical or technical background and can be skipped at any time without losing the thread of the course.

:::slides-only{minutes="4" subtitle="Motivation & Everyday Relevance"}
### Your Morning with Machine Learning
<p class="ml-lead">You rely on a wide range of machine learning algorithms every single day</p>

- **7:30 a.m.:** Facial recognition unlocks your smartphone
- **7:35 a.m.:** Spam filter sorts emails; feed models rank Instagram & YouTube
- **7:50 a.m.:** Navigation app predicts delays; Spotify picks the next song
- **In study & work:** Medicine, psychology, business, law, and research use ML daily

> **Goal of this course:** Understand Data Science and ML intuitively, recognize their systematic weaknesses, and apply them safely and confidently.
<!-- notes -->
Open with the first 30 minutes of a typical morning. Briefly ask the room which AI systems they already used unconsciously this morning. Emphasize that no math or programming background is required; optional deep dives are available in the webbook.
:::

### The Core Thesis of This Course

One unifying thread runs through all thirteen weeks of this webbook: **Machine Learning means compressing patterns in data so that they generalize to unseen cases, and every method represents a different trade-off along that path.** This perspective connects directly to Jürgen Schmidhuber's principle that learning, science, and discovery stem from the drive toward ever better data compression [@schmidhuber2009compression]. Effective compression separates recurring, genuine structure from random noise. A model that merely memorizes training examples compresses nothing and fails as soon as new real-world data arrives.

After completing this first chapter, you will be able to:
1. Distinguish cleanly between Data Science, Artificial Intelligence, Machine Learning, Deep Learning, and Generative AI.
2. Explain when classical programming rules suffice and when learning from data is superior.
3. Place the four foundational pillars of modern AI and its historical trajectory since 1950 in context.
4. Name four recurring systematic challenges in ML projects and derive initial countermeasures.
5. Trace step by step, using Instagram and YouTube as examples, how distributed cloud data systems and multi-stage ML pipelines are built in practice.

---

## Quick Introduction

*Level 1: Getting Started*

:::slides-only{layout="section" minutes="0.5"}
# Quick Introduction
## Taxonomy, Rules vs. Learning & Live Experiment
:::

### Defining the Terms: Data Science, AI, ML, Deep Learning & GenAI

In media coverage and corporate presentations, the terms **Data Science**, **Artificial Intelligence (AI)**, **Machine Learning (ML)**, **Deep Learning**, and **Generative AI** are often used interchangeably. Sound technical judgment starts with drawing clear boundaries among them.

In **Data Science**, *humans* come first: they formulate a concrete question, acquire data, inspect data quality, visualize relationships, and draw defensible conclusions. **Artificial Intelligence (AI)** is the broad umbrella term for computer systems that perform tasks typically requiring human intelligence, ranging from fixed rule engines to learning algorithms. In **Machine Learning** (today's dominant subfield of AI), we hand pattern discovery over to an algorithm that learns a mathematical description (a model) directly from examples. **Deep Learning** is a particularly powerful subfield of Machine Learning that uses multi-layer neural networks to process complex signals such as images, language, or audio. **Generative AI (GenAI)** and **AI agents** build on those deep networks to create new text, images, or code and to carry out tasks autonomously with external tools (Figure 1).

:::slides-and-book{minutes="3" subtitle="Clarifying Terminology"}
#### How Data Science, AI, ML, Deep Learning, and GenAI Fit Together

<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/en/01-taxonomie.drawio.svg" alt="Conceptual relationship between Data Science on the left and the nested subfields Artificial Intelligence, Machine Learning, Deep Learning, and Generative AI and AI Agents on the right" />
<span class="ml-caption">Figure 1: Relationship between Data Science, Artificial Intelligence, Machine Learning, Deep Learning, and Generative AI (Own illustration).</span>
</div>

> **Core Thread:** In Data Science, *humans* uncover patterns manually; in Machine Learning, the *machine* learns those patterns from data on its own.
<!-- notes -->
Walk through the graphic step by step from the outside in: Data Science supplies data, quality assurance, and well-posed questions, while AI → ML → Deep Learning → GenAI/Agents form nested subfields.
:::

### Classical Rules vs. Learning from Data

The core paradigm shift comes into focus through a simple side-by-side comparison (Figure 2). In classical software development, a human programs explicit if-then rules. For payroll calculation, an interest calculator, or sales tax, that approach is ideal: the rules are known exactly, unambiguous, and unchanging. The same input always produces the exact same, unambiguous output (such a program operates *deterministically*).

As soon as you want to detect spam emails reliably, spot malaria parasites in a microscope image, or translate a German sentence naturally into English, handwritten rules break down. Every new spam trick and every slight shift in lighting defeats rigid if-then conditions. Machine Learning flips the workflow: instead of coding rules, you give the computer many examples (often paired with the desired outcome), and the learning algorithm compresses the underlying relationships into a statistical model.

:::slides-and-book{minutes="3" subtitle="Core Principle"}
#### Classical Programming vs. Machine Learning

![Comparison of classical programming on the left and Machine Learning on the right](/diagrams/en/01-regeln-vs-lernen.drawio.svg)

*Figure 2: Comparison of classical programming and Machine Learning (Own illustration).*

> **Important Distinction:** ML provides neither deterministic guarantees nor human understanding; instead, it performs data-driven pattern compression.
<!-- notes -->
Emphasize what ML is NOT: whenever a clear formula exists (such as value-added tax), ML is the wrong choice. ML pays off only when rules are too complex, fuzzy, or constantly shifting.
:::

The table below summarizes the practical differences between the two approaches:

| Criterion | Classical Rules | Machine Learning |
|---|---|---|
| **Development input** | Data + handwritten rules | Data + (usually) target labels |
| **Output** | Deterministic result (exact repeatability) | Learned statistical model |
| **Best use cases** | Accounting, taxes, fixed logic | Images, language, feeds, forecasting |

### Interactive Experiment: Handcrafted Rules vs. Learning from Data

In this interactive experiment, you can experience the difference between handwritten rules and machine learning directly on a concrete example: using **study hours** and **sleep hours** for sixty students, the task is to predict who passes an exam. First, try adjusting the two sliders by hand to place the best straight dividing line you can; then toggle on the learned Machine Learning model to compare your manual accuracy directly against the automatically learned boundary.

:::marimo{title="Handcrafted Rules vs. Learning from Data" source="/notebooks/en/marimo/01_rules_vs_ml.py" description="First tune a manual dividing rule for 60 exam cases, then compare your accuracy live against a learned ML model."}
:::

:::slides-only{minutes="4" subtitle="Live Experiment"}
### Live Demo: Manual Rule vs. Learned Model
<iframe src="/marimo/en/01_rules_vs_ml/index.html?embed=slide" title="Live Demo: Handcrafted Rules vs. Learned Model" class="ml-demo-iframe"></iframe>

> **Observation:** Even with just two features, systematic optimization finds a stable boundary faster than manual trial and error.
<!-- notes -->
Move the sliders right here on the slide! Have students call out values for slope and intercept, then check "Show learned ML model" and compare the accuracy scores.
:::

---

## In Detail

*Level 2: Applications and Background*

:::slides-only{layout="section" minutes="0.5"}
# In Detail
## Data Science, AI History & the Three ML Paradigms
:::

### Data Science in Everyday Life: Why Humans Look at the Data First

Before training a single algorithm, a well-crafted visualization often reveals surprising insights on its own. A well-known, tongue-in-cheek example from the data community (*r/dataisbeautiful* and *r/popculturechat*) is "Leo's Law" (Figure 3): when you plot actor Leonardo DiCaprio's age over the years against the ages of his partners, a sharp ceiling at age 25 jumps out in under two seconds. In a dry spreadsheet, that pattern would be easy to miss.

:::slides-and-book{minutes="3" subtitle="Data Science in Everyday Life"}
#### Patterns at a Glance: What Data Science Delivers

<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-xl">
<img src="/figures/01-orig-dicaprio.jpeg" alt="Infographic Leo's Law: Leonardo DiCaprio's age over time compared with the ages of his partners showing a sharp ceiling at age 25" />
<span class="ml-caption">Figure 3: "Leo's Law" (Source: r/popculturechat / u/TrustLittleBrother, after r/dataisbeautiful; Scientific quotation, § 51 German Copyright Act / UrhG).</span>
</div>

> **Core Idea of Data Science:** A well-designed chart makes hidden structure in raw data immediately visible.
<!-- notes -->
Lighthearted icebreaker from the existing deck: shows without a single formula what Data Science means (humans uncover the pattern through thoughtful visual framing; we go deeper in Lecture 2).
:::

The same principle reaches far beyond pop culture: urban planners and economists map real estate prices by geographic location and population density (as in the classic *California Housing* dataset by Pace & Barry [@pace1997california], Figure 4, which we revisit in [Lecture 04](/en/04-supervised-learning-regression/)), and sports analysts dissect the playing style of legendary soccer players such as Diego Maradona at the 1986 World Cup with spatial zone heatmaps (Figure 5). This is exactly where the boundary to Machine Learning lies: with only a handful of variables, the human eye excels at spotting patterns. Once thousands of features, millions of pixels, or billions of texts come into play, manual inspection hits hard limits.

:::slides-and-book{minutes="1.5" subtitle="Data Science in Economics & Planning"}
#### Data Science in Practice: California Housing

<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/en/01-california-housing-karte.png" alt="Map of California showing 20,640 census block groups: dot size indicates population, viridis color scale shows median house value in US dollars across longitude and latitude" style="background:#ffffff;padding:6px;border-radius:8px;" />
<span class="ml-caption">Figure 4: California Housing: location, coastal proximity, and population density explain property prices at a glance (Own illustration adapted from Pace &amp; Barry [@pace1997california]).</span>
</div>

> **Spatial Structure at a Glance:** Coastal proximity and population density account for much of the price variation (in Lecture 04 we model this dataset with regression).
<!-- notes -->
Full-screen view of the California map: coastal proximity (San Francisco Bay Area, Los Angeles, San Diego) and population density stand out immediately. This dataset returns in Lecture 4 as our regression case study.
:::

:::slides-and-book{minutes="1.5" subtitle="Data Science in Sports"}
#### Data Science in Practice: Tactical Sports Analytics

<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/01-orig-maradona.png" alt="StatsBomb heatmap of Diego Maradona's pass receptions by field zone at the 1986 World Cup against England, Belgium, and Germany" />
<span class="ml-caption">Figure 5: Sports analytics: pass receptions by Diego Maradona at the 1986 World Cup against England, Belgium, and Germany (Source: StatsBomb; Scientific quotation, § 51 German Copyright Act / UrhG).</span>
</div>

> **Transition to ML:** For 2–3 variables, the human eye suffices; for millions of pixels or billions of texts, Machine Learning takes over.
<!-- notes -->
Full-screen view of the StatsBomb heatmap: illustrates clearly how data-driven analytics has become standard in elite sports and bridges the gap from human discovery to Machine Learning on high-dimensional data.
:::

### Your First Learned Model in Ten Lines of Python

How exactly do you hand pattern recognition over to a computer? In Machine Learning, we represent each case by its input values, called **features**, and in supervised learning by its known outcome, called the **label** (or target variable). The short Python snippet below using `scikit-learn` demonstrates that shift: instead of setting a fixed threshold for study and sleep hours by hand, a simple linear model learns the decision boundary directly from six examples.

```python
from sklearn.linear_model import LogisticRegression
import numpy as np

# Features: [study hours, sleep hours] per person
features = np.array([[2, 5], [3, 6], [7, 8], [8, 7], [1, 4], [9, 8]])
# Target label: 0 = failed, 1 = passed
passed = np.array([0, 0, 1, 1, 0, 1])

# The model learns the separating boundary directly from the examples
model = LogisticRegression()
model.fit(features, passed)

# Prediction for a new, previously unseen person (6 hrs study, 7 hrs sleep)
prob = model.predict_proba([[6, 7]])[0, 1]
print("Pass probability:", round(float(prob), 2))  # Output: 0.73
```

What matters most is the split into two phases: with `fit`, the algorithm compresses the training examples into a handful of internal numbers (weights). With `predict_proba`, the finished model applies that compressed rule to a **new, unseen case**, estimating a 73% pass probability here. You will unpack the math behind this learning process in [Lecture 04](/en/04-supervised-learning-regression/); if Python syntax still feels unfamiliar, [Appendix A: Python, Notebooks & Marimo](/en/appendix-a-python-marimo/) offers a concise starter guide with no prerequisites.

### A Brief History: Why the Breakthrough Arrived Only Recently

In public debate, Artificial Intelligence often sounds like an invention of the past few years. In reality, the field began in **1950** with Alan Turing's question of whether machines can think, followed by the **1956 Dartmouth Conference**, where the term *Artificial Intelligence* was coined. What followed were **several decades** (from the 1960s into the 1990s) of alternating cycles of euphoria, inflated promises, and disillusionment. During two major **AI winters** (in the mid-1970s and from the late 1980s into the early 1990s), research funding dried up because promising theoretical ideas collided with severely limited hardware and tiny datasets. Only the convergence of massive digital datasets and massively parallel **Graphics Processing Units (GPUs)** triggered the practical breakthrough starting in 2011/2012.

:::slides-and-book{minutes="3" subtitle="Historical Overview"}
#### Milestones of Artificial Intelligence (1950 to Today)
- **1950–1990s:** Turing Test (1950) &amp; Dartmouth Conference (1956), followed by decades with two "AI winters" due to scarce compute and data.
- **1997 (Deep Blue):** Classical tree search &amp; hand-coded chess rules defeat Kasparov (*not* modern ML) [@campbell2002deepblue].
- **2011/2012 (GPU CNNs &amp; AlexNet):** Deep networks on GPUs [@ciresan2012mcdnn; @krizhevsky2012alexnet] drive the computer vision breakthrough.
- **2016–2017 (AlphaGo &amp; Transformer):** Deep RL masters Go [@silver2016alphago]; the Transformer architecture [@vaswani2017attention] establishes modern LLMs.
- **2021 → today (AI for Science &amp; Agents):** Protein folding [@jumper2021alphafold], weather forecasting [@lam2023graphcast], and research agents [@novikov2025alphaevolve].

> **Lesson from History:** Many core ideas existed decades earlier; only compute and data made them viable in practice.
<!-- notes -->
Keep the chronology sharp: more than five decades separated 1956 from 2012, including two pronounced AI winters. Deep Blue (1997) relied on classical search with a hand-crafted evaluation function, not a neural learning model.
:::

Few contrasts make the difference between classical AI and modern Machine Learning more tangible than comparing **Deep Blue (1997)** with **AlphaGo (2016)**:

- **Deep Blue (Chess, 1997):** Deep Blue was not a learning system in the modern sense, but a highly specialized search computer [@campbell2002deepblue]. Engineers and chess grandmasters hand-coded an **evaluation function** that scored any chess position using fixed criteria such as piece values, pawn structure, board control, and king safety. On top of that function, an ultra-fast **tree search** (*alpha-beta search* [@knuth1975alphabeta] running on custom hardware) examined hundreds of millions of candidate move sequences per second to pick the highest-scoring move. The **strength** of this approach lies in its reliability and transparency when rules can be formalized cleanly; its decisive **weakness** is that the system cannot learn on its own and breaks down immediately once a task resists explicit scoring rules.
- **AlphaGo (Go, 2016):** In the board game Go, that classical strategy hits a brick wall. A 19×19 board holds more legal positions than there are atoms in the observable universe, and even world champions cannot translate their strategic intuition for influence and territory into rigid scoring formulas. David Silver's team therefore combined two deep neural networks with guided **Monte Carlo Tree Search (MCTS)** (originally introduced by Coulom [@coulom2006mcts] and extended with the UCT algorithm by Kocsis & Szepesvári [@kocsis2006uct]) and **Reinforcement Learning (RL)** [@silver2016alphago]: a *Policy Network* proposed promising next moves to narrow the vast search tree dramatically, while a *Value Network* estimated the win probability of entire board positions without hand-coded heuristics. Through millions of self-play games, AlphaGo developed independent mastery and played the famous **Move 37** (Figure 6) against world champion Lee Sedol: a stone that live commentators first mistook for a blunder, yet one that overturned centuries of Go orthodoxy and decided the game.

Even more consequential for science and society are breakthroughs beyond games:

- **Protein folding (AlphaFold):** Proteins are the molecular machinery behind nearly every biological process, and a protein's function depends directly on its three-dimensional shape. For over fifty years, predicting that 3D structure solely from the one-dimensional chain of amino acids stood as one of biology's hardest open problems: the number of theoretical ways a protein could fold is astronomical (*Levinthal's paradox*), while experimental lab measurements often took months or years. Early academic work already pointed the way using deep neural networks: in **2016, Vladimir Golkov, Daniel Cremers, and colleagues at TU Munich** demonstrated that *Convolutional Networks* applied to evolutionary co-evolution data can accurately predict spatial contacts inside folded proteins [@golkov2016protein]. **DeepMind** expanded this direction dramatically with **AlphaFold** [@jumper2021alphafold], combining evolutionary sequence comparisons (*Multiple Sequence Alignments*) with a specialized **Attention/Transformer architecture** (*Evoformer*) and geometric 3D structure modules to determine protein structures near experimental laboratory accuracy. You will learn these underlying building blocks step by step in [Lecture 07 (Neural Networks)](/en/07-neural-networks/), [Lecture 08 (Convolutional Neural Networks)](/en/08-computer-vision-cnn/), and [Lecture 10 (Attention & Transformers)](/en/10-sequences-transformers-llms/).
- **Weather forecasting beyond classical fluid equations (GraphCast):** Conventional weather models spend hours on supercomputers solving numerical approximations of atmospheric fluid dynamics (the Navier-Stokes equations). **GraphCast** instead trains a neural network directly on decades of global weather records, predicts hundreds of weather variables ten days ahead in **under one minute**, and outperforms the most accurate classical operational systems on 90% of 1,380 verification targets [@lam2023graphcast]. Machine Learning does not replace the underlying physics here, but it dramatically accelerates highly complex numerical simulations in practice.
- **Algorithmic and software agents (outlook):** Newer systems such as **AlphaEvolve** pair large language models with automated evaluators to iteratively improve data-center scheduling, hardware circuits, and open algorithmic problems (such as faster matrix multiplication algorithms or combinatorial bounds) [@novikov2025alphaevolve]. This opens an intriguing frontier for computer science and mathematics: while the major formal Millennium Prize Problems (such as the Riemann Hypothesis or the general existence and smoothness proof for the Navier-Stokes equations) remain unsolved, algorithmic agents increasingly help researchers discover new constructions, faster algorithms, and counterexamples systematically.

:::slides-and-book{minutes="1.5" subtitle="Paradigm Shift in Practice" title="AlphaGo “Move 37” (2016)"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/01-orig-alphago-move37.png" alt="Live broadcast of the 2016 Google DeepMind AlphaGo Challenge Match at Move 37 showing the stunned commentators" />
<span class="ml-caption">Figure 6: AlphaGo "Move 37": screenshot from the live broadcast (Google DeepMind Challenge Match, Game 2, March 10, 2016; commentators: Michael Redmond &amp; Chris Garlock; Scientific quotation, § 51 German Copyright Act / UrhG); architecture [@silver2016alphago].</span>
</div>

> **Turning Point:** Live commentators initially mistake Move 37 for a blunder; it overturns centuries of Go doctrine and decides the game [@silver2016alphago].
<!-- notes -->
Show Move 37 full-screen and describe the commentators' reaction: this makes it immediately clear that a learning system can discover strategies beyond human heuristics.
:::

:::slides-only{minutes="1.5" subtitle="Paradigm Shift in Practice"}
### From Games to AI for Science
- **Deep Blue (1997):** Hand-coded evaluation logic + alpha-beta search [@knuth1975alphabeta; @campbell2002deepblue] (no learning).
- **AlphaGo (2016):** Policy/Value networks + MCTS [@coulom2006mcts; @kocsis2006uct] + RL master Go [@silver2016alphago].
- **Protein folding:** Early foundations by Golkov &amp; Cremers (2016) [@golkov2016protein]; lab-grade breakthrough with **AlphaFold** (2021) [@jumper2021alphafold].
- **GraphCast (2023):** 10-day weather forecast in &lt; 1 minute instead of classical supercomputers [@lam2023graphcast].

> **Stay Grounded:** ML accelerates complex simulations and data-driven discovery, but it does not replace formal mathematical proofs.
<!-- notes -->
For protein folding, explicitly highlight that Daniel Cremers' group in Munich (Golkov et al., NIPS 2016) already applied Deep Learning to co-evolution data in 2016, and AlphaFold brought this to laboratory accuracy in 2021 using Transformer building blocks (Lecture 10).
:::

### The Three Paradigms of Machine Learning

Every method you will learn over the next twelve weeks belongs to one of three core paradigms. In the literature, the collected input data (features such as study hours or pixel values) is written concisely as **$X$**, and the target value we want to predict (such as exam outcome or house price) as **$y$**. Depending on what kind of feedback is available, you choose a different learning paradigm:

:::slides-and-book{minutes="3" subtitle="Map of the Course"}
#### The Three Paradigms of Machine Learning at a Glance

| Paradigm | What is available? | Typical question | Weeks in course |
|---|---|---|---|
| **Unsupervised Learning** | Only inputs $X$, no target labels | What groups, outliers, or similarities exist in the data? | Week 3 |
| **Supervised Learning** | Inputs $X$ + target labels $y$ | What price, class, or diagnosis applies to a new case? | Weeks 4–8 |
| **Reinforcement Learning** | Environment, actions & delayed reward | Which action strategy maximizes long-term success? | Week 13 |

> **Orientation:** Generative AI (Weeks 10–12) combines self-supervised pre-training (such as predicting the next word) with Reinforcement Learning.
<!-- notes -->
This table serves as a mental compass for the entire semester. Briefly explain what X (inputs) and y (target output) stand for so the notation feels natural from day one.
:::

:::slides-only{layout="section" minutes="0.5"}
# Foundational Pillars & Infrastructure
## Algorithms, Compute, Data, People & the Cloud
:::

### The Four Foundational Pillars of Modern AI

If key mathematical ideas behind neural networks were already known in the 1980s and 1990s, why is the practical breakthrough happening only now? Because Machine Learning works at scale only when **four foundational pillars** come together at the same time:

:::slides-and-book{minutes="3" subtitle="The Foundation"}
#### Four Foundational Pillars of Machine Learning
<div class="cols">
<div class="card">
<strong>1. Algorithms</strong><br/>
Learning methods ranging from linear models and decision trees through vision networks (CNNs) to language models (Transformers).
</div>
<div class="card">
<strong>2. Compute</strong><br/>
Exponential hardware growth since Lilienfeld (1925) &amp; Bell Labs (1947), plus massively parallel GPUs and dedicated AI chips (TPUs).
</div>
<div class="card">
<strong>3. Data</strong><br/>
Billions of digitized texts, images, transactions, and sensor streams serving as training fuel.
</div>
<div class="card">
<strong>4. People</strong><br/>
Domain expertise, interdisciplinary teams, critical evaluation, and responsible governance.
</div>
</div>

> **Without any one of these four pillars, an AI project fails:** The best architecture achieves nothing without clean data, adequate compute, and knowledgeable people.
<!-- notes -->
Introduce the 4 pillars briefly, then make compute, data, and people concrete one by one.
:::

#### Pillars 1 & 2: Algorithms Meet Exponential Compute

The history of modern computing hardware starts well before 1947: as early as **1925/1926, Julius Edgar Lilienfeld invented** the principle of the field-effect transistor and filed patents for it, though the semiconductor materials of his day did not yet allow practical manufacturing. Only in **1947/48** did Bell Labs (John Bardeen, Walter Brattain, and William Shockley) build the first working **point-contact transistor**. From that single switch to today's chips unfolded a trajectory of growth that routinely overwhelms human intuition (Figure 7): under **Moore's Law**, the number of transistors per microchip doubled roughly every two years for decades. While an Intel 4004 in 1971 held around 2,300 transistors, a modern laptop processor like the Apple M4 integrates roughly 28 billion transistors (for comparison: Apple M5 ~28 billion, Apple M6 ~46 billion transistors), and specialized AI accelerators such as NVIDIA Blackwell pack over 200 billion transistors onto a single dual-die module (two tightly coupled silicon dies).

:::slides-and-book{minutes="3" subtitle="Pillar: Compute"}
#### From Lilienfeld (1925) & 1 Transistor (1947) to 208B (2024)
<div class="ml-cols-3">
<div class="ml-img-card">
<img src="/figures/01-orig-transistor-1947.jpeg" alt="Replica of the first point-contact transistor built at Bell Labs in 1947" />
<span><strong>1925 / 1947 (Bell Labs):</strong> Principle invented by J. E. Lilienfeld (1925); first working replica at Bell Labs (1947).</span>
</div>
<div class="ml-img-card">
<img src="/figures/01-orig-apple-m4.jpeg" alt="Die micrograph of the Apple M4 processor showing CPU, GPU, and NPU regions" />
<span><strong>2024 (Apple M4; TechInsights):</strong> ~28B transistors with dedicated GPU &amp; NPU.</span>
</div>
<div class="ml-img-card">
<img src="/figures/01-orig-nvidia-blackwell.jpeg" alt="NVIDIA Blackwell dual-die AI accelerator module presented by Jensen Huang" />
<span><strong>2024/25 (NVIDIA Blackwell):</strong> ~208B transistors per dual-die module for AI training.</span>
</div>
</div>

*Figure 7: Evolution of compute from the first point-contact transistor (Bell Labs) through modern laptop chips (Apple M4) to AI accelerators (NVIDIA Blackwell; Scientific quotation, § 51 German Copyright Act / UrhG).*

> **Why GPUs instead of CPUs?** CPUs tackle a few complex tasks sequentially; GPUs execute thousands of matrix multiplications simultaneously.
<!-- notes -->
Explicitly credit Julius Edgar Lilienfeld (1925/26) as the original inventor of the transistor principle and frame 1947 (Bell Labs) as the first working point-contact transistor. Then illustrate CPU vs. GPU with the analogy of a few complex all-rounders vs. thousands of parallel compute cores.
:::

**Why GPUs instead of ordinary CPUs?** A conventional **CPU** (*Central Processing Unit*) contains relatively few, highly complex cores (often 8 to 16 in a laptop). It is engineered to execute diverse, heavily branched tasks one after another at top speed: the operating system, web browser, database queries, and office applications (like a handful of master chefs who can prepare any intricate recipe). A **GPU** (*Graphics Processing Unit*) follows the opposite design philosophy: it packs **thousands of simpler compute cores** that perform the exact same arithmetic operation on thousands of numbers in parallel (like a commercial kitchen with a thousand helpers peeling potatoes at the same time). This architecture originally evolved to render millions of pixels in 3D video games. Mathematically, both 3D graphics rendering (coordinate transforms and shading) and training deep neural networks rely on the same massively parallel multiplications and additions of large numerical tables (**matrix multiplications**). That is why a modern GPU often trains a neural network ten to a hundred times faster than an ordinary CPU.

:::slides-and-book{minutes="3" subtitle="Exponential Growth"}
#### Moore's Law: Doubling Every Two Years

![Our World in Data chart of Moore's Law: logarithmic rise in microchip transistor counts from 1970 to 2020](/figures/01-orig-moores-law-owid.png)

*Figure 8: Moore's Law (Source: Hannah Ritchie & Max Roser, Our World in Data, CC-BY license).*

> **Note the Logarithmic Scale:** Each factor-of-10 step multiplies compute capacity tenfold and drives down the price per operation dramatically.
<!-- notes -->
Make sure to explain the logarithmic Y-axis! Each major grid step means 10x more transistors on the same chip: both a leap in capability (models that once took years now run in minutes) and a massive drop in price per operation.
:::

**What the logarithmic scale means for capability and price:** On an ordinary (linear) axis, the chips of the 1970s would not even be a single pixel tall beside today's processors. On the **logarithmic Y-axis** of Figure 8, every major vertical step marks a **factor of 10** (from 1,000 to 10,000, to 100,000, to 1 million, and so on). In practice, this has two massive consequences. First, **compute capability** explodes: a neural network that would have run for years on 1990 mainframes now trains in minutes, making entirely new classes of models testable for the first time. Second, the **cost per arithmetic operation** drops by many orders of magnitude over the decades: a midrange smartphone today delivers multiples of the computing power of multimillion-dollar supercomputers from the 1980s, at a tiny fraction of the purchase price, physical footprint, and power draw.

#### Pillar 3: Data and Why Volume Alone Is Not Enough

Alongside compute, the volume of globally available data grew exponentially through the web, smartphones, and sensors. Back in 2001, Michele Banko and Eric Brill showed in a classic natural language processing study that the accuracy of very different learning algorithms jumped dramatically as training data scaled from one million to one billion words [@banko2001]. Pedro Domingos captured that lesson concisely in his widely cited 2012 survey article [@domingos2012]:

> "As a rule of thumb, a dumb algorithm with lots and lots of data beats a clever one with modest amounts of it." (P. Domingos, 2012, p. 85 [@domingos2012])

At the same time, real-world practice adds a vital caveat: **more data often beats cleverer algorithms, but cleaner, better data beats sheer data volume.** Biased, outdated, or corrupted data merely produces wrong models faster and more consistently.

Economically, this abundance of data reshaped entire industries: major digital platforms for mobility, lodging, commerce, and media often own no vehicles, hotels, or warehouses of their own. Their core competitive advantage lies in systematically capturing interaction data, preparing it through reliable data pipelines (*Extract, Transform, Load*, or ETL), and turning it into better recommendations, pricing, and services. Because digital software, unlike physical goods, has near-zero marginal cost per additional user, data-driven platforms scale extraordinarily fast.

:::slides-only{minutes="3" subtitle="Pillar: Data"}
### Data: Why Major Platforms Are Data Companies Today
- **Empirical finding:** 1,000 times more data often beats more complex algorithms trained on small datasets [@banko2001].
- **Pedro Domingos (2012):** *"As a rule of thumb, a dumb algorithm with lots and lots of data beats a clever one with modest amounts of it."* [@domingos2012]
- **Platform economics:** Global mobility, lodging, and media platforms own little physical inventory, yet control the data logic.
- **Caveat:** Quantity never replaces quality (we cover data preparation in depth in Lecture 2).

> **Key Takeaway:** Data is the fuel, but data quality determines whether a model generalizes reliably.
<!-- notes -->
Frame the verified Domingos quote and tie it directly to Banko & Brill (2001). Important: do not stop at "more data = always better"; add the data-quality warning right away.
:::

#### Pillar 4: People and Organizations

The most common reason AI initiatives fail does not sit in the code, but in the fourth pillar: **people**. A model knows neither which problem actually needs solving nor which real-world side effects are unacceptable. Successful projects require interdisciplinary teams in which domain specialists (for example in medicine, psychology, business, or law) work closely alongside data scientists and software engineers, question outdated workflows critically, and establish clear accountability.

:::slides-only{minutes="3" subtitle="Pillar: People"}
### People: The Often Underestimated Bottleneck
- **Domain knowledge:** Algorithms detect correlations, but understand neither context nor the purpose of a question.
- **Interdisciplinary teams:** Business units, data analytics, engineering, ethics, and legal teams must decide together.
- **Culture & literacy:** Organizational silos, rigid workflows, and low data literacy stall projects more than missing GPUs.
- **Accountability:** Humans remain responsible for how and where a model is deployed (Lecture 9).

> **Core Message:** AI does not replace critical thinking; it makes rigorous domain judgment even more valuable.
<!-- notes -->
Connect briefly to the different majors represented in the room: this is precisely why the audience here goes well beyond computer science students.
:::

### Why Modern AI Runs in the Cloud (and When On-Premises Servers Win)

For the hands-on exercises in this course, your regular laptop or a free browser notebook is completely sufficient. In industrial practice, however, a single machine quickly hits three walls: **storage capacity** (terabytes to petabytes of training data; one petabyte equals one million gigabytes, or roughly two thousand full laptop drives), **extreme compute demand during training** (hundreds to thousands of GPUs running for days or weeks), and a **highly bursty workload profile**. Once initial training finishes, ongoing operation, known as **inference**, rarely requires the same massive compute capacity.

That is the economic core of **cloud computing** (via major providers such as Amazon Web Services, Microsoft Azure, or Google Cloud): instead of buying and maintaining private data centers sized for rare peak loads, teams rent compute and storage on demand. **A concrete cost example puts the scale in perspective:** buying a single enterprise AI server with eight high-end GPUs easily costs **€250,000 to €400,000** upfront (plus power, cooling, data-center space, and operations staff). A research group or startup that trains a custom model for twenty hours on that exact class of server in the cloud typically pays only **a few hundred euros** instead of a quarter-million in fixed capital expense. Cloud platforms also provide managed ML services and automated model pipelines (**AutoML**) that offload repetitive infrastructure work.

**Practical trade-offs:** Cloud computing is still not an automatic winner in every scenario. Organizations handling strictly regulated data (such as clinical patient records under GDPR), wanting to avoid recurring data-transfer charges (*egress fees*), or wary of heavy dependence on a single provider (*vendor lock-in*) are often better served by owned or hybrid infrastructure (*on-premises*). The economics also flip under continuous full utilization: if an enterprise GPU server runs 24/7 at full load, annual cloud rental fees often match the hardware purchase price, so owned servers pay for themselves in roughly one to two years. How to monitor and maintain production models afterward is covered in [Lecture 06 (Machine Learning Operations, MLOps)](/en/06-model-evaluation/) and, for autonomous agents, in [Lecture 12 (Agentic AI at Scale)](/en/12-agentic-ai/).

:::slides-only{minutes="3" subtitle="Infrastructure in Practice"}
### Why Modern AI Runs in the Cloud
- **Compute peaks:** Training large models demands huge GPU clusters, often only temporarily.
- **Concrete cost example:** Buying an 8-GPU server costs ~**€250,000–400,000** (+ power/ops) vs. **a few hundred euros** in cloud rent for a 20-hour training run.
- **Level playing field:** Startups and universities access modern GPU clusters (AWS, Azure, Google Cloud) without multimillion-euro upfront capital.
- **When on-premises wins:** Strictly regulated data (GDPR/clinical), *vendor lock-in*, or 24/7 full utilization (break-even often in 1–2 years).

> **Course Bridge:** Classical ML operations (MLOps) follow in Lecture 06; production agent stacks (Agentic AI at Scale) in Lecture 12.
<!-- notes -->
The cost comparison (€250k–400k upfront plus ops vs. a few hundred euros for hourly rent) makes it immediately clear why cloud computing wins for experimentation, whereas owned clusters regain the edge under 24/7 full utilization.
:::

### Common Systematic Challenges (and First Countermeasures)

Before training your first model, you should recognize four systematic failure modes that derail ML projects regardless of the algorithm:

1. **Data quality beats model complexity (*garbage in, garbage out*):** Missing values, inconsistent units, or biased samples cause even the latest model to draw wrong conclusions. *Countermeasure:* Systematic **Exploratory Data Analysis (EDA)** and quality checks before any model training ([Lecture 02](/en/02-data-science-fundamentals/)).
2. **Memorization instead of compression (overfitting):** A very complex model can reproduce training data perfectly by memorizing random noise, only to fail on new data. *Countermeasure:* Strict separation of training and test data, plus simple baselines as a benchmark ([Lecture 04](/en/04-supervised-learning-regression/) and [Lecture 06](/en/06-model-evaluation/)).
3. **Correlation is not causation:** Machine Learning uncovers statistical associations, not cause-and-effect chains. The fact that ice-cream sales and sunburns rise together does not mean eating ice cream causes sunburn. Even **Explainable AI (XAI)** methods only reveal which features a model relies on; they do not prove causality. *Countermeasure:* Domain expertise and controlled experiments instead of blindly interpreting model weights ([Lecture 02](/en/02-data-science-fundamentals/) and [Lecture 09](/en/09-explainable-ai-fairness/)).
4. **Infrastructure, latency, and cost reality:** A model that reaches 95% accuracy in a notebook but takes three seconds of response time (**latency**) per request or racks up millions in cloud bills is unusable in a real-time app. *Countermeasure:* Early load and cost estimation plus multi-stage system architectures (see the Case Study below, as well as [Lecture 06](/en/06-model-evaluation/) & [Lecture 12](/en/12-agentic-ai/)).

:::slides-only{minutes="4" subtitle="Critical Perspective"}
### Four Typical Systematic Challenges in ML
- **Data quality (*garbage in, garbage out*):** Flawed data ruins any model → *Countermeasure:* Exploratory Data Analysis (EDA, Lecture 02).
- **Overfitting:** Model memorizes noise instead of structure → *Countermeasure:* Evaluation on unseen data (Lecture 06).
- **Correlation ≠ causation:** Predictive power proves no causal link → *Countermeasure:* Domain expertise & experiments (Lectures 02 & 09).
- **Scale, latency & cost:** Notebook success ≠ production readiness → *Countermeasure:* Multi-stage architecture (Case Study, MLOps Lecture 06 & Agentic AI Lecture 12).

> **Rule of Thumb:** A clear grasp of a model's limits is more valuable than chasing another decimal place blindly.
<!-- notes -->
These 4 points bridge directly to the most important critical chapters of the semester (Lectures 2, 6, 9, 12). Key point on item 3: even XAI reveals only model correlations, not causality; establishing cause and effect requires experiments and domain knowledge.
:::

:::vertiefung{title="Scaling Laws (Chinchilla & Falcon) & Compression as a Learning Principle"}
The finding by Banko & Brill [@banko2001] and Domingos [@domingos2012] that data volume and compute drive performance has been measured systematically for modern neural language models. In the widely cited *Chinchilla* study, Hoffmann et al. trained over 400 language models ranging from 70 million to over 16 billion parameters on 5 to 500 billion tokens [@hoffmann2022chinchilla].

Their central result overturned the prevailing trend of making models ever larger without scaling training data in tandem: for a fixed compute budget $C$, the number of model parameters $N$ and the number of training tokens $D$ should **scale equally** (whenever you double model size $N$, you should also double token count $D$) [@hoffmann2022chinchilla]. A compute-optimal 70-billion-parameter model (*Chinchilla*), trained with the **same compute budget as Gopher (280B parameters)** but on four times as many tokens, outperformed Gopher, GPT-3 (175B), and even larger models, while dramatically cutting inference costs [@hoffmann2022chinchilla].

**Data quality beats raw volume (Falcon & RefinedWeb):** Shortly afterward, Penedo et al. and Almazrouei et al. demonstrated with the **Falcon** model family that beyond the balance of model size and token count, **rigorous filtering, deduplication, and data curation** matter decisively [@penedo2023refinedweb; @almazrouei2023falcon]. Trained on the carefully cleaned web corpus **RefinedWeb** (paired with a small fraction of curated data), the considerably smaller **Falcon-40B** (trained on 1 trillion tokens) matched or outperformed larger models including **LLaMA-65B**, **PaLM-62B**, **Chinchilla (70B)**, and **GPT-3 (175B)**, using only about **75% of GPT-3's training compute budget**, **40% of Chinchilla's**, and **80% of PaLM-62B's** [@penedo2023refinedweb; @almazrouei2023falcon].

Both findings reinforce our course thesis directly: an oversized model trained on too little or noisy data has too much spare capacity (weak compression, high overfitting risk); only the right balance of model capacity, data volume, and high data quality enforces generalizing compression. Jürgen Schmidhuber stated this compression principle even more broadly for learning, science, and discovery: "In particular, we reject the traditional Boltzmann / Shannon notion of surprise, and demonstrate that both science and art can be regarded as by-products of the desire to create / discover more data that is compressible in hitherto unknown ways" (J. Schmidhuber, 2009, p. 4 [@schmidhuber2009compression]).
:::

---

## Case Study: How Are Data- and ML-Intensive Systems Built? (Instagram & YouTube)

*Level 2: Applied Practice*

:::slides-only{layout="section" minutes="0.5"}
# Case Study
## Step-by-Step Design of a Data & ML System (Instagram & YouTube)
:::

### What Is System Design, and Why Follow Six Steps?

In the weeks ahead, we will mostly work with compact, ready-made datasets. To understand **where** real-world billion-row datasets come from, why cloud infrastructure is indispensable, and **how** almost every topic in this course interlocks inside a single everyday app, we use **System Design** for **data-intensive distributed systems** (cf. Kleppmann [@kleppmann2017]).

Across major technology companies, a structured **six-step framework** has become standard practice for designing platforms at this scale (for instance following Alex Xu, *System Design Interview: An Insider's Guide* [@xu2020systemdesign]):

1. **Requirements Clarification:** Separate functional requirements (what the system must do, including personalized recommendations) from non-functional requirements (scalability, availability, latency, consistency).
2. **Back-of-the-Envelope Estimation:** Rough order-of-magnitude calculations for user counts, queries per second (QPS), storage needs, and network bandwidth; they immediately reveal whether a single server suffices or whether global data centers and multi-stage ML filters are required.
3. **System Interface / API Design:** Define the core endpoints (such as REST or GraphQL) along with input and output parameters. In data-driven products, these interaction APIs determine exactly which behavioral signals (clicks, likes, dwell time) will later become training data for ML models.
4. **Data Model & Storage:** Define core entities and access patterns, then pick matching storage technologies (SQL vs. NoSQL, object storage, and for ML additionally feature stores and embedding indexes).
5. **High-Level Design:** Sketch an architecture diagram showing the major components (clients, servers, media storage, databases) and data flow to make core logic explicit and expose bottlenecks.
6. **Deep Dive & Bottlenecks:** Examine critical components in depth (such as sharding, replication, caching strategies, asynchronous processing via message queues, and CDNs) and justify architectural trade-offs [@kleppmann2017]. For AI platforms, this deep dive tackles two tightly linked bottlenecks: **Deep Dive A** resolves infrastructure and scaling bottlenecks in the cloud, while **Deep Dive B** embeds the multi-stage **ML layer** under strict latency budgets.

This structured workflow prevents costly architectural mistakes and establishes a shared vocabulary across product teams, software engineering, and data science. We now apply these exact six steps first to **Instagram** [@meta2023instagram] and then in parallel to **YouTube** [@covington2016youtube].

:::slides-only{minutes="3" subtitle="Case Study · Methodology"}
### What Is System Design? The 6-Step Framework
- **Why System Design?** Systematic blueprint for large software and data systems: clarify architecture, scale, latency, and cost before writing code [@xu2020systemdesign; @kleppmann2017].
- **The 6 steps of System Design (after A. Xu [@xu2020systemdesign]):**
  - **1.** Clarify requirements · **2.** Capacity estimation · **3.** Define APIs
  - **4.** Data model &amp; storage · **5.** High-level design · **6.** Deep dive &amp; bottlenecks
- **Where does ML enter?** Requirements &amp; latency (1–2), feedback signals (3), feature/embedding stores (4), and multi-stage ML pipeline as a bottleneck solution (6).

> **Guiding Principle:** Sound architecture justifies every component from concrete requirements, load numbers, and explicit trade-offs.
<!-- notes -->
Clearly distinguish the step-by-step framework of Alex Xu (System Design Interview) from Kleppmann (foundations of distributed data systems). Emphasize that ML is not bolted on as an afterthought; it shapes requirements, APIs, data storage, and above all its own bottleneck deep dive in Step 6.
:::

### Part A: Instagram Step by Step

#### Step 1: Requirements Clarification

Functionally, Instagram's core can be captured in a few requirements: upload photos and videos, view, like, and comment on content, follow accounts, and serve a **personalized feed and Explore section** (this is where the central ML requirement enters). What truly drives the system architecture are the **non-functional requirements**: high global availability, very low wait times (latency under a few hundred milliseconds, including ML ranking!), and high durability so uploaded content is never lost [@xu2020systemdesign; @kleppmann2017].

#### Step 2: Back-of-the-Envelope Estimation

A quick capacity estimate makes clear why a single server would collapse in seconds and why no single massive neural network can score billions of posts live:
- **Write load (uploads):** Suppose a global platform with over one billion active users receives roughly **100 million** uploaded photos per day averaging **300 KB** each. That already amounts to **30 terabytes (TB) per day** (roughly **350 MB per second** on average, and multiples of that during peak hours) and over **10 petabytes per year** of new image data alone.
- **Read load (feed views):** Content is viewed far more often than it is created. With **1 billion** active users each viewing an average of **10 images per day** at **300 KB**, image delivery alone generates **3 petabytes (PB) per day**, or roughly **35 gigabytes per second**.

:::slides-only{minutes="3" subtitle="Case Study Instagram · Steps 1 & 2"}
### Requirements & Capacity Estimation (Instagram)
- **Functional:** Upload photos/videos, view, like, comment, follow, **personalized feed (ML)**
- **Non-functional:** High availability, low latency (&lt; 200 ms incl. ML ranking), zero data loss [@xu2020systemdesign; @kleppmann2017]
- **Write load (uploads):** 100M/day × 300 KB = **30 TB/day** (~350 MB/s, &gt; 10 PB/year)
- **Read load (feed views):** 1B users × 10 images/day × 300 KB = **3 PB/day** (~35 GB/s)

> **Takeaway:** Read load exceeds write load by a factor of 100, so both paths must scale independently.
<!-- notes -->
Have students verify the back-of-the-envelope numbers briefly! Emphasize that these initial assumptions are refined continuously, yet they immediately establish the order of magnitude (TB vs. PB).
:::

:::vertiefung{title="Working Through the Back-of-the-Envelope Capacity Estimate"}
Back-of-the-envelope estimates are standard engineering craft when designing data-intensive systems [@xu2020systemdesign]. The key is clean arithmetic with powers of ten (1 day has 86,400 seconds, or $\approx 8.64 \cdot 10^4\,\text{s}$; $1\,\text{KB} \approx 10^3\,\text{B}$, $1\,\text{TB} = 10^{12}\,\text{B}$, $1\,\text{PB} = 10^{15}\,\text{B}$):

$$
\begin{aligned}
\text{Write load (100M uploads/day)} &= 10^8 \cdot 3 \cdot 10^5\,\text{B} = 3 \cdot 10^{13}\,\text{B/day} = 30\,\text{TB/day} \\
\text{Average write rate} &= \frac{3 \cdot 10^{13}\,\text{B}}{8.64 \cdot 10^4\,\text{s}} \approx 347\,\text{MB/s}
\end{aligned}
$$

$$
\begin{aligned}
\text{Read load (1B users} \times \text{10 images/day)} &= 10^9 \cdot 10 \cdot 3 \cdot 10^5\,\text{B} = 3 \cdot 10^{15}\,\text{B/day} = 3\,\text{PB/day} \\
\text{Average read rate} &= \frac{3 \cdot 10^{15}\,\text{B}}{8.64 \cdot 10^4\,\text{s}} \approx 34.7\,\text{GB/s}
\end{aligned}
$$

Notice the **1 : 100** write-to-read ratio. That asymmetry forces architecturally separate write and read paths, aggressive caches, global Content Delivery Networks (CDNs), and write-optimized databases backed by dedicated read replicas [@kleppmann2017].
:::

#### Step 3: System Interface / API Design

Before drawing servers and networks, Step 3 specifies the application programming interfaces (**APIs**) between the client app and the backend [@xu2020systemdesign]:
- **Write endpoints (`POST`):** `UploadImage(userID, image, caption, location, tags)`, `LikeImage(userID, photoID)`, `Comment(userID, photoID, text)`, and `FollowUser(userID, otherUserID)`.
- **Read endpoints (`GET`):** `ViewImage(userID, photoID)`, `GetFeed(userID)`, and `GetAdverts(userID)`.
- **ML perspective:** These interaction APIs (clicks, likes, dwell time, "See less") generate the training and feedback signals that power recommendation models downstream.

#### Step 4: Data Model & Storage

Building on those interfaces, Step 4 defines the core entities and selects appropriate storage systems [@xu2020systemdesign; @kleppmann2017]:
- **Entities:** `User` (UserID, Name, Location, LastActive), `Photos` (PhotoID, UserID, StoragePath, Caption, Tags), `Follower` (graph of who follows whom), and interaction logs.
- **Storage choice:** Large unstructured image and video files belong in **Object Storage** (such as S3 or GCS); metadata and the social graph live in **SQL or NoSQL databases** depending on consistency and scaling needs.
- **ML storage:** Alongside these, **Feature Stores** and **Embedding Indexes** keep compact numerical vectors for posts and user profiles ready for fast similarity search.

:::slides-only{minutes="3" subtitle="Case Study Instagram · Steps 3 & 4"}
### Interfaces (APIs), Data Model & Storage
<div class="ml-cols">
<div class="ml-card">
<strong>Step 3: Interfaces (APIs)</strong>
<ul>
<li><strong>POST (Write):</strong> <code>UploadImage</code>, <code>LikeImage</code>, <code>Comment</code>, <code>FollowUser</code></li>
<li><strong>GET (Read):</strong> <code>ViewImage</code>, <code>GetFeed</code>, <code>GetAdverts</code></li>
<li><strong>ML signals:</strong> Interactions (likes, dwell time, "See less") produce training labels.</li>
</ul>
</div>
<div class="ml-card">
<strong>Step 4: Data Model &amp; Storage</strong>
<ul>
<li><strong>Entities:</strong> <code>User</code>, <code>Photos</code>, <code>Follower</code>, interaction logs</li>
<li><strong>Storage choice:</strong> Object storage (media) + SQL/NoSQL (metadata &amp; graph) [@kleppmann2017]</li>
<li><strong>ML storage:</strong> Feature store &amp; embedding index for fast vector search.</li>
</ul>
</div>
</div>

> **Practical Note:** APIs and data models are not mere backend plumbing: without clean interaction logging, ML models lack training data later.
<!-- notes -->
Briefly ask the room: what additional signals (such as dwell time, device type, time of day, or "See less") should the API log directly to improve feeds and ad ranking with ML?
:::

#### Step 5: High-Level Design

An initial architecture connects the mobile app to a single central web server that stores photos in one media store and metadata in one database (Figure 9). Under light traffic, this high-level design works fine. At global scale, however, it creates three severe **bottlenecks** (highlighted in red in Figure 9): a single web server becomes a *Single Point of Failure*, serving photos worldwide from one data center causes high latency, and concurrent reads and writes contend for the same database; moreover, without an ML layer, the feed remains an unsorted chronological list.

:::slides-and-book{minutes="3" subtitle="Case Study Instagram · Step 5" title="Step 5: High-Level Design and Its Bottlenecks"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/en/01-instagram-step4-grob.drawio.svg" alt="Instagram Step 5: High-level design with smartphone users, a single central server, one image store, and one database plus three bottlenecks marked in red" />
<span class="ml-caption">Figure 9: Single-server high-level design highlighting its three core bottlenecks (Own illustration adapted from Xu [@xu2020systemdesign] and Kleppmann [@kleppmann2017]).</span>
</div>

> **Why We Must Go Further:** The high-level design clarifies the data flow, yet breaks down immediately under 3 PB/day of read load.
<!-- notes -->
Call out the three red bottlenecks explicitly: (1) a single server as a single point of failure, (2) no CDN for global media delivery, (3) read/write contention on the same database. Only then do students see why Step 6 needs all of those building blocks!
:::

#### Step 6: Deep Dive & Bottlenecks

In the sixth step, we drill into the critical bottlenecks from the high-level design and justify each architectural trade-off [@xu2020systemdesign; @kleppmann2017]. On a modern AI platform like Instagram, this deep dive spans two tightly coupled layers:

**Deep Dive A (Resolving infrastructure and scaling bottlenecks: Cloud Design):** To eliminate all three infrastructure bottlenecks, the scalable cloud design cleanly separates the **write path and read path** and distributes traffic worldwide (Figure 10) [@kleppmann2017]:
- **Load Balancer & globally distributed servers:** Spread incoming requests evenly and autoscale during traffic spikes.
- **Message Queue:** Decouples the write path. When millions of users post simultaneously, upload post-processing and storage run asynchronously in the background without slowing down the app.
- **Object Storage & CDN (Content Delivery Network):** Store large media files and cache popular images geographically close to users.
- **Database Sharding, Read Replicas & Cache:** Separate write-optimized storage (NoSQL/sharding) from ultra-fast reads served through caches and read replicas.

:::slides-and-book{minutes="3" subtitle="Case Study Instagram · Step 6 (Deep Dive A)" title="Step 6 (Deep Dive A): Scalable Cloud Design"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/en/01-instagram-step5-skalierbar.drawio.svg" alt="Instagram Step 6 Deep Dive A: Scalable cloud architecture with load balancer, separated write and read paths, queue, CDN, NoSQL, read replicas, and cache" />
<span class="ml-caption">Figure 10: Scalable cloud design with cleanly separated write and read paths (Own illustration).</span>
</div>

> **Checkpoint:** Infrastructure now scales to billions of users. Without ML, however, the feed is still just an unsorted chronological list!
<!-- notes -->
Explain each new component directly as the answer to one of the three bottlenecks from Step 5. Then build the key bridge to Deep Dive B: infrastructure alone still does not decide WHICH 20 posts a user sees.
:::

**Deep Dive B (Resolving personalization and latency bottlenecks with ML: 4-Stage ML Layer):** Sitting right on top of that scalable cloud foundation is the actual intelligence of modern platforms (Figure 11). Immediately upon upload, computer vision models inspect every photo automatically for policy violations (moderation) and compute compact numerical vectors (**embeddings**) capturing image content. On the read path, a multi-stage recommendation pipeline then distills billions of posts into a personalized feed in milliseconds (while a parallel ad-ranking stack selects matching advertisements).

Why does Instagram not simply run one single, ultra-accurate neural network across all billions of posts? Because compute time scales linearly with the number of items scored, turning every feed refresh into minutes instead of milliseconds. Meta Engineering solves this trade-off with a **four-stage funnel** [@meta2023instagram]:

:::slides-and-book{minutes="3" subtitle="Case Study Instagram · Step 6 (Deep Dive B)" title="Step 6 (Deep Dive B): Cloud System + ML Layer"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/en/01-instagram-ml-architektur.drawio.svg" alt="Instagram Step 6 Deep Dive B: Distributed cloud infrastructure combined with Meta's 4-stage ML recommendation architecture" />
<span class="ml-caption">Figure 11: End-to-end system combining the cloud data path (blue) and the 4-stage ML layer (emerald; Own illustration adapted from Vorotilov &amp; Shugaepov [@meta2023instagram]).</span>
</div>

> **Preview of the Full Semester:** Image classification/moderation (Lecture 08), embeddings & retrieval (Lectures 03/11), ranking (Lectures 05/07), and fairness/safety (Lecture 09) all interlock here [@meta2023instagram].
<!-- notes -->
Now the whole picture comes together: blue is our scalable data system from Deep Dive A, and emerald green highlights exactly where ML models act along the upload and read paths. On the next slide we break down the specific ML models one by one.
:::

In detail, the four stages operate like a progressively finer filter [@meta2023instagram]:

1. **Stage 1: Retrieval (billions → hundreds/thousands):** Multiple candidate generators, notably a **Two-Tower Neural Network** (one tower compresses user profiles into a compact list of numbers, an **embedding**, while the other compresses posts into a matching vector), scan billions of items in milliseconds via **Approximate Nearest Neighbors (ANN)** search. You will study this embedding principle in [Lecture 03](/en/03-unsupervised-learning/) using Spotify (and for document retrieval in [Lecture 11](/en/11-generative-ai-in-practice/)).
2. **Stage 2: First-Stage Ranking (thousands → top ~100):** A lightweight Two-Tower network backed by heavy caching pre-filters the candidates. It is trained to mimic the scoring behavior of the slower main model from Stage 3 (**model distillation**).
3. **Stage 3: Second-Stage Ranking (top ~100 → value score):** Only on this small shortlist does a compute-intensive **Multi-Task Multi-Label (MTML)** network evaluate fine-grained user-post interaction features. It predicts several probabilities $P(\dots)$ simultaneously (such as click, like, or "See less") and combines them through a product-configured **Expected Value Model** with weights $W$:
   $$\text{Expected Value} = W_{\text{click}} \cdot P(\text{Click}) + W_{\text{like}} \cdot P(\text{Like}) - W_{\text{see less}} \cdot P(\text{See less}) + \dots$$
4. **Stage 4: Final Reranking (top ~100 → finished feed):** Final filters remove or demote harmful content using **integrity scores** (automated risk estimates for spam or policy violations) and enforce product rules (such as creator diversity, so five posts from the same account do not appear back to back).

:::slides-only{minutes="4" subtitle="Case Study Instagram · ML in Detail"}
### Which ML Models Run Inside Instagram?
- **At upload (Computer Vision, Lecture 8):** Automated content moderation (spam, violence, copyright) and image/text **embeddings** (Lecture 3).
- **Stages 1 & 2 (Retrieval & Pre-filter):** Two-Tower networks + ANN search narrow billions of posts to the **top ~100** (distilled + cached) [@meta2023instagram].
- **Stage 3 (Main Ranking, Lectures 5 & 7):** MTML network predicts $P(\text{Click})$, $P(\text{Like})$, and $P(\text{See less})$ jointly in the *Expected Value Model* [@meta2023instagram].
- **Stage 4 (Final Reranking & Ads, Lecture 9):** Safety/integrity filters, creator diversity, and parallel ad ranking deliver the final feed in &lt; 200 ms.

> **Core Trade-off:** Fast, coarse compression first (retrieval); expensive precision only for the top ~100 (ranking).
<!-- notes -->
Briefly discuss the Expected Value Model formula: it shows directly how technical weights (positive W_click vs. penalty W_see_less) create real social and psychological outcomes (clickbait vs. user satisfaction)!
:::

**A critical look at the trade-off:** The Expected Value Model formula demonstrates vividly that ML architectures are never purely "neutral." If the product team sets $W_{\text{click}}$ very high and the penalty weight $W_{\text{see less}}$ too low, the model rewards sensationalist clickbait or polarizing content. Technical optimization and human value choices cannot be separated. We examine this tension in detail in [Lecture 09 (XAI, Bias & EU AI Act)](/en/09-explainable-ai-fairness/).

### Part B: Designing YouTube Step by Step

As a second case study, let us walk through YouTube (Figure 12, based on Google's classic architecture paper by Paul Covington, Jay Adams, and Emre Sargin [@covington2016youtube]).

#### Step 1: Requirements Clarification

Functionally, creators upload videos while viewers search, stream smoothly, subscribe to channels, and receive personalized homepage and "Up Next" recommendations. Non-functionally, stutter-free global streaming even on unstable mobile connections and recommendation latency under a hundred milliseconds are critical.

#### Step 2: Back-of-the-Envelope Estimation

The decisive contrast with Instagram is **file size**: instead of 300 KB per photo, a single video often runs **100 MB to several gigabytes** (300 to over 3,000 times larger). With hundreds of hours of new video uploaded every minute and over a billion hours watched per day, the read path demands massive streaming bandwidth in the tens to hundreds of terabits per second.

#### Step 3: System Interface / API Design

Beyond `UploadVideo` and `StreamSegment`, YouTube captures particularly rich **behavioral signals** as future ML training data: not just raw clicks, but above all actual **watch time**, search queries, channel subscriptions, device type, and drop-off points.

#### Step 4: Data Model & Storage

Raw and transcoded video segments reside in highly available **Object Storage**, while video metadata, channel subscriptions, and watch-time logs sit in distributed SQL/NoSQL databases alongside vector embeddings for the video corpus.

#### Step 5: High-Level Design

A single central server fails here even faster than with photos: a raw 4K video file cannot even play directly on a smartphone on a train, and one central data center would buckle immediately under global video streams.

#### Step 6: Deep Dive & Bottlenecks

- **Deep Dive A (Video infrastructure):** On the write path, an asynchronous **transcoding pipeline** (decoupled through message queues) automatically splits every uploaded video into short time segments across multiple resolutions (from 360p to 4K), allowing the player to adapt quality live to network conditions. On the read path, popular videos are cached on worldwide **edge servers of a video CDN** hosted close to users inside internet service providers.
- **Deep Dive B (ML layer after Covington et al. [@covington2016youtube]):** Right at upload, ML models check copyright (*Content ID*), generate automatic captions, and screen for policy violations. For personalized video recommendations, Google resolves the latency bottleneck with a **two-stage deep learning architecture** (Figure 12): *Stage 1 (Deep Candidate Generation)* narrows millions to billions of videos down to a few hundred candidates based on watch and search history (high *recall* in milliseconds); *Stage 2 (Deep Ranking)* scores those candidates finely and optimizes for **expected watch time** rather than raw clicks (which invite clickbait) [@covington2016youtube].

:::slides-and-book{minutes="4" subtitle="Case Study YouTube · Step-by-Step Design" title="Case Study YouTube: Video Infrastructure & ML"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/en/01-youtube-ml-architektur.drawio.svg" alt="YouTube system design and two-stage deep learning recommendation architecture" />
<span class="ml-caption">Figure 12: End-to-end YouTube system combining video transcoding, edge CDN, and two-stage ML recommendation (Own illustration adapted from Covington, Adams &amp; Sargin [@covington2016youtube]).</span>
</div>

> **Instagram vs. YouTube:** Video demands transcoding & edge streaming, yet the core ML pattern (*Coarse Filter → Precise Ranking*) is identical [@covington2016youtube; @meta2023instagram].
<!-- notes -->
Highlight the analogy to Instagram clearly: the exact same 6 System Design steps after Alex Xu, with two illuminating differences for YouTube: (1) media files 100–1,000x larger mandate transcoding into 360p–4K; (2) ranking optimizes for expected watch time instead of raw clicks to curb clickbait.
:::

---

## Summary

*Levels 1 to 2: Core Takeaways for Practice*

:::slides-only{layout="section" minutes="0.5"}
# Summary & Outlook
## Practical Checklist, Perspectives & Preview of Lecture 02
:::

### Practical Checklist: 5 Questions Before Any AI Project

Before proposing or evaluating a machine learning system in your studies, a term project, or your job, walk through these five questions:

1. **Do we actually need ML?** Would a clear rule or a simple data analysis do the job?
2. **How clean is the data?** Have volume, privacy, and potential biases been checked?
3. **How will we measure success?** Does the model generalize to *unseen* cases, and which errors are most costly?
4. **Can our infrastructure support operations?** Do latency, storage, and cloud costs fit the goal?
5. **Who owns operations long term?** How will we detect data drift and unintended side effects?

> **Compass:** A strong AI project never starts with the newest model; it starts with a sharp question and clean data.

:::slides-only{minutes="2" subtitle="Summary · Practical Checklist"}
### 5 Questions Before Any AI Project
1. **Do we need ML?** Would a deterministic rule or a clear chart suffice?
2. **How clean is the data?** Have quality, privacy, and biases been clarified?
3. **How do we measure success?** Does the model generalize to *unseen* cases, and which errors cost the most?
4. **Can infrastructure carry production?** Do latency, storage, and cloud costs fit the goal?
5. **Who owns production operations?** How will we detect data drift and side effects?

> **Compass:** A strong AI project never starts with the newest model; it starts with a sharp question and clean data.
<!-- notes -->
Summarize the five checklist questions briefly, then move to the final slide for the outlook and transition to Lecture 02.
:::

---

## Outlook

*Beyond Lecture Level & Preview of Next Week*

The boundaries of what data-driven compression can achieve are currently advancing in two directions. First, **AI for Science** is emerging as a new scientific instrument: beyond protein folding [@golkov2016protein; @jumper2021alphafold] and weather forecasting [@lam2023graphcast], ML models now accelerate materials discovery, medical imaging, and physical simulation. Second, AI systems are evolving from passive prediction or text tools into **autonomous algorithmic and software agents** that test hypotheses, write code, evaluate experiments, and iteratively refine complex software or mathematical algorithms [@novikov2025alphaevolve] ([Lecture 12](/en/12-agentic-ai/)).

In [Lecture 02 (Data Science Fundamentals)](/en/02-data-science-fundamentals/), we deliberately shift back to the starting line of every successful ML pipeline: before algorithms are allowed to learn, you as a human sit at the center. You will learn the structured data science workflow, inspect real datasets with **Exploratory Data Analysis (EDA)**, formulate and test sound hypotheses, spot misleading visualizations, and clean messy raw data properly for downstream models.

:::slides-only{minutes="3" subtitle="Outlook & Preview of Lecture 2"}
### Outlook & Next Week (Lecture 2)
<div class="ml-cols">
<div class="ml-card">
<strong>Beyond Lecture Level</strong>
<ul>
<li><strong>AI for Science:</strong> Protein folding [@jumper2021alphafold], weather forecasting [@lam2023graphcast], and materials research.</li>
<li><strong>Algorithmic agents:</strong> Systems like AlphaEvolve iteratively improve code and algorithms on their own [@novikov2025alphaevolve] (Lecture 12).</li>
<li><strong>Responsibility:</strong> Explainability, fairness, and the EU AI Act (Lecture 09).</li>
</ul>
</div>
<div class="ml-card">
<strong>Next Week: Data Science Fundamentals</strong>
<ul>
<li><strong>Workflow:</strong> From domain problem to testable data question (Harvard CS109 &amp; Lean Startup hypotheses).</li>
<li><strong>Exploratory Data Analysis (EDA):</strong> Uncover distributions, outliers, and patterns yourself.</li>
<li><strong>Visualization &amp; pitfalls:</strong> Build clear charts and expose misleading graphics.</li>
<li><strong>Hands-on:</strong> First real data-cleaning notebook (optional prep: <em>Appendix A: Python</em>).</li>
</ul>
</div>
</div>

> **Next Week (Lecture 2):** Before the machine learns, *you* learn how to read data systematically, test hypotheses, and prepare raw datasets.
<!-- notes -->
Close cleanly and build concrete anticipation for Lecture 2: next week we work hands-on with real datasets, EDA, hypothesis testing, and visualization pitfalls for the first time. Point briefly to Appendix A (Python starter).
:::

---

## Self-Test and Exercises

*Levels 1 to 3: Comprehension, Application & Critical Analysis*

Check your understanding across three levels of difficulty:

**Level 1 (Comprehension):**

1. Explain in two to three sentences of your own why **Deep Blue (1997)** was not an example of modern Machine Learning and what fundamentally separates it from **AlphaGo (2016)**.
2. Name one problem from your own field of study where classical programming rules are a better fit than Machine Learning, and a second problem where ML has the advantage.
3. Why is a clever algorithm alone often not enough according to Domingos [@domingos2012] and Banko & Brill [@banko2001]?

**Level 2 (Application):**

4. Open the interactive Marimo experiment (`01_rules_vs_ml.py`) in the *Quick Introduction* section. What is the highest accuracy you reach by hand, and how closely does the learned model match or beat it? Why does even the ML model fall short of 100%?
5. Carry out your own *back-of-the-envelope* estimate for an audio streaming app with 50 million daily active users who stream an average of 20 songs at 4 MB each per day. How much data volume (in TB/day and GB/s) must the CDN deliver?

**Level 3 (Deep Dive & Critical Analysis):**

6. Compare Meta's *Expected Value Model* (Instagram) with YouTube's optimization for *Expected Watch Time* [@covington2016youtube; @meta2023instagram]: what unwanted side effects emerge when a platform maximizes raw clicks alone, and what new risks can arise even under pure watch-time optimization? Propose two concrete countermeasures for the reranking stage.

:::vertiefung{title="Solution Hints for the Self-Test (all 6 exercises)"}
1. **Deep Blue vs. AlphaGo:** Deep Blue scored chess positions with a human-programmed evaluation function and massive alpha-beta tree search, meaning it did not learn from data. AlphaGo, by contrast, developed its playing strength through deep neural networks (*Policy* and *Value* networks), *Monte Carlo Tree Search*, and Reinforcement Learning, discovering strategies beyond human doctrine [@silver2016alphago].
2. **Rules vs. ML in your field (examples):** *Classical rules* excel for unambiguous laws or calculations (such as statutory sales tax, fixed grading scales, or fixed inclusion/exclusion criteria in questionnaires). *ML* excels on fuzzy, high-dimensional signals (such as payment fraud detection, automated coding of open-ended text responses, or medical image screening).
3. **Data vs. algorithm:** Even a sophisticated algorithm cannot compress stable patterns from too little or noisy data. Empirically, a much larger, cleaner dataset paired with a simple method often outperforms a complex method trained on scarce data [@banko2001; @domingos2012].
4. **Marimo experiment:** On the 60 synthetic data points, the learned model typically reaches roughly 90–95% accuracy. Reaching 100% with a single straight boundary is impossible because the dataset intentionally includes realistic noise (some students pass despite little sleep or fail despite many study hours).
5. **Audio-streaming calculation:**
   $$50 \cdot 10^6 \times 20 \times 4\,\text{MB} = 4 \cdot 10^9\,\text{MB/day} = 4{,}000\,\text{TB/day} = 4\,\text{PB/day}$$
   Divided by 86,400 seconds per day, those 4,000 TB/day yield an average delivery rate of roughly **$46.3\,\text{GB/s}$** (and substantially more during peak hours).
6. **Expected Value vs. Watch Time (discussion points):** Optimizing purely for clicks fuels clickbait and misleading thumbnails. Optimizing purely for watch time curbs short clickbait, yet can over-promote overly long, engrossing, or polarizing content (*rabbit holes*). Possible reranking countermeasures include weighting explicit satisfaction surveys and "See less" signals strongly negatively, enforcing topic and creator diversity, and applying automated safety and integrity filters.
:::

---

## References and Further Reading

### References

<!-- bibliography -->

### Annotated Reading Recommendations & Further Links

#### Annotated Reading Recommendations
- **For all disciplines (essential reading):** *Domingos (2012)* [@domingos2012] distills the key practical lessons of Machine Learning into ten accessible pages that accompany the entire course; *Banko & Brill (2001)* [@banko2001] provides the classic empirical study on the impact of large training datasets, and *Schmidhuber (2009)* [@schmidhuber2009compression] develops the guiding idea of learning as compression.
- **For readers interested in systems and production practice:** *Xu (2020)* [@xu2020systemdesign] gives a hands-on introduction to the step-by-step System Design framework; *Kleppmann (2017, Chapter 1)* [@kleppmann2017] provides a rigorous foundation for reliable and scalable data systems, while *Vorotilov & Shugaepov (2023)* [@meta2023instagram] and *Covington et al. (2016)* [@covington2016youtube] present real-world ML production architectures firsthand.
- **For scientific milestones & deeper study:** *Knuth & Moore (1975)* [@knuth1975alphabeta] & *Campbell et al. (2002)* [@campbell2002deepblue] (alpha-beta search & Deep Blue), *Coulom (2006)* [@coulom2006mcts] & *Kocsis & Szepesvári (2006)* [@kocsis2006uct] (MCTS / UCT), *Silver et al. (2016)* [@silver2016alphago] (AlphaGo), *Golkov, Cremers et al. (2016)* [@golkov2016protein] (early deep networks for protein contacts), *Jumper et al. (2021)* [@jumper2021alphafold] (AlphaFold), *Lam et al. (2023)* [@lam2023graphcast] (GraphCast), *Hoffmann et al. (2022)* [@hoffmann2022chinchilla] (Chinchilla), *Penedo et al. (2023)* [@penedo2023refinedweb] & *Almazrouei et al. (2023)* [@almazrouei2023falcon] (RefinedWeb / Falcon), and *Novikov et al. (2025)* [@novikov2025alphaevolve] (AlphaEvolve) are the key primary papers for this chapter.

#### Further Links

- [AlphaGo Documentary (YouTube, free in full length)](https://www.youtube.com/watch?v=WXuK6gekU1Y): Compelling behind-the-scenes look at the historic match against Lee Sedol and "Move 37."
- [Google DeepMind: AlphaFold](https://deepmind.google/technologies/alphafold/): Overview and open-access protein structure database.
- [Stanford HAI: AI Index Report](https://aiindex.stanford.edu/): Annual data-driven report on AI research, compute, economics, and society.
- [Appendix A: Python, Notebooks & Marimo](/en/appendix-a-python-marimo/): Concise starter guide with no prior programming experience required.
- [Appendix D: Term Project](/en/appendix-d-term-project/): Guide and project ideas for your own ML term project.
