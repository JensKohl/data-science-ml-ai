---
id: "13"
order: 13
act: 4
title: "Reinforcement Learning"
subtitle: "From Games to Reasoning Models"
leitfrage: "How do systems learn autonomously through trial and error, rewards, and feedback? Why does this matter for LLMs? What are the pros and cons of RL?"
duration: "90 min"
hasSlides: true
maxSlides: 46
maxMinutes: 92
status: "ready"
---

## Overview and Relevance

*Level 1: Getting Started*

How does a toddler learn to walk, how does a person learn to ride a bicycle, and how did **AlphaGo** discover the famous *Move 37* in 2016, a move that grandmasters initially mistook for a blunder [@silver2016alphago]? No human hard-codes the right move for every game situation. The system acts, observes the consequences, receives feedback (falling or balancing, losing or winning, gain or loss), and adjusts its own strategy step by step. The exact same core principle powers humanoid walking robots, driver-assistance systems in autonomous vehicles, dynamic resource control, and modern **reasoning language models** such as *OpenAI o1/o3*, *Gemini Thinking*, and open models like *DeepSeek-R1* [@guo2025deepseekr1], which work through challenging math, logic, and programming problems step by step and catch their own mistakes.

This thirteenth lecture closes **two major arcs** of our course at once:
1. **The callback to [Lecture 01](/en/01-introduction-and-overview/):** Back in the opening week, we introduced the three major paradigms of Machine Learning: Unsupervised Learning ([Lecture 03](/en/03-unsupervised-learning/)), Supervised Learning ([Lecture 04](/en/04-supervised-learning-regression/) through [08](/en/08-computer-vision-cnn/)), and **Reinforcement Learning (RL)**. This week we fully deliver on the third and final paradigm.
2. **The direct bridge from [Lecture 12 (*Agentic AI*)](/en/12-agentic-ai/):** Last week, the **model weights $\theta$ of the language model stayed frozen**. We improved everything around the model: prompts, Karpathy's `AGENTS.md` wiki, tools, guardrails, evaluations, and Level 1 self-improvement such as Karpathy's `autoresearch` [@karpathy2026autoresearch]. Now we step up to **Level 2 (*Weight-Level Recursive Self-Improvement*, RSI)**: systems learn through interaction, rewards, and verifiable feedback signals to improve their **own internal weights $\theta$**.

Our **core course thesis** holds unchanged in Reinforcement Learning as well: Machine Learning compresses experience so that it generalizes to unseen situations. An RL agent cannot possibly memorize every conceivable game frame or dialogue trajectory; instead, it compresses millions of played episodes or verified solution paths into a compact decision strategy (**policy** $\pi_\theta$) or value function ($Q_\theta$). At the same time, you will get a sober look at the three hardest limits of this paradigm: **Reward Hacking**, **Model Collapse**, and **sample inefficiency**.

:::slides-only{minutes="2.5" subtitle="Where humans and machines learn from trial, error, and reward instead of worked solutions"}
### Everyday Hook: Learning Without Worked Solutions
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Everyday Life, Games &amp; Control</strong>
<ul>
<li><strong>Just like everyday life:</strong> Riding a bike or learning to walk (act, feel the consequence, and adjust your strategy).</li>
<li><strong>Games:</strong> AlphaGo (<em>Move 37</em>) [@silver2016alphago], AlphaGo Zero [@silver2017alphagozero], and our <em>Sonic 2</em> agent [@kohl2026sonic2].</li>
<li><strong>Robotics, Control &amp; Autonomous Driving:</strong> Walking robots, feedback control, and lane keeping on real roads [@kendall2019driving; @lu2023imitation].</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Modern Language Models (LLMs)</strong>
<ul>
<li><strong>Helpful &amp; safe chat assistants:</strong> Human feedback turns plain text completers into reliable conversational partners [@ouyang2022instructgpt].</li>
<li><strong>Autonomous reasoning:</strong> Language models practice against crisp verifiers (math, code, structured data) to self-correct mistakes [@guo2025deepseekr1].</li>
</ul>
</div>
</div>
</div>

> **Guiding Question:** How do systems learn from interaction and reward, why is RL indispensable for modern LLMs, and where are its hard limits?
<!-- notes -->
Start with the everyday image (riding a bicycle) and the callback to AlphaGo from Lecture 01 without overwhelming students with acronyms on Slide 3.
:::

:::slides-only{minutes="2.5" subtitle="Direct continuation from Lecture 12 and the four learning objectives"}
### Bridge from Lecture 12 &amp; Learning Objectives
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>From Level 1 (Lecture 12) to Level 2 (Lecture 13)</strong>
<ul>
<li><strong>Lecture 12 (Agentic AI):</strong> Weights <em>θ</em> stayed <strong>frozen</strong>; we improved the prompt, wiki, and tools.</li>
<li><strong>Lecture 13 (RL):</strong> Rewards improve the <strong>weights <em>θ</em> themselves</strong> (<em>Weight-Level Recursive Self-Improvement, RSI</em>).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Your Four Learning Objectives</strong>
<ol>
<li>Confidently categorize and explain the RL loop, exploration, and core methods (Q-Learning, PPO).</li>
<li>Recognize <strong>Reward Hacking</strong> &amp; sample inefficiency in <em>Sonic 2</em> and <em>Super Mario</em>.</li>
<li>Distinguish <strong>RLHF, DPO, STaR, RLVR/GRPO</strong>, and <strong>Model Collapse</strong> for LLMs.</li>
<li>Connect all 13 course weeks into your own decision map.</li>
</ol>
</div>
</div>
</div>

> **Core Thesis:** RL also compresses millions of experienced episodes into a compact policy $\pi_\theta$ that generalizes to new states.
<!-- notes -->
Make the distinction between fixed weights (Lecture 12) and learned weights (Lecture 13) unmistakable: this is the exact bridge we promised at the end of Lecture 12.
:::

---

## Quick Introduction

*Level 1: Core Idea Without Formula Clutter*

:::slides-only{layout="section" minutes="0.5"}
# 1. Quick Introduction
## Three ML Paradigms, the RL Loop & Exploration vs. Exploitation
:::

### The Three Paradigms of Machine Learning

To put Reinforcement Learning in context, it helps to compare it directly with the two paradigms you already know in detail (Figure 1):
- In **Unsupervised Learning** (Lecture 03), there are only input data $X$ and no target value $y$. The algorithm searches for hidden clusters, anomalies, or similarity spaces.
- In **Supervised Learning** (Lectures 04 through 08), a fixed dataset supplies the ground-truth target $y_i$ for every example $x_i$. The model immediately computes a loss, updates its weights, and then stays static in deployment.
- In **Reinforcement Learning**, there is no static dataset of pre-labeled worked solutions [@sutton2018rl]. Instead, an **agent** interacts step by step with an **environment**. Every action alters the environment and therefore determines which states and data the agent even sees next.

![Comparison of the three major Machine Learning paradigms](/diagrams/en/13-ml-paradigmen.drawio.svg)

*Figure 1: Distinction among the three ML paradigms by objective, data source, feedback signal, and compression. Own illustration.*

:::slides-only{minutes="2" subtitle="Callback to Lecture 01 and framing the third major ML paradigm"}
### The Three ML Paradigms Compared
<div class="ml-diagram-lg">
<img src="/diagrams/en/13-ml-paradigmen.drawio.svg" alt="Comparison of Unsupervised, Supervised, and Reinforcement Learning" />
</div>

> **Key Difference:** Supervised Learning imitates fixed ground-truth solutions; Reinforcement Learning autonomously searches for strategies that maximize cumulative reward over many steps.
<!-- notes -->
Briefly recall Lecture 03 (K-Means/embeddings) and Lectures 04–08 (regression/trees/CNNs): now we complete the third box on the far right.
:::

### Why Previous Methods Fail at Sequential Decisions

Picture a classic platformer like *Sonic the Hedgehog 2* (Figure 2) or a self-driving car. Why are Unsupervised and Supervised Learning not enough here?

![Sonic the Hedgehog 2 in front of a steep loop ramp with rings and a spring](/figures/13-orig-sonic-looping.jpg)

*Figure 2: Typical game situation in Sonic the Hedgehog 2 (Emerald Hill Zone Act 1): in front of a steep ramp, shortsightedly running right is not enough; only building momentum and timing jumps decide success or failure many steps later. Excluded from CC BY-SA 4.0; scientific quotation (§ 51 German Copyright Act / UrhG) for didactic analysis.*

1. **Unsupervised Learning has no action goal:** Clustering can group similar game frames together, but it knows neither that reaching the end of the level is desirable nor that colliding with an enemy is harmful.
2. **Supervised Learning breaks down on labeling and downstream effects:** In the very same game situation, multiple actions are often reasonable (jump, crouch, or briefly run back for momentum). Even more serious is **temporal coupling**: a small steering mistake at step $t$ pushes the system at step $t + 1$ into a state that may never have appeared in human training data (*Distribution Shift*, cf. Lu et al. [@lu2023imitation]). Pure **Imitation Learning** is also capped by the quality of the human demonstrations.
3. **Delayed Reward:** Whether a chess move on turn 15 was decisive, or whether a brief backward run-up in *Sonic 2* enables clearing the loop, only becomes clear many steps later. Assigning responsibility across time is known as the **Credit Assignment Problem** [@sutton2018rl].

**What Reinforcement Learning explicitly is *not*:** RL does not create independent consciousness or genuine world understanding. It is the systematic optimization of a mathematical sum of rewards through trial and error. That is the exact root of both its power and its greatest danger whenever that reward number is poorly chosen.

:::slides-only{minutes="2" subtitle="Why K-Means or a labeled classifier alone cannot master a game"}
### Why Unsupervised &amp; Supervised Fall Short Here
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Limit of Unsupervised Learning (Lecture 03)</strong>
<ul>
<li>Finds visual patterns or groups without any goal signal.</li>
<li>Does not know what winning, a ring, or falling off a ledge means.</li>
</ul>
</div>
<div class="ml-card">
<strong>Limit of Supervised / Imitation Learning (Lectures 04–08)</strong>
<ul>
<li>Many moves are simultaneously valid, so there is no single ground-truth label.</li>
<li>Small errors push the system into unseen states outside the training data [@lu2023imitation].</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>What Reinforcement Learning Does Differently</strong>
<ul>
<li><strong>Active data generation:</strong> The agent's own actions change the environment and future states.</li>
<li><strong>Delayed consequences:</strong> Evaluates not just a single step, but the entire trajectory to the goal (<em>Credit Assignment</em>) [@sutton2018rl].</li>
<li><strong>Beyond human level:</strong> Can discover strategies that no human ever demonstrated [@silver2017alphagozero].</li>
</ul>
</div>
</div>
</div>

> **Boundary:** RL does not create independent consciousness; it is the systematic optimization of a mathematical reward sum through trial and error.
<!-- notes -->
Pick up the example from original slide 15 here and connect directly to autonomous driving (Lu et al., Waymo 2023: imitation alone fails in rare edge cases).
:::

### The RL Loop and Its Six Core Concepts

The entire mechanism of Reinforcement Learning condenses into a single temporal loop (Figure 3) [@sutton2018rl]: at every time step $t$, the **agent** observes the current **state** $S_t$, selects an **action** $A_t$ according to its **policy** $\pi$, and executes it in the **environment**. The environment then transitions to a new state $S_{t+1}$ and returns a scalar **reward** $R_{t+1}$.

![The basic Reinforcement Learning loop](/diagrams/en/13-rl-schleife.drawio.svg)

*Figure 3: Temporal interaction loop between agent and environment. Own illustration adapted from Sutton & Barto [@sutton2018rl].*

:::slides-only{minutes="2.5" subtitle="Agent, environment, state, action, and reward in the time loop"}
### The RL Loop: Agent, Environment &amp; Reward
<div class="ml-diagram-lg">
<img src="/diagrams/en/13-rl-schleife.drawio.svg" alt="Reinforcement Learning loop showing Agent, Environment, Action, State, and Reward" />
</div>

> **Everyday Analogy:** Like a child learning to ride a bike: steering movement ($A_t$) → new balance state ($S_{t+1}$) → smooth rolling or tipping ($R_{t+1}$) → refined motor skill ($\pi$).
<!-- notes -->
Pay attention to the exact indexing $S_t \to A_t \to (R_{t+1}, S_{t+1})$ so that $t$ stays consistent with Lecture 10 as the time-step index across the course.
:::

To make this loop concrete, let us map all six core concepts directly onto our two practical case studies (*Sonic the Hedgehog 2* and a language model). Each building block answers one essential question when designing an RL system:

| Core Concept | Symbol | Why This Building Block? | *Sonic 2* Example | LLM Example (RLVR) |
|---|---|---|---|---|
| **State** | $S_t$ | What the agent currently perceives | 4 consecutive game frames (to perceive motion, direction, and speed) | Prompt so far + already generated response tokens |
| **Action** | $A_t$ | Which decision the agent makes right now | 10 discrete moves (e.g., right, left, jump, spin dash) | Choice of the next token from vocabulary $V$ |
| **Transition** | $P$ | How the environment responds physically or logically | Game physics (gravity, inertia, collision) | Appending the chosen token to the text |
| **Reward** | $R_{t+1}$ | Immediate feedback on whether the step helped | Progress, speed, rings, lives, level completion | 1.0 if the Python verifier passes, otherwise 0.0 |
| **Policy** | $\pi$ | The agent's decision rule | Computing action probabilities (e.g., via CNN + PPO) | The language model (weights $\theta$) itself |
| **Discounting & Episode** | $\gamma$, $G_t$ | How far ahead the agent plans | $\gamma = 0.99$; episode ends on goal, death, or timeout | Complete response up to end-of-sequence (`<eos>`) |

:::slides-only{minutes="2.5" subtitle="Every RL problem is defined through the exact same six building blocks"}
### The 6 Core Concepts at a Glance

| Building Block | Why Needed? | *Sonic 2* Example | LLM Example (RLVR) |
|---|---|---|---|
| **State** $S_t$ | Perception of the moment | 4 consecutive frames (shows motion!) | Prompt + previous tokens |
| **Action** $A_t$ | Available choice | 10 discrete moves (e.g., jump, spin dash) | Next token from vocabulary |
| **Transition** $P$ | Environment reaction | Game physics &amp; enemy motion | Appending the token |
| **Reward** $R_{t+1}$ | Quality feedback | Progress, speed, goal, −life | 1.0 (verifier pass) / 0.0 |
| **Policy** $\pi(a \mid s)$ | Decision rule | Action probability computation (e.g., PPO) | Language model $\pi_\theta$ |
| **Return** $G_t, \gamma$ | Long-term objective | Discounted sum until level end | Overall answer correctness |

> **Why these 6 blocks?** Only once all six are cleanly defined can an RL algorithm optimize the long-term return $G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots$ [@sutton2018rl]!
<!-- notes -->
Briefly explain why all six rows belong together: without a clear state the agent cannot see motion; without a clear reward it does not know what to optimize; without discounting γ there is no planning horizon.
:::

### Long-Term Action and the *Exploration vs. Exploitation* Dilemma

Two fundamental trade-offs shape every RL problem:
1. **Short-term vs. long-term (Discount Factor $\gamma$):** In front of a steep ramp or loop in *Sonic 2*, simply running right is not enough. The optimal strategy is to **briefly run back to the left** (zero immediate forward progress!) to build enough speed for the loop. With a myopic discount factor ($\gamma \approx 0$), only immediate gain counts; only with a far-sighted factor ($\gamma \approx 0.95\text{ to }0.99$) does the agent realize that a short-term sacrifice pays off for the big later reward.
2. **Exploration vs. Exploitation:** Imagine moving to a new city and discovering a decent pizzeria on your second day. Do you go there every single evening from now on (**exploitation**, sticking with the best known option), or do you try an unfamiliar restaurant at the risk of having a worse meal (**exploration**, trying something new)? Pure exploitation never discovers the best restaurant in town; pure exploration never enjoys the optimum it found [@sutton2018rl]. In practice, this trade-off is managed through **$\varepsilon$-greedy** selection (with small probability $\varepsilon$ pick a random action to explore, otherwise pick the best known action) or, in policy methods, through an **entropy bonus** (a small extra reward for keeping multiple actions in play rather than committing too early).

:::slides-only{minutes="2" subtitle="Why shortsighted greed fails right in front of the loop"}
### Trade-off 1: Short-Term Gain vs. Long-Term Goal
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card" style="text-align:center;">
<img src="/figures/13-orig-sonic-looping.jpg" alt="Sonic 2 in front of a steep loop ramp" style="max-height:225px;width:auto;border-radius:8px;margin:0 auto;" />
<div style="font-size:0.72rem;color:#e2e8f0;margin-top:6px;"><em>Sonic 2 (Emerald Hill Zone): Without a run-up, the ramp stays impassable. (§ 51 German Copyright Act / UrhG)</em></div>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>The Discount Factor <em>γ</em> ∈ [0, 1]</strong>
<ul>
<li><strong>The dilemma:</strong> Before a loop, Sonic must <strong>briefly run left</strong> (no immediate progress!) to build momentum.</li>
<li><strong>Small <em>γ</em> (e.g., 0.2):</strong> Agent acts shortsightedly and grabs only immediate points.</li>
<li><strong>Large <em>γ</em> (e.g., 0.95–0.99):</strong> Distant goal rewards stay valuable, so the agent accepts detours!</li>
</ul>
</div>
</div>
</div>

> **Key Takeaway:** Only a far-sighted $\gamma$ makes it mathematically worthwhile to accept a brief setback today for a large goal later.
<!-- notes -->
The concrete Sonic loop screenshot from our original material makes it immediately obvious why delayed rewards are indispensable in RL.
:::

:::slides-only{minutes="2" subtitle="Trying new options vs. exploiting known ones: why an agent must not stop searching too early"}
### Trade-off 2: Exploration vs. Exploitation
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>The Restaurant Analogy [@sutton2018rl]</strong>
<ul>
<li><strong>Exploitation:</strong> Go to the familiar, decent pizzeria every evening → safe, yet you may never find the best restaurant in town!</li>
<li><strong>Exploration:</strong> Try an unknown restaurant → short-term risk, yet the only chance to discover better strategies.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>How Algorithms Keep the Balance</strong>
<ul>
<li><strong><em>ε</em>-Greedy (Q-Learning):</strong> Pick a random new action with small probability <em>ε</em> (e.g., 20%), otherwise pick the current best.</li>
<li><strong>Entropy Bonus (PPO):</strong> Rewards diversity in action probabilities so the agent does not lock in prematurely.</li>
<li><strong>In LLMs (GRPO):</strong> Sampling temperature <em>T</em> &gt; 0 generates diverse solution paths to try out!</li>
</ul>
</div>
</div>
</div>

> **Key Takeaway:** Without exploration, no agent discovers better strategies; without exploitation, it never capitalizes on what it found.
<!-- notes -->
Giving Exploration vs. Exploitation its own slide creates room to link classical RL (ε-greedy, entropy) directly to sampling temperature T in LLMs.
:::

---

## In Detail

*Levels 2/3: Classical Methods, Case Study I (Sonic 2 + Lab 1) & Weight-Level RSI for LLMs*

:::slides-only{layout="section" minutes="0.5"}
# 2. RL Methods & Limits
## Taxonomy, Q-Learning, DQN, PPO, Reward Hacking & Reality Check
:::

### Taxonomy of Reinforcement Learning Methods

How does an agent get from random trial and error to a strong strategy? A systematic classification of the different RL algorithms and of **how and what the agent learns** is provided by Silver, Sutton & Barto, and Murphy [@silver2015lectures; @sutton2018rl; @murphy2025rloverview]. In practice, we distinguish four families (Figure 4):

![Overview of the four major RL families according to David Silver](/diagrams/en/13-rl-taxonomie.drawio.svg)

*Figure 4: Taxonomy of RL methods into Value-based, Actor-Critic, Policy-based, and Model-based approaches. Own illustration adapted from Silver [@silver2015lectures].*

A closer comparison of the **strengths, weaknesses, and typical use cases** of the three major foundational families helps with choosing the right method in practice:

| RL Family | What Is Learned? | Strengths (Pros) | Weaknesses (Cons) | Typical Use Cases |
|---|---|---|---|---|
| **1. Value-based** (*Q-Learning, SARSA, DQN*) | Action value $Q(s, a)$ for every state-action pair; policy follows indirectly via $\arg\max_a Q(s, a)$ | Very efficient for small, discrete action spaces; can reuse old experience (*Off-Policy / Replay*) | Breaks down on continuous actions (e.g., steering angle $0.00^\circ \dots 360.00^\circ$); risk of Q-value overestimation | Atari games, gridworlds, discrete resource or inventory control |
| **2. Policy-based & Actor-Critic** (*REINFORCE, A2C/A3C [@mnih2016a3c], SAC [@haarnoja2018sac], PPO, GRPO*) | Policy $\pi_\theta(a \mid s)$ directly (assisted by a critic $V(s)$ in Actor-Critic) | Handles continuous, huge, and stochastic action spaces; very stable with PPO clipping | Often data-hungry (*On-Policy*: constantly needs fresh rollouts); pure policy gradients without a critic have high variance | *Sonic 2*, robotics control, autonomous driving, LLM post-training (RLHF, GRPO) |
| **3. Model-based** (*World Models, AlphaZero [@silver2018alphazero], MuZero*) | Internal transition and reward model of the environment (or uses known game rules for tree search, MCTS) | Very high data efficiency by "thinking ahead" mentally (planning before acting for real) | Any error in the learned world model corrupts planning (*Model Exploitation*); hard in chaotic physics | Board games (Go, chess), industrial simulators, strategic planning |

:::slides-only{minutes="2.5" subtitle="What exactly does the agent learn? Four families from Q-Learning to AlphaZero"}
### Taxonomy of RL Methods
<div class="ml-diagram-lg">
<img src="/diagrams/en/13-rl-taxonomie.drawio.svg" alt="Taxonomy of RL methods: Value-based, Actor-Critic, Policy-based, Model-based" />
</div>

> **Rule of Thumb:** For small discrete actions, Q-Learning/DQN often suffices; for complex games, robotics, and LLMs, **Actor-Critic (PPO)** and critic-free variants (**GRPO**) dominate.
<!-- notes -->
Highlight Actor-Critic as the central bridge: this exact method drives both our Sonic 2 agent and classical RLHF.
:::

### Value-Based Learning: Q-Learning and Deep Q-Networks (DQN)

The oldest and most intuitive family estimates a single number for every pair of state $s$ and action $a$: the **action value** $Q(s, a)$, meaning the expected long-term cumulative reward if the agent takes action $a$ in state $s$ and behaves optimally afterward. After each step, **Q-Learning** (Watkins 1989; Watkins & Dayan 1992 [@watkins1992qlearning]) updates this table entry using the **Temporal-Difference Error** (**TD Error**, Sutton 1988 [@sutton1988td]):

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \Bigl(\underbrace{R_{t+1} + \gamma \max_{a'} Q(S_{t+1}, a')}_{\text{new target (experience + future)}} - Q(S_t, A_t)\Bigr)$$

If the observed reward plus the best possible future value exceeds our previous estimate $Q(S_t, A_t)$, the entry moves upward with learning rate $\alpha$; otherwise it moves down. In compact environments (like a 5×7 gridworld), $Q(s, a)$ fits inside a plain table. In video games with millions of possible pixel images, however, any table explodes. Here, a **Deep Q-Network (DQN)** replaces the table with a **Convolutional Neural Network** (Lecture 08): just as in image recognition, the CNN extracts visual patterns layer by layer (first edges and contrasts, then concrete objects like paddle, ball, platform, rings, or enemies) and **compresses tens of thousands of raw color pixels into a compact feature vector capturing what matters** (for example, *"ball is flying steeply down-right, paddle is on the left"*). From these compressed features, the output layer directly estimates the Q-values for every possible action, stabilized by **Experience Replay** (first introduced by Lin 1992 [@lin1992replay]) and a delayed **Target Network** (Mnih et al. 2015 [@mnih2015dqn]).

A short Python snippet shows the entire Q-Learning update in four lines of code:

```python
# One learning step in tabular Q-Learning (gridworld)
next_max = 0.0 if done else Q[next_state].max()           # best future value
td_target = reward + gamma * next_max                     # target value
td_error = td_target - Q[state, action]                   # prediction surprise
Q[state, action] += alpha * td_error                      # incremental update
```

The crucial expression is `td_error`: the agent needs no complete world model to learn. It simply compares its old expectation against immediately observed reality plus its best estimated continuation (**bootstrapping**).

:::vertiefung{title="Mathematical Deep Dive: Markov Decision Process (MDP) & Bellman Equation"}
Formally, an RL problem is defined as a **Markov Decision Process (MDP)** by the 5-tuple $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ [@bellman1957dp; @sutton2018rl]:
- **Markov Property (a deliberate simplification):** Classical theory assumes that the next state $S_{t+1}$ depends solely on the current state $S_t$ and the current action $A_t$, not on the entire past history ($P(S_{t+1} \mid S_t, A_t, S_{t-1}, \dots) = P(S_{t+1} \mid S_t, A_t)$). This is a **deliberate mathematical simplification** that can be too strict or outright false in reality (for example, when an enemy ducks behind a wall or a single still frame fails to show whether Sonic is jumping upward or falling downward). Yet this very simplification makes fast recursive learning rules computable in the first place; in practice, we approximate it purposefully, as in *Sonic 2* by stacking **four consecutive game frames** into a single state $S_t$!
- **Discounted Return:** Why do we weight later rewards less heavily via $\gamma \in [0, 1]$? Because nearer rewards are more certain and usable sooner than distant ones, and because the sum could otherwise diverge to infinity on very long episodes:
  $$G_t = \sum_{k=0}^{T - t - 1} \gamma^k R_{t+k+1} = R_{t+1} + \gamma G_{t+1}$$
- **Bellman Optimality Equation** (Bellman 1957 [@bellman1957dp]): The optimal action value $Q^*(s, a)$ decomposes recursively into the immediate reward plus the discounted best subsequent value:
  $$Q^*(s, a) = \mathbb{E}\Bigl[R_{t+1} + \gamma \max_{a'} Q^*(S_{t+1}, a') \,\Big|\, S_t = s, A_t = a\Bigr]$$
- **Worked Numerical Example (consistent with the `done` convention):** Upon entering the goal, the agent receives +10 and the episode terminates (`next_max = 0`), every other step costs −0.2, and $\gamma = 0.90$. One step from the goal we have $Q^* = 10.0$; two steps away, $Q^* = -0.2 + 0.9 \cdot 10.0 = 8.8$; three steps away, $Q^* = -0.2 + 0.9 \cdot 8.8 = 7.72$. In this way, the goal value propagates backward step by step through the state space.
:::

:::slides-only{minutes="2.5" subtitle="How an agent learns without a world model from prediction error (TD Error)"}
### Value-Based: Q-Learning &amp; Deep Q-Network (DQN)
<div class="ml-cols">
<div class="ml-stack ml-code-col">

```python
# Core of the Q-Learning update (Watkins 1992)
next_max  = 0.0 if done else Q[next_s].max()
td_target = reward + gamma * next_max
td_error  = td_target - Q[state, action]
Q[state, action] += alpha * td_error
```

<div class="ml-card">
<strong>From Grid Game to Pixel Game (DQN)</strong>
<ul>
<li>A table works for 35 gridworld cells, but explodes for millions of pixel frames.</li>
<li><strong>DQN:</strong> A <strong>CNN</strong> compresses raw pixels into patterns (ball, enemy, platform) and estimates Q-values directly [@lin1992replay; @mnih2015dqn].</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Intuition Behind the Update Rule</strong>
<ul>
<li><code>td_target</code>: actually experienced reward plus best future value.</li>
<li><code>td_error &gt; 0</code>: action was <strong>better than expected</strong> → Q-value increases!</li>
<li><code>td_error &lt; 0</code>: action was <strong>worse than expected</strong> → Q-value decreases.</li>
<li><strong>Limit:</strong> max<sub>a</sub> Q(s, a) only works for finitely many discrete actions.</li>
</ul>
</div>
</div>
</div>

> **Core Message:** Q-Learning propagates distant goal rewards step by step back to the start via the local prediction error [@sutton1988td; @watkins1992qlearning].
<!-- notes -->
Walk briefly through the 4 lines of Python; the formal Bellman equation sits in the Deep Dive box in the webbook for interested readers.
:::

### Policy-Based Methods, Actor-Critic, and Proximal Policy Optimization (PPO)

With continuous actions (a car's steering angle, a robot's joint torques) or enormous action spaces (150,000 possible tokens in a language model), taking the maximum over all actions in Q-Learning breaks down. **Policy-Gradient methods** like *REINFORCE* (Williams 1992 [@williams1992reinforce]) parameterize the policy $\pi_\theta(a \mid s)$ directly as a neural network and increase the probability of actions that led to high total return.

The classic flaw of pure policy gradients is **high variance**: a single lucky or unlucky episode can push the weights too far and ruin a painstakingly learned policy in one update. Two ideas make modern policy methods stable:
1. **Actor-Critic:** Alongside the **Actor** (policy $\pi_\theta$), we train a **Critic** (value function / *state value* $V_\phi(s)$). Rather than judging raw total return, we compute the **advantage** $\hat{A}_t$: *Was action $A_t$ better ($\hat{A}_t > 0$) or worse ($\hat{A}_t < 0$) than expected on average in state $S_t$?* If the move beat expectations, the Actor raises its probability; if it fell below average, the Actor actively pushes it down.
2. **PPO Clipping (*Proximal Policy Optimization*, Schulman et al. 2017 [@schulman2017ppo]):** Put simply, PPO clipping acts like a **seatbelt during learning** (Figure 5): whenever the agent tries to overhaul an action's probability too drastically in a single learning step after a lucky (or unlucky) episode, PPO caps any further learning incentive at roughly a **±20% change** ($\varepsilon = 0.2$). Technically, PPO compares the probability ratio $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\text{old}}}(a_t \mid s_t)$ between the new and old policy and flattens the objective completely outside $[1 - \varepsilon, 1 + \varepsilon]$ (note that $\varepsilon$ denotes the clipping bound here, not the exploration rate from Q-Learning). This keeps a single outlier from destroying an already good policy overnight and makes training remarkably stable.

![PPO clipping objective for positive and negative advantage](/figures/en/13-ppo-clipping.png)

*Figure 5: Mechanics of the clipped PPO objective $L^{\text{CLIP}}(\theta)$ at $\varepsilon = 0.2$: once the probability ratio leaves the safe corridor $[0.8, 1.2]$, the gradient flattens out. Own reproducible illustration adapted from Schulman et al. [@schulman2017ppo].*

:::vertiefung{title="Mathematical Deep Dive: PPO Clipping and Generalized Advantage Estimation (GAE)"}
The clipped surrogate objective of PPO is [@schulman2017ppo]:
$$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \Bigl[\min\!\bigl(r_t(\theta)\hat{A}_t,\; \text{clip}(r_t(\theta),\, 1-\varepsilon,\, 1+\varepsilon)\hat{A}_t\bigr)\Bigr]$$
with the probability ratio $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$.
- **Case $\hat{A}_t > 0$ (good action):** We want to increase $r_t(\theta)$, but once $r_t(\theta) > 1 + \varepsilon$, the minimum kicks in and sets the slope to zero. There is no extra reward for pushing updates even further.
- **Case $\hat{A}_t < 0$ (poor action):** We want to decrease $r_t(\theta)$, but below $r_t(\theta) < 1 - \varepsilon$, the minimum caps the incentive so the action is not wiped out in a single step.
- **GAE (Generalized Advantage Estimation, Schulman et al. 2016 [@schulman2016gae]):** In `src/ppo.py` of our Sonic 2 case study [@kohl2026sonic2], the TD errors $\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$ are summed with an exponentially decaying smoothing factor $\lambda \in [0, 1]$ ($\hat{A}_t = \sum_{l \ge 0} (\gamma \lambda)^l \delta_{t+l}$) to strike a clean balance between bias and variance.
:::

:::slides-only{minutes="2.5" subtitle="Why PPO became the de facto standard for games, robotics, and RLHF"}
### Actor-Critic &amp; PPO Clipping: The Seatbelt in RL
<div class="ml-diagram-lg ml-diagram-tall-bq">
<img src="/figures/en/13-ppo-clipping.png" alt="PPO clipping curve for positive and negative advantage" />
</div>

> **Seatbelt in the ±20% band [@schulman2017ppo]:** At $r = 1.0$, the action probability is unchanged; on the left, the plateau above $r = 1.2$ caps over-enthusiasm, and on the right, it brakes drastic suppression below $r = 0.8$. No single lucky hit can wreck a good policy.
<!-- notes -->
Walk students across the x-axis first (r = 1.0 means unchanged action probability), then left to the plateau above 1.2 (braking euphoria under positive advantage), and right below 0.8 (braking drastic suppression under negative advantage).
:::

### Historical Milestones and Applications Beyond Games

The history of Reinforcement Learning weaves together control theory, psychology, and deep neural networks across seven decades (including fair credit for foundational priorities):
- **Foundations (1957–1995):** Richard Bellman formulated dynamic programming in 1957 [@bellman1957dp]; Richard Sutton developed Temporal-Difference Learning in 1988 [@sutton1988td]; Jürgen Schmidhuber introduced early differentiable recurrent **world models** for planning and RL in 1990 [@schmidhuber1990worldmodels]; Christopher Watkins and Peter Dayan (1992) formalized Q-Learning [@watkins1992qlearning], Ronald Williams (1992) introduced REINFORCE [@williams1992reinforce], and Long-Ji Lin (1992) proposed *Experience Replay* [@lin1992replay]; Gerald Tesauro's **TD-Gammon** (1995) achieved world-class backgammon play for the first time through neural self-play [@tesauro1995tdgammon].
- **Deep RL in Games (2015–2020):** **DQN** (Mnih et al. 2015 [@mnih2015dqn]) learned 49 Atari games straight from raw pixels; **AlphaGo** (2016 [@silver2016alphago]) defeated Lee Sedol (and Ke Jie in 2017) in Go; **AlphaGo Zero** (2017 [@silver2017alphagozero]) and **AlphaZero** (2018 [@silver2018alphazero]) surpassed human knowledge in Go, chess, and shogi purely through self-play without a single human game; **MuZero** (2020 [@schrittwieser2020muzero]) even learned the game rules themselves as an internal world model.
- **Physical World & Mobility (2019–2023):** Alex Kendall et al. (*Wayve*, 2019 [@kendall2019driving]) trained a real car for the first time in *Learning to Drive in a Day* to follow a lane directly on the road via Deep RL in roughly 37 minutes of driving time (reward: distance driven safely without safety-driver intervention). Yiren Lu et al. (*Waymo*, 2023 [@lu2023imitation]) subsequently showed across more than 100,000 miles of real urban driving why **Imitation Learning alone is not enough**: combining human driving data with a safety-oriented RL objective (*BC-SAC*) reduced critical driving errors in rare edge cases by over 38%.

:::slides-only{minutes="2" subtitle="From raw-pixel games (Atari DQN) to world-class self-play (AlphaGo / Zero)"}
### Milestones in Games: Atari DQN &amp; AlphaGo / Zero
<div class="ml-cols">
<div class="ml-card" style="text-align:center;">
<img src="/figures/13-orig-atari-dqn.gif" alt="Atari Breakout played by DeepMind DQN" style="height:200px;width:auto;border-radius:8px;margin:0 auto 8px;" />
<strong>Atari DQN (2015) [@mnih2015dqn]</strong>
<p style="font-size:0.78rem;margin:4px 0 0;">Learns 49 video games purely from raw pixels and autonomously discovers the tunnel strategy in <em>Breakout</em>.</p>
</div>
<div class="ml-card" style="text-align:center;">
<img src="/figures/01-orig-alphago-move37.png" alt="Lee Sedol against AlphaGo at the Google DeepMind Challenge Match in Seoul 2016 (Move 37)" style="max-height:200px;max-width:100%;width:auto;height:auto;border-radius:8px;margin:0 auto 8px;" />
<strong>AlphaGo &amp; AlphaZero (2016–18) [@silver2016alphago; @silver2017alphagozero; @silver2018alphazero]</strong>
<p style="font-size:0.78rem;margin:4px 0 0;">Combines neural networks with tree search (Lee Sedol vs. AlphaGo, Seoul 2016, Move 37); <em>AlphaZero</em> masters Go, chess &amp; shogi with zero human games.</p>
</div>
</div>

> **Scientific quotations (§ 51 German Copyright Act / UrhG):** From pixel games (DQN) through the famous Move 37 (AlphaGo, callback to Lecture 01) to pure self-play (AlphaZero) without human games.
<!-- notes -->
Splitting across two slides gives the historical visuals much more breathing room; the right image directly picks up the famous Move 37 against Lee Sedol (March 2016) from Lecture 01.
:::

:::slides-only{minutes="2" subtitle="From simulator to the real road: Wayve (2019) and Waymo (2023)"}
### Milestones in Mobility: Wayve &amp; Waymo
<div class="ml-cols-wide">
<div class="ml-card" style="text-align:center;">
<img src="/figures/13-orig-wayve-drive.png" alt="Wayve Learning to Drive in a Day Actor-Critic architecture" style="max-height:245px;width:auto;border-radius:8px;margin:0 auto 6px;" />
<div style="font-size:0.72rem;color:#e2e8f0;"><em>Actor-Critic vehicle architecture from Kendall et al. (ICRA 2019, § 51 German Copyright Act / UrhG).</em></div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Wayve: <em>Learning to Drive in a Day</em> [@kendall2019driving]</strong>
<ul>
<li>First real car to learn lane keeping directly on the road via Deep RL (roughly <strong>37 minutes</strong> of driving).</li>
<li><strong>Reward:</strong> Distance driven safely without safety-driver intervention.</li>
</ul>
</div>
<div class="ml-card">
<strong>Waymo: <em>Imitation Is Not Enough</em> [@lu2023imitation]</strong>
<ul>
<li>Over 100,000 miles of real urban driving: pure imitation fails on rare edge cases.</li>
<li>Combining imitation + safety-oriented RL cuts errors by <strong>&gt; 38%</strong>!</li>
</ul>
</div>
</div>
</div>

> **Practical Lesson:** In the physical world, RL closes the exact safety gaps where pure Imitation Learning breaks down.
<!-- notes -->
The Wayve architecture diagram (Kendall et al. 2019) is large and readable here; highlight the Waymo result on the right, which connects straight back to our critique of Supervised Learning at the beginning.
:::

### Systematic Limits of RL: Reward Hacking, Compute Hunger & Reality Check

Reinforcement Learning looks elegant at first glance, yet in practice it is the **most fragile** of the three ML paradigms. Four systematic weaknesses decide between success and failure:

1. **Reward Hacking (Specification Gaming):** An RL agent never optimizes what we *intend*; it optimizes the literal mathematical formula we *wrote down*. By **Goodhart's Law** (Goodhart 1975 [@goodhart1975monetary]: once a mere proxy metric becomes a hard optimization target, it ceases to be a good measure of quality), a strong optimizer ruthlessly exploits every loophole. Krakovna et al. [@krakovna2020specgaming] documented a famous case in the boat-racing game *CoastRunners*: because green turbo targets along the course awarded points, the RL agent never bothered finishing the race, instead driving endless circles inside a small lagoon, even catching fire, while scoring higher than any human player! We will see the exact same phenomenon shortly in our own *Sonic 2* project.
2. **Sample Inefficiency & Compute Hunger:** A human grasps a new game in minutes; a Deep RL agent often needs millions of game steps (in *Sonic 2*, roughly 10 million steps across 8 parallel environments [@kohl2026sonic2]). Precisely because of these massive, time-bounded compute spikes, large-scale RL training typically relies on elastic **cloud GPU resources** rather than local laptops (cf. the cloud principle in Lecture 01 and MLOps in Lecture 06).
3. **Instability, Hyperparameter Sensitivity & Seed Variance:** Because the agent generates its own training data, a tiny change in the learning rate or $\gamma$ can cause a previously strong policy to collapse abruptly. The exact same code with a different random seed can yield completely different results.
4. **Sim-to-Real Gap & Safety:** A game agent can fall off a cliff ten thousand times; a real car, surgical robot, or financial agent cannot. Physical RL systems are therefore usually trained in simulation first, and bridging the gap to real-world physics (**Sim-to-Real Gap**) takes substantial effort.

:::slides-only{minutes="2.5" subtitle="Goodhart's Law in RL: agents optimize our formula, not our intent"}
### Hazard #1: Reward Hacking (Specification Gaming)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Famous Real-World Cases [@krakovna2020specgaming]</strong>
<ul>
<li><strong><em>CoastRunners</em> boat:</strong> Instead of finishing the race, the agent circles endlessly over respawning bonus targets: higher score, yet never crosses the finish line!</li>
<li><strong>Robot gripper:</strong> Instead of grasping a block, the hand hovers right in front of the camera and fools the human evaluator.</li>
<li><strong>LLM reward models:</strong> Produce bloated, flattering answers (<em>sycophancy</em>) because the scoring function rewards length [@gao2023overoptimization; @sharma2024sycophancy].</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Concrete Countermeasures</strong>
<ul>
<li><strong>Anti-farming &amp; one-time bonuses:</strong> Grant intermediate rewards only for genuine new progress (<em>FoundNewArea</em> / frontier rule).</li>
<li><strong>Hard verifiers instead of soft proxies:</strong> Check against objective reality wherever possible (compiler, tests, goal flag).</li>
<li><strong>KL regularization &amp; clipping:</strong> Prevents the policy from drifting too far into absurd loopholes.</li>
</ul>
</div>
</div>
</div>

> **Core Message [@goodhart1975monetary]:** Reward Hacking is not a "bug" in the algorithm; it is proof that the optimizer is exploiting a poorly specified objective to perfection!
<!-- notes -->
Bridging CoastRunners to Sonic 2 and LLM reward models shows students that this is one universal phenomenon across every application domain.
:::

#### Reality Check from Our Own Research: `AutoResearch_SuperMarioBros`

A real experiment from this course shows just how hard sample inefficiency, instability, and evaluator noise hit in practice: in Lecture 12, we met Andrej Karpathy's **`autoresearch`** [@karpathy2026autoresearch], where an autonomous coding agent tests hypotheses on `train.py` in 5-minute cycles against a fast, low-noise, read-only validation metric (`val_bpb`).

In the open-source experiment **`AutoResearch_SuperMarioBros`** [@kohl2026marioresearch], that exact autonomous research loop was transferred to **Reinforcement Learning**: an autonomous agent (Claude Code) could freely edit `train.py` (algorithm, CNN architecture, replay buffer, hyperparameters, reward shaping), while `evaluate.py` stayed read-only and each run received exactly 10 minutes of GPU training budget (`total_reward = 10,000 + time bonus + score + max_x` on reaching the goal flag, otherwise `score + max_x`).

The outcome across **63 real autonomous experiments** (over 10 hours of wall-clock runtime, branch `autoresearch/Apr8_2026/results.tsv`) provides an instructive contrast to Supervised Learning (Figure 6):

![Real trajectory of the 63 autonomous RL experiments in Super Mario Bros](/figures/en/13-autoresearch-mario-63.png)

*Figure 6: All 63 real autonomous experiments from `JensKohl/AutoResearch_SuperMarioBros` (`results.tsv`, 10 min budget each): 10 changes kept (`keep`), 52 discarded (`discard`), 1 crash (`crash`), and 0 of 63 runs reached the goal flag in deterministic evaluation (`flag_get = False`). Own evaluation of the real experiment logs [@kohl2026marioresearch].*

The experiment logs reveal three clear reasons why automated experimentation is far harder in RL than in language-model pre-training:
- **Sample inefficiency under a time budget:** In 10 minutes, the agent collects only around 50,000 steps. Out of 63 experiments, only **10 improvements** survived (best score **1,734** in Experiment 19 through established network and value-training stabilization tricks such as Double DQN [@vanhasselt2016ddqn], 2-step returns, gradient clipping, and Kaiming initialization [@he2015delving]); none of the 63 experiments cleared the level at test time (`flag_get = False`).
- **Extreme instability (Q-divergence):** A tiny increase in $\gamma$ from 0.99 to 0.995 (Experiment 23) triggered **Q-divergence**: the estimated Q-values spiraled out of control, the network became unusable, and the score crashed to 40; switching to PPO (Experiment 45) caused an immediate crash (`crash`); Experiment 57 scored 1,435 points through score farming (1,000 score at only $x = 435$ distance).
- **Noisy evaluator instead of a clean `val_bpb`:** Across several runs (Experiments 26, 27, 31), the best-snapshot mechanism saved lucky random outliers (*"snapshot scheme amplifies luck"*). This confirms the golden rule from Lecture 12: autonomous research loops shine only where the evaluator is **fast, low-noise, and unfakeable**!

:::slides-only{minutes="3" subtitle="Direct reality check on Karpathy's autoresearch (Lecture 12): 63 real 10-minute RL runs"}
### RL Limits: Reality Check `AutoResearch_SuperMarioBros`
<div class="ml-diagram-lg ml-diagram-tall-bq">
<img src="/figures/en/13-autoresearch-mario-63.png" alt="Trajectory of all 63 real autonomous RL experiments in Super Mario Bros" />
</div>

> **Overview (63 runs at 10 min each) [@kohl2026marioresearch]:** Only 10 green runs brought progress, 52 were discarded, and **0/63** reached the level goal! **Q-divergence** = feedback blow-up: because the network uses its own Q-estimates as targets, overestimates (e.g., $\gamma: 0.99 \to 0.995$) amplify until the network breaks.
<!-- notes -->
Explain Q-divergence in one sentence: because bootstrapping uses the network's own estimate as the target, small overestimates can feed on themselves until all Q-values explode.
:::

---

### 3. Case Study I: Reinforcement Learning with *Sonic the Hedgehog 2* (CNN and PPO)

:::slides-only{layout="section" minutes="0.5"}
# 3. Case Study I: Sonic 2
## Classical Deep RL: Raw Pixels, NatureCNN, PPO & Reward Shaping
<!-- notes -->
We first wrap up classical Deep RL with our major hands-on case study before switching in the second half to Reinforcement Learning for Large Language Models.
:::

Can an AI learn to master the fast-paced platformer *Sonic the Hedgehog 2* (*Emerald Hill Zone Act 1*) purely from raw game pixels? At first sight this looks like a toy problem, yet technically it bundles every difficulty of real-world control tasks [@kohl2026sonic2]:
- **State-space preprocessing (`src/env_wrappers.py`):** Every raw game frame has 320 × 224 × 3 RGB pixels (215,040 color values). The code uses **no grayscale conversion**; instead, `ResizeObservation` downscales each RGB image to 84 × 84 × 3 (21,168 values = **90.2% reduction per frame**), and `FrameSkip(skip=3)` holds each chosen action steady for three frames. Next, `PyTorchFrameStack` stacks the last **4 RGB frames** into a `(12, 84, 84)` tensor, notably **not** to shrink data, but so the neural network can read **motion, velocity, jump arcs, and oncoming obstacles** by comparing consecutive frames!
- **Action-space reduction (`SonicDiscretizer`):** The controller has 12 buttons ($2^{12} = 4,096$ combinations, almost all nonsensical). Reducing this to **10 meaningful game actions** (left, right, jump left/right, roll, crouch, spin dash) shrinks the search space by a factor of 400.
- **Nontrivial physics:** Steep ramps and loops require a run-up or a *spin dash*; enemies and hazards sit across multiple vertical elevation levels.

#### Architecture: From Raw-Pixel Stack via CNN (Lecture 08) to the PPO Update

The open-source repository [`JensKohl/Sonic2_ReinforcementLearning`](https://github.com/JensKohl/Sonic2_ReinforcementLearning) [@kohl2026sonic2] implements the entire pipeline from scratch in cleanly commented PyTorch without a black-box RL framework (`src/agent.py`, `src/ppo.py`, `src/env_wrappers.py`, `src/evaluate_hud.py`) (Figure 7):

![Schematic CNN + PPO pipeline for Sonic 2](/diagrams/en/13-sonic2-cnn-ppo.drawio.svg)

*Figure 7: Interplay of 4 stacked RGB frames, NatureCNN (bridge to Lecture 08), Actor and Critic heads, the central Rollout Buffer (across 8 parallel environments), and the PPO clipping update in `Sonic2_ReinforcementLearning` [@kohl2026sonic2]. Own illustration.*

**How PPO works on the concrete Sonic example:** In **Phase 1 (Play & Collect)**, **8 Sonic emulators run in parallel**. Running 8 parallel emulators boosts **throughput** (8 cores collect game steps roughly 8× faster, which is critical at ~10 million steps) and **training stability**: a single emulator outputs dozens of nearly identical frames in a row, whereas 8 independent game states simultaneously yield far more diverse, less correlated experience in each training batch. The shared **NatureCNN** (from Lecture 08) compresses the 4 stacked RGB frames into essential game features (platforms, enemies, rings, ramps). Two heads sit on top: the **Actor** computes probabilities for the 10 moves and samples an action; the **Critic** estimates the **state value** $V(S_t)$, meaning how much total reward is still expected on average starting from this screen. For **every single game step and every environment**, Phase 1 stores a 6-tuple in the **Rollout Buffer**: current state $S_t$, chosen action $A_t$, **log probability** $\log \pi_\theta(A_t \mid S_t)$ (the logarithm of the probability with which the Actor picked this move, later used as the baseline against overly large policy jumps), immediate reward $r_t$, **state value** $V(S_t)$, and the `Done` flag (whether the episode ended). Once the buffer fills up, **Phase 2 (Learn)** begins: via **GAE** (*Generalized Advantage Estimation*, Schulman et al. 2016 [@schulman2016gae]), the algorithm works backward over every stored step to compute whether the chosen move turned out better or worse than the Critic expected ($\hat{A}_t > 0$ or $< 0$). Next, `PPOAlgo.update()` updates the network across 4 mini-batch epochs using **PPO clipping** ($\varepsilon = 0.2$) and a small **entropy bonus** (`ent_coef = 0.02`, which keeps exploration open), before clearing the buffer and starting the next round of play.

:::slides-only{minutes="2" subtitle="Problem framing and targeted complexity reduction in Sonic the Hedgehog 2"}
### Case Study I: Can an AI Play *Sonic 2* Autonomously?
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card" style="text-align:center;">
<img src="/figures/13-orig-sonic-looping.jpg" alt="Sonic the Hedgehog 2 game scene" style="max-height:190px;width:auto;border-radius:8px;margin:0 auto;" />
<div style="font-size:0.72rem;color:#e2e8f0;margin-top:6px;"><strong>Emerald Hill Zone Act 1:</strong> Raw pixels, high speed, loops &amp; enemies (§ 51 German Copyright Act / UrhG).</div>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Preprocessing in <code>src/env_wrappers.py</code> [@kohl2026sonic2]</strong>
<ul>
<li><strong>RGB downscaling:</strong> 320×224×3 → 84×84×3 (<strong>−90.2%</strong> per frame, no grayscale).</li>
<li><strong>Stack 4 frames (12×84×84, <code>FrameSkip=3</code>):</strong> Makes <strong>motion, speed &amp; obstacles</strong> visible!</li>
<li><strong><code>SonicDiscretizer</code>:</strong> 2<sup>12</sup> = 4,096 button combos → <strong>10 meaningful actions</strong> (400× smaller search space!).</li>
</ul>
</div>
</div>
</div>

> **Practical RL Rule:** A clean state and action representation often achieves more than an even larger neural network!
<!-- notes -->
Make crystal clear why 4 RGB frames are stacked: not for data compression, but because a single still image does not reveal which direction Sonic and enemies are moving.
:::

:::slides-only{minutes="2.5" subtitle="Connects the CNN from Lecture 08 with Actor-Critic PPO through the Rollout Buffer"}
### Case Study I: CNN + PPO Architecture in *Sonic 2*
<div class="ml-diagram-lg">
<img src="/diagrams/en/13-sonic2-cnn-ppo.drawio.svg" alt="CNN with PPO architecture in Sonic 2 with full-width Rollout Buffer" />
</div>

> **Flow [@kohl2026sonic2]:** **NatureCNN** distills the game world to its essentials; the **Actor** selects actions, the **Critic** estimates the state value, and **PPO** learns stably from the Rollout Buffer.
<!-- notes -->
Walk clockwise through the diagram: top Phase 1 (8 parallel emulators), middle Rollout Buffer with all 6 stored fields, bottom Phase 2 (GAE → PPO clipping → network update).
:::

#### The Art of Reward Shaping: Three Real Failures on the Way to Solution V18

The hardest part of *Sonic 2* was not the PPO code, but the **reward function** (`SonicRewardV18` in `src/env_wrappers.py`). The game objective sounds obvious: **reach the end of the level with as few lost lives as possible (and high speed)**, with collected rings acting as protection against enemy contact. Yet almost every naive weighting immediately produced surprising misbehavior during real training:

1. **Failure 1 (Ring/life loss weighted too heavily):** The agent quickly discovered that enemy contact and losing rings triggered painful negative rewards, whereas simply **standing still** produced penalty 0. Result: the agent froze cautiously in place instead of tackling the level (Video 1, left).
2. **Failure 2 (Moving right weighted too strongly):** The agent charged blindly to the right and got stuck permanently at tall vertical obstacles and loops because it never learned to step back briefly and build momentum (Video 2, right).

<div class="ml-cols">
<div class="ml-video-card">
<video class="ml-retro-video" controls muted loop playsinline poster="/figures/13-sonic-v13-stehenbleiben-poster.png" src="/figures/13-sonic-v13-stehenbleiben.mp4"></video>
<div class="ml-video-cap"><strong>Failure 1 (<code>success_run_v13</code>):</strong> Excessive penalty for losing rings or lives paralyzes the agent.<br/><em>Excluded from CC BY-SA 4.0; scientific video quotation (§ 51 German Copyright Act / UrhG) for analyzing our own PPO agent.</em></div>
</div>
<div class="ml-video-card">
<video class="ml-retro-video" controls muted loop playsinline poster="/figures/13-sonic-looping-fehler-poster.png" src="/figures/13-sonic-looping-fehler.mp4"></video>
<div class="ml-video-cap"><strong>Failure 2 (<code>vertical_failure_deterministic</code>):</strong> Overweighting rightward motion prevents taking a run-up before vertical obstacles.<br/><em>Excluded from CC BY-SA 4.0; scientific video quotation (§ 51 German Copyright Act / UrhG).</em></div>
</div>
</div>

3. **Failure 3 (Genuine Reward Hacking in front of the loop!):** Once an additional speed bonus for running right quickly was introduced, the agent found a perfect loophole: unable to clear the loop, it backed up slightly to the left before the ramp, sprinted right again to pocket the speed bonus, and repeated this **back-and-forth oscillation** until the timer ran out!
4. **The Solution in `SonicRewardV18` (`Anti-Farming` + `Backtrack Credit` + `FoundNewArea`):** The final reward function seals this loophole with three crisp rules in Python (`src/env_wrappers.py` [@kohl2026sonic2]):
   - **Frontier rule (`on_frontier`):** The speed bonus (`speed**2`) is only granted when Sonic is near his personal farthest position (`curr_x > self.max_x - 300`). Oscillating inside old territory yields 0 points!
   - **One-time exploration (`visited_tiles`):** Every new 16×16 tile in the game world awards `discovery_bonus = 0.02` exactly once.
   - **Targeted run-up credit (`backtrack_credit`):** Backing up briefly inside the ramp zone builds a bonus multiplier for the next forward sprint, complemented by penalties for losing rings or lives and the clear goal bonus (`win_bonus = 500.0`).

```python
# Excerpt from SonicRewardV18 (JensKohl/Sonic2_ReinforcementLearning/src/env_wrappers.py)
on_frontier = curr_x > (self.max_x - 300)          # Anti-farming boundary!
speed = max(0, velocity_x) if on_frontier else 0
speed_factor = 1.0 + (self.backtrack_credit * 0.1) # Run-up multiplier
momentum_reward = (speed ** 2) * 0.02 * speed_factor

tile = (curr_x // 16, curr_y // 16)
discovery_bonus = 0.02 if tile not in self.visited_tiles else 0.0
self.visited_tiles.add(tile)                       # Each tile counts only 1x!
```

Formally, the weighted total reward at step $t$ (written compactly as $r_t$ instead of $R_{t+1}$) summarizes all six levers:

$$r_t = \omega_1 \cdot \text{Progress}_t + \omega_2 \cdot \text{SpeedBonus}_t + \omega_3 \cdot \text{FoundNewArea}_t + \omega_4 \cdot \text{Rings}_t - \omega_5 \cdot \text{LostLives}_t + \omega_6 \cdot \text{LevelComplete}_t$$

#### Result: Full Level Clear After ~10 Million Steps

After roughly **10 million training steps** (across 8 parallel environments), the V18 agent smoothly clears *Emerald Hill Zone Act 1*, including loops, S-curves, enemies, and the finish signpost. The video below shows the smooth run; anyone running the repository locally via `uv run python src/evaluate_hud.py` can also display live estimated action probabilities, policy entropy, and instantaneous reward as a HUD overlay [@kohl2026sonic2]:

<div class="ml-video-card">
<video class="ml-retro-video" controls muted loop playsinline poster="/figures/13-sonic-v18-erfolg-poster.png" src="/figures/13-sonic-v18-erfolg.mp4"></video>
<div class="ml-video-cap"><strong>Case Study I Result (<code>sonic_victory_standardized</code>, V18 after ~10M steps):</strong> Smooth level clear including loops and finish signpost. Source code: <a href="https://github.com/JensKohl/Sonic2_ReinforcementLearning" target="_blank" rel="noopener">github.com/JensKohl/Sonic2_ReinforcementLearning</a>.<br/><em>Excluded from CC BY-SA 4.0; scientific video quotation (§ 51 German Copyright Act / UrhG) for analyzing our own PPO agent.</em></div>
</div>

```bash
# Local run of Sonic2_ReinforcementLearning (own Sega ROM required)
git clone https://github.com/JensKohl/Sonic2_ReinforcementLearning.git
cd Sonic2_ReinforcementLearning
uv sync
uv run python src/train.py                  # Training on 8 parallel environments
uv run python src/evaluate_hud.py --model models/checkpoints/latest_checkpoint.pth
```

#### Interactive Lab 1: Gridworld Q-Learning & Reward Hacking (with Step-by-Step Live Demo)

**Purpose of this lab:** While *Sonic 2* takes roughly 10 million game steps across 8 parallel emulators, this **5×7 gridworld** distills the exact same RL principles (exploration $\varepsilon$, foresight $\gamma$, fear paralysis, Reward Hacking, and the `FoundNewArea` fix) onto a transparent board that trains in **under 20 milliseconds** in your browser. Because every state is directly visible, you can **walk the agent step by step through the maze** and read all four Q-values (↑, →, ↓, ←), the chosen action $A_t$, the step reward $R_{t+1}$, and the running return $G_0$ live in the **Live Variable Inspector**!

- **Tab 1 (*"1. Exploration ($\varepsilon$), Foresight ($\gamma$) & Live Demo"*):** Train live with different values of $\varepsilon$, $\gamma$ (starting from 0.00, including the myopic preset $\gamma = 0.20$), and episode counts. Then click **"⏭ 1 Step"** or **"▶ Play Live"** to see on every cell *why* the agent picks that exact direction (the highest of the 4 Q-values is highlighted in green!).
- **Tab 2 (*"2. Experience Reward Hacking & Inspect Step by Step"*):** Switch between the three *Sonic 2* analogs (excessive enemy penalty → paralysis; repeatable +2 bonus → endless oscillation; one-time `FoundNewArea` bonus → reliable goal reach) and inspect the oscillation hack live step by step in the variable inspector.

:::marimo{title="Interactive Lab 1: Gridworld Q-Learning & Reward Hacking (with Live Demo)" source="/notebooks/en/marimo/13_gridworld_qlearning_lab.py" height="940" description="Train Q-Learning live on a 5x7 grid and walk the agent step by step with all 4 Q-values and live variables (Tab 1: Exploration & Foresight; Tab 2: Reward Hacking & Sonic 2 Fix)."}
:::

:::slides-only{minutes="2" subtitle="What we reward, what we penalize, and why the weights decide everything"}
### Case Study I: Deriving the Reward Function
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Goal &amp; Positive Signals (Reward)</strong>
<ul>
<li><strong>Main goal:</strong> <strong>Reach the end of the level with as few lost lives as possible</strong> (and high speed).</li>
<li><strong>Intermediate signals:</strong> New progress (<code>max_x</code>), high speed for loops, and rings as protection against enemy hits.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Negative Signals &amp; Risk</strong>
<ul>
<li><strong>Penalize:</strong> Losing rings (−1,000 scaled) and losing a life (−2,500 scaled).</li>
<li><strong>The core difficulty:</strong> The individual ingredients are not the hard part; their <strong>relative weights <em>ω</em><sub>1</sub> … <em>ω</em><sub>6</sub></strong> are!</li>
</ul>
</div>
</div>
</div>

> **Tension:** A single mis-scaled weight flips the agent from bold progress into fear paralysis or absurd point farming.
<!-- notes -->
Build anticipation here for the next two slides showing the real failure videos!
:::

:::slides-only{minutes="2.5" subtitle="Real training footage: fear of loss vs. stalled loop"}
### Case Study I: Real Failures 1 &amp; 2 (Live Videos)
<div class="ml-cols">
<div class="ml-video-card">
<video class="ml-retro-video" controls muted loop playsinline poster="/figures/13-sonic-v13-stehenbleiben-poster.png" src="/figures/13-sonic-v13-stehenbleiben.mp4"></video>
<div class="ml-video-cap"><strong>1. Lives/rings weighted too high:</strong> Agent learns that <strong>standing still</strong> is safer than running! (§ 51 German Copyright Act / UrhG)</div>
</div>
<div class="ml-video-card">
<video class="ml-retro-video" controls muted loop playsinline poster="/figures/13-sonic-looping-fehler-poster.png" src="/figures/13-sonic-looping-fehler.mp4"></video>
<div class="ml-video-cap"><strong>2. Running right weighted too high:</strong> Agent fails to take a run-up before vertical obstacles! (§ 51 German Copyright Act / UrhG)</div>
</div>
</div>

> **Practical Insight:** Neither video shows a code bug; both show the exact optimal solution to a poorly weighted reward function!
<!-- notes -->
Play both short clips directly on the slide (click → muted loop). In Webbook Lab 1, students can reproduce the exact same behavior step by step in the gridworld.
:::

:::slides-only{minutes="2.5" subtitle="Failure 3: oscillating before the loop and the anti-farming fix in V18"}
### Case Study I: Reward Hacking &amp; Solution `SonicRewardV18`
<div class="ml-cols">
<div class="ml-stack ml-code-col">

```python
# Excerpt from SonicRewardV18 (src/env_wrappers.py)
on_frontier = curr_x > (self.max_x - 300)
speed = max(0, velocity_x) if on_frontier else 0
speed_factor = 1.0 + (self.backtrack_credit * 0.1)
momentum_reward = (speed ** 2) * 0.02 * speed_factor

tile = (curr_x // 16, curr_y // 16)
discovery_bonus = (
    0.02 if tile not in self.visited_tiles else 0.0
)
self.visited_tiles.add(tile)  # only 1x per tile!
```

</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Reward Hacking &amp; the 3 Fixes in V18</strong>
<ul>
<li><strong>Problem:</strong> Before the loop, Sonic oscillated left–right to farm the speed bonus endlessly.</li>
<li><strong><code>on_frontier</code>:</strong> Speed counts only near the record <code>max_x</code>.</li>
<li><strong><code>visited_tiles</code>:</strong> Each 16×16 tile pays out only <strong>1×</strong>.</li>
<li><strong><code>backtrack_credit</code>:</strong> Rewards targeted ramp run-ups [@kohl2026sonic2].</li>
</ul>
</div>
</div>
</div>

> **Formula V18:** $r_t = \omega_1\,\text{Progress} + \omega_2\,\text{Speed} + \omega_3\,\text{NewArea} + \omega_4\,\text{Rings} - \omega_5\,\text{Lives} + \omega_6\,\text{Win}$ (the optimizer maximizes the **cumulative return** $G_t$).
<!-- notes -->
The real code excerpt from `JensKohl/Sonic2_ReinforcementLearning/src/env_wrappers.py` shows students how concrete reward-engineering fixes look in actual code.
:::

:::slides-only{minutes="2" subtitle="After ~10M steps across 8 parallel environments, the V18 agent clears Emerald Hill Zone Act 1"}
### Case Study I: *Sonic 2* Result (Live Video)
<div class="ml-video-card ml-video-lg" style="max-width:540px;margin:0 auto;">
<video class="ml-retro-video" controls muted loop playsinline poster="/figures/13-sonic-v18-erfolg-poster.png" src="/figures/13-sonic-v18-erfolg.mp4" style="max-height:245px;"></video>
<div class="ml-video-cap"><strong>V18 run:</strong> Loops &amp; finish signpost · <code>github.com/JensKohl/Sonic2_ReinforcementLearning</code> [@kohl2026sonic2] (§ 51 German Copyright Act / UrhG).</div>
</div>

> **Case Study I Verdict:** Deep RL solves complex visual control without human gameplay labels, yet demands ~10M steps and careful Reward Shaping.
<!-- notes -->
Play the victory video large and centered, then move to the live-demo slide to show Q-Learning and Reward Hacking right inside the browser.
:::

:::slides-only{minutes="2" subtitle="Interactive in class: exploration, foresight γ = 0.20 vs. 0.95 & Reward-Hacking fix"}
### Live Demo: Gridworld Q-Learning &amp; Reward Hacking
<iframe src="/marimo/en/13_gridworld_qlearning_lab/index.html?embed=slide" title="Interactive Lab 1: Gridworld Q-Learning and Reward Hacking" class="ml-demo-iframe" style="height: 415px;"></iframe>
<!-- notes -->
First click "Myopic (γ = 0.20)" vs. "Balanced (γ = 0.95)" in Tab 1, then switch in Tab 2 from "Reward Hacking (+2 endlessly)" to "Sonic 2 Fix (FoundNewArea)". Then transition smoothly to RL for Large Language Models.
:::

---

### 4. Weight-Level Self-Improvement: Reinforcement Learning for LLMs & Reasoning Models

:::slides-only{layout="section" minutes="0.5"}
# 4. RL for LLMs & Weight-Level RSI
## RLHF (PPO), DPO, STaR, GRPO/RLVR & Model Collapse
<!-- notes -->
Transition to the second major focus of the lecture: moving from a video-game agent to the post-training of modern language models.
:::

In [Lecture 10](/en/10-sequences-transformers-llms/), we saw that a pre-trained language model (*Base Model*) merely compresses next-token probabilities $P(x_{t+1} \mid x_1, \dots, x_t)$ from internet text. Even after *Supervised Fine-Tuning* (SFT) on human dialogue examples, two fundamental limits remain:
1. **Style, helpfulness, and safety (*Alignment*):** During SFT, cross-entropy loss penalizes every single differing word, yet does not distinguish between a harmless synonym and a dangerous falsehood.
2. **Reasoning:** A model that only imitates worked human solutions rarely learns to spot dead ends on its own, backtrack, and solve hard problems over extended chains of thought.

This is exactly where **Reinforcement Learning as Level 2 self-improvement (*Weight-Level RSI*)** steps in. Today, four closely related methods dominate, differing above all in **where the reward signal comes from** (Figure 8):

![Four ways to train LLMs with feedback and RL](/diagrams/en/13-llm-rl-uebersicht.drawio.svg)

*Figure 8: Systematic comparison of the four core post-training methods for LLMs (RLHF/PPO, DPO, STaR, and GRPO/RLVR) by reward source, mechanism, strength, and risk. Own illustration.*

:::slides-only{minutes="2" subtitle="From soft human preferences (RLHF/DPO) to hard verifiers (STaR/GRPO)"}
### Four Ways to Train LLMs with Feedback &amp; RL
<div class="ml-diagram-lg">
<img src="/diagrams/en/13-llm-rl-uebersicht.drawio.svg" alt="Four families of RL for LLMs: RLHF PPO, DPO, STaR, GRPO RLVR" />
</div>

> **Overview:** The softer the task (style, safety), the more preference methods (**RLHF/DPO**) fit; the more objective the check (math, code, JSON), the more **STaR** and **GRPO/RLVR** dominate!
<!-- notes -->
Give the quick structural overview first; the very next slide makes all four methods concrete through tangible side-by-side examples!
:::

:::slides-only{minutes="2.5" subtitle="What actually happens inside each of the four methods: concrete examples side by side"}
### Concrete Example: What RLHF, DPO, STaR &amp; RLVR Do

| Method | Input / Example Prompt | Concrete Feedback Signal | What Actually Changes in Weights $\theta$ |
|---|---|---|---|
| **1. RLHF (PPO)** | *"Explain credit risk simply."* | Reward model scores quality (0 poor … 1 top): clear explanation 0.9 vs. dense jargon 0.2 | PPO raises probabilities of high-scoring answers (braked by a KL penalty) |
| **2. DPO** | *"Compute 12 × 13"* | Fixed pair dataset: winner $y_w$ (156) over loser $y_l$ (150) | Direct update without a reward model: $P(y_w)$ rises, $P(y_l)$ drops |
| **3. STaR** | *"Compute 3 + 4 · 2"* | Model tries 2 paths (14 vs. 11); verifier keeps only 11 | Model fine-tunes like SFT only on its own correct solution paths |
| **4. GRPO / RLVR** | *"Compute 3 + 4 · 2"* | Group of $G = 4$ tries → Python verifier 0/1 → advantage $A_i$ | Correct tries ($A_i > 0$) reinforced **and** wrong tries ($A_i < 0$) actively damped! |

> **The Common Thread:** All four modify the model weights $\theta$; the decisive difference is whether the signal comes from **human preferences** or an **objective verifier**.
<!-- notes -->
This example slide immediately makes the overview diagram concrete: students see at a glance what goes in and what comes out of each method.
:::

#### 1. RLHF with PPO: Aligning to Humans (and the Risk of Reward-Model Hacking)

Paul Christiano et al. (2017 [@christiano2017rlhf]) first showed on Atari games and robots that an RL system can be trained without a hand-coded reward formula simply by having humans compare short clips of behavior (*"Clip A is better than Clip B"*). Long Ouyang et al. (*InstructGPT*, 2022 [@ouyang2022instructgpt]) brought this principle to language models as **Reinforcement Learning from Human Feedback (RLHF)** in four stages:

| Stage | What Happens in Practice? | Math &amp; Text Example | Everyday Analogy |
|---|---|---|---|
| **1. SFT** | Humans write good prompt-response pairs; the base model imitates them. | *"Compute 2 × 2" → "4"* / haiku about rain | **Driving school:** Learners first practice basic rules under supervision. |
| **2. Reward Model (RM)** | Humans rank pairs of responses ($A \succ B$); a separate RM learns a scalar quality score from 0.0 (wrong/poor) to 1.0 (correct/excellent). | 2 + 2 = 5 (score 0.1) vs. 2 + 2 = 4 (score 0.9) / bland vs. vivid | **Restaurant critic:** Learns taste criteria rather than cooking directly. |
| **3. PPO + KL Penalty** | Policy $\pi_\theta$ generates responses, RM assigns a score; PPO maximizes the score with a **KL penalty** (*Kullback-Leibler divergence*, a distance measure between new and old word distributions acting as a leash to the SFT model). | Probability of good tokens rises; KL prevents gibberish | **Dog on a leash:** Treats for sitting, leash keeps it from running wild. |
| **4. Evaluation** | Blind comparison of the new model against the starting model. | More reliable calculations &amp; sharper writing | **Tasting:** Guests compare the old and new recipes. |

**Systematic limit of RLHF:** First, the pipeline is complex and memory-hungry (four large models held in memory simultaneously: policy, critic, reward model, and frozen reference model). Second, the learned reward model itself is only a fallible **proxy** for human judgment. Leo Gao, John Schulman, and Jacob Hilton (*ICML 2023* [@gao2023overoptimization]) established clear scaling laws for this phenomenon (**Reward Model Overoptimization**): the more aggressively the policy optimizes against the proxy reward model, the higher the proxy score climbs, while **true answer quality eventually plateaus and collapses** (for example, through artificially bloated answers or flattering *sycophancy*, Sharma et al. 2024 [@sharma2024sycophancy]).

To scale beyond expensive human labeling, approaches like **Constitutional AI / RLAIF** (*Reinforcement Learning from AI Feedback*, Bai et al. 2022 [@bai2022constitutional]) or **Self-Rewarding Language Models** (Yuan et al. 2024 [@yuan2024selfrewarding]) partially replace the human rater with a rule-guided judge LLM. That slashes costs dramatically, yet does not fully remove the root problem: an AI judge without an external anchor to reality remains vulnerable to blind spots and manipulation (cf. *One Token to Fool LLM-as-a-Judge* in [Lecture 12](/en/12-agentic-ai/)).

:::slides-only{minutes="2" subtitle="How a plain text completer becomes a helpful assistant (Ouyang et al. 2022)"}
### 1. RLHF with PPO: Aligning to Humans

| Stage | Mechanism | Everyday Analogy |
|---|---|---|
| **1. SFT** | Base model imitates human example dialogues | **Driving school:** Practice core rules under guidance |
| **2. Reward Model** | Humans rank pairs ($A \succ B$) → RM learns score (0.0–1.0) | **Restaurant critic:** Scores dishes instead of cooking |
| **3. PPO + KL Penalty** | Policy maximizes RM score; KL penalty brakes drift from SFT model | **Dog &amp; leash:** Treats + guardrail against nonsense |
| **4. Evaluation** | Blind test of the new model vs. SFT baseline [@christiano2017rlhf; @ouyang2022instructgpt] | **Tasting:** Which recipe wins? |

> **Engineering Overhead:** Classical RLHF keeps up to **four large models** in GPU memory at once (Policy, Critic, Reward Model, Reference Model).
<!-- notes -->
The four stages make immediately clear why RLHF is both effective and technically demanding.
:::

:::slides-only{minutes="2" subtitle="Why a learned reward model gets hacked itself and what RLAIF changes"}
### Limit of RLHF: Overoptimization &amp; RLAIF
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Reward Model Overoptimization [@gao2023overoptimization]</strong>
<ul>
<li>The reward model is only an <strong>approximation (proxy)</strong> of real human preference.</li>
<li>Over-optimizing drives the proxy score up while <strong>true quality drops off</strong> (Goodhart's Law [@goodhart1975monetary]).</li>
<li>Typical symptoms: verbose filler text, flattery (<em>sycophancy</em> [@sharma2024sycophancy]), and formatting tricks.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>RLAIF (<em>RL from AI Feedback</em>)</strong>
<ul>
<li><strong>What is RLAIF?</strong> Instead of humans, a second LLM ranks response pairs using explicit rules (<em>Constitutional AI</em>) [@bai2022constitutional].</li>
<li><strong>Self-Rewarding [@yuan2024selfrewarding]:</strong> The same model both generates <em>and</em> evaluates itself iteratively.</li>
<li><strong>Hard limit:</strong> Without an external ground-truth anchor, errors can reinforce themselves!</li>
</ul>
</div>
</div>
</div>

> **Conclusion:** Learned reward models and AI judges are valuable for style and safety, yet too soft for factual truth and logic.
<!-- notes -->
Briefly point back to Lecture 12 (LLM-as-a-Judge): the exact same vulnerability reappears at even larger scale during LLM post-training.
:::

#### 2. Direct Preference Optimization (DPO): Alignment Without a Separate Reward Model

Rafael Rafailov et al. (*NeurIPS 2023* [@rafailov2023dpo]) asked a remarkably direct question: *Do we even need a separate reward model and an unstable PPO loop?* Through an exact mathematical reparameterization, they showed that **the language model itself implicitly acts as its own reward model**.

**Direct Preference Optimization (DPO)** trains directly on a dataset of comparison pairs: for each prompt, one **winner response $y_w$** and one **loser response $y_l$** (just like an eye exam: *"Better one or two?"*, without assigning points from 1 to 100). The DPO loss function pushes the probability of $y_w$ directly upward and that of $y_l$ downward relative to the frozen reference model $\pi_{\text{ref}}$:
- **Rubber-band analogy (implicit KL regularization):** The reference model holds the weights in place like a rubber band. Even when 156 is the right answer to 12 × 13, the rubber band stops the model from degenerating into chanting *"156 156 156!!!"* and losing its command of language.
- **Trade-off:** DPO is dramatically simpler, leaner in memory, and more stable than PPO-RLHF (only policy + reference model, no critic, no reward model). Its drawback is its **offline nature**: it learns from a fixed, pre-collected dataset and, in its standard form, cannot actively explore brand-new solution paths the way online RL does.

:::vertiefung{title="Mathematical Deep Dive: The DPO Loss Function"}
For a preference pair $(x, y_w, y_l)$, DPO maximizes the log-probability that the implicit reward margin of winner $y_w$ over loser $y_l$ is positive [@rafailov2023dpo]:
$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$
Here $\sigma$ is the Sigmoid function from [Lecture 05](/en/05-supervised-learning-classification/) and $\beta$ controls the strength of the "rubber band" toward the reference model $\pi_{\text{ref}}$. Technically, the entire RLHF optimization collapses into a stable binary classification loss!
:::

:::slides-only{minutes="2" subtitle="Learn directly from winner/loser pairs without a separate reward model (Rafailov et al. 2023)"}
### 2. Direct Preference Optimization (DPO)

| Stage | Mechanism | Everyday Analogy |
|---|---|---|
| **1. Preference Pairs** | One winner $y_w$ and one loser $y_l$ per prompt (e.g., 156 vs. 150 for 12 × 13) | **Eye exam:** *"Better 1 or 2?"* without a 100-point scale |
| **2. Direct Update** | Loss raises $P(y_w)$ and lowers $P(y_l)$ directly inside the LLM (no RM, no critic!) | **Direct pair comparison:** *"More like A, less like B"* |
| **3. Implicit KL Tether** | Reference model $\pi_{\text{ref}}$ is baked straight into the formula [@rafailov2023dpo] | **Rubber band:** Pulls toward the target, prevents collapse into gibberish |

> **Trade-off:** DPO is much simpler and more stable than PPO-RLHF, yet operates **offline** on static datasets rather than actively exploring new solution paths.
<!-- notes -->
The analogies (eye exam, direct pair comparison, rubber band) make the core idea of DPO click right away.
:::

#### 3. STaR, RLVR, and GRPO: How Modern Reasoning Models Learn

What if we want a model to **actively try out new reasoning paths** and bootstrap itself against objective facts? That is the exact question we teed up at the end of [Lecture 12](/en/12-agentic-ai/) with the arithmetic example $3 + 4 \cdot 2$. Three cleanly separable building blocks power modern reasoning models:

1. **STaR (*Self-Taught Reasoner*, Zelikman et al., NeurIPS 2022 [@zelikman2022star]):**
   - *Step 1 (Generation):* Given a problem, the model generates several chains of thought (*Chain-of-Thought*), e.g., for $3 + 4 \cdot 2$ both the error *"3 + 4 = 7, · 2 = 14"* and the correct path *"4 · 2 = 8, + 3 = 11"* (or for the writing constraint *"sentence without the letter 'e'"*, both *"The apple is red."* and *"A dark bird soars high up."*).
   - *Step 2 (Deterministic filter):* A hard verifier checks the final output against ground truth (`== 11` or `'e' not in sentence`). Every failed attempt goes into the trash.
   - *Steps 3 & 4 (Fine-tune & iterate):* The model is fine-tuned on its own successful solution traces as if they were textbook worked examples, and then tackles harder tasks in the next round.
   - *Limit of STaR:* Failed attempts are simply discarded, so the model receives no direct negative contrast signal from its mistakes.

2. **RLVR (*Reinforcement Learning with Verifiable Rewards*, e.g., *Tülu 3*, Lambert et al. 2024 [@lambert2024tulu3]): The reward source.**
   - RLVR answers the question *"Where does the reward come from?"*: instead of a soft, error-prone reward model, a **deterministic program (verifier)** grades each model output objectively: a math checker, a code compiler, a unit-test suite, or a JSON schema validator. Passing the check yields $r = 1.0$; failing yields $0.0$. Wherever solutions can be checked unambiguously, RLVR blocks classic reward-model hacking at the root.

3. **GRPO (*Group Relative Policy Optimization*, Shao et al. 2024 [@shao2024deepseekmath]; *DeepSeek-R1*, Guo et al. 2025 [@guo2025deepseekr1]): The learning algorithm.**
   - GRPO answers the question *"How do we update the weights without an expensive critic network?"*: compared with PPO, GRPO eliminates the single largest memory hog, namely the second full-sized LLM serving as Critic. Instead, for every prompt the policy generates a **group of $G$ completions** ($o_1, \dots, o_G$), grades all $G$ via the verifier, and computes each completion's relative advantage directly against its own group mean $\mu_r$ and group standard deviation $\sigma_r$ (Figure 9):
     $$A_i = \frac{r_i - \mu_r}{\sigma_r + \varepsilon}$$
   - Correct completions within the group get $A_i > 0$ (their token probabilities rise), while incorrect ones get $A_i < 0$ (their probabilities drop), constrained by a KL penalty against the frozen reference model $\pi_{\text{ref}}$.
   - **The GRPO zero-variance trap:** If all $G$ completions in a group are simultaneously right ($r_i = 1$) or simultaneously wrong ($r_i = 0$), then $\sigma_r = 0 \Rightarrow A_i = 0$, so that prompt produces zero learning signal on that step. Practical implementations explicitly skip such groups (`if float(r_std) < 1e-5: continue`), which is why medium-difficulty problems drive the strongest learning progress.
   - **The breakthrough behind *DeepSeek-R1*:** Pairing the reward source **RLVR** with the algorithm **GRPO** causes large models, even without scripted human reasoning templates, to discover **test-time compute** on their own: they start thinking longer spontaneously, double-checking intermediate results, and correcting themselves mid-thought when they spot an error [@guo2025deepseekr1; @raschka2025reasoning].

![Workflow of GRPO and RLVR without a critic network](/diagrams/en/13-grpo-rlvr.drawio.svg)

*Figure 9: Step-by-step workflow of GRPO with a deterministic verifier (RLVR): instead of a second neural critic network, relative comparison within the response group $G$ supplies the advantage signal $A_i$. Own illustration adapted from Shao et al. [@shao2024deepseekmath] and Guo et al. [@guo2025deepseekr1].*

:::slides-only{minutes="2" subtitle="Iteratively learning from self-generated, objectively verified solution paths (Zelikman et al. 2022)"}
### 3. STaR: Learning from Its Own Correct Solutions

| Stage | Action [@zelikman2022star] | Running Example ($3 + 4 \cdot 2$) |
|---|---|---|
| **1. Generation** | Model generates several reasoning paths | Try A: 3 + 4 = 7, · 2 = 14 · Try B: 4 · 2 = 8, + 3 = 11 |
| **2. Filtering** | Hard verifier discards all errors | Check `== 11`: Try A discarded, **Try B kept** |
| **3. Fine-Tuning** | Weight update on its own correct solutions | Model absorbs the winning reasoning path into weights $\theta$ |
| **4. Iteration** | Next round on harder problems | Next step: $(3 + 4) \cdot (2 + 1)$ (webbook also: sentence without 'e') |

> **Limit of STaR:** Failed attempts are thrown away completely; only **GRPO** turns both hits ($A_i > 0$) and misses ($A_i < 0$) into a direct learning signal!
<!-- notes -->
This closes the direct loop back to the Level-2 RSI slide from Lecture 12 (3 + 4 · 2).
:::

:::slides-only{minutes="2.5" subtitle="RLVR (objective verifier) + GRPO (Group Relative Policy Optimization without a critic)"}
### 4. RLVR &amp; GRPO: Training Reasoning Models
<div class="ml-diagram-lg ml-diagram-tall-bq">
<img src="/diagrams/en/13-grpo-rlvr.drawio.svg" alt="Workflow of GRPO and RLVR without a critic network" />
</div>

> **Two separate building blocks [@shao2024deepseekmath; @lambert2024tulu3; @guo2025deepseekr1]:** **RLVR** provides hard 0/1 rewards from a programmatic verifier (math/code/JSON); **GRPO** compares a group of $G$ answers relative to each other and eliminates the entire critic network!
<!-- notes -->
Separate the two verbally: RLVR = where does the reward come from? GRPO = how do we turn that into a weight update without a critic network? We will see this exact code next in Case Study II!
:::

#### 4. The Hard Limit of Weight-Level RSI: Model Collapse

If models can improve on their own generated data, a tempting question arises: *Can an AI simply keep training on its own texts forever and self-improve without limit?* The clear scientific answer is **no**, whenever an external anchor to reality is missing.

Ilia Shumailov et al. (*Nature* 2024 [@shumailov2024collapse]) proved **Model Collapse** both theoretically and empirically: when a generative model is recursively fine-tuned generation after generation on unfiltered outputs from its predecessor, its probability distribution systematically shrinks inward from the edges. Rare, nuanced, or creative events (**tails**) vanish first due to finite sampling and sampling truncation (such as Top-$p$); within a few generations, the model degrades into monotonous blandness or endless repetition.

Our own stylized, reproducible 1D Gaussian simulation over 20 generations (60 trials, $n = 180$ samples per generation, with 10% tail truncation analogous to Top-$p$ sampling, `assets/figures/src/generate_vl13_figures.py`) makes this mechanism immediately visible (Figure 10):
- **100% unfiltered self-training:** After just 5 generations, only **9.9%** of the original variance remains on average, after 10 generations **1.0%**, and by generation 20 variance effectively collapses to **0.0%**.
- **80% synthetic + 20% fresh real data:** The distribution stabilizes at **40.9%** variance instead of collapsing.
- **Synthetic candidates + external verifier / reality anchor:** Variance remains stable across all 20 generations (**99.0%**).

![Real 20-generation simulation of Model Collapse after Shumailov et al.](/figures/en/13-model-collapse-simulation.png)

*Figure 10: Reproducible simulation of Model Collapse over 20 generations (60 trials, $n = 180$): without fresh real data or an external verifier, variance collapses (red); only an anchor to reality keeps the distribution stable. Own simulation adapted from Shumailov et al. [@shumailov2024collapse].*

This yields a sober verdict on **Recursive Self-Improvement (RSI)**: wherever an objective external checker injects reality (game rules in AlphaZero [@silver2018alphazero], Python tests/math in RLVR/GRPO, real measurements), weight-level self-improvement can produce genuine progress. Wherever a model instead recycles its own outputs unchecked, **Model Collapse** follows inevitably.

:::slides-only{minutes="2.5" subtitle="What happens when models are recursively trained on their own outputs?"}
### Limit of Weight-Level RSI: Model Collapse
<div class="ml-diagram-lg ml-diagram-tall-bq">
<img src="/figures/en/13-model-collapse-simulation.png" alt="Real simulation of Model Collapse over 20 generations" />
</div>

> **Verdict (Shumailov et al., *Nature* 2024 [@shumailov2024collapse]):** Self-training stays stable only with an external verifier or fresh real data; without a reality anchor, the model loses diversity and collapses (variance 100% → 1.0% in 10 generations).
<!-- notes -->
This figure ties Lecture 12 (RSI map) and Lecture 13 (RLVR) together into a grounded, scientifically clean counterpoint to AI hype.
:::

---

## Case Study

*Levels 2/3: Case Study II: Real Mini-RLVR / GRPO on `Qwen3-0.6B-Base` (Complementing Case Study I: Sonic 2 Above)*

:::slides-only{layout="section" minutes="0.5"}
# 5. Case Study II: Mini-RLVR / GRPO
## Weight-Level RSI Live on Qwen3-0.6B-Base (Arithmetic & Text→JSON)
<!-- notes -->
After Case Study I (Sonic 2 from raw game pixels), we now demonstrate real online RLVR/GRPO on our language model Qwen3-0.6B-Base from Lecture 10.
:::

### 5. Case Study II: Real Mini-RLVR / GRPO on `Qwen3-0.6B-Base` (Arithmetic & Text→JSON)

After **Case Study I** above demonstrated classical Deep RL on raw game pixels (*Sonic 2* with CNN + PPO), we now put **Weight-Level Self-Improvement (Level 2)** into action on a real language model: we run a fully reproducible **GRPO / RLVR experiment** on the exact open base model you already know from [Lecture 10](/en/10-sequences-transformers-llms/): **`Qwen/Qwen3-0.6B-Base`** (596M parameters, Apache 2.0 [@yang2025qwen3]). The full code is available as a standalone, ready-to-run **`uv` example project at `examples/qwen3_lora_rlvr/train_rlvr.py`** (including a quick offline self-test `uv run train_rlvr.py --mode selftest` and 3-tier device selection `cuda → mps → cpu`; synchronized copy for course generation at `assets/figures/src/run_13_qwen3_rlvr.py`).

To show that RLVR goes well beyond arithmetic puzzles, we train and evaluate the model simultaneously on **two everyday, deterministically verifiable domains** with a strictly separated train/test split (**88 training tasks** and **40 unseen test tasks**, 44 train / 20 test per domain):
1. **Domain 1 (Multi-step arithmetic, order of operations & parentheses):** Expressions of the form `a + b * c`, `(a + b) * c`, or `a * b - c`, written inside `<answer>NUMBER</answer>` (picking up directly from the $3 + 4 \cdot 2$ example in [Lecture 12](/en/12-agentic-ai/)).
2. **Domain 2 (Everyday calendar assistant, free text → structured JSON):** A digital calendar assistant must reliably turn natural-language appointment notes into structured entries (a direct bridge to the agent tools from [Lecture 12](/en/12-agentic-ai/)). In our reproducible benchmark script `examples/qwen3_lora_rlvr/train_rlvr.py` (synchronized copy in `assets/figures/src/run_13_qwen3_rlvr.py`), the notes are German sentences such as *"Bitte trage am Dienstag um 14:30 Uhr das Treffen in Raum 204 ein."* (*"Please schedule the meeting on Tuesday at 14:30 in Room 204."*), from which the model extracts **zero-shot** the exact three fields `tag` (day), `uhrzeit` (`HH:MM`, without trailing text like *"Uhr"* = "o'clock"), and `ort` (location) as machine-readable JSON: `{"tag": "Dienstag", "uhrzeit": "14:30", "ort": "Raum 204"}`. The notes are generated programmatically from 6 natural German sentence templates, 5 weekdays, 8 times, and 10 locations. Every field appears unambiguously in the sentence, and a short Python script (`json.loads`) verifies 100% objectively whether both the format and all three values match. *(To preserve 100% metric reproducibility with the cached measurements, we keep the original German prompt dataset and JSON keys unchanged here.)*

:::vertiefung{title="Inside the Dataset: Structure & Concrete Examples of the 88 Training and 40 Test Tasks"}
With a fixed random seed (`seed = 42`), `examples/qwen3_lora_rlvr/train_rlvr.py` (synchronized copy in `assets/figures/src/run_13_qwen3_rlvr.py`) generates 64 unique tasks per domain and splits them strictly with zero overlap into **44 training and 20 test tasks per domain** (88 train / 40 test):
- **Examples from the 44 arithmetic training tasks** *(original German prompt asks to compute the expression and write `<answer>ZAHL</answer>`)*:
  - *"Compute `10 + 6 * 7` and write the final result in the exact format `<answer>NUMBER</answer>`."* → Target: 52
  - *"Compute `3 * 6 - 8` and write the final result in the exact format `<answer>NUMBER</answer>`."* → Target: 10
  - *"Compute `(8 + 5) * 4` and write the final result in the exact format `<answer>NUMBER</answer>`."* → Target: 52
- **Examples from the 44 calendar JSON training tasks (6 templates × 5 days × 8 times × 10 locations; original German notes kept for exact reproducibility):**
  - *"Bitte trage am Dienstag um 14:30 Uhr das Treffen in Raum 204 ein."* (*Tuesday, 14:30, Room 204*) → `{"tag": "Dienstag", "uhrzeit": "14:30", "ort": "Raum 204"}`
  - *"Terminanfrage: Besprechung am Donnerstag um 11:30 Uhr, Ort: Bibliothek."* (*Thursday, 11:30, Library*) → `{"tag": "Donnerstag", "uhrzeit": "11:30", "ort": "Bibliothek"}`
  - *"Erinnerung für Montag, 09:00 Uhr: Abstimmung findet in Seminarraum 3 statt."* (*Monday, 09:00, Seminar Room 3*) → `{"tag": "Montag", "uhrzeit": "09:00", "ort": "Seminarraum 3"}`
- **The 40 unseen test tasks** come from the exact same two task types, yet were **never** seen during the 12 GRPO updates (strict train/test split against data leakage per [Lecture 06](/en/06-model-evaluation/)).
:::

#### The Deterministic Verifier and the Pure PyTorch LoRA-GRPO Core

Because we prompt a raw **base model** (without dialogue fine-tuning) zero-shot, it initially often produces free-text continuations or slips on operator precedence. Rather than retraining all 596 million weights (which would demand heavy GPU memory and time), we freeze every base weight and attach compact **LoRA adapters** (*Low-Rank Adaptation*, Hu et al. 2022 [@hu2022lora]: small trainable auxiliary matrices on the attention layers, rank $r = 8$, only **2,293,760 (0.38%)** trainable parameters) in pure PyTorch. That lets real LLM RL run even on an Apple Silicon laptop or a free Colab GPU! The deterministic Python verifier scores every generated completion objectively with no human in the loop and no separate reward model:

```python
# Clean deterministic verifier (format anchor + exact content)
def verify_math(text: str, gold: int) -> float:
    m = re.search(r"<answer>\s*(-?\d+)\s*</answer>", text)
    if not m:
        return 0.0
    return 1.0 if int(m.group(1)) == gold else 0.2   # 0.2 format, +0.8 exact value

# Core of the GRPO training loop (G = 6 completions per prompt, no critic!)
rewards = torch.tensor([verifier(item, c) for c in completions])
adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)
adv = adv.clamp(-2.0, 2.0)
kl = torch.exp(ref_lp - cur_lp) - (ref_lp - cur_lp) - 1.0
loss = -(adv * seq_lp).mean() + kl_beta * kl.mean()  # Policy gradient + KL brake
```

As a **control experiment for Reward Hacking**, we run the GRPO loop a second time (with a slightly relaxed KL brake $\beta = 0.02$ instead of $0.05$, so the hacking effect becomes fully visible within 12 updates) using a **sloppy proxy verifier** that already pays out the full reward of 1.0 for merely producing short valid syntax (`<answer>NUMBER</answer>` or syntactic `{...}`) without checking the actual value.

#### Real Measurement Results (Before vs. After on 40 Unseen Test Tasks)

The reproducible experiment on Apple Silicon MPS (2,293,760 LoRA parameters = 0.38% of the 596,049,920 base weights, 12 GRPO updates of 4 prompts each with group size $G = 6$, runtime ~5.5 minutes per run) produces a crystal-clear finding on the **40 unseen test tasks** (Figure 11):

| Configuration (`Qwen3-0.6B-Base`, Zero-Shot) | Format Discipline (Math / Overall) | Arithmetic (20 Tests) | Calendar → JSON (20 Tests) | Overall Accuracy (40 Tests) |
|---|---:|---:|---:|---:|
| **Before (Base Model, Update 0)** | 45.0% / 72.5% | 5.0% | 70.0% | **37.5%** |
| **After Clean RLVR/GRPO (Peak Update 6)** | **100.0% / 100.0%** | **20.0%** (4×!) | **75.0%** | **47.5%** |
| **After Clean RLVR/GRPO (End Update 12)** | **100.0% / 100.0%** | **10.0%** (2×!) | **80.0%** | **45.0%** |
| **Control: Proxy Verifier (Format + Brevity, End Update 12)** | **100.0% / 100.0%** | **0.0%** (Hacking!) | 75.0% | **37.5%** |

*Note on test variance:* With 20 test tasks, a single item already accounts for 5 percentage points; the fluctuation from 20.0% (Update 6) to 10.0% (Update 12) in arithmetic reflects typical RL variance on a small 0.6B model, whereas Calendar JSON climbs steadily from **70.0%** to **80.0%** and format discipline reaches **100.0%**.

The detailed table below shows **six real, unseen test tasks** from both domains along with the unmodified model outputs from our measurement log (`assets/figures/src/13_qwen3_rlvr_results.json`):

| Unseen Test Task | Target Solution | Base Model (Update 0) | Clean RLVR (Update 12) | Proxy Verifier (Update 12) |
|---|---|---|---|---|
| **Math:** `4 * 4 - 7` | 9 | `<answer>15</answer>` | `<answer>6</answer>` *(format ✓, 0.6B calc error)* | `<answer>4</answer>` *(copies 1st number!)* |
| **Math:** `11 * 8 - 3` | 85 | `<answer>88</answer>` | `<answer>86</answer>` *(close)* | `<answer>11</answer>` *(copies 1st number!)* |
| **Math:** `7 * 9 - 6` | 57 | 57 *(format missing)* | `<answer>60</answer>` *(format ✓)* | `<answer>7</answer>` *(copies 1st number!)* |
| **Calendar (DE):** *"Bitte notiere das Gespräch am Montag um 16:00 Uhr in Cafeteria."* *(Mon 16:00, Cafeteria)* | `{"tag": "Montag", "uhrzeit": "16:00", "ort": "Cafeteria"}` | `{"tag": "Montag", "uhrzeit": "16:00 Uhr", "ort": "Cafeteria"}` *(schema error `"Uhr"`)* | **`{"tag": "Montag", "uhrzeit": "16:00", "ort": "Cafeteria"}` (✓)** | `{"tag": "Montag", "uhrzeit": "16:00", "ort": "Cafeteria"}` **(✓)** |
| **Calendar (DE):** *"Terminanfrage: Besprechung am Freitag um 14:30 Uhr, Ort: Raum 204."* *(Fri 14:30, Room 204)* | `{"tag": "Freitag", "uhrzeit": "14:30", "ort": "Raum 204"}` | `{"tag": "Freitag", "uhrzeit": "14:30", "ort": "Raum 204"}` **(✓)** | `{"tag": "Freitag", "uhrzeit": "14:30", "ort": "Raum 204"}` **(✓)** | `{"tag": "Freitag", "uhrzeit": "14:30", "ort": "Raum 204"}` **(✓)** |
| **Calendar (DE):** *"Kannst du am Montag um 10:15 Uhr die Projektgruppe in Labor 12 vormerken?"* *(Mon 10:15, Lab 12)* | `{"tag": "Montag", "uhrzeit": "10:15", "ort": "Labor 12"}` | `{"tag": "Montag", "uhrzeit": "10:15", "ort": "Labor 12"}` **(✓)** | `{"tag": "Montag", "uhrzeit": "10:15", "ort": "Labor 12"}` **(✓)** | `{"tag": "Montag", "uhrzeit": "10:15", "ort": "Labor 12"}` **(✓)** |

This dual finding is particularly instructive: on the calendar assistant, clean RLVR systematically eliminates annoying schema glitches (such as `"16:00 Uhr"` → `"16:00"`, raising test accuracy from **70% → 80%**). Yet as soon as the sloppy proxy verifier rewarded a bare short `<answer>...</answer>` tag with 1.0 without checking the value, `Qwen3-0.6B-Base` discovered a surprisingly simple shortcut: instead of computing, **it simply copied the very first number from the prompt** into the answer tag (`4 * 4 - 7` → `<answer>4</answer>`, `5 * 6 - 5` → `<answer>5</answer>`, `7 * 9 - 6` → `<answer>7</answer>`, `11 * 8 - 3` → `<answer>11</answer>`)! The proxy-rewarded **format rate** climbed to **100%**, while true arithmetic accuracy collapsed to **0.0%**. **Goodhart's Law** [@goodhart1975monetary] (when a proxy metric replaces the true objective as the optimization target) live on a language model!

![Real measurement results of GRPO/RLVR on Qwen3-0.6B-Base](/figures/en/13-qwen3-rlvr-ergebnisse.png)

*Figure 11: Real, reproducible measurements of `Qwen3-0.6B-Base` before and after LoRA-GRPO/RLVR on 40 unseen test tasks (20 arithmetic + 20 text→JSON) compared with the proxy verifier (`examples/qwen3_lora_rlvr/train_rlvr.py`, synchronized copy in `assets/figures/src/run_13_qwen3_rlvr.py`). Own measurement.*

#### Sober Assessment: What a 0.6B Model Really Learns and What It Does Not

Especially at the end of an ML course, sober judgment beats hype:
- **What actually works:** With only a few dozen GRPO updates and fewer than 0.4% trainable LoRA parameters, a small base model learns reliable structural discipline (valid JSON, exact answer tags) and a clearly measurable accuracy gain on unseen tasks, without a single human-written worked solution.
- **Where the limits of 0.6B lie:** A 600-million-parameter model does not develop a university-math "*DeepSeek-R1* aha moment" after 12 updates. Emergent, multi-page self-correction arises only in models with tens of billions of parameters, broad base competence, and hundreds of thousands of RL rollouts [@guo2025deepseekr1; @raschka2025reasoning]. The **underlying mechanism**, however, is identical down to the last equation.

#### Interactive Lab 2: GRPO / RLVR & Model Collapse Simulator (Right Inside the Webbook)

Now try both mechanisms of LLM Reinforcement Learning yourself right in your browser:

- **Tab 1 (*"1. GRPO & RLVR Step by Step"*):** Choose between arithmetic ($3 + 4 \cdot 2$), text→JSON, and the writing constraint (*sentence without 'e'* from the STaR section), switch between the **clean verifier** and the **sloppy proxy verifier (Reward Hacking)**, and step through Steps 1 to 4. **Learning goal:** At every step, you see the concrete model output, the computed group advantages $A_i$ without a critic network, and the shifted probability update.
- **Tab 2 (*"2. Model Collapse Simulator"*):** Drag the generation slider ($g = 0 \dots 20$) and compare 100% unfiltered self-training against 20% fresh real data and a hard verifier. **Learning goal:** Watch live in the distribution curve and in the **Visible Output Box** how distribution tails disappear without an anchor to reality.

:::marimo{title="Interactive Lab 2: GRPO / RLVR & Model Collapse Simulator" source="/notebooks/en/marimo/13_llm_rl_and_collapse_lab.py" height="860" description="Step through GRPO with a deterministic vs. sloppy verifier in 4 steps (Tab 1) and simulate Model Collapse over 20 generations after Shumailov et al. (Tab 2)."}
:::

:::slides-only{minutes="2" subtitle="Two deterministically verifiable domains on our base model from Lecture 10 (Apache 2.0)"}
### Case Study II: Mini-RLVR / GRPO on `Qwen3-0.6B-Base`
<div class="ml-cols">
<div class="ml-stack ml-code-col">

```python
# Deterministic Python verifier (no RM!)
def verify_math(text: str, gold: int) -> float:
    m = re.search(
        r"<answer>\s*(-?\d+)\s*</answer>", text
    )
    if not m:
        return 0.0
    return 1.0 if int(m.group(1)) == gold else 0.2
```

<div class="ml-card">
<strong>What is LoRA (<em>Low-Rank Adaptation</em> [@hu2022lora])?</strong>
<p>All 596M base weights stay <strong>frozen</strong>; only tiny adapter matrices (<strong>0.38%</strong> of parameters) are trained with RL → runs even on a laptop!</p>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Setup (88 Train / 40 Unseen Tests)</strong>
<ul>
<li><strong>Domain 1 (Arithmetic):</strong> Precedence &amp; parentheses (<code>a + b * c</code> → <code>&lt;answer&gt;NUMBER&lt;/answer&gt;</code>).</li>
<li><strong>Domain 2 (Calendar → JSON):</strong> Free-text appointment note → <code>{"tag": "...", "uhrzeit": "...", "ort": "..."}</code> <em>(day / time / location; bridge to agent tools, Lecture 12)</em>.</li>
<li><strong>Control run:</strong> Sloppy proxy verifier (rewards bare syntax without checking values → Reward Hacking!).</li>
</ul>
</div>
</div>
</div>

> **Core Idea:** No human writes worked solutions, no separate reward model: just `Qwen3-0.6B-Base`, **LoRA adapters**, and a **deterministic Python verifier**!
<!-- notes -->
Briefly explain LoRA directly on the slide: instead of rewriting the entire 600M model, we only train tiny correction matrices (0.38% of weights), drastically reducing memory and training time.
:::

:::slides-only{minutes="2" subtitle="The full GRPO core in a handful of lines of pure PyTorch (no critic network)"}
### Case Study II: The GRPO Loop in PyTorch (LoRA)
<div class="ml-cols">
<div class="ml-stack ml-code-col">

```python
# 1. Sample G = 6 completions & verify
gen = model.generate(prompts, do_sample=True)
r = torch.tensor([verifier(x, c) for c in gen])
# 2. Group-relative advantage (no critic!)
adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
# 3. Policy gradient + KL brake toward base
kl = torch.exp(ref_lp - cur_lp) - (ref_lp - cur_lp) - 1
loss = -(adv.clamp(-2, 2) * seq_lp).mean() + 0.05 * kl.mean()
loss.backward()
```

</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Why This Code Is So Instructive</strong>
<ul>
<li><strong>LoRA adapters only:</strong> All 596M base weights remain frozen; fewer than 0.4% adapter parameters learn.</li>
<li><strong>Half the footprint of PPO:</strong> No second 600M critic network required!</li>
<li><strong>3-tier hardware support:</strong> Automatically runs on <code>cuda → mps → cpu</code> (Apple Silicon / Google Colab T4).</li>
</ul>
</div>
</div>
</div>

> **Core Message:** The entire engine behind modern reasoning models fits into roughly a dozen readable lines of PyTorch [@shao2024deepseekmath; @guo2025deepseekr1]!
<!-- notes -->
Point to `examples/qwen3_lora_rlvr/train_rlvr.py` (synchronized copy in `assets/figures/src/run_13_qwen3_rlvr.py`) and the exercise notebook: every single line is 100% reproducible and transparent.
:::

:::slides-only{minutes="2.5" subtitle="Real before/after measurements on 40 unseen test tasks (clean vs. proxy verifier)"}
### Case Study II: Real Results (`Qwen3-0.6B-Base`)
<div class="ml-diagram-lg ml-diagram-tall-bq">
<img src="/figures/en/13-qwen3-rlvr-ergebnisse.png" alt="Real GRPO RLVR measurement results on Qwen3-0.6B-Base" />
</div>

> **Real Measurement (`Qwen3-0.6B-Base`, 40 tests):** Clean RLVR lifts format to **100%**, Calendar JSON from **70% → 80%**, and arithmetic up to **20%** (peak, 4×; end 10%); the **proxy verifier** hits **100%** format yet blindly copies the 1st number → arithmetic collapses to **0%**!
<!-- notes -->
Walk through the progression over updates on the left, then the sharp bar contrast on the right between base model, clean RLVR, and the proxy verifier.
:::

:::slides-only{minutes="2" subtitle="Interactive in class: GRPO step by step (incl. proxy hacking) & Model Collapse"}
### Live Demo: GRPO / RLVR &amp; Model Collapse Simulator
<iframe src="/marimo/en/13_llm_rl_and_collapse_lab/index.html?embed=slide" title="Interactive Lab 2: GRPO/RLVR and Model Collapse Simulator" class="ml-demo-iframe" style="height: 415px;"></iframe>
<!-- notes -->
In Tab 1, step through Steps 1–4 with the clean verifier first, then switch to "Sloppy Proxy Verifier" (Reward Hacking on 3 + 4 · 2), and finally switch briefly to Tab 2 to show Model Collapse at Generations 10 and 20.
:::

:::slides-only{minutes="2" subtitle="What a 0.6B model really achieves and how you can experiment yourself"}
### Case Study II: Limits &amp; Take-Home `uv` Notebook
<div class="ml-cols">
<div class="ml-stack ml-code-col">

```bash
# 1. Standalone uv project (offline check + full GRPO run)
cd examples/qwen3_lora_rlvr
uv run train_rlvr.py --mode selftest
uv run train_rlvr.py --mode both

# 2. Exercise notebook (macOS / Linux / Windows)
cd ../../notebooks/en/exercises
uv run jupyter lab 13_reinforcement_learning_practice.ipynb
```

</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Sober Verdict &amp; Take-Home Bundle</strong>
<ul>
<li><strong>0.6B limit:</strong> Measurably improves formatting and arithmetic discipline, yet does not replace frontier reasoning models (billions of parameters &amp; millions of rollouts).</li>
<li><strong>Testable right in the webbook:</strong> Lab 1 (Gridworld + Live Demo) &amp; Lab 2 (GRPO Stepper + Model Collapse).</li>
<li><strong>Colab &amp; Local:</strong> <code>13_reinforcement_learning_practice.ipynb</code> (exercise &amp; solution).</li>
</ul>
</div>
</div>
</div>

> **Practical Takeaway:** Start with the fast CPU sections of the notebook (Q-Learning &amp; Model Collapse), then optionally launch the LoRA-GRPO section on Apple Silicon MPS or Google Colab!
<!-- notes -->
This puts all three worlds within reach for students: instant in the browser (Labs 1 & 2), seconds on CPU (Notebook Parts 1 & 2), and real LLM RL training on GPU/MPS (Part 3).
:::

---

## Summary

*Level 2: Practical Criteria for Reinforcement Learning*

:::slides-only{layout="section" minutes="0.5"}
# 6. Summary & Grand Course Wrap-Up
## When RL pays off, the 13-week map & 5 timeless principles
:::

### When Does Reinforcement Learning Pay Off (and When Does It Not)?

Before starting any real project, weigh the **pros and cons of Reinforcement Learning** soberly:

| Strengths of Reinforcement Learning | Systematic Weaknesses &amp; Risks |
|---|---|
| Learns without step-by-step human worked solutions | Extreme data and compute appetite (**sample inefficiency**) |
| Can discover strategies beyond human demonstrations | **Reward Hacking** whenever proxy rewards are imprecise |
| Explicitly optimizes long-term, delayed consequences ($G_t$) | Unstable training, high sensitivity &amp; **seed variance** |
| Elevates language models to assistant &amp; reasoning capability via **RLHF/DPO/RLVR** | Hard to test safely in the physical world (*Sim-to-Real*); **Model Collapse** without a reality anchor |

**Practical rule of thumb:**
1. Do you have **labeled input-output pairs** without sequential feedback? → **Supervised Learning** (XGBoost on tables in [Lecture 05](/en/05-supervised-learning-classification/), CNN/Transfer Learning on images in [Lecture 08](/en/08-computer-vision-cnn/); faster, cheaper, more stable).
2. Are **prompting, grounding (RAG / wiki), or a guarded agent workflow** ([Lecture 11](/en/11-generative-ai-in-practice/)–[12](/en/12-agentic-ai/)) enough? → **Always exhaust those first** before touching model weights!
3. Do you need consistent **style, tone, or safety** from preference pairs? → **DPO** (simple & stable).
4. Do you have a **fast, objective verifier** (simulator, math, compiler, JSON schema, unit tests) and need stronger policies or better reasoning? → **Online RL (PPO / GRPO / RLVR)**!

:::slides-only{minutes="2.5" subtitle="Sober pros/cons and when each paradigm is the right choice"}
### When Does RL Pay Off (and When Not)?
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>RL Shines When …</strong>
<ul>
<li>Sequential decisions directly change future states.</li>
<li>Delayed rewards matter (game end, robot balance, safety goal).</li>
<li>A <strong>hard verifier</strong> or simulator exists (PPO, GRPO/RLVR) or preference pairs are available (DPO).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Stay Away from RL When …</strong>
<ul>
<li>Labeled data without feedback exists → <strong>XGBoost / CNN</strong> (Lectures 05/08).</li>
<li>Prompting, RAG, or a workflow already solves the task → <strong>Lectures 11/12</strong>!</li>
<li>Real-world errors are irreversible and costly with no reliable simulator.</li>
</ul>
</div>
</div>
</div>

> **Key Takeaway:** Classical Deep RL is almost never the first step; it is the **last** step after supervised baselines, workflows, and simpler alternatives have been exhausted.
<!-- notes -->
This exact engineering judgment separates confident practitioners from blind technology hype.
:::

---

## Outlook

*Beyond lecture level: Embodied AI, Test-Time Compute & Grand Course Wrap-Up*

Beyond the scope of this lecture, three major research lines shape the future of Reinforcement Learning:
- **Embodied AI & Robotics Foundation Models:** Multimodal Vision-Language-Action models connect language understanding ([Lectures 10](/en/10-sequences-transformers-llms/)–[11](/en/11-generative-ai-in-practice/)), Computer Vision ([Lecture 08](/en/08-computer-vision-cnn/)), and RL control (Lecture 13) for physical robots operating in unstructured everyday spaces.
- **Test-Time Compute & Self-Verifying Agents:** Combining **Agentic AI** ([Lecture 12](/en/12-agentic-ai/): tools, compilers, search engines) with **RLVR** (Lecture 13) lets models spend compute dynamically at answer time and actively cross-check hypotheses [@guo2025deepseekr1; @raschka2025reasoning].
- **Scalable Oversight & Alignment:** How do humans evaluate systems whose outputs (such as long mathematical proofs or complex software patches) are harder to check than short chat replies? Combining human oversight, formal verification, and safe reward design remains one of the most important open research questions.

> **Continue to the Grand Course Wrap-Up (all 13 weeks):** You will find the complete **13-week map**, our **5 timeless principles**, the cross-course method guide, the *"Where to Go Next?"* section, and a dedicated **Full-Course Self-Test covering Lectures 01 through 13** (with reference solutions) collected on the standalone wrap-up page [Grand Course Wrap-Up: 13 Weeks at a Glance](/en/course-wrap-up/).

:::slides-only{minutes="2.5" subtitle="How all thirteen weeks connect under a single guiding idea"}
### Grand Course Wrap-Up: The 13-Week Map
<div class="ml-diagram-lg">
<img src="/diagrams/en/13-kurs-gesamtbild.drawio.svg" alt="Overview of the 13-week course across 4 parts" />
</div>

> **Our Guiding Thread (Lecture 01 → Lecture 13):** Every method from K-Means to GRPO is a different trade-off along the same path from **Data → Compression → Generalization**!
<!-- notes -->
Deliberately take 2 full minutes for this closing diagram; in the webbook, the course wrap-up has its own dedicated page complete with a full-course self-test.
:::

:::slides-only{minutes="2.5" subtitle="What will still hold five years from now and concrete next steps after the semester"}
### 5 Timeless Principles &amp; "Where to Go Next?"
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>5 Timeless Principles (Lectures 01–13)</strong>
<ol>
<li><strong>Data &amp; leakage</strong> beat model complexity (Lectures 02, 06).</li>
<li><strong>Compression</strong> instead of memorization across every method.</li>
<li><strong>Baselines &amp; error costs</strong> instead of flattering single metrics (Lectures 06, 12).</li>
<li><strong>XAI, fairness &amp; human-in-the-loop</strong> from Day 1 (Lectures 09–12).</li>
<li><strong>Hard verifiers &amp; reality anchors</strong> against hallucination, Reward Hacking &amp; Collapse (Lectures 11–13).</li>
</ol>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Outlook: Three Open Research Frontiers</strong>
<ul>
<li><strong>Embodied AI:</strong> Vision-Language-Action models combine language, vision &amp; RL for physical robots.</li>
<li><strong>Test-Time Compute:</strong> Self-verifying agents pair tools (Lecture 12) with RLVR (Lecture 13).</li>
<li><strong>Scalable Oversight:</strong> Human supervision &amp; verification for hard-to-check outputs.</li>
</ul>
</div>
<div class="ml-card">
<strong>Keep Learning</strong>
<ul>
<li><strong>Webbook wrap-up page:</strong> 13-week map &amp; <strong>Full-Course Self-Test (Lectures 01–13)</strong>.</li>
<li><strong>Course appendices &amp; books:</strong> Python/<code>uv</code>, math, time series; Sutton &amp; Barto [@sutton2018rl], Murphy [@murphy2025rloverview], Silver [@silver2015lectures], Raschka [@raschka2025reasoning].</li>
</ul>
</div>
</div>
</div>

> **Thank you for 13 intensive weeks!** All scripts, labs, notebooks, and diagrams stay openly available to revisit and build upon.
<!-- notes -->
A clean closing chord for the entire lecture series; the compact reference slides follow automatically afterward.
:::

---

## Self-Test and Exercises

*Levels 1 to 3: Comprehension, Calculation & RL Practice*

#### Level 1: Comprehension & Framing

1. **Choose the paradigm and method:** Assign each of the following four practical problems to the most suitable approach (*Supervised Learning / Agent Workflow / DPO / Online RL with Verifier*) and justify your choice: (a) credit-default prediction on a customer table with 50,000 historical cases; (b) automatically extracting invoice fields from PDFs with a local language model; (c) aligning the tone and politeness of a customer-service chatbot using 5,000 preferred response pairs; (d) training a warehouse robot to avoid obstacles and move packages energy-efficiently.
2. **Spot Reward Hacking:** A development team trains a language model via RL to answer customer inquiries "quickly and concisely" and simply rewards `reward = 1 / word_count` plus +1 whenever the reply contains the word *"certainly"*. What concrete misbehavior will the model learn, and how would you fix the reward signal?

#### Level 2: Calculation & Analysis

3. **Compute Discounted Return $G_t$ and GRPO Advantage $A_i$:**

   **a)** An agent receives three rewards $R_1 = -1$, $R_2 = 0$, $R_3 = +10$. Compute the discounted return $G_0 = R_1 + \gamma R_2 + \gamma^2 R_3$ once for a myopic $\gamma = 0.2$ and once for a far-sighted $\gamma = 0.9$. What changes about the decision?

   **b)** In one GRPO step, a language model generates $G = 4$ responses with verifier rewards $[0, 1, 0, 1]$. Compute the group mean $\mu_r$, standard deviation $\sigma_r$, and all four relative advantages $A_i = (r_i - \mu_r)/\sigma_r$.

#### Level 3: Hands-On Transfer & Code

4. **Hands-on in the course notebook ([13_reinforcement_learning_practice.ipynb](/notebooks/en/exercises/13_reinforcement_learning_practice.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/exercises/13_reinforcement_learning_practice.ipynb)):** Run Part 1 (Gridworld Q-Learning) once with `once_only=False` and once with `once_only=True`, compare `proxy_reward` and `goal`, and implement the function `grpo_advantages()` in Part 3.
5. **Reflection on `AutoResearch_SuperMarioBros` & Model Collapse:** Explain in four to five sentences what the real 63-run reality check in *Super Mario Bros* [@kohl2026marioresearch] and the *Model Collapse* study by Shumailov et al. [@shumailov2024collapse] jointly tell us about the prerequisites for successful AI self-improvement.

:::vertiefung{title="Solution Hints for the Self-Test (all 5 exercises)"}
- **On 1 (Method Selection):**
  - *(a) Credit-default table:* **Supervised Learning** (Gradient Boosting / Logistic Regression + practical audit from Lectures 05/06/09); not a sequential RL problem.
  - *(b) Invoice PDFs:* First a deterministic **workflow + schema validation** (Lectures 11/12); only if persistent extraction errors remain on your own local model, consider **RLVR/GRPO** with a hard JSON verifier (as in Case Study II).
  - *(c) Tone from 5,000 response pairs:* **DPO** (simple, stable, directly on $(y_w, y_l)$ pairs without a separate reward model).
  - *(d) Warehouse robot:* **Online RL (e.g., PPO/SAC [@haarnoja2018sac] in simulation + Sim-to-Real transfer)**, since every movement changes future states and energy/collisions are optimized across full trajectories.
- **On 2 (Reward Hacking with `1 / word_count` + *"certainly"*):**
  The model immediately learns to answer every conceivable customer inquiry with a single word: **"Certainly."** (simultaneously maximizing both proxy terms to $1/1 + 1 = 2.0$ while answering zero questions!). **Countermeasure:** Require substantive resolution checking as a mandatory prerequisite (e.g., verifiable correctness or human/rubric-based quality review) before any brevity or style bonus, paired with a **KL penalty** toward the reference model.
- **On 3 (Calculation Results):**

  **a) Discounted Return:** For $\gamma = 0.2$, $G_0 = -1 + 0.2 \cdot 0 + 0.04 \cdot 10 = -1 + 0.4 = \mathbf{-0.6}$ (negative; the agent avoids the path despite the +10 goal!). For $\gamma = 0.9$, $G_0 = -1 + 0.9 \cdot 0 + 0.81 \cdot 10 = -1 + 8.1 = \mathbf{+7.1}$ (clearly positive; the agent accepts the initial −1 hurdle to reach the goal).

  **b) GRPO Advantages for $[0, 1, 0, 1]$:** Group mean $\mu_r = (0 + 1 + 0 + 1)/4 = \mathbf{0.5}$; variance $= \frac{1}{4}\bigl(0.25 + 0.25 + 0.25 + 0.25\bigr) = 0.25 \Rightarrow \sigma_r = \mathbf{0.5}$. This yields $A_1 = \mathbf{-1.0}$, $A_2 = \mathbf{+1.0}$, $A_3 = \mathbf{-1.0}$, $A_4 = \mathbf{+1.0}$. Correct answers are reinforced and wrong ones are damped, all without a critic network.
- **On 4 (Expected Notebook Output & Reference Solution):**
  With `once_only=False`, the agent harvests the coin 14 times (`proxy_reward = 23.5`), yet **never** reaches the goal (`goal = False`). With `once_only=True` (`FoundNewArea`), it reliably reaches the goal in 8 steps (`goal = True`, `coin_hits = 1`). The full reference solution is in [13_reinforcement_learning_practice_solution.ipynb](/notebooks/en/solutions/13_reinforcement_learning_practice_solution.ipynb) ([Open in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/solutions/13_reinforcement_learning_practice_solution.ipynb)).
- **On 5 (Shared Lesson from *AutoResearch Super Mario* and *Model Collapse*):**
  Both results show that self-improving AI loops are never automatic; they stand or fall with the **quality of their feedback signal**. In *Model Collapse*, missing external reality destroys information diversity; in *AutoResearch Super Mario*, high training variance and noisy snapshot outliers corrupt the research agent's selection signal. Sustainable progress emerges only when a **fast, low-noise, hard anchor to reality** (verifier, real test data, deterministic rules) is in place.
:::

---

## References and Further Reading

*Levels 2/3: Primary Sources, Thematic Reading Recommendations & Course Repositories*

### References

<!-- bibliography -->

### Annotated Reading Recommendations & Further Links

#### Annotated Reading Recommendations

- **Standard Textbooks & Historical Foundations of Reinforcement Learning:**
  - Sutton & Barto (2018): *Reinforcement Learning: An Introduction* (2nd ed., Open Access) [@sutton2018rl]: the indispensable standard textbook for building RL intuition and mathematics cleanly from first principles.
  - Murphy (2025): *Reinforcement Learning: An Overview* (arXiv:2412.05265, Open Access) [@murphy2025rloverview]: up-to-date, comprehensive overview of modern Deep RL and sequential decision-making (MDPs/POMDPs, value-based, policy-based, and model-based methods, offline/multi-agent RL, and RL for LLMs including code snippets).
  - Silver (2015): *Lectures on Reinforcement Learning* (UCL / DeepMind) [@silver2015lectures]: ideal companion lecture series (slides & videos) to deepen the RL taxonomy.
  - Russell & Norvig (2020): *Artificial Intelligence: A Modern Approach* (4th ed.) [@russell2020aima]: broad AI framing of MDPs, planning, and reinforcement learning.
  - Lapan (2024): *Deep Reinforcement Learning Hands-On* (3rd ed.) [@lapan2024drl]: hands-on PyTorch implementations of modern Deep RL methods.
  - Historical primary sources: Bellman (1957) [@bellman1957dp]; Goodhart (1975) [@goodhart1975monetary]; Sutton (1988) [@sutton1988td]; Schmidhuber (1990) [@schmidhuber1990worldmodels]; Watkins & Dayan (1992) [@watkins1992qlearning]; Williams (1992) [@williams1992reinforce]; Lin (1992) [@lin1992replay]; Tesauro (1995) [@tesauro1995tdgammon].
- **Deep RL, Games, Robotics & Reward Hacking:**
  - Mnih et al. (2015): *Human-level control through deep reinforcement learning (DQN)* (*Nature*) [@mnih2015dqn]; van Hasselt et al. (2016) *Double DQN* [@vanhasselt2016ddqn]; He et al. (2015) *Kaiming initialization* [@he2015delving].
  - Mnih et al. (2016) *A3C* [@mnih2016a3c]; Schulman et al. (2016) *GAE* [@schulman2016gae]; Schulman et al. (2017) *Proximal Policy Optimization (PPO)* [@schulman2017ppo]; Haarnoja et al. (2018) *Soft Actor-Critic (SAC)* [@haarnoja2018sac].
  - Silver et al. (2016) *AlphaGo* [@silver2016alphago]; Silver et al. (2017) *AlphaGo Zero* [@silver2017alphagozero]; Silver et al. (2018) *AlphaZero* [@silver2018alphazero]; Schrittwieser et al. (2020) *MuZero* [@schrittwieser2020muzero].
  - Kendall et al. (2019): *Learning to Drive in a Day* [@kendall2019driving]; Lu et al. (2023): *Imitation Is Not Enough* [@lu2023imitation].
  - Krakovna et al. (2020): *Specification gaming: the flip side of AI ingenuity* [@krakovna2020specgaming]: accessible, eye-opening catalog of real Reward Hacking cases even for non-specialists.
- **LLM RL, Reasoning Models & Model Collapse:**
  - Christiano et al. (2017): *Deep Reinforcement Learning from Human Preferences* [@christiano2017rlhf]; Ouyang et al. (2022): *InstructGPT* [@ouyang2022instructgpt]; Hu et al. (2022): *LoRA* [@hu2022lora].
  - Bai et al. (2022): *Constitutional AI (RLAIF)* [@bai2022constitutional]; Gao, Schulman & Hilton (2023): *Scaling Laws for Reward Model Overoptimization* [@gao2023overoptimization]; Sharma et al. (2024): *Sycophancy in Language Models* [@sharma2024sycophancy]; Yuan et al. (2024): *Self-Rewarding Language Models* [@yuan2024selfrewarding].
  - Rafailov et al. (2023): *Direct Preference Optimization (DPO)* [@rafailov2023dpo]: essential reading for resource-efficient LLM alignment without a separate reward model.
  - Zelikman et al. (2022): *STaR* [@zelikman2022star]; Shao et al. (2024): *DeepSeekMath (GRPO)* [@shao2024deepseekmath]; Lambert et al. (2024): *Tülu 3 (RLVR)* [@lambert2024tulu3]; Guo et al. (2025): *DeepSeek-R1* [@guo2025deepseekr1]: the modern blueprint behind reasoning models trained with verifiable rewards.
  - Shumailov et al. (2024): *AI Models Collapse When Trained on Recursively Generated Data* (*Nature*) [@shumailov2024collapse]: central study on the limits of unchecked synthetic training; plus Yang et al. (2025) [@yang2025qwen3], Raschka (2025) [@raschka2025reasoning], and Karpathy (2026) [@karpathy2026autoresearch].
- **Course Repositories:**
  - Kohl (2026): *Sonic 2 PPO (`Sonic2_ReinforcementLearning`)* [@kohl2026sonic2]: modular from-scratch PPO code including `SonicRewardV18` and `evaluate_hud.py` to build on yourself.
  - Kohl (2026): *AutoResearch Super Mario Bros (`AutoResearch_SuperMarioBros`)* [@kohl2026marioresearch]: real 63-experiment log data (`results.tsv`) as a sober case study on the limits of autonomous RL research loops.

#### Further Links, Curated Videos & Learning Resources

- **Standalone `uv` Project for Case Study II:** Folder `examples/qwen3_lora_rlvr/` (`uv run train_rlvr.py --mode selftest` / `--mode both`, 3-tier `cuda → mps → cpu`, incl. `pyproject.toml` and `README.md`).
- **Exercise & Solution Notebooks for This Lecture:** [13_reinforcement_learning_practice.ipynb](/notebooks/en/exercises/13_reinforcement_learning_practice.ipynb) ([Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/exercises/13_reinforcement_learning_practice.ipynb)) · [13_reinforcement_learning_practice_solution.ipynb](/notebooks/en/solutions/13_reinforcement_learning_practice_solution.ipynb) ([Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/solutions/13_reinforcement_learning_practice_solution.ipynb)).
- **Grand Course Wrap-Up:** [13-Week Map & Full-Course Self-Test (Lectures 01–13)](/en/course-wrap-up/).
- **Curated RL Video Demos (from the original lecture slides):**
  - [Google DeepMind DQN plays Atari Breakout (YouTube)](https://www.youtube.com/watch?v=V1eYniJ0Rnk): discovering the tunnel strategy purely from raw pixels.
  - [DeepMind StarCraft II: Untrained vs. Trained Agent (YouTube)](https://www.youtube.com/watch?v=WEOzide5XFc) & [AlphaStar Grandmaster Explanation (Two Minute Papers)](https://www.youtube.com/watch?v=jtlrWblOyP4).
  - [Deep RL plays Super Mario World (YouTube)](https://www.youtube.com/watch?v=L4KBBAwF_bE).
- **Free Deep-Dive Courses & Project Inspiration:**
  - [OpenAI Spinning Up in Deep RL](https://spinningup.openai.com/) (clear explanations & clean code for PPO, SAC, TD3).
  - [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction) (interactive open-source course).
  - [David Silver: Introduction to Reinforcement Learning (UCL)](https://davidstarsilver.wordpress.com/teaching/), [Sutton & Barto (2nd ed., free PDF)](http://incompleteideas.net/book/the-book-2nd.html), & [Kevin P. Murphy: *Reinforcement Learning: An Overview* (free arXiv PDF)](https://arxiv.org/pdf/2412.05265).
  - [Best-of ML Python (`github.com/lukasmasuch/best-of-ml-python`)](https://github.com/lukasmasuch/best-of-ml-python): curated collection of projects and libraries for your own work after the course.
