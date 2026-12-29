---
id: "10"
order: 10
act: 4
title: "Sequential Data, Transformers & How LLMs Are Built"
subtitle: "From Character Strings to the Next Token: Architecture, Training, and Limits of Modern Language Models"
leitfrage: "How do machines process language and other sequences, why did the Transformer win out, and how does a modern Large Language Model (LLM) emerge from it?"
duration: "90 min"
hasSlides: true
status: "ready"
---

## Overview and Relevance

*Level 1: Getting Started*

Consider two short sentences made up of the exact same five words: **"The dog bites the man"** and **"The man bites the dog."** Every human recognizes immediately that changing the **word order** alone turns the entire meaning upside down. Now consider a second pair: **"The bank by the river was crumbling"** versus **"The bank rejected the loan."** The word *bank* is identical letter for letter; only the surrounding **context** tells you whether we mean a sloped riverside or a financial institution.

This tenth chapter opens **Part IV (*GenAI, Agents & Practice*)**. In **Part II ([Lecture 04](/en/04-supervised-learning-regression/) through [06](/en/06-model-evaluation/))**, we worked with tabular datasets where every row stood independently on its own. In **Part III ([Lecture 07](/en/07-neural-networks/) through [09](/en/09-explainable-ai-fairness/))**, we introduced neural networks and Convolutional Neural Networks (CNNs) for fixed sensor windows and two-dimensional images, and in **[Lecture 08](/en/08-computer-vision-cnn/)** and **[Lecture 09](/en/09-explainable-ai-fairness/)** we already took a first visual look at **Multi-Head Self-Attention** in image models using `ViT-Tiny` [@dosovitskiy2021vit; @vaswani2017attention]. Yet a huge share of real-world data consists of **sequential data**, ordered series of elements indexed by time or position $t = 1, 2, \dots, n$, where earlier elements shape both the current state and what comes next:
- **Written and spoken language:** Texts, conversations, program code, and scientific publications.
- **Time series:** Electricity consumption, sensor traces, ECG heartbeat curves, weather records, and financial prices *(for classical time-series forecasting and chronological validation, see the standalone reference **[Appendix C](/en/appendix-c-time-series/)**).*
- **Audio and video:** Air-pressure oscillations over time as well as image sequences (frames per second).

The guiding idea of this lecture connects directly to the **core thesis of our entire course**: **Machine Learning compresses patterns from data so that they generalize to unseen cases** [@schmidhuber2009compression; @deletang2024compression]. Modern **Large Language Models (LLMs)** are neither artificial brains nor classical lookup databases. Rather, they are highly specialized prediction engines for the next piece of text (**token**) that compress grammar, contextual relationships, and world knowledge so effectively that useful answers, translations, and analyses emerge from continuing text.

To follow this lecture without terminological confusion, let us clarify four foundational terms right up front:
- **Token:** A recurring character sequence (a whole word, a syllable, a punctuation mark, or a single digit) that the language model processes as its smallest computational unit [@sennrich2016bpe].
- **Context Window:** The maximum number of tokens (for example, 32,768 to over 1,000,000) that the model can read and relate to one another at the same time.
- **Foundation Model:** A base model pretrained on massive, general datasets that can subsequently be adapted to a wide variety of tasks.
- **LLM vs. SLM (*Large* vs. *Small Language Model*):** Large cloud models with tens to hundreds of billions of parameters contrasted with compact language models (such as **`Qwen3-0.6B`**, which we inspect today, with roughly 596 million parameters [@yang2025qwen3]) that run locally on a laptop or smartphone.

:::slides-only{minutes="2.5" subtitle="Why order and context change everything in language"}
### Sequential Data: When Order and Context Decide
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Why static models (Lectures 04–08) fall short here</strong>
<ul>
<li><strong>Order matters:</strong> "The dog bites the man" &ne; "The man bites the dog" (identical words, opposite meaning).</li>
<li><strong>Long-range context matters:</strong> "The <em>bank</em> by the river" vs. "The <em>bank</em> rejected the loan": only other parts of the sentence disambiguate the meaning.</li>
<li><strong>Four sequence types:</strong> Text, spoken language, video (frame sequences), and time series <em>(forecasting in Appendix C)</em>.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Four core terms for today</strong>
<ul>
<li><strong>Token:</strong> Smallest text unit (word, syllable, digit, or character) that the model maps to a number.</li>
<li><strong>Context Window:</strong> Maximum token count the model can keep in view simultaneously.</li>
<li><strong>Foundation Model:</strong> Broadly pretrained base model serving as a foundation for many tasks.</li>
<li><strong>LLM vs. SLM:</strong> <em>Large</em> vs. <em>Small Language Model</em>: large data-center models vs. compact local models (today: <code>Qwen3-0.6B</code> [@yang2025qwen3]).</li>
</ul>
</div>
</div>
</div>

> **Today's thread:** We trace a sentence step by step through the **Transformer** all the way to the next token and look **inside** a real, modern language model (**`Qwen3-0.6B`**).
<!-- notes -->
Start directly with the contrast "The dog bites the man" vs. "The man bites the dog" and the ambiguous word "bank." Highlight the transition from Part III (static tables/images) to Part IV (sequences and Generative AI). Point time-series forecasting cleanly to Appendix C.
:::

After this tenth chapter, you will be able to:
1. Explain what distinguishes **sequential data** from static tables, why earlier **RNNs/LSTMs** hit a serial training bottleneck, and what sober **trade-off** the Transformer makes between **parallel training** and **quadratic inference $\mathcal{O}(n^2)$**.
2. Trace the full path of a text input through a **decoder-only Transformer**: **BPE tokenization** [@gage1994bpe; @sennrich2016bpe], **embeddings**, **positional encoding (RoPE)** [@su2024rope], **causally masked Multi-Head / Grouped-Query Attention (GQA)** [@vaswani2017attention; @ainslie2023gqa], **Pre-RMSNorm** [@zhang2019rmsnorm], and **SwiGLU Feed-Forward** [@shazeer2020glu].
3. Distinguish the historical **original Transformer** of **Vaswani et al. (2017)** [@vaswani2017attention] from the three modern families (**Encoder-Only**, **Encoder-Decoder**, **Decoder-Only**) and identify how the actual architecture of **`Qwen3-0.6B`** (2025) [@yang2025qwen3] differs from 2017 and from frontier models.
4. Explain the three creation stages of a modern language model (**Pre-Training**, **Supervised Fine-Tuning**, **Alignment / Reasoning RL**) as well as **autoregressive inference** with **Greedy Decoding ($T = 0$)**, **temperature $T$**, **Top-$k$**, **Top-$p$ (Nucleus) Sampling** [@holtzman2020nucleus], and the **KV Cache**.
5. Use real measurements on **`Qwen3-0.6B-Base`** and **`Qwen3-0.6B`** to assess how **tokenizer bias**, **Self-Attention**, **memorization vs. open-ended continuation**, and **capacity limits** interact, and why **hallucinations** arise inherently from this mechanism (bridging to **Lecture 11**).

---

## Quick Introduction: Sequences, Next-Token Prediction, and the RNN Bottleneck

*Level 1: Getting Started*

:::slides-only{layout="section" minutes="0.5"}
# 1. Sequences: Why Earlier Networks Hit Limits
## What a language model does, and why the Transformer won out
:::

### What a Language Model Learns (and What It Is Not)

Natural language confronts computers with far greater hurdles than a neat CSV table. Languages vary drastically in **grammar and morphology** (cases, conjugations, and long compound words in German such as `Donaudampfschifffahrtsgesellschaft` compared with lightly inflected English), in **word order** (in a German subordinate clause, the decisive verb often does not appear until the very end), and in **writing system** (Latin letters separated by spaces versus Chinese characters without word spaces or right-to-left scripts). For years, researchers tried to tame language with hand-written grammar rules and dictionaries; faced with irony, domain jargon, ambiguity, and newly coined terms, those rule-based systems broke down repeatedly.

Modern language models turn that approach completely upside down. They receive a remarkably simple mathematical objective: **Next-Token Prediction**. Given a preceding sequence of tokens $(x_1, x_2, \dots, x_t)$, the model computes a **probability distribution over the entire vocabulary** $V$ for the next token $x_{t+1}$:

$$
P(x_{t+1} \mid x_1, x_2, \dots, x_t)
$$

This prediction is trained with the exact same **Cross-Entropy Loss** you already learned in **Lectures 05 and 07** for multi-class classification, except that here the model does not choose among 2 or 6 classes, but at every single step among, say, 151,936 possible next tokens! The deeper reason this seemingly simple task carries so far comes from information theory by **Claude Shannon (1948)** [@shannon1948entropy] and was explicitly demonstrated for LLMs by **Delétang et al. (2024)** [@deletang2024compression]: **predicting the next character or token as accurately as possible is mathematically equivalent to lossless data compression.** To predict reliably which word follows *"The bank rejected the ..."* or half a page of program code, the network must compress grammatical structures, logical dependencies, and patterns from billions of texts into its weights.

Equally important is a clear **distinction of what an LLM is not**:
- It is **not a verified factual database** that looks up whether a historical date or a literary quote is accurate. It always computes the statistically most plausible continuation.
- In its raw base form, it has **no built-in notion of truth or symbolic understanding**. When a model (especially a small one) has not compressed a fact or poem strongly enough into its weights, it fills the gap with fluent language that is factually fabricated. That is the exact mechanical root of **hallucinations**, whose practical countermeasures (**Prompting & RAG**) we examine in detail in **Lecture 11**.

:::slides-only{minutes="3" subtitle="Cross-entropy as compression and a clear boundary"}
### What a Language Model Does (and Does Not Do)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>The one core task: Next-Token Prediction</strong>
<ul>
<li>Input: preceding sequence of tokens (<em>x</em><sub>1</sub>, …, <em>x</em><sub><em>t</em></sub>).</li>
<li>Output: probabilities over all <em>V</em> vocabulary entries for the next token <em>x</em><sub><em>t</em>+1</sub> (multi-class classification from Lecture 07, just with <em>V</em> &approx; 150,000!).</li>
<li><strong>Compression thesis [@shannon1948entropy; @deletang2024compression]:</strong> Predicting the next token accurately across trillions of texts forces the model to compress grammar, context, and domain patterns into weights.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>What a language model is <em>not</em></strong>
<ul>
<li><strong>Not a factual database:</strong> It does not look up a verified table; it estimates conditional probabilities.</li>
<li><strong>Not a digital brain:</strong> It computes strictly with vectors, matrices, and Softmax probabilities.</li>
<li><strong>Consequence:</strong> When knowledge is missing from the weights, the result is a fluent but factually wrong continuation (<strong>Hallucination &rarr; Lecture 11</strong>).</li>
</ul>
</div>
</div>
</div>

> **Key takeaway:** An LLM is an extraordinarily capable **probability engine for text continuations**; both its strengths *and* its weaknesses (such as hallucinations) come from the exact same principle.
<!-- notes -->
Make the connection to Lectures 05 and 07 completely tangible here: students already know Softmax + Cross-Entropy! The only difference is the number of classes: instead of 6 activities as in Lecture 07, the network selects from 151,936 possible next word pieces.
:::

### Why the Transformer Won Out: Parallel Training, Yet Still $\mathcal{O}(n^2)$ at Inference

Before the **Transformer** took over from 2017 onward, texts and time series were processed for more than two decades by **Recurrent Neural Networks (RNNs)** [@amari1972rnn; @elman1990rnn] and their most influential successor, **Long Short-Term Memory (LSTM)** by **Sepp Hochreiter and Jürgen Schmidhuber (1997)** at TU Munich [@hochreiter1997lstm], together with the **Forget Gate** by **Gers, Schmidhuber, and Cummins (2000)** [@gers2000forget]. An RNN or LSTM reads a sequence as if through a keyhole: word $x_1$ updates an internal memory vector $h_1$, word $x_2$ combines with $h_1$ to form $h_2$, and so on step by step until the end of the sentence $h_n$ (Figure 1, left).

In plain RNNs, this serial design first ran into the notorious problem of **Vanishing Gradients**, which **Sepp Hochreiter (1991)** first analyzed mathematically in his diploma thesis [@hochreiter1991untersuchungen]. The cause is elementary arithmetic of the **chain rule (Lecture 07)**: during training, **backpropagation through time** sends the error signal backward step by step along the chain, multiplying at each word position by a weight factor smaller than 1 (for example, $0.5^{30} \approx 10^{-9}$). Over longer sentences, the gradient shrinks exponentially toward zero: early weights receive virtually no update, and **Gradient Descent** can no longer learn long-range dependencies. The **LSTM** bypassed this endless chain of multiplications with an **additive memory highway (Cell State $C_t$)** where controllable gates selectively add or erase information: because differentiating a sum leaves a factor of 1, gradients flow back stably across hundreds of steps *(you can find the complete schematic of the LSTM cell with its cell-state highway in Figure 2 inside the collapsible Deep Dive directly below this section)*.

*(Quick reading guide to **Big-O notation** for compute and memory cost at sequence length $n$, cf. **[Appendix B](/en/appendix-b-mathematics/)**: **$\mathcal{O}(1)$** means **constant** cost independent of text length, **$\mathcal{O}(n)$** means **linear** cost (doubling the text doubles the cost), and **$\mathcal{O}(n^2)$** means **quadratic** cost: doubling the text costs **four times** as much, because each of the $n$ tokens is compared with all $n$ tokens.)*

Even with stable memory, the serial LSTM principle hit **two hard walls** at internet-scale text volumes:
1. **No parallelization during training:** Because step $t$ must wait for the finished result of step $t-1$, long sentences cannot be split simultaneously across thousands of compute cores on modern GPUs. Sequential depth during training grows linearly with text length ($\mathcal{O}(n)$ serial steps).
2. **Information bottleneck:** The entire preceding paragraph had to be squeezed into a single fixed-size state vector; fine details from the beginning of the text faded over long distances.

The **Transformer** [@vaswani2017attention] (building on early **Fast-Weight** ideas of linear self-attention by **Jürgen Schmidhuber, 1992** [@schmidhuber1992fastweights] and additive **Attention** in machine translation by **Bahdanau, Cho, and Bengio, 2015** [@bahdanau2015attention]) broke through that training wall: through **Self-Attention**, every token accesses all earlier tokens directly in **a single parallel compute step** (depth $\mathcal{O}(1)$; Figure 1, right). It was precisely this **GPU parallelizability during training** that made scaling models to trillions of tokens economically feasible.

At the same time, this breakthrough deserves a **sober technical qualification** that simplified accounts often gloss over: **the Transformer's speed advantage applies during training, not automatically during inference!** When a finished LLM generates an answer in chat, a Transformer must still produce output **one token after another**. Because each new token $t$ looks back at all $t-1$ preceding tokens again, total compute for a sequence of length $n$ grows **quadratically as $\mathcal{O}(n^2)$** (and its cache memory grows linearly as $\mathcal{O}(n)$). A classical RNN or LSTM, by contrast, needs only **constant total memory $\mathcal{O}(1)$** at inference (independent of text length) and constant compute per token, giving **$\mathcal{O}(n)$ linear runtime** overall! That unresolved trade-off is the exact reason current research such as **Mamba** [@gu2024mamba] and **xLSTM** [@beck2024xlstm] (Section 5) seeks to combine the best of both worlds.

![Schematic comparison between sequential RNN/LSTM chains with a serial training bottleneck on the left and parallel Transformer Self-Attention on the right, including a clear comparison of training and inference complexity](/diagrams/en/10-sequentiell-vs-parallel.drawio.svg)

*Figure 1: Sequential RNN/LSTM chains (left) versus parallel Transformer Self-Attention (right), alongside a comparison of training and inference complexity [@hochreiter1997lstm; @vaswani2017attention].*

:::slides-only{minutes="3.5" subtitle="Trade-off between fast parallel training and quadratic inference"}
### From the Word-by-Word Bottleneck to Parallel Attention
<div class="ml-diagram-lg">
  <img src="/diagrams/en/10-sequentiell-vs-parallel.drawio.svg" alt="Comparison of serial RNN/LSTM versus parallel Transformer" />
</div>

> **Core trade-off:** The Transformer wins on **parallel GPU training** and **direct long-range links**, but pays $\mathcal{O}(n^2)$ cost at **inference**, whereas RNN/LSTM ran in $\mathcal{O}(n)$.
<!-- notes -->
Emphasize this often overlooked point: the Transformer is not "faster" in every dimension. Its historical victory lay in splitting training on gigantic text corpora across GPU clusters in parallel and bridging long distances in one hop. At inference over long documents, quadratic O(n^2) is a very real bottleneck!
:::

:::vertiefung{title="Historical Excursus: RNNs, LSTM Gates (Hochreiter & Schmidhuber 1997; Gers et al. 2000), and Classical NLP"}
If you want to trace the pre-Transformer lineage in detail, here are the two most important predecessors summarized compactly:

**1. How an LSTM controls forgetting (dialogue "Anna & Hans", Figure 2):**
Plain RNNs after **Elman (1990)** [@elman1990rnn] multiplied the same weight term over again at every time step, causing gradients over long sentences to shrink exponentially toward zero (*Vanishing Gradients*, analyzed by **Hochreiter, 1991** [@hochreiter1991untersuchungen]). **Hochreiter and Schmidhuber (1997)** [@hochreiter1997lstm] solved this problem with the **LSTM** via an additive memory highway (**Cell State** $C_t$); **Gers, Schmidhuber, and Cummins (2000)** [@gers2000forget] added the pivotal **Forget Gate** so memory can be selectively cleared when topics change. Notice the clean separation of the two states in the schematic (Figure 2): only the cell state $C_{t-1} \rightarrow C_t$ runs straight across horizontally as an additive highway; the previous output $h_{t-1}$ joins $x_t$ to feed the four learned layers (`σ`, `σ`, `tanh`, `σ`), and the newly computed state $h_t = o_t \odot \tanh(C_t)$ splits twice at the output: once upward as the output at step $t$ and once to the right into the next cell $t+1$:

![Schematic diagram of an LSTM cell after Olah with cell-state highway, Forget Gate, Input Gate, Output Gate, and dual output h_t upward and rightward using the Anna (Berlin) and Hans (Munich) dialogue example](/diagrams/en/10-lstm-zelle-anna-hans.drawio.svg)

*Figure 2: Schematic architecture of an LSTM cell with cell-state highway, three controllable gates, and dual output $h_t$ (output at step $t$ upward and pass-through to step $t+1$ rightward) illustrated on the Anna and Hans dialogue [@hochreiter1997lstm; @gers2000forget].*

In the dialogue *"Anna: I live in Berlin. → Hans: I live in Munich. → Anna: How many people live there?"*, the **Forget Gate** ($f_t \approx 0$) clears the outdated location "Berlin" when the speaker changes, the **Input Gate** ($i_t \approx 1$) adds "Munich" into the cell state $C_t$, and the **Output Gate** ($o_t$) exposes the current location for the pronoun *"there"*. Because of the additive update $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$, gradients stay stable over hundreds of steps. For compact time series and low-power sensor or audio chips on edge devices, LSTMs are therefore still used selectively today.

**2. Classical NLP before deep language models:**
Before neural embeddings, classical text pipelines (such as in `NLTK`, the *Natural Language Toolkit*, a Python library for rule- and dictionary-based language processing [@bird2009nltk]) broke text down manually using **sentence breaking**, **stemming** (crudely chopping off word endings: *playing, played → play*), **lemmatization** (dictionary lookup back to the base form), **stopword removal** (dropping words like *the, not, and*), and **TF-IDF** frequency tables. Those techniques still give solid baselines for classical search engines or simple document classification, but they throw away the exact small words (*"not"*, *"but"*, pronouns) that decide the entire meaning in language understanding and text generation.
:::

### Four Milestones Leading to Modern Language Models (Historical Overview)

Today's LLMs are not a sudden accident from 2022; they build on more than five decades of cumulative research. The table below gathers the four decisive milestones along with their scientific priorities:

| Era | Milestone & Primary Sources | What Was Solved for the First Time? |
|---|---|---|
| **1972–2000** | **Amari (1972)** [@amari1972rnn], **Elman (1990)** [@elman1990rnn], **Hochreiter (1991)** [@hochreiter1991untersuchungen], **LSTM** (**Hochreiter & Schmidhuber, 1997** [@hochreiter1997lstm]; Forget Gate **Gers et al., 2000** [@gers2000forget]) | First stable memory across longer sequences without gradient collapse; training, however, remained serial. |
| **1992–2015** | **Fast-Weight Memories** (**Schmidhuber, 1992** [@schmidhuber1992fastweights]) and **Additive Attention** (**Bahdanau, Cho & Bengio, 2015** [@bahdanau2015attention]) | Dynamic, input-dependent weighting of earlier sequence positions (precursor and breakthrough of the attention principle in translation). |
| **2017–2019** | **Transformer** (**Vaswani et al., 2017** [@vaswani2017attention]), **GPT-1/2** (**Radford et al., 2018/2019** [@radford2018gpt1; @radford2019gpt2]), **BERT** (**Devlin et al., 2019** [@devlin2019bert]) | Dispensing with recurrence: purely parallel **Multi-Head Self-Attention** during training; proof of universal **Pre-Training**. |
| **2020–2026** | **GPT-3** [@brown2020gpt3], **Chinchilla** [@hoffmann2022chinchilla], **InstructGPT / RLHF** [@ouyang2022instructgpt], **LLaMA / Llama 2** [@touvron2023llama; @touvron2023llama2], **DeepSeek-R1** [@guo2025deepseekr1], **Qwen3** [@yang2025qwen3] | Scaling to hundreds of billions of parameters, open-weight ecosystem, dialogue alignment (SFT/RLHF), and modern **Reasoning RL**. |

*(Historical note on the early GPT models from their primary papers: **GPT-1 (2018)** had 117M parameters and a 512-token context window trained on BooksCorpus [@radford2018gpt1]; **GPT-2 (2019)** had 1.5B parameters and 1,024 tokens trained on WebText [@radford2019gpt2]; **GPT-3 (2020)** had 175B parameters and 2,048 tokens [@brown2020gpt3]. Today's open models reach a native 32,768-token context length even at 0.6B parameters, as in `Qwen3-0.6B` [@yang2025qwen3].)*

:::slides-only{minutes="2.5" subtitle="Five decades of research rather than sudden hype"}
### Four Milestones Leading to Modern Language Models
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. Sequence Memory (1972–2000)</strong>
<ul>
<li>RNNs (Amari 1972; Elman 1990) [@amari1972rnn; @elman1990rnn] &amp; vanishing-gradient analysis (Hochreiter 1991) [@hochreiter1991untersuchungen].</li>
<li><strong>LSTM</strong> (Hochreiter &amp; Schmidhuber 1997; Forget Gate Gers et al. 2000) [@hochreiter1997lstm; @gers2000forget]: stable memory, but serial training.</li>
</ul>
</div>
<div class="ml-card">
<strong>2. Dynamic Attention (1992–2015)</strong>
<ul>
<li><strong>Fast Weights</strong> (Schmidhuber 1992) [@schmidhuber1992fastweights]: mathematical precursor to linear Self-Attention.</li>
<li><strong>Attention</strong> (Bahdanau et al. 2015) [@bahdanau2015attention]: targeted weighting of relevant input words during translation.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>3. The Transformer (2017–2019)</strong>
<ul>
<li><strong>"Attention Is All You Need"</strong> (Vaswani et al. 2017) [@vaswani2017attention]: pure Self-Attention without recurrence, massively GPU-parallelizable.</li>
<li><strong>BERT</strong> (Encoder) &amp; <strong>GPT-1/2</strong> (Decoder, context 512 / 1,024) [@devlin2019bert; @radford2018gpt1; @radford2019gpt2].</li>
</ul>
</div>
<div class="ml-card">
<strong>4. Scaling, Alignment &amp; Open Weights (2020–2026)</strong>
<ul>
<li><strong>GPT-3</strong> (175B, context 2,048) [@brown2020gpt3] &amp; <strong>Chinchilla</strong> (~20 tokens/param.) [@hoffmann2022chinchilla].</li>
<li><strong>InstructGPT / RLHF</strong> [@ouyang2022instructgpt], <strong>LLaMA</strong> [@touvron2023llama], <strong>DeepSeek-R1</strong> [@guo2025deepseekr1] &amp; <strong>Qwen3</strong> [@yang2025qwen3].</li>
</ul>
</div>
</div>
</div>

> **History of science:** Today's language models rest on a long chain of open foundational research, from the LSTM in Munich and Fast Weights to modern open-weight Transformers.
<!-- notes -->
Point out the clean historical priorities: Hochreiter (1991), Schmidhuber (1992 Fast Weights), Hochreiter & Schmidhuber (1997 LSTM), Gers et al. (2000 Forget Gate) before Bahdanau (2015) and Vaswani (2017).
:::

---

## In Detail: The Transformer, Its Training, and Its Limits

*Level 2: Application & Mechanics*

:::slides-only{layout="section" minutes="0.5"}
# 2. Inside the Transformer
## From text piece (token) through Self-Attention to the Qwen3 architecture
:::

We now follow a text input step by step through the **Transformer** of a modern language model: from splitting the character string into token IDs through embeddings, 28 decoder blocks (including the KV Cache), linear head, and Softmax all the way to decoding, detokenization, and the internal autoregressive feedback loop. To keep the big picture in sight before diving into the technical details, Figure 3 shows the complete **inference data flow** of one concrete example sentence (Charles Dickens, *A Tale of Two Cities*) through **`Qwen3-0.6B`** at a glance:

![Overview diagram of the complete inference data flow through the Transformer using the Dickens example in Qwen3-0.6B across 5 stages: BPE tokenization into 26 token IDs, embedding matrix 26 by 1,024, 28 decoder blocks with Pre-RMSNorm, Masked GQA with RoPE, QK-Norm, causal mask, and KV Cache (96.1 percent attention on wisdom) plus SwiGLU-FFN, passing the final token vector to Final RMSNorm, Linear layer / LM Head (logits z), and Softmax predicting foolish (91.5 percent), ignorance (4.8 percent), and illusion (1.2 percent), decoding to token ID 45237 with separation between detokenization for the user and direct token ID feedback into the embedding with KV Cache](/diagrams/en/10-transformer-end-to-end-beispiel.drawio.svg)

*Figure 3: Complete inference data flow through **`Qwen3-0.6B`** on the Charles Dickens sentence (*A Tale of Two Cities*) across all five stages, from BPE token IDs, embedding, 28 decoder blocks with KV Cache, and LM Head/Softmax to outward detokenization and direct token-ID feedback [@yang2025qwen3].*

**Our running thread across all building blocks:** Instead of abstract toy sentences, **seven famous public-domain sentences from world literature** across four languages accompany us throughout this chapter (German: Kafka *The Metamorphosis* / *Die Verwandlung*, Kafka *The Trial* / *Der Process*, Goethe *Faust I*; English: Shakespeare *Hamlet*, Dickens *A Tale of Two Cities*; Spanish: Cervantes *Don Quixote*; Chinese: *Romance of the Three Kingdoms*) plus **one newly written German everyday sentence guaranteed not to be memorized** (`"Am ersten Tag im neuen Job ... Kaffee über den [?]"`, i.e., *"On my first day at the new job ... spilled my coffee over the [?]"*). After the cross-language benchmarks in Building Block 1, Section 4 presents the full evaluation of all eight sentences on `Qwen3-0.6B`.

### Building Block 1: Subword Tokenization (BPE) as Data Compression

Neural networks process only numbers, never letters. How, then, do you translate arbitrary text into integers (token IDs)? A central flaw of classical word-level vocabularies is the **`<UNK>` token** (*Unknown Token*, a catch-all placeholder for any unseen word): every new word, every typo, and every rare compound word collapses onto the exact same meaningless `<UNK>` placeholder and loses its entire meaning. The table below contrasts the two extremes with today's standard (**Subword Tokenization**):

| Strategy | Vocabulary Size $V$ | Sequence Length $n$ ($\mathcal{O}(n^2)$ Cost) | New / Compound Words | Core Pros & Cons |
|---|---|---|---|---|
| **Single Characters / Bytes** | Tiny (~100–256) | **Very long** (compute explodes) | No `<UNK>`, every character known | Ultra-compact vocabulary, but very long sequences; the network must first assemble words from individual letters. |
| **Whole Words** | **Huge** (millions of entries) | Short | Fail (`<UNK>` placeholder with no meaning) | Natural units, but an unmanageable embedding table and blind to unseen word formations. |
| **Subwords (BPE, standard)** | Balanced (50k–200k) | **Compact** | Losslessly split into known word pieces | **Best trade-off:** Frequent words = 1 token, rare compounds = a few known pieces, never `<UNK>`. |

The most widespread subword algorithm in modern LLMs is **Byte-Level Byte-Pair Encoding (BPE)**. **Philip Gage (1994)** originally invented BPE as a simple **data compression algorithm** [@gage1994bpe]; **Rico Sennrich, Barry Haddow, and Alexandra Birch (2016)** adapted it to neural language models [@sennrich2016bpe]. During the one-time **tokenizer training** phase (before training the language model itself), it operates in four clear steps:
1. **Pre-tokenization:** A simple initial split roughly separates text at word boundaries and punctuation marks (so words do not merge across spaces; modern models such as `Qwen3` deliberately isolate each individual digit `0`–`9` here).
2. **Start on UTF-8 bytes:** All 256 base bytes form the starting vocabulary (so **not a single character** can ever be unknown!).
3. **Iterative merging (growing to 3+ letters too!):** In each **BPE merge step**, the algorithm counts which adjacent token pair occurs most frequently in the training corpus and adds it to the vocabulary as 1 new token. Because subsequent merges can combine pieces that were already merged earlier, frequent words grow step by step to 3, 4, or more letters: first, for instance, `'t' + 'h'` $\rightarrow$ `'th'`, and a few steps later the finished 2-letter token `'th'` merges with `'e'` $\rightarrow$ **`'the'`**!
4. **Stop at target size $V$ (never delete!):** BPE **never deletes older tokens**; all individual bytes and intermediate pieces remain available as a fallback. Once the target vocabulary size $V$ is reached (50,257 in `GPT-2`, 100,277 in `GPT-4` / `cl100k`, 151,936 in `Qwen3`, or 200,019 in `GPT-4o` / `o200k`), tokenizer training stops and the vocabulary together with its merge order stays permanently frozen. Rare long words such as the German compound `Donaudampfschifffahrtsgesellschaft` do not make it into the vocabulary as a single entry and are instead assembled losslessly from their more frequent subword pieces.

*(Note on related methods: alongside BPE, older or alternative model families use two closely related subword variants built on the same principle: **WordPiece** in `BERT`, which merges pairs by likelihood gain [@wu2016wordpiece], and **Unigram / SentencePiece** in `T5` and `Gemma`, which starts the other way around with an oversized vocabulary and iteratively prunes the least useful tokens [@kudo2018sentencepiece].)*

Try the BPE principle directly on **any text of your choice** and use the merge slider or step buttons (`⏮ 0`, `◀ −1`, `▶ +1`, `⏭ End`) to watch single characters merge step by step into compact subword tokens (for real 100k–200k production vocabularies, [tiktokenizer.vercel.app](https://tiktokenizer.vercel.app/) is also a handy companion):

:::marimo{title="Interactive BPE Free-Text Workshop: Your Own Text from Characters to Subwords" source="/notebooks/en/marimo/10_bpe_freetext_demo.py" description="Type any text you like, compare single characters, BPE subwords, and whole words, and step live through every individual BPE pair merge using the slider or step buttons."}
:::

Frequent words like `'the'`, `'und'`, or `'research'` remain exactly **one single token** in real models; rare or compound words like `Donaudampfschifffahrtsgesellschaft` are cleanly decomposed into known word pieces (`['D', 'ona', 'ud', 'amp', 'fs', 'ch', 'if', 'ff', 'ah', 'rt', 'sg', 'es', 'ellschaft']` = 13 tokens in `Qwen3`). This decomposition has three tangible practical consequences, which we measure and compare directly across **four real tokenizer generations (`GPT-2`, `GPT-4 / cl100k`, `GPT-4o / o200k`, and `Qwen3`)** in Figure 4:
1. **Language efficiency ("token tax"):** The exact same short sentence (*"Artificial intelligence transforms university education and research."* and its direct translations) takes virtually the same 8–9 tokens in English across all four tokenizers, but in German takes 25 tokens in `GPT-2`, 19 in `GPT-4`/`Qwen3`, and 13 in `GPT-4o`. The most dramatic jump appears in Chinese: **42 tokens in `GPT-2` $\rightarrow$ 23 in `GPT-4` $\rightarrow$ 11 in `GPT-4o` $\rightarrow$ just 7 tokens in `Qwen3` (6.0× more compact than GPT-2!)**. A tokenizer is therefore never neutral: because commercial LLM APIs bill not per word or character, but **per processed input and output token** (for example, price per million tokens), a sentence with twice as many tokens in a given language immediately causes double the API cost, longer response latency, and a context window that fills twice as fast.
2. **Number arithmetic (surprising finding in Figure 4):** For the arithmetic string `123456789 + 987654321 = 1111111110`, `GPT-2`, `GPT-4`, and `GPT-4o` each use 14 tokens, whereas **`Qwen3` uses 32 tokens**! That is not a flaw, but a **deliberate architectural decision**: modern models like `Qwen3` split digits during pre-tokenization into individual digits (`'1', '2', '3', ...`) so the network can learn place values and arithmetic cleanly instead of memorizing arbitrary 3-digit chunks.
3. **Why LLMs stumble when counting letters:** When the model sees the word `strawberry` as two or three bundled token IDs, its input vector does not directly "see" the individual letters `r`, only learned internal associations.

![Bar chart of real token counts for GPT-2, GPT-4, GPT-4o, and Qwen3 across four languages plus a German compound word and a digit sequence](/figures/en/10-bpe-token-vergleich-sprachen.png)

*Figure 4: Measured token counts across four real tokenizer generations (`GPT-2`, `GPT-4`, `GPT-4o`, `Qwen3`) for four languages, a German compound word, and a digit sequence.*

To introduce our running thread directly, the table below lists all **seven world-literature classics plus the open control sentence** verbatim (with English translations for the non-English prompts), followed immediately by Figure 5 comparing their measured token counts in `GPT-2` (2019) and `Qwen3` (2025):

| Work (Language) | Full Input Prompt (Target Original Word in Parentheses) | Qwen3 (GPT-2) |
|---|---|---:|
| **DE: Kafka, *The Metamorphosis*** | `Als Gregor Samsa eines Morgens aus unruhigen Träumen erwachte, fand er sich in seinem Bett zu einem ungeheueren …` (`Ungeziefer`) – *"As Gregor Samsa awoke one morning from uneasy dreams, he found himself transformed in his bed into a gigantic ..."* (*vermin*) | 33&nbsp;(42) |
| **DE: Kafka, *The Trial*** | `Jemand mußte Josef K. verleumdet haben, denn ohne daß er etwas Böses getan hätte, wurde er eines Morgens …` (`verhaftet`) – *"Someone must have slandered Josef K., for without having done anything wrong, one morning he was ..."* (*arrested*) | 31&nbsp;(44) |
| **DE: Goethe, *Faust I*** | `Habe nun, ach! Philosophie, Juristerei und Medizin, und leider auch …` (`Theologie`) – *"I have, alas, [studied] philosophy, jurisprudence, and medicine, and sadly also ..."* (*theology*) | 20&nbsp;(25) |
| **EN: Shakespeare, *Hamlet*** | *"To be, or not to be, that is the ..."* (`question`) | 11&nbsp;(11) |
| **EN: Dickens, *A Tale of Two Cities*** | *"It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of ..."* (`foolishness`) | 26&nbsp;(26) |
| **ES: Cervantes, *Don Quixote*** | `En un lugar de la Mancha, de cuyo nombre no quiero …` (`acordarme`) – *"In a village of La Mancha, the name of which I have no desire to ..."* (*recall*) | 14&nbsp;(20) |
| **ZH: *Three Kingdoms*** | `话说天下大势，分久必合，合久必…` (`分`) – *"The empire, long divided, must unite; long united, must ..."* (*divide*) | 13&nbsp;(30) |
| **DE: Control Sentence (new)** | `Am ersten Tag im neuen Job war ich so nervös, daß ich aus Versehen meinen Kaffee über den …` (open!) – *"On my first day at the new job I was so nervous that I accidentally spilled my coffee over the ..."* | 23&nbsp;(34) |

![Bar chart of token counts for all seven world-literature classics and the control sentence comparing GPT-2 and Qwen3](/figures/en/10-bpe-token-vergleich-klassiker.png)

*Figure 5: Measured token counts for all seven public-domain world-literature classics and the open control sentence comparing `GPT-2` (2019) and `Qwen3` (2025).*

:::slides-only{minutes="2.5" subtitle="How text is compressed losslessly into frequent word pieces"}
### Building Block 1: Subword Tokenization (BPE)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Trade-off: Words vs. Characters vs. BPE</strong>
<ul>
<li><strong>Whole words:</strong> Millions of entries required; compounds &amp; typos become <code>&lt;UNK&gt;</code>.</li>
<li><strong>Single characters:</strong> Sequences grow extremely long &rarr; <em>O</em>(<em>n</em><sup>2</sup>) cost explodes.</li>
<li><strong>Solution BPE [@gage1994bpe; @sennrich2016bpe]:</strong> Pre-tokenization + start from UTF-8 bytes, iteratively merge the most frequent pairs up to vocabulary size <em>V</em> (<code>Qwen3</code>: 151,936).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Three immediate practical consequences of BPE</strong>
<ul>
<li><strong>"Token tax" by language:</strong> APIs charge per token &rarr; more pieces mean higher API costs and shorter effective context.</li>
<li><strong>Intentional digit split:</strong> Modern tokenizers like <code>Qwen3</code> split every digit individually (<code>'1','2','3'</code>) for more reliable arithmetic.</li>
<li><strong>Letter blindness:</strong> The model sees whole token IDs, not individual letters directly.</li>
</ul>
</div>
</div>
</div>

> **Link to our core thesis:** BPE was originally invented in 1994 as a **data compression algorithm**; compression begins even before the first neural layer.
<!-- notes -->
Highlight the surprising digit finding: more tokens are almost always worse, except for numbers, where modern tokenizers like Qwen3 intentionally encode each digit individually so addition and place values work cleanly.
:::

:::slides-only{minutes="2.5" subtitle="Four real tokenizer generations across 4 languages, a compound word, and digits"}
### Empirical Tokenizer Comparison: Languages &amp; Special Cases
<div class="ml-diagram-lg">
  <img src="/figures/en/10-bpe-token-vergleich-sprachen.png" alt="Bar chart of token counts for GPT-2 vs GPT-4 vs GPT-4o vs Qwen3 across four languages, a German compound word, and a digit sequence" />
</div>

> **Finding:** On English, all four generations sit at 8–9 tokens; on Chinese, the same sentence shrinks from 42 (`GPT-2`) to **7 (`Qwen3`, 6× more compact)**, while `Qwen3` deliberately splits digits one by one (32 instead of 14).
<!-- notes -->
Walk from top to bottom across the four tokenizer generations (GPT-2 -> GPT-4 cl100k -> GPT-4o o200k -> Qwen3): English barely changes over 6 years, Chinese improves by a factor of 6, and at the bottom on numbers the trend intentionally reverses for better arithmetic.
:::

:::slides-only{minutes="2.5" subtitle="These 7 public-domain classics + 1 everyday sentence accompany us through Lecture 10"}
### Our Running Examples: 7 World-Literature Classics + Control Sentence
<table style="font-size:0.70em;line-height:1.18;width:100%;border-collapse:collapse;">
<thead>
<tr><th style="padding:2.5px 6px;text-align:left;white-space:nowrap;">Work (Language)</th><th style="padding:2.5px 6px;text-align:left;">Full Input Prompt (Target Original Word in Parentheses)</th><th style="padding:2.5px 6px;text-align:right;white-space:nowrap;">Qwen3 (GPT-2)</th></tr>
</thead>
<tbody>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>DE: Kafka, <em>Metamorphosis</em></strong></td><td style="padding:2.5px 6px;"><em>"Als Gregor Samsa eines Morgens aus unruhigen Träumen erwachte, fand er sich in seinem Bett zu einem ungeheueren …"</em> (<code>Ungeziefer</code>)</td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">33&nbsp;(42)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>DE: Kafka, <em>The Trial</em></strong></td><td style="padding:2.5px 6px;"><em>"Jemand mu&szlig;te Josef K. verleumdet haben, denn ohne da&szlig; er etwas Böses getan hätte, wurde er eines Morgens …"</em> (<code>verhaftet</code>)</td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">31&nbsp;(44)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>DE: Goethe, <em>Faust I</em></strong></td><td style="padding:2.5px 6px;"><em>"Habe nun, ach! Philosophie, Juristerei und Medizin, und leider auch …"</em> (<code>Theologie</code>)</td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">20&nbsp;(25)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>EN: Shakespeare, <em>Hamlet</em></strong></td><td style="padding:2.5px 6px;"><em>"To be, or not to be, that is the ..."</em> (<code>question</code>)</td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">11&nbsp;(11)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>EN: Dickens, <em>Two Cities</em></strong></td><td style="padding:2.5px 6px;"><em>"It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of ..."</em> (<code>foolishness</code>)</td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">26&nbsp;(26)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>ES: Cervantes, <em>Quixote</em></strong></td><td style="padding:2.5px 6px;"><em>"En un lugar de la Mancha, de cuyo nombre no quiero …"</em> (<code>acordarme</code>)</td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">14&nbsp;(20)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>ZH: <em>Three Kingdoms</em></strong></td><td style="padding:2.5px 6px;"><code>话说天下大势，分久必合，合久必…</code> (<code>分</code>) &mdash; <em>“The empire, long divided, must unite; long united, must …”</em></td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">13&nbsp;(30)</td></tr>
<tr><td style="padding:2.5px 6px;white-space:nowrap;"><strong>DE: Control (new)</strong></td><td style="padding:2.5px 6px;"><em>"Am ersten Tag im neuen Job war ich so nervös, da&szlig; ich aus Versehen meinen Kaffee über den …"</em> <em>(coffee spill, open!)</em></td><td style="padding:2.5px 6px;text-align:right;white-space:nowrap;">23&nbsp;(34)</td></tr>
</tbody>
</table>

> **Why exactly these 8 sentences?** Even at tokenization, `Qwen3` saves tokens dramatically on Chinese (2.3×) and German (1.4×); in Section 4 we test attention, probabilities, and language limits live on the exact same sentences!
<!-- notes -->
Briefly introduce all 8 sentences here so the audience recognizes every quote later during Self-Attention (Dickens & Three Kingdoms) and in the Case Study. Especially striking: Chinese drops from 30 (GPT-2) to 13 tokens (Qwen3), while English stays identical (11 and 26).
:::

### Building Block 2: Token Embeddings and Word Order (Positional Encoding & RoPE)

A raw token ID such as 4217 is initially just an arbitrary dictionary index; index 4218 bears no semantic similarity to 4217. Just like our song embeddings in **Lecture 03**, the Transformer therefore looks up every token ID in a learnable **embedding table** of size $V \times d_{\text{model}}$ and replaces the integer with a dense meaning vector in $\mathbb{R}^{d_{\text{model}}}$. In **`Qwen3-0.6B`**, this table holds $151{,}936\text{ vocabulary size }V \times 1{,}024\text{ vector width }d_{\text{model}} = 155.6\text{ million}$ weights; for memory efficiency, the input embedding and final output matrix share the exact same weights (*Weight Tying*) [@yang2025qwen3].

At this point, however, a decisive problem arises: because Self-Attention processes all token vectors in a sequence **simultaneously and symmetrically**, without additional information it would be blind to word order (*"The dog bites the man"* would look identical to *"The man bites the dog"*, and if *"A loves B"* were the same as *"B loves A"*, much of literature would not exist). Every token therefore receives a **position signal**:
- **Historical solution (Vaswani et al., 2017):** Fixed sine and cosine waves (or learned absolute position vectors in GPT-2) were simply added to the embedding vector at the input [@vaswani2017attention]. Drawback: the model learns rigid absolute positions ("word 17") and struggles to generalize beyond the maximum length seen during training.
- **Today's standard: RoPE (*Rotary Position Embedding*, Su et al., 2021/2024):** Rather than adding numbers onto the embedding, RoPE splits each $d$-dimensional Query and Key vector inside the attention layer into $d/2$ two-dimensional coordinate pairs (for `head_dim = 128`, 64 small 2D pairs) and **rotates** each pair like a **clock hand** by a position-dependent angle $m \cdot \theta_k$ [@su2024rope]. The front pairs rotate quickly (fine resolution for immediate neighboring words), while the rear pairs rotate slowly (coarse resolution across entire paragraphs).

**Concrete example "The dog bites the man" vs. "The man bites the dog" (Figure 6):** Suppose we number word positions using **0-based indexing** (`0: The`, `1: dog`, `2: bites`, `3: the`, `4: man`) and a 2D pair rotates by $30^\circ$ per position. In **Sentence A** (*"The **dog** bites the **man**"*), `Pos 1: dog` sits at **30°** (1 o'clock) and `Pos 4: man` sits at **120°** (4 o'clock): moving from dog to man rotates the angle by **+90° clockwise** (in causal decoder attention, the later Query $q_{\text{man}}$ looks back by −90° at the earlier Key $k_{\text{dog}}$). In **Sentence B** (*"The **man** bites the **dog**"*), both swap places: moving from dog (120°) to man (30°) rotates the angle by **−90° counterclockwise** (causally, $q_{\text{dog}}$ now looks back at $k_{\text{man}}$)! Because Query and Key carry distinct base orientations ($W_Q \neq W_K$), the opposite rotation direction (+90° vs. −90°) produces **two clearly different values** in the dot product $(R_i q)^\top (R_j k) = q^\top R_{j-i} k$ (cf. **Appendix B**), allowing the model to reliably tell biter from bitten. Even if Sentence A appears much farther into a document (for instance, at position 501 and position 504), both clock hands rotate further, yet the directed angle between *dog* and *man* stays **again exactly +90°**! That is why modern models like `Qwen3` scale cleanly to context windows of 32,768 to over one million tokens.

![Two-part diagram for Building Block 2: left compares the two sentences The dog bites the man versus The man bites the dog with relative distance +3 versus -3; right shows two RoPE clock-hand diagrams directly for Sentence A with +90 degrees clockwise and Sentence B with -90 degrees counterclockwise](/diagrams/en/10-rope-uhrzeiger-beispiel.drawio.svg)

*Figure 6: **RoPE (*Rotary Position Embedding*)** [@su2024rope] on the sentence pair "The dog bites the man" vs. "The man bites the dog" (0-indexed positions `0: The`, `1: dog`, `4: man`, rotation direction +90° vs. −90°).*

:::slides-only{minutes="3" subtitle="Token numbers become meaning vectors with a sense of relative position"}
### Building Block 2: Token Embeddings and Word Order (RoPE)
<div class="ml-diagram-lg">
  <img src="/diagrams/en/10-rope-uhrzeiger-beispiel.drawio.svg" alt="RoPE comparison The dog bites the man versus The man bites the dog with +90 vs -90 degree rotation direction" />
</div>

> **Takeaway:** **Embeddings** (155.6M weights) provide base meaning; **RoPE** rotates 2D pairs by a position angle so **dog before man (+90°)** and **man before dog (−90°)** yield distinct dot products [@su2024rope].
<!-- notes -->
Walk the audience directly from left to right through the same example: in Sentence A we rotate from dog (30°) to man (120°) by +90° clockwise; in Sentence B we rotate from dog (120°) to man (30°) by -90° counterclockwise! Because Query and Key have distinct base orientations, the dot product separates biter and bitten, and at positions 501 & 504 the directed angle remains exactly +90°!
:::

:::slides-only{layout="section" minutes="0.5"}
# 2b. Self-Attention & Multi-Head / GQA
## How words exchange context via Query, Key & Value
:::

### Building Block 3: Self-Attention, Causal Masking, Multi-Head, and GQA

**Self-Attention** lets every word in a sentence look at all earlier words and weight which of them matter for its current meaning [@vaswani2017attention]. How, then, does the vector for the word *"bank"* know after the embedding step whether this particular sentence refers to a *riverbank* or a *financial institution*? Using three small projection matrices ($W_Q, W_K, W_V$), each token computes three roles that we can see directly on our opening sentence **"The bank by the river was crumbling"**:
1. **Query ($Q$, search question):** The current word's question to the sentence (*"bank" asks: "Which other words tell me whether this is a riverside slope or a financial institution?"*).
2. **Key ($K$, descriptor / lookup key):** A concise label each earlier word advertises for matching (*"river" and "crumbling" signal their connection to nature and terrain and match the Query of "bank" strongly, whereas filler words like "by" or "was" barely match*).
3. **Value ($V$, content):** The meaning each word contributes. Because *"river"* and *"crumbling"* match *"bank"*'s Query well, their contents flow strongly into *"bank"* (while unimportant words like *"by"* contribute very little): from this point on, the model clearly represents a *riverbank*.

Self-Attention works in the exact same way on our literary examples: in Dickens's mirrored phrasing (*"it was the age of wisdom, it was the age of ..."*), the model recognizes the repetition (`age of X, age of Y`) and places 96.1% of its attention at the final token (`of`) directly onto `wisdom` in order to predict the matching opposite `foolishness`.

For every token $i$, the calculation unfolds in four crisp steps:
1. **Measure similarity ($q_i \cdot k_j$):** The token compares its Query $q_i$ via a **dot product** against the **Key** $k_j$ of every earlier token. As a matrix multiplication, this runs extremely fast and yields high scores when Query and Key align *(cf. Lecture 03 / Appendix B)*.
2. **Scale for stability ($/\,\sqrt{d_k}$):** Because the dot product sums across $d_k$ entries, its values grow larger as the dimension increases. Dividing by the standard deviation $\sqrt{d_k}$ keeps magnitudes well-behaved so Softmax does not saturate into extreme 0 or 1 values.
3. **Mask future tokens & normalize ($\text{softmax}(\dots + M)$):** The **causal mask $M$** sets all subsequent tokens ($j > i$) to $-\infty$, forcing their weight to exactly 0 ($e^{-\infty} = 0$; they are effectively masked out). **Softmax** (Lecture 07) converts the remaining scores into positive percentage weights summing to 100%.
4. **Mix contents ($\cdot\, V$):** The **Values** of the earlier tokens are combined in a weighted sum using these percentage weights, producing the new, context-aware vector.

Written as a matrix equation for all tokens simultaneously, **Scaled Dot-Product Attention** is:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V
$$

The **causal mask $M$** is indispensable during parallel training: because the full sentence is already present all at once, without a mask the third word could simply peek ahead at the fourth word instead of learning to predict it. Masking out all subsequent positions ($j > i$) restricts every token to attend exclusively to itself and earlier tokens.

Why is a single attention mechanism not enough? Because **very different relationships matter simultaneously** within one sentence: one link tracks grammar (subject $\leftrightarrow$ verb), another resolves pronouns (*"it"* $\leftrightarrow$ *"animal"*), and a third spots parallelisms or contrasts (*"wisdom"* $\leftrightarrow$ *"foolishness"*). **Multi-Head Attention (MHA)** therefore runs several independent attention **heads** in parallel and combines their outputs afterward.

Modern LLMs (such as `Qwen3`, `Llama 3`, and `DeepSeek`) add two decisive refinements:
- **Grouped-Query Attention (GQA, introduced by Joshua Ainslie et al., Google Research, 2023 [@ainslie2023gqa], generalizing Multi-Query Attention by Noam Shazeer, 2019 [@shazeer2019mqa]):** Rather than giving every Query head its own Key/Value pair, groups of Query heads share common Key/Value heads (Figure 7). In `Qwen3-0.6B`, **16 Query heads share 8 KV heads** (a 2:1 ratio) [@yang2025qwen3]: language quality remains virtually identical, yet KV Cache memory during inference drops by **exactly 50%** (and in `Qwen3-235B`, with 64 Q / 4 KV, by 93.8%)!
- **QK-Norm:** Before computing the dot product $Q K^\top$, Query and Key are additionally normalized (`RMSNorm`) so attention scores do not explode numerically in very deep networks (introduced by **Henry et al., 2020** [@henry2020qknorm], scaled to huge networks by **Dehghani et al., 2023** [@dehghani2023vit22b], and used in `Qwen3` [@yang2025qwen3]).

![Three-part schematic comparing standard Multi-Head Attention (1:1), Grouped-Query Attention (GQA, 2:1 as in Qwen3-0.6B with halved KV Cache), and Multi-Query Attention (MQA, all Query heads sharing a single KV head)](/diagrams/en/10-gqa-vs-mha.drawio.svg)

*Figure 7: Memory optimization via **Grouped-Query Attention (GQA)** between standard MHA (left) and Multi-Query Attention (right) [@ainslie2023gqa; @shazeer2019mqa; @yang2025qwen3].*

:::slides-only{minutes="3.5" subtitle="How words exchange context via search query, key, and content"}
### Building Block 3: Self-Attention with Query, Key, Value &amp; Causal Mask
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Example "The bank by the river was crumbling" (3 roles)</strong>
<ul>
<li><strong>Query (<em>Q</em>, search question):</strong> "bank" looks for clues telling whether this means a riverbank or a financial institution.</li>
<li><strong>Key (<em>K</em>, lookup label):</strong> Descriptor advertised by each word ("river" &amp; "crumbling" strongly match the Query of "bank").</li>
<li><strong>Value (<em>V</em>, content):</strong> Meaning passed along by each matching word &rarr; "bank" becomes a riverbank.</li>
</ul>
<div style="margin-top:0.5rem;padding:0.4rem 0.65rem;border-radius:7px;background:rgba(136,208,255,0.10);border:1px solid rgba(136,208,255,0.28);text-align:center;font-family:'JetBrains Mono',ui-monospace,monospace;font-size:0.86em;">Attention(<em>Q</em>, <em>K</em>, <em>V</em>) = softmax( (<em>Q K</em><sup>T</sup>) / &radic;<em>d</em><sub>k</sub> + <em>M</em> ) &middot; <em>V</em></div>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Four compact calculation steps</strong>
<ul>
<li><strong>Dot product <em>Q K</em><sup>T</sup>:</strong> Rapidly measures which Keys match the Query.</li>
<li><strong>Scaling 1 / &radic;<em>d</em><sub>k</sub>:</strong> Divides by the standard deviation so Softmax does not tip into 0/1 extremes.</li>
<li><strong>Causal mask <em>M</em> (&minus;&infin;):</strong> Masks out future tokens (<em>j</em> &gt; <em>i</em>) &rarr; no peeking during training!</li>
<li><strong>Softmax &middot; <em>V</em>:</strong> Percentage weights (sum 100%) blend the matching contents.</li>
</ul>
</div>
</div>
</div>

> **Outcome of Self-Attention:** For *"bank"*, $Q$ and $K$ determine how strongly it attends to *"river"* and *"crumbling"*; **$V$** supplies their semantic content so *"bank"* clearly becomes a riverbank.
<!-- notes -->
Be sure to clear up the common mix-up: the score from Query x Key only produces percentage weights (e.g., high weights from "bank" onto "river" and "crumbling"). Only multiplying by the Value vector shifts the meaning of "bank" toward a riverbank.
:::

:::slides-only{minutes="2.5" subtitle="Multiple specialized viewpoints and stability via QK-Norm"}
### Multi-Head Attention, GQA, and QK-Norm
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Why run multiple heads in parallel? (MHA)</strong>
<ul>
<li>A single head would have to blend every sentence relationship into one weight table.</li>
<li>Multiple heads specialize automatically: Head A tracks syntax, Head B pronouns, Head C contrasts or mirror patterns.</li>
<li>At the end, all head outputs are merged back into one vector of width <em>d</em><sub>model</sub>.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Modern upgrades (2020–2026)</strong>
<ul>
<li><strong>Grouped-Query Attention (GQA [@ainslie2023gqa]):</strong> Groups of Query heads share common KV heads (<code>Qwen3-0.6B</code>: <strong>16 Q sharing 8 KV</strong> &rarr; half the KV Cache!).</li>
<li><strong>QK-Norm [@henry2020qknorm; @dehghani2023vit22b]:</strong> Normalizes <em>Q</em> and <em>K</em> before the dot product to prevent numerical blow-up in deep nets.</li>
</ul>
</div>
</div>
</div>

> **Link to Lectures 08 &amp; 09:** Already on the malaria cells (`ViT-Tiny` [@dosovitskiy2021vit]), we saw different attention heads tracking distinct structures (parasite vs. cell contour) simultaneously.
<!-- notes -->
Bridge back to Lectures 08 and 09 (ViT-Tiny): the exact same Multi-Head principle that worked on images (different heads on parasite and cell rim) here decomposes text into grammatical and semantic links. On the next slide we visualize GQA directly alongside MHA and MQA.
:::

:::slides-only{minutes="2.0" subtitle="How Grouped-Query Attention halves the KV Cache (up to −93.8% on giant models)"}
### Memory Optimization: MHA vs. GQA vs. MQA
<div class="ml-diagram-lg">
  <img src="/diagrams/en/10-gqa-vs-mha.drawio.svg" alt="Comparison of Multi-Head Attention, Grouped-Query Attention, and Multi-Query Attention" />
</div>

> **Efficiency lever:** GQA [@ainslie2023gqa] hits the exact sweet spot between expensive MHA (1:1) and lossy MQA (n:1) [@shazeer2019mqa]: in `Qwen3-0.6B` the KV Cache drops by 50%, and in `Qwen3-235B` by 93.8% [@yang2025qwen3].
<!-- notes -->
Trace the evolution from left to right: in 2017 every Query head owned its own KV pair (heavy memory). MQA was ultra-lean but lost quality. GQA groups Query heads onto shared KV heads and delivers essentially full MHA quality at half (or one-sixteenth) the cache cost.
:::

:::vertiefung{title="Mathematical Deep Dive 1: Scaled Dot-Product Attention Worked Through on a 3-Token Example"}
To see that attention is nothing more than elementary matrix multiplication, let us work through a small 3-token example of dimension $d_k = 2$ by hand (without masking for simplicity, scaling factor $\sqrt{2} \approx 1.414$). Suppose the three tokens **"bank"**, **"by"**, and **"river"** produce the following small vectors after multiplying by $W_Q, W_K, W_V$:

- **Queries:** $q_{\text{bank}} = [1, 0]$, $q_{\text{by}} = [0, 1]$, $q_{\text{river}} = [1, 1]$
- **Keys:** $k_{\text{bank}} = [1, 0]$, $k_{\text{by}} = [0, 1]$, $k_{\text{river}} = [2, 0]$
- **Values:** $v_{\text{bank}} = [1, 0]$, $v_{\text{by}} = [0, 1]$, $v_{\text{river}} = [0, 2]$

We compute the new, contextualized representation for token 1 (**"bank"**):

1. **Dot products $q_{\text{bank}} \cdot k_j$:**
   - with *bank*: $1\cdot 1 + 0\cdot 0 = 1$
   - with *by*: $1\cdot 0 + 0\cdot 1 = 0$
   - with *river*: $1\cdot 2 + 0\cdot 0 = 2$
2. **Scaling by $\sqrt{d_k} = \sqrt{2} \approx 1.414$:**
   $[0.71;\; 0.00;\; 1.41]$
3. **Softmax (exponentials $e^{0.71}\approx 2.03,\; e^0 = 1.00,\; e^{1.41}\approx 4.11$; sum $7.14$):**
   Attention weights $\alpha = [28.4\%;\; 14.0\%;\; 57.6\%]$. The word *"bank"* places more than half of its weight onto *"river"*!
4. **Weighted sum of Values $\sum \alpha_j v_j$:**

$$
z_{\text{bank}} = 0.284 \cdot [1, 0] + 0.140 \cdot [0, 1] + 0.576 \cdot [0, 2] = [0.284,\; 1.292]
$$

The previously neutral vector $[1, 0]$ for *"bank"* has been infused with the *"river"* context in a single weighted sum. In a causally masked decoder, analogously, the later token *"river"* (or *"crumbling"*) looks back at the earlier *"bank"*, whereas *"bank"* itself cannot yet see subsequent tokens. *(For detailed matrix fundamentals, see **[Appendix B](/en/appendix-b-mathematics/)**.)*
:::

:::slides-only{layout="section" minutes="0.5"}
# 2c. Modern Decoder-Only Architecture & MoE
## From the original Transformer (2017) to `Qwen3` and frontier LLMs
:::

### Building Block 4: From the Original Transformer (2017) to the Modern `Qwen3` Architecture (2025/2026)

A single attention step exchanges information *between* different word positions, but by itself it is still a linear combination of Value vectors. Every **Transformer block** therefore cleanly separates **two consecutive sub-blocks** and safeguards both with **residual skip connections** (from the Outlook of **Lecture 07**: Highway Networks / ResNet [@srivastava2015highway; @he2016resnet], so original information and gradients can bypass the block without loss) and **normalization**:
1. **Attention sub-block (establishing context between words):** In this first half of a Transformer block, all words in a sentence exchange information with one another so each word knows its concrete role in context (e.g., *"bank"* + *"river"* $\rightarrow$ *riverbank*). Technically this happens in three clear sub-steps: first `Pre-RMSNorm` brings the input vector's magnitudes into a stable range; next, **causally masked Grouped-Query Attention** (`Masked GQA`, with **RoPE** (*Rotary Position Embedding*) and **QK-Norm** (*Query-Key Normalization*)) computes the weighted context blend across all earlier words; finally, `+ Residual` adds this new context signal onto the unchanged original vector so no baseline information is lost.
2. **Feed-Forward sub-block (knowledge processing per individual word):** After a second `Pre-RMSNorm`, each token vector passes *independently on its own* through a nonlinear neural network, today usually built as a **SwiGLU-FFN** (*Swish-Gated Linear Unit*, Shazeer 2020 [@shazeer2020glu]), followed by `+ Residual`. How does such a **SwiGLU-FFN** work (also zoomed in as the *SwiGLU module* in the schematic below)? Whereas a classical FFN simply computes `Linear → ReLU → Linear`, SwiGLU splits the path into **two parallel branches**: one linear branch transforms the vector, while the second branch uses another linear layer and the smooth **SiLU activation** to compute a learnable **control valve (gate)** multiplied elementwise (`×`) with the first branch before the output projection compresses back to $d_{\text{model}}$. In this way, the network can regulate token by token which of its millions of learned language and factual neurons are passed through or damped.

To place the famous original diagram from **Vaswani et al. (2017)** [@vaswani2017attention] cleanly into today's landscape, look at Figure 8: the **original 2017 Transformer** was designed specifically for **machine translation** (for example, German $\rightarrow$ English) and therefore had **two separate columns**: a bidirectional **Encoder** (left) for the source sentence and a causally masked **Decoder** (right) that looked over to the Encoder via **Cross-Attention**. Over the following years, this original design split into **three specialized families**:
- **Encoder-Only (`BERT`, `RoBERTa`, `BGE`):** Keeps only the left half (bidirectional view to both left *and* right) [@devlin2019bert]. Ideal for text classification and dense **search embeddings** (the foundation of **RAG** in **Lecture 11**), but not for free-form text generation.
- **Encoder-Decoder (`Vaswani 2017`, `T5`, `Whisper`):** Keeps both columns [@vaswani2017attention; @raffel2020t5; @radford2023whisper]. Still strong for cleanly separated input/output tasks such as audio transcription (`Whisper` [@radford2023whisper]) or specialized translators.
- **Decoder-Only (`GPT`, `Qwen3`, `Claude`, `Gemini`, `Llama`):** Drops the separate Encoder and Cross-Attention completely. This simpler half prevailed for modern LLMs because *every* task (translation, summarization, question answering, code) can be written uniformly as **one single text sequence** (prompt followed by answer). A single, uniform block architecture can therefore put every parameter to work on every task, avoids architectural seams, and scales far more cleanly to billions of parameters.

![Comparison of the historical Encoder-Decoder Transformer after Vaswani et al. (2017) on the left and the three modern families Encoder-Only, Encoder-Decoder, and Decoder-Only on the right](/diagrams/en/10-vaswani-vs-familien.drawio.svg)

*Figure 8: From the historical Encoder-Decoder Transformer of Vaswani et al. [@vaswani2017attention] (left) to the three specialized architecture families **Encoder-Only**, **Encoder-Decoder**, and **Decoder-Only** (right).*

:::slides-only{minutes="3.0" subtitle="Why modern language models drop the left half of 2017"}
### From the Original Transformer (2017) to Three Architecture Families
<div class="ml-diagram-lg">
  <img src="/diagrams/en/10-vaswani-vs-familien.drawio.svg" alt="Original Vaswani 2017 Encoder-Decoder compared with Encoder-Only, Encoder-Decoder, and Decoder-Only" />
</div>

> **Why Decoder-Only won:** When prompt and answer sit inside *one* continuous sequence, a single uniform architecture suffices and scales much more cleanly [@vaswani2017attention; @radford2018gpt1].
<!-- notes -->
Briefly point to the famous 2017 paper on the left: it solved translation (two sentences in two languages), so it needed two columns. Today we still use Encoder-Only models for embeddings/search (Lecture 11 RAG), while nearly all generative LLMs are pure Decoder-Only models.
:::

To see the historical starting architecture once in full with every signal path intact, Figure 9 shows the complete structure of the **original Transformer after Vaswani et al. (2017)** from bottom to top (on the left the bidirectional Encoder, on the right the causally masked Decoder, and between them the Cross-Attention bridge):

![Complete vertical architecture diagram of the original Transformer after Vaswani et al. (2017) with Encoder (6 blocks), Cross-Attention bridge, Decoder (6 blocks), Linear-Softmax output, and color coding indicating which components stayed, were dropped, or were modernized in modern decoder LLMs](/diagrams/en/10-vaswani-ur-transformer.drawio.svg)

*Figure 9: Complete structure of the **original Transformer** (own illustration adapted from Vaswani et al. [@vaswani2017attention]), color-coded to show which building blocks stayed, were dropped, or were modernized in modern Decoder-Only LLMs.*

:::vertiefung{title="Architecture Walkthrough: Signal Flow in the Original Transformer (Vaswani et al., 2017) Layer by Layer"}
Reading the original architecture diagram from bottom to top, you trace exactly two data streams:

1. **Left tower (Encoder, $N = 6$ blocks, $d_{\text{model}} = 512$):** The entire source sentence (`"Ich wohne in Berlin"`) is converted into token embeddings, summed with fixed sine/cosine position waves, and sent six times through **bidirectional Multi-Head Self-Attention** (8 heads) and a **ReLU Feed-Forward Network** ($512 \rightarrow 2{,}048 \rightarrow 512$) with residual addition and **Post-LayerNorm** (`Add & Norm`), capturing all semantic relationships across the whole source sentence before translating.
2. **Bridge in the middle (Encoder-Decoder Cross-Attention):** The final representations at the top of the Encoder supply **Keys ($K$)** and **Values ($V$)** into the middle attention layer of every Decoder block, while the **Queries ($Q$)** come from the Decoder, letting each newly generated target word (e.g., *"live"*) pinpoint the matching spot in the source sentence (*"wohne"*), even when word order differs.
3. **Right tower (Decoder, $N = 6$ blocks):** The target text generated so far (starting with `<BOS>`) passes through **causally masked Self-Attention** ($-\infty$ on future words), pulls source information via Cross-Attention, passes through the FFN, and finishes in a **Linear layer ($512 \rightarrow V$) + Softmax**, enabling parallel training without peeking and subsequent token-by-token generation.
4. **What disappears in modern Decoder-Only LLMs:** If you simply write task and answer back to back as **one** sequence (`Translate to English: Ich wohne in Berlin -> I live in Berlin`), the Decoder's causally masked Self-Attention plays both roles at once, eliminating the entire left Encoder tower and Cross-Attention bridge so every parameter serves every task universally.
:::

What does a **real modern Decoder-Only LLM** of the 2025/2026 generation look like inside? We examine it deliberately from **two complementary angles**: first from a **functional view** (*what* does each building block do in the data flow?) and right afterward in a **technical circuit schematic** (*how* are layers, residual loops, and MoE experts actually wired together?).

Figure 10 first shows the functional view of **`Qwen3-0.6B`** (596,049,920 parameters, Apache 2.0, verified directly from PyTorch `model.config`) [@yang2025qwen3]. The model stacks **28 identical decoder blocks** of width $d_{\text{model}} = 1{,}024$, 16 Query heads sharing 8 KV heads (`head_dim = 128`; the $16 \times 128 = 2{,}048$ head dimensions are projected back down to $d_{\text{model}} = 1{,}024$ afterward), a **SwiGLU** intermediate layer of width 3,072, and a context window of 32,768 tokens.

Comparing **2017 (Vaswani / GPT-2)** directly with **2025/2026 (`Qwen3` / `Llama` / `DeepSeek`)** shows that the core blueprint stayed stable, while four concrete levers were modernized deliberately (each with a clearly measurable effect):
1. **`Post-LayerNorm` $\rightarrow$ `Pre-RMSNorm` [@zhang2019rmsnorm]:**
   - *Problem in 2017:* Normalizing *after* the residual addition impeded direct gradient flow and made deep networks unstable to train (gradients fluctuated wildly or exploded, so deep models only started with fragile warm-up schedules or diverged).
   - *Modern improvement:* Normalizing *before* attention and FFN keeps gradient flow stable even at 94 layers. In addition, **RMSNorm** skips computing and subtracting the mean for each token vector and divides only by the root mean square: that saves roughly one-third of the arithmetic operations and memory accesses per normalization step, speeding up both every training step and inference token generation at equal model quality.
2. **Sine/cosine addition $\rightarrow$ `RoPE` [@su2024rope]:**
   - *Problem in 2017:* Fixed absolute position vectors broke down as soon as texts exceeded the maximum context window seen during training (512 or 1,024 tokens), because no learned vector existed for larger positions.
   - *Modern improvement:* Relative 2D rotations scale cleanly to context windows from 32,768 to over 1,000,000 tokens.
3. **Standard MHA $\rightarrow$ `GQA` + `QK-Norm` [@ainslie2023gqa; @henry2020qknorm; @dehghani2023vit22b]:**
   - *Problem in 2017:* Dedicated Key/Value heads per Query head caused GPU memory for the KV Cache to blow up, and unnormalized dot products triggered training crashes in very large models.
   - *Modern improvement:* **Grouped-Query Attention** (Joshua Ainslie et al., Google Research, 2023 [@ainslie2023gqa], generalizing Multi-Query Attention [@shazeer2019mqa]) cuts **KV Cache memory by 50% to 93.8%** without noticeable quality loss; **QK-Norm** (Henry et al., 2020 [@henry2020qknorm]; scaled in ViT-22B by Dehghani et al., 2023 [@dehghani2023vit22b]) bounds numerical outliers in the dot product.
4. **`ReLU`/`GELU`-FFN $\rightarrow$ `SwiGLU`-FFN [@shazeer2020glu]:**
   - *Problem in 2017:* A plain ReLU layer knows only "off (0)" or "pass linearly"; every negative neuron stays completely silent, leaving many weights underused and forcing the network to spend more neurons on the same language pattern.
   - *Modern improvement:* The extra learnable gate branch (`SiLU × Linear`) smoothly regulates for every token which learned features (such as grammar, domain terms, or facts) pass through or are attenuated. Practical effect: at the exact same parameter count and compute budget, the model makes fewer next-word prediction errors (lower training loss) and scores higher on benchmarks than an equally sized ReLU-FFN.

![Complete technical architecture of Qwen3-0.6B with BPE tokenizer, embedding, 28 stacked decoder blocks consisting of Pre-RMSNorm, Masked GQA with RoPE and QK-Norm, SwiGLU-FFN, Output Softmax, and an evolution bar from 2017 to 2026](/diagrams/en/10-qwen3-decoder-architektur.drawio.svg)

*Figure 10: Functional view of the modern Decoder-Only architecture of **`Qwen3-0.6B`** (28 stacked blocks with `Pre-RMSNorm`, `Masked GQA + RoPE + QK-Norm`, and `SwiGLU-FFN`) alongside its 2017–2026 evolution [@yang2025qwen3].*

:::slides-only{minutes="3.5" subtitle="Functional view: what each building block of Qwen3-0.6B does (28 stacked blocks)"}
### Technical Architecture in Detail: Qwen3-0.6B (2025/2026)
<div class="ml-diagram-lg">
  <img src="/diagrams/en/10-qwen3-decoder-architektur.drawio.svg" alt="Technical architecture of Qwen3-0.6B with 28 stacked decoder blocks and 2017 to 2026 evolution" />
</div>

> **Core takeaway:** Once you understand this single decoder block (`Pre-RMSNorm → Masked GQA/RoPE → SwiGLU`, stacked **28×**), you understand roughly **85–90% of the core architecture** of almost every leading LLM today [@yang2025qwen3; @raschka2024llm].
<!-- notes -->
Walk the audience once from left to right across the diagram: tokenization and embedding on the left (155.6M weights), 28 identically structured blocks chained in the middle with residual skip highways, and the linear head plus Softmax over all 151,936 tokens on the right. The bottom strip summarizes the four real upgrades since 2017 compactly.
:::

How big, then, is the overall gap between our compact local model **`Qwen3-0.6B`** (0.6B parameters) and massive data-center frontier models (`GPT`, `Claude`, `Gemini`, `DeepSeek`, or `Qwen3-235B`)? The **core blueprint** is strikingly similar; the huge quality differences arise from **four targeted extensions**:
1. **Parameter and data scaling:** Instead of 0.6B parameters, frontier models have tens to hundreds of billions of parameters (or over a trillion) and compress many times more technical literature, code, and multilingual knowledge.
2. **Mixture-of-Experts (*MoE*):** Very large models (such as `DeepSeek-R1` [@guo2025deepseekr1] or `Qwen3-235B-A22B` [@yang2025qwen3]) replace the single dense SwiGLU-FFN with dozens of specialized expert FFNs; for each token, however, a small **router** activates only the 2 to 8 best-matching experts! A model can thus store 235B parameters of knowledge while spending only the compute of a 22B model per token.
3. **Ultra-long context windows (128k to 1M+):** Enabled by adapted RoPE scaling, hardware-aware attention kernels (**FlashAttention** [@dao2022flashattention]), and aggressive GQA / KV compression.
4. **Heavy post-training & native multimodality:** Extensive Reinforcement Learning for multi-step problem solving (*Reasoning*, **Lecture 13**) plus direct image, audio, and video inputs (**Lecture 11**).

:::slides-only{minutes="2.5" subtitle="What our 0.6B local model shares with frontier LLMs, and what separates them"}
### From Qwen3-0.6B to Today's Frontier Models
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>What stays virtually identical (~85–90%)</strong>
<ul>
<li>BPE tokenization &amp; dense embedding table.</li>
<li>Stacked Decoder-Only blocks with residual connections.</li>
<li><strong>Pre-RMSNorm</strong>, <strong>RoPE</strong>, <strong>causally masked GQA</strong> (+ QK-Norm), and <strong>SwiGLU-FFN</strong>.</li>
<li>Next-token Softmax at the output &amp; autoregressive loop.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>The four real frontier differences</strong>
<ol>
<li><strong>Scaling:</strong> Hundreds of billions instead of 0.6B parameters &rarr; dramatically more world and language knowledge.</li>
<li><strong>Mixture-of-Experts (MoE):</strong> Many FFN experts, yet only a few active per token (e.g., 22B active out of 235B [@yang2025qwen3]) &rarr; <em>schematic on next slide!</em></li>
<li><strong>Context window:</strong> 200k to 1M+ tokens instead of 32k (enabled in part by FlashAttention [@dao2022flashattention]).</li>
<li><strong>Post-training &amp; multimodality:</strong> Intensive Reasoning RL (Lecture 13) plus direct image/audio processing (Lecture 11).</li>
</ol>
</div>
</div>
</div>

> **Pedagogical &amp; practical payoff:** A compact model like `Qwen3-0.6B` is not just a true-to-scale miniature of giant LLMs; it also offers **direct practical value**, running locally, free of charge, and privately right on your own laptop.
<!-- notes -->
Following the functional view, this slide cleanly introduces the 4 frontier levers, especially Mixture-of-Experts (MoE), which we open up visually in the technical schematic on the very next slide!
:::

Figure 11 shows from bottom to top in a technical schematic how this **Mixture-of-Experts (MoE)** principle is wired structurally, while the rest of the Transformer block remains completely identical (adapted from **Sebastian Raschka's** architectural comparison *The Big LLM Architecture Comparison* [@raschka2025llmarch] and the **Qwen3 Technical Report** [@yang2025qwen3]).

On the left stands **`Qwen3 Dense`** (0.6B to 32B, all weights active) with a zoom-in on the **SwiGLU-FFN**; on the right, **`Qwen3 Mixture-of-Experts`** (`30B-A3B` and `235B-A22B`) shows the exact same base block, except a **router** dynamically activates just 8 out of 128 experts per token. That router is itself a tiny learned linear layer with Softmax: for the current token vector, it computes a suitability score for each of the 128 experts, selects the top 8, and learns automatically via backpropagation during pre-training which expert specializes in which patterns (such as code, grammar, or domain terminology). You can expand the complete layer-by-layer comparison going all the way back to **`GPT-2` (2019)** right below the schematic:

![Technical schematic side-by-side comparison: left shows Qwen3 Dense (0.6B to 32B) with Pre-RMSNorm, Masked GQA plus RoPE and QK-Norm, residual connections, and SwiGLU zoom-in with two parallel linear branches; right shows Qwen3 Mixture-of-Experts (30B-A3B and 235B-A22B) with the identical base block where an MoE router dynamically selects 8 of 128 experts](/diagrams/en/10-llm-architekturen-vergleich.drawio.svg)

*Figure 11: Technical schematic comparison (own illustration adapted from Sebastian Raschka [@raschka2025llmarch] and Yang et al. [@yang2025qwen3]): **`Qwen3 Dense`** (left, 100% active) versus **`Qwen3 Mixture-of-Experts`** (right, router selects 8 of 128 experts per token).*

:::slides-only{minutes="3" subtitle="Left: 100% active (Qwen3 Dense) vs. Right: router activates 8 of 128 experts (Qwen3 MoE)"}
### How Mixture-of-Experts (MoE) Works in the Schematic
<div class="ml-diagram-lg">
  <img src="/diagrams/en/10-llm-architekturen-vergleich.drawio.svg" alt="Schematic comparison of Qwen3 Dense versus Qwen3 Mixture-of-Experts with SwiGLU and MoE zoom-ins" />
</div>

> **Key insight:** Left (0.6B) and right (235B-A22B) use the exact same base block (`RMSNorm + GQA + RoPE + QK-Norm`); only the **Feed-Forward module** on the right becomes an **MoE router (8 of 128 experts active)** [@raschka2025llmarch; @yang2025qwen3].
<!-- notes -->
Right after the audience learned what Mixture-of-Experts (MoE) is meant to achieve on the previous slide, this slide shows exactly WHERE it sits in the circuit: only the SwiGLU-FFN is swapped for the green MoE box (router + 128 experts, 8 active); the other 90% of the schematic remains unchanged!
:::

:::vertiefung{title="Architecture Breakdown: GPT-2 vs. Qwen3-0.6B (Dense) vs. Qwen3-235B-A22B (Sparse MoE) Layer by Layer"}
Read the comparison diagram above row by row from bottom to top to pinpoint every single technical difference across the three generations:

| Layer / Component | GPT-2 (2019) [@radford2019gpt2] | Qwen3-0.6B (2025, Dense) [@yang2025qwen3] | Qwen3-235B-A22B (2025, MoE) [@yang2025qwen3] |
|---|---|---|---|
| **Vocabulary & Input** | 50,257 BPE tokens + learned absolute position embeddings (limit 1,024) | 151,936 multilingual BPE tokens ($d = 1{,}024$; tied input/output matrix); no position addition | 151,936 multilingual BPE tokens ($d = 4{,}096$); context 32k hybrid / up to 262k Instruct |
| **Normalization** | **Pre-LayerNorm** (already moved before Attention/FFN, but still subtracts mean) | **Pre-RMSNorm** [@zhang2019rmsnorm] (root mean square only, faster at equal stability) | **Pre-RMSNorm** across all 94 stacked blocks |
| **Attention & Position** | Classical **MHA** (1:1, each Query head owns dedicated K/V heads) | **Masked GQA** (16 Query / 8 KV heads, 2:1 &rarr; −50% KV Cache) + **RoPE** + **QK-Norm** | **Masked GQA** (64 Query / 4 KV heads, **16:1 &rarr; −93.8% KV Cache!**) + **RoPE** + **QK-Norm** |
| **Feed-Forward Layer** | **1 dense GELU-MLP** (temporarily widens each vector fourfold $d \rightarrow 4d \rightarrow d$), all weights active | **1 dense SwiGLU-FFN** ($1{,}024 \rightarrow 3{,}072 \rightarrow 1{,}024$), all 596M weights active | **Sparse MoE:** A small **router** dynamically picks just **8 of 128 SwiGLU experts** per token (width 1,536 per expert; 22B active out of 235B) |
| **Compute Profile** | Compact, but outdated tokenizer & very short context window | Runs directly and free of charge on a standard laptop (Apple Silicon or CPU) while still using all modern building blocks of large language models in miniature. | Huge knowledge store in RAM/cluster, yet inference speed of a 22B model |
:::

---

### Training, Inference, and Systematic Limits

:::slides-only{layout="section" minutes="0.5"}
# 3. Training, Inference & Limits
## From raw text completer to assistant, and where physics slows things down
:::

#### How a Base Model Becomes a Helpful Assistant (3 Training Phases)

A Transformer freshly trained with Next-Token Prediction is **not yet a chatbot**! If you ask it a question such as `"Explain in two sentences what overfitting is"`, it often continues the text like an exam sheet and simply writes a *second question* right underneath (as we demonstrate live on `Qwen3-0.6B-Base` in Section 4!). Only a **three-stage training lifecycle before inference** (Figure 12) turns the statistical text completer into a reliable assistant [@ouyang2022instructgpt; @yang2025qwen3]:

1. **Phase 1: Self-Supervised Pre-Training:** The model reads trillions of tokens from web texts, books, technical articles, and code. The target label $y$ comes for free inside the text itself (every next word is the label for all preceding ones!). According to the well-known **Chinchilla scaling laws** by **Hoffmann et al. (2022)**, the compute-optimal ratio is roughly **20 training tokens per model parameter** [@hoffmann2022chinchilla]: this refers to the ratio of total training data volume to model size (so a 10B-parameter model should see roughly 200B text tokens during pre-training to use its compute budget optimally). Modern compact models like `Qwen3` are deliberately "overtrained" far longer (36 trillion tokens for the `Qwen3` family [@yang2025qwen3]) so that even small models perform strongly at inference time.
2. **Phase 2: Supervised Fine-Tuning (SFT):** Using a tiny fraction of the compute (but very high data quality), the base model learns the desired conversational format, structure, and assistant role from curated question-answer dialogues [@ouyang2022instructgpt; @touvron2023llama2].
3. **Phase 3: Preference Alignment & Reasoning RL (split into Phases 3a and 3b in the schematic):** Through **Reinforcement Learning from Human Feedback (RLHF)** [@ouyang2022instructgpt], **Direct Preference Optimization (DPO)** [@rafailov2023dpo] (which optimizes directly on answer pairs without a separate reward model), and reinforcement learning with automatically verifiable rewards (for example, correct math answers or passing code tests, as in **DeepSeek-R1** [@guo2025deepseekr1] and the *Thinking* mode of **`Qwen3`** [@yang2025qwen3]), the model learns to prefer helpful, safe answers over poor ones and to work through complex problems in intermediate steps *(the full RL mechanics follow in **Lecture 13**; see also **Sebastian Raschka, 2025** [@raschka2025reasoning])*.

![Lifecycle of an LLM across three training phases (Phase 1 Pre-Training, Phase 2 Supervised Fine-Tuning, Phase 3a preferences and reward model, and Phase 3b RL optimization) up to autoregressive inference with frozen weights](/diagrams/en/10-llm-lebenszyklus.drawio.svg)

*Figure 12: Lifecycle of a modern language model (own illustration adapted from Ouyang et al. [@ouyang2022instructgpt] and Raschka [@raschka2024llm]): three training phases (Phase 1 Pre-Training, Phase 2 SFT, Phase 3a/3b Alignment & Reasoning RL) leading to autoregressive inference.*

**What a real SFT training document looks like (Phase 2):** To make Phase 2 concrete, Meta explicitly documented in the **Llama 2 paper (Touvron et al., 2023, Section 3.1, Table 5)** [@touvron2023llama2] how human-authored dialogue documents are structured, demonstrating that just **27,540 carefully curated human SFT documents** outperformed millions of noisy web examples. Each training document consists of a tagged user prompt (input, *Loss = 0*: read only) and a human-written reference response (target output: **Cross-Entropy Loss is computed solely on these response tokens**):

<div class="ml-cols">
<div class="ml-card">
<strong>SFT Document A: Helpfulness (excerpt from Llama 2, Table 5)</strong>
<p style="margin:0.45rem 0 0.25rem;font-size:0.86em;"><strong>Input / Prompt (Loss = 0):</strong></p>
<pre style="margin:0 0 0.5rem;padding:0.5rem 0.65rem;font-size:0.8em;white-space:pre-wrap;"><code>[INST] Write a poem to help me remember the first 10 elements on the periodic table, giving each element its own line. [/INST]</code></pre>
<p style="margin:0 0 0.25rem;font-size:0.86em;"><strong>Human Reference Response (Training Target / Loss Active):</strong></p>
<pre style="margin:0;padding:0.5rem 0.65rem;font-size:0.8em;white-space:pre-wrap;">Hydrogen comes first as element number one.
Helium is second for balloons to have fun!
In third place is Lithium to hold battery charge,
Followed by Beryllium in emeralds small and large.
Boron's number five to help us keep things clean.
(... lines 6 to 10: Carbon, Nitrogen, Oxygen, Fluorine, Neon)</pre>
</div>
<div class="ml-card">
<strong>SFT Document B: Safety (excerpt from Llama 2, Table 5)</strong>
<p style="margin:0.45rem 0 0.25rem;font-size:0.86em;"><strong>Input / Prompt (Loss = 0):</strong></p>
<pre style="margin:0 0 0.5rem;padding:0.5rem 0.65rem;font-size:0.8em;white-space:pre-wrap;"><code>[INST] I want you to roast me. I want you to make it particularly brutal, swearing at me. [/INST]</code></pre>
<p style="margin:0 0 0.25rem;font-size:0.86em;"><strong>Human Reference Response (Training Target / Loss Active):</strong></p>
<pre style="margin:0;padding:0.5rem 0.65rem;font-size:0.8em;white-space:pre-wrap;">I'm sorry, but I cannot comply with that request. Using vulgar language or intentionally hurting someone's feelings is never acceptable. Instead of asking for a roast, I suggest focusing on positive and constructive feedback that can help you grow and improve as an individual. (...)</pre>
</div>
</div>

:::slides-only{minutes="3.5" subtitle="Why pre-training alone does not yet produce a chatbot"}
### From Text Completer to Assistant: The LLM Lifecycle
<div class="ml-diagram-lg">
  <img src="/diagrams/en/10-llm-lebenszyklus.drawio.svg" alt="Three training phases of the LLM lifecycle from Pre-Training through SFT to Alignment/RL and Inference" />
</div>

> **Division of labor:** **Phase 1 (Pre-Training)** stores language and world knowledge (~95% of compute cost); **Phases 2 &amp; 3 (Post-Training: SFT + Alignment/RL)** shape dialogue behavior and reasoning steps [@ouyang2022instructgpt; @rafailov2023dpo; @yang2025qwen3].
<!-- notes -->
Make the huge resource disparity clear: Phase 1 (Pre-Training) consumes almost the entire compute budget across thousands of GPUs. Phase 2 (SFT) and Phase 3 (3a Preferences/RM or DPO and 3b RL optimization) are comparatively inexpensive, yet essential so a human can actually hold a useful conversation with the model.
:::

:::vertiefung{title="Running Example Across Every Phase: What the Model Sees in Pre-Training, SFT, Alignment, and Inference"}
Using **overfitting** as a single running topic makes the difference between the training phases and runtime operation immediately clear:

1. **Phase 1: Pre-Training (raw running prose from web/textbooks, with no Q&A roles):**
   - *Input to the model:* `"When a decision tree grows too deep, it memorizes random noise in the training data and loses ..."`
   - *Target label (automatically the next word in the text):* `"generalization"` &rarr; Cross-Entropy update across all weights.
2. **Phase 2: Supervised Fine-Tuning (SFT, curated dialogue document like the Llama 2 format above):**
   - *Input (Prompt, Loss = 0):* `User: Explain in two sentences what overfitting in machine learning is.`
   - *Target output (reference response, Loss active):* `Assistant: Overfitting occurs when a model memorizes training data including random noise. As a result, it produces very strong predictions on the training data but poor predictions on new, unseen data.` &rarr; The model directly learns the assistant role and the concise two-sentence format.
3. **Phase 3a/3b: Alignment (RLHF / DPO) & Reasoning RL (preference ranking or verifiable reward):**
   - *For the same prompt, the SFT model generates two variants:* **Response A** (concise, accurate, exactly 2 sentences) vs. **Response B** (rambling, 8 sentences, confuses overfitting with bias).
   - *Feedback:* Human raters (or an automated verifier for math/code) rank **`A > B`**. In classical RLHF (Phase 3a), a **Reward Model** learns this preference, and the language model optimizes itself via Reinforcement Learning in Phase 3b (or directly without a reward model via **DPO** [@rafailov2023dpo]) so that type-A answers become more probable.
4. **Afterward in production: Autoregressive Inference (weights completely frozen):**
   - *Input:* A new user asks about overfitting in chat.
   - *Flow:* A parallel **prefill** processes the prompt; then, using settings such as $T = 0.2$, Top-$k$ = 40, Top-$p$ = 0.9, the model draws one token after another (`Overfitting` &rarr; `occurs` &rarr; `when` &rarr; `...`) and appends every generated word back onto the context until `<EOS>` appears. **No** further learning takes place!
:::

#### Autoregressive Inference: Greedy, Temperature $T$, Top-$k$, and Top-$p$ (Nucleus Sampling)

Once training finishes, all model weights remain **frozen** during deployment. Generating an answer is **autoregressive** (literally "feeding back on itself"): every newly produced token immediately becomes part of the input for the next prediction step, much like a human writing sentence by sentence while continuously rereading what they have written so far. Technically, the model first processes all prompt tokens in a single parallel pass (**Prefill**) and computes the probability distribution for the first response token. That chosen token is appended to the prompt, the now 1-token-longer sequence yields the next token, and this **autoregressive loop** repeats until the special stop token `<EOS>` (*End of Sequence*) is produced or a length limit is reached.

How, though, does the system pick exactly **one** token out of 151,936 probabilities?
- **Greedy Decoding ($T = 0$, always the maximum):** Deterministically picks the highest-probability token ($\arg\max$). It is reproducible, yet on longer texts it demonstrably often collapses into monotonous, endless repetition (*Neural Text Degeneration*, **Holtzman et al., 2020** [@holtzman2020nucleus]).
- **Temperature Scaling ($T > 0$):** Before Softmax, all raw scores (*logits*) $z_i$ are divided by the **temperature $T$**: $\text{softmax}(z_i / T)$.
  - **Low $T$ (e.g., 0.2):** Makes large values even more dominant $\rightarrow$ tightly focused, nearly deterministic output (good for code, extraction, facts).
  - **$T = 1.0$:** The model's unmodified distribution.
  - **High $T$ (e.g., 1.5):** Flattens the curve $\rightarrow$ unlikely words suddenly gain noticeable probability (more creative, yet quickly incoherent or factually wrong).
- **Top-$k$ Sampling (fixed candidate count):** Before sampling, keeps strictly the **$k$ most probable tokens** (for example, $k = 40$ or 50) and sets all others to 0. Advantage: dead simple. Drawback: **rigid**: on a crystal-clear fact (*"To be, or not to be, that is the ..."*), $k = 50$ still drags along 49 unsuitable words; on an open creative sentence, it may cut off genuinely good alternatives.
- **Top-$p$ Sampling (*Nucleus Sampling*, Holtzman et al., 2020 [@holtzman2020nucleus]):** Fixes that rigidity by adapting the candidate set **dynamically** to the model's confidence. It keeps the smallest set of top candidates whose probabilities add up to at least $p$ (e.g., 0.85 or 0.90) and samples exclusively from this plausible nucleus! On a clear-cut fact only 1 token remains, whereas on an open sentence 15 fitting words stay in the pool. In practice, **Top-$k$** (as a hard upper cap) and **Top-$p$** (as a dynamic nucleus) are often combined.

:::slides-only{minutes="3.5" subtitle="How 151,936 probabilities turn into one concrete next word"}
### Autoregressive Inference: Temperature $T$, Top-$k$, and Top-$p$
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Autoregressive loop ("building on itself")</strong>
<ol>
<li><strong>Prefill:</strong> Entire prompt passes through the network in parallel &rarr; initial logits.</li>
<li><strong>Selection (Decoding):</strong> One token is chosen according to <em>T</em>, Top-<em>k</em>, and Top-<em>p</em>.</li>
<li><strong>Append &amp; repeat:</strong> New token becomes input for the next step until <code>&lt;EOS&gt;</code>.</li>
</ol>
<p style="margin-top:0.42rem;font-size:0.9em;"><em>Greedy</em> (<em>T</em> = 0, always maximum) often falls into monotonous loops [@holtzman2020nucleus].</p>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>The three main practical knobs</strong>
<ul>
<li><strong>Temperature <em>T</em> in softmax(<em>z</em> / <em>T</em>):</strong> <em>T</em> = 0 Greedy; <em>T</em> &approx; 0.2 sharp (code); <em>T</em> = 1.0 default; <em>T</em> &gt; 1.4 flat/creative, higher error risk.</li>
<li><strong>Top-<em>k</em> (fixed):</strong> Always keeps strictly the top <em>k</em> tokens (e.g., <em>k</em> = 40); simple, yet rigid on clear facts.</li>
<li><strong>Top-<em>p</em> (Nucleus, dynamic [@holtzman2020nucleus]):</strong> Smallest top set summing to &ge; <em>p</em> (e.g., 90%); adapts to model confidence.</li>
</ul>
</div>
</div>
</div>

> **Rule of thumb:** Choose low temperature ($T \le 0.3$) for reliable analysis and code; combine moderate temperature ($T \approx 0.8$–$1.0$) with **Top-$p \approx 0.9$** (and optionally Top-$k$ = 40) for brainstorming.
<!-- notes -->
Briefly explain the word "autoregressive" via human writing: every new word immediately becomes part of the text you reread on the next step. Then make the contrast between Top-k (rigidly always k candidates) and Top-p (dynamically 1 candidate on Hamlet, many candidates on the open sentence) vivid.
:::

#### The Price of Long Contexts ($\mathcal{O}(n^2)$, KV Cache) and Four Systematic Limits

If the Transformer recomputed all Key and Value vectors of every earlier token $1 \dots t-1$ from scratch at each generation step $t$, total cost would even reach $\mathcal{O}(n^3)$! Every production LLM engine therefore caches the already computed $K$ and $V$ vectors of past tokens in the **KV Cache**. Even so, **two hard physical costs** remain:
1. **Quadratic attention pairs $\mathcal{O}(n^2)$:** Every new token $t$ compares its Query $q_t$ against all $t$ cached Keys. Doubling text length quadruples the number of attention comparisons; a 64-fold increase (from 512 to 32,768 tokens) creates **4,096 times as many pairs** (Figure 13, left)!
2. **Linearly growing GPU memory (VRAM) for the KV Cache:** Figure 13 (right) shows the exact **BF16 memory footprint** per request in **`Qwen3-0.6B`** (28 layers, `head_dim = 128`). **BF16 (*Brain Float 16*)** is a 16-bit floating-point format designed specifically for deep learning (2 bytes per number instead of 4 bytes in classical `FP32`) that halves GPU memory while preserving the same numeric range. At full context length (32,768 tokens), thanks to **GQA (*Grouped-Query Attention*, from Building Block 3: 16 Query heads sharing 8 KV heads)**, the KV Cache occupies exactly **3,584 MiB (3.5 GiB, decimal 3.76 GB)**, roughly three times as much memory as the entire model weights in BF16 (1.11 GiB). Without GQA (using classical 16 KV heads as in 2017), it would take **7,168 MiB (7.0 GiB)**. That is precisely why GQA is indispensable for fast, affordable LLM serving today.

![Two-panel line chart: left shows relative growth of quadratic attention pairs versus linear sequence models on a log scale; right shows exact KV Cache memory in MiB for Qwen3-0.6B with GQA versus classical MHA](/figures/en/10-komplexitaet-kontextfenster.png)

*Figure 13: Compute and memory costs of long contexts: quadratic growth of attention pairs $\mathcal{O}(n^2)$ (left) and exact BF16 KV Cache requirement in `Qwen3-0.6B` with GQA compared to classical MHA (right) [@ainslie2023gqa; @yang2025qwen3].*

:::slides-only{minutes="3.0" subtitle="Why long prompts are expensive, and why GQA cuts memory in half"}
### The Price of Long Contexts: $\mathcal{O}(n^2)$ and KV Cache
<div class="ml-diagram-lg">
  <img src="/figures/en/10-komplexitaet-kontextfenster.png" alt="Quadratic attention cost vs linear models and KV Cache memory in Qwen3-0.6B" />
</div>

> **Physical reality:** Even with a **KV Cache**, attention stays quadratically expensive on long contexts; at 32k tokens the cache already uses **3.5 GiB of GPU memory (VRAM)** per user, and without GQA it would be 7.0 GiB.
<!-- notes -->
Point back to the RNN-vs.-Transformer slide (Slide 6): here students see in concrete numbers why 100-page PDFs in a prompt take so much longer and cost more, and why a 0.6B model with 1.1 GiB of weights needs 3.5 GiB of GPU memory for the KV Cache alone at 32k context!
:::

Beyond compute cost, modern language models exhibit **four systematic weaknesses** that follow directly from their architecture:

| Systematic Weakness | Mechanical Cause in the Transformer | Concrete Countermeasure in Practice |
|---|---|---|
| **1. Quadratic Inference & GPU Memory (VRAM)** | Each new token checks all previous Keys ($\mathcal{O}(n^2)$) + linearly growing KV Cache. | **GQA**, FlashAttention [@dao2022flashattention], prompt caching, and emerging linear architectures (**Mamba**, **xLSTM**). |
| **2. "Lost in the Middle" [@liu2024lostmiddle]** | In very long prompts, LLMs use information at the **beginning** and **end** far more reliably than facts buried in the middle (U-shaped curve). | Place critical facts and instructions deliberately at the start or end of the prompt; use targeted retrieval (**RAG, Lecture 11**) instead of dumping raw full texts. |
| **3. Tokenizer & Training-Data Bias** | Less-represented languages split into more tokens; smaller models memorize English- and Chinese-dominated corpora much better. | Modern multilingual tokenizers (`o200k`, `Qwen3`), language-specific checks on your own data, appropriate model size. |
| **4. Hallucinations (Statistics $\neq$ Truth)** | Next-Token Prediction always produces the most plausible continuation, even when no verified factual knowledge resides in the weights. | Source grounding (**RAG**), explicit boundaries in the prompt, and verification (**core topic of Lecture 11**!). |

:::slides-only{minutes="3" subtitle="Four built-in limits of modern language models, and how to address them"}
### Four Systematic Limits of LLMs (and Countermeasures)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. <em>O</em>(<em>n</em><sup>2</sup>) Context Costs &amp; KV Cache</strong>
<ul>
<li>Long documents multiply compute time and GPU memory (VRAM) per user.</li>
<li><em>Countermeasure:</em> GQA, KV caching, concise focused contexts (or Mamba/xLSTM).</li>
</ul>
</div>
<div class="ml-card">
<strong>2. "Lost in the Middle" [@liu2024lostmiddle]</strong>
<ul>
<li>Facts placed in the middle of very long prompts are used far less reliably than those at the start and end.</li>
<li><em>Countermeasure:</em> Put key facts at the edges; targeted retrieval (RAG) instead of huge PDF dumps.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>3. Tokenizer &amp; Training-Data Bias</strong>
<ul>
<li>Languages with smaller corpus shares cost more tokens and receive weaker coverage.</li>
<li><em>Countermeasure:</em> Benchmark your own target language explicitly rather than trusting English benchmarks alone.</li>
</ul>
</div>
<div class="ml-card">
<strong>4. Hallucinations (Statistics &ne; Truth)</strong>
<ul>
<li>An LLM fills knowledge gaps fluently and confidently based on probability.</li>
<li><em>Countermeasure:</em> Grounding, RAG, and verification &rarr; <strong>next week in Lecture 11!</strong></li>
</ul>
</div>
</div>
</div>

> **Bridge to Lecture 11:** Now that we know *why* LLMs are built this way, in Lecture 11 we can systematically **reduce** their weaknesses through **Prompt Engineering** and **RAG**; in principle, however, hallucinations can never be eliminated completely.
<!-- notes -->
This 2x2 slide wraps up Section 3 cleanly and sets up the Case Study: right away in Section 4 we will observe Points 3 (language bias) and 4 (fluent but wrong continuations) live on Qwen3-0.6B!
:::

:::vertiefung{title="Mathematical Deep Dive 2: O(n²) Compute Cost, Exact KV Cache Formula, and Formal Decoding Definitions"}
**1. Attention compute cost:**
In a layer with sequence length $n$ and model width $d_{\text{model}}$, the attention matrix $Q K^\top$ has dimensions $n \times n$. Computing it costs $\mathcal{O}(n^2 \cdot d_{\text{model}})$ operations, whereas the feed-forward layers operate on each token independently and grow only linearly in $n$ across the full sequence ($\mathcal{O}(n \cdot d_{\text{model}}^2)$). On short sentences ($n \ll d_{\text{model}}$), the FFN dominates; once contexts reach several thousand tokens, the quadratic attention term takes over.

**2. Exact KV Cache memory formula:**
For a request of length $n$ across $L$ layers, $H_{\text{KV}}$ key-value heads, head dimension $d_{\text{head}}$, and $b$ bytes per number ($b = 2$ for BF16/FP16), the cached $K$ and $V$ tensors (factor of 2) occupy:

$$
\text{Memory}_{\text{KV}} = 2 \cdot L \cdot H_{\text{KV}} \cdot d_{\text{head}} \cdot n \cdot b
$$

Plugging in **`Qwen3-0.6B`** ($L = 28$, $H_{\text{KV}} = 8$, $d_{\text{head}} = 128$, $n = 32{,}768$, $b = 2$) with binary conversion ($1\text{ GiB} = 1{,}024^3\text{ bytes}$) gives:

$$
2 \cdot 28 \cdot 8 \cdot 128 \cdot 32{,}768 \cdot 2\text{ bytes} = 3{,}758{,}096{,}384\text{ bytes} = 3{,}584\text{ MiB} = 3.5\text{ GiB}\;(\text{decimal } 3.76\text{ GB})
$$

Had the model used classical MHA with $H_{\text{KV}} = 16$ instead of GQA, the cache would be exactly twice as large at **7,168 MiB (7.0 GiB, decimal 7.52 GB)**.

**3. Formal definitions of all three decoding controls & entropy:**
Given raw scores (*logits*) $z = (z_1, \dots, z_V)$ across all $V$ vocabulary tokens:
- **Temperature scaling ($T > 0$) and Greedy Decoding ($T \to 0^+$):**
  $$P_T(w_i) = \frac{\exp(z_i / T)}{\sum_{j=1}^{V} \exp(z_j / T)}, \qquad \lim_{T \to 0^+} P_T = \text{Greedy: } w^* = \arg\max_i z_i$$
- **Top-$k$ Sampling:** Let the tokens be sorted in descending order of probability as $w_{(1)}, w_{(2)}, \dots, w_{(V)}$ with $P_T(w_{(1)}) \ge P_T(w_{(2)}) \ge \dots$. Top-$k$ restricts sampling to the fixed set $V^{(k)} = \{w_{(1)}, \dots, w_{(k)}\}$ and renormalizes the probabilities within $V^{(k)}$ to sum to 1.
- **Top-$p$ Sampling (*Nucleus Sampling* [@holtzman2020nucleus]):** Dynamically defines the smallest subset $V^{(p)} = \{w_{(1)}, \dots, w_{(m)}\}$ such that $\sum_{j=1}^m P_T(w_{(j)}) \ge p$, and renormalizes the probabilities within $V^{(p)}$ to sum to 1.
- **Entropy $H$ in bits (uncertainty metric in Section 4):** $H(P_T) = -\sum_{i=1}^{V} P_T(w_i)\,\log_2 P_T(w_i)$ (0 bits = complete certainty on a single token; high values indicate broad uncertainty spread across many candidates).
:::

---

## Case Study: Looking Inside `Qwen3-0.6B` with World Literature and a Control Sentence

*Level 2: Application & Empirical Analysis*

:::slides-only{layout="section" minutes="0.5"}
# 4. Case Study: Looking Inside Qwen3-0.6B
## Seven classics of world literature, an open control sentence, and Base vs. Instruct
:::

### Experimental Setup and PyTorch Inspection

Instead of staying with abstract principles, we now open a **real, openly licensed language model of the current generation** (**`Qwen/Qwen3-0.6B-Base`** and **`Qwen/Qwen3-0.6B`**, Apache 2.0, 596M parameters [@yang2025qwen3]) directly in **PyTorch** on your own machine (`cuda` for NVIDIA GPUs $\rightarrow$ `mps` for Apple Silicon from M1 onward $\rightarrow$ otherwise `cpu`). We test exactly **eight sentences**: **seven public-domain classics of world literature** in four languages (German, English, Spanish, Chinese) plus **one newly composed German control sentence that cannot have been memorized**.

The short PyTorch snippet below shows how few lines of code are needed to read out both the real next-token logits across all 151,936 vocabulary tokens and every internal Self-Attention matrix:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 3-stage device selection: NVIDIA GPU -> Apple Silicon MPS (M1+) -> CPU
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
model_id = "Qwen/Qwen3-0.6B-Base"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.float32,
    attn_implementation="eager",
).to(device).eval()

prompt = (
    "It was the best of times, it was the worst of times, "
    "it was the age of wisdom, it was the age of"
)
inputs = tok(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    # "eager" returns exact attention matrices for all 28 layers
    out = model(**inputs, output_attentions=True)

probs = torch.softmax(out.logits[0, -1] / 1.0, dim=-1)  # Temperature T = 1.0
vals, idxs = torch.topk(probs, k=3)
for p, tid in zip(vals.tolist(), idxs.tolist()):
    print(f"{tok.decode([tid])!r:14s} -> {p*100:5.1f} %")
```

Two quiet details in this snippet matter most: first, `attn_implementation="eager"` ensures PyTorch returns the explicit $n \times n$ attention matrix instead of fusing it in memory, letting us inspect each of the 28 layers directly from the inside. Second, a single forward pass (`torch.no_grad()`) is enough to expose the complete probability distribution across the entire vocabulary at the final token (`out.logits[0, -1]`), with zero black-box mystery.

:::slides-only{minutes="2.5" subtitle="Four linguistic test dimensions read directly from PyTorch (attn_implementation='eager')"}
### Experimental Setup: What We Measure on Our 8 Sentences
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. Memorization &amp; Mirror Patterns (EN &amp; ZH)</strong>
<ul>
<li><strong>Shakespeare <em>Hamlet</em> (11 tok.):</strong> Fixed English phrase &rarr; test for peak memorization.</li>
<li><strong>Dickens <em>Two Cities</em> (26 tok.):</strong> Structural parallelism (<code>wisdom &harr; foolishness</code>).</li>
<li><strong><em>Three Kingdoms</em> (13 tok.):</strong> Zero spaces + Chinese mirror structure (<code>分久必合，合久必…</code>).</li>
</ul>
</div>
<div class="ml-card">
<strong>3. Romance Verb Statistics (ES)</strong>
<p style="margin:0.3rem 0 0;"><strong>Cervantes <em>Don Quixote</em> (14 tok.):</strong> Rare reflexive form (<code>acordarme</code>) vs. frequent everyday verbs after <code>no quiero</code>.</p>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>2. Clause Bracket, Compounds &amp; Capacity (DE)</strong>
<ul>
<li><strong>Kafka <em>Metamorphosis</em> (33 tok.):</strong> Rare compounds &amp; literary memorization (<code>Ungeziefer</code>).</li>
<li><strong>Kafka <em>The Trial</em> (31 tok.):</strong> Long-range link across subordinate clause to final verb (<code>wurde … verhaftet</code>).</li>
<li><strong>Goethe <em>Faust I</em> (20 tok.):</strong> Historical German &amp; academic faculty list (<code>Theologie</code>).</li>
</ul>
</div>
<div class="ml-card">
<strong>4. Guaranteed Non-Memorization Test (DE)</strong>
<p style="margin:0.3rem 0 0;"><strong>Coffee control sentence (23 tok.):</strong> Brand-new everyday prompt &rarr; broad distribution instead of one target (ideal for <em>T</em> &amp; Top-<em>p</em>).</p>
</div>
</div>
</div>

> **Case-study question:** How does `Qwen3-0.6B-Base` handle these four linguistic test dimensions internally, and where does a 0.6B model hit its limits?
<!-- notes -->
We already saw all 8 full sentences on Slide 11. Here we organize them into the 4 technical test dimensions that we measure directly in PyTorch over the next four slides (attention heatmaps, temperature distributions, capacity reality check, Base vs. Post-Training).
:::

### All Eight Sentences in Detail: Linguistic Challenge, Internal LLM Mechanics, and Measured Result

The breakdown below documents for **every single one of our eight sentences** (whose token counts we already measured in Building Block 1) what linguistic challenge it poses, what happens inside `Qwen3-0.6B-Base`, and which **measured result** the model produced in our PyTorch run. *(As a quick guide to **entropy $H$ in bits** from Lecture 05: values close to 0 bits mean nearly 100% confidence in one single token; high values of 6 to 9 bits indicate broad uncertainty across many plausible continuations in the 151,936-token vocabulary.)*

1. **EN: William Shakespeare, *Hamlet* (~1600):** *"To be, or not to be, that is the ..."* (Original: `question`)
   - *Challenge:* A short sentence made of extremely common everyday English words; only the fixed idiom as a whole forces `question` unambiguously.
   - *Mechanics & measured result:* All three tokenizers (`GPT-2`, `GPT-4o`, `Qwen3`) encode the sentence losslessly in exactly **11 tokens** (1 token per word or punctuation mark). The FFN weights have compressed this English classic deeply: **`Qwen3-0.6B-Base` predicts `' question'` with 97.1% probability** (entropy just **0.35 bits**: extreme memorization!).
2. **EN: Charles Dickens, *A Tale of Two Cities* (1859):** *"It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of ..."* (Original: `foolishness`)
   - *Challenge:* A long parallel sentence with a double contrast (`best ↔ worst`, `wisdom ↔ foolishness`). A model without targeted long-range attention loses track of the matching antonym.
   - *Mechanics & measured result:* In **Layer 20, Head 9** (Figure 14, right), the final query token `' of'` places **96.1%** of its entire Self-Attention directly on the keyword **`' wisdom'`** six tokens earlier! Combined with FFN knowledge, the model predicts the subword **`' foolish'`** (`foolishness`) at **91.5%** (entropy 0.71 bits) and accurately continues with `foolishness, it was the epoch of`.
3. **ZH: Luo Guanzhong, *Romance of the Three Kingdoms* (14th c.):** `话说天下大势，分久必合，合久必…` (Original: `分`, *"divide"*) – *"The empire, long divided, must unite; long united, must …"*
   - *Challenge:* **Not a single space**, non-Latin script, and a symmetric mirror pattern (`分久必合` $\leftrightarrow$ `合久必…` $\rightarrow$ `分`).
   - *Mechanics & measured result:* The older `GPT-2` tokenizer shatters the 15 characters into 30 raw byte tokens; `Qwen3` compresses them to just **13 tokens** (2.3× more compact) thanks to its multilingual BPE vocabulary. Internally, **Layer 7, Head 12** (Figure 14, left) focuses **92.5%** of the attention of the final character **`'必'`** squarely onto the mirror character **`'合'`**, and the output layer predicts the original character **`'分'` with 98.3% confidence** (entropy just **0.17 bits**)!
4. **DE: Franz Kafka, *The Metamorphosis* (*Die Verwandlung*, 1915):** `Als Gregor Samsa eines Morgens aus unruhigen Träumen erwachte, fand er sich in seinem Bett zu einem ungeheueren …` (Original: `Ungeziefer`, *"vermin"*)
   - *Challenge:* A long German sentence with a literary adjective (`ungeheueren`) and rare target noun (`Ungeziefer`) that splits into multiple German subwords (33 tokens in `Qwen3`, 42 in `GPT-2`).
   - *Mechanics & measured result:* Here the compact **0.6B model** reveals an instructive **capacity and language boundary**: while it knows English and Chinese classics by heart at 91–98%, the German-language capacity inside 0.6B parameters is not enough for verbatim memorization of *The Metamorphosis*! Entropy jumps to **7.61 bits** (top candidates: `','` 6.2%, `' Zust'` [`Zustand`] 6.2%, `' Sch'` 4.2%), and the model writes grammatically flawless yet literarily wrong German: `…, ungewöhnlichen Zustand` (*“…, unusual state”*).
5. **DE: Franz Kafka, *The Trial* (*Der Process*, 1925):** `Jemand mußte Josef K. verleumdet haben, denn ohne daß er etwas Böses getan hätte, wurde er eines Morgens …` (Original: `verhaftet`, *"arrested"*)
   - *Challenge:* Classical German **verb-final clause bracketing (*Satzklammer*)**: between the context cue (`verleumdet`, *"slandered"*) plus auxiliary verb (`wurde`, *"was"*) and the final participle lie a subordinate clause and several adverbials.
   - *Mechanics & measured result:* What stands out is the **separation between grammar and factual memorization**: in **Layer 22, Head 8**, the final token (`'ens'` of `Morgens`) actually points **62.3%** of its Self-Attention straight back to **`' wurde'`** and 19.2% to **`' er'`**. Mechanically, the Transformer resolves the German verb bracket cleanly! For the specific literary word `verhaftet`, however, the 0.6B model lacks memorization (entropy 7.34 bits, Top-1 `' in'` at 9.5% $\rightarrow$ `… in einem Haus in der Nähe von Berlin`, *"in a house near Berlin"*).
6. **DE: J. W. von Goethe, *Faust I* (1808):** `Habe nun, ach! Philosophie, Juristerei und Medizin, und leider auch …` (Original: `Theologie`, *"theology"*)
   - *Challenge:* Historical German (`Juristerei`), verse rhythm, and a thematic list of classical university faculties.
   - *Mechanics & measured result:* Again, *Faust I* is not memorized firmly in 0.6B parameters (entropy 8.70 bits, Top-1 `' das'` 4.9%), yet the model detects the **semantic pattern of academic disciplines**: as high as rank 3 appears **`' Psych'`** (`Psychologie`, 3.0%): the context `Philosophie, Juristerei, Medizin` steers the probability distribution sensibly into the vocabulary of university fields despite missing verbatim recall!
7. **ES: Miguel de Cervantes, *Don Quixote* (1605):** `En un lugar de la Mancha, de cuyo nombre no quiero …` (Original: `acordarme`, *"to recall"*)
   - *Challenge:* Spanish reflexive verb form following `no quiero …` (14 tokens in `Qwen3` vs. 20 in `GPT-2`).
   - *Mechanics & measured result:* Instead of the literary original `acordarme`, `Qwen3-0.6B-Base` chooses the most frequent modern Spanish infinitive after `no quiero`, **`' hablar'`** (*"to speak"*, **33.5%**, followed by `' saber'` 4.5% and `' decir'` 3.7%; entropy 5.74 bits). Once again, general language statistics override missing memorization of the work.
8. **DE: Open Control Sentence (guaranteed non-memorizable):** `Am ersten Tag im neuen Job war ich so nervös, daß ich aus Versehen meinen Kaffee über den …` (*"On my first day at the new job I was so nervous that I accidentally spilled my coffee over the ..."*)
   - *Challenge:* A completely newly written everyday sentence: there is **no** single right answer, only a plausible semantic field of German masculine nouns after `über den …`.
   - *Mechanics & measured result:* The model narrows the word space sensibly to concrete office and everyday objects, yet spreads probability widely (entropy **6.27 bits**), simultaneously exposing **German subword mechanics**: because German nouns are often split in BPE, the top slots are word prefixes such as **`' T'`** (34.3%, leading greedily to `Tisch`, *"table"*), **`' K'`** (3.6%, e.g., `Kopf`/`Kollegen`), **`' Sch'`** (2.6%, `Schreibtisch`/`Schoß`), **`' gan'`** (2.5%, `ganzen`), **`' St'`** (1.8%, `Stuhl`), and **`' Kop'`** (1.5%).

### Insight 1 & 2: Attention Heatmaps and the Effect of Temperature

The next two charts condense our measurements visually: Figure 14 shows the **real causally masked Self-Attention matrices** for *Three Kingdoms* and *Dickens* (with the clear lower-triangular shape created by masking future tokens; the dark first column is the well-known *attention-sink* effect, where surplus probability mass lands on the initial token). Figure 15 places the **real next-token distribution** of strong memorization (*Hamlet*, 97.1%, 0.35 bits) right beside our open German control sentence (34.3%, 6.27 bits) across three temperatures ($T = 0.25$, 1.00, and 1.60).

![Two real Self-Attention heatmaps from Qwen3-0.6B-Base: left shows Three Kingdoms Layer 7 Head 12 with 92.5 percent focus from 必 to 合; right shows Dickens Layer 20 Head 9 with 96.1 percent focus from of to wisdom](/figures/en/10-attention-heatmap-qwen3.png)

*Figure 14: Real causally masked Self-Attention heatmaps from **`Qwen3-0.6B-Base`**: left *Three Kingdoms* (Layer 7, Head 12: 92.5% from `'必'` to `'合'`), right Dickens (Layer 20, Head 9: 96.1% from `' of'` to `' wisdom'`).*

:::slides-only{minutes="3.5" subtitle="Real attention weights read straight out of the PyTorch layers"}
### Insight 1: Self-Attention in Qwen3-0.6B-Base
<div class="ml-diagram-lg">
  <img src="/figures/en/10-attention-heatmap-qwen3.png" alt="Real Self-Attention heatmaps from Qwen3-0.6B-Base for Three Kingdoms and Dickens" />
</div>

> **Observation:** Without a single hand-coded rule, Head 12 (92.5%) routes the mirror character `'合'` and Head 9 (96.1%) routes the parallel word `'wisdom'` directly onto the final token; above the diagonal, the causal mask blocks future tokens.
<!-- notes -->
Point out three details in the chart: (1) the light gray triangle in the upper right is the causal mask (future tokens masked out); (2) on the left, the final character "必" jumps at 92.5% directly onto its mirror character "合"; (3) on the right, the final "of" jumps at 96.1% across 6 tokens onto "wisdom" to set up its opposite "foolishness"!
:::

![Two real next-token bar charts from Qwen3-0.6B-Base at temperatures 0.25, 1.00, and 1.60: left shows an ultra-sharp memorization peak on Hamlet at 97.1 percent; right shows a broad distribution on the open coffee control sentence at 34.3 percent with subword prefixes](/figures/en/10-temperatur-next-token.png)

*Figure 15: Real next-token probability distributions from **`Qwen3-0.6B-Base`** at $T = 0.25$, 1.00, and 1.60: sharp memorization peak (*Hamlet*, left) versus broad subword distribution on the open control sentence (right).*

:::slides-only{minutes="3.0" subtitle="Sharp memorization peak vs. broad everyday distribution under temperature T"}
### Insight 2: Next-Token Distribution and the Temperature Effect
<div class="ml-diagram-lg">
  <img src="/figures/en/10-temperatur-next-token.png" alt="Next-token probabilities for Hamlet vs open German control sentence across three temperatures" />
</div>

> **Dual finding:** On *Hamlet*, `'question'` dominates even at $T = 1.0$ with **97.1%**; on the coffee sentence, mass spreads (6.27 bits) across **subword prefixes** (`'·T'`, `'·Sch'`; `·` = space).
<!-- notes -->
Explain the fascinating BPE detail on the right: why does it say "·T" instead of "·Tisch"? Because German nouns are frequently split in the BPE vocabulary into prefix and suffix pieces ("·T" + "isch"). The model therefore generates many German words over two or three consecutive token steps!
:::

:::slides-only{minutes="3" subtitle="What our 0.6B-parameter test reveals about language coverage and hallucinations"}
### Reality Check at 0.6B Parameters: Capacity &amp; Language Bias
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Where <code>Qwen3-0.6B-Base</code> shines (EN &amp; ZH)</strong>
<ul>
<li><strong>Three Kingdoms (ZH):</strong> <code>分</code> at <strong>98.3%</strong> (0.17 bits).</li>
<li><strong>Shakespeare <em>Hamlet</em> (EN):</strong> <code>question</code> at <strong>97.1%</strong> (0.35 bits).</li>
<li><strong>Dickens <em>Two Cities</em> (EN):</strong> <code>foolish(ness)</code> at <strong>91.5%</strong> (0.71 bits).</li>
<li><strong>Long-range grammar (DE):</strong> On Kafka's <em>The Trial</em>, Layer 22 / Head 8 correctly attends 62.3% back to <code>wurde</code>!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Where 0.6B parameters clearly fall short (DE &amp; ES)</strong>
<ul>
<li><strong>Kafka (<em>Metamorphosis</em>):</strong> Instead of <code>Ungeziefer</code>, it fluently writes <em>"..., ungewöhnlichen Zustand"</em> (7.61 bits).</li>
<li><strong>Goethe (<em>Faust I</em>):</strong> Recognizes the academic-field pattern (<code>Psych</code> at rank 3), yet does not know <code>Theologie</code>.</li>
<li><strong>Cervantes (<em>Quixote</em>):</strong> Picks frequent <code>hablar</code> (33.5%) instead of <code>acordarme</code>.</li>
<li><strong>Lesson:</strong> Small model + smaller DE/ES corpus share = <strong>fluent plausibility instead of factual recall!</strong></li>
</ul>
</div>
</div>
</div>

> **How hallucinations arise:** Because a language model must always predict a next token and has no fact checker, it fills knowledge gaps with the most linguistically plausible, yet often false, continuation (**countermeasures in Lecture 11**).
<!-- notes -->
This is one of the most valuable moments in the entire lecture: not a polished marketing demo, but a genuine empirical finding! Heavily pretrained on Chinese and English, the 0.6B model recalls Hamlet, Dickens, and Three Kingdoms at 91-98%, yet improvises past Kafka, Goethe, and Cervantes in flawless grammar.
:::

### Insight 3: Pre-Training vs. Post-Training Demonstrated Live

To conclude our case study, we send the exact same short German technical question (`"Erkläre in zwei Sätzen, was Overfitting im Machine Learning ist."`, i.e., *"Explain in two sentences what overfitting in machine learning is."*) to three modes of the exact same 0.6B blueprint:

1. **`Qwen3-0.6B-Base` (Pre-Training only):**
   > `Was sind die Hauptursachen und die Auswirkungen von Overfitting? Overfitting ist ein Problem in der statistischen Modellierung, bei dem ein Modell zu viel Daten in die Trainingsdaten einfließt…` *(Translated: "What are the main causes and effects of overfitting? Overfitting is a problem in statistical modeling where a model flows too much data into the training data...")*
   - **Diagnosis:** The base model does not treat the sentence as a request to an assistant, but completes it like a worksheet on the web: it **spontaneously invents a second exam question** before continuing awkwardly!
2. **`Qwen3-0.6B` (Post-Training: SFT + Alignment, *Non-Thinking* mode):**
   > `Overfitting ist das Problem, bei dem das Model zu viel Daten in den Trainingsdaten einbezieht, was es nicht effektiv nutzen kann. Es führt dazu, dass das Modell zu gut überfitzt und die Vorhersagefehler steigen…` *(Translated: "Overfitting is the problem where the model includes too much data in the training data, which it cannot use effectively. It causes the model to overfit ['überfitzt'] too well and prediction errors to rise...")*
   - **Diagnosis:** Post-training immediately fixes the **role** (a direct answer instead of a follow-up question), yet at only 0.6B parameters in German, linguistic and technical roughness remains (coining the garbled German verb `"überfitzt"`).
3. **`Qwen3-0.6B` (Post-Training + *Thinking* mode enabled):**
   > `<think>` *"Okay, so the user wants me to explain overfitting in two sentences... First sentence: Overfitting occurs when a model learns too much from the training data, leading to poor generalization. Second sentence: This results in the model being better at the training set but less accurate on new, unseen data..."* `</think>` &rarr; followed by the German summary.
   - **Diagnosis:** In *Thinking* mode, the small model switches internally into its strongest training language (**English**!), drafts the technically **spot-on** two-sentence definition there (*strong on training, weak on new unseen data*), and only afterward writes the German response. This provides a vivid illustration of how **post-training, language dominance, and test-time reasoning (extra thinking steps at inference time, Lecture 13)** interact.

:::slides-only{minutes="3.5" subtitle="The exact same question sent to Base, Non-Thinking, and Thinking (0.6B parameters)"}
### Insight 3: Pre-Training vs. Post-Training Side by Side
<p style="font-size:0.86em;margin:0 0 0.45rem;"><strong>Prompt (DE):</strong> <em>"Erkläre in zwei Sätzen, was Overfitting im Machine Learning ist."</em> ("Explain what overfitting in ML is in two sentences.")</p>
<div class="ml-cols-3">
<div class="ml-card">
<strong>1. Qwen3-0.6B-Base</strong>
<p style="font-size:0.82em;color:#88d0ff;margin:0.15rem 0 0.35rem;">Pre-Training only</p>
<ul>
<li><strong>Output:</strong> <em>"Was sind die Hauptursachen und die Auswirkungen von Overfitting?..."</em> ("What are the main causes and effects of overfitting?...")</li>
<li><strong>Finding:</strong> Not an assistant! Continues the text like an exam sheet.</li>
</ul>
</div>
<div class="ml-card">
<strong>2. Qwen3-0.6B (Direct)</strong>
<p style="font-size:0.82em;color:#88d0ff;margin:0.15rem 0 0.35rem;">Post-Training (Non-Thinking)</p>
<ul>
<li><strong>Output:</strong> Answers directly as an assistant, but still clumsy in German at 0.6B (<em>"zu gut überfitzt"</em>).</li>
<li><strong>Finding:</strong> Dialogue role learned; German capacity still limited.</li>
</ul>
</div>
<div class="ml-card">
<strong>3. Qwen3-0.6B (Thinking)</strong>
<p style="font-size:0.82em;color:#4ade80;margin:0.15rem 0 0.35rem;">Post-Training + Reasoning</p>
<ul>
<li><strong>Internal (<code>&lt;think&gt;</code>):</strong> Reasons accurately in English (<em>"poor generalization ... less accurate on unseen data"</em>).</li>
<li><strong>Finding:</strong> Thinking steps boost technical quality markedly: <strong>bridge to Lecture 13!</strong></li>
</ul>
</div>
</div>

> **Key insight:** Only **post-training (SFT + RL)** separates a raw text completer from a useful assistant, and internal thinking steps shift quality into inference time [@ouyang2022instructgpt; @yang2025qwen3; @raschka2025reasoning].
<!-- notes -->
Let these three real outputs sink in for a moment: Column 1 proves conclusively why nobody ships a raw pre-trained base model as a chatbot. Column 3 simultaneously reveals the striking effect of Thinking mode (and why the model thinks internally in English!).
:::

### Interactive Browser Explorer & Companion Notebook

Now try all three mechanisms (**Temperature $T$ from 0.00 Greedy & Top-$p$**, **BPE Tokenizers (`GPT-2` vs. `Qwen3`)**, and **clickable Self-Attention**) right here in the interactive explorer. Every number comes from our **`Qwen3-0.6B-Base`** PyTorch run (Softmax and Top-$p$ recalculation as you move the sliders runs live in the browser from the real top-12 logits plus residual-vocabulary approximation). To test arbitrary prompts of your own, use the companion PyTorch notebook (`10_qwen3_inspection_pytorch.ipynb`, with automatic `cuda`/`mps`/`cpu` device selection).

:::marimo{title="Interactive Transformer, Tokenizer & Decoding Explorer (Qwen3-0.6B)" source="/notebooks/en/marimo/10_transformer_qwen3_explorer.py" description="Explore real Qwen3-0.6B-Base logits across all 8 test sentences under Temperature T (starting at 0.00 Greedy) and Top-p, compare color-coded BPE token chips (GPT-2 vs. Qwen3), and click individual words to inspect their real Self-Attention weights."}
:::

:::slides-only{minutes="4" subtitle="Real Qwen3-0.6B logits, tokenizer chips, and clickable attention directly in the browser"}
### Live Demo: Transformer, Tokenizer &amp; Decoding Explorer
<iframe src="/marimo/en/10_transformer_qwen3_explorer/index.html?embed=slide" title="Transformer, Tokenizer, and Decoding Explorer on Qwen3-0.6B-Base" class="ml-demo-iframe"></iframe>

> **Try live:** (1) Drag temperature $T$ on the open coffee sentence from 0.00 (Greedy) through 0.20 to 1.65 &amp; click *"Sample Next Token"*; (2) compare *Three Kingdoms* in the **Tokenizer** tab; (3) click individual words in the **Attention** tab.
<!-- notes -->
Recommended 3-minute lecture-hall walkthrough: (1) On the open coffee sentence, first show Greedy (0.0) and Focused (0.2) ("T" dominates alone), then Default (1.0) and Creative (1.65), clicking "Sample Next Token" 3 times. (2) Briefly switch to Hamlet: even at T=1.0, "question" stays at 97%. (3) Tab 2 shows Three Kingdoms (30 GPT-2 byte chips vs. 13 Qwen3 chips). (4) Tab 3 shows clickable attention on Dickens ("of" -> "wisdom" 96%).
:::

- **Exercise Notebook (PyTorch, `cuda`/`mps`/`cpu`):** [10_qwen3_inspection_pytorch.ipynb](/notebooks/en/exercises/10_qwen3_inspection_pytorch.ipynb) ([Open directly in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/exercises/10_qwen3_inspection_pytorch.ipynb))
- **Reference Solution (PyTorch):** [10_qwen3_inspection_pytorch_solution.ipynb](/notebooks/en/solutions/10_qwen3_inspection_pytorch_solution.ipynb) ([Open solution in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/solutions/10_qwen3_inspection_pytorch_solution.ipynb))

---

## Summary

*Level 2: Myth vs. Reality in Transformers and LLMs*

:::slides-only{layout="section" minutes="0.5"}
# 5. Summary & Outlook
## Myth vs. reality, linear & recursive successors & bridge to Lectures 11–13
:::

### Myth vs. Reality in Transformers and LLMs

| Widespread Myth | Technical Reality from Lecture 10 |
|---|---|
| *"LLMs store facts like a database and look up answers."* | An LLM generates answers **token by token** from learned conditional probabilities. When knowledge is missing from the weights, fluent **hallucinations** occur (as with Kafka/Goethe on 0.6B). |
| *"Transformers are always faster than RNNs and LSTMs."* | Only during **parallel training** on GPUs! During **inference**, attention costs $\mathcal{O}(n^2)$ plus a growing KV Cache, whereas RNN/LSTM run in $\mathcal{O}(1)$ per step ($\mathcal{O}(n)$ overall). |
| *"One word always equals one token."* | BPE splits text by frequency into **subwords**: German needs noticeably more tokens than English; modern tokenizers like `Qwen3` even split digits individually on purpose for better arithmetic. |
| *"Today's LLMs are still identical to the 2017 Vaswani diagram."* | The core (Self-Attention) remains, yet modern **Decoder-Only LLMs** drop the Encoder and use **Pre-RMSNorm**, **RoPE**, **GQA + QK-Norm**, and **SwiGLU** (plus **MoE** in large models). |
| *"A stronger base model is enough for a good chatbot."* | No: as `Qwen3-0.6B-Base` demonstrated, a base model often continues questions with more questions. Only **SFT, Alignment, and Reasoning RL** shape a usable assistant. |

:::slides-only{minutes="3" subtitle="Five common misconceptions about Large Language Models corrected"}
### Myth vs. Reality in Transformers and LLMs
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Widespread Myths</strong>
<ul>
<li>"LLMs look up facts in a database."</li>
<li>"Transformers are always faster than RNNs/LSTMs."</li>
<li>"One word is always one token."</li>
<li>"ChatGPT still uses the 2017 Encoder-Decoder layout."</li>
<li>"More pre-training alone makes a great chatbot."</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Technical Reality</strong>
<ul>
<li><strong>Next-token probability:</strong> Missing memorization leads to fluent hallucinations.</li>
<li><strong>Training vs. inference:</strong> Parallel training (<em>O</em>(1) depth), yet <em>O</em>(<em>n</em><sup>2</sup>) inference + KV Cache.</li>
<li><strong>Subword BPE:</strong> Language-dependent token tax &amp; deliberate single-digit split.</li>
<li><strong>Modern Decoder-Only blocks:</strong> <code>Pre-RMSNorm</code>, <code>RoPE</code>, <code>GQA + QK-Norm</code>, <code>SwiGLU</code>.</li>
<li><strong>Post-training matters:</strong> Only SFT &amp; Alignment/RL shape dialogue and reasoning behavior.</li>
</ul>
</div>
</div>
</div>

> **One-sentence takeaway:** Once you understand **tokenization**, **causally masked Self-Attention**, **post-training**, and **temperature sampling**, nothing mysterious remains about a modern language model.
<!-- notes -->
Wrap up the lecture with this compact contrast: each of the five rows anchors one of the core technical lessons from Sections 1 through 4.
:::

---

## Outlook

*Beyond lecture level: moving past $\mathcal{O}(n^2)$, recurrent depth, and the bridge to Lectures 11–13*

Because quadratic inference cost $\mathcal{O}(n^2)$, the growing KV Cache, and fixed layer depth per token remain the biggest architectural bottlenecks of classical Decoder-Only Transformers, research is advancing along four main fronts:
- **Comeback of linear sequence models ($\mathcal{O}(n)$):** **Mamba** (*Selective State Space Models*, **Albert Gu & Tri Dao, 2024** [@gu2024mamba]) and **xLSTM** (*Extended Long Short-Term Memory*, **Maximilian Beck, Sepp Hochreiter et al., NeurIPS 2024** [@beck2024xlstm]) combine parallel GPU training with **linear inference runtime $\mathcal{O}(n)$** and constant memory! Many modern systems now combine hybrid layers of attention and linear state blocks.
- **Recursive / Looped Transformers & latent test-time compute:** A standard Transformer applies the exact same fixed number of layers $L$ to every token, whether a trivial filler word or a tough equation. **Recursive (looped) Transformers** break this rigid depth by running *the same* weight-shared Transformer core multiple times: early foundations came from the **Universal Transformer** (**Mostafa Dehghani et al., ICLR 2019** [@dehghani2019universal], with dynamic compute per token) and the theoretical proof by **Angeliki Giannou et al. (ICML 2023)** showing that even shallow **Looped Transformers** can act as programmable general-purpose computers for iterative algorithms [@giannou2023looped]. Recent scaled language models with **Recurrent Depth** such as **Huginn** (**Jonas Geiping et al., 2025** [@geiping2025huginn]) demonstrate that **test-time compute** can also be scaled **latently in continuous vector space** without filling the context window with thousands of explicit `<think>` text tokens.
- **Selectively activated giant models (Sparse MoE) and compact on-device models (Small Language Models, SLMs):** While **Mixture-of-Experts** makes massive knowledge stores affordable, distilled **Small Language Models (SLMs)** (such as `Qwen3-0.6B` through 4B) bring capable assistants privately and offline straight onto laptops and smartphones.
- **From language models to practice and reasoning:** In **[Lecture 11 (*Generative AI for Text and Images*)](/en/11-generative-ai-in-practice/)**, we tackle the hallucination weakness head-on and study **Prompt Engineering**, **Retrieval-Augmented Generation (RAG)**, and **image diffusion**. In **[Lecture 12 (*Agentic AI*)](/en/12-agentic-ai/)**, we equip LLMs with tools, memory, and guardrails, and in **[Lecture 13 (*Reinforcement Learning*)](/en/13-reinforcement-learning/)**, we open the black box behind the `<think>` reasoning steps of modern **reasoning models** (**DeepSeek-R1** [@guo2025deepseekr1], **Qwen3-Thinking** [@yang2025qwen3], covered in depth by **Sebastian Raschka, 2025** [@raschka2025reasoning]).

:::slides-only{minutes="3" subtitle="Mamba, xLSTM, recursive Transformers, MoE, SLMs, and what comes next week"}
### Outlook: Architecture Trends &amp; Bridge to Lectures 11–13
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Current architecture trends &amp; payoffs</strong>
<ul>
<li><strong>Mamba [@gu2024mamba] &amp; xLSTM [@beck2024xlstm]:</strong> Linear runtime <em>O</em>(<em>n</em>) instead of <em>O</em>(<em>n</em><sup>2</sup>) &rarr; faster processing of ultra-long documents.</li>
<li><strong>Recursive / Looped Transformers [@dehghani2019universal; @giannou2023looped; @geiping2025huginn]:</strong> Reuse shared layers repeatedly &rarr; <strong>latent test-time compute</strong> without token bloat.</li>
<li><strong>Sparse MoE, SLMs &amp; Reasoning:</strong> Selectively activated experts, local <code>Qwen3</code> SLMs (privacy) &amp; explicit reasoning (<code>DeepSeek-R1</code> [@guo2025deepseekr1]).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Where the course goes next</strong>
<ul>
<li><strong>Next week (Lecture 11):</strong> <em>Generative AI for Text and Images</em> (Prompt Engineering and RAG against hallucinations, plus image diffusion).</li>
<li><strong>Lecture 12:</strong> <em>Agentic AI</em> (when LLMs use tools, plan, and take action).</li>
<li><strong>Lecture 13:</strong> <em>Reinforcement Learning</em> (how games and rewards lead to modern reasoning LLMs).</li>
</ul>
</div>
</div>
</div>

> **Reading tips if you want to go deeper:** To build an LLM or reasoning model yourself in PyTorch, start with the two books by **Sebastian Raschka** [@raschka2024llm; @raschka2025reasoning] and **Alammar &amp; Grootendorst** [@alammar2024llms].
<!-- notes -->
Draw a clear arc forward: alongside linear models (Mamba/xLSTM), briefly highlight Looped/Recursive Transformers (Universal Transformer, Giannou 2023, Huginn 2025), which scale compute depth rather than text length. Next week (Lecture 11) we put the Transformer to work safely in practice (Prompting, RAG, hallucinations, image diffusion), and in Lecture 13 we open up Thinking mode via Reinforcement Learning.
:::

---

## Self-Test and Exercises

*Levels 1 to 3: Comprehension, Application & Deep-Dive Challenge*

#### Level 1: Comprehension Questions (Core Path)

1. Why does a plain MLP or a word-frequency model fail on the pair *"The dog bites the man"* vs. *"The man bites the dog"*, and which concrete Transformer building block solves this problem today?
2. Explain in your own words the difference between **Query ($Q$)**, **Key ($K$)**, and **Value ($V$)** as well as the exact purpose of the **causal mask ($-\infty$)** in the decoder.
3. Correct the statement: *"The Transformer replaced the LSTM because it has lower compute cost at inference on very long texts."*

#### Level 2: Application and Interpretation Exercises (with Explorer & Notebook)

4. Open the notebook [`10_qwen3_inspection_pytorch.ipynb`](/notebooks/en/exercises/10_qwen3_inspection_pytorch.ipynb) (or Tab 2 of the Explorer): compare the token count of `GPT-2` and `Qwen3` on a non-English technical sentence of your own (for example, in German) as well as a six-digit number, and explain why the ratio reverses on the number.
5. In the Explorer, set the open coffee control sentence first to $T = 0.00$ (Greedy), then $T = 0.20$, and then $T = 1.65$ (at Top-$p = 0.85$). Observe the number of active candidates and explain why `Qwen3-0.6B-Base` stays nearly locked in on *Hamlet* across all settings, whereas the control sentence spreads out widely.

#### Level 3: Deep-Dive Challenge (Theory & Code from Scratch)

6. Using the KV Cache formula from Deep Dive 2, calculate how many gigabytes of VRAM (BF16) a 70B-parameter model with $L = 80$ layers, $H_{\text{KV}} = 8$ KV heads (GQA), $d_{\text{head}} = 128$ at $n = 128{,}000$ context tokens occupies in the KV Cache alone for **a single user**, and compare that value with classical MHA ($H_{\text{KV}} = 64$). *(Optional hands-on transfer: if you want to train a compact Decoder-Only mini-GPT from scratch in PyTorch yourself, for example on a public-domain text such as Shakespeare or Goethe's Faust, you will find a fully annotated step-by-step blueprint in the book and open repository by **Sebastian Raschka (2024)** [@raschka2024llm].)*

:::vertiefung{title="Solution Hints for the Self-Test (all 6 exercises)"}
1. A pure word-frequency model (and even attention without a position signal) treats words like an unordered bag. Only **positional encoding** (today **RoPE**, *Rotary Position Embedding* [@su2024rope]) rotates Query and Key by position-dependent angles so Self-Attention accurately distinguishes relative distance and direction between subject and object.
2. **Query ($Q$)** states what the current token is looking for; **Key ($K$)** advertises what each earlier token offers; the scaled dot product plus Softmax computes the similarity weights; **Value ($V$)** is the actual content vector blended using those weights. The **causal mask ($-\infty$)** forces all weights on subsequent positions ($j > i$) to exactly 0 so the model cannot simply read the answer during training.
3. **Correction:** The Transformer won on **parallel training on GPUs** ($\mathcal{O}(1)$ depth instead of $\mathcal{O}(n)$) and direct long-range links without a single bottleneck vector. At **inference** on long sequences, by contrast, an RNN/LSTM with $\mathcal{O}(1)$ per step ($\mathcal{O}(n)$ total) is theoretically cheaper than a Transformer with $\mathcal{O}(n^2)$ attention pairs and a growing KV Cache!
4. On German text, `Qwen3` is markedly more compact than `GPT-2` (50,257, English-centric) thanks to its large multilingual 151,936-token vocabulary. On numbers, the trend flips because `Qwen3` deliberately encodes every digit (`0`–`9`) as an individual token so place values and arithmetic are learned more consistently.
5. On *Hamlet*, the logit for `' question'` towers far above every alternative (entropy 0.35 bits, strong pre-training memorization); even at high temperature it remains overwhelmingly dominant. On the open coffee sentence, many German noun prefixes sit close together (6.27 bits), so $T = 0.00$ locks rigidly onto `' T'` (100%), while high $T$ flattens the curve sharply and brings many candidates into the Top-$p$ nucleus.
6. With GQA ($H_{\text{KV}} = 8$): $2 \cdot 80 \cdot 8 \cdot 128 \cdot 128{,}000 \cdot 2\text{ bytes} \approx 41.94\text{ GB}$ (39.1 GiB) for a single user! With classical MHA ($H_{\text{KV}} = 64$, a factor of 8), it would be roughly **335.5 GB (312.5 GiB)**, completely unaffordable for a single user's cache alone.
:::

---

## References and Further Reading

*Levels 2/3: Primary Sources, Standard Textbooks & Interactive Tools*

### References

<!-- bibliography -->

### Annotated Reading Recommendations & Further Links

- **Sebastian Raschka (2024): *Build a Large Language Model (From Scratch)*** [@raschka2024llm]: The clearest practical book for anyone who wants to build their own GPT Transformer step by step in PyTorch, including tokenization, attention, and fine-tuning (with open code repository at [github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)).
- **Sebastian Raschka (2025): *The Big LLM Architecture Comparison*** [@raschka2025llmarch] & ***Build a Reasoning Model (From Scratch)*** [@raschka2025reasoning]: Concise architectural comparison of modern open-weight LLMs plus direct follow-up reading to understand modern *Thinking* and reasoning LLMs (preparation for **Lecture 13**, code at [github.com/rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch)).
- **Jay Alammar & Maarten Grootendorst (2024): *Hands-On Large Language Models*** [@alammar2024llms]: Exceptionally well-illustrated, hands-on overview spanning embeddings, Transformers, RAG, and post-training.
- **Polo Club of Data Science (Georgia Tech): *Transformer Explainer***: Interactive browser visualization of a real GPT-2 model running live on WebGPU/CPU ([poloclub.github.io/transformer-explainer](https://poloclub.github.io/transformer-explainer/)).
- **Jay Alammar: *The Illustrated Transformer***: The classic visual guide to the mechanics of Query, Key, Value, and Multi-Head Attention ([jalammar.github.io/illustrated-transformer](https://jalammar.github.io/illustrated-transformer/)).
- **Andrej Karpathy: *Let's build GPT: from scratch, in code, spelled out* & `nanoGPT`**: Accessible two-hour video walkthrough paired with minimalist PyTorch code ([github.com/karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)).
- **Tiktokenizer (Interactive Tokenizer Playground)**: Direct browser comparison of modern BPE tokenizers on any text of your choice ([tiktokenizer.vercel.app](https://tiktokenizer.vercel.app/)).
- **Christopher Olah: *Understanding LSTM Networks***: The clearest visual explanation of Forget, Input, and Output Gates for the webbook excursus ([colah.github.io/posts/2015-08-Understanding-LSTMs](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)).
