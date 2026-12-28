---
id: "02"
order: 2
act: 1
title: "Data Science Fundamentals"
subtitle: "Workflow, Visualization & Exploratory Data Analysis"
leitfrage: "How do humans systematically uncover patterns and hypotheses in data, and how can those hypotheses be verified?"
duration: "90 min"
hasSlides: true
status: "ready"
---

## Overview and Relevance

*Level 1: Getting Started*

In [Lecture 01](/en/01-introduction-and-overview/), you saw how modern machine learning systems rank billions of posts in milliseconds and why data form one of the four foundational pillars of modern AI. Before a single learning algorithm is trained, however, a human task that is at least as demanding comes first: **systematically discovering patterns in raw, often incomplete or faulty data, formulating sound hypotheses, and critically verifying them.** That is the core of **Data Science**.

The literature offers several influential definitions of this young field:
- **David Donoho (Stanford, 2017)** describes Data Science in his widely cited foundational article *50 Years of Data Science* as an independent science of learning from data (*"The would-be notion takes data science as the science of learning from data, with all that this entails."*, D. Donoho, 2017, Section 3 [@donoho2017fifty]). He organizes the discipline into six divisions: data gathering, preparation, and exploration; data representation and transformation; computing with data; data modeling; data visualization and presentation; and science about data science (reflecting on one's own methodology).
- **John W. Tukey (1977)** coined the concept of *Exploratory Data Analysis (EDA)* decades earlier as systematic scientific detective work on raw material (*"Exploratory data analysis is detective work"*, J. W. Tukey, *Exploratory Data Analysis*, 1977, Ch. 1, p. 1 [@tukey1977eda]).
- **Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani, and Jonathan Taylor (*An Introduction to Statistical Learning*, ISLP, 2023)** define the methodological foundation in the very first sentence of their textbook (*"Statistical learning refers to a vast set of tools for understanding data."*, Ch. 1, p. 1 [@james2023islp]) and distinguish two complementary goals: **understanding relationships (*Inference*)**, where humans uncover causes and structure, and **predicting new cases (*Prediction*)**, which forms the focus of the later Machine Learning weeks.

You encounter this skill set everywhere in everyday life and in your studies: when you evaluate a psychology survey, audit company revenue figures, question scientific studies for hidden confounding factors, or tell whether a chart on the evening news shows a real trend or distorts the scale. Without sound Data Science, every downstream ML model falls victim to *Garbage in, garbage out*.

:::slides-only{minutes="3" subtitle="Motivation & Context"}
### Why Data Science Comes Before Machine Learning
- **What is Data Science?**
  - **D. Donoho (2017, Sec. 3):** *"The would-be notion takes data science as the science of learning from data, with all that this entails."* [@donoho2017fifty]
  - **J. W. Tukey (1977, Ch. 1, p. 1):** *"Exploratory data analysis is detective work"* (numerical, counting, and graphical detective work) [@tukey1977eda]
  - **G. James et al. (2023, ISLP, Ch. 1, p. 1):** *"Statistical learning refers to a vast set of tools for understanding data."* (Goals: *Inference* & *Prediction*) [@james2023islp]
- **Bridge from Lecture 1:** No ML model can rescue faulty, biased, or misunderstood raw data (*Garbage in, garbage out*).

> **Guiding Idea:** Data Science turns vague hunches into testable hypotheses and defensible evidence.
<!-- notes -->
Connect directly to Lecture 1: in Lecture 1 we looked at the big picture; today we deliberately go back to the beginning of every pipeline. The three primary quotes with exact citations show how Data Science took shape over decades.
:::

After completing this second chapter, you will be able to:
1. Position Data Science within the broader field and apply the **5-step Data Science workflow** (Harvard CS109 by Blitzstein & Pfister as well as Protopapas, Rader & Tanner) together with the iterative **Build–Measure–Learn loop** (by Eric Ries).
2. Name core data types and key **data quality criteria** (selected from the 15 dimensions of Wang & Strong / DGIQ) and clean typical raw data errors in Python.
3. Reliably expose misleading charts, **spurious correlations**, **confounders**, **survivorship bias**, and **Simpson's Paradox**.
4. Interpret summary metrics of **descriptive statistics** correctly and explain, using **Anscombe's Quartet**, why visualization is indispensable.
5. Verify or refute a hypothesis step by step using charts and a statistical test on a real dataset of **90,000 Spotify songs**.

---

## Quick Introduction

*Level 1: Getting Started*

:::slides-only{layout="section" minutes="0.5"}
# Quick Introduction
## Data Science, 5-Step Workflow, Hypotheses & Data Quality
:::

### What Makes Data Science Interdisciplinary?

Data Science is neither purely computer science nor purely statistics. As early as 2010, **Drew Conway** (*"The Data Science Venn Diagram"* [@conway2010venn]) captured this insight concisely (Figure 1): genuine Data Science emerges only at the intersection of three competencies, namely **programming and tooling skills (*Hacking Skills*)**, **mathematical and statistical understanding (*Math & Statistics Knowledge*)**, and **domain knowledge (*Substantive Expertise*)**.

**Background and explanation of the graphic:** Drew Conway originally sketched this diagram in a blog post for New York's early Data Science community, and within a few years it became one of the most widely cited illustrations in the field. Particularly instructive are the three overlap zones shared by only *two* circles: combining statistics and domain knowledge yields classical empirical inquiry (*Traditional Research*). Combining programming and statistics produces algorithms for **Machine Learning**. Most revealing of all is the third overlap, programming plus domain knowledge **without** statistical judgment, which Conway deliberately labeled **"Danger Zone!"**: it is easy to build scripts and dashboards quickly here, yet without statistical rigor, spurious correlations and false conclusions arise just as quickly.

**Modern development:** Large language models (LLMs) now write routine Data Science code remarkably well and dramatically streamline the technical workflow. Precisely for that reason, solid domain expertise and statistical judgment have become even more valuable.

:::slides-and-book{minutes="3" subtitle="Clarifying Terminology" title="What Is Data Science? (Drew Conway, 2010)"}
<div class="ml-cols ml-book-stack">
<div class="ml-img-card">
<img src="/figures/02-orig-drew-conway.png" alt="Drew Conway's 2010 Data Science Venn Diagram with three circles: Hacking Skills, Math and Statistics Knowledge, and Substantive Expertise" style="background:#ffffff;padding:8px;" />
<span><strong>Figure 1:</strong> Data Science Venn Diagram by Drew Conway [@conway2010venn] (Scientific quotation, § 51 German Copyright Act / UrhG).</span>
</div>
<div class="ml-card">
<strong>What the overlaps mean:</strong>
<ul>
<li><strong>Statistics + domain expertise:</strong> Traditional empirical research.</li>
<li><strong>Code + statistics:</strong> Machine Learning (algorithms).</li>
<li><strong>Code + domain expertise without statistics:</strong> <em>Danger Zone!</em> Fast outputs, but high risk of false conclusions [@conway2010venn].</li>
</ul>
</div>
</div>

> **Key Takeaway:** Data Science works best when domain expertise, mathematical knowledge, and Data Science skills come together; modern LLMs greatly simplify the coding workflow.
<!-- notes -->
Briefly explain the "Danger Zone!" and bridge straight to today: because LLMs now generate strong pandas and plotting code, the technical barrier to entry is falling while critical thinking, domain knowledge, and statistics remain decisive.
:::

### The 5-Step Workflow (Harvard CS109)

To keep a data analysis from drifting into aimless trial and error across tables and plots, it helps to follow a structured process such as the **5-step workflow**, originally established in 2013 by **Joe Blitzstein and Hanspeter Pfister** in Harvard's *CS109 Data Science* course [@blitzstein2013cs109] and later continued by **Pavlos Protopapas, Kevin Rader, and Chris Tanner** [@protopapas2019cs109] (Figure 2):

1. **Ask an interesting question:** What concrete problem needs to be solved, and what testable hypothesis are we putting forward?
2. **Get the Data:** Which data already exist, how were they collected, who might be missing from the sample, and which privacy rules apply?
3. **Explore the Data:** Clean the data and run an initial audit of data types, missing values, outliers, and distributions through descriptive statistics and charts (**Exploratory Data Analysis, EDA**).
4. **Model the Data:** Train and properly evaluate statistical or Machine Learning models (the focus of Lectures 3 through 13).
5. **Communicate / Visualize the Results:** Present findings, limitations, and uncertainties clearly enough to support sound decisions [@spiegelhalter2019art].

:::slides-and-book{minutes="3" subtitle="Systematic Process" title="Generic Data Science Workflow (Harvard CS109)"}
<div class="ml-cols ml-book-stack">
<div class="ml-img-card">
<img src="/figures/02-orig-cs109-workflow.png" alt="Original Harvard CS109 Data Science workflow graphic showing five steps: Ask an interesting question, Get the Data, Explore the Data, Model the Data, and Communicate/Visualize the Results" style="background:#ffffff;padding:8px;" />
<span><strong>Figure 2:</strong> 5-step Data Science workflow from Harvard <em>CS109</em> by Blitzstein &amp; Pfister [@blitzstein2013cs109] and Protopapas, Rader &amp; Tanner [@protopapas2019cs109] (Scientific quotation, § 51 German Copyright Act / UrhG).</span>
</div>
<div class="ml-card">
<strong>The five steps at a glance:</strong>
<ol style="list-style:decimal;padding-left:1.3rem;margin-top:0.35rem;">
<li><strong>Ask a question:</strong> Define a concrete problem &amp; testable hypothesis.</li>
<li><strong>Get the data:</strong> Check sources, privacy &amp; sample quality.</li>
<li><strong>Explore the data (EDA):</strong> Clean data, compute metrics &amp; create plots.</li>
<li><strong>Model:</strong> Train statistical or ML models (Lectures 3–13).</li>
<li><strong>Communicate:</strong> Show findings, uncertainties &amp; limits clearly [@spiegelhalter2019art].</li>
</ol>
</div>
</div>

> **Practical Reality:** These five steps rarely run strictly linearly; when data are missing or EDA reveals new patterns, you deliberately loop back to Step 1.
<!-- notes -->
Walk through the original lecture graphic (Harvard CS109, founded by Blitzstein & Pfister 2013, continued by Protopapas, Rader & Tanner 2019) from top to bottom and emphasize verbally that practitioners regularly loop back and forth between steps.
:::

### Formulating Hypotheses and the Build–Measure–Learn Cycle

In both industry and academia, a common mistake looms: teams collect data for months or build elaborate dashboards without defining upfront what outcome would confirm or refute their assumptions. Good data analysis therefore starts with a **concrete, measurable, and falsifiable hypothesis**. Instead of asking vaguely *"What is hiding in our customer or study data?"*, state precisely: *"If we shorten our online checkout from five steps to two, cart abandonment drops by at least 10%"* or *"Students with a regular sleep schedule score higher on exams on average than peers with highly irregular sleep."*

:::slides-only{minutes="3" subtitle="Scientific Method"}
### Formulate Hypotheses Instead of Searching Blindly
- **Vague question:** *"Let's see what stands out in the sales or survey data."* (High risk of over-interpreting random noise!)
- **Precise, falsifiable hypotheses (examples):**
  - *E-commerce:* "A shorter checkout (2 instead of 5 steps) reduces cart abandonment by at least 10%."
  - *Psychology / education:* "Students with a consistent sleep schedule earn higher exam scores on average."
- **Why define upfront?** Only defining *before* analysis what would refute your claim protects you from wishful thinking.

> **Practical Rule:** A refuted hypothesis is not a failure; it is a valuable, cost-saving result.
<!-- notes -->
Keep the examples deliberately general (e-commerce and psychology/university study) before diving into the Spotify case study later.
:::

**Eric Ries** connects this exact mindset to data-driven product development in *The Lean Startup* [@ries2011lean] via the **Build–Measure–Learn feedback loop** (Figure 3). **Background and explanation of the graphic:** Rather than spending months building a finished product or a complex AI system behind closed doors, you translate a concrete **idea / hypothesis** into a minimal, just-testable product (**Minimum Viable Product, MVP**). In the **Measure** step, you collect real usage data, ideally through a controlled A/B test. Based on that evidence, you decide in the **Learn** step whether to stay the course (*Persevere*) or change direction (*Pivot*); the overarching objective is to **minimize total time through the loop**.

:::slides-only{minutes="1.5" subtitle="Iterative Learning from Data"}
### The Build–Measure–Learn Cycle (Eric Ries)

<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/02-orig-build-measure-learn.png" alt="Build-Measure-Learn feedback loop from Eric Ries's The Lean Startup showing Ideas, Build, Product, Measure, Data, and Learn" style="background:#ffffff;padding:8px;" />
<span class="ml-caption">Figure 3: Build–Measure–Learn feedback loop by Eric Ries [@ries2011lean] (Scientific quotation, § 51 German Copyright Act / UrhG).</span>
</div>

> **Core Principle:** Test ideas quickly as a minimal product (MVP), measure real-world impact, and minimize total time through the loop [@ries2011lean].
<!-- notes -->
On this first slide, walk clockwise through Eric Ries's (2011) cycle calmly and at large scale (Ideas → Build → Product → Measure → Data → Learn) before placing the concrete online-shop MVP example alongside it on the next slide.
:::

:::slides-and-book{minutes="2" subtitle="Iterative Learning · Application" title="Build–Measure–Learn: Applying It to Data Science"}
<div class="ml-cols ml-book-stack">
<div class="ml-img-card">
<img src="/figures/02-orig-build-measure-learn.png" alt="Original Build-Measure-Learn feedback loop graphic from Eric Ries's The Lean Startup with Ideas, Build, Product, Measure, Data, and Learn" style="background:#ffffff;padding:6px;" />
<span><strong>Figure 3:</strong> Build–Measure–Learn feedback loop by Eric Ries [@ries2011lean] (Scientific quotation, § 51 German Copyright Act / UrhG).</span>
</div>
<div class="ml-card">
<strong>Applied to a Data Science question:</strong>
<ul>
<li><strong>Idea / Hypothesis:</strong> "A new product recommendation box on the homepage increases click-through rate by 5%."</li>
<li><strong>Build (MVP):</strong> Simple baseline rule (e.g., top sellers by category) instead of a months-long Deep Learning project.</li>
<li><strong>Measure (Data):</strong> Run a clean A/B test on 10% of visitors &amp; clean the logged data.</li>
<li><strong>Learn:</strong> Hypothesis confirmed (expand) or refuted (<em>Pivot</em>)?</li>
</ul>
</div>
</div>

> **Link to the 5-Step Workflow:** In the *Measure → Data → Learn* arc, Data Science supplies the objective basis for every product or research decision.
<!-- notes -->
Now trace the concrete online-shop MVP example step by step around the loop on the left, highlighting where Data Science objectively decides between expanding or pivoting.
:::

### Data Types and Criteria for Good Data Quality

Before analyzing data, you need to know **what structure** they come in:
- **Tabular data:** Organized as a structured table (such as CSV, Excel, or a SQL database), where each **row** represents one observation (a person, a transaction, a song) and each **column** represents a specific **feature** (numerical or categorical).
- **Text:** Structured text (HTML, XML, JSON) or unstructured prose (customer reviews, medical reports, contracts), stored internally as character encodings (such as UTF-8).
- **Images and video:** Mathematically, a digital image is a two-dimensional grid of millions of **picture elements (pixels)**, where each pixel stores three numbers for the **red, green, and blue (RGB)** color channels (a 9-megapixel camera corresponds, for example, to $3000 \times 3000$ pixels × 3 color values). A **video** is simply a rapid sequence of individual image frames (for instance, 30 to 60 frames per second) plus an audio track.
- **Audio:** Digitized sound waves whose file size and fidelity depend on the **sample rate** and **bitrate**.

Regardless of data type, **data quality** determines whether an analysis can be trusted. The foundational scientific framework comes from the **MIT Total Data Quality Management Program** by **Richard Y. Wang and Diane M. Strong** [@wang1996dataquality], along with the corresponding taxonomy of the **German Society for Information and Data Quality (DGIQ)** [@rohweder2015dgiq]. Both models organize **15 data quality dimensions into four categories** (*intrinsic*, *representational*, *accessibility / system-supported*, and *contextual*). The following **selection of six core practical criteria** covers the most frequent sources of error in Data Science projects:
- **Free of Error (intrinsic):** Data are free of error when they match reality.
- **Interpretability (representational):** Data are unambiguously interpretable when everyone understands them in the same, domain-accurate way (for example, clarifying whether a revenue figure is gross or net, and in euros or US dollars).
- **Consistent Representation (representational):** Information is consistently represented in the same format throughout (such as a uniform date format and a single currency).
- **Completeness (contextual):** Data are not missing and are available at the required points in each process step.
- **Timeliness & Relevancy (contextual):** Data reflect the actual state of the described object in a timely manner and provide the information needed by the user.

The **remaining nine dimensions** of the full 15-dimension model round out this core set with *Objectivity*, *Believability*, and *Reputation* (intrinsic); *Understandability* and *Concise Representation* (representational); *Accessibility* and *Ease of Operation / Access Security* (system-supported); and *Appropriate Amount of Data* and *Value-Added* (contextual) [@wang1996dataquality; @rohweder2015dgiq].

:::slides-only{minutes="3" subtitle="Raw Material: Data"}
### Data Types & Criteria for Good Data Quality
<div class="ml-cols">
<div class="ml-card">
<strong>Four core data types</strong>
<ul>
<li><strong>Tabular:</strong> Structured table: rows = individual cases (observations), columns = features (numbers or categories).</li>
<li><strong>Text:</strong> Reviews, contracts, HTML/JSON (stored internally as UTF-8 character codes).</li>
<li><strong>Image &amp; video:</strong> Image = pixel grid (height × width × 3 RGB values); video = rapid frame sequence + audio.</li>
<li><strong>Audio:</strong> Digitized sound waves (sample rate &amp; bitrate).</li>
</ul>
</div>
<div class="ml-card">
<strong>Data quality (selection: 6 of 15 dimensions)</strong>
<ul>
<li><strong>Free of Error:</strong> Match reality.</li>
<li><strong>Interpretability:</strong> Understood in the same, domain-accurate way.</li>
<li><strong>Consistent Representation:</strong> Always formatted the same way.</li>
<li><strong>Completeness:</strong> Not missing &amp; available on time.</li>
<li><strong>Timeliness &amp; Relevancy:</strong> Up to date &amp; needed for the task.</li>
</ul>
<div style="margin-top:0.35rem;font-size:0.73rem;color:#9fb2c2;"><strong>Source:</strong> R. Y. Wang &amp; D. M. Strong [@wang1996dataquality]; DGIQ [@rohweder2015dgiq] (15 dimensions total).</div>
</div>
</div>

> **Practical Reality:** Data acquisition, quality auditing, and cleaning often account for 70–80% of total time in a Data Science or AI project.
<!-- notes -->
Highlight the primary definitions from Wang & Strong (1996) and DGIQ (Rohweder et al., 2015) and emphasize that these six represent a practical selection out of 15 total dimensions. Stress the distinction between Free of Error (is the value accurate?) and Interpretability (do all teams interpret the column the same way?).
:::

:::vertiefung{title="Deep Dive 1: Data Management at Scale (Relational DB, Data Warehouse, NoSQL & ETL)"}
In small exercise projects, data arrive as a single `.csv` file. In companies and research consortia, data originate from dozens of operational sources (web shops, sensors, CRM systems, mobile apps) and move through **ETL pipelines** (*Extract, Transform, Load*) into analytical stores (Figure 4):

![Data management at scale: from SQL, app logs, and NoSQL through an ETL pipeline into a data warehouse with a star schema (fact table and dimension tables) for EDA and ML](/diagrams/en/02-etl-star-schema.drawio.svg)

*Figure 4: Interplay of operational sources, ETL pipeline, and a star-schema data warehouse (Own illustration).*

1. **Relational databases (SQL, e.g., PostgreSQL):** Store strictly structured tables linked by primary and foreign keys (for example, `Students` ↔ `Courses`). Ideal for consistent transactions such as bank transfers and orders.
2. **Data warehouses & star schema (e.g., BigQuery, Snowflake, Redshift):** Optimized for large-scale analytical queries spanning years of history. In a **star schema**, a very large **fact table** sits at the center (such as every individual sales transaction with amount and quantity), surrounded by smaller **dimension tables** (time, product, store, customer).
3. **Non-relational databases (NoSQL):** Trade rigid tables for extreme scale or flexible schemas, including *key-value stores* (Redis for fast caches), *document databases* (MongoDB for JSON records), *wide-column stores* (Cassandra), and *graph databases* (Neo4j for social networks).
:::

---

## In Detail

*Level 2: Application and Deep Dive*

:::slides-only{layout="section" minutes="0.5"}
# Visualization & Causality
## How Charts Inform, Mislead, or Hide Confounders
:::

### Good vs. Bad Visualizations: How Charts Inform or Mislead

Visualizations are the sharpest tool in Data Science because the human visual system detects patterns, breaks, and outliers in fractions of a second. At the same time, **William S. Cleveland and Robert McGill** demonstrated experimentally back in 1984 that people judge **positions and lengths along a common scale** (as in bar charts or scatter plots) far more accurately than **angles or areas** (as in pie charts) [@cleveland1984graphical]. How easily truncated axes, distorted areas, or cherry-picked windows still deceive viewers was already documented by **Darrell Huff** in 1954 in his classic *How to Lie with Statistics* [@huff1954lie]. In Chapter 6 (*"The One-Dimensional Picture"*), Huff mocked pictograms with inflated cows or moneybags: when a value doubles and the illustrator draws the icon twice as tall **and** twice as wide, its visible area quadruples (and its implied 3D volume looks eight times larger), making a modest increase look visually like a dramatic explosion.

#### Three Real-World Bad Examples from Media and the Press

**1. The inverted pie chart (Shannon Airport poll, 2003, Figure 5a):**
*Background & source:* Before the 2003 Iraq War, an Irish daily newspaper printed a reader poll asking whether US troops bound for Iraq should be allowed to stop over at Shannon Airport in Ireland (documented in data visualization collections and on *reddit.com/r/CrappyDesign*).
*What the image shows:* The labels state **33% "YES"** and **67% "NO."** Graphically, however, the slices were simply swapped: the blue "YES 33%" slice occupies roughly **two-thirds** of the circle, while the red "NO 67%" slice occupies only about **one-third**. Anyone glancing quickly at the chart walks away with the exact opposite impression of the actual majority.

**2. The 128-percent pie chart (CBS News / CBSN Poll, April 2016, Figure 5b):**
*Background & source:* During an April 2016 broadcast, **CBS News (CBSN)** aired a poll on how many Americans had tried marijuana (on-screen source: *CBS News Poll, MOE +/- 4%*; documented on *reddit.com/r/NotMyJob*).
*What the image shows:* Three separate points in time (**51% Today**, **43% Last Year**, **34% 1997**) were crammed into a single pie chart, summing to **128%**! A pie chart may represent only parts of one shared whole (summing to exactly 100%); a trend over time strictly calls for a bar or line chart.

**3. Distorted bar heights on TV news (ARD *Bericht aus Berlin*, September 8, 2024, Figure 5c):**
*Background & source:* On **September 8, 2024**, the German public broadcaster ARD's political magazine *Bericht aus Berlin* aired a voting-intention poll conducted by **infratest dimap** showing the parties' current polling numbers (reported, among others, by *Die Welt* and *t-online*; ARD issued an official apology for the graphic error on September 9, 2024).
*What the image shows:* The red reference line added afterward exposes the scaling error immediately: the blue bar for **17% (AfD)** is visibly **shorter** than the red bar for **15% (SPD)** and exactly the same height as **11% (Greens)**. Once bar lengths cease to be proportional to the underlying numbers, a chart loses its credibility.

:::slides-and-book{minutes="3" subtitle="Visualization · Bad Examples" title="When Charts Mislead: Three Real Media Examples"}
<div class="ml-cols-3">
<div class="ml-img-card">
<img src="/figures/02-orig-bad-pie.jpeg" alt="Irish newspaper pie chart from a 2003 Shannon Airport poll where YES 33 percent fills two-thirds of the area" />
<span><strong>Figure 5a (Swapped areas):</strong> 33% fills two-thirds, 67% only one-third. <strong>Source:</strong> Irish daily newspaper, Shannon Airport poll (2003; § 51 German Copyright Act / UrhG).</span>
</div>
<div class="ml-img-card">
<img src="/figures/02-orig-bad-cbs.jpeg" alt="CBS News Poll pie chart on marijuana use with three slices 51 percent, 43 percent, and 34 percent summing to 128 percent" />
<span><strong>Figure 5b (Sum 128%):</strong> Three time points (51% + 43% + 34%) misused as a pie! <strong>Source:</strong> CBS News / CBSN Poll (April 2016, MOE ±4%; § 51 German Copyright Act / UrhG).</span>
</div>
<div class="ml-img-card">
<img src="/figures/02-orig-bad-ard.jpeg" alt="ARD Bericht aus Berlin poll chart by infratest dimap from September 8, 2024 with incorrect bar heights: 17 percent is shorter than 15 percent" />
<span><strong>Figure 5c (Broken scale):</strong> 17% shorter than 15% and equal in height to 11%. <strong>Source:</strong> ARD <em>Bericht aus Berlin</em> (September 8, 2024; infratest dimap; § 51 German Copyright Act / UrhG).</span>
</div>
</div>

> **Golden Rule:** Bar lengths and areas must be strictly proportional to the numbers; bars start at 0, and pie charts always sum to 100% [@cleveland1984graphical; @huff1954lie].
<!-- notes -->
Let students spot the flaw in each of the three real media charts with their exact sources, and reference Darrell Huff's classic book (*How to Lie with Statistics*, 1954).
:::

#### Spurious Correlation vs. Confounder: Why Correlation Does Not Prove Causation

Even when a chart is scaled with technical precision, the classic causality trap remains. You should distinguish cleanly between two different mechanisms:

1. **Pure spurious correlation (Figure 6):** If you compare thousands of independent time series against one another, sheer chance turns up pairs with extremely high correlation coefficients. A famous example from **Tyler Vigen's** collection (*Spurious Correlations*, built on real USDA and CDC data from 2000–2009 [@vigen2015spurious]): *"Per capita cheese consumption"* in the US and *"Number of people who died by becoming tangled in their bedsheets"* track each other almost identically (correlation coefficient $r = 0.947$), even though it is immediately obvious that the two phenomena share no causal link whatsoever.
2. **Confounder (hidden third variable, Figure 7):** A **confounder** is an unobserved **third variable** that drives two measured variables simultaneously, creating the illusion of a direct link between them. In the Statista chart *"Drowning Deaths and Ice Cream Consumption by Month in Spain (2018)"* (Statista, 2020), **ice cream consumption** and **drowning deaths** rise and fall almost in lockstep month after month. Here a real shared driver is at work: **warm summer temperatures** (the confounder) lead people both to eat more ice cream and to go swimming more often.

Just how quickly people still jump from correlation to direct causation is captured vividly in Chapter 8 of **Darrell Huff's** book (*"Post Hoc Rides Again"* [@huff1954lie]): a survey found that students who smoked earned lower grades on average than non-smokers, prompting critics to conclude immediately that smoking directly impairs intelligence. Huff pointed out two obvious alternatives: **reverse causality** (students struggling with poor grades smoke more to cope with stress) and a **hidden confounder** (a highly sociable personality spends more time at parties, smokes more often there, and spends less time studying). Two curves moving together prove neither direction nor cause on their own.

:::slides-and-book{minutes="3" subtitle="Visualization · Correlation ≠ Causation" title="Spurious Correlation vs. Confounder"}
<div class="ml-cols ml-book-stack">
<div class="ml-img-card">
<img src="/diagrams/en/02-scheinkorrelation-vigen.drawio.svg" class="ml-book-tall" alt="Plot of a pure spurious correlation after Tyler Vigen: US per capita cheese consumption versus deaths by becoming tangled in bedsheets with correlation coefficient r = 0.947" style="max-height:260px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Figure 6 (Pure spurious correlation, <em>r</em> = 0.947):</strong> "Per capita cheese consumption" vs. "Deaths by becoming tangled in bedsheets" after T. Vigen [@vigen2015spurious] (raw data: USDA &amp; CDC, 2000–2009).</span>
</div>
<div class="ml-img-card">
<img src="/figures/02-orig-icecream-drowning.jpeg" class="ml-book-tall" alt="Statista 2020 line chart of monthly drowning deaths and ice cream consumption in Spain in 2018" style="max-height:260px;" />
<span style="font-size:0.72rem;line-height:1.22;"><strong>Figure 7 (Confounder: summer temperature):</strong> "Drowning Deaths and Ice Cream Consumption by Month in Spain (2018)." <strong>Source:</strong> Statista (2020; § 51 German Copyright Act / UrhG); confounder concept [@spiegelhalter2019art].</span>
</div>
</div>

> **Rule of Thumb:** Parallel trends never prove causation; always check for chance (spurious correlation), reverse causality, or a hidden third variable (confounder) [@huff1954lie].
<!-- notes -->
On the left, a real plot where it is immediately obvious the two curves have nothing to do with each other (cheese vs. bedsheets, r = 0.947, after Tyler Vigen / USDA & CDC); on the right, the original Statista (2020) chart for Spain 2018, where a real third variable (confounder = summer temperature) drives both curves together. Feel free to add Huff's smoking-and-grades example verbally!
:::

#### Two Historical Masterpieces of Good Visualization

Just how powerful an honest, thoughtfully designed chart can be is shown by two 19th-century classics that still set the benchmark for data visualization today:

**1. John Snow's Cholera Map (London, 1855, Figure 8):**
*Background:* In late summer 1854, a devastating cholera outbreak struck London's Soho district, killing hundreds of residents within days. The prevailing medical consensus blamed *miasma*, arguing that "bad air" spread the disease. Physician **John Snow** suspected contaminated drinking water instead and systematically collected the home addresses of the deceased.
*What the image shows:* In his 1855 map (*On the Mode of Communication of Cholera* [@snow1855cholera]), Snow plotted deaths as stacked black bars directly along street addresses; in the widely known redrawing by geographer **Edmund W. Gilbert** [@gilbert1958pioneer] shown here (Figure 8), each black dot marks a cholera death and each `X` marks a public water pump. At a single glance, deaths cluster tightly around one pump on **Broad Street**, whereas workers at a nearby brewery (who drank beer instead of pump water) were largely spared. Although the outbreak was already subsiding when the pump handle was removed on September 8, 1854, Snow's spatial analysis decisively refuted the miasma theory and founded modern epidemiology.

:::slides-and-book{minutes="3" subtitle="Visualization · Classic I" title="How One Chart Cracked an Epidemic: John Snow (1855)"}
<div class="ml-fig-stack">
<div class="ml-img-card">
<img src="/figures/02-orig-john-snow.png" alt="London Soho cholera map after John Snow (1855) redrawn by E. W. Gilbert (1958) showing deaths as black dots and water pumps as X around Broad Street" style="background:#ffffff;padding:4px;" />
<span><strong>Figure 8:</strong> Soho cholera map (redrawn by E. W. Gilbert [@gilbert1958pioneer] after John Snow [@snow1855cholera]; Public domain).</span>
</div>
<div class="ml-card">
<strong>Background &amp; explanation:</strong>
<ul>
<li><strong>Problem (1854):</strong> Prevailing medicine blamed "bad air" (miasma) as the cause of cholera.</li>
<li><strong>What you see:</strong> Each dot = one death, each <code>X</code> = a water pump (stacked bars in the 1855 original); dense clustering around the <strong>Broad Street pump</strong>.</li>
<li><strong>Outcome:</strong> Even though the outbreak was already waning when the handle was removed, the map backed the drinking-water hypothesis and founded modern epidemiology.</li>
</ul>
</div>
</div>

> **Key Takeaway:** The right visual representation makes hidden causes visible at a glance.
<!-- notes -->
Show the map large above the explanation box. Briefly note the historical detail: the image shown is E. W. Gilbert's famous 1958 redrawing of Snow's 1855 original (which used tiny stacked bars). The contrast with the miasma theory makes the value of Data Science tangible.
:::

**2. Charles Joseph Minard's Map of Napoleon's Russian Campaign (1869, Figure 9):**
*Background:* At age 88, French civil engineer **Charles Joseph Minard** published a graphic chronicling Napoleon's catastrophic 1812–1813 Russian campaign (*Carte figurative des pertes successives en hommes de l'Armée Française dans la campagne de Russie* [@minard1869carte]). Visualization pioneer **Edward R. Tufte** later wrote that it may well be the best statistical graphic ever drawn [@tufte1983visual].
*What the image shows:* In Figure 9, Minard condenses **six distinct data dimensions** into a single, immediately readable two-dimensional graphic: **army size** encoded as band width, shrinking from 422,000 soldiers crossing the Neman River to just 10,000 survivors at the end; **direction of march** encoded by color, tan for the advance to Moscow and black for the retreat; **geographic position** (longitude and latitude, including rivers such as the Berezina); and, along the bottom, **date** and plunging **temperature** (down to $-30^\circ\text{R}$, about $-37.5^\circ\text{C}$) tied directly to losses during the retreat.

:::slides-and-book{minutes="3" subtitle="Visualization · Classic II" title="Six Dimensions in One Graphic: Minard's Map (1869)"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/02-orig-minard.png" alt="Charles Joseph Minard's 1869 historical graphic of Napoleon's 1812 Russian campaign showing army size as band width, advance and retreat in tan and black, and temperature below" style="background:#ffffff;padding:4px;" />
<span class="ml-caption">Figure 9: Charles Joseph Minard [@minard1869carte]: army size (band width: 422,000 → 10,000), advance/retreat (tan/black), geography, rivers, dates, and temperature curve in one graphic (Public domain).</span>
</div>

> **Benchmark for Clarity:** Good visualization does not simplify by omitting crucial reality, but through smart visual encoding [@tufte1983visual].
<!-- notes -->
Trace the six dimensions right on the chart: wide tan band on the left (422,000 troops), Moscow on the right (100,000), and the black retreat band narrowing to 10,000 with every sharp drop on the temperature curve below.
:::

:::slides-only{layout="section" minutes="0.5"}
# Descriptive Statistics & EDA
## Summary Metrics, Anscombe's Quartet & the Plot Selection Compass
:::

### Descriptive Statistics and Why Summary Numbers Alone Mislead

To get a quick overview of thousands or millions of rows, **descriptive statistics** compresses each numerical column into a handful of **location and spread metrics**. The annotated age distribution below maps each standard metric directly onto its position in the distribution (Figure 10):

![Annotated right-skewed age distribution marking Min, Q25, Mode, Median, Mean, Q75, Max, IQR, and Range](/diagrams/en/02-deskriptive-statistik-annotiert.drawio.svg)

*Figure 10: Measures of location and spread marked directly on a right-skewed distribution (Mean = 29.7, Median = 28.0, Mode ≈ 24, IQR = 18, Range = 79.7; Own illustration).*

| Category | Metric | Standard Definition (What It Measures) | Sensitive to Outliers? |
|---|---|---|---|
| **Location** | **Mean** $\bar{x}$ | Arithmetic average of all values | **Yes, strongly!** |
| **Location** | **Median (50th percentile)** | Exact middle value of the sorted data | **No (robust)** |
| **Location** | **Mode** | Most frequently occurring value | No |
| **Location** | **$p$-quantiles (Q25, Q75)** | Thresholds below which $p\%$ of observations fall | No (robust) |
| **Spread** | **Range** | $\max(x) - \min(x)$ | **Yes, extremely!** |
| **Spread** | **Variance ($s^2$) & Standard Deviation ($s$)** | Typical squared or direct deviation from the mean | **Yes, strongly!** |
| **Spread** | **Interquartile Range (IQR)** | $\text{Q75} - \text{Q25}$ (width of the middle 50%) | **No (robust)** |
| **Shape** | **Skewness** | Asymmetry of the distribution (right-skewed: Mean > Median) | Yes |

:::slides-only{minutes="4" subtitle="Descriptive Statistics"}
### Compressing Data: Measures of Location and Spread
<div class="ml-cols">
<div class="ml-img-card">
<img src="/diagrams/en/02-deskriptive-statistik-annotiert.drawio.svg" alt="Annotated right-skewed age distribution marking Min, Q25, Mode, Median, Mean, Q75, Max, IQR, and Range" style="max-height:255px;width:auto;object-fit:contain;" />
<span><strong>Figure 10:</strong> Min, Q25, Mode, Median, Mean, Q75, Max, IQR &amp; Range directly on the plot.</span>
</div>
<div class="ml-card" style="font-size:0.82rem;line-height:1.35;">
<strong>Standard definitions (in plot on left):</strong>
<ul style="margin:0.3rem 0;padding-left:1.1rem;">
<li><strong>Mean (29.7):</strong> Arithmetic average (sum ÷ count); sensitive to outliers.</li>
<li><strong>Median (28.0):</strong> Middle of the sorted data (50% below/above); robust to outliers.</li>
<li><strong>Mode (~24):</strong> Most frequent value (highest peak of the curve).</li>
<li><strong>IQR (Q75 − Q25 = 18):</strong> Width of the middle 50%; robust (vs. <strong>Range</strong> Max − Min = 79.7).</li>
</ul>
<div style="margin-top:0.32rem;padding:0.32rem 0.55rem;border-radius:6px;background:rgba(74,158,194,0.16);border:1px solid rgba(74,158,194,0.45);font-size:0.77rem;">
<strong>Python shortcut:</strong> <code>df.describe(include="all")</code> gives all summary metrics in one call.
</div>
</div>
</div>

> **Rule of Thumb:** For skewed data, never report the mean alone; always report the median and spread (IQR) alongside it [@spiegelhalter2019art].
<!-- notes -->
Point out every metric from the table right on the curve on the left: Min/Max define the range, the green band marks the IQR (middle 50%), and because the tail stretches far to the right, the dashed Mean sits to the right of the Median.
:::

#### Anscombe's Quartet (1973): The Proof That You Must Always Plot

Can we sit back once we have run `df.describe()` and computed a correlation coefficient? No! In 1973, statistician **Francis J. Anscombe** constructed four small datasets of eleven $(x, y)$ pairs each that share **identical statistical summaries** to several decimal places [@anscombe1973graphs]: all four have $\bar{x} = 9.0$, $\bar{y} = 7.50$, standard deviations of $s_x \approx 3.32$ and $s_y \approx 2.03$, a correlation coefficient of **$r = 0.816$**, and the exact same linear regression line $y = 3.0 + 0.5x$. Only the scatter plots (Figure 11) reveal that Dataset I alone is truly linear, whereas Dataset II forms a smooth parabola, Dataset III is pulled off course by a single outlier, and Dataset IV has no relationship at all without one extreme leverage point at $x = 19$.

:::slides-and-book{minutes="3" subtitle="Exploratory Data Analysis" title="Anscombe's Quartet (1973): Identical Numbers, Four Different Worlds"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/en/02-anscombe-quartet.drawio.svg" alt="Anscombe's Quartet (1973): Four completely different scatter plots sharing identical mean, standard deviation, and correlation r = 0.816" />
<span class="ml-caption">Figure 11: Anscombe's Quartet (Own illustration using the original data from F. J. Anscombe [@anscombe1973graphs]).</span>
</div>

> **Practical Consequence:** Visualizing data often reveals what is going on faster and more clearly than summary tables alone [@anscombe1973graphs].
<!-- notes -->
Walk quickly through all four panels: only Panel I (far left) fits the line. II is nonlinear, III has an outlier, and IV depends entirely on a single leverage point on the right.
:::

### Interactive Experiment: Outliers, Mean vs. Median & Anscombe

In this interactive experiment, you can test two core principles of Exploratory Data Analysis yourself. In the first tab, 29 people earn regular salaries between €2,150 and €4,890, while you move the 30th person's salary via a slider from €0 up to €250,000 and watch live how strongly the mean and standard deviation react while the median and IQR hold steady. In the second tab, pick any of the four datasets from **Anscombe's Quartet** and move the orange-highlighted point live with the slider to see directly how dramatically one single point shifts the regression line and correlation coefficient $r$.

:::marimo{title="Outliers: Mean vs. Median & Interactive Anscombe" source="/notebooks/en/marimo/02_eda_outliers_correlation.py" description="Tab 1: Adjust the 30th salary from €0 to €250,000 and compare Mean vs. Median. Tab 2: Move points live in Anscombe's Quartet and watch r update in real time."}
:::

:::slides-only{minutes="4" subtitle="Live Experiment"}
### Live Demo: Experience Outliers & Anscombe Interactively
<iframe src="/marimo/en/02_eda_outliers_correlation/index.html?embed=slide" title="Live Demo: Outliers Mean vs. Median and Interactive Anscombe" class="ml-demo-iframe"></iframe>

> **Takeaway:** A single typo or high-leverage point can heavily distort the mean, standard deviation, and correlation.
<!-- notes -->
Tab 1: Click "10× typo (€45k)" (median stays stable, mean jumps sharply) and briefly show "€0" as well. Then open Tab 2 ("Interactive Anscombe"), select Dataset III, and drag the orange outlier downward with the slider → r jumps live from 0.816 to 1.000!
:::

### Exploratory Data Analysis (EDA) and the Core Plot Types

In **Exploratory Data Analysis (EDA)**, we inspect data systematically in two stages: first **univariately** (each column on its own: distribution, gaps, extreme values) and then **multivariately** (relationships between two or more features). Choosing the right chart type follows directly from the data types of your variables (Figure 12); the example graphics below then walk step by step through reading a **histogram and boxplot** (Figure 13) as well as a **scatter plot and correlation heatmap** (Figure 14) in practice:

:::slides-and-book{minutes="3" subtitle="Plot Selection" title="Plot Selection Compass: Which Chart for Which Question?"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/en/02-plot-auswahl.drawio.svg" alt="Plot selection compass for numerical, categorical, temporal, and multivariate data in Exploratory Data Analysis" />
<span class="ml-caption">Figure 12: Decision guide for the main chart types in Matplotlib and Seaborn (Own illustration).</span>
</div>

> **Rule of Thumb:** Chart choice always follows data type and analytical question, never personal taste.
<!-- notes -->
Introduce the six tiles as a high-level map, then use the next two slides to show the four most important plot types with concrete visual examples and reading guides.
:::

:::slides-and-book{minutes="3" subtitle="Plot Types in Detail I" title="Example Plots I: Reading a Histogram & Boxplot Correctly"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/en/02-plot-beispiele-1.drawio.svg" alt="Example charts showing a histogram on the left and a grouped boxplot on the right with explanations of when to use them and what they reveal" />
<span class="ml-caption">Figure 13: Histogram (left) for single distributions and grouped boxplot (right) for fair group comparisons (Own illustration).</span>
</div>

> **Practical Value:** A histogram reveals shape and peaks; a boxplot condenses median, IQR, and outliers cleanly to compare multiple groups.
<!-- notes -->
Use both example plots to demonstrate concretely how to read the box (Q25 to Q75), the white median line, and individual outlier dots.
:::

:::slides-and-book{minutes="3" subtitle="Plot Types in Detail II" title="Example Plots II: Scatter Plot & Correlation Heatmap"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/en/02-plot-beispiele-2.drawio.svg" alt="Example charts showing a scatter plot on the left and a correlation heatmap on the right with explanations of when to use them and what they reveal" />
<span class="ml-caption">Figure 14: Scatter plot (left) for relationships between two numbers and correlation heatmap (right) for many features at once (Own illustration).</span>
</div>

> **Important Caveat:** A heatmap captures only *linear* relationships; always double-check important pairs in a scatter plot to spot curves or outliers!
<!-- notes -->
This closes the loop back to Anscombe's Quartet: a heatmap is ideal for scanning 15 columns quickly, but any interesting pair must always be verified in a scatter plot.
:::

#### Additional Key Plot Types in the Book: Bar Chart, Line Chart & Violin Plot

To cover all six categories of our Plot Selection Compass completely, Figure 15 also illustrates the **bar chart** (for categorical frequencies), the **line chart** (for temporal trends and seasonality), and the **violin plot** (which augments a boxplot with the full density curve, exposing double peaks that a standard boxplot hides):

![Example charts for bar chart, line chart, and violin plot explaining what each is used for and what it reveals](/diagrams/en/02-plot-beispiele-3.drawio.svg)

*Figure 15: Bar chart (left), line chart (center), and violin plot (right) complete all six categories of the Plot Selection Compass (Own illustration).*

:::slides-only{layout="section" minutes="0.5"}
# Data Cleaning & Biases
## Cleaning Raw Data and Exposing Systematic Data Pitfalls
:::

### Data Cleaning and Feature Engineering in Practice

Real raw datasets almost never look as tidy as textbook tables. A typical real-world loan dataset routinely contains the exact errors you need to detect systematically before any analysis or model training:
- **Wrong delimiter on import:** European CSV files often separate columns with semicolons (`;`) instead of commas (`,`), causing `pd.read_csv(path)` to cram every column into one single field (fix: `sep=";"`).
- **Text inside numeric columns:** Isolated faulty entries such as `"Seventy"` or `"Too much"` force Python to import an entire numeric column as text (`object`) (fix: inspect with `pd.to_numeric(..., errors="coerce")`, diagnose the cause, and correct or drop invalid entries).
- **Missing values & imputation:** Depending on why values are missing, drop rows (`dropna`), fill with robust values such as the **median** (*imputation*), or keep missingness explicit as its own category (`"unknown"`).
- **Duplicates & obvious outliers:** Remove duplicate records (`drop_duplicates()`) and audit implausible extremes (such as a typo income of 3.365 trillion euros instead of 3,365 euros) before they skew every downstream statistic.
- **Feature Engineering (creating new features):** Often a pattern only emerges once you reshape existing columns sensibly, such as converting song duration from milliseconds into minutes, grouping granular loan amounts into meaningful **loan brackets**, or computing **family size** from sibling and parent counts in the Titanic dataset.

:::slides-only{minutes="3" subtitle="Practice · Data Preparation"}
### Data Cleaning & Feature Engineering
- **Import errors:** Fix wrong delimiters (semicolon instead of comma) or missing headers during loading.
- **Hidden text values:** Isolated entries like "Seventy" or "Too much" turn an entire numeric column into text.
- **Missing values & duplicates:** Decide deliberately between dropping rows, robust **imputation** (e.g., median), or a dedicated category.
- **Audit outliers:** Real extreme case (keep) vs. obvious measurement or entry typo (correct/remove).
- **Feature Engineering:** Construct domain-meaningful new features (e.g., duration in minutes, age or loan brackets).

> **Key Warning (Preview of Lecture 6):** For ML models, always compute imputation statistics (median/mean) **only** on the training split (otherwise *Data Leakage*).
<!-- notes -->
The real-world examples from the loan cleaning notebook ("Seventy", "Too much", income 3,365,000,000,000) resonate well with students because these exact errors show up in real projects.
:::

### Systematic Data and Analysis Pitfalls (Bias Landscape & Core Selection)

Beyond flawed charts and spurious correlations, statistics, psychology, and Data Science document an entire **landscape of systematic biases** that can strike at every stage of the workflow (collection, measurement, analysis, and human interpretation). Figure 16 synthesizes this taxonomy based on the systematic framework of **Harini Suresh and John V. Guttag** [@suresh2021harm] and the **Oxford Catalogue of Bias** [@cebm2017catalogofbias], before we examine six particularly instructive pitfalls for this course in detail (Figure 17):

:::slides-and-book{minutes="2" subtitle="Systematic Weaknesses · Overview" title="The Full Bias Landscape Across the Data Science Workflow"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/en/02-bias-landschaft.drawio.svg" alt="Overview of 20 statistical and cognitive biases across four phases of the Data Science workflow: collection, measurement, analysis, and interpretation" />
<span class="ml-caption">Figure 16: Broad map of typical biases along the Data Science workflow (Own synthesis adapted from H. Suresh &amp; J. V. Guttag [@suresh2021harm] and the Oxford Catalogue of Bias [@cebm2017catalogofbias]; highlighted in green: our 6 detailed examples).</span>
</div>

> **Perspective:** Dozens of biases are documented in the literature [@suresh2021harm]; the key habit is actively hunting for blind spots in *every* phase of a project.
<!-- notes -->
Deliberately present the full breadth of the bias landscape with clear primary sources first (Suresh & Guttag, EAAMO 2021 & Oxford Catalogue of Bias), so students see that the next six are a curated selection for practice (we dive deeper into others like Base-Rate Fallacy and Proxy/Automation Bias in Lectures 6 and 9).
:::

:::slides-and-book{minutes="3" subtitle="Systematic Weaknesses · Core Selection" title="Six High-Impact Data Pitfalls in Detail"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/en/02-bias-uebersicht.drawio.svg" alt="Visual overview of six selected data and analysis pitfalls: Survivorship Bias, Selection Bias, Measurement Bias, Confounding, Simpson's Paradox, and Confirmation Bias or p-Hacking" />
<span class="ml-caption">Figure 17: Six core data and analysis pitfalls in detail (curated for this course; based on Suresh &amp; Guttag [@suresh2021harm], Wald [@wald1980survivorship], and Bickel et al. [@bickel1975sex]).</span>
</div>

> **Core Insight:** The most dangerous errors in data analysis throw no Python exception; they hide inside missing records, sampling flaws, and faulty aggregations.
<!-- notes -->
Highlight the two most famous stories (Survivorship Bias: Wald 1943 bomber bullet holes; Simpson's Paradox: UC Berkeley 1975) and briefly position the other four biases.
:::

Two of these six pitfalls are especially memorable and recur constantly across business, psychology, and medicine:
- **Survivorship Bias (Abraham Wald, 1943):** During World War II, the US Air Force inspected bullet holes on returning bombers to add extra armor to the most frequently hit areas (wings and fuselage). Statistician **Abraham Wald** spotted the logical flaw [@wald1980survivorship]: the sample contained **only aircraft that had made it back alive**. Where almost no bullet holes were recorded (engines and cockpit), planes simply did not survive a hit and were therefore missing from the dataset. The exact same distortion skews studies of successful startups, surviving mutual funds, and clinical trials with high participant dropout rates.
- **Simpson's Paradox (Simpson 1951 / UC Berkeley 1975):** In 1951, **Edward H. Simpson** described the statistical phenomenon in which a relationship reverses completely once data are aggregated across subgroups [@simpson1951paradox]. The most famous case involved the University of California, Berkeley: in 1973, the university faced allegations of systematic gender discrimination because **44% of male** applicants were admitted overall compared with only **35% of female** applicants. Breaking the figures down by individual academic department, **Peter J. Bickel, Eugene A. Hammel, and J. William O'Connell** showed the opposite in *Science* in 1975 [@bickel1975sex]: within departments, women were not disadvantaged and were in fact admitted at a slightly higher weighted average rate. The apparent overall gap arose solely because women applied disproportionately to highly competitive departments with low admission rates for all genders.

:::vertiefung{title="Deep Dive 2: Key Statistical Distributions & What a p-Value Tells You"}
Many statistical procedures and ML loss functions rest on a small set of foundational probability distributions (Figure 18; full formulas are in [Appendix B: Mathematics](/en/appendix-b-mathematics/)):

![Visual comparison of the Normal distribution, discrete Poisson distribution, and right-skewed Exponential distribution](/diagrams/en/02-verteilungen.drawio.svg)

*Figure 18: Normal, Poisson, and Exponential distributions compared visually side by side (Own illustration).*

- **Normal distribution (Gaussian bell curve):** Frequently emerges when many small, independent influences add together (such as human height or measurement noise). Symmetric around its mean $\mu$; roughly 68% of all values lie within $\mu \pm 1\sigma$, and roughly 95% within $\mu \pm 2\sigma$.
- **Poisson distribution:** Models counts of rare, independent events within a fixed interval of time or space (such as hotline calls per minute or server outages per week).
- **Exponential distribution:** Describes the waiting time until the next event occurs (such as time until the next machine failure).
- **Law of Large Numbers:** The larger a random sample $n$, the more reliably the empirical sample mean converges toward the true expected value.

**A brief note on $p$-values in hypothesis testing:** When testing a hypothesis (for example, whether a correlation differs from zero), a statistical test evaluates the **null hypothesis** $H_0$ ("no true effect exists"). The **$p$-value** states *how probable a data pattern at least this extreme would be if $H_0$ were true*. A small $p$-value (such as $p < 0.05$) argues against pure chance, yet it is **not** a measure of practical importance. With very large samples (like our 90,000 Spotify songs!), even a tiny, practically negligible effect becomes highly significant ($p < 0.001$) [@spiegelhalter2019art]. Always inspect **both**: statistical significance **and** practical effect size!
:::

---

## Case Study: 90,000 Songs on Spotify

*Level 2: Applied Practice*

:::slides-only{layout="section" minutes="0.5"}
# Case Study
## Exploratory Data Analysis of 90,000 Spotify Songs
:::

Let us apply all five steps of our Data Science workflow to a real, accessible cross-disciplinary dataset: Maharshi Pandya's public `spotify-tracks-dataset` [@pandya2022spotify] (**114,000 raw rows** and 21 raw columns including `Unnamed: 0`; after removing genre duplicates, **89,741 unique songs** with 20 features), containing metadata such as artist, album, genre, and **popularity** (0 to 100) alongside audio features like `danceability`, `energy`, `loudness`, `tempo` (BPM), `duration_ms`, and `instrumentalness`.

### Steps 1 & 2: Dataset Preview and 4 Testable Hypotheses

A quick look at the first few rows (`df.head()`) immediately makes concrete what we are working with:

| Unnamed: 0 | track_id | artists | track_name | popularity | duration_ms | danceability | energy | track_genre |
|---|---|---|---|---|---|---|---|---|
| 0 | `5SuOikwi...` | Gen Hoshino | Comedy | 73 | 230,666 | 0.676 | 0.461 | acoustic |
| 1 | `4qPNDBW1...` | Ben Woodward | Ghost (Acoustic) | 55 | 149,610 | 0.420 | 0.166 | acoustic |
| 2 | `1iJBSr7s...` | Ingrid Michaelson;ZAYN | To Begin Again | 57 | 210,826 | 0.438 | 0.359 | acoustic |
| 3 | `6lfxq3CG...` | Kina Grannis | Can't Help Falling In Love | 71 | 201,933 | 0.266 | 0.060 | acoustic |

Before inspecting any results, we state **four concrete, falsifiable hypotheses**:
- **Hypothesis 1:** Among the most popular songs (popularity > 95), *Pop* is the most frequent genre.
- **Hypothesis 2:** There is a clear linear relationship between popularity, song length (`duration_ms`), and tempo (`tempo`).
- **Hypothesis 3:** Individual audio features (such as `danceability` or `energy`) correlate strongly with popularity.
- **Hypothesis 4:** There is a strong statistical relationship between `instrumentalness` (proportion without vocals) and `popularity`.

:::slides-only{minutes="3" subtitle="Case Study Spotify · Steps 1 & 2"}
### Dataset Preview & 4 Testable Hypotheses (Spotify)

| artists | track_name | popularity | duration_ms | danceability | track_genre |
|---|---|---|---|---|---|
| Gen Hoshino | Comedy | 73 | 230,666 | 0.676 | acoustic |
| Ben Woodward | Ghost (Acoustic) | 55 | 149,610 | 0.420 | acoustic |
| Ingrid Michaelson;ZAYN | To Begin Again | 57 | 210,826 | 0.438 | acoustic |

- **H1:** *Pop* dominates the top songs (popularity > 95).
- **H2:** Popularity relates clearly to song length and tempo.
- **H3:** Individual audio features explain popularity strongly.
- **H4:** `instrumentalness` and `popularity` share a strong relationship.

> **Dataset Size:** 114,000 raw rows (20 features + `Unnamed: 0`) → after removing genre duplicates, **89,741** unique songs [@pandya2022spotify].
<!-- notes -->
Point out immediately what stands out in this small preview table: `duration_ms` is stored in milliseconds (230,666 ms ≈ 3.8 min), and multiple artists are semicolon-delimited (`Ingrid Michaelson;ZAYN`).
:::

### Step 3: Descriptive Analysis (`df.describe()`), Data Cleaning & Feature Engineering

The compact Python snippet below shows how we load the data with `pandas`, followed by the original output of `df_spotify.describe(include="all")` (Figure 19):

```python
import pandas as pd

# 1. Load raw data & generate a statistical overview
df = pd.read_csv("spotify_tracks.csv")
print(df.describe(include="all"))

# 2. Data cleaning: remove technical index column, missing values & duplicates
df = df.drop(columns=["Unnamed: 0"], errors="ignore")
df = df.dropna(subset=["artists", "track_name"])
df = df.drop_duplicates(subset=["track_id"])

# 3. Feature engineering: milliseconds -> readable minutes
df["duration_min"] = df["duration_ms"] / 60_000
```

:::slides-and-book{minutes="3" subtitle="Case Study Spotify · Step 3" title="Descriptive Analysis: What df.describe() Exposes Immediately"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/02-orig-spotify-describe.png" alt="Original output of df_spotify.describe(include='all') from the Spotify notebook showing 114,000 rows, a missing value in artists, Unnamed: 0, popularity min=0, and duration_ms max=5.237 million" style="background:#ffffff;padding:4px;" />
<span class="ml-caption">Figure 19: Actual output of <code>df_spotify.describe(include="all")</code> from the Spotify notebook [@pandya2022spotify].</span>
</div>

> **Four Immediate Findings:** (1) Redundant `Unnamed: 0` column; (2) `artists` has 113,999 instead of 114,000 rows (missing value); (3) `track_name` counts only 73,608 unique titles (duplicate signal; checking `track_id` reveals 24,259 genre duplicates); (4) `duration_ms` spans 0 ms to 5.24M ms (87 minutes!).
<!-- notes -->
Point out all four real data issues directly in the table! Without this single `describe()` call, we would have fed duplicates, missing values, and 0-second tracks straight into a model unnoticed.
:::

### Step 4: Testing One Hypothesis in Detail (Plot + Statistical Test)

How do you test and refute a hypothesis rigorously? Let us walk through **Hypotheses 3 & 4** (*"Strong relationship between individual audio features, especially `instrumentalness`, and `popularity`"*) step by step:

1. **Formulate hypotheses formally:**
   - Null hypothesis $H_0$: There is no linear relationship between `instrumentalness` and `popularity` (correlation coefficient $\rho = 0$).
   - Alternative hypothesis $H_1$: A substantial linear relationship exists. For our practical question, we set a minimum effect size of $|r| \ge 0.30$ upfront to count as "substantial."
2. **Inspect visually (Plot):** Figure 20 from the Spotify notebook displays the ten numerical features most strongly correlated with `popularity` (five positive on the left, five negative on the right). Not a single feature even reaches $|r| = 0.10$!
3. **Run the statistical test:** For `instrumentalness`, the correlation coefficient is **$r = -0.0951$**. The coefficient of determination is only $r^2 \approx 0.009$, meaning `instrumentalness` explains less than **1%** of the variance in popularity. Even so, a standard significance test for the correlation coefficient ($t = r \sqrt{\frac{n-2}{1-r^2}}$ at $n = 89{,}741$) yields $t \approx -28.6$ and $p < 0.0001$.
4. **Crucial takeaway:** Because of the massive sample size ($n = 89{,}741$), the tiny $p$-value confirms that this very weak negative tendency is not mere sampling noise; **in practical terms, however, the effect size ($r = -0.0951$, $r^2 < 1\%$) is tiny.** Our original hypothesis of a *strong* relationship (H4) is therefore clearly **refuted**!

:::slides-and-book{minutes="4" subtitle="Case Study Spotify · Step 4 (Hypothesis Testing)" title="Hypothesis Testing in Detail: Plot + Statistical Test (H3 & H4)"}
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/02-orig-spotify-h3.png" alt="Bar chart of the 10 audio features most strongly correlated with popularity in the Spotify dataset: loudness +0.05 down to instrumentalness -0.095" style="background:#ffffff;padding:4px;" />
<span><strong>Figure 20 (Real notebook plot, H3 &amp; H4):</strong> All 10 strongest single-feature correlations stay below |<em>r</em>| = 0.10 [@pandya2022spotify].</span>
</div>
<div class="ml-card">
<strong>Tested hypothesis (H4):</strong> <em>Purely instrumental tracks (<code>instrumentalness</code>) relate strongly to popularity.</em>
<ul>
<li><strong>1. Test setup:</strong> <em>H</em><sub>0</sub>: <em>ρ</em> = 0 vs. practically meaningful effect (|<em>r</em>| ≥ 0.30).</li>
<li><strong>2. Measurement:</strong> Correlation coefficient <em>r</em> = −0.0951 (<em>r</em><sup>2</sup> &lt; 1% explained variance).</li>
<li><strong>3. Stat. test (<em>n</em> = 89,741):</strong> <em>t</em> ≈ −28.6, <em>p</em> &lt; 0.0001 (significant due to huge <em>n</em>).</li>
<li><strong>4. Verdict:</strong> Minimal practical effect → H4 <strong>refuted</strong>!</li>
</ul>
</div>
</div>

> **Key Statistics Lesson:** On large datasets, almost any tiny effect becomes "statistically significant" (*p* < 0.05); what matters is always the **effect size**!
<!-- notes -->
This slide gives students a concrete template for defining, plotting, and testing a hypothesis while distinguishing statistical significance (p-value) from practical relevance (effect size r / r²).
:::

### Step 5: Results Across All 4 Hypotheses and Which Factors Interact

The other two actual plots from the Spotify notebook immediately reinforce this picture (Figures 21a and 21b):

<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/02-orig-spotify-h1.png" alt="Bar chart of genre distribution for Spotify songs with popularity above 95: Pop, Latino, and Latin tie at the top with 4 songs each" />
<span><strong>Figure 21a (Hypothesis 1, popularity &gt; 95):</strong> <em>Pop</em> ties at 4 songs with <em>Latino</em> and <em>Latin</em> (4 each), followed by <em>Reggae</em>, <em>Dance</em>, and <em>Reggaeton</em> (3 each) [@pandya2022spotify].</span>
</div>
<div class="ml-img-card">
<img src="/figures/02-orig-spotify-h2.png" alt="Correlation heatmap between popularity, duration_ms, and tempo in the Spotify dataset showing values of -0.01 and +0.01" />
<span><strong>Figure 21b (Hypothesis 2, heatmap):</strong> Correlation between <code>popularity</code> and <code>duration_ms</code> is −0.01, and with <code>tempo</code> is +0.01 (no linear relationship) [@pandya2022spotify].</span>
</div>
</div>

| Hypothesis | Empirical Finding in the Spotify Dataset | Verdict |
|---|---|---|
| **H1:** *Pop* dominates top songs (> 95) | *Pop* (4) shares first place equally with *Latino* (4) and *Latin* (4), followed by *Reggae*, *Dance*, and *Reggaeton* (3 each). | **Partially confirmed** |
| **H2:** Popularity relates to length & tempo | Correlation with `duration_ms`: $-0.01$; with `tempo`: $+0.01$ (near zero). | **Refuted** |
| **H3:** Single audio features explain popularity strongly | Even the strongest individual features (`loudness` $+0.05$, `explicit` $+0.04$) remain minimal. | **Refuted** |
| **H4:** Strong link between `instrumentalness` and `popularity` | Correlation $r = -0.0951$ ($r^2 < 1\%$); practically very weak despite tiny $p$-value. | **Refuted** |

**So do the dataset's attributes fail to explain what makes a song popular?**
Looked at one by one and purely linearly, they explain almost nothing (every correlation coefficient lies below $0.10$, meaning under **1%** explained variance $r^2$ each). Even if you feed all roughly 15 audio attributes together into a simple linear regression ([Lecture 04](/en/04-supervised-learning-regression/)), explanatory power (as a rough illustrative order of magnitude) typically stays around **5 to 10%**, because a purely linear model misses interactions between features (Figure 22).

In practice, the attributes in this dataset only take effect through **nonlinear combinations (context-dependent patterns)**:
- **Pattern A (Mainstream interplay):** Only when **five attributes align simultaneously** (for instance, `track_genre` in Pop/Dance/Latin + `danceability` > 0.65 + `loudness` > −6 dB + `instrumentalness` < 0.05 + duration roughly 2.5 to 3.5 minutes) does the chance of high popularity rise noticeably above average.
- **Pattern B (Opposite effects across genres):** Low `energy` combined with high `acousticness` characterizes hit tracks in *Acoustic* or *Folk*, yet drags popularity sharply downward in *EDM* or *Club*. In a global linear correlation across all 90,000 songs, those opposing effects mathematically cancel out to nearly zero!

That is precisely why, after Exploratory Data Analysis, we turn to **nonlinear Machine Learning models** such as decision trees and ensembles ([Lecture 05](/en/05-supervised-learning-classification/)) or neural networks ([Lecture 07](/en/07-neural-networks/)) that learn such multi-step feature combinations systematically from data.

:::slides-only{minutes="2" subtitle="Case Study Spotify · Step 5 (Overview)"}
### Summary of All 4 Hypotheses: What Do Single Features Say?
- **H1 (Pop in top songs > 95):** *Partially confirmed* (Pop, Latino & Latin tie at 4 songs each).
- **H2 (Length & tempo):** *Refuted* (correlation −0.01 and +0.01).
- **H3 & H4 (Audio features / instrumentalness):** *Refuted* (all single-feature correlations |*r*| < 0.10, so *r*<sup>2</sup> < 1%).
- **Interim conclusion:** Taken individually and linearly, a single audio feature explains almost none of popularity.

> **Next Question:** How does the picture change when we combine multiple features nonlinearly?
<!-- notes -->
Summarize all four hypotheses concisely and transition straight to the next slide, which shows how many features together and which nonlinear patterns explain popularity.
:::

:::slides-and-book{minutes="3" subtitle="Case Study Spotify · Patterns & Combinations" title="How Many Features Together Explain Popularity (Patterns in Detail)"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/en/02-spotify-kombination.drawio.svg" alt="Comparison of explanatory power on Spotify: 1 linear feature under 1 percent, all ~15 linear features roughly 5 to 10 percent, nonlinear Audio by Genre combinations significantly higher, with Patterns A and B on the right" />
<span class="ml-caption">Figure 22: Why single-feature correlations fail and only nonlinear combinations of audio features and genre yield meaningful patterns in the Spotify dataset (Own illustration).</span>
</div>

> **Bridge to Parts II & III:** Where simple linear statistics hit their ceiling, decision trees (Lecture 5) and neural networks (Lecture 7) specifically learn these multi-dimensional combinations.
<!-- notes -->
Walk through the three tiers on the left (1 feature < 1%, ~15 linear features ~5–10%, nonlinear combinations markedly higher). On the right, use Pattern A (5 interlocking features) and Pattern B (low energy + high acousticness helps in Acoustic, hurts in EDM → cancels out linearly!) to make concrete why we need trees and Deep Learning later.
:::

#### Deep-Dive Analysis in the Book: Sign Cancellation and Model Tiers Compared

Figure 23 breaks this central finding down further from two angles. **On the left**, you see visually why the global linear correlation across all 89,741 songs sits near zero. In *Acoustic / Folk*, lower `energy` goes hand in hand with higher popularity (downward green trend), whereas in *EDM / Dance*, the reverse holds and higher `energy` boosts popularity (upward teal trend). When global linear statistics fits a single straight line across both groups combined (dashed line), **the opposing effects nearly cancel out completely** ($r \approx 0.00$), a pattern closely related to *Simpson's Paradox*! **On the right**, the progression shows how explained variance ($R^2$) grows step by step as a model is allowed to use more attributes and interactions:

![Detailed Spotify analysis: on the left, sign cancellation between Acoustic/Folk (negative trend) and EDM/Dance (positive trend) for energy vs. popularity with a nearly flat global line; on the right, four-tier progression of explained variance R² from 1 feature through 5 and 15 linear features to nonlinear Audio by Genre interactions](/diagrams/en/02-spotify-muster-analyse.drawio.svg)

*Figure 23: Detailed analysis of Spotify feature combinations: sign cancellation across genres (left) and stepwise growth in explained variance $R^2$ (right; Own illustration).*

The four analysis tiers compare systematically as follows:

| Analysis Tier | Features Used | Model Type & Course Chapter | Explanatory Power ($R^2$, rough illustrative scale) | What the Model Captures (and Misses) |
|---|---|---|---|---|
| **Tier 1** | 1 single audio feature (e.g., `instrumentalness`) | Simple linear correlation (Lecture 2) | **< 1%** ($r^2 \le 0.009$, measured) | Only one isolated global trend; blind to all other properties. |
| **Tier 2** | Top 5 audio features (without `track_genre`) | Multiple linear regression (Lecture 4) | **~3%** *(illustrative)* | Sums individual linear effects, but misses every interaction. |
| **Tier 3** | All ~15 audio features combined | Multiple linear regression (Lecture 4) | **~5–10%** *(illustrative)* | Combines all numerical columns additively, yet fails on opposing genre trends (left). |
| **Tier 4** | Audio features **×** `track_genre` (interactions) | Decision trees / ensembles (Lecture 5) & neural networks (Lecture 7) | **Substantially higher** *(illustrative)* | Learns context-dependent if-then combinations (e.g., *Pattern A* & *Pattern B*); an unpredictable remainder (chance / musical taste) still remains. |

*Note: Figures in Tiers 2 to 4 serve as rough illustrative orders of magnitude; the measured single-feature correlations in Tier 1 come directly from the Spotify evaluation above.*

> **Companion `uv` & Colab Notebook (Hands-on EDA):** Reproduce the complete data cleaning, correlation analysis, and hypothesis testing of the Spotify case study yourself in the exercise notebook ([`02_spotify_eda.ipynb`](/notebooks/en/exercises/02_spotify_eda.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/exercises/02_spotify_eda.ipynb)) and compare your work with the reference solution ([`02_spotify_eda_solution.ipynb`](/notebooks/en/solutions/02_spotify_eda_solution.ipynb) · [Solution in Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/solutions/02_spotify_eda_solution.ipynb)). Locally, run `uv sync && uv run jupyter lab` in the project directory.

*(Self-study note: A second end-to-end reference case study on the **Titanic dataset**, bridging multivariate Data Science exploration and feature engineering all the way to the Machine Learning models of Part II, is available in [Appendix E1: Titanic Case Study End-to-End](/en/appendix-e1-titanic-end-to-end/).)*

---

## Summary

*Levels 1 to 2: Practical Takeaways*

:::slides-only{layout="section" minutes="0.5"}
# Summary & Outlook
## Practical Checklist, Causal Inference & Preview of Lecture 03
:::

### Practical Checklist: 5 Questions for Every Data Analysis

1. **Is my question falsifiable?** Do I know upfront what outcome would refute my hypothesis?
2. **Who or what is missing from the data?** Have I checked for *Survivorship Bias*, *Selection Bias*, and duplicates?
3. **Have I plotted the data?** Am I avoiding blind trust in `mean`, `std`, and correlation coefficients (*Anscombe's Quartet*)?
4. **Are my axes and scales consistent?** Do bar charts start at 0, and do pie charts sum to exactly 100%?
5. **Have I checked effect size and subgroups?** Am I distinguishing the $p$-value from practical relevance, and have I checked for *confounders* and *Simpson's Paradox*?

:::slides-only{minutes="2" subtitle="Summary · Practical Checklist"}
### 5 Questions for Every Data Analysis
1. **Is my question falsifiable?** Do I know upfront what refutes my hypothesis?
2. **Who or what is missing?** Have I checked for *Survivorship Bias*, *Selection Bias*, and duplicates?
3. **Have I plotted the data?** Never rely blindly on `mean`, `std`, or $r$ (*Anscombe's Quartet*).
4. **Are axes & scales sound?** Bars start at 0, pie charts sum to exactly 100%.
5. **Effect size & subgroups checked?** $p$-value ≠ relevance; always check for *confounders* & *Simpson's Paradox*.

> **Compass:** Good data work refutes flawed assumptions early, before they flow into expensive models.
<!-- notes -->
Close with the five checklist questions as a compact takeaway anchor, then transition to the outlook slide for Lecture 03.
:::

---

## Outlook

*Beyond Lecture Level & Preview of Next Week*

Two research and engineering areas build directly on this lecture. First, **Causal Inference** supplies the methodology to move from mere correlations to genuine cause-and-effect claims: via randomized controlled experiments (**A/B tests**), natural experiments, and graphical causal models (**Directed Acyclic Graphs, DAGs**) [@pearl2009causality] that let analysts control systematically for confounders. Second, modern data engineering is evolving quickly: instead of heavyweight compute clusters, columnar tools such as **DuckDB** or **Polars** now process millions of rows on a single laptop in fractions of a second, while organizations increasingly unify structured tables and unstructured raw data inside **lakehouse architectures**.

In [Lecture 03 (Unsupervised Learning: Patterns, Anomalies & Embeddings)](/en/03-unsupervised-learning/), we take the first major step from human data analysis to Machine Learning: everything you hunted for manually in plots today (groups, outliers, and similarities) is handed over next week for the first time to an **algorithm working on its own**, with no target labels given at all.

:::slides-only{minutes="3" subtitle="Outlook & Preview of Lecture 3"}
### Outlook & Next Week (Lecture 3)
<div class="ml-cols">
<div class="ml-card">
<strong>Beyond Lecture Level</strong>
<ul>
<li><strong>Causal Inference:</strong> Randomized A/B tests &amp; causal graphs (DAGs) [@pearl2009causality] separate true causes from confounders.</li>
<li><strong>Modern data tools:</strong> DuckDB, Polars &amp; lakehouse architectures accelerate analyses dramatically.</li>
<li><strong>Reference appendices:</strong> Python starter in <em>Appendix A</em> &amp; end-to-end Titanic case study in <em>Appendix E1</em>.</li>
</ul>
</div>
<div class="ml-card">
<strong>Next Week: Unsupervised Learning</strong>
<ul>
<li><strong>From human to machine:</strong> Algorithms discover patterns on their own for the first time, without target labels <em>y</em>.</li>
<li><strong>Anomaly Detection:</strong> Isolation Forest flags outliers automatically.</li>
<li><strong>Clustering:</strong> K-Means groups similar cases (e.g., customer segments).</li>
<li><strong>Embeddings:</strong> How Spotify turns 100M songs into comparable vectors in space!</li>
</ul>
</div>
</div>

> **Next Week (Lecture 3):** What we searched for manually in plots today, the machine discovers on its own for the first time.
<!-- notes -->
Tie the narrative together cleanly: in Lecture 2, the human was the pattern finder; starting in Lecture 3 (Unsupervised Learning), the machine takes over discovering patterns, outliers, and similarities for the first time.
:::

---

## Self-Test and Exercises

*Levels 1 to 3: Comprehension, Application & Critical Analysis*

Check your understanding across three levels of difficulty:

**Level 1 (Comprehension):**

1. Explain in your own words what Drew Conway calls the **"Danger Zone!"** [@conway2010venn] and why this risk remains acute despite (or precisely because of) modern LLMs.
2. What is the difference between a **pure spurious correlation** (cheese consumption vs. bedsheets) and a **confounder** (ice cream vs. drowning)?
3. Why is the **median** usually more informative than the **mean** for income or housing price data?

**Level 2 (Application):**

4. Open the interactive Marimo experiment (`02_eda_outliers_correlation.py`) in the *In Detail* section. In Tab 1, set the outlier to €45,000 (and to €0 for comparison): how strongly do the mean and median change? Then in Tab 2, drag the orange-highlighted point in Dataset III down onto the line formed by the other points: what value does the correlation coefficient $r$ reach?
5. Work through the Spotify EDA exercise notebook ([`02_spotify_eda.ipynb`](/notebooks/en/exercises/02_spotify_eda.ipynb)) and also determine which chart type you would pick for: (a) distribution of exam grades, (b) relationship between advertising budget and revenue, (c) comparison of sleep duration across three degree programs.

**Level 3 (Deep Dive & Critical Analysis):**

6. An online retailer observes that customers who pay for premium shipping spend twice as much on average as standard customers ($p < 0.001$ at $n =$ 50,000). Management proposes making premium shipping free for everyone to double revenue. Which **two** systematic reasoning errors could underlie this proposal, and how would you test the idea cleanly with a **Build–Measure–Learn MVP**?

:::vertiefung{title="Solution Hints for the Self-Test (all 6 exercises)"}
1. **Danger Zone (Drew Conway):** It sits at the intersection of programming skills and domain knowledge *without* statistical understanding [@conway2010venn]. Because LLMs now produce runnable code in seconds, the barrier to technically working yet statistically flawed analyses (spurious correlations, p-hacking, overlooked biases) is lower than ever.
2. **Spurious correlation vs. confounder:** In a pure spurious correlation, two completely unrelated variables track each other purely by chance. With a confounder, a hidden third variable (such as summer temperature) genuinely drives both variables without either causing the other.
3. **Median vs. Mean:** Income and real estate prices are heavily right-skewed; a handful of extreme values pull the mean upward, whereas the median marks the exact middle and remains robust.
4. **Marimo experiment:** In Tab 1, setting the outlier to €45,000 makes the mean jump from €3,510 to €4,870 (+€1,360), while the median stays steady at €3,480 (at €0, the mean drops to €3,370 while the median nudges down only slightly to €3,425). In Tab 2 (Anscombe III), pulling the outlier downward by roughly −4.0 raises the correlation coefficient $r$ from 0.816 to nearly 1.000!
5. **Plot selection & notebook:** (a) Histogram or boxplot, (b) scatter plot, (c) grouped boxplot or violin plot; the executed metrics and plots for the Spotify EDA are in [`02_spotify_eda_solution.ipynb`](/notebooks/en/solutions/02_spotify_eda_solution.ipynb).
6. **Online-shop scenario:** (1) *Self-selection / reverse causality* (heavy buyers opt into premium shipping; shipping does not *cause* larger baskets) and (2) *confounder* (such as household income). *MVP test:* Run a randomized A/B test (a small random sample receives free premium shipping vs. a control group) and compare net revenue minus shipping costs.
:::

---

## References and Further Reading

### References

<!-- bibliography -->

### Annotated Reading Recommendations & Further Links

#### Annotated Reading Recommendations
- **Foundations & guiding vision:** *Donoho (2017)* [@donoho2017fifty] offers the clearest historical and methodological overview of what makes Data Science a distinct science; *Conway (2010)* [@conway2010venn] captures its interdisciplinarity in the Venn diagram; *Tukey (1977)* [@tukey1977eda] established Exploratory Data Analysis as a discipline in its own right; *Spiegelhalter (2019)* [@spiegelhalter2019art] explains statistical thinking, uncertainty, and hypothesis testing without unnecessary formula bloat for readers across all fields.
- **Textbook anchor & workflows:** *James, Witten, Hastie, Tibshirani & Taylor (2023, ISLP)* [@james2023islp] is available as a free PDF at [statlearning.com](https://www.statlearning.com/) and covers **Data Science, statistics, and classical Machine Learning (including clustering and Deep Learning foundations)** with strong Python examples; for modern Generative AI, LLMs, and Agentic AI (Part IV), we draw on primary research papers starting in Week 10. For structured workflows and iterative hypothesis testing: Harvard *CS109* (*Blitzstein & Pfister* [@blitzstein2013cs109]; *Protopapas, Rader & Tanner* [@protopapas2019cs109]) and *Eric Ries* (*The Lean Startup* [@ries2011lean]).
- **Classics on visualization, data quality, biases & causality:** *Wang & Strong (1996)* [@wang1996dataquality] & *Rohweder et al. / DGIQ (2015)* [@rohweder2015dgiq] (15 data quality dimensions), *Anscombe (1973)* [@anscombe1973graphs] (only five pages long, essential reading on why plots matter), *Cleveland & McGill (1984)* [@cleveland1984graphical] (why bars outperform pie charts), *Huff (1954)* [@huff1954lie] (*How to Lie with Statistics*), *Snow (1855)* [@snow1855cholera] & *Gilbert (1958)* [@gilbert1958pioneer], *Minard (1869)* [@minard1869carte] & *Tufte (1983)* [@tufte1983visual], *Wald (1943/1980)* [@wald1980survivorship] (Survivorship Bias), *Simpson (1951)* [@simpson1951paradox] & *Bickel, Hammel & O'Connell (1975)* [@bickel1975sex] (Simpson's Paradox), *Suresh & Guttag (2021)* [@suresh2021harm] & *Oxford Catalogue of Bias* [@cebm2017catalogofbias], *Vigen (2015)* [@vigen2015spurious], and *Pearl (2009)* [@pearl2009causality] on causal inference.

#### Further Links

- [An Introduction to Statistical Learning (ISLP, free e-book & Python labs)](https://www.statlearning.com/): Official textbook site by James, Witten, Hastie, Tibshirani & Taylor.
- [From Data to Viz](https://www.data-to-viz.com/): Interactive decision tree for picking the right chart type, including warnings about common visual pitfalls.
- [Spurious Correlations (Tyler Vigen)](https://www.tylervigen.com/spurious-correlations): Memorable collection of absurd spurious correlations to sharpen critical thinking.
- [Seaborn Plot Gallery](https://seaborn.pydata.org/examples/index.html): Copy-ready Python examples for histograms, boxplots, violin plots, scatter plots, and heatmaps.
- [Appendix A: Python, Notebooks & Marimo](/en/appendix-a-python-marimo/): Compact starter guide for anyone wanting step-by-step practice with `pandas` and notebooks.
