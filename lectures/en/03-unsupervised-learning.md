---
id: "03"
order: 3
act: 1
title: "Unsupervised Learning"
subtitle: "Patterns, Anomalies & Embeddings"
leitfrage: "How does the machine, for the first time, autonomously discover patterns, anomalies, groups, and similarities without anyone providing the right answer?"
duration: "90 min"
hasSlides: true
status: "ready"
---

## Overview and Relevance

*Level 1: Getting Started*

In [Lecture 02](/en/02-data-science-fundamentals/), all the detective work still rested with the human analyst: you cleaned raw data, checked summary statistics, designed charts, and formulated and tested hypotheses by hand. Once a dataset no longer has fifteen columns and a few thousand rows, however, and instead contains one hundred million songs, millions of daily credit card transactions, or thousands of high-resolution sensor readings, purely manual exploration hits a hard wall. Nobody can listen to one hundred million tracks and sort them into moods by hand, and no bank can maintain labeled training examples in advance for every conceivable new fraud scheme.

That threshold is where **Unsupervised Learning** begins. For the first time in this course, the **algorithm itself** takes over the search for hidden structure in the data, **without predefined target values (labels $y$)**. You pass only the observed features $X$ to the method and pose a structural question: *Which observations resemble each other closely enough to form a group? Which individual data points stand completely apart from the rest? And how can complex objects such as songs, shopping baskets, or texts be represented as points in space so that mathematical proximity reflects semantic similarity?*

You encounter unsupervised methods in everyday life almost every hour:
- **Music and media recommendations:** When Spotify's *Discover Weekly* recommends tracks every Monday that match your study or running mood, even though no human editor ever tagged those songs together, the system relies on **embeddings** and **clustering** trained on millions of public playlists [@chen2018spotify; @barkan2016item2vec].
- **Fraud and fault detection:** When your bank immediately blocks an unusual card charge at 3:14 a.m. from a foreign country, an **anomaly detection** model has often flagged a sharp deviation from normal spending patterns without ever having seen that exact fraud case before [@liu2008isolation].
- **Smartphone photo libraries:** Your photo gallery automatically groups thousands of pictures by the same faces or locations before you type a single name. The algorithm discovers the groups; assigning human names (*"Grandma"*, *"Lisbon Trip"*) remains up to you.
- **E-commerce and shopping baskets:** Prompts such as *"Customers who bought this item also bought..."* historically grew out of unsupervised **association rule learning** over millions of sales receipts [@agrawal1993association].
- **Automated advertising and behavioral profiles on the web:** The exact same grouping logic operates behind the scenes in digital advertising, sorting internet users into granular audience segments based on browsing and purchase traces without their knowledge [@keegan2023xandr].

:::slides-only{minutes="3" subtitle="Motivation & Everyday Relevance"}
### From Human to Machine: Unsupervised Learning in Daily Life
- **Bridge from Lecture 02:** There, *humans* searched for patterns by hand; starting today, the **algorithm searches autonomously** without target labels ($y$).
- **Where unsupervised methods show up every day:**
  - **Spotify & streaming:** Groups > 100M songs by listening moods instead of rigid genres [@chen2018spotify].
  - **Banking & IT security:** Flags unusual transactions or intrusions as *anomalies* [@liu2008isolation].
  - **Smartphone photos:** Groups faces together before you enter a single name.
  - **E-commerce & ad tech:** Mines shopping baskets [@agrawal1993association] and builds automated user segments [@keegan2023xandr].

> **Core Idea:** Unsupervised learning autonomously compresses unlabeled raw data into groups, outliers, and neighborhoods; interpretation stays with humans.
<!-- notes -->
Mark the transition from Lecture 02 to Lecture 03 clearly: in Lecture 02 we read plots as humans; today we hand raw data without a right answer (no y) to the computer for the first time and let it uncover structure. The smartphone photo example makes "without labels" immediately tangible: the app recognizes that 80 photos show the same face, yet does not know the person's name.
:::

### Societal Reality Check: The Xandr Dataset and Your Privacy

A widely discussed June 2023 investigation by data journalists **Jon Keegan and Joel Eastwood** at *The Markup* [@keegan2023xandr] showed how powerful, and how sensitive, automated segmentation is in practice:
- **What exactly happens to your data?** As you browse, search, stream, or shop every day, tracking pixels, advertising IDs, and commercial data brokers (such as *Nielsen Marketing Cloud / eXelate*) continuously collect seemingly harmless individual traces: visited websites, search terms, app usage times, locations, and card purchases. Automated rules, similarity models (*lookalike audiences*), and clustering algorithms quietly bundle people with comparable behavioral patterns into marketable buyer profiles.
- **What did the investigation uncover?** Inside a publicly accessible internal segment table belonging to Microsoft's advertising platform **Xandr**, the journalists discovered more than **650,000 purchasable audience segments** (Figure 1 shows an original excerpt). Alongside mundane interests such as car brands or browser preferences, they found highly sensitive categories including *"Heavy Purchasers of Pregnancy Tests"*, propensity for depression, chronic medical conditions, ethnicity, religion, and acute financial distress [@keegan2023xandr].
- **Why is that dangerous?** Such profiles are auctioned off to the highest bidder within milliseconds in *Real-Time Bidding* ad auctions, without affected individuals knowing about the labels or being able to correct erroneous classifications. That opens the door to targeted exploitation of human vulnerability, such as predatory short-term loans during financial hardship, gambling ads aimed at people prone to addiction, unnoticed price discrimination, or political microtargeting.

Back in December 2009, then-Google CEO **Eric Schmidt** summed up a stance on search-engine privacy in the CNBC documentary *Inside the Mind of Google* that continues to draw sharp criticism from privacy advocates: *"If you have something that you don't want anyone to know, maybe you shouldn't be doing it in the first place."* [@schmidt2009privacy] Civil liberties organizations such as the *Electronic Frontier Foundation (EFF)* countered that privacy is not a shield for wrongdoing, but a fundamental right that protects individuals against asymmetric power and unwanted profiling; we examine this issue systematically in [Lecture 09 (Explainable AI, Bias, Fairness & AI Regulation)](/en/09-explainable-ai-fairness/).

:::slides-and-book{minutes="3" subtitle="Society & Data Privacy" title="Web Audience Profiling: The Xandr Case (2023)"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/figures/03-orig-xandr-segmente.png" alt="Cropped and enlarged excerpt from the leaked Xandr segment table showing columns Data Provider Name, Segment ID, and detailed audience labels from Nielsen Marketing Cloud" style="background:#ffffff;padding:2px;" />
<span><strong>Figure 1:</strong> Xandr segment list (J. Keegan &amp; J. Eastwood, <em>The Markup</em>, § 51 German Copyright Act / UrhG [@keegan2023xandr]): over 650,000 segments.</span>
</div>
<div class="ml-card">
<ul>
<li><strong>Profiling:</strong> Trackers, apps &amp; data brokers (<em>Nielsen/eXelate</em>) bundle browsing, location, and purchase traces into purchasable profiles.</li>
<li><strong>Risk:</strong> <strong>650,000 segments</strong> (<em>pregnancy tests, depression, illness, financial distress</em> [@keegan2023xandr]) auctioned in real time (Lecture 09).</li>
<li><strong>Contrast (E. Schmidt):</strong> <em>"If you have something that you don't want anyone to know..."</em> [@schmidt2009privacy] vs. privacy as a right.</li>
</ul>
</div>
</div>

> **Key Takeaway:** The same grouping logic that improves recommendations can infer intimate vulnerabilities from casual everyday traces and exploit them commercially.
<!-- notes -->
Show the original table across the full slide width at the top (so the Segment Name column is clearly legible). In the combined card below, first trace the data flow (trackers → data brokers → segment ID) and then state plainly why this is dangerous: someone labeled as "depression-prone" or "heavily indebted" can be targeted in real-time ad auctions with manipulative or predatory offers.
:::

After completing this third chapter, you will be able to:
1. Clearly distinguish **Unsupervised Learning** from Supervised Learning and Reinforcement Learning, and name its four main tasks.
2. Justify mathematically and visually why **feature scaling (standardization)** is mandatory before almost every distance-based method.
3. Explain the **K-Means algorithm** step by step, evaluate it with the **elbow method** and **silhouette score**, and weigh its geometric limits against **DBSCAN**.
4. Detect outliers with **Isolation Forest**, critically examine the role of the `contamination` parameter, and interpret **dimensionality reduction (PCA, t-SNE, UMAP)** as well as **embeddings** properly.
5. Evaluate **association rules** using *support*, *confidence*, and *lift*, and trace the four-stage **Spotify recommendation pipeline** as a scalable end-to-end system.

---

## Quick Introduction

*Level 1: Getting Started*

:::slides-only{layout="section" minutes="0.5"}
# Quick Introduction
## Learning Paradigms & Similarity as Geometric Distance
:::

### Where Does Unsupervised Learning Sit on the Machine Learning Map?

In [Lecture 01](/en/01-introduction-and-overview/), you encountered the guiding thesis of this course: *Machine Learning compresses data so that genuine structure is preserved and random noise is discarded* [@schmidhuber2009compression; @domingos2012]. Within Machine Learning, textbooks such as *An Introduction to Statistical Learning (ISLP)* [@james2023islp] distinguish three major learning paradigms according to the feedback signal available to the algorithm during training:

1. **Unsupervised Learning (this week's focus):** The dataset consists solely of input features $X = \{x_1, x_2, \dots, x_n\}$. There is **no** column $y$ containing the "right answer" and no reward signal. The model autonomously searches for compression through groups, density, neighborhoods, or co-occurrence frequencies.
2. **Supervised Learning ([Lecture 04](/en/04-supervised-learning-regression/) through [Lecture 09](/en/09-explainable-ai-fairness/)):** Each example $x_i$ comes paired with a known target value $y_i$, such as an actual sale price or a clinician-confirmed *diseased / healthy* diagnosis. The algorithm learns a predictive function $f(X) \approx y$.
3. **Reinforcement Learning ([Lecture 13](/en/13-reinforcement-learning/)):** An agent makes sequential decisions in an environment (for instance, playing Go or post-training large language models) and optimizes its policy using delayed rewards.

Within Unsupervised Learning, four closely related core tasks recur across research and industry practice, summarized in Figure 2:

:::slides-and-book{minutes="3" subtitle="Context & Overview" title="The Three ML Paradigms & Four Tasks of Unsupervised Learning"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/03-unsupervised-ueberblick.drawio.svg" alt="Overview of the three Machine Learning paradigms at the top highlighting Unsupervised Learning without target labels y, and below it the four core tasks A Clustering, B Anomaly Detection, C Projection and Embeddings, and D Association Rules" />
<span class="ml-caption">Figure 2: Position of Unsupervised Learning (top left) and its four practical core questions in Lecture 03.</span>
</div>

> **Key Takeaway:** Without a target variable $y$, an algorithm cannot "prove" anything; it structures and compresses data using a mathematical measure of **similarity**.
<!-- notes -->
Briefly recall the three paradigms from Lecture 01 at the top (today only X, no y; starting next week in Part II, y enters the picture; in Lecture 13, rewards). Preview the four pillars of today's lecture below: groups (clustering), outliers (anomaly detection), compact coordinates (dimensionality reduction & embeddings), and co-purchased baskets (association rules).
:::

### The Core Principle: Similarity as Geometric Distance

How can a computer without human background knowledge decide whether two loan applications, two grocery shoppers, or two songs are "similar"? The simple core idea behind almost every method is: **we treat each row of a data table as a point in a geometric space and measure the distance between points.**

If you measure two numerical features for each loan application, say monthly income $x_{i,1}$ and requested loan amount $x_{i,2}$, then every application has exact coordinates $(x_{i,1}, x_{i,2})$ on a two-dimensional plane. Add a third feature such as age, and the points sit in three-dimensional space; with 128 features, they live in a 128-dimensional space. Even though we can no longer picture more than three dimensions visually, the distance formula remains the Pythagorean theorem. The **Euclidean distance** between two data points $x_i$ and $x_l$ across $p$ features is:

$$d(x_i, x_l) = \sqrt{\sum_{j=1}^{p} (x_{i,j} - x_{l,j})^2}$$

Small distance mathematically means "high similarity," while large distance means "low similarity." Yet hidden inside this seemingly innocent sum lies the most consequential pitfall in all of Unsupervised Learning: **the formula knows nothing about measurement units.** It simply squares and adds bare numbers. What happens when one column is measured in euros up to 80,000 while the second column is recorded in thousands of euros (or years of age) ranging only from 10 to 300? We test that exact effect on real data in the opening step of the detailed section.

:::slides-only{minutes="3" subtitle="Core Principle"}
### Similarity Means Distance in Feature Space
- **Every table row becomes a point:** With $p$ numerical features, each observation $x_i = (x_{i,1}, \dots, x_{i,p})$ sits at a coordinate in $p$-dimensional space.
- **Standard metric (Euclidean distance):** Generalized Pythagorean theorem across all $p$ features:
  $$d(x_i, x_l) = \sqrt{(x_{i,1} - x_{l,1})^2 + \dots + (x_{i,p} - x_{l,p})^2}$$
- **Small distance** $\rightarrow$ high mathematical similarity; **large distance** $\rightarrow$ dissimilar.
- **Hidden hazard:** The sum adds bare numbers with zero awareness of their units!

> **Guiding Question for Next Step:** What happens to the distance when Feature 1 is measured in thousands (income) and Feature 2 in hundreds (loan amount in thousands)?
<!-- notes -->
Make it concrete: for a human, a "2,000 euro difference in monthly income" and a "150,000 euro difference in loan amount (stored as 150 in the column)" are immediately distinguishable. For Pythagoras, 2,000 squared equals 4,000,000, whereas 150 squared equals just 22,500!
:::

---

## In Detail

*Level 2: Application & Methodology (with optional Level 3 deep dives)*

:::slides-only{layout="section" minutes="0.5"}
# Clustering & Scaling
## How Algorithms Discover Groups in Space Without Labels
:::

### Mandatory Step Before Distance Methods: Feature Scaling (Standardization)

Let us calculate the impact of mismatched units directly on our starter dataset `Loan_Data` [@analyticsvidhya2016loan]. The dataset contains **614 real loan applications**; after filtering out 31 extreme outliers (more on this shortly in the *Anomaly Detection* section), **583 regular applications** remain with two features: monthly income `ApplicantIncome` (ranging roughly from 150 to 17,263) and requested loan amount `LoanAmount` (recorded in thousands, roughly 9 to 330).

Take two concrete applicants whose monthly income differs by a modest-looking 2,000 units, while their requested loan amount differs by a massive 100 thousand:

$$d^2_{\text{raw}} = \underbrace{2{,}000^2}_{4{,}000{,}000} + \underbrace{100^2}_{10{,}000} = 4{,}010{,}000$$

Over **99.7%** of this squared distance comes from the income column alone! If you sample random pairs across all 583 loan applications, income accounts for an average of **99.94%** of the total squared distance. A distance-based algorithm running on the raw values is effectively blind in one eye: it almost completely ignores the loan amount and slices the scatter plot into plain **vertical income stripes**. Conversely, if you recorded the loan amount in individual cents instead of thousands of euros, the loan amount would suddenly account for 99.99% of the distance, even though not a single euro of real-world money changed.

To put both features on equal footing, **Standardization** (*z-score scaling*, `StandardScaler` in scikit-learn) transforms each numerical column $j$ beforehand onto the same scale with mean $0$ and standard deviation $1$:

$$z_{i,j} = \frac{x_{i,j} - \bar{x}_j}{s_j}$$

Here $\bar{x}_j$ denotes the mean and $s_j$ the standard deviation of feature $j$. A value of $z_{i,j} = +1.5$ now carries the same meaning regardless of original units: *"This application lies one and a half standard deviations above the average."* After standardization, income contributes a median of **41.9%** and loan amount **58.1%** to pairwise distance. Figure 3 shows how dramatically this changes clustering with $k = 3$ groups in a direct before-and-after comparison on the exact same 583 loan applications:

:::slides-and-book{minutes="3" subtitle="Mandatory Preprocessing Step" title="Why You Must Scale Features Before Every Distance Method"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/03-skalierung-vergleich.png" alt="Side-by-side comparison on 583 real loan applications with k=3 clusters: on the left without scaling, income dominates at 99.9 percent and splits points along vertical dashed lines; on the right with z-score scaling, both features count and 160 white-outlined applications (27.4 percent) switch clusters" />
<span class="ml-caption">Figure 3: Impact of z-score standardization on K-Means (<i>k</i> = 3, <code>Loan_Data</code> [@analyticsvidhya2016loan], <i>n</i> = 583). On the right, <strong>160 applications (27.4%, outlined in white)</strong> switch clusters.</span>
</div>

> **Practical Rule:** Before any distance-based method (K-Means, DBSCAN, k-NN, PCA), features with different units must be scaled; clean extreme outliers *first*, because they distort $\bar{x}_j$ and $s_j$!
<!-- notes -->
Point to the two vertical dashed lines on the left: without scaling, K-Means simply makes vertical cuts around 4,500 and 8,800 income; whether someone requests a loan of 30k or 320k makes almost no difference to the algorithm! On the right after StandardScaler: both axes shape genuine 2D groups (low income/small loan, medium income/large loan, high income), and more than one in four applications (160 of 583 = 27.4%, white rings) moves to a different cluster!
:::

*(Note on data quality and imputation: In the raw `Loan_Data` dataset, 22 of the 614 rows have missing values in `LoanAmount`. As in the original exercise notebook, these gaps were filled for illustration with the robust column median of 128.0 thousand. In a production lending workflow, you would first investigate **why** values are missing and never impute blindly across training and test sets; we cover this pitfall, known as **Data Leakage**, in detail in [Lecture 06](/en/06-model-evaluation/).)*

### Clustering with K-Means

**Clustering** pursues a clear objective: partitioning an unlabeled point cloud into groups such that objects *within* the same group resemble one another as closely as possible, while different groups remain as distinct as possible [@james2023islp]. The most widely used standard algorithm for this task is **K-Means**, whose core procedure was developed in 1957 by **Stuart P. Lloyd** at Bell Labs (published in a journal in 1982 [@lloyd1982kmeans]) and independently coined *k-means* by **James MacQueen** in 1967 [@macqueen1967kmeans].

You specify exactly one number up front: the desired number of groups $k$ (for example, $k = 3$). From there, K-Means runs a simple alternating loop of four steps (illustrated in Figure 4):

1. **Initialization:** Choose $k$ starting points as provisional **centroids** $\mu_1, \dots, \mu_k$. Instead of purely random selection, modern implementations use **`k-means++`**: after picking the first centroid uniformly at random, each subsequent centroid is preferentially sampled at locations far from existing centroids (with probability proportional to $D(x_i)^2$), spreading starting centers cleanly across all groups [@arthur2007kmeanspp].
2. **Assignment step:** Compute the Euclidean distance from each data point $x_i$ to all $k$ centroids and assign the point to whichever centroid is closest.
3. **Update step:** Recompute each group's new centroid $\mu_j$ as the arithmetic mean (average of all coordinates) of every point currently assigned to that group.
4. **Repeat until convergence:** Because the centroids have shifted, some boundary points may now be closer to a different centroid. Repeat steps 2 and 3 until not a single point changes its cluster assignment.

![Four stages of a K-Means iteration on three point clouds from left to right: 1 start with 3 random white crosses as centroids, 2 assign each point to its nearest centroid, 3 move centroids to the mean of their group, 4 stable final state after convergence](/figures/en/03-kmeans-schritte.png)

*Figure 4: The four phases of K-Means in still frames: after a few alternations between assignment (2) and centroid update (3), the centers settle into a stable configuration (4).*

:::slides-only{minutes="2.5" subtitle="Clustering · K-Means"}
### The K-Means Algorithm in Four Iterative Steps
<div class="ml-cols">
<div class="ml-img-card">
<img src="/figures/03-orig-kmeans.gif" alt="Animation of the K-Means algorithm: random starting centroids migrate step by step into cluster centers through alternating point assignment and mean updates" style="max-height:265px;object-fit:contain;" />
<span><strong>Source:</strong> K-Means visualization by Andrey Shabalin (shabal.in/visuals/kmeans; Scientific quotation, § 51 German Copyright Act / UrhG); algorithm by Lloyd [@lloyd1982kmeans] &amp; MacQueen [@macqueen1967kmeans].</span>
</div>
<div class="ml-card">
<strong>Procedure for a given cluster count <em>k</em>:</strong>
<ol style="list-style:decimal;padding-left:1.25rem;margin-top:0.35rem;">
<li><strong>Initialize:</strong> Choose <em>k</em> starting <em>centroids</em>, ideally spread out via <code>k-means++</code> [@arthur2007kmeanspp].</li>
<li><strong>Assign:</strong> Assign every point <em>x<sub>i</sub></em> to the centroid with the smallest distance.</li>
<li><strong>Update centroids:</strong> Move each centroid to the arithmetic mean of its assigned points.</li>
<li><strong>Repeat:</strong> Alternate steps 2 &amp; 3 until no assignment changes.</li>
</ol>
</div>
</div>

> **Key Property:** Because every centroid is a *mean*, K-Means reacts sensitively to extreme outliers and differing scales, just like the sample mean from Lecture 02.
<!-- notes -->
Let the animation on the left run through once while walking through the four steps on the right. Read the name "K-Means" literally as "k averages": students immediately connect this back to Lecture 02 (mean vs. median) and see why outliers pull centroids toward themselves.
:::

In Python (`scikit-learn`), the entire pipeline of standardization and K-Means takes only a few lines:

```python
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_clean[["ApplicantIncome", "LoanAmount"]])

kmeans = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
cluster_labels = kmeans.fit_predict(X_scaled)
centroids_original = scaler.inverse_transform(kmeans.cluster_centers_)
```

Calling `scaler.inverse_transform(...)` at the end is a handy practical technique: computation runs in the fairly standardized z-score space, yet for reports to business stakeholders you convert the resulting centroids back into familiar euro and loan amounts.

### Interactive Experiment: K-Means & Feature Scaling

Explore the interplay of scaling, cluster count $k$, and random initialization yourself on the **583 cleaned loan applications**: step through K-Means one iteration at a time (*Assign $\rightarrow$ Move centroids*) and toggle standardization on and off live. Watch the *"Income share in distance"* metric (almost **100%** without scaling versus roughly **42%** with scaling) alongside the live elbow curve below.

:::marimo{title="Interactive K-Means & Feature Scaling" source="/notebooks/en/marimo/03_clustering_scaling.py" height="680" description="Step through K-Means on 583 real loan applications, toggle standardization on and off, and watch the live elbow curve."}
:::

:::slides-only{minutes="3.5" subtitle="Live Experiment · Clustering"}
### Live Demo: Experience K-Means & Scaling
<iframe src="/marimo/en/03_clustering_scaling/index.html?embed=slide" title="Live Demo: K-Means and Scaling on Real Loan Data" class="ml-demo-iframe"></iframe>

> **Observation:** Without scaling, income accounts for 99.9% of distance (vertical stripes); one click on *Scale features* immediately forms true two-dimensional groups!
<!-- notes -->
In the lecture hall, start unscaled and click "Next step" (2-3 times) then "Run to convergence" → show the vertical stripes. Then check "Scale features (Standardization)" and click "Run to convergence" again → the income share drops from 99.9% to 41.9%.
:::

### How Many Clusters $k$ Make Sense? Elbow Method & Silhouette

Because Unsupervised Learning lacks ground-truth group labels $y$, there is often no single mathematically forced answer to *"What is the right $k$?"* If you pick $k = 1$, everything lands in one bucket and you have learned nothing. If you pick $k = 583$ (as many clusters as data points), every application sits alone in its own cluster: the distance to its own center is zero, yet just like rote memorization, you have achieved **no compression or generalization whatsoever**. Between those two extremes, two complementary diagnostic tools help narrow the field (compared side by side in Figure 5):

1. **The Elbow Method (Robert L. Thorndike, 1953 [@thorndike1953elbow]):** For each $k = 2, 3, \dots, 9$, we train K-Means and record the **Within-Cluster Sum of Squares (SSE, called `inertia_` in scikit-learn)** across all points relative to their own cluster centroid *(note: SSE is a sum of squared Euclidean distances, not an "average standard deviation")*. As $k$ grows, SSE inevitably keeps dropping. On the line chart, we look for the bend ("elbow") beyond which adding another cluster yields only minor further reductions in SSE.

   **Pros and cons of the elbow method at a glance:**
   - **Pros:** Extremely fast to compute ($\mathcal{O}(n \cdot k)$, since SSE is produced directly by K-Means as `inertia_`); visually intuitive and tied straight to K-Means's mathematical objective function.
   - **Cons:** Real-world data rarely exhibit a sharp elbow (making interpretation subjective); SSE measures only *internal* compactness (it declines monotonically with $k$ and therefore has no true optimum) and depends directly on feature scaling and dimensionality.

2. **The Silhouette Score (Peter J. Rousseeuw, 1987 [@rousseeuw1987silhouettes]):** SSE looks purely *inward*: it shrinks automatically the more finely you slice the data. The silhouette score, by contrast, evaluates **both internal cohesion and external separation simultaneously**. For every single data point $i$, it computes two straightforward average distances:
   - **Intra-cluster distance $a(i)$ (*cohesion*):** How far is point $i$ on average from all other points in *its own* cluster? (Small = the point fits tightly inside its group.)
   - **Nearest-cluster distance $b(i)$ (*separation*):** How far is point $i$ on average from the points in the *closest neighboring* cluster? (Large = a clean gap to the next group.)

   From both quantities we compute the normalized ratio $s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}$, averaged across all data points:
   - **Near $+1$ (e.g., $0.70$):** $a(i)$ is much smaller than $b(i)$; clusters are tightly packed and well separated.
   - **Around $0$:** $a(i) \approx b(i)$; the point sits right in the gradual transition zone between two groups.
   - **Below $0$ (down to $-1$):** On average, the point lies *closer* to a neighboring cluster than to its own group (misassignment).

   **Pros and cons of the silhouette score at a glance:**
   - **Pros:** The $[-1, +1]$ scale is immediately interpretable regardless of units; because distance to the neighboring cluster is included, unlike SSE, the silhouette does **not** improve blindly as $k$ grows, and instead marks a genuine peak.
   - **Cons:** The silhouette favors geometrically **compact, spherical clusters** (elongated or curved shapes found by DBSCAN often receive unfairly low scores); computing all pairwise distances costs $\mathcal{O}(n^2)$ runtime (requiring random subsampling on very large datasets); and a high score still does not guarantee a business-useful segmentation.

:::slides-and-book{minutes="3" subtitle="Cluster Quality Without Labels" title="Finding the Right Cluster Count: Elbow Method & Silhouette"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/03-elbow-silhouette.png" alt="Two side-by-side line charts on the scaled loan applications for k=2 to 9: on the left the SSE curve drops from 581.5 at k=2 through 429.3 at k=3 and 340.7 at k=4 with a gradually flattening slope and no sharp elbow; on the right the mean silhouette peaks at 0.57 for k=2 and hovers around 0.34 to 0.37 for k=3 to 9" />
<span class="ml-caption">Figure 5: SSE elbow curve [@thorndike1953elbow] (left) and mean silhouette score [@rousseeuw1987silhouettes] (right) on the standardized loan data.</span>
</div>

> **Practical Reality:** Real data rarely show a crisp elbow. SSE and silhouette narrow down sensible candidates (here $k = 2$ to $4$); **what ultimately decides is how many segments you can manage separately in practice.**
<!-- notes -->
Deliberately discuss this sobering picture from real loan data: textbook examples with synthetic blobs always show a razor-sharp elbow. In real income and customer data, people blend continuously into one another! The silhouette on the right favors k=2 (broadly: standard vs. very high applications), whereas a lending product team often chooses k=3 or k=4 because two segments are operationally too coarse.
:::

:::vertiefung{title="Deep Dive 1: K-Means as an Optimization Problem, Silhouette Formula & k-means++"}
Mathematically, K-Means minimizes the **Within-Cluster Sum of Squares (WCSS / SSE)** over a partition of the $n$ points into $k$ disjoint sets $C_1, \dots, C_k$ with centroids $\mu_1, \dots, \mu_k \in \mathbb{R}^p$:

$$J(C_1, \dots, C_k, \mu_1, \dots, \mu_k) = \sum_{j=1}^{k} \sum_{x_i \in C_j} \lVert x_i - \mu_j \rVert_2^2$$

Finding the exact global minimum of $J$ is **NP-hard** for general $k$ and $p$. Lloyd's algorithm [@lloyd1982kmeans] tackles the problem via *alternating minimization*:
- Holding the centroids $\mu_j$ fixed, assigning each point $x_i$ to the nearest centroid $\arg\min_j \lVert x_i - \mu_j \rVert_2^2$ minimizes every individual term in $J$.
- Holding the cluster sets $C_j$ fixed, the gradient $\nabla_{\mu_j} \sum_{x_i \in C_j} \lVert x_i - \mu_j \rVert_2^2 = -2 \sum_{x_i \in C_j} (x_i - \mu_j) = 0$ vanishes at the exact arithmetic mean $\mu_j = \frac{1}{|C_j|} \sum_{x_i \in C_j} x_i$.

Because $J \ge 0$ decreases monotonically at every half-step and only finitely many partitions ($k^n$) exist, K-Means is guaranteed to terminate in finitely many steps, though potentially in a **poor local minimum**. That risk is reduced by **k-means++**, introduced by **David Arthur and Sergei Vassilvitskii (2007)** [@arthur2007kmeanspp]: the first centroid is drawn uniformly at random from the data, and each additional starting centroid is chosen with probability proportional to the squared distance $D(x_i)^2$ to the nearest already-chosen centroid. This spreads the starting centroids far apart and gives K-Means a provable $\mathcal{O}(\log k)$ approximation to the global optimum (in `scikit-learn`, `init="k-means++"` with `n_init=10` restarts is standard today).

For the **silhouette score** [@rousseeuw1987silhouettes], we compute for each point $i \in C_A$ the mean intra-cluster distance $a(i) = \frac{1}{|C_A|-1}\sum_{l \in C_A, l \neq i} d(x_i, x_l)$ and the smallest mean distance to the nearest neighboring cluster $b(i) = \min_{B \neq A} \frac{1}{|C_B|}\sum_{l \in C_B} d(x_i, x_l)$, then define:

$$s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}} \in [-1, +1]$$

Because of all pairwise distances, exact silhouette calculation across $n$ points requires $\mathcal{O}(n^2)$ time; on millions of rows, practitioners therefore evaluate it on a representative random sample (e.g., `sample_size=10000` in `silhouette_score`).
:::

### Where K-Means Fails and How DBSCAN Detects Arbitrary Shapes

Fast and versatile as K-Means is, the algorithm comes with three built-in geometric weaknesses you must understand before deploying it:
1. **Only spherical (convex) groups:** Because every point is simply assigned to its nearest centroid, K-Means partitions space along straight perpendicular bisectors (*Voronoi cells*). Curved, elongated, or interlocking shapes such as crescent moons or winding rivers are inevitably sliced in half by K-Means.
2. **Forced assignment of every outlier:** K-Means has no *"belongs nowhere"* category. Even an extreme measurement error far away from all data gets forced into some cluster and pulls its centroid off center.
3. **Choosing $k$ in advance:** You must commit to the number of clusters before knowing how many natural groupings exist in space.

To solve exactly those limitations, **Martin Ester, Hans-Peter Kriegel, Jörg Sander, and Xiaowei Xu** developed the density-based algorithm **DBSCAN** (*Density-Based Spatial Clustering of Applications with Noise*) in 1996 at LMU Munich [@ester1996dbscan]. Rather than looking for center points, DBSCAN defines a cluster the way the human eye perceives a crowd in a town square or a galaxy in the night sky: as a **contiguous region of high point density**, separated from other groups by sparsely populated gaps.

You provide two intuitive neighborhood parameters: a search radius $\varepsilon$ (`eps`) and a minimum point count $\text{minPts}$ (`min_samples`). Using those two values, DBSCAN automatically classifies every data point into one of three roles:
1. **Core points:** At least $\text{minPts}$ points lie within radius $\varepsilon$ around the point. True local density exists here.
2. **Border points:** The point itself has fewer than $\text{minPts}$ neighbors within radius $\varepsilon$, yet lies within reach of a core point (forming the outer fringe of a cluster).
3. **Noise points (outliers, label -1):** Neither a core point nor reachable from any core point; the point sits isolated in sparse space.

Execution works like a chain reaction: DBSCAN starts at an unvisited core point, opens a new cluster, and progressively absorbs every core and border point linked through overlapping $\varepsilon$-circles (*density reachability*). Only when the dense chain breaks off is the cluster complete.

**Pros and cons of DBSCAN in practice:**
- **Pros:** You do **not have to guess the cluster count $k$ in advance**; DBSCAN discovers **arbitrarily shaped, curved, or interlocking structures** (such as roads, coastlines, or crescents) and cleanly isolates stray outliers as **noise (label -1)** instead of letting them skew cluster centers.
- **Cons:** Results depend noticeably on choosing $\varepsilon$ and $\text{minPts}$ (on unscaled data, a fixed circular radius $\varepsilon$ breaks down immediately); if a dataset contains **both very dense and very sparse clusters**, a single global radius $\varepsilon$ rarely captures both well; and in very high dimensions (> 50 columns), local density estimation loses sharpness due to the curse of dimensionality.

Figure 6 illustrates the geometric contrast between the two methods on non-convex shapes:

:::slides-and-book{minutes="3" subtitle="Limits of K-Means & Alternative" title="Where K-Means Fails and How DBSCAN Finds Arbitrary Shapes"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/03-kmeans-vs-dbscan.png" alt="Direct comparison on two interlocking half-moons with four scattered noise points: on the left K-Means with k=2 and two white crosses splits both moons diagonally and absorbs the outliers; on the right DBSCAN follows the curved shape of both moons exactly and marks the four outliers separately in yellow" />
<span class="ml-caption">Figure 6: K-Means [@lloyd1982kmeans] slices non-convex shapes along straight boundaries (left), whereas DBSCAN [@ester1996dbscan] follows contiguous point density and separates noise (right).</span>
</div>

> **When to use which?** Use K-Means for large, compact groups and fast vector-space partitioning; use DBSCAN for curved shapes, geospatial data, and noise (struggles with strongly varying densities).
<!-- notes -->
Point to the two white crosses (centroids) on the left: geometrically, K-Means has no choice but to draw a straight boundary between the two crosses, tearing both half-moons apart. On the right, DBSCAN walks around each arc like falling dominoes from dense neighbor to dense neighbor, needs no k up front, and marks the four outer points in yellow as noise!
:::

*(Additional note for self-study: A third classic family is **hierarchical clustering** [@james2023islp]. In the agglomerative variant, every point starts as its own mini-cluster and repeatedly merges with its closest neighbor to build a tree diagram called a **dendrogram**. This approach is popular in biology and psychology for a few hundred observations, but pairwise comparisons scale poorly to millions of rows.)*

### From Cluster to Action: Why Humans Must Handle Interpretation

Suppose you have standardized your customer data cleanly and K-Means returns four stable clusters. What appears in Python's output column? Nothing but the bare integers 0, 1, 2, and 3! **An unsupervised algorithm understands neither business nor psychology.** It gives you no descriptive segment name, no causal explanation, and no operational playbook.

The decisive value-creating step after any clustering therefore lies in **combining data analysis with domain expertise** (recall Drew Conway's diagram from Lecture 02 [@conway2010venn]):
1. **Inspect cluster profiles:** Analysts compute mean or median feature values for each cluster (transformed back into original units!) and check what sets Group 0 apart from Group 1.
2. **Assign descriptive names:** Humans translate dry numerical profiles into memorable segments such as *"Price-Sensitive Occasional Buyers"* or *"At-Risk Regulars"*.
3. **Design and test actions:** Domain teams (such as marketing, student advising, or clinical staff) craft a tailored intervention for each segment and validate its real-world effect in an A/B test (Build–Measure–Learn from Lecture 02 [@ries2011lean]).

Table 1 illustrates this translation bridge using a simplified, illustrative dataset on mobile app purchasing behavior at a coffeehouse chain (inspired by the *Starbucks Capstone Challenge* [@udacity2018starbucks]):

| Algorithm Output | Offer Redemption Rate | Avg. Order Value | Human-Defined Segment Name | Derived Business Strategy |
|---|---|---|---|---|
| **Cluster 0** | Medium (10–30%) | Medium (\$5–8) | *Loyal Morning Commuters* | Buy regularly on the commute without needing price discounts. Instead of sacrificing margin on coupons, faster mobile *Order-Ahead* and double loyalty points strengthen retention. |
| **Cluster 1** | High (> 85%) | Low (\$3–5) | *Bargain Hunters* | Respond almost exclusively to price promotions on small single-item orders. Time-limited 2-for-1 coupons steer this demand into slow afternoon hours (2–4 p.m.) without crowding peak rush hours. |
| **Cluster 2** | Low (< 20%) | High (\$18–35) | *Large-Basket Buyers* | Already place large orders on their own (e.g., office or family runs) and ignore small coupons. Targeted cross-selling of food items, whole-bean coffee, and group boxes lifts basket value without discounting. |
| **Cluster 3** | Very low (< 5%) | Low (\$2–4) | *Dormant / Inactive Users* | Installed the app but are on the verge of churning permanently. An automated win-back message with a one-time free beverage tests via A/B comparison who can be reactivated profitably. |

*Table 1: Illustrative practical example (simplified from app telemetry in the Starbucks Capstone Challenge [@udacity2018starbucks]): numerical cluster profiles on the left, human naming and concrete business strategy on the right.*

> **Key Takeaway:** K-Means only clusters; deriving actions and decisions must always be done by humans.

:::slides-only{minutes="3" subtitle="Transfer to Practice · Illustrative Business Dataset"}
### From Cluster to Business Decision

| Algorithm<br>Output | Redemption Rate | Avg. Order Value | Human-Defined Segment Name | Derived Business Strategy |
|---|---|---|---|---|
| **Cluster 0** | Medium (10–30%) | Medium (\$5–8) | *Loyal Morning Commuters* | Buy without price promos: Order-Ahead speed & loyalty points instead of discounts. |
| **Cluster 1** | High (> 85%) | Low (\$3–5) | *Bargain Hunters* | Steer time-limited 2-for-1 coupons into quiet afternoon hours (2–4 p.m.). |
| **Cluster 2** | Low (< 20%) | High (\$18–35) | *Large-Basket Buyers* | Cross-sell food, whole beans & group boxes without unnecessary markdowns. |
| **Cluster 3** | Very low (< 5%) | Low (\$2–4) | *Inactive Users* | Automated reactivation campaign with a one-time free drink evaluated via A/B test. |

*Table 1: Illustrative practical example (simplified from the Starbucks Capstone Challenge [@udacity2018starbucks]): numerical profiles on the left, human strategy on the right.*

> **Key Takeaway:** K-Means only clusters; deriving actions and decisions must always be done by humans.
<!-- notes -->
Highlight the sharp line between columns 1-3 (machine) and columns 4-5 (human): blindly sending the same 50% off coupon to Cluster 2 (large-basket buyers who already spend 25 dollars) as to Cluster 1 destroys profit margin! In the Case Study section, we will run this exact same logic on 4,338 real customers from the UCI Online Retail dataset.
:::

:::slides-only{layout="section" minutes="0.5"}
# Anomaly Detection
## Isolating Outliers Directly Instead of Profiling Normal Data
:::

### Anomaly Detection with Isolation Forest

Whereas clustering searches for what is *typical*, **Anomaly Detection** specifically hunts for what is *atypical*: individual observations that deviate so far from the underlying pattern that they raise suspicion of a data-entry error, a faulty sensor, a rare disease, or a fraud attempt.

Many older methods first try to build a painstaking profile of what "normal" data look like (for instance via density estimation or nearest-neighbor distances), which quickly turns slow and inaccurate in high dimensions. **Fei Tony Liu, Kai Ming Ting, and Zhi-Hua Zhou** elegantly flipped that logic in 2008 with **Isolation Forest** [@liu2008isolation]: rather than modeling normal points, they **isolate outliers directly**, because anomalies combine two defining traits: they are *few* and they are *different*.

The principle works like a geometric guessing game built out of random straight cuts:
1. Draw a random subsample of the data (typically 256 points), pick a feature at random (e.g., income or loan amount), and draw a random split value between its minimum and maximum.
2. Repeat such random cuts recursively inside a binary tree (*isolation tree*) until a point sits completely alone in its rectangle (or a maximum tree depth is reached).
3. Build an entire forest of, say, 100 such random trees and compute each data point's **average path length** (the number of cuts needed to isolate it).

Why does this expose outliers immediately? A point sitting far out on the fringe is almost always separated after just **two or three random cuts**. An ordinary point buried in the dense core of the point cloud, by contrast, is surrounded by hundreds of neighbors and requires **far more cuts** on average before standing alone (Figure 7):

:::slides-and-book{minutes="2.5" subtitle="Anomaly Detection · Core Principle" title="Isolation Forest: Isolate Outliers Instead of Profiling"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/03-isolation-schnitte.png" alt="Two panels illustrating Isolation Forest intuition: on the left a yellow-marked outlier in the top right sits completely alone in its rectangle after just 3 random axis-aligned cuts; on the right a yellow-marked point inside the dense point cloud needs 13 increasingly narrow cuts to be isolated" />
<span class="ml-caption">Figure 7: Core idea of Isolation Forest by Liu, Ting &amp; Zhou [@liu2008isolation]: short average path length across the random forest equals high anomaly likelihood.</span>
</div>

> **Practical Advantage:** Because each random cut is drawn individually within that feature's range, Isolation Forest is extremely fast ($\mathcal{O}(n)$) and **invariant to axis scaling**!
<!-- notes -->
The visual is immediately intuitive: on the left, three cuts with a knife leave the top-right outlier sitting alone on the cutting board. On the right, deep inside the crowd, you need thirteen cuts. Averaged across 100 random trees, a short path length yields a reliable anomaly score!
:::

When we apply `IsolationForest(n_estimators=100, contamination=0.05, random_state=0)` to all **614 loan applications** in our `Loan_Data` dataset, the algorithm cleanly picks out the extreme edge cases along the upper and right margins (monthly income up to 81,000 or loan amounts up to 700 thousand, Figure 8) before they can distort cluster means in the subsequent K-Means step:

:::slides-and-book{minutes="2.5" subtitle="Anomaly Detection in Practice" title="Isolation Forest on 614 Loan Applications & Contamination"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/03-isolation-forest-loan.png" alt="Before-and-after scatter plot on Loan_Data: on the left all 614 loan applications including extreme edge points up to 81,000 income and 700k loan amount; on the right Isolation Forest at 5 percent contamination marks the 31 most extreme outer cases in yellow versus 583 regular applications in teal" />
<span class="ml-caption">Figure 8: Isolation Forest [@liu2008isolation] on <code>Loan_Data</code> [@analyticsvidhya2016loan] (<i>n</i> = 614): with <code>contamination=0.05</code>, the 31 most extreme applications (right, yellow) are flagged as anomalies.</span>
</div>

> **System Pitfall `contamination`:** Setting 0.05 does *not* discover 5% errors; it cuts off the top 5%! Always review flagged cases with domain knowledge.
<!-- notes -->
Warn strongly against blindly calling `.drop()`: in our loan tutorial, we filter out those 31 extreme rows so K-Means cleanly segments the 583 everyday applications. In real banking operations, however, those 31 cases are often not typos, but either highly profitable private-banking clients or fraud cases that a human must review one by one!
:::

#### Interactive Experiment: Isolation Forest & Contamination Threshold

Test how **Isolation Forest** behaves directly on all **614 loan applications**: adjust the expected anomaly share from 0% to 15% and draw fresh random forests to see how directly the number of flagged points depends on your `contamination` assumption.

:::marimo{title="Interactive Anomaly Detection with Isolation Forest" source="/notebooks/en/marimo/03_isolation_forest.py" height="540" description="Adjust the expected outlier share (0% to 15%) on all 614 real loan applications and generate new random forests."}
:::

:::slides-only{minutes="2.5" subtitle="Live Experiment · Anomaly Detection"}
### Live Demo: Isolation Forest & the Contamination Assumption
<iframe src="/marimo/en/03_isolation_forest/index.html?embed=slide" title="Live Demo: Isolation Forest on 614 Real Loan Applications" class="ml-demo-iframe"></iframe>

> **Observation:** Drag the slider from 0% through 2% to 12%: Isolation Forest ranks points by path length, but *where* the cutoff falls is dictated by your assumption!
<!-- notes -->
In class, drag the slider from 0% (nothing flagged) through 2% to 10-12% and click "New forest" once: the extreme points way out on the fringe stay stably flagged, while near the border the count of yellow points tracks your chosen cutoff exactly.
:::

:::slides-only{layout="section" minutes="0.5"}
# Dimensionality Reduction & Embeddings
## Summarizing Many Columns and Representing Objects as Vectors
:::

### Dimensionality Reduction: Reading PCA, t-SNE, and UMAP Properly

Modern datasets rarely stop at two columns. Even a tiny $8 \times 8$ grayscale image already holds $64$ numbers (a 64-dimensional point), while a gene-expression assay or customer profile easily runs to hundreds or thousands of columns. In such high dimensions, two problems strike together. First, many columns correlate closely (such as living area, room count, and monthly rent) and carry redundant measurement noise. Second, the **curse of dimensionality** sets in: the volume of space grows exponentially, points drift toward the outer edges, Euclidean distances become increasingly similar to one another, and no human eye can inspect a 64-dimensional point cloud directly.

**Dimensionality Reduction** methods compress many columns into a few informative coordinates (for example, 15 to 30 summary axes for pre-compression, or 2 dimensions for a scatter plot). You need to keep three standard methods apart, because they serve distinctly different goals:

1. **Principal Component Analysis (PCA, Karl Pearson, 1901 [@pearson1901pca]):**
   Imagine you have to capture a long 3D model airplane in a single flat 2D photograph so that as much of its true shape as possible remains visible. Shoot straight at the nose, and the entire fuselage collapses into a tiny dot; pick an angled side view along its longest span, and maximum information survives. PCA computes those exact optimally rotated viewing axes on standardized numerical tables. The **first principal component** is a weighted sum (linear combination) of the original columns pointing along the direction of **maximum spread (variance)** in the data. The **second principal component** stands perpendicular to the first and captures the largest remaining variance. PCA is very fast, exactly reproducible, and preserves global proportions without distortion, yet it can only take **flat (linear) projections** through space [@james2023islp].
2. **t-SNE (*t-Distributed Stochastic Neighbor Embedding*, van der Maaten & Hinton, 2008 [@vandermaaten2008tsne]):**
   When groups curve or wind around one another in high-dimensional space (like a rolled-up sheet of paper), a flat PCA projection flattens distinct layers on top of each other. **t-SNE** therefore deliberately gives up preserving large global distances to scale and focuses strictly on **local neighborhoods**. It converts pairwise distances in the original space into neighborhood probabilities via a Gaussian bell curve (*"Who are my closest ~30 neighbors?"*, controlled by `perplexity`). It then iteratively arranges points on a 2D plane so genuine neighbors stay grouped as well-separated islands; a heavy-tailed Student-$t$ distribution in 2D prevents points from crowding together in the center.
3. **UMAP (*Uniform Manifold Approximation and Projection*, McInnes, Healy & Melville, 2018 [@mcinnes2018umap]):**
   **UMAP** pursues a similar neighborhood goal as t-SNE, but models the data via a weighted local neighborhood graph (*fuzzy topological graph*) on a curved surface (*manifold*). In practice, UMAP runs orders of magnitude faster than t-SNE on large datasets and often arranges related islands somewhat more coherently at the global level, yet it still remains a **nonlinear visualization map**.

:::slides-only{minutes="2.5" subtitle="Dimensionality Reduction · Linear Compression"}
### Summarizing Many Columns: Principal Component Analysis (PCA)
- **Everyday problem:** Tables with 50 or 1,000 columns contain heavy redundancy (e.g., floor area, rooms & rent) and cannot be plotted directly.
- **What does PCA (Karl Pearson [@pearson1901pca]) do?**
  - Combines many correlated columns into a few new **summary axes (*principal components*)** that preserve as much information (variance) as possible.
  - **Simple analogy:** Picking the best camera angle on a 3D object so a flat 2D photo hides as little as possible.
- **Strength & limit:** Fast, reproducible, and globally to scale [@james2023islp], but strictly *linear* (always standardize first!).

> **Remember:** PCA condenses redundant numerical columns without labels onto the most informative linear principal directions.
<!-- notes -->
Keep the explanation grounded: if 20 questionnaire items measure almost the same underlying trait, PCA condenses those 20 columns into 2 or 3 principal axes. Demonstrate the camera angle with a pen: viewed from the side you see its full length (maximum variance); viewed head-on you see just a dot.
:::

Figure 9 demonstrates how differently these three methods project the exact same dataset using the classic **Optical Recognition of Handwritten Digits** benchmark by **Ethem Alpaydin and Cenk Kaynak (1998)** from the UCI Machine Learning Repository [@alpaydin1998digits] (bundled in `scikit-learn` as `load_digits`). This subset contains **1,797 handwritten digits** (0 through 9) written by 13 different people, downsampled from $32 \times 32$ forms into grids of **$8 \times 8 = 64$ grayscale values** (0 to 16). To the computer, each image is just a row of 64 numbers; none of the three methods saw which digit appeared in any image while computing its 2D map (colors were added strictly afterward for human inspection!):

:::slides-and-book{minutes="2" subtitle="Comparison · 64 Pixels to 2D" title="PCA vs. t-SNE vs. UMAP on 1,797 Handwritten Digits"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/en/03-dimensionsreduktion-ziffern.png" alt="Three-panel comparison on 1,797 digit images of 64 pixels each projected to 2D: on the left with PCA several digit clouds overlap in the center; in the middle with t-SNE and on the right with UMAP the ten digits separate without labels into distinct colored islands" />
<span class="ml-caption">Figure 9: The same 1,797 handwritten digit images of 64 pixels [@alpaydin1998digits] projected to 2D via PCA [@pearson1901pca] (left), t-SNE [@vandermaaten2008tsne] (center), and UMAP [@mcinnes2018umap] (right).</span>
</div>

> **Verification Note:** None of the three methods received the digit labels; colors were applied strictly *after* 2D projection to inspect the result.
<!-- notes -->
Show the 1,797 digit images (Alpaydin & Kaynak 1998, 64 pixels each) full width across the slide: on the left under PCA, the central digit clouds overlap, whereas t-SNE and UMAP unroll the ten digits into separate islands completely without labels. On the next slide we summarize their strengths and reading warnings.
:::

**How should you read Figure 9 properly?**
- **Left (PCA):** Using only two straight principal axes, ten different handwriting styles in 64 dimensions cannot be separated without overlap; while 0 (blue at bottom) and 4/6 sit near the edges, the linear shadows of 3, 5, 8, and 9 pile on top of one another in the center.
- **Center (t-SNE) & Right (UMAP):** Both nonlinear methods cleanly "unroll" the 64-dimensional neighborhood structure: nearly every digit forms its own tidy island without any labels, and even subtle similarities (such as a few sloppily written ones or nines sitting on the edge of a neighboring island) become visible.
- **Why you must never take distances or island sizes in t-SNE and UMAP literally:** Because both methods artificially equalize local densities and stretch or compress empty gaps, a wide space between the blue and purple islands in UMAP does **not** mean those two digits are twice as dissimilar as two closer islands! Likewise, the visual diameter of an island reveals nothing about its true variance, and **K-Means must never be run on a 2D t-SNE plot** (cluster in the original or PCA space, and use t-SNE/UMAP only afterward to color-code and display the result!).

| Method | Core Principle | Strengths | Weaknesses & Reading Warning |
|---|---|---|---|
| **PCA** [@pearson1901pca] | Linear projection onto orthogonal axes of maximum variance | Very fast, deterministic, transforms new data exactly, globally meaningful distances | Misses nonlinear curvature; groups often overlap in 2D |
| **t-SNE** [@vandermaaten2008tsne] | Nonlinear matching of local neighborhood probabilities | Often separates complex local clusters sharply in 2D | Slow for large $n$; island sizes & gaps between islands are **not** interpretable; never feed into K-Means! |
| **UMAP** [@mcinnes2018umap] | Nonlinear layout of a local neighborhood graph | Much faster than t-SNE, scales to large datasets, preserves coarse layout slightly better | Still introduces nonlinear distortion: primarily for exploration & visualization, sensitive to hyperparameters |

:::slides-only{minutes="2" subtitle="Method Comparison · Strengths & Reading Warnings"}
### PCA vs. t-SNE vs. UMAP: When to Use Which?

<div class="ml-cols-3">
<div class="ml-card">
<strong>1. PCA (linear, 1901)</strong>
<ul class="ml-pm-list">
<li>Straight axes of max variance [@pearson1901pca].</li>
<li class="ml-pm-plus">Fast, reproducible, globally to scale.</li>
<li class="ml-pm-minus">Curved groups overlap in 2D [@alpaydin1998digits].</li>
</ul>
</div>
<div class="ml-card">
<strong>2. t-SNE (nonlinear, 2008)</strong>
<ul class="ml-pm-list">
<li>Preserves 64-D local neighbors as 2D islands [@vandermaaten2008tsne].</li>
<li class="ml-pm-plus">Separates local groups sharply.</li>
<li class="ml-pm-minus">Slow; island sizes &amp; gaps <strong>meaningless</strong>!</li>
</ul>
</div>
<div class="ml-card">
<strong>3. UMAP (nonlinear, 2018)</strong>
<ul class="ml-pm-list">
<li>Embeds a local neighbor graph in 2D [@mcinnes2018umap].</li>
<li class="ml-pm-plus">Faster than t-SNE, steadier layout.</li>
<li class="ml-pm-minus"><em>Visual map</em> only; never run K-Means on it!</li>
</ul>
</div>
</div>

> **Practical Rule:** Use **PCA** for pre-compression before K-Means; treat **t-SNE** and **UMAP** strictly as 2D visual lenses without metric long-range distances!
<!-- notes -->
Contrast the three columns cleanly: PCA for to-scale linear pre-compression, t-SNE and UMAP as visual magnifying glasses for local islands, with the strict rule never to measure gaps with a ruler or run K-Means on top of them.
:::

### From Numerical Tables to Unstructured Objects: Embeddings

Let us pause briefly to make the bridge to the next central concept of modern AI crystal clear. For loan applications, supermarket customers, and 64-pixel digit images, every object **already came with ready-made numerical columns** on which K-Means or PCA could compute distances right away. In many of today's most compelling applications, however, you start with **no meaningful numerical columns at all**, only raw symbols or identifiers: a word like *"cappuccino"*, a song ID like *"Blinding Lights"*, or a product SKU in an online store. If you simply assigned each of 100 million songs a sequential number from 1 to 100,000,000, Song 500 would look mathematically "close" to Song 501, even if one is a children's lullaby and the other is death metal!

How do you turn such unstructured objects into meaningful points in space in the first place? The answer is an **Embedding**: instead of humans painstakingly curating hundreds of attribute columns by hand, **a model automatically learns a fixed list of numbers (a vector of, say, $d = 128$ or $768$ coordinates) for every object** solely from **which neighborhoods the object shares with others**. **Tomas Mikolov et al.** made the breakthrough in natural language processing at Google in 2013 with **Word2Vec** [@mikolov2013word2vec]: a shallow neural network scans billions of lines of text and nudges word coordinates until terms that regularly appear in similar sentence contexts (*"You shall know a word by the company it keeps,"* as linguist **John R. Firth** famously put it in 1957 [@firth1957synopsis]) end up with nearby vectors (*"espresso"* lands right beside *"cappuccino"*, far away from *"wrench"*).

In 2016 at Microsoft, **Oren Barkan and Noam Koenigstein** carried that exact mechanism from language over to products, movies, and music tracks with **Item2Vec** [@barkan2016item2vec]: replace "sentence" with **shopping basket** or **user playlist** and "word" with **product** or **song**, and a meaningful coordinate space emerges with zero manual tagging:
- If two songs appear together thousands of times across *"Late Night Synthwave"* or *"Focus Study"* playlists, their 128-dimensional vectors pull closely together.
- **What does "learned compression features (*latent dimensions*)" mean here?** The word *latent* (from the Latin *latere*, to lie hidden) refers to properties that were never directly recorded as raw columns, but distilled by the algorithm from millions of observations. Naive **One-Hot Encoding** for 100 million songs would create an unusable table with 100 million columns full of zeros and a single one. Instead, the embedding model compresses each song's entire co-occurrence pattern into 128 dense floating-point numbers. No single one of those 128 numbers carries a fixed label like *"tempo in BPM"*; rather, directions across the 128-D space encode blended hidden concepts such as *"late-night electronic mood"* or *"acoustic café calm"*.
- To compare two embeddings in high dimensions, practitioners typically use **cosine similarity**, which measures the angle between two vectors ($+1$ = identical direction / maximally similar, $0$ = perpendicular / unrelated, $-1$ = opposite).

**Pros and cons of embeddings at a glance (and where they return in this course):**
- **Pros:**
  1. *Massive compression without manual labeling:* Automatically converts millions of unstructured words, songs, images, or products into compact fixed-length vectors (e.g., 128 numbers) that support search and clustering in milliseconds.
  2. *Fine semantic nuance:* Captures moods, synonyms, and implicit similarity far more accurately than rigid categories or keyword matching.
  3. *Universal building block:* Once learned, embeddings can be reused directly as ready-made input features for downstream supervised models (**Part II & Lecture 07**).
- **Cons & systematic risks:**
  1. *Opaque individual axes:* No human can directly read off what coordinate 47 having the value -0.31 means semantically ([Lecture 09: Explainable AI](/en/09-explainable-ai-fairness/)).
  2. *Frozen societal bias:* Because embeddings learn uncritically from historical text or user behavior, they encode human stereotypes directly as geometric proximity, such as gendered occupational associations [@bolukbasi2016debiasing] ([Lecture 09: Bias & Fairness](/en/09-explainable-ai-fairness/)).
  3. *Static vectors & staleness (drift):* Classic methods like Word2Vec and Item2Vec assign only *one* fixed vector per word or song (so *"bank"* gets the exact same vector whether it means a riverbank or a financial institution!) and grow stale as trends shift ([Lecture 06: Data Drift](/en/06-model-evaluation/)). Only the **Transformer architecture ([Lecture 10](/en/10-sequences-transformers-llms/))** produces *contextual* embeddings, and in [Lecture 11](/en/11-generative-ai-in-practice/) we store document embeddings inside **vector databases for RAG systems**.

:::slides-only{minutes="3" subtitle="From Numerical Tables to Symbols · Embeddings"}
### Embeddings: When Objects Must First Become Coordinates
<div class="ml-cols">
<div class="ml-card">
<strong>Idea &amp; Similarity Metric</strong>
<ul>
<li><strong>Problem:</strong> Words, songs, or product IDs start without numerical columns.</li>
<li><strong>Word2Vec [@mikolov2013word2vec] &amp; Item2Vec [@barkan2016item2vec]:</strong> Sentence &harr; playlist / basket, word &harr; song / item; learns vectors (e.g., <strong>128 latent coordinates</strong>).</li>
<li><strong>Cosine similarity:</strong> Angle between vectors (+1 similar, 0 unrelated, −1 opposite).</li>
</ul>
</div>
<div class="ml-card">
<strong>Strengths &amp; Limits in Practice</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Compression without labels:</strong> Distills millions of items into fast-to-search vectors.</li>
<li class="ml-pm-plus"><strong>Semantic nuance:</strong> Captures moods and synonyms far better than rigid tags.</li>
<li class="ml-pm-minus"><strong>Opaque axes &amp; bias:</strong> Individual axes lack explanation and inherit bias [@bolukbasi2016debiasing] (Lecture 09).</li>
<li class="ml-pm-minus"><strong>Static under ambiguity:</strong> Contextual meaning needs Transformers (Lecture 10) &amp; RAG (Lecture 11).</li>
</ul>
</div>
</div>

> **Simple Takeaway:** An embedding translates every object (word, song, product) into a fixed list of coordinates: objects that often share contexts end up close together in space.
<!-- notes -->
The transition feels completely natural now: first we had numbers and shrank them (PCA/UMAP); now we have items WITHOUT numbers (songs, words) and learn coordinates for them from scratch! Briefly highlight the downside too: if texts mention "doctor" more often near "he" and "nurse" more often near "she," the embedding stores that bias as geometric proximity (Bolukbasi et al. 2016; we return to this in Lecture 09).
:::

:::vertiefung{title="Deep Dive 2: Principal Component Analysis (PCA) via the Covariance Matrix & Cosine Similarity for Embeddings"}
**1. Mathematical derivation of the first principal component (PCA) [@pearson1901pca]:**
Let $Z \in \mathbb{R}^{n \times p}$ be the already centered and standardized data matrix (column means $0$). We seek a direction vector $w_1 \in \mathbb{R}^p$ of unit length $\lVert w_1 \rVert_2 = 1$ such that the projected dot products $z_i^\top w_1$ achieve maximum sample variance. With the empirical covariance matrix $\Sigma = \frac{1}{n-1} Z^\top Z \in \mathbb{R}^{p \times p}$, the optimization problem reads:

$$\max_{w_1 \in \mathbb{R}^p} \; w_1^\top \Sigma w_1 \quad \text{subject to} \quad w_1^\top w_1 = 1$$

Using the Lagrangian $\mathcal{L}(w_1, \lambda) = w_1^\top \Sigma w_1 - \lambda (w_1^\top w_1 - 1)$ and setting the gradient $\nabla_{w_1}\mathcal{L} = 2\Sigma w_1 - 2\lambda w_1 = 0$ immediately yields the **eigenvalue equation**:

$$\Sigma w_1 = \lambda_1 w_1$$

The first principal component $w_1$ is therefore the **eigenvector corresponding to the largest eigenvalue $\lambda_1$** of the covariance matrix $\Sigma$, and $\lambda_1$ gives the exact explained variance along that axis! More generally, the top $m$ eigenvectors $W_m = [w_1, \dots, w_m]$ give the best linear rank-$m$ approximation of the data matrix (computed stably in practice via the singular value decomposition $Z = U S V^\top$). The share of total variance explained is $\frac{\sum_{j=1}^{m}\lambda_j}{\sum_{j=1}^{p}\lambda_j}$ (see [Appendix B: Mathematics](/en/appendix-b-mathematics/)).

**2. Cosine similarity vs. Euclidean distance on embeddings:**
For two embedding vectors $u, v \in \mathbb{R}^d$, cosine similarity is defined as:

$$\text{sim}_{\cos}(u, v) = \cos(\theta) = \frac{u^\top v}{\lVert u \rVert_2 \, \lVert v \rVert_2} = \frac{\sum_{j=1}^{d} u_j v_j}{\sqrt{\sum_{j=1}^{d} u_j^2}\sqrt{\sum_{j=1}^{d} v_j^2}} \in [-1, +1]$$

If you normalize all embedding vectors to unit length beforehand ($\lVert u \rVert_2 = \lVert v \rVert_2 = 1$), their squared Euclidean distance satisfies the exact identity:

$$\lVert u - v \rVert_2^2 = \lVert u \rVert_2^2 + \lVert v \rVert_2^2 - 2 u^\top v = 2 - 2\cos(\theta)$$

On unit-normalized embeddings, **smallest Euclidean distance** and **highest cosine similarity** therefore produce the exact same nearest-neighbor ranking! That is why systems like Spotify frequently normalize their 128-D vectors to length $1$, enabling both K-Means and fast dot-product retrieval to operate consistently in the same space.
:::

:::slides-only{layout="section" minutes="0.5"}
# Association Rules
## Market Basket Analysis: What Is Typically Bought Together?
:::

### Association Rule Learning & Market Basket Analysis

Before deep embedding models arrived, brick-and-mortar retailers and early online shops tackled the question *"What is typically bought together?"* using a remarkably transparent unsupervised method: **Association Rule Learning**, pioneered in 1993 by **Rakesh Agrawal, Tomasz Imieliński, and Arun Swami** at IBM Almaden [@agrawal1993association], followed a year later by the fast **Apriori algorithm** introduced by **Rakesh Agrawal and Ramakrishnan Srikant** [@agrawal1994apriori].

The starting point is a table of $N$ transactions (shopping baskets or sales receipts) recording only whether each item appeared in a purchase (`True` / `False`). The goal is to find reliable if-then rules of the form <span style="white-space:nowrap;"><strong>{<em>A</em>}&nbsp;&rArr;&nbsp;{<em>B</em>},</strong></span> where *A* is the **antecedent** and *B* is the **consequent** (for instance: *"When a household buys an espresso machine, it adds descaler to the same basket at an above-average rate"*; Figure 10 shows a familiar everyday example from online retail).

:::slides-and-book{minutes="3" subtitle="Association Rules · Introduction" title="Association Rules: “Customers Also Bought...”"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/figures/03-orig-amazon-kunden.png" alt="Cropped recommendation strip from an Amazon.de product page showing a German customers-also-viewed heading and seven related whisky products" style="background:#ffffff;padding:4px;" />
<span><strong>Figure 10:</strong> Co-occurrence bar (amazon.de, Oct 13, 2020; § 51 German Copyright Act / UrhG); Agrawal et al. [@agrawal1993association] &amp; Apriori [@agrawal1994apriori].</span>
</div>
<div class="ml-card">
<strong>Goal of Market Basket Analysis:</strong>
<ul>
<li><strong>Input &amp; output:</strong> Baskets as purchased item sets (<code>True</code> / <code>False</code>) &rArr; readable rules <strong>{Antecedent <em>A</em>} &rArr; {Consequent <em>B</em>}</strong>.</li>
<li><strong>Apriori principle [@agrawal1994apriori]:</strong> Test only itemsets whose subsets already meet minimum frequency (prunes billions of pairs!).</li>
<li><strong>Important:</strong> Joint purchase is <em>co-occurrence</em>, not causation!</li>
</ul>
</div>
</div>

> **Practical Value:** Basket rules are immediately readable for business teams and guide cross-selling, supermarket shelf placement, and product bundles.
<!-- notes -->
Connect to the cropped Amazon strip: why is the Apriori algorithm (Agrawal & Srikant 1994) needed at all? With just 4,000 products in a store, there are 2^4,000 possible item combinations! The Apriori principle exploits a simple monotonicity rule: if "truffle oil" alone appears in fewer than 1% of baskets, then "truffle oil + pasta" can never appear in 1% of baskets either, so Apriori prunes the entire branch immediately.
:::

To separate genuinely valuable rules from thousands of statistical trivialities, you must read **three metrics together**:

1. **Support (baseline frequency):** In what fraction of *all* $N$ baskets do $A$ and $B$ appear together?
   $$\text{Support}(A \Rightarrow B) = P(A \cap B) = \frac{\text{baskets containing } A \text{ and } B}{N}$$
   *Purpose:* Filters out rare coincidences that occur only twice a year.
2. **Confidence (conditional purchase probability):** Given that item $A$ is already in the basket, how likely is item $B$ to appear in the same basket?
   $$\text{Confidence}(A \Rightarrow B) = P(B \mid A) = \frac{\text{Support}(A \cap B)}{\text{Support}(A)}$$
   *Trap:* A confidence of 95% sounds impressive, yet is **completely worthless** if item $B$ already sits in 95% of all purchases anyway (such as shopping bags at a supermarket, milk at a grocery store, or shipping fees in an online shop)!
3. **Lift (leverage over chance):** By what **factor** does the probability of buying $B$ rise when $A$ is bought, compared with the ordinary baseline frequency of $B$?
   $$\text{Lift}(A \Rightarrow B) = \frac{\text{Confidence}(A \Rightarrow B)}{\text{Support}(B)} = \frac{P(A \cap B)}{P(A) \cdot P(B)}$$
   - $\text{Lift} = 1.0$: $A$ and $B$ are statistically independent (pure chance).
   - $\text{Lift} > 1.0$: Genuine positive purchase affinity (e.g., $\text{Lift} = 3.4$ means $3.4$ times more likely than average!).
   - $\text{Lift} < 1.0$: $A$ and $B$ crowd each other out (substitutes, such as two competing laundry detergent brands).

Figure 11 illustrates how instructively this **confidence trap** strikes on real data in our market basket analysis of the **457 German orders** in the *UCI Online Retail* dataset [@chen2015onlineretail]:

:::slides-and-book{minutes="3" subtitle="Metrics & the Confidence Trap" title="Support, Confidence & Lift: The Confidence Trap"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/figures/03-orig-regeln-tabelle.png" alt="Cropped and enlarged output table of German Online Retail association rules highlighting row 9 at the top (POSTAGE, Confidence 0.958, Lift 1.171) and row 15 below (WOODLAND, Confidence 0.833, Lift 3.400)" style="background:#ffffff;padding:2px;" />
<span><strong>Figure 11:</strong> German association rules (457 baskets, UCI Online Retail dataset, CC BY 4.0 [@chen2015onlineretail]).</span>
</div>
<div class="ml-card">
<ul>
<li><strong>Row 9 (orange · Confidence trap):</strong> <em>Fruits &rArr; POSTAGE</em> hits <strong>95.8% confidence</strong>, yet <code>POSTAGE</code> sits on 81.8% of invoices (<strong>Lift 1.17</strong>) &rarr; <strong>Discard trivial rule.</strong></li>
<li><strong>Row 15 (green · True association):</strong> <em>Fruits &rArr; Woodland</em> has 13.1% support, 83.3% confidence, <strong>Lift 3.40</strong> (3.4&times; chance) &rarr; <strong>Recommend Woodland in cart.</strong></li>
</ul>
</div>
</div>

> **Key Takeaway:** *Support* measures overall frequency and *confidence* reports the conditional hit rate, but only a **lift well above 1** confirms a genuine buying association rather than a coincidence involving ubiquitous items!
<!-- notes -->
Both row 9 and row 15 are legible across the full slide width at the top: sorting purely by descending confidence (rows 9 down to 5) gives you the useless recommendation "Suggest shipping fees (POSTAGE)!" eight times in a row. Checking consequent support (0.818 = 81.8%) and lift (1.17) exposes the trap immediately, whereas row 15 (Fruits → Woodland snack boxes, Lift 3.40) yields a strong cross-selling pair.
:::

---

## Case Study

*Level 2: System Architecture at Scale & Hands-on Practical Analysis*

In our two-part Case Study, we tie together every tool from this chapter. In **Part 1 (System Design at Scale)**, we examine step by step how **Spotify** automatically recommends from over one hundred million tracks using unsupervised embeddings and K-Means (fulfilling our promise from [Lecture 01](/en/01-introduction-and-overview/) to open up the candidate retrieval stage of modern recommender systems). In **Part 2 (Hands-on on Real Data)**, we switch from a global streaming platform to a traditional retail business and apply data cleaning, K-Means customer segmentation, anomaly detection, and association rules together on the open **UCI Online Retail** dataset [@chen2015onlineretail].

:::slides-only{layout="section" minutes="0.5"}
# Case Study Part 1: Spotify
## Unsupervised Learning at Scale for Over 100 Million Songs
:::

### Part 1: Unsupervised Learning at Scale in Spotify Music Recommendations

Why can a streaming service with **over 100 million songs** not solve music recommendation with hand-maintained genre tables or purely supervised learning? Let us run a quick *back-of-the-envelope* calculation (just as in Lecture 01's system design):
- **Manual tagging is impossible:** $100{,}000{,}000 \text{ songs} \times 3 \text{ minutes} = 300{,}000{,}000 \text{ minutes} \approx \mathbf{570 \text{ years}}$ of continuous listening time. No editorial team on earth can tag this catalog by hand for subtle moods.
- **Rigid genres miss real listening contexts:** Broad buckets like *"Pop"*, *"Rock"*, or *"Indie"* fail to deliver accurate recommendations for concrete everyday moments such as *"Deep coding focus at 11 p.m."*, *"Rainy Sunday morning"*, or *"Interval training at the gym"*.
- **Cold-start problem for new artists:** Tens of thousands of new tracks by unknown musicians arrive every day. A system looking solely at global play-count charts would never surface emerging artists.

:::slides-only{minutes="2" subtitle="Case Study Part 1 · Problem Statement"}
### Why Spotify Needs Unsupervised Learning for > 100M Songs
- **Scale reality:** $100\text{M songs} \times 3\text{ min} \approx \mathbf{570\text{ years}}$ of continuous audio; manual curation is impossible.
- **Weakness of rigid genres:** Broad tags like *"Pop"* or *"Electronic"* miss nuanced listening moods (*Focus*, *Late Night*, *Workout*).
- **Cold-start challenge:** New tracks and niche artists start with few plays, yet quickly enter early thematic user playlists [@chen2018spotify].
- **System constraint (from Lecture 01):** Offline training can take hours, yet live playback recommendations must arrive online within **a few milliseconds**!

> **Design Idea:** Instead of editorially curated picks, Spotify leverages millions of **public user playlists** as an implicit collective listening memory.
<!-- notes -->
Let the 570-year calculation sink in and connect directly to System Design from Lecture 01 (Instagram/YouTube): we face a huge catalog (> 100M items) and a strict millisecond latency budget at query time.
:::

How do you turn that into a fully automated recommendation pipeline that responds in milliseconds? For research, Spotify released the **Spotify Million Playlist Dataset** (1 million user-created playlists spanning over 2 million unique tracks as part of the *ACM RecSys Challenge 2018* [@chen2018spotify]). The core industrial architecture combines **embeddings**, **K-Means clustering**, and **Approximate Nearest Neighbors (ANN)** in four consecutive stages (Figure 12):

:::slides-and-book{minutes="2.5" subtitle="Case Study Spotify · System Architecture" title="Overview: The Four-Stage Spotify Recommendation Pipeline"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/diagrams/en/03-spotify-pipeline.drawio.svg" alt="Four-stage architecture pipeline from left to right: 1 implicit raw data from millions of public user playlists, 2 Item2Vec embeddings in a 128-D vector space with multi-hour offline training, 3 K-Means indexing into thousands of mood clusters reducing search space by over 1,000x, 4 real-time recommendation via Approximate Nearest Neighbors in under 20 milliseconds" />
<span class="ml-caption">Figure 12: Interplay of embeddings [@barkan2016item2vec], K-Means [@lloyd1982kmeans], and neighborhood search for fast candidate generation (<em>Candidate Retrieval</em>, cf. Lecture 01 [@covington2016youtube]).</span>
</div>

> **Architectural Trick:** Expensive vector learning and clustering run **offline** in the background; at **online serving time**, the system searches only inside the matching local cluster for nearest neighbors!
<!-- notes -->
Here we close the loop back to Lecture 01 (Instagram & YouTube Candidate Retrieval): in Box 1 emphasize that track co-occurrence reflects genuine listening behavior and mood; in Box 2 explain why 128 dimensions are chosen (expressive enough for subtle nuance, yet compact enough in RAM for millisecond search over 100M vectors).
:::

Let us trace all four stages step by step on a concrete example:

**Step 1 (Unstructured playlists as raw signal) & Step 2 (Transformation into 128-D embeddings):**
Millions of listeners worldwide curate personal playlists around specific moods, such as *"Late Night"* containing `[Blinding Lights, Starboy, The Night We Met]` or *"Synthwave"* containing `[Blinding Lights, Midnight City, Resonance]` (Figure 13). The embedding model (**Item2Vec** [@barkan2016item2vec], analogous to **Word2Vec** [@mikolov2013word2vec]) treats each playlist as a "sentence" and each song as a "word." **Why do engineers in practice often choose $d = 128$ dimensions?** That number strikes a proven engineering trade-off. With only 3 or 10 numbers, thousands of subtle subcultures, languages, and moods across 100 million tracks cannot be separated cleanly. With 4,096 numbers per song, by contrast, memory footprint ($100\text{M} \times 128 \times 4\text{ bytes} \approx 51\text{ GB}$ versus $> 1.6\text{ TB}$!) and lookup latency would explode, while overfitting risk also rises. In 128 dimensions, similar playlist context shows up directly as **small vector distance** (Figure 14): *Blinding Lights* and *Midnight City* receive very similar coordinates, whereas *Sweet Child O' Mine* or *Lofi Study* sit far away:

:::slides-and-book{minutes="1.5" subtitle="Case Study Spotify · Step 1" title="Step 1: Public User Playlists as Implicit Raw Signal"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/03-spotify-step1.png" alt="Step 1 input: five unstructured user playlists including Late Night, Chill Beats, Rock Hits, Synthwave, and Focus & Study, each listing three example song titles" style="background:#ffffff;padding:8px;" />
<span class="ml-caption">Figure 13: Public user playlists as raw signal: co-occurrence captures listening behavior and mood [@chen2018spotify].</span>
</div>

> **Signal Without Hand Labels:** *Blinding Lights* appears alongside *Starboy* and *Midnight City* across thematic playlists; that alone suffices as training signal!
<!-- notes -->
Show the example playlists full size: Blinding Lights appears in both Playlist #1 (Late Night) and Playlist #4 (Synthwave, alongside Midnight City). From millions of co-occurrences like these, the model learns song vectors in the next step.
:::

:::slides-and-book{minutes="1.5" subtitle="Case Study Spotify · Step 2" title="Step 2: Transformation into 128-D Song Embeddings (Item2Vec)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/03-spotify-step2.png" alt="Step 2 embedding table: four songs Blinding Lights, Midnight City, Sweet Child O' Mine, and Lofi Study shown as rows with 128 learned numerical coordinates from Dim 1 to Dim 128" style="background:#ffffff;padding:8px;" />
<span class="ml-caption">Figure 14: Illustrative 128-D song embeddings from Item2Vec [@barkan2016item2vec]: shared playlist context produces small vector distance (<em>Blinding Lights</em> &harr; <em>Midnight City</em>).</span>
</div>

> **Aha Moment:** Not a single one of those 128 columns was named or filled in by a human; the entire vector space emerges unsupervised from playlist co-occurrence!
<!-- notes -->
Show the 128-D table full width: Blinding Lights (0.428, -0.105, +0.891) and Midnight City (0.395, -0.112, +0.844) sit closely together in vector space, whereas Sweet Child O' Mine and Lofi Study point in completely different directions.
:::

**Step 3 (Pre-filtering via K-Means clustering) & Step 4 (Millisecond retrieval via ANN):**
Even with compact 128-D vectors, computing exact distances between the track you are currently playing and **all 100 million catalog songs** for millions of concurrent users would be far too expensive. **K-Means** therefore partitions the 128-dimensional vector space offline into thousands of coarse neighborhood clusters (which humans can inspect in 2D using t-SNE or UMAP, Figure 15). When a student plays *Blinding Lights* (red star in Figure 16), **Approximate Nearest Neighbor (ANN)** search at serving time only needs to inspect the matching local cluster (plus one or two adjacent clusters) and returns the closest vector neighbors (*Midnight City*, *Starboy*, *Resonance*) within a few milliseconds as the next playback suggestions:

:::slides-and-book{minutes="2" subtitle="Case Study Spotify · Step 3" title="Step 3: K-Means Pre-Filtering in Vector Space"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/en/03-spotify-step3.png" alt="Step 3 K-Means pre-filtering in vector space shown as a simplified 2D t-SNE projection with three separated mood clusters: Lo-Fi/Study at top (Coffee Shop, Lofi Study), Synthwave/Pop on the right (Midnight City, Blinding Lights), and Classic Rock at bottom left (Hotel California, Sweet Child O' Mine)" style="background:#ffffff;padding:6px;" />
<span class="ml-caption">Figure 15: K-Means indexing of the 128-D song space (illustrative 2D projection via t-SNE [@vandermaaten2008tsne]): millions of tracks are partitioned offline into thousands of mood clusters.</span>
</div>

> **Important:** The actual K-Means clustering runs inside the 128-dimensional embedding space; the 2D t-SNE projection exists solely for human illustration!
<!-- notes -->
Display the clean, uncluttered graphic and emphasize explicitly: K-Means partitions the 128-D space offline (not the 2D t-SNE plot!) into thousands of local neighborhoods, shrinking the search space by more than 1,000x.
:::

:::slides-and-book{minutes="2" subtitle="Case Study Spotify · Step 4" title="Step 4: Real-Time Search via Approximate Nearest Neighbors (ANN)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/03-spotify-step4.png" alt="Step 4 real-time recommendation via Approximate Nearest Neighbors: a local dashed search radius around the currently playing track Blinding Lights (red star) retrieves #1 Midnight City, #2 Starboy, and #3 Resonance as nearest neighbors" style="background:#ffffff;padding:6px;" />
<span class="ml-caption">Figure 16: Local ANN neighborhood search around the currently playing track (<em>Blinding Lights</em>, schematic 2D view) inside the pre-selected cluster.</span>
</div>

> **Technical & Business Leverage:** Zero manual tagging, millisecond latency thanks to K-Means pre-filtering, and a strong **network effect**: the more playlists users build, the sharper recommendations become!
<!-- notes -->
Instead of computing 100 million distances, ANN inspects only a few thousand candidates around the matching cluster center and returns Midnight City, Starboy, and Resonance in under 20 milliseconds.
:::

*(Glimpse of the full production system: To recommend even a brand-new song that does not yet appear in **any** playlist, Spotify combines these playlist embeddings with audio spectrogram networks from [Lecture 08](/en/08-computer-vision-cnn/) plus a supervised ranking model from Parts II & III that incorporates your personal skip and listening history in the second stage.)*

:::slides-only{layout="section" minutes="0.5"}
# Case Study Part 2: Online Retail
## From Streaming Catalogs to Everyday Business: Segments, Outliers & Baskets
:::

### Part 2: Hands-on Case Study on the UCI Online Retail Dataset

After exploring a global streaming architecture, we deliberately shift perspective to a mid-sized retail company: how do you execute a complete unsupervised analysis step by step on an ordinary order database, moving from messy raw records all the way to actionable customer segments, outlier audits, and market basket rules?

Our basis is the **UCI Online Retail dataset**, published openly under **CC BY 4.0** by **Daqing Chen** (London South Bank University [@chen2015onlineretail]). It records all **541,909 order line items** from a UK-based online retailer of giftware and home accessories between December 1, 2010 and December 9, 2011.

#### Step 1: Inspecting Raw Data & Targeted Data Cleaning

Each row in the raw spreadsheet represents **a single invoice line item** (not an entire order!). Inspecting four sample original rows in Table 2 immediately reveals both the table structure and its hidden traps:

| `InvoiceNo` | `StockCode` | `Description` | `Quantity` | `InvoiceDate` | `UnitPrice` (£) | `CustomerID` | `Country` |
|---|---|---|---|---|---|---|---|
| 536365 | 85123A | WHITE HANGING HEART T-LIGHT HOLDER | 6 | 2010-12-01 08:26 | 2.55 | 17850 | United Kingdom |
| 536365 | 71053 | WHITE METAL LANTERN | 6 | 2010-12-01 08:26 | 3.39 | 17850 | United Kingdom |
| 536365 | 84406B | CREAM CUPID HEARTS COAT HANGER | 8 | 2010-12-01 08:26 | 2.75 | 17850 | United Kingdom |
| **C536379** | D | Discount | **-1** | 2010-12-01 09:41 | 27.50 | 14527 | United Kingdom |

*Table 2: Original excerpt from `Online Retail.xlsx` [@chen2015onlineretail]: the first three rows belong to the same order (`InvoiceNo` = 536365); the fourth row prefixed with `C` is a cancellation or discount entry with a negative quantity.*

A systematic quality audit with `df.isna().sum()` and filter checks (as practiced in Lecture 02) uncovers four data issues that must be handled cleanly before running any algorithm:
1. **9,288 cancellation line items (`InvoiceNo` starting with `"C"`):** Every leading `C` denotes a *Cancellation* (a credit note or returned order with negative quantity). Leaving these rows in would distort revenue totals and count aborted orders as genuine co-purchases in market basket analysis!
2. **1,454 rows without a product description (`Description` is `NaN`)** plus accounting lines with `Quantity <= 0` or `UnitPrice <= 0` (inventory adjustments, free samples).
3. **135,080 rows without a customer ID (`CustomerID` is `NaN`):** Roughly one quarter of all rows come from guest checkouts without a registered account.
4. **Deliberate pipeline fork:** For **customer segmentation (RFM)**, we must aggregate each person's purchases across the entire year, so rows without a `CustomerID` cannot be assigned; after cleaning, **397,884 valid purchase line items from 4,338 unique customers** remain. For **market basket analysis (Step 5)**, however, we only need to know which items appeared on the *same invoice* (`InvoiceNo`); there we intentionally keep guest orders so we do not throw away valuable co-purchase patterns!

```python
import pandas as pd

df = pd.read_excel("Online Retail.xlsx")
df["InvoiceNo"] = df["InvoiceNo"].astype(str)
df["Description"] = df["Description"].str.strip()

# 1. Remove cancellations ("C..."), empty descriptions, and zero/negative quantities or prices
valid = df[
    (~df["InvoiceNo"].str.startswith("C"))
    & df["Description"].notna()
    & (df["Quantity"] > 0)
    & (df["UnitPrice"] > 0)
].copy()
valid["LineTotal"] = valid["Quantity"] * valid["UnitPrice"]

# 2. For customer segmentation: keep only rows with known CustomerID (397,884 rows -> 4,338 customers)
cust_sales = valid.dropna(subset=["CustomerID"]).copy()
```

#### Step 2: Feature Engineering with the RFM Model & Diagnosing Extreme Skew

K-Means cannot group customers directly on a raw line-item table, because a repeat buyer appears across hundreds of separate rows while a one-time shopper appears in just one. We therefore condense the 397,884 rows via `groupby("CustomerID")` into **one profile row per customer** using the three classic **RFM behavioral features** (taking the reference date `ref_date` as one day after the final invoice in the dataset, December 10, 2011):

```python
ref_date = cust_sales["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = cust_sales.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda s: (ref_date - s.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("LineTotal", "sum"),
)
```

Checking `rfm.describe()` across all **4,338 customers** reveals why passing these raw features straight to K-Means would severely distort the result:
- **Recency ($R$, days since last purchase):** Minimum 1 day, median 51 days, mean 92.5 days, maximum 374 days.
- **Frequency ($F$, number of separate orders):** Minimum 1, median 2 orders, 75th percentile 5 orders, yet the maximum reaches **209 orders** (nearly one order every other business day!).
- **Monetary ($M$, total spend in £):** Minimum £3.75, **median £674.50**, 75th percentile £1,661.70, mean £2,054.30, yet the maximum shoots up to **£280,206** (more than **415 times** the typical customer!).

#### Step 3: Why `log1p` + `StandardScaler` Are Indispensable Before `KMeans` (with a Counter-Check)

To make these heavily right-skewed columns, measured in completely different units (days, order counts, British pounds), suitable for Euclidean distance, we chain three carefully matched steps:

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

X_rfm_log = np.column_stack([
    np.log1p(rfm["Recency"]),
    np.log1p(rfm["Frequency"]),
    np.log1p(rfm["Monetary"]),
])
X_rfm_scaled = StandardScaler().fit_transform(X_rfm_log)
rfm["Segment"] = KMeans(n_clusters=4, random_state=0, n_init=10).fit_predict(X_rfm_scaled)
```

- **What does `np.log1p(x)` $= \ln(1 + x)$ do?** The logarithm turns huge absolute pound jumps into **relative orders of magnitude**: the gap between a £50 small buyer and a £500 customer is the same factor of 10 as between £500 and £5,000, or between £5,000 and £50,000. On the raw scale, the first pair sits only £450 apart while the last pair sits £45,000 apart; on the log scale, both distances are identical ($\Delta \approx 2.30$). Adding $+1$ simply prevents undefined logarithms at zero ($\ln(1 + 0) = 0$).
- **What does `StandardScaler` do?** Even after log transformation, log days (ranging from 0.7 to 5.9), log orders (0.7 to 5.3), and log spend (1.6 to 12.5) have different means and spreads. Z-score standardization puts all three axes at mean 0 and standard deviation 1 so K-Means weights recency, loyalty, and spend equally.
- **The stark counter-check (what happens on these exact data *without* `log1p` and `StandardScaler`?):** Run `KMeans(n_clusters=4)` directly on the unprepared raw `rfm` columns, and mathematically only the squared pound column counts: **Cluster 0 swallows 4,300 of the 4,338 customers (99.1%!) into a single giant blob**, while the remaining three clusters merely peel off **31**, **5**, and **2** extreme wholesale accounts. Without `log1p` and `StandardScaler`, you learn literally nothing about 99% of your customer base!

#### Step 4: Value Ranges and Business Strategy for the Four Customer Segments

When we map the four discovered groups back into actual days, order counts, and British pounds, a clear picture of the customer base emerges (Table 3 and Figure 17):

| Human-Defined Segment Name | Customers (Share) | Share of Total Revenue | Last Purchase? (*Recency*: Median & IQR) | Orders (*Frequency*: Median & IQR) | Total Spend? (*Monetary*: Median, IQR & Range) | Concrete Operational Action |
|---|---|---|---|---|---|---|
| **1. Loyal Regulars** | **714** (16.5%) | **64.8%** (~65%) | **8 days** ago (IQR 3–16 days) | **10 orders** (IQR 7–15, up to 209) | Median **£3,739** (IQR £2,361–£6,393, min–max £809–£280,206) | VIP service, early access to new collections, priority shipping; no blanket discounts needed. |
| **2. Solid Buyers** | **1,168** (26.9%) | **23.7%** (~24%) | **57 days** ago (IQR 31–89 days) | **4 orders** (IQR 3–5, up to 14) | Median **£1,352** (IQR £925–£2,030, min–max £322–£77,184) | Seasonal product recommendations (from basket rules!) after ~45 days of inactivity to encourage progression into Loyal Regulars. |
| **3. Occasional Buyers** | **832** (19.2%) | **5.2%** (~5%) | **17 days** ago (IQR 8–25, max 51 days) | **2 orders** (IQR 1–3, up to 7) | Median **£483** (IQR £290–£732, min–max £35–£3,861) | Recent newcomers with small baskets: timely second-purchase incentive or minimum-order threshold for free shipping. |
| **4. Churned** | **1,624** (37.4%) | **6.2%** (~6%) | **174 days** ago (IQR 81–264, up to 374 days) | **1 order** (IQR 1–2, up to 6) | Median **£297** (IQR £164–£438, min–max £4–£2,169) | One-time automated win-back test; avoid wasting expensive ad budget if there is no response. |

*Table 3: Full empirical profile (median, interquartile range Q25–Q75, and minimum–maximum) and derived actions for the four K-Means segments on the UCI Online Retail dataset ($n = 4{,}338$ customers [@chen2015onlineretail]).*

Pay particular attention to the distinction between Segment 3 and Segment 4: both show relatively modest cumulative spend (£483 vs. £297), yet Segment 3 purchased a median of just **17 days** ago (strong growth potential!), whereas Segment 4's last order lies **174 days** (nearly half a year) in the past. Only the three-dimensional combination of $R$, $F$, and $M$ separates promising recent buyers cleanly from dormant accounts (Figure 17):

:::slides-and-book{minutes="3" subtitle="Case Study Part 2 · E-Commerce Practice (UCI Online Retail)" title="From Spotify to Retail: Four RFM Segments for 4,338 Customers"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/03-retail-rfm.png" alt="Two-panel analysis on 4,338 customers of the UCI Online Retail dataset: on the left a scatter plot of recency in days versus logarithmic total spend showing four color-coded segments (Loyal Regulars, Solid Buyers, Occasional Buyers, Churned); on the right a revenue-share bar chart where the 714 Loyal Regulars alone generate 65 percent of total revenue" />
<span class="ml-caption">Figure 17: K-Means (<i>k</i> = 4, after <code>log1p</code> de-skewing &amp; <code>StandardScaler</code>) on 4,338 UCI Online Retail customers [@chen2015onlineretail]: Loyal Regulars (median 8 days, £3,739), Solid Buyers (57 days, £1,352), Occasional Buyers (17 days, £483), Churned (174 days, £297).</span>
</div>

> **Why `log1p` + scaling?** Without preprocessing, K-Means dumps **4,300 of 4,338 customers (99.1%) into a single bucket**; only after de-skewing and scaling do we see that **714 Loyal Regulars (16.5%)** drive **65% of revenue**!
<!-- notes -->
Smooth transition from Spotify to online retail: after 100M songs we now inspect a classic order database (UCI Online Retail, 541,909 rows, 4,338 customers after cleaning cancellations). State the counter-check explicitly: without log1p and StandardScaler, 4,300 customers pile into Cluster 0 and just 31 / 5 / 2 wholesalers fill the other three clusters! With log1p + StandardScaler, Loyal Regulars (median recency 8 days, £3,739) separate cleanly from Solid Buyers (57 days, £1,352), fresh Occasional Buyers (17 days, £483), and Churned accounts (174 days, £297).
:::

#### Step 5: Wholesale Anomalies (`IsolationForest`) & Market Basket Rules (`Apriori`) in Detail

On the exact same dataset, our other two unsupervised tools now answer two immediate follow-up questions from the retail team:

1. **Which individual accounts behave completely differently from ordinary retail shoppers?**
   Running `IsolationForest(n_estimators=100, contamination=0.01, random_state=42)` across the 4,338 customer profiles flags exactly **44 outlier accounts** (shown in yellow in Figure 18). Examining those 44 points on a log-log plot immediately reveals **two economically very different outlier groups**:
   - *Top right (30 to 209 orders, £10,000 to £280,206 revenue):* Commercial **B2B resellers and home-decor stores** using the online shop like a wholesaler; they belong under dedicated account contracts rather than consumer email campaigns.
   - *Top left (only 1 to 2 orders, yet £77,184 and £168,470 in spend!):* Rare single-order mega-purchases. Inspecting those two customer IDs in the raw data exposes a telling quirk of the dataset: both are massive one-off orders (e.g., 80,995 paper craft birds on a single invoice!) that were completely reversed minutes later via a `C`-prefixed cancellation invoice! Without anomaly detection, that accounting glitch would have disappeared unnoticed inside the annual revenue totals of Segment 2 and Segment 1!

:::slides-and-book{minutes="2" subtitle="Case Study Part 2 · Anomaly Detection" title="Wholesale Anomalies in the UCI Online Retail Dataset"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/en/03-retail-anomalien.png" alt="Log-log scatter plot of order count versus total spend for 4,338 Online Retail customers: Isolation Forest marks 44 extreme bulk buyers at top right and top left in yellow" />
<span class="ml-caption">Figure 18: Anomaly detection (1%) via Isolation Forest [@liu2008isolation] on 4,338 customers [@chen2015onlineretail]: separates 44 extreme B2B bulk buyers and canceled mega-order glitches from everyday retail shoppers.</span>
</div>

> **Key-Account & Error Alert:** Top right holds commercial resellers, while top left exposes two extreme one-off orders (£77k & £168k) that were immediately canceled!
<!-- notes -->
Point to both yellow clusters on the log-log plot: top right contains genuine B2B wholesalers (up to 209 orders / £280,000), while top left holds two extreme one-time bookings reversed minutes later by C-prefixed cancellation invoices.
:::

2. **Which specific products belong together as store sets?**
   For UK market basket analysis (18,019 cleaned invoices in `valid`, including guest checkouts across 3,996 products), we pivot all items sharing the same `InvoiceNo` into a Boolean matrix (`True` whenever an item appeared at least once in that basket) and run the **Apriori algorithm** [@agrawal1994apriori] (`mlxtend`):

```python
from mlxtend.frequent_patterns import apriori, association_rules

basket_uk = (
    valid[valid["Country"] == "United Kingdom"]
    .groupby(["InvoiceNo", "Description"])["Quantity"]
    .sum().unstack().fillna(0) > 0
)
freq_items = apriori(basket_uk, min_support=0.02, use_colnames=True)
rules_uk = association_rules(freq_items, metric="lift", min_threshold=1.2)
rules_uk = rules_uk.sort_values("lift", ascending=False)
```

   Incidentally, why does **no** `POSTAGE` trap show up in the UK the way it did on German orders earlier? Because the retailer is based in the United Kingdom and bills domestic parcels without a separate international `POSTAGE` line item, whereas nearly every German export invoice (81.8%) carried `POSTAGE` as its own row! Among the **218 discovered UK rules** at 2% minimum support (confidence up to 90.3%, lift up to 27.20, plotted in Figure 19), cohesive **decor and tableware collections** jump straight off the page:
   - <span style="white-space:nowrap;">`{WOODEN STAR CHRISTMAS SCANDINAVIAN}` &rArr; `{WOODEN HEART CHRISTMAS SCANDINAVIAN}`:</span> Support 2.0% (368 baskets), confidence **76.8%**, **lift 27.20** (bought together over 27 times more often than chance!).
   - *Green + Roses Regency Teacup* &rArr; *Pink Regency Teacup*: Support 2.7% (492 baskets), confidence **70.3%**, **lift 18.04** (customers collecting two colors from the teacup line add the third color 7 out of 10 times).

   From high-lift rules like these, the retailer immediately derives concrete actions: **3-piece bundle discounts on product pages**, automated *"Complete Your Set"* prompts in the cart, and adjacent warehouse bin locations so fulfillment pickers can grab paired items without extra walking.

:::slides-and-book{minutes="2" subtitle="Case Study Part 2 · Market Basket Analysis" title="218 Market Basket Rules in the UCI Online Retail Dataset (UK)"}
<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/en/03-retail-regeln.png" alt="Scatter plot of 218 discovered UK association rules on valid with support on the x-axis, confidence up to 0.90 on the y-axis, and color-encoded lift up to 27.2" />
<span class="ml-caption">Figure 19: Market basket analysis (UK, <code>valid</code>, 18,019 baskets [@chen2015onlineretail]): 218 Apriori rules [@agrawal1994apriori] above 2% support with lift up to 27.2 for targeted cross-selling.</span>
</div>

> **Full Picture:** On the very same raw dataset, data cleaning yields reliable orders, *K-Means* shapes customer strategy, *Isolation Forest* flags B2B edge cases, and *Apriori* generates concrete product pairings!
<!-- notes -->
Point to the glowing yellow peak points at top left: the Scandinavian Christmas decor pair reaches over 27x lift above chance. Together with RFM and Isolation Forest, students see the complete unsupervised toolkit working in concert on a single real dataset!
:::

> **Companion `uv` & Colab Notebook (Hands-on Unsupervised Learning):** Reproduce data cleaning (`valid` vs. `cust_sales`), RFM segmentation including the `log1p` counter-check, `IsolationForest`, `Apriori` (`POSTAGE` trap & 218 UK rules), and the Level 3 challenge (`DBSCAN` & `PCA`) yourself in the exercise notebook ([`03_online_retail_unsupervised.ipynb`](/notebooks/en/exercises/03_online_retail_unsupervised.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/exercises/03_online_retail_unsupervised.ipynb)) and compare your work with the reference solution ([`03_online_retail_unsupervised_solution.ipynb`](/notebooks/en/solutions/03_online_retail_unsupervised_solution.ipynb) · [Solution in Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/solutions/03_online_retail_unsupervised_solution.ipynb)). Locally, simply run `uv sync && uv run jupyter lab` in the project folder.

---

## Summary

*Levels 1 to 2: Critical Assessment & Practical Rules*

:::slides-only{layout="section" minutes="0.5"}
# Summary & Outlook
## Strengths, Limits & Bridge to Supervised Learning (Part II)
:::

### Discover, Do Not Prove: Strengths and Limits of Unsupervised Learning

Let us take clear-eyed stock at the end of **Part I (Fundamentals: Data & Patterns)**. Older practitioner guides sometimes claim Unsupervised Learning is "especially easy to apply" because it saves the chore of labeling training data. The exact opposite holds: **precisely because the right answer $y$ is missing, Unsupervised Learning demands extraordinary methodological care.** A supervised model in [Lecture 04](/en/04-supervised-learning-regression/) tells you straight away in euros or percentages how far off its predictions are; K-Means, by contrast, *always* returns neatly colored clusters, even on pure random noise or unscaled street numbers!

:::slides-only{minutes="2.5" subtitle="Critical Assessment"}
### Discover, Do Not Prove: Strengths & Cost of Unsupervised Learning
<div class="ml-cols">
<div class="ml-card">
<strong>Where Unsupervised Learning Shines</strong>
<ul>
<li><strong>No labels required:</strong> Ready to run directly on unlabeled raw data, logs, and playlists.</li>
<li><strong>Discovers the unknown:</strong> Surfaces novel fraud patterns, hidden segments, and latent moods.</li>
<li><strong>Compresses catalogs:</strong> Embeddings &amp; clusters make millions of items searchable in milliseconds.</li>
</ul>
</div>
<div class="ml-card">
<strong>The Price You Pay</strong>
<ul>
<li><strong>Heavy sensitivity to prep:</strong> Scaling, outliers, distance metric, and <em>k</em> swing results dramatically.</li>
<li><strong>No objective "ground truth":</strong> SSE &amp; silhouette give clues, yet never replace testing against a real goal.</li>
<li><strong>No built-in explanation:</strong> Humans must supply names, causality, and business actions [@james2023islp].</li>
</ul>
</div>
</div>

> **Guiding Principle Closing Part I:** Unsupervised Learning delivers structured **hypotheses and representations**, not finished proofs!
<!-- notes -->
This comparison sharpens critical judgment: calling `.fit_predict` in Python takes one second; assessing whether the resulting clusters are stable, fair, and operationally useful is the real craft.
:::

### Practical Checklist: 5 Rules for Every Unsupervised Project

| Check | Why It Is Indispensable | Typical Beginner Mistake |
|---|---|---|
| **1. Check outliers first, then scale** | Extreme errors distort mean $\bar{x}_j$, standard deviation $s_j$, and every K-Means centroid. | Feeding uncleaned, unscaled raw columns directly into `KMeans().fit()`. |
| **2. Compare multiple $k$ & random seeds** | Elbow, silhouette, and stability across seeds show whether genuine group structure exists at all. | Picking the first $k$ tried and treating smooth boundaries as laws of nature. |
| **3. Question shape assumptions** | K-Means finds only convex ("spherical") clouds; test `DBSCAN` on chains, geospatial data, or noise. | Applying K-Means blindly to geographic coordinates or time series. |
| **4. Interpret 2D projections locally only** | t-SNE and UMAP reveal neighborhood islands, yet distort island sizes and global gaps. | Measuring distances on a 2D t-SNE plot or training K-Means on top of it. |
| **5. Filter basket rules by lift** | High *confidence* frequently comes solely from ubiquitous bestsellers or shipping fees (`POSTAGE`). | Sorting rules strictly by *confidence* and recommending trivialities. |

---

## Outlook

*Beyond Lecture Level & Start of Part II*

Two modern developments have turned the core ideas of this lecture into engines of modern AI:
- **Self-Supervised Learning & Contrastive Embeddings:** Large language models ([Lecture 10](/en/10-sequences-transformers-llms/)) and modern vision-language models such as *CLIP* [@radford2021clip] do not begin training with millions of expensive manual labels; instead, they convert unlabeled raw data into billions of fill-in-the-blank or neighborhood tasks (*"Which word follows in context?"*, *"Which image and caption belong close together in embedding space?"*). That is the direct scaling of the *Word2Vec* and *Item2Vec* principle onto deep Transformer architectures.
- **Vector Databases & Retrieval-Augmented Generation (RAG):** Because not only songs but entire textbooks, PDFs, contracts, and images can now be stored as high-dimensional embeddings, enterprise AI systems rely on the exact same **Approximate Nearest Neighbor search** as Spotify (such as *HNSW* graphs [@malkov2020hnsw] or product-quantized K-Means indexes in *FAISS* [@johnson2021faiss], *pgvector*, or *Qdrant*) to fetch the most relevant text passages for a language model in milliseconds ([Lecture 11](/en/11-generative-ai-in-practice/)).

With that, we conclude **Part I (Fundamentals: Data & Patterns)**. In [Lecture 04 (Supervised Learning I: Regression)](/en/04-supervised-learning-regression/), we open the next major chapter: what becomes possible once we actually know the **true target value $y$** alongside our features $X$ (such as real estate prices, revenues, or diagnoses), and through what universal mechanism does a machine *learn* from its own prediction errors?

:::slides-only{minutes="2.5" subtitle="Outlook & Start of Part II"}
### Outlook & Next Week (Lecture 04: Supervised Learning I)
<div class="ml-cols">
<div class="ml-card">
<strong>Beyond Lecture Level</strong>
<ul>
<li><strong>Self-Supervised Learning:</strong> Scales Word2Vec/Item2Vec context learning to foundation models like CLIP [@radford2021clip] (Lecture 10).</li>
<li><strong>Vector databases (HNSW [@malkov2020hnsw], FAISS [@johnson2021faiss]):</strong> Spotify's millisecond ANN search powers modern <em>RAG systems</em> (Lecture 11).</li>
</ul>
</div>
<div class="ml-card">
<strong>Next Week: Start of Part II!</strong>
<ul>
<li><strong>From <em>X</em> to (<em>X</em>, <em>y</em>):</strong> The algorithm sees the true target (e.g., actual rent or house prices).</li>
<li><strong>Loss functions:</strong> How a model measures its own prediction error.</li>
<li><strong>Gradient Descent:</strong> The universal learning engine behind ML and Deep Learning!</li>
</ul>
</div>
</div>

> **Next Week (Lecture 04):** How does a model actually *learn* from mistakes? We open the engine hood of Supervised Learning!
<!-- notes -->
Wrap up Part I cleanly: Lecture 01 framed the system perspective, Lecture 02 established human data craft, and Lecture 03 showed how machines discover structure and embeddings without labels. Starting in Lecture 04 (Part II), machines learn targeted predictions from known target values y!
:::

---

## Self-Test and Exercises

*Levels 1 to 3: Comprehension, Application & System Analysis*

Test your understanding across three levels of difficulty:

**Level 1 (Comprehension):**

1. What fundamentally separates **Unsupervised Learning** from Supervised Learning, and why can a smartphone group faces automatically yet fail to name them on its own?
2. Why does monthly income account for **99.9%** of Euclidean distance on the unscaled loan data, and how does **z-score standardization** solve this problem?
3. Using the `POSTAGE` example from the Online Retail dataset, explain why an association rule with **95.8% confidence** can still be practically useless, and name the metric that exposes the mistake.

**Level 2 (Application):**

4. Open the K-Means experiment (`03_clustering_scaling.py`) in the *In Detail* section first: set $k = 4$, run K-Means to convergence once **without** and once **with** scaling, and compare the cluster sizes and shapes. Next, open the Isolation Forest experiment (`03_isolation_forest.py`) in the *Anomaly Detection* section and compare 0%, 2%, and 12% expected anomaly share.
5. Which unsupervised method do you choose in each scenario and why: (a) grouping GPS coordinates of shared e-scooters in a city along winding riverside streets while flagging stray scooters parked in a park as noise; (b) monitoring 10,000 sensor readings from a turbine for sudden malfunctions without prior failure labels; (c) linearly compressing 50 strongly correlated questionnaire items from a psychology study into three main factors?

**Level 3 (Deep Dive & Critical System Analysis):**

6. A data analyst projects 50,000 customer profiles with 80 columns down to two dimensions using **t-SNE**, then runs **K-Means with $k = 5$** on those two t-SNE coordinates, and reports to the executive board: *"Group A and Group B sit twice as far apart on the plot as Group A and C; moreover, by diameter, Group D is our most homogeneous segment."* Identify **three methodological errors** in this reasoning and propose a sound pipeline.

:::vertiefung{title="Solution Hints for the Self-Test (all 6 exercises)"}
1. **Unsupervised vs. supervised & photo app:** In Unsupervised Learning, only input features $X$ exist without target values $y$. The photo app computes a high-dimensional embedding for each face and groups nearby vectors into clusters (Person 1, Person 2); which real-world name belongs to Person 1 is not present in the pixels and must be supplied as a label by a human.
2. **99.9% income dominance & z-score:** Because Euclidean distance squares differences ($\Delta \text{Income}^2 \approx 2{,}000^2 = 4{,}000{,}000$ vs. $\Delta \text{Loan}^2 \approx 100^2 = 10{,}000$), whichever column holds larger numeric values drowns out the rest. Z-score standardization $z_{i,j} = (x_{i,j} - \bar{x}_j)/s_j$ puts every column at mean $0$ and standard deviation $1$, so deviations are measured fairly in standard deviations.
3. **Confidence trap (`POSTAGE`):** `Confidence(A -> B) = P(B | A)` measures only how often `POSTAGE` appears *when* `Snack Boxes` were bought (95.8%). Because `POSTAGE` already appears on 81.8% of *all* German orders, its baseline probability was nearly just as high beforehand. Only **Lift** $= 0.958 / 0.818 = 1.17$ (close to $1.0$) reveals that almost no extra purchase affinity exists.
4. **Interactive experiments:** Without scaling at $k = 4$, `03_clustering_scaling.py` produces four purely vertical income bands (with one very large cluster on the left and a tiny one on the right). With standardization enabled, mid-income applicants cleanly split into low-loan versus high-loan groups. In `03_isolation_forest.py`, the slider flags exactly 0 points at 0%, roughly 12 points at 2%, and roughly 74 points at 12%: the number of flagged outliers tracks your `contamination` setting directly.
5. **Method selection:** (a) **DBSCAN**, because riverside streets form non-convex, elongated shapes and stray park scooters should be flagged as noise (label -1); (b) **Isolation Forest**, because it quickly isolates rare deviations across many dimensions without labeled failure history; (c) **Principal Component Analysis (PCA)** after standardization, because it linearly compresses correlated variables along maximum variance onto a few orthogonal principal axes.
6. **Three flaws in the t-SNE pipeline:** (1) *Over-interpreting global distances:* In t-SNE, wide gaps between separate islands are not metrically comparable ("twice as far apart" is invalid). (2) *Over-interpreting island size:* t-SNE artificially equalizes local densities, so visual diameter does not reflect a segment's true variance. (3) *Clustering on 2D t-SNE:* t-SNE can fabricate spurious islands from random noise and the `perplexity` setting. *Sound pipeline:* Transform features appropriately and scale with `StandardScaler` $\rightarrow$ optionally apply moderate linear pre-compression with **PCA** (e.g., 15–20 principal components explaining > 90% of variance) $\rightarrow$ run **K-Means / DBSCAN** in that space and validate with silhouette + domain profiles $\rightarrow$ use t-SNE/UMAP strictly *at the very end* for 2D color-coded visualization.
:::

---

## References and Further Reading

### References

<!-- bibliography -->

### Annotated Reading Recommendations & Further Links

#### Annotated Reading Recommendations
- **Open-access textbook starting point:** *James, Witten, Hastie, Tibshirani & Taylor (2023, ISLP, Chapter 12: Unsupervised Learning)* [@james2023islp] explains PCA, K-Means, and hierarchical clustering with clear Python examples and is freely available at [statlearning.com](https://www.statlearning.com/).
- **Classics on clustering & quality metrics:** *Lloyd (1982)* [@lloyd1982kmeans] and *MacQueen (1967)* [@macqueen1967kmeans] are the two foundational K-Means papers; *Arthur & Vassilvitskii (2007)* [@arthur2007kmeanspp] establish today's standard `k-means++` initialization; *Thorndike (1953)* [@thorndike1953elbow] laid the groundwork for the elbow heuristic, *Rousseeuw (1987)* [@rousseeuw1987silhouettes] introduced silhouette analysis, and *Ester et al. (1996)* [@ester1996dbscan] presented DBSCAN for arbitrarily shaped clusters with noise.
- **Anomaly detection, projection, embeddings & market baskets:** *Liu, Ting & Zhou (2008)* [@liu2008isolation] is the surprisingly readable original paper on Isolation Forest; *Pearson (1901)* [@pearson1901pca], *van der Maaten & Hinton (2008)* [@vandermaaten2008tsne], and *McInnes, Healy & Melville (2018)* [@mcinnes2018umap] form the foundation for PCA, t-SNE, and UMAP (illustrated on the UCI digits dataset by *Alpaydin & Kaynak, 1998* [@alpaydin1998digits]); *Firth (1957)* [@firth1957synopsis], *Mikolov et al. (2013)* [@mikolov2013word2vec], *Barkan & Koenigstein (2016)* [@barkan2016item2vec], *Bolukbasi et al. (2016)* [@bolukbasi2016debiasing], and *Chen et al. (2018)* [@chen2018spotify] trace the path from word to song embeddings along with their bias risks; *Agrawal, Imieliński & Swami (1993)* [@agrawal1993association] founded market basket analysis and *Agrawal & Srikant (1994)* [@agrawal1994apriori] introduced the Apriori algorithm (demonstrated on *Chen's UCI Online Retail dataset* [@chen2015onlineretail]); *Malkov & Yashunin (2020)* [@malkov2020hnsw] and *Johnson, Douze & Jégou (2021)* [@johnson2021faiss] document fast ANN search structures; and *Keegan & Eastwood (2023)* [@keegan2023xandr] expose the societal flip side of automated profiling through the Xandr investigation.

#### Further Links

- [Visualizing K-Means Clustering (Naftali Harris)](https://www.naftaliharris.com/blog/visualizing-k-means-clustering/): Interactive simulator where you place starting centroids yourself and watch K-Means run across diverse point shapes.
- [Visualizing DBSCAN Clustering (Naftali Harris)](https://www.naftaliharris.com/blog/visualizing-dbscan-clustering/): Clear live animation showing how radius `eps` and `minPoints` grow density-based clusters step by step.
- [How to Use t-SNE Effectively (Distill.pub)](https://distill.pub/2016/misread-tsne/): Essential interactive article explaining why cluster sizes and distances in t-SNE can mislead.
- [Embedding Projector (Google / TensorFlow)](https://projector.tensorflow.org/): Interactive in-browser 3D explorer for rotating real word and image embeddings via PCA, t-SNE, and UMAP and searching nearest neighbors.
- [UCI Machine Learning Repository: Online Retail Dataset (CC BY 4.0)](https://archive.ics.uci.edu/dataset/352/online+retail): Official dataset page for our e-commerce case study.
