---
id: "08"
order: 8
act: 3
title: "Computer Vision: CNNs, Data Augmentation & Transfer Learning"
subtitle: "How Machines Understand Images and Recognize Patterns More Efficiently with Pre-Trained Knowledge"
leitfrage: "How do machines \"see\" images? How do we leverage pre-trained knowledge, and what does it buy us?"
duration: "90 min"
hasSlides: true
maxSlides: 36
maxMinutes: 95
status: "ready"
---

## Overview and Relevance

*Level 1: Getting Started*

When you unlock your smartphone in the morning with a glance, when a car camera detects a mud-splattered speed limit sign in the rain, when a production line rejects solar cells with hairline cracks, or when a digital microscope screens thousands of red blood cells for malaria parasites [@rajaraman2018malaria; @reeschanner2023malaria], a specialized branch of Deep Learning is solving the same core problem behind the scenes: **Computer Vision**. For humans, recognizing a dog, a face, or a purple dot inside a cell feels effortless because roughly one third of our cerebral cortex is dedicated to visual processing [@hubel1962receptive]. For a computer, however, a photo initially contains neither a "dog" nor a "cell", only a massive grid of millions of individual brightness and color numbers.

Why is the **Multi-Layer Perceptron (MLP)** from **[Lecture 07](/en/07-neural-networks/)** not enough here? On our 1,152 smartphone sensor readings, a fully connected MLP could still learn without trouble. A single modern smartphone photo at **48 megapixels**, however, consists of 48,000,000 pixels times three color channels (**Red, Green, Blue**), which comes to **144 million input numbers** per image! If we flattened such a photo and fed it into a single hidden layer with just 1,000 nodes, that first layer alone would have to learn **144 billion connection weights**. Worse still, if the photographed object shifts just ten pixels to the right, every number moves to completely different input nodes, leaving a fully connected MLP staring at what looks like a brand-new dataset.

This eighth chapter introduces the two core ideas that allow modern vision AI to overcome both obstacles:
1. **Convolutional Neural Networks (CNNs):** Instead of rigidly wiring every pixel to every node, tiny learnable filter windows (often just 3 × 3 pixels wide) slide across the entire image like a magnifying glass [@fukushima1980neocognitron; @lecun1998lenet]. They share their small set of weights across every spatial position and compress pixels step by step from simple edges to textures to full objects (our **core thesis of compression** from **[Lecture 01](/en/01-introduction-and-overview/)** in its purest form).
2. **Transfer Learning:** In professional practice, almost nobody trains a large vision network from scratch. Instead, we adopt a **pre-trained backbone** that has already acquired a general understanding of edges, shapes, and surfaces from millions of images [@deng2009imagenet; @yosinski2014transferable], and use **PyTorch** to adapt only the top layers to our specific task. This often cuts training time, compute costs, and the number of required images by more than 90%.

:::slides-only{minutes="2.5" subtitle="Why classical networks fail on pixel grids and two concepts solve the problem"}
### Computer Vision in Everyday Life and the Core Idea of Modern Image Models
- **Everyday relevance:** Smartphone face unlock, traffic sign recognition in vehicles [@ciresan2012mcdnn], optical quality inspection, and radiology & microscopy [@rajaraman2018malaria].
- **Limits of fully connected MLPs (Lecture 07):** A single 48-megapixel color photo contains **144 million RGB numbers**; a fully connected MLP explodes in parameter count and fails on even slightly shifted objects.
- **Idea 1 (CNNs):** Small learnable filters (3 × 3) slide across the image and detect patterns **regardless of position** [@fukushima1980neocognitron; @lecun1998lenet].
- **Idea 2 (Transfer Learning):** In practice, almost nobody starts from zero: we adopt networks pre-trained on millions of images [@deng2009imagenet; @yosinski2014transferable] and adapt them efficiently.

> Computer Vision combines spatial compression (small shared filters instead of billions of individual weights) with pre-trained prior knowledge (**Transfer Learning**).
<!-- notes -->
Clear contrast to Lecture 07: last week we had 1,152 sensor readings per time window. Today even a single smartphone photo has over 100,000 times as many numerical values! That is precisely why we need an architecture that exploits the two-dimensional neighborhood of pixels.
:::

After this eighth chapter, you will be able to:
1. Explain how digital images are represented and normalized as three-dimensional **tensors `(channels, height, width)`** and why fully connected MLPs fail due to **parameter explosion** and lack of **translation robustness**.
2. Trace the mechanics of a **2D convolutional layer (`nn.Conv2d`)** with **kernel**, **stride**, and **padding**, as well as **Max-Pooling** and **Global Average Pooling** [@lin2014nin], using concrete numerical examples [@fukushima1980neocognitron; @weng1993cresceptron; @lecun1998lenet].
3. Choose **Data Augmentation** techniques appropriately for your domain and explain why synthetic image variants may be generated **exclusively on the training data** (**Lecture 06**).
4. Apply the two-phase **Transfer Learning** workflow (**Phase 1: frozen feature extraction** vs. **Phase 2: targeted fine-tuning with a small learning rate**) and evaluate major architectures (**VGG16** [@simonyan2015vgg], **ResNet50** [@he2016resnet], **MobileNetV2** [@sandler2018mobilenetv2], **EfficientNet** [@tan2019efficientnet]) by accuracy, depth, model size, and speed.
5. Implement a leakage-free medical case study in **PyTorch** (with automatic acceleration on NVIDIA `CUDA` or Apple Silicon `MPS`) on **27,558 real malaria cell images** [@rajaraman2018malaria], diagnose common practical pitfalls (**wrong channel scaling, Domain Shift, patient leakage**), and bridge to **Vision Transformers** [@dosovitskiy2021vit] and **Explainable AI (Lecture 09)**.

---

## Quick Introduction

*Level 1: Getting Started*

:::slides-only{layout="section" minutes="0.5"}
# 1. Quick Introduction
## How Computers See Images & Why MLPs Fail on Them
:::

### How Does a Computer "See" an Image? Pixel Matrices and RGB Channels

Zoom far enough into any digital photo and the scene dissolves into a checkerboard of tiny solid-colored squares: **pixels** (short for *picture elements*).

- **Grayscale images (1 channel):** A black-and-white image of height $H$ and width $W$ is a two-dimensional matrix of numbers with shape $(1, H, W)$. In standard 8-bit image files (`.jpg`, `.png`), each pixel stores an integer between **0 (pure black)** and **255 (pure white)**, giving $2^8 = 256$ levels in total *(watch out for a common off-by-one mistake: because counting starts at 0, the maximum pixel value is **255**, not 256!)*.
- **Color images (3 RGB channels):** A standard color photo stacks three such brightness grids directly on top of one another: one channel for **Red (R)**, one for **Green (G)**, and one for **Blue (B)**. Wherever all three channels hold 255, we see white; wherever Red and Blue are high while Green is low, we get the exact shade of purple we will soon see in stained malaria parasites under the microscope. In **PyTorch**, each single image is stored by default in the order **`(Channels C, Height H, Width W)`** (for example, `(3, 224, 224)`), and a mini-batch of $B = 32$ images is stored as a four-dimensional tensor `(32, 3, 224, 224)` *(in older libraries such as Keras/PIL you will often encounter `(H, W, C)`; `torchvision` handles this axis swap automatically on load)*.
- **Mandatory normalization step (why raw 0 to 255 values slow down learning):** Feeding unscaled pixel values up to 255 directly into a layer produces large, strictly positive sums right at the first dot product $\sum w_i x_i$. This has two severe drawbacks: first, it pushes activations into extreme ranges so gradients swing wildly and force you to keep the learning rate artificially tiny; second, strictly positive inputs ($x_i \ge 0$) force all weights of a neuron to increase or decrease together in a single step, creating a slow zigzag path across the loss landscape (see **Lectures 04 & 07**). Every vision training run therefore starts with a two-step normalization (Figure 1):
  1. **Scaling (`ToTensor`):** Dividing every integer by **255.0** maps the grid [0..255] losslessly to floating-point values in [0.0..1.0].
  2. **Per-channel standardization (`Normalize`):** For each color channel $c \in \{R, G, B\}$, we subtract the channel mean $\mu_c$ and divide by the channel standard deviation $\sigma_c$: $x_c^{\text{norm}} = (x_c - \mu_c) / \sigma_c$. All inputs then fluctuate symmetrically around **0** (with standard deviation 1). In **Transfer Learning**, you must plug in the exact original pre-training statistics here (for **ImageNet** [@deng2009imagenet]: $\mu = [0.485,\; 0.456,\; 0.406]$ and $\sigma = [0.229,\; 0.224,\; 0.225]$) so the pre-trained filters encounter the exact value distribution their weights were calibrated on.

:::slides-and-book{minutes="2.0" subtitle="From microscope photo through 8-bit pixel integers and three RGB grids to a normalized PyTorch tensor" title="How Does a Computer “See” an Image? From Photo to 3D Tensor"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/08-bild-als-rgb-tensor.png" alt="Four-step visual strip on a real infected NIH blood cell: 1. Color photo (128x128 pixels = 49,152 color values with a yellow zoom box on the parasite), 2. Zoomed 6x6 pixel patch showing the integer 8-bit brightness values of the green channel between 71 and 143, 3. Decomposition into the three-dimensional PyTorch tensor (C=3, H, W) of three separate brightness grids R, G, and B, 4. Histogram after normalization (x/255 minus mu divided by sigma), centered around 0 for stable gradients" />
<span class="ml-caption"><strong>Figure 1:</strong> From digital photo to training-ready 3D tensor <code>(C = 3, H, W)</code> in four steps: every color image consists of three stacked integer grids (0..255; Panel 2 shows the green channel) that are scaled to [0, 1] and standardized per channel around 0 before training.</span>
</div>

> To a computer, a photo is not a meaningful scene; it is a three-dimensional tensor `(C, H, W)` of hundreds of thousands to millions of normalized numbers.
<!-- notes -->
This four-step strip shows the full path at a glance: on the left the blood cell, next to it in the 6x6 zoom the actual 8-bit integers of the green channel between 71 (dark parasite) and 143 (bright cytoplasm), then the three separate color matrices R, G, B, and on the far right the distribution centered around 0 after (x/255 - mu) / sigma.
:::

:::slides-only{minutes="2.0" subtitle="Digital images as number cubes & mandatory normalization"}
### Pixel Tensors, RGB Channels & Normalization in PyTorch
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. From Photo to 3D Number Cube</strong>
<ul>
<li><strong>Grayscale:</strong> 1 grid <code>(1, H, W)</code> from <strong>0 (black) to 255 (white)</strong> (256 levels starting at 0!).</li>
<li><strong>Color image (RGB):</strong> 3 grids for <strong>Red, Green, Blue</strong> → PyTorch shape <code>(C, H, W)</code>, batch <code>(B, C, H, W)</code>.</li>
<li><strong>Axis swap:</strong> <code>torchvision</code> converts PIL/NumPy <code>(H, W, C)</code> to <code>(C, H, W)</code> automatically.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>2. Why Normalization Remains Mandatory (Lecture 07)</strong>
<ul>
<li><strong>1. Scale (<code>ToTensor</code>, / 255.0):</strong> Maps raw pixels from [0..255] losslessly into [0.0..1.0].</li>
<li><strong>2. Center (<code>Normalize</code>, (<em>x</em> − <em>μ</em>) / <em>σ</em>):</strong> Mean 0, standard deviation 1 per channel → stable gradients.</li>
<li><strong>Transfer Learning:</strong> Always normalize with the exact original pre-training statistics (e.g., ImageNet)!</li>
</ul>
</div>
</div>
</div>

> **Practical rule:** Raw 8-bit pixels (0..255) stall gradients; `ToTensor` and per-channel `Normalize` are mandatory before every image training run.
<!-- notes -->
Reinforce the two steps briefly: first the PyTorch axis order `(C, H, W)` instead of `(H, W, C)` in older Keras/PIL pipelines, and second the reason for normalizing to mean 0 and standard deviation 1, just like tabular features in Lectures 04 and 07.
:::

### Why Fully Connected MLPs Fail on Images

Suppose we want to detect reliably from photos whether a dog is present or whether a blood cell carries a malaria parasite. Even on small standard images of 224 × 224 pixels (3 × 224 × 224 = 150,528 numbers), the fully connected MLP from **Lecture 07** runs into two fundamental barriers:

1. **Parameter explosion (loss of spatial neighborhood):** To feed an image into `nn.Linear`, you have to flatten the 2D grid into one long 1D vector of 150,528 numbers (`Flatten`). The network immediately forgets that pixel (10, 15) sits directly above pixel (11, 15)! Connecting those 150,528 inputs fully to a first hidden layer of 1,000 nodes creates $(150{,}528 + 1) \times 1{,}000 = \mathbf{150{,}529{,}000}$ weights in layer 1 alone (roughly 600 MB of memory just for the first layer). On normal-sized datasets, such an oversized network immediately memorizes random background artifacts (**massive overfitting**).
2. **Lack of translation robustness (*Translation Invariance / Equivariance*):** Look at the two real Labrador photos in Figure 2 (left): both obviously show the same dog breed, yet viewing angle, posture, lighting, framing, and grass background differ completely. Compare Photo A and Photo B **pixel by pixel at fixed coordinates**, and almost no single input value matches! A fully connected MLP that learned a dog-ear edge at coordinates (45, 30) in Photo A has to relearn that exact same edge from scratch through completely different weights at position (50, 95). Likewise, in microscopy a malaria parasite can sit in the upper left, in the center, or right along the bottom cell border: a diagnosis must never depend on which pixel address the target pattern happens to occupy.

:::slides-only{minutes="2.5" subtitle="Two fundamental hurdles for image data"}
### Why Do Fully Connected MLPs (Lecture 07) Fail on Photos?
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Problem 1: Parameter Explosion</strong>
<ul>
<li>Even a modest 224 × 224 RGB image has <strong>150,528 input values</strong> (a 48 MP photo: 144M!).</li>
<li>Fully connected layer with 1,000 nodes:<br/>150,528 × 1,000 + 1,000 ≈ <strong>150.5M weights in layer 1 alone!</strong></li>
<li><strong>Result:</strong> Huge memory footprint &amp; immediate memorization of accidental pixel patterns.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Problem 2: Rigid Pixel Coordinates</strong>
<ul>
<li><code>Flatten</code> destroys 2D neighborhood structure (above/below/adjacent is lost).</li>
<li><strong>Real-world photo variance:</strong> Position, perspective, rotation, zoom, orientation &amp; lighting constantly change.</li>
<li><strong>Result:</strong> Shift an object by a few pixels and its features land on completely different MLP weights!</li>
</ul>
</div>
</div>
</div>

> A fully connected MLP only checks rigid coordinates (*"Which color sits at exact pixel address (45, 30)?"*) instead of recognizing a target pattern regardless of where it appears in the image.
<!-- notes -->
In our malaria experiment later, we will prove this with real numbers: even a fully connected MLP with over 3.1 million parameters barely clears 68% accuracy on unseen patient cells because the parasite sits in a different spot inside every cell!
:::

:::slides-and-book{minutes="2.5" subtitle="Same object, different pixels: solved by local filters" title="Visual Variance & Local Edge Extraction on a Real Photo"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/08-bild-invarianz-und-sobel.png" alt="Four-panel comparison on two real Labrador photographs: 1. Labrador Photo A (facing left in tall grass), 2. Labrador Photo B (different pose and angle on lawn, shifting nearly every pixel), 3. Output of a PyTorch Conv2d convolution for vertical edges (Sobel X + ReLU with only 9 weights highlights legs, chest, and muzzle anywhere in the image), 4. Output for horizontal edges (Sobel Y + ReLU highlights back, belly, and paws regardless of location)" />
<span class="ml-caption"><strong>Figure 2:</strong> Two real photos of a Labrador (Panels 1 &amp; 2; original photos: Wikipedia / Wikimedia Commons, CC BY-SA 3.0 / Public Domain) differ at nearly every fixed pixel coordinate. A local 3 × 3 convolution (<code>nn.Conv2d</code> in PyTorch, Panels 3 &amp; 4), by contrast, needs only <strong>9 numbers</strong> to highlight vertical or horizontal contours reliably anywhere in the frame.</span>
</div>

> **Key principle (Panels 3 & 4):** A single 3 × 3 filter of just 9 weights detects every vertical or horizontal contour across the entire photo, regardless of whether the object is on the left, in the center, or on the right.
<!-- notes -->
Point to Panels 1 and 2: to a human eye, both are instantly "yellow Labrador". To a rigid pixel grid at position (100, 100), the left image has pale fur and the right has green grass. Point to Panels 3 and 4: just two tiny 3x3 filters peel crisp outlines of the back, legs, and head straight out of hundreds of thousands of color values!
:::

### The Core Idea and History of Convolutional Neural Networks (CNNs)

How does nature get from raw light hitting the retina to object recognition? In the late 1950s and early 1960s, future Nobel laureates **David Hubel and Torsten Wiesel** discovered that neurons in the primary visual cortex do not respond to the entire visual field at once; instead, each neuron monitors only a tiny local window (its **receptive field**) [@hubel1962receptive]. *Simple cells* fire for edges at a specific orientation, while downstream *complex cells* pool those signals and become insensitive to small spatial shifts.

Researchers translated this exact design principle step by step into trainable artificial networks [@schmidhuber2022history]:
- **1979 / 1980 (Birth of the CNN architecture):** Japanese computer scientist **Kunihiko Fukushima** (who had already introduced `ReLU` in 1969, see **Lecture 07**) designed the **Neocognitron**, the first deep convolutional network alternating feature and downsampling layers for shift-tolerant pattern recognition [@fukushima1980neocognitron], trained at the time with unsupervised local learning rules.
- **1987 to 1998 (Weight Sharing, Backpropagation & Max-Pooling):** **Alexander Waibel et al.** were the first to combine sliding filters and **weight sharing** successfully with Backpropagation in **Time-Delay Neural Networks (TDNN)** [@waibel1989tdnn]. Starting in **1989/1998**, **Yann LeCun et al.** applied end-to-end Backpropagation-trained 2D convolutional networks (**LeNet**) to handwritten ZIP codes and bank checks [@lecun1998lenet], while **Juyang Weng et al. (1992/1993)** introduced today's ubiquitous **Max-Pooling** in the **Cresceptron** [@weng1993cresceptron].
- **2011 / 2012 (The GPU breakthrough):** For years, deep CNNs were considered too computationally expensive for high-resolution everyday photos. Starting in **2011**, **Dan Cireșan, Ueli Meier, and Jürgen Schmidhuber** at the Swiss research institute IDSIA demonstrated that deep Max-Pooling CNNs trained rapidly on graphics cards (GPUs) (**DanNet / MCDNN**) won international vision competitions and, at 99.46% accuracy on German traffic sign recognition (*GTSRB*), beat human error rates for the first time [@ciresan2012mcdnn; @schmidhuber2022history]. Shortly afterward (**fall 2012**), **Alex Krizhevsky, Ilya Sutskever, and Geoffrey Hinton** used **AlexNet** (also a GPU-trained CNN with ReLU and Dropout) on the large **ImageNet** database (1.28 million photos across 1,000 object classes [@deng2009imagenet]) to slash the top-5 error rate from 26.2% to 15.3% [@krizhevsky2012alexnet], igniting the global Deep Learning wave across industry and academia.

Every **Convolutional Neural Network (CNN)** rests on **three simple design principles**:
1. **Local connectivity:** Each filter examines only a small neighborhood (such as 3 × 3 pixels) rather than the entire image at once.
2. **Weight sharing:** The exact same 3 × 3 filter scans every position in the image using the exact same 9 weights. This simultaneously delivers **massive parameter savings** and **translation equivariance** (*if the parasite moves right in the image, its activation peak shifts right by the exact same amount in the output map*).
3. **Hierarchical compression:** Stacked blocks progressively shrink spatial resolution while building richer features: **Layer 1 detects edges and color contrasts → Layer 2 detects textures, arcs, and rings → Layer 3 detects object parts → the classification head makes the decision**.

:::slides-only{minutes="2.5" subtitle="Three design principles & historical milestones"}
### Core Idea & History of Convolutional Neural Networks (CNNs)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Three Principles Instead of Full Connectivity</strong>
<ol>
<li><strong>Local windows:</strong> Each filter inspects only immediate neighbors (e.g., 3 × 3).</li>
<li><strong>Weight sharing:</strong> The same filter slides across the entire image → detects patterns anywhere with <strong>few parameters</strong>!</li>
<li><strong>Hierarchy:</strong> Early layers learn edges, middle layers shapes, deep layers whole objects.</li>
</ol>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Historical Lineage [@schmidhuber2022history]</strong>
<ul>
<li><strong>1962 Hubel &amp; Wiesel:</strong> Receptive fields in the visual cortex [@hubel1962receptive].</li>
<li><strong>1980 Fukushima:</strong> <em>Neocognitron</em> (first CNN hierarchy) [@fukushima1980neocognitron].</li>
<li><strong>1989–98 Waibel / LeCun / Weng:</strong> Weight sharing + Backprop (<em>TDNN</em> [@waibel1989tdnn], <em>LeNet</em> [@lecun1998lenet]) &amp; <em>Max-Pooling</em> [@weng1993cresceptron].</li>
<li><strong>2011/12 GPU breakthrough:</strong> Cireșan, Meier &amp; Schmidhuber (superhuman traffic sign recognition [@ciresan2012mcdnn]) &amp; <em>AlexNet</em> on ImageNet [@deng2009imagenet; @krizhevsky2012alexnet].</li>
</ul>
</div>
</div>
</div>

> A CNN replaces billions of fixed-position weights with a few movable filters that reuse their learned patterns at every location in the image.
<!-- notes -->
This historical timeline gives students a clear sense of how science progresses: the architectural idea dates back to 1980 (Fukushima) and the late 1980s (Waibel, LeCun), but it only took off at scale in 2011/2012 once fast GPUs (Cireșan/Schmidhuber, Krizhevsky/Hinton) and millions of labeled photos (ImageNet by Fei-Fei Li and Jia Deng) came together (our four pillars from Lecture 01!).
:::

---

## In Detail

*Level 2: Application & Mechanics*

:::slides-only{layout="section" minutes="0.5"}
# 2. CNN Building Blocks & Data Augmentation
## Convolution, Pooling, Feature Hierarchy & Training Variants
:::

### Building Blocks 1 & 2: The Convolutional Layer (`Conv2d`) and Pooling (`MaxPool2d`)

Let us walk through a small numerical example to see exactly what happens inside a CNN block (Figure 3):

1. **The convolutional layer (`nn.Conv2d`):** Picture a small 5 × 5 grayscale image on the left with a bright region (10) on the left and a dark region (0) on the right, forming a **vertical bright-to-dark edge** down the middle. Over it, we place a small 3 × 3 weight matrix called the **filter** (or **kernel**). At each position, the filter multiplies its 9 weights element by element with the 9 image pixels underneath and sums all products (plus an optional bias $b$) into a single number (a **dot product**, see **Appendix B**). At the top-left position, the classic vertical edge kernel $[+1, 0, -1;\; +2, 0, -2;\; +1, 0, -1]$ yields the strong positive value **40**, because bright pixels on the left hit positive weights while dark pixels on the right hit negative weights. When the same kernel sits over a uniform area (all 0s or all 10s), +1/+2/+1 and −1/−2/−1 cancel out to exactly **0**! Sliding the 3 × 3 window row by row across the image and passing the result through **`ReLU`** ($\max(0, z)$) produces a two-dimensional **feature map** (activation map) that lights up precisely where the target pattern occurs.
   - **Important clarification:** In classical image editing (such as Photoshop), edge or sharpening kernels like Sobel were hard-coded by humans. **In a CNN, the 9 numbers of each kernel start out random and are learned automatically from data via Backpropagation!**
2. **The pooling layer (`nn.MaxPool2d`):** Convolution and ReLU are often followed directly by **Max-Pooling** with a 2 × 2 window and **`stride=2`** (Figure 3, right): the grid is partitioned into non-overlapping 2 × 2 blocks, and only the **largest value** survives from each block (for example, $\max(1, 4, 8, 9) = \mathbf{9}$ and $\max(3, 12, 7, 4) = \mathbf{12}$) [@weng1993cresceptron]. This cuts both height and width in half, drops the data volume by **75%** immediately, requires **zero learnable parameters**, and makes the network resilient to minor shifts: whether the edge fell in the top-left or bottom-right corner of the 2 × 2 square, the maximum value 12 stays the same.

:::slides-and-book{minutes="3.0" subtitle="Convolution and downsampling on a concrete numerical example" title="The Two Core Operations of a CNN: 2D Convolution (Conv2d) & Max-Pooling"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/08-faltung-und-pooling.drawio.svg" alt="Two-part diagram: Left a) 2D Convolution (Conv2d), where a 3x3 filter (+1, 0, -1; +2, 0, -2; +1, 0, -1) slides over a 5x5 image matrix with a vertical edge (10 on the left, 0 on the right) and computes a dot product plus ReLU to produce a 3x3 feature map that outputs 40 along the edge and 0 on uniform patches; Right b) Max-Pooling with a 2x2 window and stride = 2, splitting a 4x4 map into four colored 2x2 blocks and keeping each block maximum (9, 12, 15, 7), cutting data by 75% with 0 learnable weights" />
<span class="ml-caption"><strong>Figure 3:</strong> Mechanics of a <strong>convolutional layer (<code>Conv2d</code>, left)</strong> and a <strong>Max-Pooling layer (2 × 2, <code>stride=2</code>, right)</strong> [@fukushima1980neocognitron; @weng1993cresceptron; @lecun1998lenet]. In a real CNN, all filter weights are learned from data via Backpropagation.</span>
</div>

> **Key takeaway:** **`Conv2d + ReLU`** answers at every location *"How strongly does this pattern match here?"*; **Max-Pooling (2 × 2, `stride=2`)** keeps the strongest signal per region and cuts the pixel count to one quarter without adding a single weight.
<!-- notes -->
Walk through the one row on the left mentally together: on the left we have three 10s times (+1, +2, +1) = 10 + 20 + 10 = 40; in the middle times 0 = 0; on the right 0 times (-1, -2, -1) = 0; total = 40! On the right for Max-Pooling, point out stride = 2 explicitly: the 2x2 window jumps by 2 columns each time so blocks never overlap and 4x4 shrinks cleanly to 2x2.
:::

Four key **layer hyperparameters** control every `nn.Conv2d` layer in PyTorch:
- **Kernel size (`kernel_size`, usually 3 for 3 × 3):** Why do we almost always pick **odd** sizes (3 × 3 or 5 × 5)? Because only an odd window has a unique center pixel surrounded symmetrically by its neighbors. Since **VGG** [@simonyan2015vgg], stacked 3 × 3 kernels have become the standard because two consecutive 3 × 3 layers cover the same 5 × 5 region while using fewer weights and inserting an extra `ReLU` non-linearity in between.
- **Padding (`padding`):** Without border handling (`padding=0`, historically called *valid*), a 3 × 3 filter only fits three times across a 5 × 5 image: every convolution shrinks the image by 2 pixels along each side (5 × 5 → 3 × 3), and border pixels contribute far less often than center pixels. Adding a 1-pixel ring of zeros around the border (**`padding=1`**, the *same* rule for 3 × 3 with `stride=1`) preserves the exact output size (5 × 5 → 5 × 5) and keeps edge details intact.
- **Stride (`stride`):** By default, the filter advances by 1 pixel (`stride=1`). Setting `stride=2` skips every second position and cuts height and width in half directly inside the convolution (modern networks often use `Conv2d(..., stride=2)` in place of a separate pooling layer).
- **Number of filters / output channels (`out_channels`):** A single filter detects only *one* pattern (such as a vertical edge). A layer therefore learns, say, **32 or 64 different filters in parallel**! When the input image has 3 RGB channels (`in_channels=3`), each individual 3 × 3 filter is actually a small 3 × 3 × 3 cube of 27 weights (plus 1 bias) that combines all three colors at once to produce 1 feature map. With 32 filters, we obtain 32 stacked feature maps using only $(3 \times 3 \times 3 + 1) \times 32 = \mathbf{896}$ parameters in total, regardless of whether the image is 128 × 128 or 4,000 × 4,000 pixels!

:::slides-only{minutes="2.5" subtitle="The four control knobs of nn.Conv2d"}
### Setting Kernel Size, Padding, Stride & Channel Depth Cleanly
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Spatial Geometry (<code>kernel_size</code>, <code>padding</code>, <code>stride</code>)</strong>
<ul>
<li><strong>Odd kernels (3 × 3 standard [@simonyan2015vgg]):</strong> Provide an exact center pixel for symmetric neighborhoods.</li>
<li><strong><code>padding=1</code> (zero border):</strong> Preserves border detail and keeps size constant for 3 × 3 &amp; <code>stride=1</code> (128 × 128 → 128 × 128).</li>
<li><strong><code>stride</code> (step size):</strong> <code>stride=1</code> scans every pixel; <code>stride=2</code> halves height and width immediately.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Multiple Color Channels &amp; Parameter Savings</strong>
<ul>
<li>On an <strong>RGB image (<em>C</em><sub>in</sub> = 3)</strong>, each 3 × 3 filter is a small <strong>3 × 3 × 3 cube</strong> (27 weights + 1 bias).</li>
<li><code>out_channels=32</code> learns <strong>32 distinct patterns in parallel</strong> (edges, angles, color contrasts).</li>
<li><strong>Total weights in layer 1:</strong> (27 + 1) × 32 = <strong>only 896 parameters</strong> (vs. 150.5M in an MLP)!</li>
</ul>
</div>
</div>
</div>

> **Important:** The parameter count of a `Conv2d` layer depends **only** on kernel size and channel counts, **not** on image resolution!
<!-- notes -->
Let that comparison sink in for a second: 896 parameters for 32 parallel image filters compared to 150,529,000 parameters in a fully connected MLP! That is a reduction by more than a factor of 160,000 in the very first layer.
:::

:::vertiefung{title="Mathematical & Technical Deep Dive 1: Output Size Formula, Parameter Count, and the Growing Receptive Field"}
With two compact formulas (summarized in **Appendix B**), you can work out any CNN architecture by hand:

1. **Spatial output size $(H_{\text{out}}, W_{\text{out}})$:** Given input height $H_{\text{in}}$, kernel size $k$, padding $p$, and stride $s$ (with floor brackets $\lfloor \cdot \rfloor$):

   $$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1$$

   *Sanity checks:*
   - 128 × 128 image with `Conv2d(k=3, p=1, s=1)`: $\lfloor (128 + 2 - 3)/1 \rfloor + 1 = \mathbf{128}$ (size stays identical).
   - Followed by `MaxPool2d(k=2, p=0, s=2)`: $\lfloor (128 + 0 - 2)/2 \rfloor + 1 = \mathbf{64}$ (cut cleanly in half).
   - What happens with an odd size, such as 15 × 15 with `MaxPool2d(k=2, p=0, s=2)`? $\lfloor (15 - 2)/2 \rfloor + 1 = \lfloor 6.5 \rfloor + 1 = \mathbf{7}$ (the last incomplete border column is dropped unless padding is added).

2. **Exact parameter count of a `Conv2d` layer:** With $C_{\text{in}}$ input channels, $C_{\text{out}}$ output filters, and a $k \times k$ kernel:

   $$N_{\text{param}} = \bigl(C_{\text{in}} \cdot k^2 + 1\bigr) \cdot C_{\text{out}} \qquad (\text{without } +1 \text{ if } \texttt{bias=False} \text{ before BatchNorm!})$$

   *Note on `bias=False` before `BatchNorm2d`:* Because a `BatchNorm2d` layer directly afterward already subtracts the mean of each channel and adds its own learnable shift parameter $\beta$ [@ioffe2015batchnorm], a bias inside `Conv2d` would be completely redundant and is cleanly omitted with `bias=False` in modern PyTorch models.

3. **The effective receptive field:** A single 3 × 3 filter in layer 1 sees only 3 × 3 original pixels. A 3 × 3 filter in layer 2 looks at 3 × 3 entries of the first feature map, each of which already came from 3 × 3 original pixels: its field of view on the original image is therefore **5 × 5 pixels**! Inserting a 2 × 2 Max-Pooling layer in between doubles the reach of every subsequent step. After just three `Conv + Pool` blocks, a single node spans an exact **22 × 22 or 36 × 36 pixel** patch of the original image (depending on whether each block uses one or two 3 × 3 convolutions): large enough to cover half a blood cell along with its parasite.
:::

### Interactive Experiment: Watch a 3×3 Filter and Max-Pooling Live in Action

Try out the interplay of **3×3 kernel**, **stride**, **padding**, **`ReLU`**, and **2×2 Max-Pooling** directly on the **original Labrador photo** and (as a preview of the upcoming Case Study) on a **real infected NIH malaria cell**: pick preset filters or edit any of the 9 numbers in the 3 × 3 matrix by hand, toggle `ReLU` on and off (without `ReLU`, the centered color scale shows blue = negative, white = 0, red = positive), and hover your mouse over the input image as a magnifying glass to read the exact dot product live:

:::marimo{title="Interactive 3×3 Filter, Convolution & Max-Pooling Explorer" source="/notebooks/en/marimo/08_cnn_filter_explorer.py" description="Test 3×3 edge, outline, sharpening, blur, and identity filters (or your own 9 weights) together with stride, padding, ReLU (with centered diverging color scale), and 2×2 Max-Pooling live on the Labrador photo and a real malaria blood cell."}
:::

:::slides-only{minutes="3.5" subtitle="Interactive live experiment"}
### Live Demo: Interactive 3×3 Filter, Convolution & Max-Pooling Explorer
<iframe src="/marimo/en/08_cnn_filter_explorer/index.html?embed=slide" title="Interactive 3x3 filter, convolution, and Max-Pooling explorer on a Labrador photo and a real malaria cell" class="ml-demo-iframe"></iframe>

> **Try in class:** 1. On the *Labrador photo*, compare **Sobel X** vs. **Sobel Y** and the **Laplacian outline filter** → 2. As a preview of the Case Study, switch to the *malaria blood cell* (cell border + parasite spot light up right away!) → 3. Toggle `ReLU` off briefly (blue = negative opposite edges!) and test `stride=2`!
<!-- notes -->
Hover over the dark parasite spot in the blood cell: students see the 9 weights at top left (0, -1, 0; -1, +4, -1; 0, -1, 0), the live dot product right below, and on the right how the bright parasite hotspot survives even after 75% data reduction through 2x2 Max-Pooling! Unchecking ReLU immediately switches the color scale to blue (negative) / white (0) / red (positive).
:::

### From a Single Block to a Complete CNN and the `Flatten` Parameter Trap

A single convolutional block only spots local edges and contrasts. Real CNNs therefore stack several standardized blocks of the form **`Conv2d → BatchNorm2d → ReLU → MaxPool2d`** (Figure 4, center; `BatchNorm2d` keeps intermediate activations per channel centered near 0 [@ioffe2015batchnorm], see the Outlook in **Lecture 07**; in Block 1 this gives $3 \times 3 \times 3 \times 32 = 864$ convolution weights with `bias=False` plus $2 \times 32 = 64$ `BatchNorm2d` parameters, for exactly 928 weights). The architecture follows a clean inverse rule:
- **Spatial area shrinks by half from block to block** (128 × 128 → 64 × 64 → 32 × 32 → 16 × 16), saving compute and memory.
- **Channel depth (number of filters) doubles at the same time** (3 → 32 → 64 → 128; powers of two use GPU memory buses efficiently), because there are only a handful of basic edges, yet they recombine into dozens of distinct textures, arcs, rings, and object parts.

At the end of the final convolutional block, we hold a compact feature cube, here of shape **128 × 16 × 16** (128 abstract feature maps of size 16 × 16). Now a standard **classification head** must compute the 2 target scores (*Uninfected* vs. *Parasitized*), and right at this handoff sits one of the biggest design traps in older textbooks (Figure 4, right):
- **The outdated `Flatten` trap:** If you flatten the 128 × 16 × 16 cube directly via `nn.Flatten()` into a vector of length 32,768 and attach a fully connected layer of 512 nodes (`nn.Linear(32768, 512)`), **that single transition layer alone generates 16,777,728 parameters**, whereas all three convolutional blocks before it needed only 93,472 weights combined! Over 99% of all parameters end up rigidly locked in the head, inviting severe overfitting.
- **The modern solution (`Global Average Pooling`, introduced by Lin, Chen & Yan [@lin2014nin]):** In their influential *Network In Network* paper (ICLR 2014), **Min Lin, Qiang Chen, and Shuicheng Yan** proposed eliminating overfitting-prone fully connected transition layers altogether [@lin2014nin]. Instead of wiring every single 16 × 16 location separately, **`Global Average Pooling` (`nn.AdaptiveAvgPool2d(1)`)** simply computes the **spatial average of each of the 128 feature maps** (16 × 16 → 1 × 1). What remains is a lean vector of **128 numbers** (*"How strongly was feature $c$ present across the image overall?"*), followed after `Dropout` directly by `nn.Linear(128, 2)` with **only 258 parameters**! Every modern architecture from **ResNet** [@he2016resnet] through **MobileNetV2** [@sandler2018mobilenetv2] to **EfficientNet** [@tan2019efficientnet] uses this pattern.

:::slides-and-book{minutes="3.0" subtitle="Full architecture & avoiding the Flatten parameter trap" title="From Pixel to Diagnosis: Hierarchical CNN Blocks & Global Average Pooling"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/08-cnn-architektur-pipeline.drawio.svg" alt="Complete CNN architecture diagram from left to right: input image (RGB 3x128x128 = 49,152 numbers) flows through three feature blocks including BatchNorm (Block 1: 3->32, 928 weights, edges & color contrasts; Block 2: 32->64, 18,560 weights, arcs & cell borders; Block 3: 64->128, 73,984 weights, object parts & parasite hotspot at 128x16x16); on the right the handoff to the classification head branches into the modern green path Global Average Pooling (averages each map to 128 values -> Linear(128, 2) = only 258 head parameters, total network 93,730) versus the warning box Direct Flatten + Dense(512) (32,768 -> 512 = 16,777,728 parameters, >99% of weights in the head, overfitting risk)" />
<span class="ml-caption"><strong>Figure 4:</strong> Complete CNN pipeline consisting of three-stage feature extraction (left/center) and classification head (right). Switching from <code>Flatten + Dense</code> to <strong>Global Average Pooling (<code>nn.AdaptiveAvgPool2d(1)</code>)</strong> [@lin2014nin] cuts the network's parameter count from nearly 17 million down to exactly 93,730 [@he2016resnet; @sandler2018mobilenetv2].</span>
</div>

> **Practical rule:** Always place **`Global Average Pooling` (`nn.AdaptiveAvgPool2d(1)`)** between the final convolutional layer and the classification head: it saves millions of unnecessary weights, guards against overfitting, and even accepts varying input image sizes!
<!-- notes -->
The contrast on the right side of this slide is a real eye-opener for most students: in the older Flatten + Dense(512) style, the exact same 128x128 CNN had about 16.9M weights, nearly five times as many as an entire MobileNetV2! With Global Average Pooling it shrinks by a factor of 180 to 93,730 parameters, trains much faster on a laptop, and generalizes better.
:::

How do changes to individual CNN design knobs affect accuracy, training time, and overfitting? The summary table below captures the main trade-offs when designing a model:

| CNN Design Knob | Main Benefit | Typical Cost / Risk When Overdone |
|---|---|---|
| **More blocks (depth) & more filters (channels)** | Captures finer details and more complex object structures | More parameters, higher GPU memory usage, more overfitting on small datasets (Skip Connections needed past ~20+ layers [@he2016resnet]) |
| **Larger kernels (5&nbsp;×&nbsp;5, 7&nbsp;×&nbsp;7 instead of 3&nbsp;×&nbsp;3)** | Wider local field of view in a single layer | Much higher compute ($5^2 = 25$ vs. $3^2 = 9$ multiplications per channel); two stacked 3&nbsp;×&nbsp;3 layers are usually superior [@simonyan2015vgg] |
| **Larger stride (`stride=2`) / aggressive pooling** | Much faster training through early compression | Over-aggressive downsampling permanently erases tiny structures (such as small early-stage parasite rings) |
| **Padding (`padding=1` for 3&nbsp;×&nbsp;3)** | Preserves border information & keeps feature map dimensions steady | Minimally higher compute along borders (enabled almost always in practice) |
| **`BatchNorm2d` + `Dropout` + `GAP`** | Stable gradient flow [@ioffe2015batchnorm] and strong protection against memorization | Slightly more epochs needed to converge under high Dropout, rewarded with clearly better test accuracy |

:::slides-only{layout="section" minutes="0.5"}
# 2b. Data Augmentation & PyTorch CNN
## More Image Variety Without New Photos & 3-Tier Hardware Acceleration
:::

### Data Augmentation: More Variety Without New Photos

Deep image networks thrive on variety, yet in medicine, biology, or industrial quality inspection, labeled photos are expensive and scarce. One of the strongest levers in all of Computer Vision helps bridge that gap: **Data Augmentation** [@ciresan2012mcdnn; @krizhevsky2012alexnet].

The principle is simple: while assembling each training `DataLoader` batch in memory, PyTorch (`torchvision.transforms.v2` or `transforms`) applies **slight random modifications** to every training image in every epoch, such as horizontal flipping, rotation by $\pm 30^\circ$, mild brightness and contrast shifts, or gentle zooming (Figure 5, Panels 1 to 4). Across 15 epochs, the network never sees the exact same pixel grid twice and is forced to learn the **underlying object structure** rather than accidental lighting or placement details.

Even with Data Augmentation, however, **two serious systematic mistakes** lurk:
1. **Domain-inappropriate or label-corrupting transformations (Figure 5, Panel 5):** Every augmentation must match the **real physics of your domain**! A blood cell under a microscope has no "up" or "down": horizontal and vertical flips as well as full $360^\circ$ rotations produce 100% realistic cells. Flip digits or traffic signs upside down, however, and a 6 turns into a 9 while a turn arrow gives the wrong instruction! Likewise, a random crop (`RandomResizedCrop`) must not be set too tight on microscope cells (Panel 5): if the crop window cuts off a parasite sitting near the cell border, the label stays *"Parasitized"* even though the cropped image now shows only healthy cytoplasm (**label corruption**)!
2. **The ironclad anti-leakage and evaluation rule (Recap Lecture 06):** Data Augmentation may happen **exclusively on the training data**! **Validation and test images are never rotated, flipped, or distorted**; they pass only through deterministic resizing (`Resize`) and channel normalization (`Normalize`). After all, at test time we want to measure how reliably the frozen model judges untouched real-world captures. *(Furthermore, if you pre-split a dataset, the `Train / Val / Test` split must happen strictly **before** any offline augmentation: if you first generate rotated copies of a cell and then split randomly, the original lands in training while its $15^\circ$-rotated twin lands in the test set, a classic duplicate data leak [@kapoor2023leakage]!)*

:::slides-and-book{minutes="3.0" subtitle="Why? Curated, labeled domain images are often scarce" title="Data Augmentation on a Real Malaria Cell: Useful vs. Harmful"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/08-data-augmentation-malaria.png" alt="Five-panel view of a real infected NIH blood cell (purple parasite on the left edge): 1. Original (Train, 160x160 RGB), 2. Horizontal flip (useful, microscope orientation is arbitrary), 3. Rotation +35 degrees (useful, cell rotates freely), 4. Brightness +16% (useful, lamp variation), 5. Red warning box Excessive crop & color loss (DANGER: parasite on the edge is cropped away while the label still says Parasitized!)" />
<span class="ml-caption"><strong>Figure 5:</strong> Medicine and industry often face a shortage of curated training images. <code>torchvision.transforms</code> generates realistic variants in memory [@rajaraman2018malaria] (Panels 2–4), whereas an overly tight crop (Panel 5) cuts away the diagnostic feature.</span>
</div>

> **Motivation & selection rule:** When curated training images are scarce, Data Augmentation increases variety in memory; allow only transformations that occur in reality **without changing the true target class $y$**.
<!-- notes -->
Point to Panel 5: this happens surprisingly often in practice when someone blindly copies a default ImageNet pipeline (`RandomResizedCrop(scale=(0.08, 1.0))`) onto medical images! An 8% crop from the healthy half of the cell no longer shows any parasite, yet still carries the label "Parasitized" and heavily confuses the network.
:::

:::slides-only{minutes="2.5" subtitle="Two mandatory rules for clean pipelines"}
### Two Ironclad Rules for Data Augmentation in PyTorch
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Rule 1: Check Domain Plausibility!</strong>
<ul>
<li><strong>Microscopy / satellite:</strong> <code>HorizontalFlip</code>, <code>VerticalFlip</code> &amp; 360° rotation are physically completely valid.</li>
<li><strong>Traffic / handwriting / chest X-rays:</strong> Never flip upside down (<code>VerticalFlip</code> turns 6 → 9); on chest X-rays, <code>HorizontalFlip</code> puts the heart on the right side!</li>
<li><strong>Colors:</strong> Avoid strong <code>Hue</code> shifts on Giemsa stains because the purple color carries the primary signal.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Rule 2: NEVER on Val &amp; Test (Lecture 06)!</strong>
<ul>
<li><strong>Training pipeline:</strong> <code>Resize → RandomFlip → RandomRotation → ToTensor → Normalize</code> (on-the-fly in RAM).</li>
<li><strong>Val &amp; Test pipeline:</strong> <strong>Only</strong> <code>Resize → ToTensor → Normalize</code>!</li>
<li><strong>Anti-leakage warning [@kapoor2023leakage]:</strong> Split strictly into <code>Train / Val / Test</code> first, <em>then</em> augment training images live!</li>
</ul>
</div>
</div>
</div>

> Data Augmentation expands effective training diversity in RAM without extra disk storage, but it belongs **exclusively** inside `train_loader`.
<!-- notes -->
The chest X-ray example sticks immediately: flipping a chest radiograph horizontally manufactures a rare anatomical mirror condition (dextrocardia) that almost never appears in everyday hospital practice! Domain knowledge from Lecture 02 remains indispensable in Deep Learning.
:::

In **PyTorch**, a complete compact CNN with **three-tier hardware acceleration** (`cuda` for NVIDIA GPUs on servers/Colab → `mps` for Apple Silicon M-series chips → `cpu` as fallback) fits straight into the familiar `nn.Module` pattern from **Lecture 07**:

```python
import torch
import torch.nn as nn

# Automatic hardware selection: NVIDIA GPU (cuda) -> Apple Silicon (mps) -> CPU
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

class CompactCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # Global Average Pooling: [B, 128, H, W] -> [B, 128, 1, 1]
            nn.Flatten(),             # -> [B, 128]
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),  # Raw scores (logits) for CrossEntropyLoss
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))
```

Notice how seamlessly training with `AdamW` [@loshchilov2019adamw] plugs in: the entire **5-step training cycle** from **Lecture 07** stays unchanged down to the last line, except for moving image batches onto `device` (`cuda` or Apple `mps`):

```python
model = CompactCNN(num_classes=2).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

for epoch in range(1, 16):
    model.train()                                       # Training mode: weights open, Dropout active
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()                           # 1. Reset old gradients to 0!
        logits = model(X_batch)                         # 2. Forward Pass through Conv blocks + GAP
        loss = criterion(logits, y_batch)               # 3. Compute loss
        loss.backward()                                 # 4. Backpropagation (all 3x3 filters!)
        optimizer.step()                                # 5. Update filter and head weights

    model.eval()                                        # Eval mode: frozen (Dropout off)
    with torch.no_grad():
        val_loss = sum(criterion(model(xb.to(device)), yb.to(device)).item() for xb, yb in val_loader) / len(val_loader)
```

:::slides-only{minutes="2.5" subtitle="Step 1 in PyTorch: Define network architecture & hardware acceleration"}
### A Modern CNN in PyTorch (`CUDA` / Apple `MPS` / `CPU`)

```python
# 3-tier hardware selection: NVIDIA GPU -> Apple Silicon M-chip -> CPU
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

class CompactCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),  nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x): return self.head(self.features(x))
```

> **Step 1 (Architecture):** `self.features` compresses the pixel grid across three convolutional blocks; `self.head` averages each feature map via `AdaptiveAvgPool2d(1)` and outputs the class logits.
<!-- notes -->
Highlight two lines explicitly: at the top, the three-tier device check (cuda for Colab/Linux servers, mps for Apple Silicon MacBooks, cpu as fallback; on CPU alone, image training would take ten to twenty times longer!). At the bottom, AdaptiveAvgPool2d(1), which collapses any feature map size cleanly to its mean. On the very next slide we run this exact model in our familiar 5-step loop!
:::

:::slides-only{minutes="2.5" subtitle="Step 2 in PyTorch: Move image batches to GPU/MPS & run the 5 learning steps"}
### The CNN Training & Evaluation Loop in PyTorch (`train()` vs. `eval()`)

```python {9-13}
model = CompactCNN(num_classes=2).to(device)        # Model from Step 1 onto CUDA / MPS!
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

for epoch in range(1, 16):
    model.train()                                   # Training mode: weights open (Dropout active)
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()                       # 1. Clear old gradients!
        logits = model(X_batch)                     # 2. Forward Pass (Conv blocks + GAP)
        loss = criterion(logits, y_batch)           # 3. Compute loss
        loss.backward()                             # 4. Backpropagation for all 3x3 filters
        optimizer.step()                            # 5. Update filter & head weights
    model.eval()                                    # Eval mode: frozen (Dropout off)
    with torch.no_grad(): val_loss = eval_epoch(model, val_loader, criterion, device)
```

> **The exact same 5 steps as in Lecture 07:** The only addition for images is `.to(device)` for `CUDA` / Apple `MPS`; `loss.backward()` computes derivatives for every 3 × 3 filter automatically!
<!-- notes -->
Direct callback to Lecture 07 slide 26: the 5 highlighted lines are identical character for character! That takes away any intimidation around Computer Vision in PyTorch: once you master this core pattern, you can train MLPs, custom CNNs, and pre-trained Transfer Learning backbones alike.
:::

---

:::slides-only{layout="section" minutes="0.5"}
# 3. Transfer Learning & Common Pitfalls
## Reusing Pre-Trained Backbones Wisely Instead of Starting from Scratch
:::

### Transfer Learning: Why Almost Nobody Trains Large Vision Networks from Scratch

Suppose you need to build a system that recognizes skin lesions, part defects, or rare wildlife from 800 of your own photos. Training from scratch immediately hits a dilemma: a deep 50-layer high-performance network would need millions of images and days of GPU compute just to figure out what an edge, a shadow, a curve, or a surface texture looks like.

In **2014**, **Jason Yosinski, Jeff Clune, Yoshua Bengio, and Hod Lipson** demonstrated in a classic series of experiments that the early and middle layers of deep CNNs develop **remarkably similar, universal detectors** across almost every image dataset (oriented edge filters, color opponents, grid and arc patterns) [@yosinski2014transferable]. Only the very last layers specialize in the specific 1,000 pre-training classes (such as *fire engine*, *strawberry*, or *Labrador* in **ImageNet** [@deng2009imagenet]).

**Transfer Learning** capitalizes directly on this finding (Figure 6):
1. **Phase 1: Feature Extraction (frozen backbone):** We load a base network (**backbone**) already trained on millions of images together with its learned weights, remove its final 1,000-class output layer, and attach a small new classification head for our own $K$ target classes. Next, we **freeze every weight in the backbone** (`param.requires_grad = False`), so Backpropagation updates only the few thousand weights of our new head at a normal learning rate ($\eta \approx 10^{-3}$). Advantage: the pre-trained knowledge stays 100% intact, training often converges in minutes, and overfitting risk remains low even with only a few hundred training images.
2. **Phase 2: Targeted Fine-Tuning (for Domain Shift):** If your target images resemble everyday photos (dogs, cars, furniture, food), Phase 1 often already achieves top results. If your task differs sharply in visual appearance from ImageNet everyday photos, however, such as **microscope blood cells, X-rays, satellite radar imagery, or spectrograms** (**Domain Shift**), the top backbone filters tuned to dog ears and car wheels are not yet optimal for your domain! In **Phase 2**, we therefore **unfreeze the upper feature blocks of the backbone** (`requires_grad = True`) and gently continue training them together with the already settled head for a few epochs using a **roughly ten-times smaller learning rate ($\eta \approx 10^{-4}$ to $10^{-5}$)**.
   - *Why not unfreeze everything at a large learning rate right in epoch 1?* Because the newly attached classification head still starts with purely random weights in epoch 1! Its huge initial error gradients would shoot straight back into the backbone and destroy the valuable pre-trained filters within a few steps (*Catastrophic Forgetting*).

:::slides-only{minutes="2.5" subtitle="The single most important practical strategy in modern Deep Learning"}
### Why Transfer Learning? Reuse Knowledge Instead of Reinventing It
- **Data &amp; cost bottleneck:** Training from scratch requires millions of photos [@deng2009imagenet] and steep GPU compute budgets.
- **Key finding (Yosinski et al. [@yosinski2014transferable]):** Early &amp; middle layers learn **universal visual building blocks** (edges, colors, textures) shared across nearly all vision tasks.
- **Principle:** Keep the pre-trained **backbone** and replace only the final layer with your own classification head.
- **Three practical gains:**
  1. **Dramatically shorter training time** and lower hardware costs.
  2. **High accuracy starting from just a few hundred of your own images.**
  3. **Lower overfitting risk**, since millions of base weights stay anchored.

> **Watch out for Domain Shift:** When domain images differ sharply from everyday photos (microscopy, X-rays), follow freezing with targeted **Fine-Tuning**!
<!-- notes -->
This nuance at the end is crucial and will be confirmed directly in our malaria case study: letting a completely frozen ImageNet model trained on dogs, cats, and cars tackle purple microscope blood cells initially loses slightly to a small custom CNN. Only unfreezing the upper blocks in Phase 2 flips the match in favor of Transfer Learning!
:::

:::slides-and-book{minutes="3.0" subtitle="Best practice for your own projects" title="Transfer Learning in Two Phases: Feature Extraction & Targeted Fine-Tuning"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/08-transfer-learning-phasen.drawio.svg" alt="Two-phase workflow diagram for Transfer Learning: Top Phase 1 Feature Extraction, where domain images pass through the completely frozen pre-trained backbone (requires_grad = False, blue dashed: Early, Middle, and Upper Blocks) and only the new green classification head (GAP -> Dropout -> Linear(1280, K), e.g. 2,562 weights) trains at a normal learning rate eta = 10^-3; Bottom Phase 2 Targeted Fine-Tuning (under Domain Shift), where lower universal edge blocks stay frozen while upper feature blocks and head are unfrozen (requires_grad = True, amber) and gently adapted to cell structures at a 10x smaller learning rate eta = 10^-4 to 10^-5" />
<span class="ml-caption"><strong>Figure 6:</strong> The two-phase standard workflow for <strong>Transfer Learning</strong> [@yosinski2014transferable]. Only after the new classification head has stabilized in Phase 1 are the upper feature blocks fine-tuned in Phase 2 with a small learning rate.</span>
</div>

> **Golden order:** First **Phase 1** (backbone frozen, warm up head at $\eta = 10^{-3}$), then **Phase 2** (unfreeze upper blocks, cut learning rate to $\eta \approx 10^{-4}$!).
<!-- notes -->
Explain the intuition behind this order briefly: picture a seasoned orchestra (the backbone) and a brand-new, inexperienced conductor (the randomly initialized head). If every musician immediately retrained to match the beginner's wild random gestures on rehearsal day one, the orchestra would fall apart. First the head learns to listen to the orchestra (Phase 1), and only then do both fine-tune together (Phase 2).
:::

### Comparing Well-Known Pre-Trained Architectures: Which Backbone for Which Job?

Libraries like `torchvision.models` and `timm` (*PyTorch Image Models* [@wightman2019timm]) offer hundreds of pre-trained networks as a one-line download. To pick the right model for your project, always inspect **five practical metrics together**:
1. **Top-1 & Top-5 accuracy on ImageNet (1,000 classes [@deng2009imagenet]):** *Top-1* measures how often the model's single highest-ranked prediction is exact; *Top-5* measures how often the true class appears among the model's five most probable guesses.
2. **Parameter count (in millions):** The more weights a model has, the more training time, GPU memory (VRAM), and regularization it demands.
3. **Depth (number of weighted layers):** Deeper networks can express more abstract pattern compositions, but beyond roughly 20 layers they strictly require `BatchNorm` and `Skip Connections` to avoid vanishing gradients.
4. **Weight file size (in MB, `FP32`):** Decisive for mobile apps, browser deployments, or microscopes and cameras with tight flash and RAM budgets.
5. **Inference time per image (in ms on CPU / GPU):** How long does a single evaluation (**Forward Pass**) take on a new image in live operation?

The comparison table below and **Figure 7** contrast the most important reference architectures across these five criteria (`torchvision.models` / reference benchmarks on 224 × 224 inputs [@simonyan2015vgg; @he2016resnet; @sandler2018mobilenetv2; @tan2019efficientnet; @dosovitskiy2021vit]):

| Model (Release Year) | Top-1 / Top-5<br>ImageNet | Parameters | Depth<br>(Layers) | Size<br>(MB) | Inference Time<br>(CPU / GPU) | Typical Use Case |
|---|---:|---:|---:|---:|---:|---|
| **VGG16** (2015) [@simonyan2015vgg] | 71.6%&nbsp;/&nbsp;90.4% | 138.4M | 16 | 528&nbsp;MB | ~70&nbsp;ms&nbsp;/&nbsp;~4.2&nbsp;ms | Historical reference (too heavy for modern practice) |
| **ResNet50** (2016) [@he2016resnet] | 76.1%&nbsp;/&nbsp;92.9%<br>*(V2: 80.9%)* | 25.6M | 50 | 98&nbsp;MB | ~58&nbsp;ms&nbsp;/&nbsp;~4.6&nbsp;ms | Solid default baseline on server & cloud GPUs |
| **MobileNetV2** (2018) [@sandler2018mobilenetv2] | 71.9%&nbsp;/&nbsp;90.3% | **3.5M** | 53 | **14&nbsp;MB** | **~26&nbsp;ms**&nbsp;/&nbsp;**~3.8&nbsp;ms** | Smartphones, edge devices, real-time cameras |
| **EfficientNet-B0** (2019) [@tan2019efficientnet] | **77.7%**&nbsp;/&nbsp;**93.5%** | 5.3M | 82<br>*(7&nbsp;MBConv&nbsp;stages)* | 20.5&nbsp;MB | ~46&nbsp;ms&nbsp;/&nbsp;~4.9&nbsp;ms | Best accuracy-to-size trade-off |
| **ViT-Base/16** (2021, *Outlook*) [@dosovitskiy2021vit] | 81.1%&nbsp;/&nbsp;95.3% | 86.6M | 12<br>*(Transformer&nbsp;blocks)* | 330&nbsp;MB | ~145&nbsp;ms&nbsp;/&nbsp;~7.5&nbsp;ms | Large server models & complex global image scenes |

*Note on file sizes and inference times: File sizes reflect exact PyTorch `FP32` weight files (`torchvision.models`); inference times are indicative single-image values (`Batch = 1`, 224 × 224 pixels) on a typical laptop CPU or mid-range GPU and vary with hardware, precision (`FP32` vs. `FP16`), and batch size.*

![Two-panel comparison chart of well-known vision architectures: Left 1. Scatter plot of ImageNet-1K Top-1 accuracy (%) against total parameter count in millions (AlexNet 2012: 61.1M / 56.5%; VGG16 2015: 138.4M / 71.6%; ResNet50 2016: 25.6M / 76.1%; MobileNetV2 2018: 3.5M / 71.9%; EfficientNet-B0 2019: 5.3M / 77.7%; ViT-B/16 2021: 86.6M / 81.1%); Right 2. Logarithmic bar chart of weights updated during training, ranging from full VGG16 (138.36M) through ResNet50 (25.56M), EfficientNet-B0 Phase-2 Fine-Tuning (3.16M), MobileNetV2 Phase-2 Fine-Tuning (1.68M), and our custom CNN (93,730) down to MobileNetV2 Phase 1 (only 2,562 head weights!)](/figures/en/08-backbone-effizienz-landkarte.png)

*Figure 7: Left, the progression of pre-trained vision architectures on ImageNet (`torchvision.models` [@deng2009imagenet]): `MobileNetV2` [@sandler2018mobilenetv2] and `EfficientNet-B0` [@tan2019efficientnet] sit in the efficient upper-left sweet spot (high accuracy with only a few million parameters). Right, the steep drop in trainable weights achieved by Transfer Learning (logarithmic scale!).*

:::slides-only{minutes="2.0" subtitle="The five practical selection metrics"}
### Comparing Pre-Trained Vision Models: The 5 Practical Metrics

| Model | Top-1 / Top-5 ImageNet | Parameters (MB, `FP32`) | Depth | Inference (CPU / GPU) | Practical Role |
|---|---:|---:|---:|---:|---|
| **VGG16** [@simonyan2015vgg] | 71.6%&nbsp;/&nbsp;90.4% | 138.4M (528&nbsp;MB) | 16 | ~70&nbsp;ms&nbsp;/&nbsp;~4.2&nbsp;ms | Historical (heavy `Dense` head) |
| **ResNet50** [@he2016resnet] | 76.1%&nbsp;/&nbsp;92.9% | 25.6M (98&nbsp;MB) | 50 | ~58&nbsp;ms&nbsp;/&nbsp;~4.6&nbsp;ms | Robust server &amp; cloud baseline |
| **MobileNetV2** [@sandler2018mobilenetv2] | 71.9%&nbsp;/&nbsp;90.3% | **3.5M (14&nbsp;MB)** | 53 | **~26&nbsp;ms**&nbsp;/&nbsp;**~3.8&nbsp;ms** | **Smartphones, edge &amp; real time** |
| **EfficientNet-B0** [@tan2019efficientnet] | **77.7%**&nbsp;/&nbsp;**93.5%** | 5.3M (20.5&nbsp;MB) | 82 | ~46&nbsp;ms&nbsp;/&nbsp;~4.9&nbsp;ms | **Best accuracy-to-size ratio** |
| **ViT-Base/16** [@dosovitskiy2021vit] | 81.1%&nbsp;/&nbsp;95.3% | 86.6M (330&nbsp;MB) | 12 blocks | ~145&nbsp;ms&nbsp;/&nbsp;~7.5&nbsp;ms | Large server &amp; foundation models |

> **The 5 metrics:** **Top-1 / Top-5** = accuracy · **Parameters &amp; depth** = training load · **Size (`FP32`)** = device storage · **Inference time** = live latency.
<!-- notes -->
This table shows the huge efficiency leap between 2015 and 2019 at a glance: EfficientNet-B0 beats VGG16 by over 6 percentage points on ImageNet while taking up only about 20.5 MB instead of 528 MB in PyTorch FP32 format! On the next two slides we examine the exact architectural tricks that made this possible.
:::

What do these four landmark architectures look like under the hood, and why does `EfficientNet-B0` manage with **26 times fewer parameters** than `VGG16`? Let us examine their exact layer and tensor blueprints in two steps (Figure 8 and Figure 9):

#### Architecture Generation 1: From Rigid Stacks (`VGG16`) to Skip Connections (`ResNet50`)

1. **VGG16 (Simonyan & Zisserman [@simonyan2015vgg], Figure 8 top):**
   - *Input & core stage (Blocks 1 to 5):* A 224 × 224 × 3 image passes through five strictly sequential blocks, each stacking two or three 3 × 3 convolutions (`padding=1` + `ReLU`) followed by 2 × 2 Max-Pooling. Spatial dimensions halve at each block (224 → 112 → 56 → 28 → 14 → 7) while channel depth grows to 512 (7 × 7 × 512). All 13 convolutional layers together require just 14.7M weights.
   - *The bottleneck at the end:* Because VGG16 flattens the 7 × 7 × 512 cube into 25,088 numbers and appends two fully connected layers of 4,096 nodes each, that head alone consumes **123.6M parameters** (89% of the entire model)! Moreover, without shortcut paths, gradients break down once depth passes roughly 20 layers.
2. **ResNet50 (He, Zhang, Ren & Sun [@he2016resnet], Figure 8 bottom):**
   - *Input stage (Stage 1 / Stem):* A 7 × 7 convolution (`stride=2`), followed by `BatchNorm`, `ReLU`, and 3 × 3 Max-Pooling (`stride=2`), compresses the image early down to 56 × 56 × 64 to avoid expensive computation at full resolution.
   - *Core architecture (Stages 2 to 5 with Bottleneck & Identity Skip blocks):* Each stage stacks three-part bottleneck blocks: **1×1 Conv (narrows channels) → 3×3 Conv (filters spatially) → 1×1 Conv (expands channels ×4)**. The decisive ingredient is the parallel **Skip / Residual Connection ($y = F(x) + x$)**, building on the **Highway Networks** of **Srivastava, Greff, and Schmidhuber** [@srivastava2015highway]: the untouched input $x$ is added directly to the block output $F(x)$, so the convolutional layers only have to learn the **difference (the residual)** and error gradients flow back unhindered across 50 to over 150 layers!
   - *Final stage:* **`Global Average Pooling`** [@lin2014nin] averages the final 7 × 7 × 2,048 cube down to 2,048 numbers, followed by a single `Linear(2048, K)` layer (**25.6M parameters total**, over five times leaner than VGG16).

:::slides-and-book{minutes="3.0" subtitle="From sequential 3×3 stacks to deep residual architectures" title="Architecture in Detail (1/2): VGG16 vs. ResNet50"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/08-architektur-vgg-resnet.drawio.svg" alt="Two-part technical architecture schematic with all tensor dimensions: Top a) VGG16 (16 layers, 138.4M parameters, 528 MB) from Input 224x224x3 through Blocks 1 to 5 (each 2 to 3 Conv 3x3 + ReLU + MaxPool down to 7x7x512, totaling only 14.7M conv weights) into the heavy FC classification head Flatten (25,088) -> Dense(4,096) -> Dense(4,096) with 123.6M head weights alone (89% of the network); Bottom b) ResNet50 (50 layers, 25.6M parameters, 98 MB) from Input 224x224x3 through Stage 1 Stem (Conv 7x7 s=2 + BN + ReLU + Pool -> 56x56x64) and Stages 2 to 5 (3 to 6 bottleneck blocks 1x1->3x3->1x1 each with curved green +x skip arrows down to 7x7x2048) into the lean Global Average Pooling head (2,048 values -> Linear)" />
<span class="ml-caption"><strong>Figure 8:</strong> Technical layer layout of <strong>VGG16</strong> [@simonyan2015vgg] (top) and <strong>ResNet50</strong> [@he2016resnet] (bottom). Open <strong>Skip Connections (<em>y</em> = <em>F</em>(<em>x</em>) + <em>x</em>)</strong> [@srivastava2015highway; @he2016resnet], 1 × 1 bottlenecks, and <strong>Global Average Pooling</strong> [@lin2014nin] allow networks three times as deep at one fifth of the parameter count.</span>
</div>

> **Architecture lesson 1:** **ResNet50** fixes both weaknesses of **VGG16** at once: **Skip Connections** prevent vanishing gradients across 50+ layers, and **`Global Average Pooling`** replaces the 123.6-million-parameter head!
<!-- notes -->
Point straight at the amber box on the top right of VGG16: out of 138.4 million weights, 123.6 million sit purely in the Flatten-Dense head at the end! Below in ResNet50 you see both breakthroughs from 2015/2016: first, the green +x arcs bypass every block so at worst the unchanged signal passes straight through; second, Global Average Pooling shrinks the head from 123 million down to about 2 million parameters (for 1,000 classes), or just 4,098 parameters for our 2 malaria classes!
:::

#### Architecture Generation 2: Lean `MBConv` Bottleneck Blocks in `MobileNetV2` & `EfficientNet-B0`

For smartphones, portable diagnostic devices, or real-time video streams, even ResNet50's 98 MB is often too heavy. **MobileNetV2 (Sandler et al. [@sandler2018mobilenetv2])** and **EfficientNet-B0 (Tan & Le [@tan2019efficientnet])** owe their efficiency to the same clever core unit: the **Mobile Inverted Bottleneck Convolution (`MBConv`, Figure 9 bottom)**:

1. **Inside an `MBConv` / Inverted Residual block (Figure 9b):** While a classic ResNet block keeps outer connections wide and squeezes channels inside (*wide → narrow → wide*), `MBConv` keeps the highway between blocks very **narrow** (say, just $C = 40$ channels) and widens it only briefly inside the block (*narrow → wide → narrow*):
   - **Step 1 (1 × 1 Expansion Conv):** A pointwise 1 × 1 convolution (with `BatchNorm` and `ReLU6` in MobileNetV2, or smooth `SiLU` in EfficientNet) expands channel width by a factor of 6 ($C \to 6C$, e.g., 40 → 240 channels), opening enough capacity to represent rich patterns.
   - **Step 2 (3 × 3 or 5 × 5 Depthwise Conv):** The decisive computational shortcut! Instead of mixing all 240 channels with one another like a standard convolution, a **Depthwise Convolution** (in PyTorch `groups=240`) filters each of the 240 channels **completely independently** with a single dedicated 3 × 3 kernel. That cuts arithmetic immediately by a **factor of 8 to 9**!
   - **Step 3 (*Squeeze-and-Excitation* [@hu2018senet], in EfficientNet):** A tiny side branch uses Global Average Pooling to gauge which of the 240 channels carry the strongest evidence for the current image and weights important channels upward.
   - **Step 4 (1 × 1 Linear Projection + Skip Connection):** A second 1 × 1 convolution mixes the channels and compresses them back down to the narrow width $C$, **deliberately without a trailing `ReLU`** so no information is zeroed out inside the narrow 40-channel bottleneck (*Linear Bottleneck* [@sandler2018mobilenetv2]). Whenever spatial size and channel count stay unchanged (`stride=1`), an outer **Skip Connection** adds the original input $x$ back in.
2. **Overall layout & Compound Scaling in `EfficientNet-B0` (Figure 9a):** After a simple 3 × 3 stem convolution (112 × 112 × 32), the image traverses **seven consecutive `MBConv` stages** (`MBConv1` without expansion in Block 1, followed by `MBConv6` with 3 × 3 and 5 × 5 kernels in Blocks 2 through 7 down to 7 × 7 × 320). A final 1 × 1 mix to 1,280 channels, `Global Average Pooling`, and `Linear(1280, K)` complete the classifier. For larger model tiers (`B1` through `B7`), **Compound Scaling** [@tan2019efficientnet] scales network depth, channel width, and input resolution simultaneously according to a fixed formula instead of inflating just one dimension in isolation.

:::slides-and-book{minutes="3.0" subtitle="Why MobileNetV2 & EfficientNet get by with 3.5 to 5.3 million weights" title="Architecture in Detail (2/2): EfficientNet-B0 & MBConv"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/08-architektur-mobilenet-efficientnet.drawio.svg" alt="Two-part technical architecture schematic: Top a) Overall EfficientNet-B0 layout (7 MBConv stages, 5.3M parameters, 20.5 MB, 77.7% Top-1) from Input & Stem (224x224x3 -> Conv 3x3 s=2 -> 112x112x32) through Blocks 1 & 2 (MBConv1 3x3 and 2x MBConv6 3x3 -> 56x56x24), Blocks 3 & 4 (MBConv6 5x5 and 3x3 -> 14x14x80), Block 5 (3x MBConv6 5x5 -> 14x14x112), and Blocks 6 & 7 fine-tuned in Phase 2 (MBConv6 5x5 and 3x3 -> 7x7x320) into the 1x1 mix & GAP head (1,280 values -> Linear); Bottom b) Magnified schematic of a single MBConv6 / Inverted Residual block (shared core of MobileNetV2 and EfficientNet): narrow input C -> 1. Expansion Conv 1x1 (widens to 6*C) -> 2. Depthwise Conv 3x3/5x5 (filters each channel individually, saving 8x to 9x operations!) -> 3. Squeeze & Excitation channel weighting -> 4. Linear Projection 1x1 back to C without ReLU + outer Skip Connection" />
<span class="ml-caption"><strong>Figure 9:</strong> Top, the seven-stage architecture of <strong>EfficientNet-B0</strong> [@tan2019efficientnet]; bottom, the interior of the shared <strong><code>MBConv</code> / Inverted Residual block</strong> powering <strong>MobileNetV2</strong> [@sandler2018mobilenetv2] and <strong>EfficientNet</strong> (with <em>Squeeze-and-Excitation</em> [@hu2018senet]): splitting a convolution into 1 × 1 channel mixing and per-channel <em>Depthwise</em> filtering saves roughly 85–90% of all multiplications.</span>
</div>

> **Architecture lesson 2:** **`MobileNetV2`** and **`EfficientNet`** factor a heavy 3D convolution into **per-channel filtering (*Depthwise Conv*)** plus **1 × 1 mixing**, delivering near-server accuracy in just 14 to 21 MB!
<!-- notes -->
Point to Box 2 at the bottom ("Depthwise Conv"): that is the #1 efficiency trick of modern mobile vision AI! Instead of spending 240 input channels times 240 output channels times 3x3 = over 518,000 weights in a single layer, Depthwise filters each of the 240 channels separately with 9 numbers (= only 2,160 weights!) and then mixes them cheaply via a 1x1 convolution. And at the top in amber ("Blocks 6 & 7"), you can see the exact blocks we unfreeze for Phase 2 Fine-Tuning!
:::

### Four Systematic Pitfalls in Computer Vision Projects and How to Prevent Them

Before we jump into our medical case study, let us guard against the four trickiest pitfalls that derail real-world vision projects:

1. **Preprocessing mismatch when switching backbones:** Every pre-trained network expects its input pixels in the **exact same value range and color channel order (`RGB` vs. `BGR`)** used during pre-training! A classic real-world bug (common in older frameworks): if you feed images preprocessed with an older `ResNet/Caffe` pipeline (which swaps `RGB → BGR` and outputs unscaled centered values around −120 to +150) into a model expecting RGB inputs normalized to [0, 1] or [−1, +1], accuracy plummets by many percentage points without raising a single error! **Safe countermeasure in PyTorch:** Always retrieve the exact transform paired with your weight object directly via **`weights.transforms()`**.
2. **Domain Shift with a blindly frozen backbone:** An ImageNet network trained on dogs, cars, and coffee mugs knows nothing about Giemsa-stained blood cells or X-ray shadows in its top layers. Running only Phase 1 (completely frozen) under strong Domain Shift leaves substantial accuracy on the table. **Countermeasure:** Add a second training phase (**Fine-Tuning** the upper blocks at a small learning rate $\eta \approx 10^{-4}$, Figure 6).
3. **Group and patient leakage during the image split (Recap Lectures 06 & 07):** In medical, biological, or video datasets, dozens of individual images often come **from the same patient, the same microscope slide, or the same video clip**. A naive random split at the file level puts cell 14 from patient `P61` into training and cell 15 from the exact same blood smear into testing [@kapoor2023leakage]. The network then recognizes the individual staining and camera illumination of that slide and fakes inflated accuracy in the lab. **Countermeasure:** Enforce a strict **group split at the patient or capture-session level**!
4. **Background shortcuts (*Shortcut Learning* / "Clever Hans effect" [@geirhos2020shortcut; @zech2018pneumonia]):** If a hospital dataset happens to capture all severely ill patients with a portable bedside X-ray machine (identifiable by a metal orientation marker in the top corner) and all healthy patients on a standing unit, a CNN quickly learns to classify the **metal marker** instead of the lungs! **Countermeasure:** Careful data curation (**Lecture 02**), testing across independent clinical sites, and visual explainability checks (**Grad-CAM & Attention Maps**), which we will apply directly to today's model next week in **Lecture 09**.

:::slides-only{minutes="2.5" subtitle="Systematic failure modes & concrete countermeasures"}
### Four Classic Practical Pitfalls in Computer Vision

| Typical Pitfall | What Goes Wrong? | Concrete Countermeasure |
|---|---|---|
| **1. Wrong channel / value scaling** | Model receives 0..255 or `BGR` instead of normalized `RGB` → silent accuracy drop without crashing! | In PyTorch, always use **`weights.transforms()`** matching your chosen backbone |
| **2. Domain Shift (e.g., microscopy)** | Frozen ImageNet top filters do not fit blood cells or X-rays | **Phase 2 Fine-Tuning:** Unfreeze upper blocks &amp; adapt with small learning rate (η ≈ 10⁻⁴) |
| **3. Patient / session leakage (Lecture 06)** | Cells from the same blood smear land in train <em>and</em> test [@kapoor2023leakage] → inflated lab scores | Strict **group split by patient ID / slide** (0% overlap!) |
| **4. Background shortcuts (<em>Shortcut Learning</em>)** | Network keys on clinic logo, ruler, or cell rim instead of disease marker [@geirhos2020shortcut] | External test sites + visual focus inspection with **Grad-CAM (Lecture 09!)** |

> **Debugging rule:** Whenever a top pre-trained model performs surprisingly poorly, 9 times out of 10 the culprit is **mismatched pixel normalization (Pitfall 1)** or missing **Fine-Tuning under Domain Shift (Pitfall 2)**.
<!-- notes -->
We will demonstrate Pitfall 1 with real measurements in the malaria benchmark shortly: feeding MobileNetV2 incompatible BGR-centered inputs (a real classic from older Keras pipelines!) immediately costs several percentage points of accuracy even though training finishes without a single error!
:::

This is how compact and bug-free complete **2-phase Transfer Learning with `MobileNetV2`** looks in modern **PyTorch**:

```python
from torchvision import models
import torch.nn as nn
import torch

# 1. Load pre-trained MobileNetV2 + its exact matching preprocessing
weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
preprocess = weights.transforms()  # Guarantees exact size & RGB normalization!
model = models.mobilenet_v2(weights=weights)

# 2. PHASE 1 (Feature Extraction): Freeze entire backbone & attach new head
for param in model.features.parameters():
    param.requires_grad = False
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(model.last_channel, 2),  # 1,280 features -> 2 target classes (2,562 weights)
)
model = model.to(device)
opt_phase1 = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-2)

# ... (after a few epochs of Phase 1) ...

# 3. PHASE 2 (Fine-Tuning): Unfreeze top blocks & refine with a 10x smaller learning rate!
for param in model.features[14:].parameters():  # top 5 blocks (= features[-5:])
    param.requires_grad = True
opt_phase2 = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad], lr=1.5e-4, weight_decay=1e-2
)
```

Important technical note for **Phase 1**: when a frozen backbone contains `BatchNorm2d` layers, those layers should stay in `eval()` mode while training only the head so their ImageNet-calibrated running means and variances are not shifted by small domain batches (our notebook handles this automatically).

:::slides-only{minutes="3.0" subtitle="Two-phase implementation with torchvision.models using MobileNetV2"}
### Transfer Learning in PyTorch: Freezing, Swapping the Head & Fine-Tuning

```python
weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
preprocess = weights.transforms()            # 1. Load exact matching RGB normalization!
model = models.mobilenet_v2(weights=weights)

# 2. PHASE 1: Freeze full backbone & attach new classification head (lr = 1e-3)
for param in model.parameters():
    param.requires_grad = False
model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.last_channel, 2))
model = model.to(device)                     # Uses CUDA or Apple Silicon MPS

# 3. PHASE 2 (Fine-Tuning): Unfreeze upper blocks (e.g., features[-5:] or layer4)
for param in model.features[-5:].parameters():
    param.requires_grad = True
opt_ft = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-4)
```

> **Universal 3-step pattern for any backbone:** **(1)** Load original preprocessing via `weights.transforms()`, **(2)** freeze base network and warm up the target head, **(3)** under *Domain Shift*, fine-tune the upper blocks of the model with a small learning rate [@paszke2019pytorch; @yosinski2014transferable].
<!-- notes -->
Walk line by line to show how readable this is: no confusing include_top=False and manual re-stitching needed. Load the ready-made model, freeze the backbone in two lines, overwrite model.classifier with a new nn.Linear(1280, 2), and send everything to device.
:::

---

## Case Study

*Level 2: Complete Medical Case Study in PyTorch on 27,558 Real Microscope Blood Cells*

:::slides-only{layout="section" minutes="0.5"}
# 4. Case Study: Malaria Microscopy
## From Microscope Dataset to Model Benchmark & Clinical Reality Check
:::

### Clinical Context and the NIH Malaria Dataset

**Malaria** is caused by single-celled parasites of the genus *Plasmodium* (above all the life-threatening species *Plasmodium falciparum*), transmitted through the bite of female *Anopheles* mosquitoes, causing **over 200 million infections** and hundreds of thousands of deaths worldwide every year [@who2016malaria]. To this day, the clinical gold standard for low-cost diagnosis and measuring parasite density is **manual light microscopy of Giemsa-stained blood smears** [@who2016malaria]: trained specialists must inspect hundreds of fields of view containing thousands of red blood cells under high magnification for tiny blue-purple parasite rings, a slow, fatiguing task for which qualified laboratory staff are scarce in many rural endemic regions.

The official, publicly available **NIH Malaria Cell Images Dataset** by **Sivaramakrishnan Rajaraman et al.** at the *U.S. National Library of Medicine* tackles this exact scaling bottleneck [@rajaraman2018malaria] (Public Domain):
- **Size & origin:** At *Chittagong Medical College Hospital* in Bangladesh, thin Giemsa-stained blood smears from 150 patients infected with *P. falciparum* and 50 healthy individuals were photographed using a smartphone mounted to a microscope eyepiece and segmented and labeled cell by cell by experts. In total, the dataset contains exactly **27,558 single-cell images**: **13,779 infected cells (`Parasitized`, class 1)** and **13,779 healthy cells (`Uninfected`, class 0)** (majority baseline = **50.0%**).
- **Our leakage-free patient split (guarding against Pitfall 3):** Every image filename encodes its blood smear and patient ID (e.g., `C100P61ThinF_IMG_..._cell_163.png` for smear `C100` / patient `P61`; 200 unique smear IDs in total, where infected smears contribute both parasitized and neighboring uninfected cells). Instead of shuffling all 27,558 files blindly, we split **strictly by smear ID** into **140 training smears** (70%, 19,649 cells), **30 validation smears** (15%, 4,324 cells), and **30 completely unseen test smears** (15%, 3,585 cells)! Not a single patient from the test set ever appears during training.

:::slides-only{minutes="2.5" subtitle="Medical motivation & leakage-free experimental design"}
### Case Study: Automated Malaria Detection in Blood Smears
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Medical Background &amp; Task [@who2016malaria]</strong>
<ul>
<li><strong>&gt; 200M malaria cases per year:</strong> Microscopy of Giemsa-stained blood smears remains the low-cost diagnostic standard.</li>
<li><strong>Real-world bottleneck:</strong> Manually inspecting hundreds of fields of view is slow, tiring, and requires scarce specialists.</li>
<li><strong>Model task:</strong> Reliably classify individual cells as <strong>Parasitized (1)</strong> vs. <strong>Uninfected (0)</strong>.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Official NIH Dataset [@rajaraman2018malaria]</strong>
<ul>
<li><strong>27,558 real blood cells</strong> from 200 individuals: perfectly balanced (13,779 infected / 13,779 healthy → 50.0% baseline).</li>
<li><strong>Strict patient split (preventing Data Leakage!):</strong> Split by smear ID (<code>C100P61...</code>) rather than random file split (140 / 30 / 30 smears)!</li>
<li><strong>Independent test set:</strong> 30 completely unseen patient smears (3,585 cells) for final evaluation.</li>
</ul>
</div>
</div>
</div>

> **Methodological rigor (Lecture 06):** Shuffling the 27,558 cell images at random would put neighboring cells from the same patient into both training and test; only a **patient split** measures genuine clinical generalization [@rajaraman2018malaria; @kapoor2023leakage]!
<!-- notes -->
Just like the 30 smartphone subjects in Lecture 07, medical imaging follows one clear rule: tomorrow the model must work on a new hospital patient whose blood smear and staining batch it has never seen before.
:::

### Step 3 of the Workflow: Exploratory Image Inspection (What Stands Out?)

Following our Data Science workflow from **Lecture 02** (*Explore the Data* before writing a single line of modeling code!) and inspecting real cells from different blood smears (Figure 10), three important properties jump out right away:
1. **Varying image resolutions:** The cropped single cells are far from uniform in size (widths and heights range from under 50 to over 380 pixels, with a median around 130 × 130 pixels). Our preprocessing must therefore scale every image cleanly to a fixed target size (such as 128 × 128 or 160 × 160 pixels) via `Resize`.
2. **Strong shape and color variation across smears:** Depending on smear thickness and Giemsa staining, healthy red blood cells look pale salmon in one slide, deep gray-purple in another, perfectly round in one cell, and heavily indented in another. A naive color threshold (*"if purple share > X, predict malaria"*) would immediately flag the healthy bluish smear in the top middle as a false positive!
3. **Arbitrary location and shape of the parasite:** True infection appears as a small, sharply bounded dark-purple ring or dot inclusion sitting anywhere on the cell: far left edge, dead center, double inclusion, or tucked right beneath the cell membrane. That makes it an ideal task for translation-equivariant 3 × 3 convolutional filters!

:::slides-and-book{minutes="2.5" subtitle="Explore the Data: Three observations from the raw images" title="Real NIH Malaria Cells Under the Microscope: Uninfected vs. Parasitized"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/08-malaria-zellraster-original.png" alt="Two-by-four grid of real microscope cell images from eight different patient smears from the NIH National Library of Medicine: top row shows four healthy cells (Uninfected, framed in teal, original sizes between 121x145 and 139x124 pixels, some pink and some strongly bluish-purple, but smooth inside); bottom row shows four infected cells (Parasitized, framed in amber, original sizes between 124x139 and 163x142 pixels, each containing distinct purple ring or dot inclusions in completely different parts of the cell)" />
<span class="ml-caption"><strong>Figure 10:</strong> Real single-cell crops from different blood smears of the NIH dataset (<em>U.S. National Library of Medicine</em>, Public Domain) [@rajaraman2018malaria]. Notice the varying image sizes, the wide swing in base staining across slides (top middle vs. top left), and the freely shifting position of the purple parasite (bottom row).</span>
</div>

> **Why data exploration is mandatory for images too:** Looking at real samples reveals immediately that **(1)** uniform `Resize` is needed, **(2)** overall color alone is misleading, and **(3)** the parasite can appear anywhere inside the cell.
<!-- notes -->
Point especially to the second image on the top row ("Uninfected", smear C147P108): the entire healthy cell shimmers purple! A naive color classifier without spatial edge and ring filters would shout "Malaria!" right away. A CNN, by contrast, detects the sharp local contrast of the small parasite ring inside the cell.
:::

### Systematic PyTorch Model Comparison on Unseen Patients

We now compare seven progressively refined experiments on the exact same **3,585 cells from 30 unseen test smears** (computed in PyTorch with Apple Silicon `MPS` acceleration, using Early Stopping on the validation smears; Figure 11):

| Model / Experiment in PyTorch | Trainable /<br>Total Parameters | Test Accuracy | Recall Infected<br>(Sensitivity) | ROC-AUC | Key Takeaway |
|---|---:|---:|---:|---:|---|
| **1. Fully Connected MLP** (64×64×3 flat → 256 → 128 → 2) | 3,179,138&nbsp;/&nbsp;3,179,138 | **67.9%** | 76.2% | 0.757 | Fails despite 3.18M weights because parasite position shifts! |
| **2. MobileNetV2 Frozen (WRONG BGR Scaling)** | 2,562&nbsp;/&nbsp;2,226,434 | **88.6%** | 86.1% | 0.951 | **Pitfall 1 proven:** Wrong channel/value normalization causes a steep accuracy drop |
| **3. MobileNetV2 Phase 1** (Backbone frozen, correct norm.) | **2,562**&nbsp;/&nbsp;2,226,434 | **92.8%** | 95.0% | 0.981 | Only 2,562 trained head weights, but *Domain Shift* (ImageNet ≠ blood cell) still limits score |
| **4. EfficientNet-B0 Phase 1** (Backbone frozen) | **2,562**&nbsp;/&nbsp;4,010,110 | **94.3%** | 95.2% | 0.983 | Same effect: frozen everyday-photo top filters plateau around ~92–94% |
| **5. Custom Compact CNN** (3 blocks + `GAP` + Augmentation) | **93,730**&nbsp;/&nbsp;93,730 | **95.3%** | 93.5% | 0.987 | 34× smaller than the MLP, 100% specialized to blood cells: very strong! |
| **6. MobileNetV2 Phase 2** (Fine-Tuning upper blocks, $\eta = 1.5\cdot 10^{-4}$) | 1,683,906&nbsp;/&nbsp;2,226,434 | **96.5%** | **95.1%** | 0.992 | **Domain Shift solved:** Careful fine-tuning substantially lifts accuracy & sensitivity! |
| **7. EfficientNet-B0 Phase 2** (Fine-Tuning upper blocks, $\eta = 1.5\cdot 10^{-4}$) | 3,158,302&nbsp;/&nbsp;4,010,110 | **96.5%** | **94.9%** | 0.991 | Combines pre-trained edge/texture filters with fine-tuned parasite detectors |

*(Note on total parameter count of `MobileNetV2`: replacing the original 1,000-class ImageNet head ($1{,}280 \times 1{,}000 + 1{,}000 \approx 1.28\text{M}$ weights) with our binary 2-class head (2,562 weights) reduces total size from 3.50M to 2.23M parameters; similarly, `EfficientNet-B0` drops from 5.29M to 4.01M parameters.)*

*Additional finding on patient leakage (Pitfall 3):* Comparing validation scores on our custom compact CNN (#5) exposes the data leak clearly. On a **naive random cell split** (neighboring cells from the same patient in both training and validation), the network reports a flattering **95.5% validation accuracy** with a validation loss of just 0.151. On **genuinely new patient smears**, however, best validation accuracy sits at **93.4%** and validation loss climbs to 0.208 (a real-world loss more than a third higher!).

:::slides-and-book{minutes="3.0" subtitle="Seven experiments on completely unseen test patients" title="PyTorch Benchmark on NIH Malaria: MLP vs. Custom CNN vs. 2-Phase Transfer Learning"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/08-malaria-modellvergleich.png" alt="Two-panel result chart on the unseen test smears of the NIH Malaria dataset: Left 1. Grouped horizontal bar chart of Test Accuracy and Recall Infected (Sensitivity) across all 7 models (1. Fully connected MLP 64x64 flat collapses to ~68% despite 3.18M weights; 2. MobileNetV2 with wrong BGR scaling drops sharply as a warning example; 3. & 4. Frozen Phase-1 backbones MobileNetV2 and EfficientNet-B0 reach solid numbers with only 2,562 trained head weights but feel Domain Shift; 5. Custom compact CNN with GAP and only 93,730 weights as well as 6. & 7. Phase-2 fine-tuned MobileNetV2 and EfficientNet-B0 reach top scores around ~96%); Right 2. 2x2 confusion matrix of the best fine-tuned model on the unseen test smears showing TN, FP, FN (missed infections), and TP" />
<span class="ml-caption"><strong>Figure 11:</strong> Reproducible PyTorch benchmark on the full NIH Malaria dataset (27,558 cells [@rajaraman2018malaria], evaluated on 30 unseen test smears; hardware: Apple Silicon <code>MPS</code>). Right, the clinical confusion matrix: in medicine, alongside overall accuracy, minimizing missed infections (FN, bottom left; see decision threshold tuning in <strong>Lecture 06</strong>) is paramount.</span>
</div>

> **Core finding:** The **fully connected MLP** fails despite 3.18M weights (67.9%). A **compact CNN with `GAP` (93,730 weights)** and **fine-tuned Transfer Learning backbones (Phase 2)** reach **96.5% accuracy** on brand-new patients!
<!-- notes -->
This single slide tells the entire story of Lecture 08 in real numbers: 1. At the top, proof of why MLPs are not vision models (67.9% despite over 3M weights). 2. The second bar (purple-gray) proves Pitfall 1 (wrong image scaling). 3. The jump from Phase 1 (amber) to Phase 2 (teal) shows exactly why fine-tuning with a small learning rate is essential under medical Domain Shift!
:::

Let us pull together the **three most important methodological lessons** from this benchmark:
1. **Spatial structure beats raw parameter count by a wide margin:** At 93,730 weights, our small `CompactMalariaCNN` has **34 times fewer parameters** than the pixel MLP (3,179,138 weights) and **180 times fewer parameters** than the same 128×128 CNN using an old `Flatten + Dense(512)` head (16.9M weights), yet jumps from 67.9% to **95.3%** test accuracy! Good compression through local, shared 3 × 3 filters generalizes; brute-force full connectivity does not.
2. **Why frozen ImageNet models initially trail a specialized CNN on microscopy, and how Phase 2 solves it:** With 27,558 clean single cells, a small custom CNN has enough training data to dedicate 100% of its 93,730 weights to blood cells and purple parasite rings. A **completely frozen** `MobileNetV2` (92.8%) or `EfficientNet-B0` (94.3%), by contrast, cannot yet adapt its top filters tuned to dogs, cars, and everyday objects during Phase 1 (*Domain Shift*). Once we unfreeze the upper blocks in **Phase 2** at a small learning rate ($\eta = 1.5 \cdot 10^{-4}$) for just 6 epochs, `MobileNetV2` climbs to **96.5%** and `EfficientNet-B0` reaches **96.5%** (with a ROC-AUC of 0.992)! And if your own project has only 400 photos instead of 27,558, Transfer Learning's lead over training from scratch becomes far wider still.
3. **Account for clinical error costs (Recap [Lecture 06](/en/06-model-evaluation/)):** In the confusion matrix (Figure 11, right), a **missed malaria infection (FN, false negative)** is medically far more dangerous than a false alarm (FP), which a lab specialist can verify on screen in seconds. Lowering the decision threshold from $\tau = 0.50$ to, say, $\tau = 0.25$ (**[Lecture 06](/en/06-model-evaluation/)**) pushes Recall on infected cells above 98% right away.

:::slides-only{minutes="2.5" subtitle="Interpreting the benchmark measurements"}
### Three Key Lessons from the Malaria Benchmark
1. **Spatial compression beats parameter mass:** Our custom `GAP` CNN (93,730 weights) is **34× smaller** than the pixel MLP (3.18M), yet boosts accuracy on unseen patients from **67.9% to 95.3%**!
2. **Understand Domain Shift &amp; resolve it with Fine-Tuning:**
   - **Phase 1 (frozen):** Just 2,562 trained head weights reach **92.8% to 94.3%** within minutes, still capped by everyday-photo top filters.
   - **Phase 2 (Fine-Tuning at $\eta = 1.5\cdot 10^{-4}$):** Adapts upper blocks to microscopy and lifts both `MobileNetV2` and `EfficientNet-B0` to **96.5%** (ROC-AUC **up to 0.992**).
3. **Evaluation &amp; threshold (Lecture 06):** A random cell split inflates validation via patient leakage (95.5% vs. 93.4% on unseen smears); in screening, lower $\tau < 0.50$ to minimize missed infections (FN).

> **Important nuance:** With 27,500 images of a narrow specialized task, a lean custom CNN gets surprisingly far; on small datasets (< 2,000 images) or complex everyday scenes, **2-phase Transfer Learning** wins clearly.
<!-- notes -->
This nuanced judgment is what separates experienced practitioners from recipe copiers: understanding *why* frozen ImageNet knowledge only reveals its full power on microscopy after Phase-2 fine-tuning.
:::

### Interactive Live Demo: A Malaria Cell Travels Layer by Layer Through Our CNN

How does our small **`CompactMalariaCNN`** (Model 5, 93,730 parameters) manage internally to tell a heavily purple-stained healthy cell apart from a genuine edge parasite? In the interactive live demo below, you can trace real PyTorch intermediate activations for **six completely unseen test cells** from our 30 independent patient smears step by step, from the RGB input image (3 × 128 × 128) through **Block 1** (32 × 64 × 64: edges & cell contour), **Block 2** (64 × 32 × 32: textures & arcs), **Block 3** (128 × 16 × 16: parasite hotspots), and **Global Average Pooling** (128 channel votes) to the **Softmax diagnosis**. Click any feature map to project its activation directly back onto the original cell, or start the automatic walkthrough (**▶ Run Through Network**):

:::marimo{title="CNN Layer X-Ray: Layer-by-Layer Pass of Real Malaria Cells" source="/notebooks/en/marimo/08_cnn_layer_xray.py" description="Watch live as 6 unseen NIH test cells (including a clear parasite, edge parasite, heavily purple-stained healthy decoy cell, and borderline case) flow through Blocks 1–3, Global Average Pooling, and Softmax of our trained CompactMalariaCNN."}
:::

:::slides-only{minutes="3.5" subtitle="Case Study Live Demo: Forward pass through all CNN layers"}
### Live Demo: A Malaria Cell Travels Through Every Layer of Our CNN
<iframe src="/marimo/en/08_cnn_layer_xray/index.html?embed=slide" title="Interactive layer-by-layer pass through CompactMalariaCNN on six real unseen NIH malaria cells" class="ml-demo-iframe"></iframe>

> **From pixel to diagnosis:** Spatial size shrinks (128 → 64 → 32 → 16), edges turn into parasite hotspots, and `GAP` + `Softmax` combine all 128 channel votes.
<!-- notes -->
This live demo displays genuine PyTorch activations from our 93,730-parameter CompactMalariaCNN on completely unseen test cells. Great classroom flow: first click "Run Through Network" and watch spatial resolution shrink from 128x128 to 64x64, 32x32, and 16x16 while generic edges in Block 1 turn into a crisp parasite hotspot in Block 3. Next, switch to the heavily purple-stained healthy decoy cell: despite the deceptive base color, the red Infected channels stay quiet in Block 3 and the green Uninfected votes win in the GAP chart! Finish on the borderline case as a smooth transition to the next slide (Human-in-the-Loop).
:::

### From Curated Dataset to Hospital Routine: Reality Check & Division of Labor

Does 95%+ test accuracy on single cells mean our app can replace doctors and lab technicians tomorrow? **Clearly no**, and looking at real clinical field studies shows exactly why [@who2016malaria; @reeschanner2023malaria]:

- **Curated single-cell lab vs. real field smear:** In the NIH dataset, every cell was pre-cropped cleanly one by one. On real hospital microscope slides, blood cells overlap, smear thickness and water pH fluctuate, and most notably **stain precipitates, platelets (thrombocytes), and nuclear remnants (Howell-Jolly bodies)** leave small purple dots that look almost indistinguishable from real parasites!
- **Where do approved AI microscopes stand today?** Clinical evaluations of automated AI microscopes (such as the study by **Roxanne Rees-Channer et al.** on returning travelers in the UK [@reeschanner2023malaria]) paint a balanced picture. On real field smears, end-to-end systems reach a sensitivity of roughly **88% to 90%**, matching approximately a **WHO Level 2 microscopist**. At very low parasite densities and for distinguishing exact *Plasmodium* species, however, they still trail top human experts (**WHO Level 1**: > 90% sensitivity plus accurate species identification and parasite counting [@who2016malaria]).
- **Best practical division of labor: model pre-screening, human review (*Human-in-the-Loop*):** While a human specialist can carefully inspect around 5,000 cells per hour before fatigue sets in, an automated AI microscope scans **hundreds of thousands of cells per hour** without tiring! The proven real-world setup is therefore **not either/or, but teamwork**: the model performs rapid **mass pre-screening** across the entire slide and queues the 20 to 50 most suspicious cells sorted on screen for final expert verification.

**Try it yourself (locally on GPU / Apple Silicon `MPS` or on Google Colab):**
- **Exercise notebook:** [`notebooks/en/exercises/08_malaria_cnn_transfer_pytorch.ipynb`](/notebooks/en/exercises/08_malaria_cnn_transfer_pytorch.ipynb) ([Open directly in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/exercises/08_malaria_cnn_transfer_pytorch.ipynb))
- **Complete solution notebook:** [`notebooks/en/solutions/08_malaria_cnn_transfer_pytorch_solution.ipynb`](/notebooks/en/solutions/08_malaria_cnn_transfer_pytorch_solution.ipynb) ([Open solution in Google Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/en/solutions/08_malaria_cnn_transfer_pytorch_solution.ipynb))

:::slides-only{minutes="3.0" subtitle="Data quality in clinical routine, artifacts, and Human-in-the-Loop"}
### Why 95% in the Lab Does Not Transfer Directly to Clinical Practice
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Real Hospital Hurdles [@who2016malaria; @reeschanner2023malaria]</strong>
<ul>
<li><strong>Reality gap:</strong> Real smears contain overlapping cells, dust, platelets &amp; purple <strong>stain precipitates</strong> (which mimic parasites!).</li>
<li><strong>Clinical studies [@reeschanner2023malaria]:</strong> Automated AI microscopes reach <strong>~88–90% sensitivity</strong> in the field (≈ WHO Level 2 standard).</li>
<li><strong>WHO Level 1 experts [@who2016malaria]:</strong> Require &gt; 90% plus exact <em>Plasmodium</em> species ID &amp; parasite density counts.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Optimal Division of Labor (Human-in-the-Loop)</strong>
<ul>
<li><strong>Human alone:</strong> High precision on artifacts, but only ~5,000 cells/hour &amp; fatigue.</li>
<li><strong>Model alone:</strong> Scans <strong>hundreds of thousands of cells/hour</strong> tirelessly, but trips on stain artifacts.</li>
<li><strong>Practical workflow:</strong> <strong>Model pre-screening</strong> followed by <strong>human verification of flagged suspects</strong>!</li>
</ul>
</div>
</div>
</div>

> **Practical lesson:** High accuracy on a curated dataset is no substitute for clinical validation; the greatest real-world value comes from **model pre-screening paired with expert review (*Human-in-the-Loop*)**.
<!-- notes -->
This perspective sharpens students' critical judgment across every discipline: a strong Kaggle or paper score on pre-segmented single images is only the beginning of building a real product, not the finish line (callback to the 5% ML code picture from Lecture 06!).
:::

---

## Summary

*Level 2: Decision Compass for Your Own Computer Vision Projects*

:::slides-only{layout="section" minutes="0.5"}
# 5. Summary & Outlook
## Decision Compass, Vision Transformers (ViT), YOLO & SAM
:::

### Decision Compass for Your Own Computer Vision Projects

Which strategy should you choose when tackling a new vision problem in university coursework, research, or industry?

| Your Starting Situation | Recommended Strategy in PyTorch | Rationale |
|---|---|---|
| **Few images (100 to 2,000), subjects resemble everyday photos** (products, animals, vehicles, plants) | **Transfer Learning Phase 1** (frozen `EfficientNet-B0` or `ResNet50` + Data Augmentation) | Universal ImageNet filters fit right away; only ~2,500 head weights prevent overfitting [@yosinski2014transferable] |
| **Specialized domain with *Domain Shift*** (microscopy, X-rays, satellite, surface defects) | **2-Phase Transfer Learning** (Phase 1 at $\eta = 10^{-3}$, then **Phase 2 Fine-Tuning** of upper blocks at $\eta \approx 10^{-4}$) | Combines stable edge/texture filters with domain-adapted high-level object filters |
| **Deployment on smartphone, Raspberry Pi, drone, or browser** (tight memory, real time) | **`MobileNetV2` / `MobileNetV3`** (3.5M parameters, ~14&nbsp;MB) [@sandler2018mobilenetv2; @howard2019mobilenetv3] | Depthwise separable convolutions deliver real-time inference even without a server GPU |
| **Large specialized dataset (> 20,000 small images) or unusual channel count** (e.g., 5-channel multispectral sensor) | **Custom compact CNN** (3–4 blocks `Conv2d + BatchNorm + ReLU + MaxPool` + **`GAP`**) | Under 100,000 parameters, tailored directly to your exact channel count and resolution |

:::slides-only{minutes="2.5" subtitle="Which approach fits which vision project?"}
### Decision Compass for Computer Vision in Practice

| Project Situation | Best Choice in PyTorch | Why? |
|---|---|---|
| **Limited data (< 2,000 everyday photos)** | **Transfer Learning Phase 1** (frozen `EfficientNet-B0` / `ResNet50`) | Only ~2,500 head weights → minimal overfitting, ready in minutes [@yosinski2014transferable] |
| **Medicine, microscopy, lab (*Domain Shift*)** | **2-Phase Transfer Learning** (Phase 1 → **Phase 2 Fine-Tuning** at η ≈ 10⁻⁴) | Gently adapts upper feature layers to domain structures without erasing edge knowledge |
| **Smartphone, edge camera, real time** | **`MobileNetV2` / `MobileNetV3`** [@sandler2018mobilenetv2; @howard2019mobilenetv3] | Ultra-compact (~14&nbsp;MB), runs in milliseconds on mobile chips |
| **Custom sensors (e.g., 5 channels) &amp; abundant data** | **Custom compact CNN with `GAP`** (never massive `Flatten`!) | Free choice of input channels, < 100,000 weights, full control |

> **Pre-flight checklist:** 1. Strict **group/patient split** · 2. Use **`weights.transforms()`** · 3. **Data Augmentation on train only** · 4. **`Global Average Pooling`** instead of `Flatten`!
<!-- notes -->
The four items in the takeaway bar form the compact exam and project checklist for Lecture 08.
:::

---

## Outlook

*Beyond core lecture scope: Vision Transformers (ViT), Object Detection (YOLO) & Segmentation (SAM)*

For more than three decades, local convolutions (`Conv2d`) stood as an unshakable foundation of Computer Vision. Since **2020/2021**, the field has expanded in two major directions:

1. **Vision Transformer (ViT): Image tiles as "words" without a single convolution:** At ICLR 2021, **Alexey Dosovitskiy et al.** demonstrated under the programmatic title *"An Image is Worth 16x16 Words"* [@dosovitskiy2021vit] that the very same **Transformer architecture** powering Large Language Models (**[Lecture 10](/en/10-sequences-transformers-llms/)**) can classify images at top accuracy completely without sliding 3 × 3 convolutions! To do so, a Vision Transformer slices a 224 × 224 image into a fixed grid of **14 × 14 = 196 square patches of 16 × 16 pixels each** (Figure 12), projects each patch linearly into an embedding vector (**[Lecture 03](/en/03-unsupervised-learning/)**), and adds a **Positional Embedding** so the model knows which patch came from the top left and which sat in the center. Through **Self-Attention ([Lecture 10](/en/10-sequences-transformers-llms/))**, **every patch then compares itself simultaneously with all 195 other patches** across the entire image!
   - *When does a CNN win, and when does ViT?* Because a ViT has no built-in local neighborhood assumption (*inductive bias*), it learns significantly worse than a CNN when trained from scratch on small datasets. Once pre-trained on millions of images and adapted via **2-phase Transfer Learning**, however (on our exact same 30 unseen NIH test smears, `ViT-Tiny` from `timm` [@wightman2019timm] reaches **96.6% test accuracy**, **97.0% sensitivity** on infected cells, and a **ROC-AUC of 0.994** after just 2 fine-tuning epochs!), its global view across the entire image shines [@dosovitskiy2021vit].

:::slides-and-book{minutes="2.5" subtitle="Outlook 1: Bridge to Transformers in Lecture 10" title="Vision Transformer (ViT): 16×16 Image Patches Instead of Sliding 3×3 Filters"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/en/08-vit-patches-vergleich.png" alt="Side-by-side view of the 14x14 patch grid of a Vision Transformer (each 16x16 pixels = 196 patches) on two real NIH blood cells: Left 1. Healthy cell split into 196 patches (all inner pink cell patches look similar without any local contrast break); Right 2. Infected cell split into 196 patches (just a few patches on the left edge contain the sharp purple parasite; through Self-Attention all patches relate this anomaly globally right away)" />
<span class="ml-caption"><strong>Figure 12:</strong> Core principle of the <strong>Vision Transformer (ViT)</strong> by <strong>Dosovitskiy et al.</strong> [@dosovitskiy2021vit]: instead of sliding a 3 × 3 filter pixel by pixel, the model divides a 224 × 224 image into 14 × 14 = 196 patches of 16 × 16 pixels and lets <strong>Self-Attention</strong> compare every patch directly with every other patch (full Transformer mechanics follow in <strong>Lecture 10</strong>).</span>
</div>

> **CNN vs. Vision Transformer:** CNNs excel through built-in local neighborhood structure on small-to-medium datasets & mobile devices; **pre-trained Vision Transformers** often lead on massive datasets thanks to their global image context [@dosovitskiy2021vit].
<!-- notes -->
A great visual bridge to Lecture 10: on the right grid you can immediately spot how the purple parasite falls cleanly inside two of the 196 small 16x16 squares. To a Transformer, those 196 patches are literally like a sentence of 196 words!
:::

:::vertiefung{title="Mathematical & Technical Deep Dive 2: How a Vision Transformer (ViT) Turns 16×16 Pixel Patches into Token Vectors"}
Let us trace the exact tensor dimensions of a standard **Vision Transformer (`ViT-Base/16`)** [@dosovitskiy2021vit] from image file to classification:
1. **Patch splitting:** An RGB input image $x \in \mathbb{R}^{3 \times 224 \times 224}$ is divided into $N = \frac{224}{16} \times \frac{224}{16} = 14 \times 14 = \mathbf{196}$ non-overlapping patches of shape $3 \times 16 \times 16$.
2. **Linear patch embedding:** Each patch contains $3 \times 16 \times 16 = \mathbf{768}$ color values and is projected by a learnable matrix $E \in \mathbb{R}^{768 \times D}$ ($D = 768$ for `ViT-Base`, $D = 192$ for `ViT-Tiny`) into a token vector. *(Engineering trick in PyTorch: mathematically, this is identical to a single convolutional layer `nn.Conv2d(3, D, kernel_size=16, stride=16)`!)*
3. **`[CLS]` summary token & positional vectors:** One learnable classification vector $x_{\text{cls}} \in \mathbb{R}^D$ is prepended to the 196 image patches (total sequence length: **197 tokens**). Because an unordered set of patches would lose spatial layout, a dedicated learnable **Positional Embedding** $p_i \in \mathbb{R}^D$ is added to every position $i \in \{0, \dots, 196\}$.
4. **Global Self-Attention vs. quadratic cost $\mathcal{O}(N^2)$:** In every Transformer layer, each of the 197 tokens queries all 197 tokens ($197 \times 197 = 38{,}809$ pairwise comparisons). If image resolution rises to, say, 1,024 × 1,024 pixels (4,096 patches), this pairwise matrix grows quadratically to **16.8 million comparisons per layer**, which is a major reason why CNNs and hybrid windowed architectures remain vital for high-resolution microscopy and real-time edge vision.
:::

### What Happens Layer by Layer Inside a Vision Transformer?

Unlike a CNN, which progressively halves spatial dimensions via `MaxPool2d` (128 → 64 → 32 → 16) and only reaches a wide field of view in deeper layers, a Vision Transformer keeps the **14 × 14 patch grid unchanged across all 12 blocks**. Each Transformer block pairs two operations with residual connections: first, **Multi-Head Self-Attention** exchanges information *across* all 197 tokens through multiple parallel "viewpoints" (heads); then a small **MLP** processes each token individually. Across the depth of our `ViT-Tiny` (12 blocks, 3 heads, $D = 192$), a clear division of labor emerges:

- **Stages 0–1 (Patch Embedding & Positional Vectors):** Each 16 × 16 patch is linearly mapped to a 192-dimensional vector and summed with its learned **Positional Embedding**. Only through these positional vectors does the Transformer acquire a 2D sense of space: neighboring patches develop strongly similar encodings even though no fixed convolutional neighborhood was ever hard-coded.
- **Stage 2 (Early Blocks, Blocks 1–4):** In the earliest layers, the three attention heads partly inspect local cell edges and brightness contrasts, while already weaving initial **global cross-connections** across the entire image. A patch on the left cell rim can already communicate directly with a patch on the opposite rim in Block 2, something a CNN needs several stacked convolution and pooling blocks to achieve.
- **Stage 3 (Middle Blocks, Blocks 5–8):** Midway through the network, heads specialize increasingly in semantic regions: one head separates the dark microscope background from the cell body, another tracks the cell boundary, and a third compares suspicious color or texture anomalies directly against the rest of the healthy cell surface. That exact global comparison guards against color decoys: when Giemsa stain tints an entire healthy cell deep purple, all interior patches look alike and no local outlier signal fires.
- **Stages 4–5 (Late Blocks, Rollout & `[CLS]` Diagnosis, Blocks 9–12):** In the top layers, the prepended **`[CLS]` summary token** aggregates all diagnostic clues from the 196 patches. The **12-Block Attention Rollout** traces this flow of information back through every layer and pinpoints the 2 to 4 decisive parasite patches. Finally, a single linear head (`Linear(192, 2)` + `Softmax`) scores this 192-dimensional `[CLS]` vector, serving as the direct counterpart to our CNN's 128-channel `GAP` vector.

How does the Vision Transformer "see" the **exact same six unseen malaria cells** as our CNN in the Case Study? In the interactive live demo below, you can inspect the genuine PyTorch activations of our fine-tuned **`ViT-Tiny`** (96.6% test accuracy) step by step alongside the CNN, including revealing cases where its global view detects faint parasites far more confidently (99.7% vs. 83.0%) yet can also err with overconfidence on a hard borderline cell. Click directly on any 16 × 16 patch in the cell image to light up its positional neighborhood or global patch-to-patch attention live:

:::marimo{title="Vision Transformer X-Ray: ViT-Tiny Layer by Layer on Real Malaria Cells" source="/notebooks/en/marimo/08_vit_layer_xray.py" description="Compare the exact same 6 unseen NIH malaria cells inside a Vision Transformer (ViT-Tiny): 14×14 patches, learned positional similarity, Multi-Head Self-Attention in Blocks 2/6/12 (click any patch!), 12-block rollout, and [CLS] diagnosis directly beside the CNN."}
:::

:::slides-only{minutes="3.5" subtitle="Outlook Live Demo: The same 6 malaria cells inside a Vision Transformer (ViT-Tiny)"}
### Live Demo: A Malaria Cell Travels Through a Vision Transformer (ViT)
<iframe src="/marimo/en/08_vit_layer_xray/index.html?embed=slide" title="Interactive layer-by-layer walkthrough of ViT-Tiny with Multi-Head Self-Attention on the same six NIH malaria cells" class="ml-demo-iframe"></iframe>

> **Reaching the diagnosis without convolution:** Unlike a CNN, the 14 × 14 patch grid stays fixed across all 12 blocks; Self-Attention links patches globally from layer 1 and gathers the diagnosis in the `[CLS]` token.
<!-- notes -->
Direct side-by-side comparison to the CNN live demo on slide 33 using the exact same six unseen malaria cells! Three great classroom clicks: (1) In Stage 1 "Embed + Pos", click different patches on the left: the learned 2D neighborhood of the Positional Embeddings immediately lights up red on the right. (2) In Stage 2 or 4, click directly on the parasite in the cell image: patch-to-patch Self-Attention reveals which other patches across the entire image communicate with it. (3) In Stage 4 show the "12-Block Rollout" and in Stage 5 the direct CNN vs. ViT-Tiny comparison (especially on the faint parasite and borderline case), setting up an ideal bridge to DINOv2 attention in Lecture 09 and Self-Attention in Lecture 10!
:::

2. **Beyond single-image classification: Object Detection (`YOLO`) & Segmentation (`SAM`):** Today's case study answered *"What is in this image?"* for a pre-cropped single cell (**Image Classification**, Figure 13, left). On a full microscope blood smear holding 300 cells, or a car's front camera in city traffic, however, all objects must first be **located and outlined**:
   - **Object Detection (e.g., `YOLO`, *You Only Look Once* [@redmon2016yolo], or Transformer-based `DETR` [@carion2020detr]):** Predicts any number of **bounding boxes** $[x, y, w, h]$ together with class labels and confidence scores in a single fast forward pass (such as all 250 blood cells in a field of view, or pedestrians, traffic lights, and road signs in real time at over 60 frames per second).
   - **Image Segmentation (classically biomedical with `U-Net` [@ronneberger2015unet], and universally with `Segment Anything / SAM` [@kirillov2023sam]):** Goes one step further and assigns **every individual pixel** to the exact object contour it belongs to, essential for measuring the exact volume of a tumor in an MRI or cleanly separating overlapping blood cells. As a modern **Vision Foundation Model** (trained on 11 million images with over 1 billion masks), `SAM` can cleanly isolate even previously unseen objects like microscope cells from a single mouse click (*promptable segmentation*) without retraining [@kirillov2023sam].

:::slides-and-book{minutes="2.5" subtitle="Outlook 2: What comes after single-image classification?" title="Three Core Tasks in Computer Vision: Classification, Detection (YOLO) & Segmentation (SAM)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/en/08-vision-aufgaben-uebersicht.drawio.svg" alt="Three-column overview of Computer Vision tasks: 1. Image Classification (Lecture 08, question: WHAT is in the image? output: 1 label per whole image such as Parasitized 99.1%, ResNet/MobileNet/EfficientNet/ViT); 2. Object Detection (question: WHAT is WHERE? output: multiple bounding boxes (x, y, w, h) + class in a blood smear or road traffic in real time, YOLO & DETR); 3. Image Segmentation (question: WHICH PIXEL belongs to what? output: pixel-accurate contour mask per cell or tumor, U-Net & Segment Anything SAM)" />
<span class="ml-caption"><strong>Figure 13:</strong> Positioning Image Classification (left) alongside <strong>Object Detection</strong> (<code>YOLO</code> [@redmon2016yolo], <code>DETR</code> [@carion2020detr], center) and <strong>pixel-accurate Segmentation</strong> (<code>U-Net</code> [@ronneberger2015unet], <code>SAM</code> [@kirillov2023sam], right). Under the hood, detectors and segmentation models build on the very same pre-trained CNN or ViT backbones.</span>
</div>

> **Modular principle:** Once you understand CNN and ViT backbones, you also understand the engine driving modern real-time detectors (`YOLO`) and universal segmentation models (`SAM`)!
<!-- notes -->
This also closes the loop on the practical question "Where did the 27,558 individually cropped cells in the NIH dataset come from?": in a full microscopy pipeline, a detector/segmenter first finds every individual red blood cell on the large smear image, and then the classifier evaluates each cell!
:::

That leaves exactly **one critical question** open at the end of this eighth chapter: our fine-tuned network reports *"99.4% probability of malaria"* on a blood cell with high confidence. **How do we know the network actually looked at the purple parasite inside the cell rather than at an accidental dent in the outer cell rim or a staining artifact?** Next week in **[Lecture 09](/en/09-explainable-ai-fairness/)**, we will open that exact X-ray toolkit for deep black-box models (**Explainable AI** with **Grad-CAM**, **Attention Heatmaps**, **SHAP**, **Fairness Audits**, and the **EU AI Act**) directly on today's malaria model!

:::slides-only{minutes="2.0" subtitle="Summary & cliffhanger to Lecture 09"}
### Takeaways & Outlook to Lecture 09: What Is Our Network Actually Looking At?
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Key Takeaways Today</strong>
<ul>
<li><strong>CNNs compress spatially:</strong> Small shared 3 × 3 filters + pooling + <code>GAP</code> beat multi-million-parameter MLPs with a fraction of the weights.</li>
<li><strong>Data Augmentation:</strong> Forces genuine invariance, provided it fits the domain and runs <strong>on training data only</strong>!</li>
<li><strong>2-Phase Transfer Learning:</strong> Freeze the pre-trained backbone first, then fine-tune with a small learning rate under <em>Domain Shift</em>.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Next Week: Lecture 09 (XAI, Fairness &amp; Law)</strong>
<ul>
<li><strong>Open trust question:</strong> Our network reaches ~96.5%, yet is it <em>actually</em> looking at the parasite or secretly at the cell border?</li>
<li><strong>Vision &amp; tabular XAI:</strong> Look directly inside models with <strong>Grad-CAM</strong>, <strong>Attention Maps</strong> &amp; <strong>SHAP</strong>!</li>
<li><strong>Responsibility:</strong> Algorithmic bias, fairness metrics &amp; obligations under the <strong>EU AI Act</strong>.</li>
</ul>
</div>
</div>
</div>

> **Closing thought:** High test accuracy tells you *how often* a model is right; only **Explainable AI (Lecture 09)** reveals *why* it makes those decisions.
<!-- notes -->
Compelling cliffhanger for next week: in Lecture 09 we will put today's exact MobileNetV2 under the Grad-CAM microscope on the same malaria cell and uncover a genuine surprise about where the frozen Phase-1 model looks compared to the fine-tuned model!
:::

---

## Self-Test and Exercises

*Levels 1 to 3: Comprehension, Application & Deep-Dive Challenge*

#### Level 1: Comprehension Questions (answerable without code)

1. An RGB photo of size 200 × 200 pixels is fed into the first layer of a neural network. Compare the exact number of learnable parameters (including biases) between **(a)** a fully connected MLP layer with 64 nodes (`nn.Linear`) and **(b)** a convolutional layer `nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, padding=1, bias=True)`. Why can layer (b) still recognize a pattern even when it shifts 50 pixels across the image?
2. A teammate runs a loop before `train_test_split` that randomly rotates each of 2,000 microscope images three times, saves all 8,000 images into one folder, and then randomly splits that folder 80 : 20 into training and test sets. She also applies `VerticalFlip` to a second dataset of road sign photos. What **two methodological mistakes** are hiding in this setup?
3. During **Transfer Learning** on a small custom dataset, why must you **not** immediately unfreeze the entire pre-trained backbone in epoch 1 and train it together with the freshly initialized classification head at a large learning rate ($\eta = 10^{-2}$)?

#### Level 2: Application and Calculation Tasks

4. A tensor of shape `(Batch = 16, Channels = 3, Height = 64, Width = 64)` passes sequentially through: **(1)** `nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)`, **(2)** `nn.MaxPool2d(kernel_size=2, stride=2)`, **(3)** `nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=0)` *(no padding!)*, and **(4)** `nn.AdaptiveAvgPool2d(1)`. Determine the exact tensor shape `(B, C, H, W)` after each of the four steps!
5. Open the interactive **3×3 Filter & Pooling Explorer** on the *malaria blood cell*: select the **diagonal edge filter** `[+2, +1, 0; +1, 0, -1; 0, -1, -2]` and toggle `ReLU` on and off. Which parts of the cell disappear under `ReLU` (marked blue without `ReLU`), and what information survives after 2 × 2 Max-Pooling?

#### Level 3: Deep-Dive Challenge (PyTorch Experiment in the Malaria Notebook)

6. Open [`notebooks/en/exercises/08_malaria_cnn_transfer_pytorch.ipynb`](/notebooks/en/exercises/08_malaria_cnn_transfer_pytorch.ipynb): on the unseen test smears, compare your `MobileNetV2` after **Phase 1** and **Phase 2** at three different decision thresholds $\tau \in \{0.50,\; 0.30,\; 0.15\}$ for the *Parasitized* class. By how much does the number of missed malaria cells (FN) drop, and how many additional false alarms (FP) appear in return (**[Lecture 06](/en/06-model-evaluation/)**)?

:::vertiefung{title="Solution Hints for the Self-Test (all 6 exercises)"}
- **On 1:** **(a) Fully connected MLP:** The image has $3 \times 200 \times 200 = 120{,}000$ inputs; with 64 target nodes that creates $(120{,}000 + 1) \times 64 = \mathbf{7{,}680{,}064}$ parameters. **(b) `Conv2d(3, 64, kernel_size=3)`:** Each of the 64 filters is a 3 × 3 × 3 cube (27 weights + 1 bias), totaling $(27 + 1) \times 64 = \mathbf{1{,}792}$ parameters (**over 4,280 times fewer!**). Through *weight sharing*, the exact same 3 × 3 × 3 filter slides over the position shifted by 50 pixels and produces the exact same response there.
- **On 2:** **Mistake 1 (duplicate Data Leakage + corrupted test set):** Augmenting *before* splitting places the original cell and slightly rotated copies of that same cell into both training and test sets at once; moreover, the test set now contains artificially altered images rather than pure real captures. **Mistake 2 (domain violation):** `VerticalFlip` turns road signs upside down, generating physically impossible or semantically wrong traffic signs.
- **On 3:** The newly attached classification head starts with random weights and emits huge, unguided error gradients during the opening steps. With an unfrozen backbone and large learning rate, those random gradients overwrite the finely tuned pre-trained filters within just a few updates (*Catastrophic Forgetting*). Always run Phase 1 first (backbone frozen), then Phase 2 at roughly a 10× smaller learning rate!
- **On 4:** After **(1)** `Conv2d(3→32, k=3, s=1, p=1)`: **`(16, 32, 64, 64)`** · After **(2)** `MaxPool2d(2, 2)`: **`(16, 32, 32, 32)`** · After **(3)** `Conv2d(32→64, k=3, s=1, p=0)`: $H_{\text{out}} = \lfloor (32 + 0 - 3)/1 \rfloor + 1 = 30$, giving **`(16, 64, 30, 30)`** · After **(4)** `AdaptiveAvgPool2d(1)`: **`(16, 64, 1, 1)`** (after `Flatten`: `(16, 64)`).
- **On 5:** Without `ReLU`, the convolution map contains both strong positive edges (bright→dark along the main diagonal, red) and strong negative opposite edges (dark→bright, blue). `ReLU` clamps all negative values to 0 so only one clearly oriented edge direction remains; 2 × 2 Max-Pooling compresses the area to one quarter while reliably preserving the brightest activations along the cell membrane and parasite.
- **On 6:** Lowering the threshold from 0.50 down to 0.20 or 0.15 typically raises Recall (Sensitivity) on infected cells above 98% to 99% (hardly any missed parasites), while false alarms (FP) rise moderately: the exact operating point desired for medical pre-screening with human final review (*Human-in-the-Loop*; full code in [`notebooks/en/solutions/08_malaria_cnn_transfer_pytorch_solution.ipynb`](/notebooks/en/solutions/08_malaria_cnn_transfer_pytorch_solution.ipynb)).
:::

---

## References and Further Reading

*Levels 2/3: Verified Primary Sources, Open-Access Textbooks & Interactive Resources*

### References

<!-- bibliography -->

### Annotated Reading Recommendations & Further Links

#### Annotated Reading Recommendations

- **S. J. D. Prince (2023), *Understanding Deep Learning*, Ch. 10 (*Convolutional Networks*) [@prince2023udl] & A. Zhang et al. (2023), *Dive into Deep Learning*, Ch. 7 & 8 (*Modern CNNs*) [@zhang2023d2l]:** Both standard textbooks are freely available in the browser and explain convolutions, pooling, ResNet, and Transfer Learning with outstanding illustrations and directly executable PyTorch code.
- **K. Fukushima (1980), *Neocognitron* [@fukushima1980neocognitron], Y. LeCun et al. (1998), *Gradient-based learning applied to document recognition* [@lecun1998lenet] & D. Cireșan, U. Meier, J. Schmidhuber (2012), *Multi-column deep neural networks for image classification* [@ciresan2012mcdnn]:** The three historical milestones spanning from the first deep convolutional hierarchy through backpropagation CNNs to the first superhuman GPU-CNN competition victory.
- **J. Yosinski et al. (2014), *How transferable are features in deep neural networks?* [@yosinski2014transferable], K. He et al. (2016), *ResNet* [@he2016resnet], M. Sandler et al. (2018), *MobileNetV2* [@sandler2018mobilenetv2] & A. Dosovitskiy et al. (2021), *Vision Transformer* [@dosovitskiy2021vit]:** The four foundational architecture and Transfer Learning papers behind modern vision pipelines in industry and research.
- **S. Rajaraman et al. (2018), *PeerJ* [@rajaraman2018malaria] & R. R. Rees-Channer et al. (2023), *Frontiers in Malaria* [@reeschanner2023malaria]:** The original paper introducing our NIH Malaria dataset paired with a realistic clinical evaluation of automated AI microscopy.

#### Further Verified Links

- **CNN Explainer (Polo Club of Data Science, Georgia Tech): interactive live visualization of a complete CNN in the browser:** [https://poloclub.github.io/cnn-explainer/](https://poloclub.github.io/cnn-explainer/)
- **Stanford CS231n (*Deep Learning for Computer Vision*): open course notes on CNNs & Transfer Learning:** [https://cs231n.github.io/convolutional-networks/](https://cs231n.github.io/convolutional-networks/)
- **PyTorch `torchvision.models` documentation (overview of all pre-trained weights, Top-1 accuracies & parameter counts):** [https://pytorch.org/vision/stable/models.html](https://pytorch.org/vision/stable/models.html)
- **Official NIH Malaria Dataset (*U.S. National Library of Medicine*, Public Domain):** [https://lhncbc.nlm.nih.gov/LHC-downloads/downloads.html#malaria-datasets](https://lhncbc.nlm.nih.gov/LHC-downloads/downloads.html#malaria-datasets)
