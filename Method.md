---
layout: page
title: Approach
permalink: /Method/
toc:
  - {label: "Overview", id: overview}
  - {label: "Geometry-informed learning", id: giul}
  - {label: "Correspondence network", id: network}
  - {label: "Temporal identity continuity", id: ticm}
  - {label: "Refinement and correction", id: rcm}
  - {label: "Evaluation", id: evaluation}
  - {label: "Applications", id: applications}
---

<h2 id="overview">Overview</h2>

<p>
  μTracker is an unsupervised framework for multi-animal pose estimation. It lets a researcher place
  the points their biological question asks for — a paw, a snout, a tail base — on a single anchor
  frame, and then tracks those points across every individual in every frame, with no manually
  annotated training videos and no predefined anatomical landmarks. Three components work together:
</p>

<ul>
  <li><strong>Geometry-informed unsupervised learning (GIUL)</strong> generates synthetic training pairs with known correspondences from unlabelled video;</li>
  <li><strong>A coarse-to-fine correspondence network</strong> localizes arbitrary query points by matching visual features;</li>
  <li><strong>Temporal identity continuity (TICM) and a refinement-and-correction module (RCM)</strong> keep identities attached through contact and crossings, and flag unreliable tracks.</li>
</ul>

<figure class="fig fig-interactive" data-fig="1">
  {% include fig/fig1.html %}
  <figcaption>
    Overview of the μTracker workflow. <em>a</em>, Geometry-informed
    transformations for unsupervised learning. <em>b</em>, Architecture of the visual correspondence
    network (EfficientLoFTR + HRNet). <em>c</em>, Pixel-level feature matching for arbitrary-point
    tracking. <em>d</em>, Temporal identity continuity and forward–backward cycle-consistency checks.
  </figcaption>
</figure>

<h2 id="giul">Geometry-informed unsupervised learning</h2>

<p>
  Correspondence learning needs pairs of images in which the same point is known to appear in both.
  μTracker constructs these pairs without human labellers. A foundation model (SAM3) is initialized with
  user-provided point prompts to segment each target animal. Each target crop, its mask and a set of
  randomly sampled points are jointly subjected to independently sampled geometric
  transformations — rotation, grid or radial distortion, uniform bending — with colour jitter applied
  to the image only. The known transformations establish exact point correspondences between the two
  transformed foregrounds.
</p>

<p>
  To retain spatial context, the transformed foregrounds are composited onto backgrounds reconstructed
  from temporally separated frames (bidirectional transfer of foreground-free regions). The point sets
  and transformation parameters are resampled online at every training iteration, so a small pool of
  unlabelled video yields a diverse stream of correspondence pairs.
</p>

<h2 id="network">Correspondence network</h2>

<p>
  The visual correspondence network is built on the EfficientLoFTR coarse-to-fine architecture with a
  shared HRNet-W32 backbone (ImageNet-pretrained; the first convolution's RGB weights are averaged for
  grayscale input). The backbone extracts features at 1/2, 1/4 and 1/8 resolution. At the coarse stage
  a local-feature Transformer (embedding dimension 256, eight heads, four self- and four cross-attention
  layers with rotary positional embeddings) processes the 1/8 features, and dual-softmax matching
  yields an initial target location for each query point. At the fine stage, Transformer-updated coarse
  features are fused with backbone features at 1/4 and 1/2 resolution; an 8×8 patch around the query
  and a 10×10 patch around the coarse target are matched, and a subpixel offset is estimated from the
  normalized correlation map. Training combines focal losses on coarse and fine matching with an MSE
  localization loss on the subpixel offset.
</p>

<p>
  At inference the fixed anchor frame is matched to each target frame. The preceding prediction defines
  the centre of a search window; correspondences below a confidence of 0.1 are discarded. Because
  matching is dense and query-driven, the tracked points need not be predefined landmarks.
</p>

<h2 id="ticm">Temporal identity continuity (TICM)</h2>

<p>
  Multi-animal tracking fails when animals with similar appearance come into contact and their masks
  merge. TICM maintains each individual's identity across frames. At initialization the user's point
  prompts define each animal and its identity; a frozen SAM3 then propagates the corresponding instance
  masks. The initial mask of each animal provides an identity-specific reference for appearance and
  spatial extent, while motion is estimated from subsequent reliable predictions. These references are
  updated only when the propagated masks remain spatially and temporally consistent with the last
  reliable state; otherwise the last reliable state is retained, which prevents error accumulation and
  aids recovery. If propagation fails, the last intact mask re-prompts the segmentation model while
  excluding the other animals. After close crossings, TICM uses trajectory consistency to detect and
  correct identity swaps without modifying the underlying masks.
</p>

<h2 id="rcm">Refinement and correction (RCM)</h2>

<p>
  RCM improves point-tracking reliability through five complementary strategies:
</p>

<ul>
  <li><strong>Input preprocessing</strong> — instance contours are drawn (black, 2 px) on both training composites and inference crops, giving the matcher explicit boundary cues.</li>
  <li><strong>Anchor-frame selection</strong> — each track's anchor frame is chosen from posture geometry (elongation, solidity, bending, eccentricity, circularity, extent) and coarse matching quality (mutual nearest-neighbour matches with confidence &gt; 0.2), favouring extended postures that yield accurate correspondences.</li>
  <li><strong>Checkpoint selection</strong> — each checkpoint is evaluated on synthetic validation pairs generated with the same procedure as training; the one with the lowest validation RMSE is selected, with no manual labels.</li>
  <li><strong>Adaptive spatial constraints</strong> — candidate correspondences are restricted to an axis-aligned search window centred on the preceding prediction, with the half-width derived from the Euclidean displacement between mask centroids in adjacent frames and bounded so that extreme displacements caused by mask adhesion do not over-expand the window, applied at both coarse and fine stages.</li>
  <li><strong>Cycle consistency</strong> — each point is tracked from anchor frame A to target B and back to A; the Euclidean distance between the original and recovered position flags potentially unreliable trajectories.</li>
</ul>

<h2 id="evaluation">Evaluation</h2>

<p>
  μTracker was benchmarked against three supervised methods — SLEAP, DeepLabCut (DLC) and
  DLC-SuperAnimal (DLC-SA) — on recordings of two to five mice, with the supervised methods trained on
  10–100 manually annotated frames. HRNet with ImageNet pretraining achieved the lowest backbone RMSE
  (13.96 ± 2.47 px) on five-mouse videos and was used throughout. An ablation isolated the contribution
  of each module: the baseline reached 35.8% HOTA and 109.77 px RMSE; adding TICM raised HOTA to 59.1%
  and lowered RMSE to 74.69 px; the full model (with GIUL and RCM) reached <strong>87.6% HOTA and
  12.37 px RMSE</strong> — a 51.8 percentage-point HOTA gain and an 88.7% RMSE reduction over the
  baseline. On held-out two-mouse frames the median per-keypoint error was 3.8 px.
</p>

<figure class="fig fig-interactive" data-fig="2">
  {% include fig/fig2.html %}
  <figcaption>
    Quantitative evaluation. <em>a</em>, Recording arena. <em>b</em>,
    Backbone comparison (random vs ImageNet initialization). <em>c</em>, Ablation of TICM, GIUL and
    RCM on five-mouse recordings. <em>d</em>, Per-keypoint localization errors. <em>e</em>, Predicted
    vs ground-truth trajectories for two-, four- and five-mouse groups.
  </figcaption>
</figure>

<h2 id="applications">Applications</h2>

<p>
  The same pipeline generalizes across species with distinct body plans and locomotor strategies. In
  <em>Drosophila</em>, tracking 12 individuals revealed a continuum of trajectory geometries (the
  net-to-gross displacement ratio correlates with path curvature, Pearson <em>r</em> = −0.71) and
  individual heterogeneity in preferred body-axis orientation. In zebrafish, tracking three points
  along the body axis showed that larger tail-bend amplitudes accompany sharper turns (Spearman
  ρ = 0.69), with a consistent contralateral relationship between bend direction and turn direction.
  In <em>C. elegans</em>, head–tail tracking exposed intermittent locomotion with coordinated
  head–tail speed fluctuations and dynamic body-length changes. Cross-species HOTA and RMSE (Fig. 5,
  panels <em>h</em>–<em>i</em>) confirm robust tracking across all four species.
</p>

<figure class="fig fig-interactive" data-fig="5">
  {% include fig/fig5.html %}
  <figcaption>
    Cross-species analysis of locomotor organization in <em>Drosophila</em>,
    zebrafish and <em>C. elegans</em>, plus cross-species HOTA (<em>h</em>) and RMSE (<em>i</em>).
  </figcaption>
</figure>

<p>
  μTracker was also applied to behavioural phenotyping. Groups of five C57BL/6J (B6) and five
  BTBR T<sup>+</sup> Itpr3<sup>tf</sup>/J (BTBR) mice — a strain with autism-relevant phenotypes — were
  tracked in open-field arenas. BTBR groups showed more localized spatial occupancy and higher spatial
  recurrence (P = 1.3 × 10<sup>−6</sup>) and greater spinal curvature (P = 1 × 10<sup>−8</sup>) than B6
  groups. In mixed-strain pairs, B6 mice initiated more active approaches than their BTBR partners
  (model-estimated mean difference of 1.40 approaches per 1-min bin, P = 5.96 × 10<sup>−3</sup>), and nose–anogenital contacts
  accounted for more than half of close-range contact bouts in every pair (P = 8.3 × 10<sup>−7</sup>).
</p>

<figure class="fig fig-interactive" data-fig="4">
  {% include fig/fig4.html %}
  <figcaption>
    Movement patterns and social behaviour in B6 and BTBR mice: spatial
    occupancy, recurrence, spinal curvature, and nose–nose / nose–anogenital contact and approach
    initiation.
  </figcaption>
</figure>
