# Our solution to challenge 1.18: "Can we trust the atoms?"

This document explains the problem, the design of our solution, the reasons behind each choice,
and the results obtained so far. Section 6 reports the first complete run on the official data
(Kaggle, GPU). The summary files of that run are in `reports/run1/`. Section 7 lists what this
run taught us and what changed before the final run.

## 1. The problem

Scanning transmission electron microscopy images show atomic columns as bright spots. Analysis
pipelines locate these columns, and many pipelines first "enhance" the image with a denoiser.
The challenge asks two questions:

1. Does enhancement improve the **measurement** of column positions, or does it only make the
   image look better?
2. Can a system tell, image by image and column by column, **when its own output should not be
   trusted**?

The official rules fix the terms of the comparison:

* A predicted column matches a reference column one to one within 2 pixels.
* An image is a reliability failure when its F1 score is below 0.8.
* Each image receives an `image_confidence`. The official scorer ranks images by this value,
  keeps the top 25, 50, 75 and 100 percent, and reports the reliable yield: accepted images with
  F1 >= 0.8 divided by all images.
* The same fixed detector must be used before and after enhancement. Learned detectors form a
  separate track.
* Every choice is tuned on development scenes and frozen before evaluation scenes are opened.
  Uncertainty is estimated by resampling scenes, not images.

There is no leaderboard. A jury judges the deliverables, so the quality of the evidence and the
honesty of the protocol matter as much as the scores.

### Data

| Dataset | Content | Role |
|---|---|---|
| ParticleLocSeg ladder (Zenodo 10887716) | 6000 simulated images: 500 base scenes, 12 noise levels each | development and main evaluation |
| ParticleLocSeg experimental set | 10 experimental images with reference columns | transfer test |
| Wei et al. benchmark (MDF) | 94 experimental images in 64 label groups, 25 material and orientation combinations | transfer test |

All downloads are verified by checksum (MD5 for Zenodo, SHA-256 for the Wei file).

## 2. Protocol: how leakage is prevented

The starter assigns each scene to `validation` or `test` with a hash of its group identifier. We
keep the starter's test scenes untouched as our evaluation set and split the starter's
validation scenes again, by scene, with a second hash:

| Subsplit | Scenes (run 1) | Scenes (final run) | Used for |
|---|---|---|---|
| dev-train | 44 | 30 | training the networks only |
| dev-calib | 52 | 66 | tuning, choosing the main method, fitting confidence models, certifying the acceptance threshold |
| eval | 404 (4848 images) | 404 (4848 images) | final evaluation only |

All noise levels of one scene always stay in the same subsplit, so no scene is seen during
development and again during evaluation. The experimental and Wei images are never used for
training or tuning. The change of split between the two runs is explained in section 7.

At the end of development the pipeline writes `results/freeze.json`. It contains the static
configuration, the tuned thresholds, the chosen main method, the SHA-256 of every model file, a
fingerprint of all of these, and the time. Every evaluation stage first checks the freeze and
stops if anything changed. Development and evaluation tables are cached in separate files, so an
evaluation table can never be used for a development decision.

## 3. Part one: does enhancement help the measurement?

### Fair comparison

Nine enhancers are compared: raw (no enhancement), Gaussian filter, median filter, total
variation, wavelet shrinkage, non-local means, BM3D, a Noise2Void U-Net (self-supervised) and a
supervised U-Net trained against the clean images of dev-train scenes. The **same unchanged
detector** (the starter's detector, called v1) runs after each of them. Because the detector
re-normalises its input, a difference in score comes from the enhancer and not from a change in
detector settings.

A fixed threshold can favour one enhancer by chance, because enhancement changes the contrast of
the peaks. We therefore add a **threshold-free comparison**: for every enhancer, the full
precision-recall curve of the detector's candidates and its average precision. An enhancer that
only shifts the operating point does not gain average precision.

We also add a **spacing-adaptive detector (v2)** that scales its windows with the estimated
lattice spacing. Its thresholds are tuned on dev-calib raw images only, so that no enhancer
receives a detector tuned in its favour.

### Where the errors come from

For every reference column of an evaluation scene we record what happened on the raw image and on
the enhanced image, and assign one label:

| Label | Meaning |
|---|---|
| detector limit | missed on the cleanest image of the scene: the detector, not the noise, is at fault |
| lost to noise | found on the cleanest image, missed on both noisy raw and enhanced images |
| rescued | missed on raw, found after enhancement |
| destroyed | found on raw, missed after enhancement |
| improved or shifted | found in both, position error better or worse by more than a margin |
| invented | false positive created by the enhancer |

### Bias, spread and the physical limit

For 12 evaluation scenes at three noise levels, the raw image is re-noised 20 times at the
measured noise level. Each column is measured repeatedly with and without enhancement, which
separates systematic error (bias) from random error (spread). The spread is compared with the
Cramer-Rao bound computed from a fitted Gaussian column model and the image noise. The bound
holds for unbiased estimators that use only the image; an estimator with a learned prior can go
slightly below it at the price of some bias.

### Learned detector track

As required, learned detectors are kept separate: an ensemble of three heatmap U-Nets trained on
dev-train scenes, and the published ParticleLocSeg localisation network used unchanged as a
declared external model (weights verified by MD5).

## 4. Part two: when can the output be trusted?

### Image confidence

`image_confidence` is a calibrated estimate of the probability that the image meets the official
criterion, F1 >= 0.8. The features need no reference coordinates: agreement between the
detections on the raw and on the enhanced image, stability under a flip and under a small
re-noising, consensus between several enhancers, ratio between the detected count and the count
expected from the lattice spacing, regularity of nearest-neighbour distances, crowding,
signal-to-noise ratio and estimated noise.

When dev-calib has at least 20 failures and 20 successes, the model is a logistic regression
followed by isotonic calibration fitted on out-of-fold scores, with folds grouped by scene.
Otherwise, a ridge regression of logit(F1) is turned into a probability with its out-of-fold
residuals. Both refer to the official criterion F1 >= 0.8.

### One-sided domain guard

An image whose noise is above the 99th percentile of development, or whose spacing or contrast is
below the 1st percentile, gets its confidence capped at 0.5 and is flagged. An image that is
easier than development is reported but not penalised.

### Certified acceptance threshold

We certify a threshold with **Learn-then-Test** on scene-level losses, using a betting p-value
(Waudby-Smith and Ramdas). The statement is: with probability at least 95 percent, the failure
rate among accepted images is at most the target. Section 7 explains how this rule was changed
after the first run.

### Column confidence

For each detected column we give the probability that it is a true column (gradient-boosted
trees with isotonic calibration) and a 90 percent bound on its position error (quantile
regression with split-conformal correction). We also list missing-column candidates.

### How trust is evaluated

Besides the official reliable yield, we report AURC and excess AURC, AUGRC (Traub et al.,
NeurIPS 2024), the AUROC of failure detection, reliability diagrams and the Brier score. Every
headline number carries a 95 percent interval from a scene bootstrap.

## 5. Transfer

After the freeze, the whole system is applied unchanged to the experimental set and to Wei, with
a tolerance sweep, an estimate of the annotation floor and, for Wei, results per material, errors
in nanometres image by image and the 0.5 angstrom criterion of the original benchmark.

## 6. Results of the first complete run

Run on Kaggle (Tesla T4), 6000 ladder images and the 10 experimental images. The Wei part of this
run stopped on a GPU memory error (section 7). All intervals are 95 percent scene-bootstrap
intervals; F1 is pooled over all columns of the 4848 evaluation images (404 scenes).

### 6.1 Reproduction of the starter

Using the starter's own code, every published number is recovered to the fourth decimal:

| Set | Raw F1 / error (px) | Gaussian F1 / error (px) |
|---|---|---|
| Ladder-30 test (252 images) | 0.8429 / 0.7285 | 0.9692 / 0.4541 |
| Ladder-30 validation (108 images) | 0.8075 / 0.7532 | 0.9797 / 0.4727 |
| Experimental (10 images) | 0.9436 / 0.4103 | 0.9274 / 0.2609 |

### 6.2 Same fixed detector before and after enhancement (ladder, evaluation scenes)

| Enhancer | F1 [95 % interval] | Mean error (px) | Failure rate (F1 < 0.8) | Average precision (threshold-free) |
|---|---|---|---|---|
| raw | 0.829 [0.819, 0.838] | 0.738 | 27.4 % | 0.853 |
| supervised U-Net | **0.976** [0.971, 0.979] | **0.321** | 1.6 % | **0.923** |
| Noise2Void U-Net | 0.971 [0.966, 0.975] | 0.344 | 1.9 % | 0.918 |
| Gaussian | 0.959 [0.955, 0.963] | 0.467 | 2.7 % | 0.904 |
| BM3D | 0.942 [0.938, 0.946] | 0.664 | 5.2 % | 0.885 |
| median | 0.927 [0.922, 0.931] | 0.601 | 11.8 % | 0.899 |
| total variation | 0.918 [0.913, 0.923] | 0.676 | 9.3 % | 0.871 |
| non-local means | 0.916 [0.912, 0.920] | 0.714 | 12.6 % | 0.864 |
| wavelet | 0.906 [0.901, 0.912] | 0.694 | 11.9 % | 0.846 |

**Interpretation.** On simulated images every enhancer raises F1 for the fixed detector, and the
intervals do not overlap with raw. The threshold-free average precision ranks the methods the
same way, so the gains are not an artefact of the detector's fixed threshold. Learned denoisers
are clearly best, both in F1 and in position error (0.32 px against 0.74 px).

### 6.3 Where the gain comes from (error attribution, detector v1)

Percent of reference columns:

| Enhancer | rescued | destroyed | improved position | invented | false positives removed |
|---|---|---|---|---|---|
| supervised U-Net | 5.3 | 2.2 | 35.6 | 0.2 | 27.8 |
| Noise2Void U-Net | 5.1 | 2.7 | 34.8 | 0.2 | 27.5 |
| Gaussian | 4.3 | 3.0 | 24.0 | 0.2 | 26.7 |
| BM3D | 2.2 | 2.3 | 4.5 | 0.2 | 25.5 |
| non-local means | 1.1 | 2.8 | 1.5 | 0.4 | 22.8 |
| total variation | 2.1 | 3.9 | 4.5 | 0.4 | 22.5 |
| median | 4.8 | 4.2 | 19.0 | 4.9 | 26.5 |
| wavelet | 2.3 | 6.9 | 5.8 | 2.3 | 26.4 |

The detector produces false positives on 30.7 percent of reference-column equivalents on raw
images. **For the classical denoisers (BM3D, non-local means, total variation, wavelet), the F1
gain comes almost entirely from removing these false positives: they destroy as many true
columns as they rescue, or more.** Only the learned denoisers and the Gaussian filter rescue more
columns than they destroy and improve positions substantially. The median filter and the wavelet
filter invent columns (4.9 and 2.3 percent). This is the main nuance behind "enhancement
helps": what it helps is the detector's precision, and only some enhancers help the measurement.

### 6.4 Precision of positions against the Cramer-Rao bound

Median over columns detected in at least half of 20 re-noisings (12 scenes):

| Noise level | Method | Bias (px) | Spread (px) | Cramer-Rao bound (px) | Spread / bound |
|---|---|---|---|---|---|
| 3 | raw | 0.120 | 0.497 | 0.146 | 3.40 |
| 3 | Gaussian | 0.081 | 0.232 | 0.145 | 1.60 |
| 3 | supervised U-Net | 0.102 | 0.141 | 0.145 | 0.97 |
| 6 | raw | 0.165 | 0.742 | 0.250 | 2.98 |
| 6 | supervised U-Net | 0.104 | 0.245 | 0.244 | 1.01 |
| 9 | raw | 0.207 | 0.970 | 0.404 | 2.40 |
| 9 | BM3D | 0.194 | 0.919 | 0.401 | 2.29 |
| 9 | supervised U-Net | 0.126 | 0.384 | 0.393 | 0.98 |

**Interpretation.** On raw images, the starter's detector has a spread about three times the
physical limit. The supervised U-Net brings it to the limit (ratio about 1.0); BM3D barely moves
it. So the gain of the best enhancer is mostly that it compensates a sub-optimal position
estimator: it does not add information to the image. A ratio slightly below 1 is possible
because the U-Net is a biased estimator with a learned prior, and the bias (about 0.1 px) is
reported next to it.

### 6.5 Measure on raw with a learned detector

| Track | F1 [95 % interval] | Mean error (px) |
|---|---|---|
| ParticleLocSeg network on raw | **0.993** [0.991, 0.994] | **0.279** |
| heatmap U-Net ensemble on raw | 0.992 [0.990, 0.994] | 0.368 |
| best fixed-detector track (supervised U-Net + v1) | 0.976 [0.971, 0.979] | 0.321 |

For both learned detectors, **raw input is the best input**: every enhancer placed before them
lowers F1 slightly. Enhancing the image is useful for a weak fixed detector, not for a strong
learned one. The ParticleLocSeg network was published by the authors of the dataset, so this
result belongs to the separate learned track.

### 6.6 Knowing when it fails (ladder, evaluation scenes)

| Track | Failure rate | AUROC, our confidence | AUROC, starter prominence | AUGRC, ours (oracle) | AUGRC, starter |
|---|---|---|---|---|---|
| raw + v1 | 27.4 % | **0.993** | 0.611 | 0.0389 (0.0375) | 0.1148 |
| Gaussian + v1 | 2.7 % | 0.931 | 0.305 | 0.0022 (0.0004) | 0.0185 |
| supervised U-Net + v1 (main track) | 1.6 % | 0.925 | 0.406 | 0.0013 (0.0001) | 0.0093 |
| ParticleLocSeg on raw | 0.6 % | 0.998 | 0.992 | 0.00003 (0.00002) | 0.00006 |

The starter's prominence score ranks failures barely better than chance or worse (AUROC 0.17 to
0.61 for the fixed detector); our confidence reaches 0.93 to 0.99. On raw images, where failures
are frequent, its AUGRC is within 4 percent of the oracle.

**Calibration.** On the 4848 evaluation images, the probability P(F1 >= 0.8) has an expected
calibration error of 0.007 for detector v1 (43 632 image and method pairs, 4085 failures), 0.002
for the heatmap ensemble and 0.001 for ParticleLocSeg. The column-level 90 percent error bound
covers 90.7 percent of true columns (target 90 percent), and the column probability has an
expected calibration error of 0.003.

**Official selective points, main track (supervised U-Net + v1):**

| Coverage | Accepted failure rate | Reliable yield |
|---|---|---|
| 25 % | 0.0 % | 0.250 |
| 50 % | 0.0 % | 0.500 |
| 75 % | 0.11 % | 0.749 |
| 100 % | 1.57 % | 0.984 |

For comparison, raw + v1 gives a reliable yield of 0.716 at 75 percent coverage and 0.726 at full
coverage.

**Domain guard.** On evaluation scenes, which come from the same simulator, the raw model
probability is slightly better than the guarded confidence (AUROC 0.925 against 0.917 on the main
track): the guard only acts as a safety margin here. Its role is the transfer to images unlike
the development data.

**Acceptance rule.** In this run no threshold was certified, although the observed failure rate
of accepted images on dev-calib was about 0.8 percent. Section 7 explains why and what changed.

### 6.7 Transfer to the experimental images (10 images, frozen system)

| Track | F1 [95 % interval] | Mean error (px) | F1 at 0.5 px tolerance |
|---|---|---|---|
| raw + v1 | 0.944 [0.932, 0.954] | 0.410 | 0.647 |
| supervised U-Net + v1 (main track) | **0.955** [0.942, 0.966] | **0.247** | 0.880 |
| Gaussian + v1 | 0.939 [0.927, 0.948] | 0.263 | 0.833 |
| BM3D + v1 | 0.943 [0.931, 0.953] | 0.400 | |
| ParticleLocSeg on raw | 0.963 [0.951, 0.973] | 0.170 | 0.916 |
| heatmap ensemble on raw | 0.967 [0.952, 0.978] | 0.292 | 0.887 |

**Interpretation.** Classical denoisers bring no F1 gain on real images (Gaussian, BM3D, NLM all
at or below raw). The supervised U-Net, trained only on simulated scenes, transfers: F1 0.955
against 0.944 and a position error of 0.25 px against 0.41 px. The gain is clearest at a strict
tolerance (0.88 against 0.65 at 0.5 px). The median distance between a reference column and a
Gaussian fitted at that reference is 0.147 px: errors below about 0.15 px cannot be resolved by
these references. The spacing-adaptive detector v2, tuned on simulated raw images, does not
transfer (F1 about 0.80). With ten images from few acquisitions, these intervals describe this
set only.

## 7. What the first run taught us, and what changed

1. **The acceptance rule could not certify anything.** A distribution-free guarantee at the scene
   level needs at least about log(1/delta)/alpha scenes even when no scene fails: about 60
   scenes for a 5 percent target at 95 percent confidence, and more in practice. With 52 scenes
   and a Bonferroni correction over 15 thresholds this was out of reach, and the threshold 1.0
   (where the confidence saturates) accepted too few images to carry any evidence. Changes,
   decided from this arithmetic and not from evaluation results:
   * fixed-sequence testing from the strictest to the loosest threshold, which is valid because
     the thresholds are ordered, without the Bonferroni division; the degenerate threshold 1.0
     is removed;
   * two pre-registered targets, 5 percent then 10 percent, with the error budget split between
     them; the frozen rule is the smallest target that can be certified;
   * 70 percent of development scenes for calibration (66 scenes) and 30 percent for training
     the networks (30 scenes).

   In a simulation that draws 52 to 67 scenes from the first run's evaluation data, the new rule
   certifies the 10 percent target in 39 to 40 draws out of 40 and never exceeds it on the
   remaining scenes, while keeping 95 to 98 percent of the images. The 5 percent target remains
   out of reach with this number of scenes, which is itself a result: certifying a low failure
   rate requires more calibration scenes than the challenge's validation split provides.
2. **The Wei transfer ran out of GPU memory.** Batches held 32 images whatever their size; Wei
   images are up to about ten times larger than ladder images. Batches now hold a fixed number
   of pixels.
3. **Long runs are now resumable.** A failing secondary analysis is recorded in
   `results/errors.json` instead of stopping the run, and the notebook archives its state so
   that a later run can resume without recomputing BM3D.

The final run (Kaggle, all fixes) recomputes everything with the new split. Its results will
replace those of section 6, and add Wei.

## 8. Limits

* Scores measure agreement with reference coordinates, which carry their own annotation error;
  they are not physical atomic positions.
* The ladder is procedural and not calibrated in electron dose.
* Ten experimental images do not establish robustness, and Wei images share labels within
  groups, so 94 images are not 94 independent acquisitions.
* The certified threshold is valid for scenes like dev-calib scenes, not for new microscopes or
  materials.
* BM3D is licensed for non-commercial use; this work is research only.

## 9. How to reproduce

Open the notebook with the Kaggle badge in the README, enable Internet and a GPU, and run all
cells (about 6 hours on a Tesla T4, mostly BM3D on 4 CPU cores). Locally:
`pip install -e "starter[synthetic,wei]" -e ".[dev]"`, then `python -m trust118.run_all --stage all`.
The option `--max-scenes 3` gives a quick run in separate folders.
