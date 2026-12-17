# Our solution to challenge 1.18: "Can we trust the atoms?"

This document explains the problem, the design of our solution, the reasons behind each choice,
and the results obtained so far. It separates what has been measured on official data from what
has only been verified as working code. The full run on the official data is executed from the
notebook `notebooks/notebook_defi118_complet.ipynb` on a Kaggle GPU; this document will be
completed with its numbers.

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

| Subsplit | Scenes | Images | Used for |
|---|---|---|---|
| dev-train | 44 | 528 | training the networks only |
| dev-calib | 52 | 624 | tuning, choosing the main method, fitting confidence models, certifying the acceptance threshold |
| eval | 404 | 4848 | final evaluation only |

All noise levels of one scene always stay in the same subsplit, so no scene is seen during
development and again during evaluation. The experimental and Wei images are never used for
training or tuning.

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

We also add a **spacing-adaptive detector (v2)**. The starter's detector uses fixed window sizes
and merges close columns; v2 scales its windows with the estimated lattice spacing. Its two
thresholds are tuned on dev-calib raw images only, all noise levels pooled, so that no enhancer
receives a detector tuned in its favour. A unit test shows that v2 resolves two columns 4.5
pixels apart where v1 merges them.

### Where the errors come from

For every reference column of an evaluation scene we record what happened on the raw image and on
the enhanced image, and assign one label:

| Label | Meaning |
|---|---|
| detector limit | missed on the cleanest image of the scene: the detector, not the noise, is at fault |
| lost to noise | found on the cleanest image, missed on both noisy raw and enhanced images |
| rescued | missed on raw, found after enhancement |
| destroyed | found on raw, missed after enhancement |
| found both, shifted or improved | found in both, with the position error compared |
| invented | false positive created by the enhancer |

This turns a single F1 difference into an explanation: an enhancer can rescue faint columns and
destroy weak ones at the same time, and the average hides both effects.

### Bias, spread and the physical limit

For a subset of evaluation scenes, the raw image is re-noised many times at the measured noise
level. Each column is then measured repeatedly with and without enhancement, which separates
systematic error (bias) from random error (spread). We compare the spread with the Cramer-Rao
bound computed from a fitted Gaussian column model and the image noise. An enhancer cannot add
information that is not in the raw data: if the raw measurement is already close to the bound,
enhancement can only trade spread for bias. The figure is presented as a lower reference, not as
a proof that a method is optimal.

### "Enhance for the eye, measure on raw"

A natural rule is to use the enhanced image to decide *where* columns are, then refine *their
positions* on the raw image. The pipeline evaluates this rule directly and reports whether it
improves the position error compared with measuring on the enhanced image.

### Learned detector track

As required, learned detectors are kept separate: an ensemble of three heatmap U-Nets trained on
dev-train scenes, and the published ParticleLocSeg localisation network used unchanged as a
declared external model (weights verified by MD5). They answer a different question: whether
learning the detector is better than enhancing the image for a fixed detector.

## 4. Part two: when can the output be trusted?

### Image confidence

`image_confidence` is a calibrated estimate of the probability that the image meets the official
criterion, F1 >= 0.8. The features need no reference coordinates:

* agreement between the detections on the raw and on the enhanced image;
* stability of the detections under a flip and under a small re-noising;
* consensus between several enhancers;
* ratio between the detected count and the count expected from the lattice spacing;
* regularity of nearest-neighbour distances and crowding;
* signal-to-noise ratio and estimated noise.

Two modes are used, chosen automatically on dev-calib:

* **classifier** (when dev-calib has at least 20 failures and 20 successes): logistic regression
  followed by isotonic calibration fitted on out-of-fold scores, with folds grouped by scene;
* **F1 regression** (when failures are too rare to train a classifier): a ridge regression of
  logit(F1), turned into a probability with the distribution of its out-of-fold residuals. It
  still refers to the official criterion F1 >= 0.8.

This corrects a defect of our earlier version, where the model was trained on F1 >= 0.95 but
presented as P(F1 >= 0.8), which made the calibration plot wrong.

### One-sided domain guard

An image whose noise is above the 99th percentile of development, or whose spacing or contrast is
below the 1st percentile, gets its confidence capped at 0.5 and is flagged. An image that is
*easier* than development (cleaner, larger spacing) is reported but not penalised. Our earlier
guard was symmetric and lowered the confidence of clean images, which made no sense.

### Certified acceptance threshold

A confidence value alone does not tell the user which images to accept. We certify a threshold
with **Learn-then-Test**: for each candidate threshold on a fixed grid (0.50 to 0.99), we test
the hypothesis "the failure rate among accepted images is above 5 percent" with a betting
p-value (Waudby-Smith and Ramdas) computed on **scene-level** losses, and correct for the grid
with Bonferroni. The lowest certified threshold is kept. The guarantee holds with probability 95
percent for scenes exchangeable with dev-calib scenes; it is not claimed for experimental images.

The first implementation used a Hoeffding-Bentkus p-value. Our test on simulated data showed it
was valid but never certified anything at realistic sample sizes (0 certified out of 40 runs).
The variance-adaptive betting p-value fixed this while keeping the error rate below the target.

### Column confidence

For each detected column we give the probability that it is a true column (gradient-boosted
trees with isotonic calibration) and a 90 percent bound on its position error (quantile
regression with split-conformal correction). We also list **missing-column candidates**: lattice
sites where a column is expected but none was detected.

### How trust is evaluated

Besides the official reliable yield at 25, 50, 75 and 100 percent coverage, we report the
risk-coverage curve, AURC and excess AURC, AUGRC (Traub et al., NeurIPS 2024, which avoids known
flaws of AURC), the AUROC of failure detection, reliability diagrams with counts per bin, and the
Brier score. Every headline number carries a confidence interval from a scene bootstrap
(resampling by label group for Wei).

## 5. Transfer

After the freeze, the whole system is applied unchanged to the experimental set and to Wei. For
Wei we add a tolerance sweep, an estimate of the annotation floor, results per material and
orientation, errors in nanometres image by image, and the 0.5 angstrom criterion of the original
benchmark. The Wei records excluded by the official importer are left out, and label groups stay
together during resampling.

## 6. Results obtained so far

### Measured on official data

**Reproduction of the starter on the experimental set.** Using the starter's own code, we recover
the published numbers exactly:

| Detector | F1 (published) | F1 (ours) | Mean error, px (published) | Mean error, px (ours) |
|---|---|---|---|---|
| raw, default detector | 0.9436 | 0.9436 | 0.4103 | 0.4103 |
| Gaussian sigma 1 | 0.9274 | 0.9274 | 0.2609 | 0.2609 |

**Fixed detector before and after enhancement, experimental set (10 images, pooled F1):**

| Enhancer | v1 (starter detector, unchanged) | ParticleLocSeg network |
|---|---|---|
| raw | 0.9436 | 0.9629 |
| Gaussian | 0.9387 | 0.9642 |
| BM3D | 0.9427 | 0.9615 |
| non-local means | 0.9421 | 0.9621 |

What these numbers say, and what they do not:

* With the fixed detector, **no enhancer improves F1** on these experimental images; raw is the
  best by a small margin. This is consistent with the challenge's hypothesis that enhancement
  improves appearance more than measurement, but ten images from one source are far from enough
  to conclude.
* Our Gaussian result (0.9387) differs from the starter's (0.9274) because the starter smooths
  inside its detector, while we smooth first and let the unchanged detector re-normalise. This is
  documented in the README; the reproduction above uses the starter's own path.
* The ParticleLocSeg network scores higher, but it was published by the same authors as these
  images, so it may have seen similar data. This result belongs to the separate learned track and
  is not evidence that learned detectors generalise.
* No confidence interval is given here: with ten images from very few acquisitions, an interval
  would not be meaningful.

**Data integrity.** The ladder (1 052 906 581 bytes), the Wei file and the ParticleLocSeg weights
all match their published checksums. The ladder was prepared with the starter's importer: 6000
images, 500 scenes, split as in section 2. Wei: 94 images, 64 label groups.

### Verified as working code, not yet results

* All 12 unit tests pass: risk-coverage values and tie-breaking, risk control of Learn-then-Test
  on simulated data, calibration of both confidence modes, the one-sided domain guard, a round
  trip of the official CSV contract through the official evaluator, error attribution labels,
  the freeze check, and the spacing-adaptive detector.
* The stages `prepare`, `reproduce`, `train`, `develop` and the detection part of `evaluate` ran
  end to end on a small **synthetic stand-in ladder** generated only to test the code. On it,
  the main method was chosen on dev-calib, every confidence model was fitted, and the freeze was
  written and checked. These numbers describe a test fixture and are deliberately **not
  reported as results**. As expected with only 7 dev-calib scenes, Learn-then-Test certified no
  threshold: the method refuses to certify when evidence is insufficient, which is the intended
  behaviour.
* The remaining stages (end of `evaluate`, `transfer`, `report`) have not yet run to completion
  locally. They run in the Kaggle execution, which resumes from its cache after any fix.

### Pending: the full run

The headline answers (gain or loss of each enhancer on the 4848 evaluation images with
intervals, error attribution, bias and spread against the Cramer-Rao bound, reliable yield and
AUGRC of the confidence, the certified threshold, and transfer to Wei) come from the full Kaggle
run. Section 6 will be updated with those numbers, and every sentence of interpretation in the
notebook is generated from them rather than written in advance.

## 7. Limits

* Scores measure agreement with reference coordinates, which carry their own annotation error;
  they are not physical atomic positions.
* The ladder is procedural and not calibrated in electron dose.
* Ten experimental images do not establish robustness, and Wei images share labels within
  groups, so 94 images are not 94 independent acquisitions.
* The certified threshold is valid for scenes like dev-calib scenes, not for new microscopes or
  materials.
* BM3D is licensed for non-commercial use; this work is research only.

## 8. How to reproduce

Open the notebook with the Kaggle badge in the README, enable Internet and a GPU, and run all
cells. Locally: `pip install -e "starter[synthetic,wei]" -e ".[dev]"`, then
`python -m trust118.run_all --stage all`. The option `--max-scenes 3` gives a quick run in
separate folders.
