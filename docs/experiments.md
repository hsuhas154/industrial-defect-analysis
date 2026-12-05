# Experiments and results

This document records what was run, how, and what the results mean. Every
number here is produced by the scripts in `scripts/`: `bash scripts/run_all.sh`
regenerates the NEU results (Phases 1 to 3), and the README lists the Phase 4
commands in order. The NEU metrics live in `experiments/results/` and the run
log in `experiments/logs/runs.csv`. The notebooks (`notebooks/01` to `08`)
show the same results with their code.
Sections 1 to 12 cover the classical branch and the first CNN (Phase 2);
sections 13 to 20 the CNN architecture study and transfer learning (Phase 3);
sections 21 to 28 U-Net segmentation on KolektorSDD (Phase 4-2); sections 29
to 35 defect detection on DAGM 2007 (Phase 4-3); sections 36 to 41 what makes
that detection generalize: starting weights and input size (Phase 4-4);
section 42 the models behind the app and section 43 why the app aligns the
width of KolektorSDD uploads (Phase 4-5); section 44 the HTTP API and
continuous integration (Phase 4-6); section 45 the Docker image (Phase 4-7);
section 46 the final audit of the repository (Phase 4-8). The Phase 4 runs
keep their records in `experiments/logs/`.

## 1. Setup

| Item | Value |
|---|---|
| Dataset | NEU-CLS, 1,800 grayscale 200x200 images, 6 classes x 300 |
| Split | group-aware stratified 70 / 15 / 15: 1,260 / 271 / 269 images; split seed 42 |
| Input | resized to 128x128, CLAHE (clip 2.0, 8x8 tiles), scaled to [0, 1], no denoising |
| Model selection | grouped 5-fold cross-validation on the training split (classical); validation split (CNN); the test split is evaluated once per final model |
| Hardware | AMD Ryzen 9 8940HX, NVIDIA RTX 5070 Laptop GPU, WSL 2 |
| Software | Python 3.12, PyTorch 2.12 (CUDA 12.8), scikit-learn 1.8, XGBoost 3.2 (CUDA), scikit-image 0.26, OpenCV 4.13, NumPy 2.4 |
| Config | `configs/neu_baseline.yaml` (its hash and the library versions are stored in every metrics file) |

The split is not exactly 270 / 270 because whole near-duplicate groups are
placed, not single images (section 2). Class balance stays within 3 images of
the target in every split.

## 2. Dataset audit and leakage control

### Integrity

Every image is checked against a SHA-256 manifest
(`data/neu_cls_manifest.sha256`) before any run; a missing, modified or
unexpected file stops the pipeline. All 1,800 files are readable, 200x200,
single-channel `uint8`, and the classes are perfectly balanced.

### Near-duplicates

NEU-CLS is far more redundant than it looks. Many images are overlapping crops
of the same steel strip, often flipped or rotated, and some are re-processed
copies of each other. A random split puts relatives on both sides, so the test
score partly measures memorization (section 9).

`idefect.data.duplicates` groups related images with two kinds of evidence:

* **pixel identity:** a large region (at least 1,024 overlapping pixels, 99
  percent of them within 2 grey levels) appears in both images under one of the
  8 flips and rotations at some shift; this catches overlapping crops of any
  size;
* **background grain:** for re-processed copies whose grey values changed, the
  fine background texture (a band-pass filtered image with defects masked out)
  is compared tile by tile; random steel grain never repeats, so a high median
  tile correlation means the same physical surface.

Candidate pairs come from GPU normalized cross-correlation. A pair is only
grouped on positive evidence; a pair with too little background texture to
decide is kept apart and listed. Eleven borderline pairs were inspected by eye
and recorded in `configs/duplicate_review.yaml` (8 same, 3 different).

| Result | Value |
|---|---|
| Candidate pairs verified | 21,936 |
| Pairs grouped | 3,484 by evidence (3,238 pixel-identical, 245 grain, 1 identical file) + 8 by review |
| Pairs judged distinct | 8,419 by evidence + 3 by review |
| Pairs undecidable, kept apart | 4,596 |
| Highest grain score among distinct pairs | 0.385 (grouping needs 0.50; 0.40 to 0.50 goes to review) |
| Groups | 248, covering 1,583 of 1,800 images (largest 105) |
| Cross-class groups | 2 (inclusion + scratches, 4 and 5 images) |

Groups are merged transitively (union-find), and the split places each group,
whole, into one split. Two groups mix inclusion and scratch images: the same
surface patch carries both labels. They stay together, which is the only way to
keep a test image's surface out of training.

| Pixel-identical overlap | Weakest grain match still grouped |
|---|---|
| ![Pixel-identical pairs](figures/same_pixel_identical.png) | ![Weakest grain matches](figures/same_grain_weakest.png) |

![Closest pairs judged distinct](figures/distinct_closest.png)

![Near-duplicate group sizes](figures/group_sizes.png)

The audit confirms that no group spans two splits, and the classical
cross-validation folds respect the same groups (stratified group k-fold), so
tuning is leakage-free as well.

### Exploratory analysis

The classes differ mainly in local texture and structure, not global
brightness: mean intensity varies widely within each class (a standard
deviation of 49 grey levels for pitted surface), and most images darken
towards the right edge because of uneven illumination, which argues for local
contrast normalization (CLAHE).

![Samples by class](figures/samples_by_class.png)

![Preprocessing comparison](figures/preprocessing_comparison.png)

## 3. Features

| Descriptor | Settings | Dimension |
|---|---|---|
| HOG | 9 orientation bins, 16x16 cells, 2x2 blocks, L2-Hys | 1,764 |
| LBP | rotation-invariant uniform codes at (8, 1), (16, 2), (24, 3), normalized histograms | 54 |
| GLCM | 32 grey levels, distances 1, 2, 4, 8, angles 0, 45, 90, 135 degrees; contrast, dissimilarity, homogeneity, energy, ASM, correlation; mean and range over angles | 48 |

All extractors are stateless, so computing them for every image cannot leak
information between splits; standardization is fitted inside each
cross-validation fold.

![LBP codes and class histograms](figures/lbp_codes_and_histograms.png)

![GLCM property distributions](figures/glcm_distributions.png)

In the t-SNE maps, LBP and GLCM form compact clusters for crazing, patches and
rolled-in scale, while inclusion and scratches overlap: both are elongated
streaks on a smooth background. That overlap is where the classifiers make
most of their mistakes (section 6). HOG mixes crazing, patches and pitted
surface.

![PCA and t-SNE projections](figures/feature_projections.png)

## 4. Classical grid: 5 feature sets x 6 classifiers

Each cell is the mean macro-F1 of grouped 5-fold cross-validation on the
training split, after a grid search over that classifier's hyperparameters
(990 configurations in total, about 22 minutes with all CPU cores and
XGBoost on the GPU). Bold marks the feature set each classifier keeps for its
final model.

| Feature set (dim) | Decision Tree | Logistic Regression | k-NN | SVM | Random Forest | XGBoost |
|---|---|---|---|---|---|---|
| HOG (1,764) | 0.548 | 0.743 | 0.725 | 0.827 | 0.762 | 0.767 |
| LBP (54) | 0.820 | 0.945 | 0.852 | 0.930 | 0.889 | 0.912 |
| GLCM (48) | 0.855 | 0.947 | 0.893 | 0.953 | 0.902 | 0.910 |
| LBP + GLCM (102) | **0.887** | **0.959** | **0.902** | **0.969** | 0.920 | 0.928 |
| HOG + LBP + GLCM (1,866) | 0.867 | 0.892 | 0.863 | 0.907 | **0.923** | **0.928** |

![Cross-validation macro-F1 grid](figures/grid_cv_macro_f1.png)

* **Texture beats gradients.** LBP and GLCM alone, with 54 and 48 numbers per
  image, reach about 0.95; HOG tops out at 0.83 with 1,764.
* **LBP and GLCM are complementary.** LBP captures local micro-patterns, GLCM
  grey-level co-occurrence and directionality; together they are best for
  every classifier that is not a tree ensemble.
* **Adding HOG hurts distance- and margin-based models** (SVM 0.969 to 0.907,
  logistic regression 0.959 to 0.892, k-NN 0.902 to 0.863): after
  standardization, 1,764 noisy gradient dimensions dominate distances and
  linear weights. Tree ensembles pick features per split and are unaffected.
* **Selection is honest, not optimal.** Random Forest and XGBoost keep the
  HOG-containing set by a CV margin of 0.003 and 0.0006, far inside the fold
  standard deviation (about 0.03 to 0.04). Their LBP + GLCM variants happen to
  score higher on test (0.963 and 0.966 against 0.907 and 0.945), but choosing
  by test score would be test-set tuning, so the CV choice stands.

## 5. Final models (held-out test split, n = 269)

| Model | Accuracy | Macro F1 | ROC-AUC (OvR) | CV macro-F1 | Test errors | Fit time (s) | Latency (ms/img) |
|---|---|---|---|---|---|---|---|
| LBP + GLCM + Decision Tree | 0.9219 | 0.9216 | 0.9599 | 0.8867 +- 0.0461 | 21 | 0.05 | 9.1 |
| LBP + GLCM + Logistic Regression | 0.9888 | **0.9887** | 0.9997 | 0.9590 +- 0.0245 | 3 | 0.01 | 9.2 |
| LBP + GLCM + k-NN | 0.9405 | 0.9401 | 0.9643 | 0.9023 +- 0.0345 | 16 | 0.00 | 9.4 |
| LBP + GLCM + SVM (RBF) | 0.9851 | 0.9850 | 0.9994 | 0.9695 +- 0.0233 | 4 | 0.04 | 9.2 |
| HOG + LBP + GLCM + Random Forest | 0.9071 | 0.9075 | 0.9947 | 0.9228 +- 0.0386 | 25 | 27.7 | 22.8 |
| HOG + LBP + GLCM + XGBoost | 0.9442 | 0.9451 | 0.9977 | 0.9282 +- 0.0307 | 15 | 4.3 | 14.3 |
| Custom CNN (best-validation seed) | 0.9888 | **0.9888** | 0.9993 | n/a | 3 | 76.6 (GPU) | n/a |

The CNN over five seeds: test macro-F1 **0.9881 +- 0.0055** (range 0.9814 to
0.9963). Latency is single-image, sequential, on the CPU, and includes feature
extraction, which dominates it: every LBP + GLCM model needs about 9 ms
whatever the classifier. The like-for-like latency comparison with the CNNs
is in section 17 (Phase 3).

Per-class F1:

| Class | DT | LogReg | k-NN | SVM | RF | XGBoost | CNN |
|---|---|---|---|---|---|---|---|
| crazing | 0.989 | 1.000 | 1.000 | 1.000 | 0.989 | 1.000 | 1.000 |
| inclusion | 0.837 | 0.965 | 0.844 | 0.966 | 0.780 | 0.860 | 0.966 |
| patches | 0.956 | 0.978 | 0.989 | 0.989 | 0.977 | 0.989 | 1.000 |
| pitted_surface | 0.905 | 1.000 | 0.945 | 0.978 | 0.894 | 0.930 | 0.977 |
| rolled-in_scale | 0.989 | 1.000 | 0.989 | 1.000 | 1.000 | 1.000 | 1.000 |
| scratches | 0.854 | 0.989 | 0.874 | 0.978 | 0.805 | 0.892 | 0.989 |

![Model comparison](figures/model_comparison.png)

| LBP + GLCM + Logistic Regression | Custom CNN |
|---|---|
| ![Logistic regression confusion matrix](figures/lbp+glcm+logreg_confusion_matrix.png) | ![CNN confusion matrix](figures/custom_cnn_confusion_matrix.png) |

* **Features matter more than classifiers.** With LBP + GLCM, a plain
  logistic regression is the best classical model; switching classifier moves
  the score less than switching from HOG to texture features does (HOG + SVM
  scores 0.815 on this test split, sections 4 and 9).
* **The CNN and the best classical model tie.** Both make 3 errors out of 269;
  the difference is far inside the CNN's seed spread (one test image is 0.37
  percentage points).
* **High ROC-AUC with lower accuracy** (Random Forest 0.995 AUC, 0.907
  accuracy) means the ensembles rank the right class highly but their hard
  decisions are biased towards one class (section 6).

![Logistic regression ROC and precision-recall](figures/lbp+glcm+logreg_roc_pr.png)

## 6. Error analysis

Inclusion is the catch-all class: of the 87 test errors made by the seven
final models together, 73 have inclusion as the true or the predicted class.

| Model | Most frequent confusions (true as predicted, count) |
|---|---|
| Custom CNN | pitted surface as inclusion (2), scratches as inclusion (1) |
| Logistic Regression | inclusion as patches (2), scratches as inclusion (1) |
| SVM | scratches as inclusion (2), inclusion as pitted surface (1), pitted surface as patches (1) |
| Random Forest | scratches as inclusion (15), inclusion as pitted surface (4), pitted surface as inclusion (3) |
| XGBoost | scratches as inclusion (9), pitted surface as inclusion (5), patches as pitted surface (1) |

* **One image defeats every model.** `Sc_44.bmp` is misclassified as inclusion
  by all seven final models (the CNN with 0.98 confidence). It is a single
  broad, very faint vertical band with soft edges, not the sharp bright line
  of a typical scratch, and looks much like the elongated low-contrast streaks
  of the inclusion class. Beyond it, the CNN and the logistic regression fail
  on different images.
* **The CNN's other errors** are two low-contrast pitted surfaces whose pits
  are small and sparse, again predicted as inclusion.
* **Random Forest misses a third of the scratches** (15 of 46), predicting
  inclusion. The same classifier on LBP + GLCM alone scores 0.963 on test, so
  the HOG dimensions, which make up 95 percent of its 1,866-d input, appear to
  dilute the texture cues that separate a faint streak from a faint inclusion.

![CNN misclassified test images](figures/custom_cnn_misclassified.png)

![Random Forest misclassified test images](figures/hog+lbp+glcm+random_forest_misclassified.png)

## 7. Why trees overfit, and what ensembles use

On LBP + GLCM, a single tree's training macro-F1 is 0.998 at depth 8 and
exactly 1.0 from depth 15, while cross-validation macro-F1 peaks at 0.862
(depth 8) and settles near 0.85. That gap is the variance of a single tree;
bagging (Random Forest) and boosting (XGBoost) close part of it (0.920 and
0.928 CV on the same features), and a margin-based model on standardized
features closes more (SVM 0.969).

![Decision tree depth curve](figures/decision_tree_depth_curve.png)

![Random Forest feature importances](figures/importances_hog+lbp+glcm+random_forest.png)

![XGBoost feature importances](figures/importances_hog+lbp+glcm+xgboost.png)

## 8. Ablations (cross-validation on the training split; test not used)

SVM and logistic regression, re-tuned for every variant. Values are CV
macro-F1.

**Preprocessing** (128 px):

| Preprocessing | HOG SVM | LBP SVM | GLCM SVM | LBP + GLCM SVM | LBP + GLCM LogReg |
|---|---|---|---|---|---|
| resize only | 0.867 | 0.936 | **0.960** | 0.962 | 0.955 |
| CLAHE (default) | 0.827 | 0.930 | 0.953 | **0.969** | **0.959** |
| CLAHE + median 3 | 0.823 | 0.907 | 0.944 | 0.940 | 0.933 |
| CLAHE + Gaussian 3 | 0.829 | 0.915 | 0.939 | 0.943 | 0.939 |
| median 3 only | **0.876** | 0.921 | 0.945 | 0.962 | 0.954 |
| CLAHE + Sobel edges | 0.763 | 0.883 | 0.905 | 0.947 | 0.945 |
| CLAHE + top/black-hat | 0.804 | **0.954** | 0.943 | 0.963 | 0.945 |

The last two rows test edge and morphology operations as model input:
"Sobel edges" replaces the image by its Sobel gradient magnitude;
"top/black-hat" is morphological contrast enhancement (image + top-hat -
black-hat, 9x9 elliptical element), which sharpens small bright details such
as inclusions and small dark ones such as pits.

* **Denoising after CLAHE hurts LBP and LBP + GLCM** by 0.015 to 0.051:
  blurring erases the micro-texture LBP measures. GLCM changes by at most
  0.014.
* **CLAHE hurts HOG** (0.040 for SVM, 0.049 for logistic regression) by
  amplifying noise gradients; HOG prefers mild denoising instead.
* **For LBP + GLCM, CLAHE is best**, but within noise of no enhancement at all
  (0.007 and 0.004, against fold standard deviations of 0.02 to 0.04). It is
  kept as the default because it never hurts the chosen features. For LBP or
  GLCM alone, CLAHE changes the score by -0.010 to +0.013 (SVM and logistic
  regression), also within noise.
* **An edge map as input hurts every descriptor and classifier**, by 0.014 to
  0.064 against CLAHE alone: the gradient magnitude discards the intensity
  texture that LBP and GLCM measure, and HOG of an edge map describes
  second derivatives, which are mostly noise.
* **Morphological enhancement helps only LBP with an SVM** (+0.024, the best
  LBP score among the preprocessing variants, but within its fold standard
  deviation of 0.043) and costs 0.006 to 0.024 everywhere else, including
  the final LBP + GLCM features. For HOG it also makes the folds unstable
  (standard deviation 0.083 for the SVM).
* Edge detection and morphology are therefore useful here for *analysis*
  (they show why patches defeat gradient features, notebook 01), not as
  classifier input; neither replaces CLAHE as the default.
* Reproducibility: this ablation was re-run (8 instead of 32 worker
  processes) to add the last two rows. 39 of the 40 earlier rows came out
  identical to every digit; one (HOG + logistic regression after CLAHE +
  Gaussian) moved by 0.0003, a floating-point summation-order effect of the
  different thread layout, with identical validation score and
  hyperparameters.

**Resolution** (CLAHE):

| Size | HOG SVM | LBP LogReg | GLCM SVM | LBP + GLCM SVM | LBP + GLCM LogReg |
|---|---|---|---|---|---|
| 64 px | 0.765 | 0.875 | 0.915 | 0.928 | 0.931 |
| 128 px (default) | 0.827 | 0.945 | 0.953 | **0.969** | 0.959 |
| 200 px (native) | **0.855** | **0.955** | **0.969** | 0.960 | **0.960** |

64 px costs every descriptor 0.03 to 0.09. Single descriptors gain 0.01 to
0.03 at the native 200 px; the LBP + GLCM combination ties between 128 and
200 px, so 128 px stays the default (2.4 times fewer pixels).

**HOG parameters** (SVM, 128 px, CLAHE):

| Variant | Dimension | CV macro-F1 |
|---|---|---|
| cell 8 | 8,100 | 0.769 |
| cell 16 (default) | 1,764 | 0.827 |
| cell 32 | 324 | **0.840** |
| 6 / 12 / 18 orientation bins | 1,176 / 2,352 / 3,528 | 0.823 / 0.825 / 0.815 |
| block 1 (no block normalization) | 576 | 0.723 |
| block 3 | 2,916 | 0.822 |
| L1 / L2 norm instead of L2-Hys | 1,764 | 0.815 / 0.823 |

Block normalization is worth about 0.10; coarser cells help slightly; bins
and norm type barely matter. Even the best HOG variant stays far below the
texture descriptors, so HOG's weakness on NEU is the representation, not its
settings.

| | | |
|---|---|---|
| ![Preprocessing ablation](figures/ablation_preprocessing.png) | ![Resolution ablation](figures/ablation_resolution.png) | ![HOG ablation](figures/ablation_hog.png) |

## 9. Leakage study: random split versus group-aware split

The same models, trained and tested once on a plain stratified random split
(seed 42, ignoring near-duplicates) and once on the project's group-aware
split. The CNN is the mean of seeds 42 to 44.

| | Random split | Group-aware split |
|---|---|---|
| Test images with a near-duplicate in training | 231 of 270 (85.6 percent) | 0 of 269 |
| Validation images with a near-duplicate in training | 234 of 270 (86.7 percent) | 0 of 271 |

| Model | Random split | Group-aware split | Difference |
|---|---|---|---|
| HOG + SVM | 0.8730 | 0.8147 | +0.058 |
| LBP + GLCM + SVM | 0.9926 | 0.9850 | +0.008 |
| LBP + GLCM + Logistic Regression | 0.9815 | 0.9887 | -0.007 |
| Custom CNN (3 seeds) | 0.9988 +- 0.0021 | 0.9913 +- 0.0043 | +0.008 |

* **HOG is inflated most.** HOG encodes where edges are, so a training crop
  that shares pixels with a test crop is nearly a memorized answer. Global
  texture histograms are affected least.
* **The CNN scores a perfect 1.000 on the random split for two of three
  seeds**, the classic leakage signature.
* The two splits have different test sets, so each difference also contains
  about 0.01 of sampling noise; only the HOG gap is clearly larger than that.
  The point is less the size of the inflation than that, with a random split,
  six of every seven test images are not new.
* The group-aware rows reproduce sections 5 and 10 exactly, which confirms
  that the pipeline is deterministic.

## 10. The custom CNN

| Item | Value |
|---|---|
| Architecture | 3 x (Conv 3x3, BatchNorm, ReLU, MaxPool) with 32 / 64 / 128 channels, global average pooling, dropout 0.3, linear; 93,670 parameters |
| Training | Adam (lr 1e-3, weight decay 1e-4), cosine schedule, batch 64, 150 epochs, random flips and 90-degree rotations |
| Checkpoint | epoch with the best validation macro-F1 |
| Seeds | 42 to 46 on the same split; the reported artifact is the best-validation seed (43) |

**Training length** was chosen on validation data only
(`scripts/cnn_epoch_study.py`, 3 seeds each):

| Epochs | Validation macro-F1 | Time per run (s) |
|---|---|---|
| 40 | 0.9589 +- 0.0023 | 24 |
| 80 | 0.9734 +- 0.0042 | 43 |
| 150 | **0.9794 +- 0.0021** | 76 |

At 40 epochs validation was still rising (one seed peaked at the final
epoch); 150 epochs add 0.02, and their best epochs (66 to 127) fall well
before the end.

**Seeds** (150 epochs):

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 |
|---|---|---|---|
| 42 | 66 | 0.9781 | 0.9888 |
| 43 (kept) | 127 | 0.9818 | 0.9888 |
| 44 | 103 | 0.9782 | 0.9963 |
| 45 | 127 | 0.9782 | 0.9814 |
| 46 | 113 | 0.9782 | 0.9851 |
| mean +- std | | 0.9789 +- 0.0016 | 0.9881 +- 0.0055 |

The kept seed is chosen by validation, not test (seed 44 has the best test
score). Runs are fully deterministic: the epoch study and the seed runs give
identical numbers for the same seed.

Training dynamics: after the first epoch, validation macro-F1 is 0.05 while
training accuracy is already 0.62. That is BatchNorm running
statistics lagging behind the true activation statistics early in training,
not a modelling failure; it resolves within a few epochs.

![CNN training curves](figures/custom_cnn_training_curves.png)

![CNN ROC and precision-recall](figures/custom_cnn_roc_pr.png)

## 11. Cost

| Model | Training | Prediction |
|---|---|---|
| LBP + GLCM + Logistic Regression or SVM | under 0.05 s fit on 1,260 images (CPU) | about 9 ms per image, mostly feature extraction (CPU) |
| HOG + LBP + GLCM + XGBoost | 4.3 s fit (GPU) | 14 ms per image |
| HOG + LBP + GLCM + Random Forest | 27.7 s fit (CPU) | 23 ms per image |
| Custom CNN | 77 s for 150 epochs (GPU) | measured in Phase 3 |

The best classical model is about as accurate as the CNN, fits in a fraction
of a second on a CPU, and consists of 102 interpretable texture statistics
and a linear layer. The CNN's advantage on NEU is not accuracy; Phase 3 tests
whether deeper or pretrained networks change that, and Phase 4 whether either
approach transfers to other surfaces.

## 12. Limitations

* One split. With 269 test images, one image is 0.37 percentage points, so
  differences of one or two images are within noise; the CNN is reported over
  5 seeds, the classical models through their cross-validation spread.
* The near-duplicate detector cannot decide 4,596 low-texture pairs. They are
  kept apart rather than grouped; if some of them are relatives, the reported
  scores are slightly optimistic, never pessimistic.
* Two near-duplicate groups carry both inclusion and scratch labels, and the
  single image every model gets wrong (`Sc_44.bmp`) looks like an inclusion:
  part of the remaining error may be label ambiguity rather than model error.
* NEU images come from one acquisition setup; generalization to other
  surfaces is tested with DAGM in Phase 4.
* All models are closed-set and can be confidently wrong on inputs unlike
  NEU. In the demo, a colour test pattern gets three different labels from
  the seven models, most of them with near-certain confidence, and a nearly
  white image is called inclusion by the CNN. Confidence alone therefore
  cannot flag such inputs; the demo's input checks (colour, brightness and
  contrast outside the training range) do. Probability calibration and an
  explicit "unknown" class are not part of this project.

## 13. Phase 3 setup: one recipe for every CNN

Phase 3 asks what makes a CNN work on NEU: depth, residual links, dense
connectivity, efficient convolutions, or knowledge transferred from ImageNet.
Every network below is trained with the custom CNN's recipe unchanged (same
split, augmentation, Adam with learning rate 1e-3 and weight decay 1e-4,
cosine schedule, 150 epochs, batch 64, checkpoint by validation macro-F1,
full precision) and five seeds (42 to 46). No network got extra tuning, so
differences come from the architecture or the pretraining. ImageNet backbones
see the same 128 px grayscale input, repeated into three channels and
ImageNet-normalized inside the model; unfrozen pretrained layers learn ten
times slower than the new head. Architectures are described in
`docs/methodology.md` (Stage E).

## 14. Architectures trained from scratch (test split, n = 269)

| Model | Parameters | Test macro-F1, 5 seeds | Range | Validation macro-F1 | Time per seed |
|---|---|---|---|---|---|
| Custom CNN | 93,670 | 0.9881 +- 0.0055 | 0.9814 to 0.9963 | 0.9789 +- 0.0016 | 77 s |
| VGG-style | 1,174,182 | **0.9940 +- 0.0033** | 0.9888 to 0.9963 | 0.9912 +- 0.0033 | 194 s |
| ResNet-18 | 2,796,006 | 0.9903 +- 0.0020 | 0.9888 to 0.9925 | 0.9839 +- 0.0032 | 527 s |
| DenseNet-BC | 773,638 | 0.9866 +- 0.0117 | 0.9739 to 0.9963 | 0.9898 +- 0.0031 | 490 s |
| MobileNetV2 | 2,230,982 | 0.9591 +- 0.0156 | 0.9330 to 0.9738 | 0.9737 +- 0.0040 | 128 s |

* **Depth through repetition works; the fancier blocks do not add more.**
  VGG-style is the best scratch network, but the custom CNN, VGG, ResNet-18
  and DenseNet-BC lie within about two test images of each other on average
  (one image is 0.0037 macro-F1), so among them only MobileNetV2 is clearly
  worse.
* **MobileNetV2 from scratch is the weakest and least stable** (seed spread
  0.0156, worst seed 0.9330). The architecture is not the problem: with
  ImageNet weights the same network reaches 0.9970 (section 15). Its 2.2 M
  parameters are hard to fit from 1,260 images alone.
* **DenseNet-BC is the least stable of the rest**: its seeds range from
  0.9739 to 0.9963.
* Every scratch CNN, in every seed, misclassifies `Sc_44.bmp` (0 of 25 runs
  get it right), the faint scratch every classical model also calls
  inclusion.

## 15. Transfer learning from ImageNet (test split, n = 269)

| Backbone | Fine-tuning | Trained / total parameters | Test macro-F1, 5 seeds | Range | Validation macro-F1 | Time per seed |
|---|---|---|---|---|---|---|
| ResNet-18 | frozen | 3,078 / 11,179,590 | 0.9630 +- 0.0031 | 0.9587 to 0.9661 | 0.9679 +- 0.0020 | 52 s |
| ResNet-18 | partial | 8,396,806 / 11,179,590 | 0.9940 +- 0.0033 | 0.9888 to 0.9963 | 0.9993 +- 0.0017 | 64 s |
| ResNet-18 | full | 11,179,590 | 0.9978 +- 0.0020 | 0.9963 to 1.0000 | 1.0000 +- 0.0000 | 112 s |
| DenseNet-121 | frozen | 6,150 / 6,960,006 | 0.9764 +- 0.0041 | 0.9696 to 0.9809 | 0.9896 +- 0.0017 | 148 s |
| DenseNet-121 | partial | 2,166,278 / 6,960,006 | 0.9962 +- 0.0065 | 0.9849 to 1.0000 | 0.9963 +- 0.0000 | 168 s |
| DenseNet-121 | full | 6,960,006 | **1.0000 +- 0.0000** | 1.0000 to 1.0000 | 1.0000 +- 0.0000 | 355 s |
| MobileNetV2 | frozen | 7,686 / 2,231,558 | 0.9794 +- 0.0060 | 0.9730 to 0.9849 | 0.9762 +- 0.0019 | 46 s |
| MobileNetV2 | partial | 1,689,030 / 2,231,558 | 0.9970 +- 0.0017 | 0.9962 to 1.0000 | 1.0000 +- 0.0000 | 59 s |
| MobileNetV2 | full | 2,231,558 | 0.9940 +- 0.0043 | 0.9887 to 1.0000 | 1.0000 +- 0.0000 | 123 s |

* **Pretraining is the largest single gain of the project.** Fully
  fine-tuned DenseNet-121 classifies all 269 test images correctly in all
  five seeds, and its validation macro-F1 is 1.0000 in every seed too; the
  checkpoint and the seed were chosen on validation, never on test. The
  split is the group-aware one (no test image shares a near-duplicate group
  with a training image), so this is not leakage. Fully fine-tuned ResNet-18
  (0.9978) and partially fine-tuned MobileNetV2 (0.9970) are within one test
  image of it.
* **Frozen ImageNet features are not enough.** A linear head on fixed
  features reaches only 0.963 to 0.979, below every scratch CNN except
  MobileNetV2: natural-image features describe steel texture poorly until
  they are adapted.
* **How much to unfreeze depends on the backbone.** ResNet-18 and DenseNet-121
  improve at each step (frozen, partial, full). MobileNetV2 is best partially
  fine-tuned (0.9970); full fine-tuning is lower (0.9940) and less stable,
  within about one standard deviation, so the two are a tie rather than a
  reversal.
* **Pretraining makes MobileNetV2 viable**: from 0.9591 +- 0.0156 from
  scratch to 0.9970 +- 0.0017 partially fine-tuned.
* **Pretrained models solve the image no NEU-only model can.** `Sc_44.bmp` is
  classified correctly in 33 of the 45 ImageNet runs (every seed of
  ResNet-18 partial, DenseNet-121 partial and full, and MobileNetV2 frozen
  and partial), and in none of the 25 scratch-CNN runs. ResNet-18 frozen
  never gets it right; ResNet-18 full does in 3 of 5 seeds and MobileNetV2
  full in 1.
* **Validation saturates.** Several transfer models reach 1.0000 validation
  macro-F1 in every seed, so the validation split can no longer rank them;
  the test split separates them by one or two images, which is within noise.

| DenseNet-121 (ImageNet, full) | ResNet-18 (ImageNet, full) |
|---|---|
| ![DenseNet-121 confusion matrix](figures/densenet121_imagenet_full_confusion_matrix.png) | ![ResNet-18 confusion matrix](figures/resnet18_imagenet_full_confusion_matrix.png) |

![Model comparison](figures/model_comparison.png)

## 16. Where the CNNs look (Grad-CAM)

![Grad-CAM across CNNs](figures/gradcam_comparison.png)

* **The scratch CNNs with fine final maps trace the defect**: the thin
  scratch line, the edges of dark patches, the crazing network. Their last
  feature maps are 16x16 (custom CNN, ResNet-18, DenseNet-BC) or 8x8 (VGG)
  cells at 128 px input.
* **Networks that downsample 32 times produce coarse blobs**: the ImageNet
  backbones and the scratch MobileNetV2 end in a 4x4 map at 128 px, so they
  localize regions, not lines, even when they classify better. Grad-CAM shows
  where evidence was found, not how fine the model's internal reasoning is.
* **Grad-CAM does not explain `Sc_44.bmp`.** Its faint band covers 4 pixel
  columns (3 percent of the image); every model puts 2 to 6 percent of its
  Grad-CAM mass there (2.4 to 5.4 percent for those that predict inclusion,
  4.3 to 6.1 percent for those that predict scratches), so the maps cannot
  tell the right models from the wrong ones at this scale.
* The per-model galleries are in `experiments/figures/cnn/gradcam_<model>.png`
  (correct test images per class first, the model's errors last).

![Grad-CAM, VGG-style](figures/gradcam_vgg.png)

## 17. Efficiency (laptop: RTX 5070 Laptop GPU, 16-thread CPU)

Single-image latency excludes preprocessing (resize and CLAHE: 0.16 ms per
image, identical for every model). Batch-1 timings drift by tens of percent
over minutes, so they were measured in five interleaved rounds; the table
gives the median and the range over rounds. Batch-64 throughput is stable to
within a few percent. Frozen, partial and full variants of one backbone are
the same network at inference, so their spread is measurement noise.

| Model | Parameters | Size on disk | CPU latency | GPU latency | GPU throughput | GPU memory, one training step | Test macro-F1 |
|---|---|---|---|---|---|---|---|
| Custom CNN | 93,670 | 0.37 MB | 1.3 ms (1.3 to 1.4) | 0.5 ms | 9,909 img/s | 688 MB | 0.9881 |
| VGG-style | 1,174,182 | 4.50 MB | 3.8 ms (3.6 to 3.9) | 0.9 ms | 3,574 img/s | 1,212 MB | 0.9940 |
| ResNet-18 (scratch) | 2,796,006 | 10.72 MB | 9.0 ms (8.5 to 9.2) | 2.2 ms | 1,272 img/s | 2,388 MB | 0.9903 |
| DenseNet-BC (scratch) | 773,638 | 3.17 MB | 15.5 ms (12.6 to 16.4) | 5.0 ms | 1,078 img/s | 4,456 MB | 0.9866 |
| MobileNetV2 (scratch) | 2,230,982 | 8.74 MB | 7.4 ms (7.3 to 7.5) | 2.6 ms | 6,569 img/s | 1,648 MB | 0.9591 |
| ResNet-18 (ImageNet, full) | 11,179,590 | 42.73 MB | 6.8 ms (5.5 to 7.5) | 2.5 ms | 5,528 img/s | 501 MB | 0.9978 |
| DenseNet-121 (ImageNet, full) | 6,960,006 | 27.15 MB | 22.1 ms (16.2 to 22.5) | 13.0 ms | 1,663 img/s | 2,647 MB | 1.0000 |
| MobileNetV2 (ImageNet, partial) | 2,231,558 | 8.76 MB | 7.5 ms (7.4 to 7.7) | 2.7 ms | 6,691 img/s | 220 MB | 0.9970 |
| LBP + GLCM + Logistic Regression | 102 features | 0.01 MB | 9.0 ms (8.9 to 9.2) | n/a | 111 img/s (CPU) | n/a | 0.9887 |

The full table for all 20 models is in `experiments/results/efficiency.json`.

* **The custom CNN is the cheapest model by every measure** (1.3 ms on a
  CPU, 0.37 MB) and only about two test images behind the best.
* **The classical model is not cheaper.** Its 9 ms are almost all LBP and
  GLCM feature extraction on the CPU; the logistic regression itself costs
  microseconds. The custom CNN is about 7 times faster on the CPU and the
  VGG-style CNN about 2 times.
* **Accuracy against cost.** Partially fine-tuned MobileNetV2 (0.9970 at
  7.5 ms CPU, 8.8 MB) and fully fine-tuned ResNet-18 (0.9978 at 6.8 ms CPU)
  are within one test image of the perfect DenseNet-121 at about a third of
  its CPU latency. DenseNet-121's 121 layers make it the slowest CNN at batch
  size 1, on the GPU too, where per-layer launch overhead dominates.
* **ImageNet backbones train faster than the scratch networks**: ResNet-18
  (ImageNet, full) needs 112 s per seed against 527 s for the scratch
  ResNet-18, because torchvision's stem shrinks the image four times before
  the first residual stage, while the scratch version keeps 128 px for fine
  texture.
* Frozen and partial models need little memory to train (no gradients flow
  through the frozen layers), which matters on small GPUs.

![Accuracy against CPU latency](figures/accuracy_vs_cpu_latency.png)

![CNN accuracy against size](figures/accuracy_vs_params.png)

## 18. Sensitivity studies and data requirement (validation split only)

Three models were studied: the custom CNN (baseline), the VGG-style CNN (best
scratch model by validation) and ResNet-18 (ImageNet, full). ResNet-18 and
DenseNet-121 (both full) tie at validation macro-F1 1.0000; ResNet-18 was
taken because it trains three times faster. Three seeds each; the test split
is never used.

**Input resolution and CLAHE** (validation macro-F1):

| Model | 64 px | 128 px | 200 px | no CLAHE | CLAHE |
|---|---|---|---|---|---|
| Custom CNN | **0.9878 +- 0.0021** | 0.9794 +- 0.0021 | 0.9721 +- 0.0019 | 0.9805 +- 0.0020 | 0.9794 +- 0.0021 |
| VGG-style | 0.9963 +- 0.0064 | 0.9927 +- 0.0000 | 0.9927 +- 0.0000 | 0.9915 +- 0.0021 | 0.9927 +- 0.0000 |
| ResNet-18 (ImageNet, full) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

* **The custom CNN gets worse as the resolution grows** (0.9878, 0.9794,
  0.9721), each step about four seed standard deviations. Its receptive field
  is only about 22 pixels; at a smaller input each unit sees a larger part of
  a defect. Its 128 px default was never tuned for it; the main runs keep it,
  so this is reported as a finding rather than used to change results after
  the fact.
* **VGG is flat**, and ResNet-18 (ImageNet) is perfect at every size: the
  validation split cannot rank its settings.
* **CLAHE does not matter for CNNs** (differences of at most 0.0012, inside
  the seed spread). Together with Phase 2: CLAHE is within noise for texture
  features, hurts HOG, and is unnecessary for CNNs, which learn their own
  contrast normalization.

**Data requirement** (validation macro-F1, mean +- std over 3 seeds; training
subsets are class-stratified and drawn from the training split only):

| Model | 10 % (126 images) | 25 % (313) | 50 % (630) | 100 % (1,260) |
|---|---|---|---|---|
| ResNet-18 (ImageNet, full) | **0.9815 +- 0.0148** | **0.9951 +- 0.0057** | **0.9988 +- 0.0021** | **1.0000** |
| VGG-style | 0.9427 +- 0.0289 | 0.9684 +- 0.0105 | 0.9842 +- 0.0021 | 0.9927 |
| Custom CNN | 0.9118 +- 0.0507 | 0.9538 +- 0.0141 | 0.9637 +- 0.0108 | 0.9794 +- 0.0021 |
| LBP + GLCM + LogReg | 0.9227 +- 0.0280 | 0.9155 +- 0.0224 | 0.9242 +- 0.0300 | 0.9449 |
| LBP + GLCM + SVM | 0.8710 +- 0.0689 | 0.9218 +- 0.0197 | 0.9169 +- 0.0212 | 0.9340 |

* **"Handcrafted features need less data" does not hold here.** With 126
  images the texture classifier only ties the small custom CNN (0.9227
  against 0.9118 +- 0.0507) and already trails VGG; from 313 images on every
  CNN is ahead.
* **The pretrained CNN is the data-efficient choice**: trained on 126 images
  it already matches the custom CNN trained on all 1,260 (0.9815 against
  0.9794), and with 313 it is above every scratch CNN at any size.
* **Texture classifiers hardly improve with more data** (logistic regression
  from 0.92 to 0.94): they are limited by what LBP and GLCM can describe, not
  by sample size.
* The SVM is the noisiest with little data: its grid search over C and gamma
  is chosen from 5-fold scores on a few hundred images.

![Data requirement](figures/data_curve.png)

| Resolution | CLAHE |
|---|---|
| ![CNN resolution](figures/cnn_resolution.png) | ![CNN and CLAHE](figures/cnn_clahe.png) |

## 19. Classical versus CNN: conclusion

| Question | Classical (LBP + GLCM + logistic regression) | CNN |
|---|---|---|
| Accuracy (test macro-F1) | 0.9887 | 0.9881 (custom CNN) to 1.0000 (DenseNet-121, ImageNet, full) |
| Data needed | plateaus early, about 0.92 to 0.94 on validation from 126 to 1,260 images | keeps improving; pretrained: 0.98 with 126 images |
| Training cost | 0.01 s fit and a 0.1 s grouped CV search on a CPU, after feature extraction | 46 s to 9 min per seed on a laptop GPU |
| Inference (CPU, one image) | 9 ms, almost all feature extraction | 1.3 ms (custom CNN) to 22 ms (DenseNet-121) |
| Interpretability | 102 named texture statistics, linear weights | Grad-CAM maps; fine-grained for scratch CNNs, coarse for ImageNet backbones |
| Deployment | scikit-learn, no GPU, 10 KB model | PyTorch; 0.4 to 43 MB; GPU optional |
| Failure mode | inclusion versus faint scratches | same for NEU-only CNNs; ImageNet fine-tuning mostly resolves it |

On NEU with a leakage-free split:

1. **Well-chosen handcrafted features are a strong baseline.** LBP + GLCM with
   a linear model ties a small CNN trained from scratch, is fully
   interpretable and needs no GPU.
2. **A CNN from scratch is not automatically better**: four of five
   architectures land within about two test images of the texture model.
3. **Transfer learning is what moves the result**: partial or full ImageNet
   fine-tuning reaches 0.994 to 1.000, needs a tenth of the data for 0.98, and
   is the only approach that classifies `Sc_44.bmp` correctly.
4. **For deployment on a CPU**, the custom CNN (1.3 ms, 0.4 MB) or partially
   fine-tuned MobileNetV2 (7.5 ms, 0.997) are the sensible choices; the
   perfect DenseNet-121 costs about three times MobileNetV2's latency for at
   most one more correct test image.

## 20. Phase 3 limitations

* NEU is close to saturated for pretrained CNNs: with 269 test images, one
  image is 0.0037 macro-F1, and several models are within one image of each
  other. Their ranking is not meaningful beyond "near perfect"; harder data
  (DAGM, KolektorSDD) is the subject of Phase 4.
* Every CNN used one shared recipe; per-architecture tuning could change the
  scratch ranking slightly (for example the custom CNN prefers 64 px).
* ImageNet backbones were fine-tuned at 128 px, below their 224 px training
  resolution; larger inputs could sharpen their Grad-CAM maps.
* Latency was measured on one laptop with other software running; batch-1
  timings vary by up to about 40 percent between rounds, which the reported
  ranges show.

## 21. Phase 4-2 setup: U-Net defect segmentation on KolektorSDD

Phase 4 asks whether a network can say *where* a defect is, not only *what*
it is. KolektorSDD (399 images of electrical commutators, 52 with a pixel
mask) is split into the three corrected folds of Phase 4-1 (whole parts per
fold, related parts kept together). Every fold has its own training,
validation and test parts:

| Fold | Training images | Validation images (defective) | Test images (defective) |
|---|---|---|---|
| 0 | 192 | 48 (6) | 143 (20) |
| 1 | 208 | 47 (6) | 128 (16) |
| 2 | 216 | 55 (7) | 112 (14) |

* **Model:** U-Net (Ronneberger et al. 2015) with four down-sampling stages,
  transposed-convolution up-sampling and skip concatenation, width 32
  (7,762,465 parameters), one logit per pixel.
* **Native resolution:** images are never resized. Each image (500 px wide,
  1,235 to 1,285 px high) is placed at the top left of a 1296 x 512 canvas;
  a valid-pixel mask makes sure the padding never enters a loss or a metric.
  Thin cracks a few pixels wide would be blurred by any down-scaling.
* **Training:** whole canvases, batch 4, AdamW (learning rate 1e-3, weight
  decay 1e-4), 2 percent linear warm-up then linear decay to zero, 150 epochs,
  flips and brightness/contrast jitter, normalization with the mean and
  standard deviation of each fold's training pixels only.
* **Execution:** bfloat16 autocast, channels-last, deterministic cuDNN,
  `torch.compile` and fused AdamW: 13 percent faster training and 35 percent
  faster validation than plain eager execution, with bit-identical repeat
  runs (`scripts/unet_execution_test.py`). CUDA graphs gave nothing more.
  The allocator is capped at what the 8 GB laptop GPU can hold, so an
  overflow raises an error instead of silently spilling into system memory
  (which, under WSL, made the GPU crawl at full utilization).
* **Metrics:** pixel Dice (F1 of the defect pixels) over all valid pixels of
  a set, so false detections on normal images lower it; IoU, pixel precision
  and recall; the number of normal images with any predicted defect pixel;
  and image-level detection (an image is flagged when any pixel is).
* **Rule:** every choice below is made on validation images; each fold's
  test images were evaluated once, after everything was fixed.

## 22. Pilots: the loss, tiles and the schedule (fold 0, validation only)

**Pilot 1 found a loss bug.** The first loss was BCE plus a soft Dice
computed over the whole batch with +1 smoothing. On a batch without any
defect pixel that Dice term equals P / (P + 1), P being the summed
probability over about 650,000 pixels, so any residual probability costs
almost 1, and predicting nothing at all scores better than a working
segmenter. All four whole-image runs collapsed into exactly that (no
predicted pixel for 10 to 113 consecutive validations; three never
recovered); the training
loss during collapse (0.428 to 0.468) matched the share of training batches
that contain a defect pixel (0.414), the loss predicted for a model that
predicts nothing. **Fix:** the Dice term is computed per image and only on
images that contain defect pixels; background is left to the BCE, a proper
scoring rule. With the fix no run collapsed again (0 of 12 in pilot 2, 0 of
28 afterwards).

![Pilot 1: every run, and the predicted loss of a collapsed model](figures/unet_pilot1_collapse.png)

**Pilot 2 tested two speed-ups** against whole images for 150 epochs, with
rules fixed before the run (no collapse; best 5-check moving average of Dice,
"MA5", within max(seed spread, 0.02) of the reference; false-positive
images within max(spread, 2)):

| Configuration | MA5 Dice, seeds 0 / 1 | Mean | FP images in window | Time per run | Collapse | Dice | False alarms |
|---|---|---|---|---|---|---|---|
| full_150 (whole images, 150 epochs) | 0.7334 / 0.7116 | 0.7225 | 1.1 | 20.1 min | pass | pass | pass |
| full_75 (half the steps) | 0.6774 / 0.6711 | 0.6743 | 4.5 | 10.0 min | pass | fail | fail |
| tiles_eq (512-row tiles, 1 in 3 on a defect) | 0.5133 / 0.5370 | 0.5251 | 16.1 | 8.6 min | pass | fail | fail |
| tiles_eq_pc (with prior correction) | 0.5205 / 0.4964 | 0.5085 | 18.3 | 8.6 min | pass | fail | fail |
| tiles_half | 0.4125 / 0.4386 | 0.4255 | 22.8 | 4.3 min | pass | fail | fail |
| tiles_half_pc | 0.4205 / 0.4208 | 0.4207 | 24.7 | 4.3 min | pass | fail | fail |

* **Native-resolution tiles train faster but false-alarm far more.** Tiles
  centred on defects (as in nnU-Net's foreground oversampling) show the
  network much less normal surface; false-positive images rise from 1.1 to
  16 to 25 of 42, and fall as exposure to normal surface grows. Reweighting
  the BCE to undo the tile class shift (prior correction) did not help.
* **The schedule cannot be halved:** 75 epochs lose 0.048 MA5 and
  quadruple the false alarms.
* **No early stopping:** the best checks came at 83 to 94 percent of
  training, and early checks did not predict the final ranking.

![Pilot 2: every run](figures/unet_pilot2_curves.png)

## 23. Checks: gradient clipping and 300 epochs (fold 0, validation only)

Two more candidates were checked against the pilot reference, with rules set
before the run. Training is deterministic, so the reference was first
retrained for 480 steps and reproduced every logged value exactly. The
last-quarter mean Dice ("late Dice") was added in the analysis, because the
best moving average is a maximum over about 150 noisy checks.

| Configuration | MA5 Dice, seeds 0 / 1 | Late Dice, seeds 0 / 1 | Late FP images, seeds 0 / 1 |
|---|---|---|---|
| full_150 (reference) | 0.7334 / 0.7116 | 0.7244 / 0.7028 | 2.11 / 1.03 |
| gradient norm clipped at 1.0 | 0.7326 / 0.7178 | 0.7168 / 0.7040 | 6.29 / 1.95 |
| 300 epochs | 0.7739 / 0.7069 | 0.7450 / 0.6822 | 3.43 / 5.24 |

* **Clipping: rejected.** Dice is unchanged (within 0.008), false alarms
  rise in both seeds. It reduced the large Dice dips (5 against 9), but every
  dip in every run happens before epoch 85, never where checkpoints are
  chosen, and some dips came with gradient norms below 1.0.
* **300 epochs: rejected.** One seed gains, the other loses; the late Dice
  means are identical (0.7136 and 0.7136). Seed 1 overfits (training loss
  0.062 to 0.050, validation loss 0.200 to 0.220, false alarms up), and the
  seed spread triples. Doubling every run (8.6 to 17 h) is not justified.

![Checks, every curve by seed](figures/unet_checks_curves.png)

## 24. Loss-weight study (stage 1: every fold, seed 0, validation only)

Loss = BCE + lambda x Dice (Dice on images with defects only), lambda in
{0, 0.5, 1, 2}. Rule fixed before the study: the late Dice averaged over the
folds decides; another lambda replaces lambda = 1 (the equal-weight sum used
in the pilots and in nnU-Net) only if it gains at least 0.02, has no
collapse and at most 2 more false-positive images.

| lambda | Late Dice, folds 0 / 1 / 2 | Mean | Late FP images (mean) | Precision, folds 0 / 1 / 2 | Recall, folds 0 / 1 / 2 | Large dips per run |
|---|---|---|---|---|---|---|
| 0 (BCE only) | 0.6892 / 0.8324 / 0.7777 | **0.7664** | **2.76** | 0.977 / 0.760 / 0.781 | 0.533 / 0.917 / 0.774 | 4.7 |
| 0.5 | 0.6783 / 0.7413 / 0.7565 | 0.7254 | 9.46 | 0.965 / 0.603 / 0.715 | 0.523 / 0.946 / 0.802 | 12.0 |
| 1 | 0.7244 / 0.7218 / 0.7641 | 0.7368 | 12.04 | 0.960 / 0.556 / 0.718 | 0.582 / 0.943 / 0.816 | 11.3 |
| 2 | 0.6900 / 0.7385 / 0.7485 | 0.7257 | 13.12 | 0.837 / 0.597 / 0.690 | 0.586 / 0.937 / 0.816 | 10.3 |

**The rule chose lambda = 0 (BCE only), +0.0297 over lambda = 1.**

* **The Dice term buys a little recall for a lot of precision**, in every
  fold: recall +0.03 to +0.05, precision down to 0.56 to 0.60 on fold 1.
  False-positive images rise with lambda. The Dice term acts only on images
  with defects, so spurious detections on normal images are penalized by the
  BCE alone; a larger lambda shifts the balance toward covering defects.
  The finding is about this formulation, not soft Dice in general.
* **BCE only is the most stable**: 4.7 large Dice drops (> 0.15 between
  checks) per run against 10 to 12.
* **The choice rests on fold 1.** lambda = 0 wins folds 1 and 2; lambda = 1
  wins fold 0 (0.7244 against 0.6892). Leaving fold 1 out, the two would tie
  and the default would be kept. The false-alarm advantage holds in all three
  folds.

![Loss-weight study: last-quarter statistics and precision against recall](figures/unet_study_full_summary.png)

## 25. Main runs (stage 2: lambda 0, five seeds per fold, validation only)

Seeds 1 to 4 were added for every fold (with stage 1's seed 0, five per
fold). The 24 runs (8.49 h of training) were spread over four sessions to
spare the laptop; every run is a deterministic, self-contained computation,
and each later session first retrained the first finished run for 10 epochs
and had to reproduce it exactly. The lambda = 1, fold 0, seed 0 run also
reproduced the pilot run with the same settings, trained two days earlier,
in all 150 checks.

| Fold | Best-check Dice | Late Dice | Last-weights Dice | Late FP images |
|---|---|---|---|---|
| 0 | 0.7556 +- 0.0128 | 0.6853 +- 0.0196 | 0.6973 +- 0.0193 | 0.40 |
| 1 | 0.8606 +- 0.0044 | 0.8261 +- 0.0148 | 0.8408 +- 0.0179 | 4.16 |
| 2 | 0.7935 +- 0.0051 | 0.7731 +- 0.0061 | 0.7739 +- 0.0099 | 2.65 |

* The seed spread (0.006 to 0.020 late Dice) matches the 0.022 measured in
  the checks, so the 0.02 margin of the lambda rule was the right size.
* The fold differences are not seed noise: all five lambda-0 seeds lie below
  the lambda-1 run on fold 0 and above it on fold 1. Fold 0 is limited by
  missed defect pixels (precision 0.976, recall 0.530), fold 1 by false
  alarms.

![Main runs: five seeds per fold](figures/unet_main_summary.png)

## 26. Decision threshold (validation only)

Rule (fixed before any test image was used): per fold, from that fold's own
validation images, pixel counts of the five checkpoints summed, thresholds
0.05 to 0.95, the highest Dice; among thresholds within 0.002 of it, the one
closest to 0.5. Validation images of other folds were not pooled: each
fold's test parts appear in the other folds' validation sets.

| Fold | Chosen | Within the tie | Pooled validation Dice at 0.5 | at chosen | Precision | Recall |
|---|---|---|---|---|---|---|
| 0 | **0.25** | 0.20, 0.25 | 0.7556 | 0.7937 | 0.954 to 0.862 | 0.626 to 0.735 |
| 1 | 0.50 | 0.50, 0.55, 0.60 | 0.8606 | 0.8606 | 0.835 | 0.887 |
| 2 | 0.50 | 0.50, 0.55, 0.60 | 0.7935 | 0.7935 | 0.798 | 0.789 |

Every checkpoint first reproduced the validation counts logged at its best
check exactly. A calibrated model would put the Dice-optimal threshold near
half the best Dice (about 0.40; Lipton et al. 2014); the observed optima
(0.25, 0.5 to 0.6) do not, so the probabilities are not calibrated in that
sense. Checkpoints were also chosen by Dice at 0.5 on the same images, which
favours 0.5.

![Thresholds per fold](figures/unet_thresholds_curves.png)

## 27. Test result (evaluated once, five seeds per fold)

| Fold | Test images (defective) | Dice at 0.5 | Dice at chosen threshold | Last weights, 0.5 | IoU at 0.5 | Precision / recall at 0.5 | Image detection / normal images clean | FP images |
|---|---|---|---|---|---|---|---|---|
| 0 | 143 (20) | 0.7184 +- 0.0151 | 0.7043 +- 0.0234 (0.25) | 0.7152 +- 0.0127 | 0.5608 | 0.745 / 0.695 | 1.000 / 0.920 | 9.8 of 123 |
| 1 | 128 (16) | 0.8066 +- 0.0079 | same (0.5) | 0.8132 +- 0.0145 | 0.6759 | 0.861 / 0.760 | 1.000 / 0.968 | 3.6 of 112 |
| 2 | 112 (14) | 0.7400 +- 0.0134 | same (0.5) | 0.7299 +- 0.0259 | 0.5874 | 0.861 / 0.649 | 0.957 / 0.957 | 4.2 of 98 |
| Mean | | **0.7550** | 0.7503 | 0.7528 | 0.6080 | 0.823 / 0.701 | 0.986 / 0.948 | |

* **The localization is close to the annotation ceiling.** Two independent
  annotations of the same KolektorSDD cracks (the byte-identical twin parts,
  `docs/dataset_notes.md`) agree with Dice 0.775 and 0.795; the U-Net reaches
  0.755 on average and 0.807 on fold 1. 98.6 percent of defective test
  images get at least one detected pixel; 94.8 percent of normal images stay
  clean.
* **Best-check validation Dice overstated test Dice in all 15 models**
  (by 0.048 on average). The late validation Dice (0.7615 averaged over
  folds) was within 0.007 of test: the reason the lambda rule used it.
* **The fold-0 threshold did not transfer.** 0.25 lowered test Dice in all
  five seeds (by 0.005 to 0.025). Fold 0's validation normal images were
  easier than its test normal images: at 0.5, 2.9 percent of validation
  normal images got a false detection against 8.0 percent on test (precision
  0.954 against 0.745), so a threshold tuned on 6 defective and 42 normal
  images traded precision it did not have on test. Both numbers are
  reported; the threshold is not re-chosen from the test result.
* **Picking the best check added nothing measurable:** the last weights
  score the same on test (0.7528 against 0.7550, well inside the seed
  spread). On validation the best check had looked 0.033 better, which was
  the optimism of choosing the maximum of about 150 checks on 6 defective
  images.
* **Defect size does not decide success.** Per-image Dice averages 0.746
  below the median defect size (3,420 px) and 0.756 above it; 3 of 250
  image-seed pairs miss a defect entirely.
* **Typical failures** (`figures/unet_failures_fold<k>.png`): the faint end
  of a long crack is missed while its clear end is found (`kos08/Part2`,
  `kos12/Part5`); an annotation drawn as a broad region around a thin crack
  (`kos38/Part0` and its second capture `kos39/Part6`, both among fold 0's
  worst); a rare blob-shaped defect instead of a crack (`kos14/Part7`); false
  alarms are small dark specks or edge regions of normal surface.

![Test against validation](figures/unet_test_summary.png)

![Test images: best, middle and worst per fold (seed with the median test Dice)](figures/unet_overlays.png)

![Per-image Dice against defect size](figures/unet_dice_vs_size.png)

![Fold 0 test failures: overlay and probability map](figures/unet_failures_fold0.png)

## 28. Phase 4-2 limitations

* Validation sets hold 6 or 7 defective images per fold. Choices made on
  them (checkpoint, threshold) carry a lot of noise; the threshold result
  shows it directly. The decisions that held up on test were the ones made
  from averages over many checks and folds.
* The lambda study used one seed per lambda; the fold-0 preference for
  lambda = 1 is real (all five lambda-0 seeds lie below it) but its size is
  measured on one lambda-1 run.
* Pixel Dice over a whole set weights large defects more than small ones;
  per-image Dice is reported separately.
* Annotations differ in style (thin crack outlines against broad regions);
  two annotations of the same defect agree with Dice 0.78 to 0.80, which
  caps what any model can score.
* All training ran on one laptop GPU (8.49 h for the 24 main runs).

## 29. Phase 4-3 setup: defect detection on DAGM 2007

Can one network tell normal from defective images across ten different
textures, does ImageNet pretraining still matter with thousands of training
images, and does the input need the full 512 px? DAGM 2007 (ten synthetic
textures, 512 x 512 grayscale, a defect marked by a coarse ellipse) is split as
in Phase 4-1: the official Test side is the test set; 20 percent of each
class's Train side, stratified by the defect flag, is the validation set.

| Set | Images | Defective |
|---|---|---|
| Training | 6,440 | 837 |
| Validation | 1,610 | 209 |
| Test (official Test side) | 8,050 | 1,054 |

* **Task:** one binary classifier for all ten classes (defective or normal);
  the defect ellipse covers a median 1.5 percent of the image.
* **Models:** the custom CNN of Phase 2 trained from scratch (93,154
  parameters) and ResNet-18 from ImageNet, fully fine-tuned (11,177,538
  parameters; the cheapest Phase 3 transfer model within one test image of
  the best). The classical baseline is the NEU winner: multi-scale LBP
  histograms + GLCM statistics (102 numbers per image) with logistic
  regression, an RBF SVM and a random forest.
* **Training:** the Phase 3 recipe. AdamW (learning rate 1e-3, pretrained
  layers 10 times slower, weight decay 1e-4), cross-entropy, 2 percent linear
  warm-up then linear decay to zero, 30 epochs (about 3,000 steps at batch 64,
  the step count of the Phase 3 recipe on NEU), flips and 90-degree
  rotations, images resized by pixel-area averaging. Execution: bfloat16
  autocast, channels-last, deterministic cuDNN, fused AdamW, the allocator
  capped at what the GPU can hold.
* **Metrics:** ROC-AUC and average precision (AP, threshold-free; AP is the
  more informative with 13 percent defective images); at a threshold, the
  balanced error rate (BER, the mean of the miss rate and the false-alarm
  rate, insensitive to the class ratio), sensitivity, specificity, F1 of the
  defective class and the number of wrong images, overall and per DAGM class.
* **Rules** (`src/idefect/training/dagm_protocol.py`, written before the first
  run): the batch is the largest of 64 and 32 that fits every pilot
  configuration; per model, 256 px is kept unless 512 px lowers the mean
  validation BER at 0.5 of the final weights by at least max(spread of the two
  256 px seeds, 0.005), about two missed defective images; a configuration
  with validation AP below 0.5 has failed. The final weights are the primary
  model (the learning rate has decayed to zero), the lowest-validation-BER
  checkpoint the secondary. The test set is read by one script, once.

## 30. Timing and pilot (validation only)

**Timing** (`scripts/dagm_timing.py`, 20 and 100 steps on the full training
set, measured between warm runs): batch 64 fits every configuration (peak 1.1
to 5.3 GB of 8 GB), and every configuration repeats bit for bit. 512 px costs
four times 256 px (0.18 against 0.05 s per step). The custom CNN is as slow as
ResNet-18 at the same size: it keeps full resolution through its first
convolution, while ResNet-18 down-samples by 4 at once.

**Pilot** (two seeds per configuration, 0.83 h):

| Model | Size | BER seeds 0 / 1 | Mean BER | Mean AP | Wrong images seeds 0 / 1 (of 1,610) |
|---|---|---|---|---|---|
| Custom CNN | 256 | 0.5000 / 0.5000 | 0.5000 | 0.165 | 209 / 209 |
| Custom CNN | 512 | 0.5000 / 0.5000 | 0.5000 | 0.160 | 209 / 209 |
| ResNet-18 (ImageNet) | 256 | 0.0099 / 0.0048 | 0.0074 | 0.9997 | 5 / 2 |
| ResNet-18 (ImageNet) | 512 | 0.0048 / 0.0000 | 0.0024 | 1.0000 | 2 / 0 |

* **The custom CNN failed at both sizes** (AP 0.15 to 0.17, AUROC 0.51 to
  0.55): it predicts "normal" for every image. Its final training loss (0.385
  to 0.386) equals the entropy of the 13 percent defect prior (0.386): the network
  learned the class frequency and nothing else. Its receptive field is 22 px
  (three 3 x 3 convolutions, each followed by 2 x 2 pooling), and a global
  average over the whole image follows; a defect covering 1.5 percent of the
  image is a small local change that the average dilutes below the texture's
  own variation. On NEU a defect fills most of the 200 px image, so the same
  network worked there. By the rule, it has no main runs and is reported as
  failed.
* **Size: 256 px, a near tie.** 512 px lowered the mean BER by 0.0050; the
  rule asked for 0.0051 (the 256 px seed spread). Three validation images
  separate the two sizes; 512 px would cost four times the compute.

![Pilot curves: every run](figures/dagm_pilot_curves.png)

## 31. Classical baseline (validation only)

LBP + GLCM features on the full 512 px images; hyperparameters by 5-fold
cross-validation on the training split (folds stratified by class and defect
flag, scoring balanced accuracy); refitted on the whole training split.

| Classifier | Chosen | CV balanced accuracy | Validation AP | AUROC | Defects missed at 0.5 (of 209) | False alarms at 0.5 (of 1,401) |
|---|---|---|---|---|---|---|
| Logistic regression | C 100 | 0.540 | 0.288 | 0.638 | 190 | 7 |
| RBF SVM | C 100, gamma 1/34 | 0.565 | 0.505 | 0.814 | 166 | 6 |
| Random forest | unlimited depth, 30 percent of features per split | 0.545 | 0.313 | 0.672 | 189 | 3 |

**Global texture statistics do not see a small local defect.** A histogram
of the whole image changes by 1.5 percent of its counts when 1.5 percent of
the pixels change, less than the variation between normal images of the same
texture. The texture won on NEU for the same reason it loses here: NEU
defects *are* textures that fill the image.

## 32. Main runs and a reproducibility finding (validation only)

ResNet-18 at 256 px, seeds 0 to 4 (0.23 h over two sessions).

**Compiled ResNet-18 is not reproducible across processes.** The first main
session stopped itself: its seed 0 run differed from the pilot's seed 0 run
from epoch 1, with the same settings. The cause, found by repeating the first
epoch in fresh processes: compiled (`torch.compile`) ResNet-18 training picks
one of two kernel variants once per process at run time. With the default
settings 19 of 24 processes gave one epoch-1 loss and 5 the other; the split
remained with Python's hash seed fixed (4 and 2 of 6) and in the compiler's
deterministic mode (5 and 1 of 6, with its own pair of values). Eager
execution gave one value in 6 of 6 processes. The main runs are therefore
eager (8 percent slower, 2.8 against 2.6 min per run), and so is the test
inference. Each compiled pilot run is a valid run of its setting (the variant
only changes the floating-point rounding path, like a different summation
order), so the pilot decision stands; the U-Net was not affected (its
repeat runs were bit-identical across processes). The aborted compiled
session is kept in `experiments/logs/dagm/main_aborted_compiled`. The second
eager session first retrained seed 0 for three epochs and reproduced every
logged value.

| Seed | BER at 0.5 | AP | Wrong images (of 1,610) | Missed / false alarms | Best epoch |
|---|---|---|---|---|---|
| 0 | 0.0096 | 0.9994 | 4 | 4 / 0 | 19 |
| 1 | 0.0072 | 0.9988 | 3 | 3 / 0 | 19 |
| 2 | 0.0048 | 0.9964 | 2 | 2 / 0 | 27 |
| 3 | 0.0123 | 0.9964 | 6 | 5 / 1 | 18 |
| 4 | 0.0120 | 0.9984 | 5 | 5 / 0 | 16 |
| Mean | 0.0092 +- 0.0032 | 0.9979 +- 0.0014 | 4.0 | | |

19 of the 20 errors are missed defects: the network ranks almost perfectly
(AUROC 0.998 to 0.9999) but sits on the cautious side of 0.5. Training settles
by epoch 15 to 20 with no late instability.

![Main runs: five seeds](figures/dagm_main_curves.png)

## 33. Decision threshold (validation only)

Rule (the KolektorSDD rule, fixed before any test image was read): per model,
validation counts of the five seeds summed, thresholds 0.05 to 0.95, the
highest F1 of the defective class; among thresholds within 0.002 of it, the
one closest to 0.5. Classical models use their own validation predictions.

| Model | Chosen | Pooled validation F1 at 0.5 | at chosen | Best (threshold) |
|---|---|---|---|---|
| ResNet-18, final weights (primary) | **0.35** | 0.9903 | 0.9908 | 0.9928 (0.10) |
| ResNet-18, best checkpoint (secondary) | 0.50 | 0.9918 | 0.9918 | 0.9928 (0.25) |
| Logistic regression | 0.15 | 0.162 | 0.283 | 0.283 (0.15) |
| SVM | 0.15 | 0.333 | 0.422 | 0.422 (0.15) |
| Random forest | 0.20 | 0.172 | 0.313 | 0.313 (0.20) |

Both ResNet-18 F1 curves are flat (final weights: 0.05 to 0.35 within 0.002
of the best; best checkpoint: 0.10 to 0.55), so the rule picks the end closest
to 0.5. For the final weights the gain over 0.5 is one wrong image in the
five seeds' 8,050 validation predictions (4.0 to 3.8 per seed).

## 34. Test result (evaluated once)

| Model | AP | AUROC | BER | Wrong images (of 8,050) | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| ResNet-18, final weights, threshold 0.5 | 0.9961 +- 0.0010 | 0.9987 | 0.0107 +- 0.0014 | 22.8 | 0.9787 | 0.9999 |
| ResNet-18, final weights, threshold 0.35 | same | same | **0.0100 +- 0.0013** | 21.8 | 0.9801 | 0.9999 |
| ResNet-18, best checkpoint, threshold 0.5 | 0.9953 +- 0.0017 | | 0.0121 +- 0.0020 | 26.2 | 0.9759 | 0.9999 |
| LBP + GLCM + SVM, threshold 0.15 | 0.468 | 0.794 | 0.368 | 1,156 | 0.327 | 0.936 |
| LBP + GLCM + random forest, threshold 0.20 | 0.318 | 0.684 | 0.395 | 1,796 | 0.371 | 0.838 |
| LBP + GLCM + logistic regression, threshold 0.15 | 0.233 | 0.594 | 0.450 | 2,529 | 0.365 | 0.734 |
| Custom CNN | failed in the pilot (validation AP 0.16) | | | | | |

ResNet-18 rows: mean +- standard deviation over five seeds.

* **ResNet-18 from ImageNet solves the task; the small from-scratch CNN and
  global texture features do not.** ResNet-18 misses 2.1 percent of defective
  test images and flags 0.006 percent of normal ones (0.4 of 6,996 per seed).
  The best classical model (SVM) finds a third of the defects at 6 percent
  false alarms. The custom CNN differs from ResNet-18 in pretraining *and*
  architecture (22 px receptive field, global averaging), and no ResNet-18
  was trained from scratch, so this result does not say how much of the gap
  is pretraining.
* **Validation predicted test.** Mean BER 0.0092 on validation against 0.0107
  on test (0.0100 at the chosen threshold). The seed spread on test (0.0014)
  is less than half the validation spread (0.0032), as expected with five
  times as many defective images; the best validation seed (seed 2, 2 errors) is a middle
  seed on test.
* **The validation threshold transferred.** 0.35 removed 0 to 2 errors per
  seed and added none (errors per seed 20, 20, 22, 27, 25 at 0.5; 18, 20,
  22, 25, 24 at 0.35). With 209 defective validation images the rule had
  far more evidence than the 6 per fold on KolektorSDD, where its threshold
  did not transfer.
* **The best checkpoint was worse on test**, as on KolektorSDD: on
  validation it looked better (3.4 against 4.0 errors), on test it made 3.4
  more errors on average (26.2 against 22.8; seed 1: 33 against 20). That was
  the optimism of picking the best of 30 checks on the same images; the
  primary model was declared beforehand.
* **The errors are concentrated and systematic.** Classes 5 and 8 hold 16.0
  of the 22.4 missed defects per seed (7.5 and 6.7 percent of their defective
  images); classes 6 and 7 have none. 1,018 of the 1,054 defective test
  images are found by all five seeds and 11 are missed by all five (4 in
  class 5, 6 in class 8, 1 in class 2), with probabilities of 0.001 to 0.06:
  confidently wrong, so no threshold reaches them, and averaging the five
  seeds' probabilities leaves 21 errors.
* **Missed defects are small.** The median label area of defective test
  images missed by at least three seeds is 0.63 percent of the image,
  against 1.39 percent for those every seed finds. In class 8 the gap is
  larger: 0.08 percent (about 210 pixels at 512 px, 52 at 256 px) against
  0.35 percent for the class, and the ellipse labels are larger than the
  defects they mark. The class 5 misses are faint, fine hatching in a noisy
  texture (gallery below). Both are what averaging 2 x 2 pixels into one at
  256 px would weaken; the pilot's 512 px runs made fewer validation errors
  (1 against 3.5), just short of the rule's margin. This is a hypothesis
  from the test errors, and the size is not re-chosen from them.

![Validation against test, and test errors per seed](figures/dagm_test_summary.png)

![ROC and precision-recall on test](figures/dagm_roc_pr.png)

![Errors per DAGM class on test](figures/dagm_per_class.png)

![The most confident test errors of the median seed, at native resolution (green: label ellipse)](figures/dagm_errors_resnet18_imagenet_full.png)

## 35. Phase 4-3 limitations

* DAGM is synthetic: ten generated textures with generated defects. Errors
  that remain are concentrated in two classes and depend on defect size;
  real surfaces were not tested.
* The size decision was a near tie (0.0050 against a needed 0.0051) made on
  two seeds per size. The test errors suggest 512 px could help classes 5
  and 8; the test set had been seen, so Phase 4-4 tested this by
  cross-validation of the Train side (section 39).
* The custom CNN was tested in one form. A version that keeps local evidence
  (global max pooling, or more depth before pooling) might work; it was not
  part of the protocol. Without a ResNet-18 trained from scratch, the
  question "does pretraining still matter with 6,440 images" is not
  answered here: the comparison mixes pretraining and architecture
  (Phase 4-4 answers it, section 37).
* Labels are coarse ellipses, so defect sizes above are upper bounds and no
  localization is scored here.
* Compiled ResNet-18 training is not bit-reproducible across processes on
  this software stack; the main runs and test inference are eager.

## 36. Phase 4-4 setup: what makes DAGM detection generalize

Phase 4-3 left two questions open, and the project plan asks a third:

1. **Does pretraining matter with 6,440 training images?** Phase 4-3 compared
   ResNet-18 from ImageNet with a small custom CNN from scratch, which mixes
   pretraining and architecture. Here the network is fixed (ResNet-18, the
   Phase 4-3 recipe, 256 px) and only the starting weights change.
2. **Do weights tuned on NEU carry over to DAGM?** The Phase 3 ResNet-18 was
   fine-tuned from ImageNet on NEU steel surfaces. Does starting from it beat
   starting from ImageNet alone?
3. **Does 512 px find the small defects?** Phase 4-3 kept 256 px by a near
   tie, and its test errors suggested 512 px would miss fewer defective
   images of classes 5 and 8. The test set has been seen, so this is answered
   without it.

| Study | Arms | Seeds | Data for decisions |
|---|---|---|---|
| Starting weights | random (He initialization), ImageNet (the Phase 4-3 main runs, reused), NEU (the Phase 3 ResNet-18, its 6-class head replaced by a new 2-class head) | 5 | validation |
| Linear probes | the same three, frozen: logistic regression on the 512 pooled features | 1 | 5-fold CV on the training split |
| Input size | ImageNet at 256 and at 512 px, 5-fold cross-validation of the official Train side (8,050 images) | 2 | the held-out folds |

**Rules** (`src/idefect/training/generalization_protocol.py`, written before
the first run; `configs/generalization.yaml` holds the same values and a test
checks them):

* Random weights may need longer than 30 epochs, so a pilot (seeds 0 and 1,
  validation only) tries 30, 60 and 120. A budget fails if any seed's final
  validation AP is below 0.5. From the shortest budget that did not fail, a
  longer one replaces it only if it lowers the mean validation BER by at least
  max(spread of the two seeds, 0.005). If every budget fails, random weights
  get no main runs and are reported as failed.
* The NEU checkpoint is pinned by its SHA-256 hash. Its pretrained layers
  learn 10 times slower than the new head, exactly as for ImageNet.
* Size hypothesis, stated before the runs: at 512 px fewer defective images
  of classes 5 and 8 are missed. Test: an exact two-sided McNemar test per seed
  on those images (the same image, fold and seed at both sizes). Supported
  only if 512 px misses fewer in both seeds with p < 0.05 in both. Every
  Train-side image is predicted by a model that never saw it (final weights,
  threshold 0.5, so nothing is chosen on the held-out fold).
* The test set is read once, by one script, after every threshold is written
  to disk from validation. ImageNet keeps its Phase 4-3 thresholds, and its
  runs must reproduce their saved Phase 4-3 test probabilities bit for bit.
  Starting weights are compared on test with Welch's t-test over the five
  seeds; nothing is chosen from it. The cross-validation models are also
  scored on test, as a check made after the size hypothesis came from test
  errors, not as an unbiased estimate.

**Amendment** (dated 2026-12-02, written into the protocol after pilot 1 and
before any run of pilot 2; section 37 explains it): random weights get a second
pilot with the exact ImageNet recipe. Pilot 1 stays on record.

Training time: pilot 1 and pilot 2, 39 min each; NEU runs, 15 min;
cross-validation, 2.3 h over two sessions (2.8 min per run at 256 px, 11.1 min
at 512 px); test evaluation, 3 min. A session that continues a stage first
retrains a finished run for three epochs; the second cross-validation session
did, and reproduced every logged value.

## 37. Random weights: two pilots, both failed (validation only)

| Budget | Pilot 1 AP, seeds 0 / 1 | Pilot 1 wrong images | Pilot 2 AP, seeds 0 / 1 | Pilot 2 wrong images | Pilot 2 final training loss |
|---|---|---|---|---|---|
| 30 epochs | 0.251 / 0.146 | 192 / 209 | 0.265 / 0.437 | 191 / 159 | 0.323 / 0.276 |
| 60 epochs | 0.242 / 0.251 | 192 / 192 | 0.698 / 0.384 | 132 / 213 | 0.111 / 0.095 |
| 120 epochs | 0.382 / 0.247 | 177 / 192 | 0.638 / 0.471 | 142 / 180 | 0.015 / 0.004 |
| ImageNet weights, 30 epochs (reference) | 0.998 (five seeds) | 4.0 | | | 0.0017 to 0.0035 |

Wrong images are out of 1,610 validation images, 209 of them defective; AP is
average precision, where a random ranking scores 0.130.

**Pilot 1** (every layer at learning rate 1e-3) **failed every budget: an
optimization failure.**
* The training loss stayed at 0.32 to 0.39, next to 0.386, the loss of a model
  that knows only that 13 percent of the images are defective.
* The runs predicted "normal" for every validation image in 7 to 52 of their
  epochs (up to 18 in a row), with swings to 101 to 471 false alarms in
  between.
* The final models find the 17 defective validation images of class 6 and
  nothing else (one run finds nothing; one also finds 16 of class 9). Class 6
  is also the one class that all three LBP + GLCM classifiers of Phase 4-3
  found completely (17 of 17): its defects change the statistics of the
  whole image.
* The one run that improved late (120 epochs, seed 0: AP 0.267 to 0.382) did
  so in its last 12 epochs, when the decaying learning rate had fallen below
  1e-4.

**Why the amendment.** The design changed two things at once: random weights
learned at 1e-3 in every layer, the pretrained arms at 1e-4 in the backbone.
Pilot 1 could not tell "no pretraining" from "too high a learning rate". Pilot
2 trains random weights with the exact ImageNet recipe (backbone 1e-4, new
head 1e-3), so only the starting weights differ.

**Pilot 2 failed too, for a different reason: it does not generalize.**
* Optimization now works: the training loss falls to 0.004 and 0.015 at 120
  epochs, close to the ImageNet runs' 0.002 to 0.004. The network fits its
  6,440 training images.
* Validation AP stops rising after about 40 to 60 epochs at 0.38 to 0.70, and
  the two seeds differ widely.
* By the rule, a budget fails if any seed is below AP 0.5, and every budget
  has one. The mean AP of 60 and 120 epochs (0.541, 0.554) is above 0.5; the
  rule looks at every seed because a model that works for one seed and not
  the other is not a method.

**Conclusion.** With the same network, recipe and data, random weights reach a
validation AP of about 0.55, against 0.998 from ImageNet. Random weights can
memorize the training set, so the gap is generalization, not capacity: the
pretrained features are what make 6,440 images enough. Random weights have no
main runs, as the rule says.

![Pilot 1: random weights, every layer at 1e-3](figures/gen_scratch_pilot_curves.png)

![Pilot 2: random weights with the ImageNet recipe](figures/gen_scratch_pilot2_curves.png)

## 38. NEU weights and linear probes (validation only)

Five seeds from the NEU checkpoint, 30 epochs, against the Phase 4-3 ImageNet
runs:

| Starting weights | BER at 0.5 | AP | Wrong images per seed (of 1,610) | AP after epoch 1 |
|---|---|---|---|---|
| ImageNet (Phase 4-3) | 0.0092 +- 0.0032 | 0.9979 +- 0.0014 | 4, 3, 2, 6, 5 (mean 4.0) | 0.791 (0.764 to 0.819) |
| NEU (ImageNet, then NEU) | 0.0096 +- 0.0024 | 0.9982 +- 0.0013 | 3, 5, 3, 4, 5 (mean 4.0) | 0.848 (0.736 to 0.892) |

The NEU weights start faster (higher AP after one epoch) but the two meet by
epoch 2 to 3 and end the same.

**Linear probes** ask what each starting point offers before any training on
DAGM: the network is frozen, and a logistic regression is fitted on its 512
pooled features of the training images. C is chosen by 5-fold cross-validation
on the training split. The grid was widened once, from 100 to 1e4, because
the NEU probe chose 100, the edge; that choice used training data only.

| Frozen features | C | CV balanced accuracy | Validation AP | Validation ROC-AUC |
|---|---|---|---|---|
| Random | 1 | 0.505 | 0.147 | 0.523 |
| ImageNet | 10 | 0.699 | **0.586** | **0.830** |
| NEU | 1,000 | 0.641 | 0.473 | 0.778 |

* **Random features carry nothing a linear model can use** (AP 0.147 against
  0.130 for a random ranking).
* **Frozen, ImageNet features are better for DAGM than NEU features.**
  Fine-tuning on six steel classes specialized the features and lost some of
  the general texture information DAGM needs.
* **Full fine-tuning erases the difference** within two or three epochs. On
  DAGM, NEU weights are a different starting point, not a better one.

![Starting weights: ImageNet and NEU, five seeds each](figures/gen_init_curves.png)

## 39. Input size: 5-fold cross-validation of the Train side

The official Train side (8,050 images, 1,046 defective) is split into five
folds of 1,610 images, stratified by class and defect flag
(`data/splits/dagm_train_cv5.json`). Each fold is held out once, so each model
trains on 6,440 images, the size of the Phase 4-3 training set. Each image is
predicted once per seed and size by a model that never saw it.

**Not overfitting.** The training loss falls to 0.001 to 0.004 at 256 px and to
0.0001 to 0.0026 at 512 px. The models fit their training folds almost
perfectly, yet the held-out folds keep improving:
* averaged over epochs 21 to 30, held-out errors are lower than over epochs 5
  to 10 in 19 of the 20 runs (equal in one);
* the held-out loss is lower at epoch 30 than at epoch 5 in 19 of the 20 runs.

At 512 px the held-out loss of 6 runs ends 3.5 to 6.5 times above its minimum
while the ranking stays perfect. That is overconfidence on the few images still
missed, not lost accuracy.

**Out-of-fold result** (final weights, threshold 0.5, all 8,050 images):

| Seed | Size | AP | BER | Wrong images | Missed in classes 5 and 8 (of 220) |
|---|---|---|---|---|---|
| 0 | 256 | 0.9966 | 0.0076 | 16 | 11 |
| 0 | 512 | 1.0000 | 0.0038 | 8 | 3 |
| 1 | 256 | 0.9973 | 0.0076 | 16 | 11 |
| 1 | 512 | 1.0000 | 0.0014 | 3 | 1 |

**The hypothesis is supported.**

| Seed | Classes 5 and 8: missed only at 256 px | missed only at 512 px | exact McNemar p | All images: p |
|---|---|---|---|---|
| 0 | 10 | 2 | 0.039 | 0.077 |
| 1 | 11 | 1 | 0.0063 | 0.0023 |

* **Class 8: a resolution effect.** Both seeds miss the same 6 class 8 images
  at 256 px, and find all 6 at 512 px. Their labels cover 0.06 to 0.10 percent
  of the image, the smallest in the data (only about 4 percent of defective
  images have labels under 0.2 percent). Averaging 2 x 2 pixels into one
  loses them.
* **Class 5 improves less, and not for size:** 5 misses become 3 (seed 0) and
  1 (seed 1). Its missed defects have labels of 0.8 to 3 percent of the
  image, not small, so the class 5 gain is not a small-defect effect.
* **512 px is not better everywhere.**
  * Class 4: seed 0 misses 4 at 512 px against 2 at 256 px.
  * Class 2: seed 1 misses 1 at 512 px against none.
  * All images: seed 0's gain (16 to 8 wrong) is not significant
    (p = 0.077); seed 1's is.
  * Seed 0's p = 0.039 is just under 0.05; requiring both seeds is what makes
    the result hold.
* **No false alarms** at either size in either seed (0 of 7,004 normal
  images). Every error is a missed defect.
* **At 512 px most misses are the threshold, not the ranking.** In 9 of the
  10 folds at 512 px, every defective image scores above every normal one
  (ROC-AUC exactly 1), and 9 misses at 0.5 still lie inside those folds. At
  256 px, one fold ranks perfectly.
* **Cost:** 512 px takes four times as long per run (11.1 against 2.8 min)
  and 4.3 against 1.3 GB of GPU memory.

![Held-out curves of the 20 cross-validation runs](figures/gen_cv_curves.png)

![Missed defects per class, out of fold](figures/gen_cv_per_class.png)

![The same images at 256 and 512 px: classes 5 and 8, and the size of missed defects](figures/gen_cv_paired.png)

## 40. Test result (evaluated once)

Thresholds from validation by the Phase 4-3 rule were written before any test
image was read:
* NEU final weights: 0.40 (best checkpoint 0.50);
* ImageNet: its Phase 4-3 0.35;
* probes: random 0.05, ImageNet 0.40, NEU 0.45.

The Phase 4-3 ImageNet runs reproduced their saved test probabilities bit for
bit.

**Starting weights** (five seeds, mean +- standard deviation):

| Starting weights | AP | ROC-AUC | BER at 0.5 | BER at the validation threshold | Wrong images at 0.5 (of 8,050) | Sensitivity | Best checkpoint: BER |
|---|---|---|---|---|---|---|---|
| ImageNet (Phase 4-3) | 0.9961 +- 0.0010 | 0.9987 | 0.0107 +- 0.0014 | 0.0100 +- 0.0013 (0.35) | 22.8 | 0.979 | 0.0121 +- 0.0020 |
| NEU | 0.9972 +- 0.0004 | 0.9991 | 0.0095 +- 0.0010 | 0.0089 +- 0.0007 (0.40) | 20.4 | 0.981 | 0.0115 +- 0.0037 |
| Random | failed both pilots (validation AP about 0.55 at best) | | | | | | |

* **NEU against ImageNet: no significant difference.** Welch's t-test gives
  BER at 0.5: -0.0011, p = 0.18; at the validation thresholds: -0.0011,
  p = 0.16; AP: +0.0011, p = 0.056. The seeds overlap (wrong images 18, 20,
  23, 19, 22 against 20, 20, 22, 27, 25). Validation said the same.
* **The starting weights do not change where the errors are.** Classes 5 and
  8 hold 16.4 missed defects per seed with NEU weights and 16.0 with ImageNet.
  13 defective images are missed by all five NEU seeds, 10 of them among the
  11 that all five ImageNet seeds miss.
* **The validation threshold transferred again:** 0.40 removed 0 to 3 errors
  per NEU seed and added no false alarm.
* **The best checkpoint was worse on test again** (25.2 against 20.4 wrong
  images; seed 3: 39 against 19), the third time in this project.

**Linear probes on test** (prior 0.131):

| Frozen features | AP | ROC-AUC | BER at its threshold |
|---|---|---|---|
| Random | 0.140 | 0.518 | 0.488 (0.05: flags 86 percent of normal images) |
| ImageNet | **0.546** | **0.812** | 0.297 (0.40) |
| NEU | 0.445 | 0.764 | 0.361 (0.45) |

Same order and similar values as on validation.

**Input size, checked after the fact.** The ten fold models of each size,
each trained on 6,440 Train-side images, scored on the test set:

| Size | AP | BER at 0.5 | Wrong images per model (range) | Missed in classes 5 and 8 per model | False alarms, all 10 models |
|---|---|---|---|---|---|
| 256 | 0.9972 +- 0.0007 | 0.0097 +- 0.0021 | 20.6 (13 to 26) | 14.9 (10 to 19) | 2 |
| 512 | **0.9999 +- 0.0002** | **0.0018 +- 0.0007** | **3.8 (1 to 6)** | **1.2 (0 to 3)** | 1 |

* **The 256 px fold models reproduce Phase 4-3:** 20.6 wrong images against
  22.8, trained on different Train-side subsets of the same size. The Phase
  4-3 result was not a lucky split.
* **512 px makes five times fewer errors on test,** and every 512 px model
  misses fewer class 5 and 8 defects than every 256 px model (at most 3
  against at least 10).
* **The hardest images are found at 512 px.**
  * 11 defective test images are missed by all ten 256 px models; 10 of them
    are among the 11 that all five Phase 4-3 seeds miss.
  * No image is missed by all ten 512 px models.
  * Of the 11 images every Phase 4-3 seed misses, 8 are found by all ten
    512 px models.
  * The 4 images still missed by at least five 512 px models are in classes
    2, 2, 8 and 10.
* **Class 4 is again slightly worse at 512 px** (0.5 against 0.2 misses per
  model), as in cross-validation.
* **Not an unbiased estimate.** Classes 5 and 8 were chosen from the Phase 4-3
  test errors, so this test result cannot confirm the choice of classes. The
  confirmatory evidence is the cross-validation of section 39, which never
  used the test set. But the size was not chosen on test, the fold models
  were trained before the test set was read, and the drop covers all classes
  (20.6 to 3.8 wrong images).

The Phase 4-3 model stays as declared (256 px); its reported test result does
not change. For later use (the app, Phase 4-5), the cross-validation evidence,
made without the test set, favours 512 px at four times the compute.

![Starting weights on test: balanced error and AP per seed, misses per class, probes](figures/gen_init_test.png)

![Input size on test: the fold models per class](figures/gen_cv_test.png)

## 41. Phase 4-4 limitations

* **Random weights failed with two recipes.** Other remedies (a longer
  warm-up, stronger augmentation, a different normalization or optimizer, or
  more data) were not tried. "Pretraining is needed" holds for this network,
  recipe and data size, not in general.
* **One source of NEU weights.** NEU differs from ImageNet by one extra
  fine-tuning stage on 1,800 small steel images; a larger or closer source
  might help. The linear probe is one linear model on pooled features: it
  measures what is linearly available, not what fine-tuning can reach.
* **Two seeds per size.** The class 5 effect is weak in seed 0, class 4 got
  worse at 512 px in one seed, and seed 0's p = 0.039 is near the limit.
* **The test check of input size is post hoc,** as section 40 says.
* **DAGM is synthetic and its labels are coarse ellipses,** so defect sizes
  are upper bounds, and no real-surface test was part of this study.

## 42. Phase 4-5: the models behind the app

The app (`app/streamlit_app.py`) has one tab per question: NEU (which
defect), KolektorSDD (where is the defect) and DAGM (is there a defect). The
NEU tab uses every trained NEU model. For KolektorSDD and DAGM it uses one
model each, chosen by reasons fixed before the export that use no test result
(`configs/app.yaml`, `scripts/app_models.py`).

**DAGM detector: the Phase 4-3 pilot ResNet-18 at 512 px, seed 0, final
weights.**
* Why 512 px: the Phase 4-4 cross-validation (section 39) favoured it without
  the test set; on a CPU it costs 34 ms per image against 9 ms at 256 px
  (2.5 against 2.0 ms on the GPU), so the four-fold training cost hardly
  matters for one upload.
* Why this model: it was trained on the Phase 4-3 training split and checked
  on validation, and it had never been scored on test. Seed 0 is the
  project's first seed; seed 1 made 2 fewer validation errors, a difference
  too small to choose by.
* It reproduced its logged validation numbers exactly. The app runs it in
  float32 instead of the training's bfloat16: probabilities differ by at most
  0.012, and no decision at 0.5 changes (0 of 1,610).

**Threshold: 0.05,** by the Phase 4-3 rule on this model's own validation
predictions. Its validation AP is 1.0; its 2 misses at 0.5 lie at low
probabilities, so 0.05 reaches F1 1.000 against 0.9952 at 0.5, beyond the
0.002 tie. Two images is thin evidence (on KolektorSDD, a threshold chosen on 6
defective images did not transfer), so it was checked on far more data
without the test set: the 8,050 out-of-fold predictions of the 512 px models
in section 39.

| Out of fold, 512 px | Missed at 0.5 | False alarms at 0.5 | Missed at 0.05 | False alarms at 0.05 |
|---|---|---|---|---|
| Seed 0 | 8 | 0 | 1 | 0 |
| Seed 1 | 3 | 0 | 1 | 0 |

No normal image of those 8,050 got a probability above 0.013: the 512 px
models put normal textures near 0 and most defects far above, so a low
threshold costs almost no false alarms on DAGM.

**Test check (once, afterwards; nothing chosen from it):**

| DAGM model | AP | ROC-AUC | BER | Wrong test images (of 8,050) | Missed (of 1,054) | False alarms |
|---|---|---|---|---|---|---|
| App detector, 512 px, threshold 0.05 | 0.9998 | 0.9999 | 0.0014 | **3** | 3 | 0 |
| App detector at 0.5 | | | | 5 | | |
| Phase 4-3 reported model, 256 px, 0.35 (mean of 5 seeds) | 0.9961 | 0.9987 | 0.0100 | 21.8 | | |

The threshold transferred (2 fewer misses, no false alarm). The Phase 4-3
result stays as reported; the app model is a later, separate choice.

**KolektorSDD segmenter: the Phase 4-2 U-Net of fold 2, seed 0,
best-validation weights (the Phase 4-2 primary), threshold 0.5.**
* Why fold 2: each fold's model saw a different part of the data, and fold 2
  trained on the most images (216, against 192 and 208). Choosing the fold
  with the best test Dice would have been choosing on test.
* Threshold 0.5 is fold 2's own validation threshold by the Phase 4-2 rule.
* It reproduced its logged validation counts exactly; in float32 its
  validation Dice is 0.7921 against 0.7923, with the same 2 false-alarm
  images.
* Its test result is the one Phase 4-2 measured: Dice 0.760, and 5 of 98
  normal test images with a false detection.

**What the app says besides the answer:**
* **Seen check:** uploads are decoded exactly as the training code decodes
  files, and an index of 16,483 KolektorSDD and DAGM images (SHA-256 of shape
  and pixels) tells whether the upload is a training, validation or test
  image of that model, and shows its annotation when it is one.
* **Input warnings:** an image size other than the dataset's (DAGM is resized
  by area; the U-Net never resizes), and brightness or contrast outside the
  model's training images.
* **NEU fixes from the Phase 3 review:**
  * Non-square uploads are cropped to their centred square by default instead
    of stretched; a switch restores the resize, with a warning.
  * A confidence is never shown as 100 percent (section 43: float32 rounds a
    very confident network output to exactly 1).
  * The model comparison says how many models agree. Over the 271 NEU
    validation images, all 20 models agree on 76.8 percent, and on 95 percent
    of images at least 80 percent of them agree. Below that, the app warns
    that the image is probably unlike the NEU training data.

## 43. Phase 4-5: aligning the width of KolektorSDD uploads

**What happened.** A steel-strip photo from the web, 363 x 256, uploaded to
the KolektorSDD tab, came back with a "defect" along its whole right edge:
3,281 pixels, highest probability 0.9999. Flipping the image left to right
left the strip on the right, so it followed the image edge, not its content.

**Why.** The U-Net halves the image four times, so it sees it on a 16 px
grid, and the network is not shift-invariant on that grid: the same content
looks different to it at a different position within a grid cell. Every
training image was 500 px wide, so the boundary between image and padding
always fell 4 px into a cell (500 mod 16 = 4). An image of another width puts
that boundary somewhere the model has never seen it. Heights vary from 1,235
to 1,285 px, so training covered every position vertically, and the bottom
edge is never a problem.

**The fix:** up to 15 columns are reflected onto the right of the upload, so
its right edge lands where the training images ended; the output is cropped
back to the upload's size. A 500 px wide image is unchanged.

**Evidence** (`scripts/app_kolektor_alignment.py`): it uses crops of fold 2
validation images, the exported model's own validation fold, and no test
image. A crop counts as a false alarm when it comes from a normal image and
any of its pixels is marked.

![Width alignment](figures/app_kolektor_alignment.png)

| Width scan, 300 px high, 48 normal crops per width | Widths 10 to 14 mod 16 | Width 4 mod 16 (training) | Other widths |
|---|---|---|---|
| Before: crops with a false detection | 29, 48, 48, 48, 37 | 0 | 0 to 14 |
| Aligned | 0 or 1 | 0 | 0 to 2 |

| Crop size (height x width) | Width mod 16 | Before: false alarms / Dice | Aligned: false alarms / Dice |
|---|---|---|---|
| 256 x 363 (the upload's size) | 11 | 144 of 144 / 0.366 | 1 of 144 / 0.811 |
| 300 x 300 | 12 | 144 of 144 / 0.225 | 2 of 144 / 0.798 |
| 1,235 x 333 | 13 | 144 of 144 / 0.080 | 6 of 144 / 0.786 |
| 200 x 200 | 8 | 1 of 144 / 0.803 | 3 of 144 / 0.804 |
| 512 x 256 | 0 | 4 of 144 / 0.785 | 6 of 144 / 0.790 |
| 800 x 400 | 0 | 3 of 144 / 0.780 | 4 of 144 / 0.785 |
| 1,235 x 256 | 0 | 4 of 144 / 0.779 | 5 of 144 / 0.782 |

* Even full-height crops fail at a bad width (1,235 x 333). So the cause is
  the position of the edge on the grid, not too little context around it.
* On the four sizes that were already fine, alignment costs 6 false-alarm
  crops in 576 (18 against 12) and raises Dice slightly in all four. This
  small cost buys one rule that works at every width, where widths 10 to 14
  mod 16 used to fail almost always.
* On the 55 native validation images the output is identical with and without
  alignment, so the Phase 4-2 numbers and the export checks of section 42
  still hold.

**On the upload itself:** the right-edge strip is gone. 345 pixels at the
bottom right remain, highest probability 0.875. That photo is darker than any
KolektorSDD training image (brightness 139 against 148 to 206; the app warns),
so this is the model meeting an image unlike its data, not a placement
artifact.

**The same upload in the other tabs** also shows what a closed-set model
does with a foreign image:
* The DAGM detector says defective with probability above 0.9999, and
  warns that the image was resized.
* The NEU models split six ways: 6 of 20 say patches, so the
  model-agreement warning fires.
* Five NEU models gave a probability of exactly 1: the decision tree, the
  k-nearest neighbours and three CNNs. Two more were within 0.00002 of 1, and
  the comparison table printed them all as 1.0000. It now uses the same
  percentage format as the single-model view.
* A second upload (a 256 x 256 steel photo with a large flaw) got "100.0%"
  from the DAGM detector. Its two logits were -17.4 and 18.6: the exact
  probability is 1 minus 2e-16, which float32 stores as 1. A softmax or
  sigmoid output never reaches 1, so the app now shows anything from 0.99999
  up as "above 99.999%". That is also true for the tree and neighbour votes of
  exactly 1.

## 44. Phase 4-6: the HTTP API and continuous integration

**Why an API.** The Streamlit app is for a person who uploads an image and
looks at the result. On a production line, camera software sends each image
to a service and needs the answer as data. `app/api.py` (FastAPI, served by
Uvicorn) gives the same three answers as JSON: `POST /neu/classify`,
`POST /kolektor/segment` and `POST /dagm/detect`. `GET /health` and
`GET /models` report which models are present, with their provenance,
thresholds and test results, and `/docs` is an interactive page to try
every endpoint.

**One implementation for both front ends.** The app's own logic moved into
`src/idefect/inference/service.py`: decoding uploads, the NEU centre crop and
its warnings, the model comparison, the seen-image messages, and reading the
annotation of a dataset image. The app and the API both call it, and a test
drives both with the same uploads and requires the same verdicts, displayed
numbers, warnings and seen messages.

**Decisions, from measurements on this laptop.**

The raw probability grid is not sent; the mask and an optional 8-bit
probability map are sent as PNG:

| Response for a native KolektorSDD image (1,263 x 500) | Size |
|---|---|
| JSON list of the float probabilities | 14,247 KB |
| JSON list rounded to 4 decimals | 4,795 KB |
| float16 binary, base64 | 1,645 KB |
| 8-bit probability PNG, base64 | 4 to 9 KB |
| mask PNG, base64 (always sent) | 3 to 4 KB |

* Building the float JSON took 220 ms on the server and parsing it 104 ms on
  the client, against 37 ms for the U-Net itself on the GPU.
* The decision (above the threshold or not) is made on the server at full
  precision either way. The 8-bit map gives the probabilities in steps of
  1/255 for a client that wants its own threshold.

Grad-CAM is off by default:

| Model (library call) | Without Grad-CAM | With Grad-CAM | Times slower |
|---|---|---|---|
| DAGM ResNet-18, 512 px, CPU | 32 ms | 120 ms | 3.8 |
| DAGM ResNet-18, 512 px, GPU | 11 ms | 20 ms | 1.8 |
| NEU ResNet-18, CPU (as the app runs it) | 6 ms | 29 ms | 4.9 |

It explains a result to a person; a machine on a line does not need it for
every image, and on a CPU it makes each request 4 to 5 times slower.

**One model call at a time.** FastAPI serves requests on several threads.
Grad-CAM attaches hooks to a shared network, so two requests must not run
inside it together. With the lock removed, concurrent Grad-CAM requests
crashed (`RuntimeError: can't retain_grad on Tensor that has
requires_grad=False`). With it, they return exactly the sequential answers, and
a test checks this. One laptop GPU or CPU gains little from running two
model calls at once.

**Over HTTP** (Uvicorn on this laptop, GPU, after each model's first call):

| Request | Time | Response |
|---|---|---|
| `/kolektor/segment`, native image | 38 ms | 4,150 bytes (7,680 with the probability map) |
| `/dagm/detect` | 6 ms | 531 bytes |
| `/dagm/detect` with Grad-CAM | 16 to 18 ms | 2,001 bytes |
| `/neu/classify`, one model | 12 ms | |
| `/neu/classify`, one model with Grad-CAM | 38 to 45 ms | |
| `/neu/classify`, all 20 models compared | 0.26 to 0.28 s | |

* The first call to each model loads it: 1.5 s for the DAGM detector, and
  3.2 s for the first KolektorSDD request, which also loads the index of
  16,483 dataset images.
* On a CPU the U-Net takes about 0.6 s per image, and as much for a small
  upload as for a native one. It always runs on at least the 1,296 x 512
  training canvas, as in training.

**What the API refuses, and how:**
* an unreadable or empty file: 400;
* a missing form field: 422;
* Grad-CAM asked of a classical NEU model: 422;
* an unknown NEU model name: 404, with the list of available models;
* a file over 20 MB or an image side over 4,096 px: 413 (since the final audit,
  section 46, the side is read from the file header before decoding);
* a model that has not been exported: 503, naming the script that exports it.

The NEU near-duplicate copy check of the app is not offered: it needs the
NEU dataset and takes seconds per image.

**Continuous integration** (`.github/workflows/tests.yml`). On every push
and pull request, a fresh GitHub machine (Ubuntu, no GPU) takes these steps:

1. Checks out the commit.
2. Installs CPU-only PyTorch, then `requirements.txt`, on Python 3.10 (the
   oldest version `pyproject.toml` allows) and on 3.12.
3. Checks that every package imports.
4. Runs the whole suite with skip reasons printed.

Setting it up found two gaps that local runs could not show:
* `xgboost` was missing from `requirements.txt`, although a trained NEU
  model needs it to load. A fresh install could not have opened that model.
  The API packages (`fastapi`, `uvicorn`, `python-multipart`, and `httpx2`
  and `httpx` for the tests) are now listed too.
* Several tests skip themselves when a package such as `streamlit` or
  `torch` is missing (`pytest.importorskip`). On a machine without it they
  would be skipped, not failed, and the run would still look green. The
  explicit import step makes a missing package fail the run.

The suite needs neither the datasets nor the trained models. On a clean
copy of the repository (no `data/raw`, no `experiments/results` or
`experiments/app`) and with an empty PyTorch weights cache, all tests passed
and nothing was downloaded. The tests use synthetic images, tiny NEU models
trained on them, and randomly initialised DAGM and KolektorSDD networks. They
therefore check the code paths, not the accuracy of the real models. Those
checks need the datasets and the trained models, so they stay local:
`scripts/app_models.py` (each app model reproduces its logged validation
numbers) and `scripts/app_kolektor_alignment.py`.

**Checked before the first push.** A script on this laptop ran the
workflow's own `run:` commands, read from `tests.yml`. Each run used a fresh
virtual environment for Python 3.10 and for 3.12, on a copy of only the files
git tracks: no datasets, no trained models, and an empty weights cache.
Both passed, each with 248 tests passed and 1 skipped (the GPU-only test),
and no weights were downloaded.

* pip chose newer libraries than the development environment: PyTorch
  2.15.0 on Python 3.12 and 2.14.1 on 3.10, FastAPI 0.165, NumPy 2.5 and
  OpenCV 5.1. So the two Python versions also test two PyTorch releases.
* The only warning was Starlette's notice that its test client should move
  from `httpx` to its successor `httpx2`. With `httpx2` installed the warning
  is gone and the tests pass on both versions, so both packages are listed.
  Starlette uses `httpx2` when it is present, and older Starlette releases
  allowed by the version bounds still need `httpx`.

**On GitHub.** The first run after the push passed on both versions (the
Python 3.10 job took 2 min 52 s, of which 1 min 34 s were the tests).

## 45. Phase 4-7: the Docker image

**Why.** The API and the app ran on this laptop's development environment.
A Docker image packs the code, Python and every library into one unit that
starts the same way on any machine with Docker: `docker compose up --build`
serves the API on port 8000 and the app on port 8501.

**What is in the image, and what is not.** One image (`Dockerfile`) holds
the code and its libraries; `docker-compose.yml` starts it twice, once per
front end. The trained models and the datasets are not in it: they are
mounted read-only from the project folder at run time.

* They are not in git, so an image that contained them could not be built
  from a fresh clone or in continuous integration.
* KolektorSDD is licensed for non-commercial use with share-alike
  (CC BY-NC-SA). Weights trained on it, inside an image pushed to a registry,
  would travel with it.
* A retrained model needs no rebuild, and read-only mounts mean the services
  cannot change them.
* `.dockerignore` keeps the datasets, the models, `.git` and the local notes
  out of the build context, so nothing private is sent to the build either.

The image is CPU-only (Python 3.12.12 on Debian slim) and runs as a user
without root rights. The services answer in milliseconds on a CPU, except
the U-Net (about 0.7 s), and a CPU image runs on any server and in CI. A GPU
image was not built.

**Size: one dependency was a GPU library.** The first build was 3.33 GB.
On Linux the `xgboost` package also installs NVIDIA's NCCL (205 MB), a GPU
communication library a CPU image never uses. The image installs
`xgboost-cpu` instead (the same Python module), and CI checks that no NVIDIA
package is present. Size: 2.80 GB, of which PyTorch is 0.81 GB.

**Library versions: the image uses the versions that trained the models.**
`requirements.txt` gives lower bounds, so the first build installed the
newest releases. Loading the NEU models in that image warned seven times
(one per estimator type) that scikit-learn estimators saved with 1.8.0 were
being read by 1.9.1, which "might lead to breaking code or invalid results",
and XGBoost warned likewise for its model. On the 35 uploads below the answers
were still identical, but nothing would hold a later build to that.

Every NEU metrics file records its training environment, so the rule was
clear: `docker/constraints.txt` pins

* the libraries that read the saved models or compute their inputs to the
  training versions: Python 3.12.12, NumPy 2.4.3, scikit-learn 1.8.0,
  scikit-image 0.26.0, OpenCV 4.13.0 (and XGBoost 3.2.0, joblib, SciPy and
  Pillow of the same environment);
* every other package to the exact set the image was verified with.

PyTorch is the exception: the models were trained with a CUDA development
build (2.12.0.dev) that has no CPU wheel. The image has PyTorch 2.15.0 CPU,
which is safe because saved weights are plain tensors (and the check below
compares every answer). With the pins, the image loads every model without
a version warning, and `pip check` finds no conflicts. Final size: 2.77 GB on
disk, 624 MB compressed (what a registry would transfer).
`GET /health` now reports the library versions, with the same keys as the
metrics files.

**Two XGBoost notices remain, and they are expected.** The XGBoost model was
trained on the GPU (`xgb_device: "auto"` in `configs/neu_baseline.yaml`), so
its saved settings say `device="cuda"`. Loading it on a machine without a GPU
prints two notices at load time: XGBoost changes the device from GPU to CPU
and the tree updater from `grow_gpu_hist` to `grow_quantile_histmaker`. The
updater is used only for training, and the trees are fixed, so prediction is
unaffected. The check below confirms it: the model comparison on all 7 NEU
uploads includes the XGBoost model, and its predictions and confidences in
the container (CPU) equal those on this machine exactly. They are notices about
the hardware, not about versions, and the other five models load with no
warning at all. They are left visible in the logs, not hidden.

**Checks** (installing the libraries takes about 3 minutes of each build):

| Check | Result |
|---|---|
| Test suite inside the image, no network | 248 passed, 8 skipped (the GPU test and the 7 checks of the Docker files, which are not inside the image), 64 s |
| `docker compose up` until both services report healthy | 7 s |
| Versions in the container against the training environment (`scripts/docker_check.py`) | equal for Python, NumPy, scikit-learn, scikit-image and OpenCV |
| Same uploads to the container and to the API on this machine's CPU (`scripts/docker_check.py`) | 35 uploads, every field identical: verdicts, counts, warnings, messages, every probability, mask, map and Grad-CAM pixel |
| The Streamlit app in the container, with real uploads in all three tabs | same answers as outside; the NEU copy check works from the read-only mounts |

The 35 uploads are held-out test images only: one NEU image per class (all
20 models compared, and Grad-CAM), three defective and three normal
KolektorSDD images (with the probability map), one defective and one normal
DAGM image per class (with Grad-CAM), and a 363 x 256 crop that is no
dataset image, sent to all three endpoints (non-square warnings, the NEU
centre crop and the KolektorSDD width alignment). Before trusting the
comparison, it was run against a copy of itself (identical) and on planted
differences in a verdict, a warning, a probability and one mask pixel (all
four caught).

**CPU against GPU: one pixel.** On the KolektorSDD test image `kos05/Part5`
the app in the container reported 2,415 defect pixels, the API on this
laptop's GPU (section 44) 2,414. The CPU and GPU paths differ by at most
0.00044 in probability over the image, and one pixel lies between them and
the threshold: 0.50017 on the CPU, 0.49997 on the GPU. Floating-point sums
run in a different order on the two devices; the container agrees bit for
bit with this machine's CPU path, which is the comparison that tests the
packaging.

**Speed and memory in the container** (CPU, this laptop):

| Request | First call (loads the model) | Afterwards |
|---|---|---|
| `/dagm/detect` | 1.09 s | 36 ms (127 ms with Grad-CAM) |
| `/kolektor/segment` | 0.73 s | 0.69 s |
| `/neu/classify`, one model | 0.11 s | 11 ms |
| `/neu/classify`, all 20 models | 1.26 s | 0.30 s |

With every model loaded, the API container uses 891 MB of memory.

**Continuous integration.** A second job in `.github/workflows/tests.yml`
builds the image from a fresh checkout on every push, checks that every
package imports and that no NVIDIA package is installed, runs the test suite
inside the image without network, starts both services and checks that they
answer (without models, as a fresh deployment starts). `tests/test_docker.py`
checks the files themselves: the build context leaves out the data, the
models and the private files; every requirement is pinned exactly; every
`pip install` uses the pins; the training versions are kept; and the compose
file mounts the models read-only.

**Limitations.** The checks on the real models (`scripts/docker_check.py`)
need the datasets and the models, so they run locally, not in CI. The image
was built and run on this laptop (Docker Desktop on WSL 2) and in CI on
Ubuntu, not on a production server. Pinning trades automatic library updates
for reproducibility: a new version enters only after the tests in the image
and `scripts/docker_check.py` pass with it.


**On GitHub.** The first run with the Docker job passed: both test jobs and
the image job (3 min 38 s, the longest of the three).

## 46. Phase 4-8: final audit of the repository

Before the project was closed, every file in the repository was checked
again: the code, the configs, the tests, the notebooks, every document and
every number in them. Nothing was retrained; every check reads the saved
results.

**How.**
* *Project rules*, on all 283 tracked files and all 23 earlier commits: no tool or
  assistant names, no long dashes, no attribution lines, no personal paths or
  secrets.
* *Code*: static analysis (pyflakes) of `src/`, `app/`, `scripts/` and
  `tests/`; a search for functions that nothing calls; a read of the app, the
  API and the shared inference code; and the upload paths probed with files
  the tests did not cover.
* *Leakage*, re-read in the code: scalers live inside the cross-validated
  pipelines; feature extractors have no fitted state; CNN checkpoints, U-Net
  and DAGM thresholds and every hyperparameter are chosen on validation or by
  cross-validation of the training split; each test evaluation writes its
  thresholds before reading a test image.
* *Numbers*: each table was regenerated from the saved results at full
  precision and compared cell by cell: sections 4, 5 (per-class F1
  included), 9, 14, 15, 17, 18, 25, 26, 27, 34, 39 and 40, the README results
  table, and the counts in the README, `docs/dataset_notes.md` and
  `data/README.md` (near-duplicate groups and pairs, manifests, image counts).
  The ratios and claims in the text around them were re-derived (for example
  "about 7 times faster", "0 to 3 errors removed per seed", the McNemar and
  Welch p-values).
* *Figures and links*: every image and file link in the documents resolves;
  each of the 85 published figures is byte-identical to the file its script
  wrote.

**Found and fixed.**

| What | Fix |
|---|---|
| A small file can hold a huge image (a 240 KB PNG of 15,000 x 15,000 pixels). The API decoded it before checking its size: up to 4,096 px it answered correctly, a 10,000 px image was decoded in full (100 million pixels) before the 413; at 15,000 px the NEU endpoint returned 500 (Pillow's decompression-bomb error) and the other two decoded 225 million pixels before refusing; at 40,000 px every endpoint returned 500. The Streamlit app had no size check at all. | The size is read from the file header before any pixel is decoded (`idefect.inference.service.size_problem`), in the API and in the app; decoding errors return 400 instead of 500. Two tests: a 15,000 px PNG gets 413 from every endpoint without being decoded, and the app refuses it in both tabs. |
| Section 34: the random forest's balanced error rate was 0.396; at full precision it is 0.39549, which rounds to 0.395. | Corrected. |
| Descriptions written early in the project: the package docstring and `pyproject.toml` described only NEU classification; so did the README's opening and the methodology's first paragraph and branch diagram. | Rewritten to cover all three datasets, the app, the API and Docker. |
| `scripts/run_all.sh` was described as reproducing "everything"; it reruns the NEU results (Phases 1 to 3). Phase 4 has its own ordered commands in the README. | Corrected in the script, the README and this document's introduction. |
| "One YAML config drives every run": Phase 4 has its own configs. | Corrected in the README and the methodology. |
| Methodology Stage K said XGBoost was pinned to the version in the metrics files (they do not record it) and that PyTorch weights load "in any version". | Restated: XGBoost is pinned to the training environment's version; PyTorch is the one library not pinned, and the Docker check compares every answer. |
| The README's directory tree missed `.dockerignore`, and its comments on `data/`, `training/`, `evaluation/`, `visualization/`, `notebooks/` and `experiments/` still described Phase 2. | Updated. |
| Smaller text errors: section 5 cited section 4 for a test score; section 5 still called the latency comparison "part of Phase 3"; `data/README.md` put the DAGM total on the Test line. | Corrected. |
| Unused imports in seven source files and three test files. | Removed; pyflakes reports nothing in `src/`, `app/` and `tests/`. |
| Docstrings that said unused code was in use (`find_duplicate_groups` "used by the dataset audit"; the Phase 1 decision tree and SVM builders). | Corrected (the code itself is listed below). |

**Checked and correct.** No leakage path was found. Every regenerated table
matched apart from the one digit above, and every figure matched its
source. The project rules hold in every tracked file and commit message.

**Left as they are, deliberately.**
* *Code nothing calls*: `build_decision_tree` and `build_svm` (the untuned
  Phase 1 builders; the grid builds its models in
  `idefect.classical_ml.models`), `find_duplicate_groups`, `lbp_dimension`,
  `lbp_scales`, `descriptor_slices`, `plot_hog` and `plot_sample_grid`. They
  are harmless, and deleting code is a decision for the owner.
* *The untuned Phase 1 settings* in `configs/neu_baseline.yaml`
  (`classical_ml.decision_tree`, `classical_ml.svm`): removing them would
  change the config hash stored with every NEU result.
* *Pilot and timing scripts* (`unet_pilot.py`, `unet_pilot_analysis.py`,
  `unet_checks.py`, `unet_speed_test.py`, `unet_execution_test.py`): they
  produced the evidence for the decisions in sections 21 to 23 and are kept
  with it. The README now lists them with the other U-Net commands.

**Tests after the audit:** 258 passed on this machine (GPU); inside the
rebuilt image without network, 250 passed and 8 skipped (the GPU test and
the 7 checks of the Docker files).
