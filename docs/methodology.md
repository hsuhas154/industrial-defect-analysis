# Methodology

The project compares two families of methods on an industrial dataset (NEU):
*classical computer vision with handcrafted features and classical machine
learning*, and *CNN-based deep learning*. It then localizes defects on
KolektorSDD (Stage F), detects them on DAGM 2007 (Stages G and H), and serves
the trained models (Stages I to K). Each component exists to answer a
specific question. This document explains the design and the reasoning behind
it; results are in [`experiments.md`](experiments.md).

## Two parallel branches

```
NEU → preprocessing → { HOG, LBP, GLCM } → { DT, LogReg, k-NN, SVM, RF, XGBoost } → classification
NEU → preprocessing → custom CNN (Stage D); four more CNNs and ImageNet transfer (Stage E) → classification
```

Both branches use the **same deterministic, group-aware train/validation/test
split**, the same preprocessing configuration and the same metrics, so
differences in the results come from the representation and the classifier,
not from the data.

## Stage A: data ingestion, integrity, leakage control and preprocessing

**Discovery.** `idefect.data.datasets` accepts class sub-folders or the flat
NEU-CLS layout, where the two-letter filename prefix (`Cr`, `In`, `Pa`, `PS`,
`RS`, `Sc`) gives the class.

**Integrity.** `data/neu_cls_manifest.sha256` stores the SHA-256 of every
image. Every run verifies it and refuses to continue if a file is missing,
altered or unexpected (an image viewer that re-saves a file would otherwise
change results silently).

**Auditing.** `idefect.data.stats` reads every image once and checks sizes,
channel counts, data types, unreadable files and class balance.

**Near-duplicate detection** (`idefect.data.duplicates`). Leakage happens when
the same visual content sits on both sides of a split, and NEU-CLS turns out to
be built largely from overlapping crops: most images share an exact region with
at least one other image, often flipped or rotated, and some re-processed
copies exist too. Simple similarity scores cannot separate copies from
look-alikes here, because different crops along one long scratch correlate at
0.998 while a JPEG copy can fall to 0.86. The detector therefore decides on two
pieces of evidence that a different image cannot fake:

* **E1, pixel identity.** At the best alignment over the 8 flips/rotations and
  all shifts, at least 99 percent of the overlapping pixels agree within 2 grey
  levels. Real overlaps agree on 100 percent of pixels; all other pairs never
  exceed 74 percent. To find *every* exact overlap, short horizontal pixel runs
  of each image (and of each flipped/rotated version) are hashed; matching runs
  vote for an alignment, so any shared textured region a few pixels high is
  found.
* **E2, shared background grain.** For re-processed copies (brightness,
  contrast, resampling, mild compression) the fine grain of the steel surface
  away from strong structures is the fingerprint. The overlap is band-passed,
  lines, edges and saturated pixels are masked with a wide margin, and the
  median per-tile normalized cross-correlation is computed over tiles that are
  mostly background. Candidates come from each image's 10 best partners in a
  GPU search of masked cross-correlation over all pairs, shifts and
  transforms. Thresholds were calibrated on NEU: pairs from different classes
  that share no pixels never exceed 0.32 and no pair judged distinct exceeds
  0.385, while pixel-identical pairs (copies by construction) score 1.0 and
  planted re-processed copies down to JPEG quality 50 score 0.54 or more; the
  rule is same at 0.50 or more, human review in [0.40, 0.50), distinct below.

Pairs without enough background to judge and without pixel identity are kept
apart and listed. Human decisions live in `configs/duplicate_review.yaml` and
override the detector. Groups are connected components of the "same" relation
(union-find), so chains of overlapping crops stay together. The method is
covered by tests with planted copies (exact, rotated, flipped, brightened,
JPEG, resampled, overlapping crops) and planted look-alikes (same bright line,
different surface).

**Splitting.** Every group is one indivisible unit, even when its members have
different labels (some inclusion and scratch crops share exact regions).
Units are stratified by majority label, shuffled with a fixed seed and placed
largest first into whichever split is furthest below its target, which keeps
70/15/15 per class while no group spans two splits. The split seed is separate
from the training seed, so all models and all training seeds share one split.

**Preprocessing** (`idefect.data.preprocessing`, all configurable):

* resize to a square input (area interpolation when shrinking, which averages
  pixels instead of dropping them and so avoids aliasing);
* **CLAHE**, contrast-limited adaptive histogram equalisation: histogram
  equalisation applied per tile (8x8 grid) with a clip limit so noise in flat
  regions is not amplified. NEU images have uneven illumination (most darken
  towards one edge), which a single global adjustment cannot correct;
* optional Gaussian or median denoising. Median filtering removes impulse noise
  while preserving edges better than a Gaussian, but both erode fine structure
  such as the crazing network, so denoising is off by default and evaluated in
  the preprocessing ablation;
* optional edge or morphology enhanced input, also off by default and
  evaluated in the ablation: the Sobel gradient magnitude in place of the
  image, or morphological contrast enhancement (image + top-hat - black-hat);
* scaling to [0, 1].

**Classical CV operations** (`idefect.data.cv_ops`): Sobel gradient
magnitude and the Laplacian (first and second derivative edges), Canny
(gradient, non-maximum suppression, hysteresis thresholds set from the median
intensity), morphology (opening and closing to remove small specks or fill
gaps; top-hat and black-hat to isolate small bright and dark details such as
inclusions and pits), Otsu thresholding and intensity histograms. They are used
for analysis (notebook 01), and the Sobel magnitude and top-hat/black-hat
enhancement are also tested as model input in the preprocessing ablation.

## Stage B: handcrafted features

Every extractor is a pure function of one preprocessed image with no fitted
state, so features can be computed for the whole dataset up front without
leaking anything; anything learned from data is fitted later, per
cross-validation fold.

**HOG** (`idefect.features.hog`): image gradients, a 9-bin orientation
histogram per 16x16 cell weighted by gradient magnitude, L2-Hys normalization
over overlapping 2x2-cell blocks (robust to local illumination), concatenated:
7 x 7 blocks x 4 cells x 9 bins = **1,764 features** at 128x128. HOG encodes
edge structure: scratches are long oriented edges, crazing a network of short
edges, rolled-in scale oriented streaks. Its weakness is intensity texture
without strong edges (soft blobs, fine pitting).

**LBP** (`idefect.features.lbp`): each pixel's P neighbours on a circle of
radius R are thresholded against the centre, giving a P-bit pattern. With the
rotation-invariant uniform mapping, patterns with at most two 0/1 transitions
(spots, edges, corners, flat areas) are reduced to their number of set bits,
and all other patterns share one bin: P + 2 codes. The normalized histogram of
codes at (8, 1), (16, 2) and (24, 3) gives **54 features**. LBP captures
micro-texture, ignores monotonic brightness changes and is rotation invariant.

**GLCM** (`idefect.features.glcm`): after quantization to 32 grey levels, the
grey-level co-occurrence matrix counts how often level i neighbours level j at
distance d and angle theta (0, 45, 90, 135 degrees). Six statistics are taken:
contrast `sum P(i,j)(i-j)^2`, dissimilarity `sum P(i,j)|i-j|`, homogeneity
`sum P(i,j)/(1+(i-j)^2)`, energy `sqrt(ASM)`, ASM `sum P(i,j)^2` and correlation.
For d in {1, 2, 4, 8}, the mean over angles (rotation invariant) and the range
over angles (directionality, high for streaks and scratches) give **48
features**.

**Feature sets.** Descriptors are first evaluated alone, and concatenated only
afterwards (LBP + GLCM, HOG + LBP + GLCM), as the project plan requires.

## Stage C: classical machine learning

* **Decision Tree** (CART): recursively chooses the single feature and threshold
  that most reduce Gini impurity `1 - sum_k p_k^2` (or entropy). Interpretable
  and non-linear, but one feature per split, so a deep tree on many correlated
  features fits noise (high variance); depth, leaf size and cost-complexity
  pruning are tuned and the depth curve shows the overfitting directly.
* **Logistic regression** (multinomial, L2): a linear baseline; C is tuned.
* **k-NN**: an instance-based baseline on standardized features; k, distance
  weighting and metric are tuned.
* **SVM**: maximizes the margin between classes, C trading margin width against
  training errors. The RBF kernel `exp(-gamma ||x - x'||^2)` gives non-linear
  boundaries without an explicit feature map; a linear kernel is also searched.
  Features are standardized because the method is distance based.
* **Random Forest**: many decorrelated trees (bootstrap samples, random feature
  subsets per split) averaged, which reduces variance relative to a single
  tree.
* **XGBoost**: gradient-boosted trees fitted sequentially to the residual
  gradient of the loss with shrinkage and regularization, which reduces bias;
  trained on the GPU when one is available (`classical_ml.xgb_device`).

**Tuning protocol (leakage-free).** For every (feature set, classifier) pair,
hyperparameters are chosen by grid search with 5-fold *stratified group*
cross-validation on the training split: near-duplicate groups never straddle a
fold, and scalers live inside the pipeline so they are refitted on each fold's
training part. The chosen configuration is refitted on the whole training
split. Each classifier's final feature set is the one with the best mean CV
macro-F1. The validation split is a second, independent check; the test split
is evaluated once and never used for any decision. Grid searches run in parallel on all CPU threads (`classical_ml.n_jobs`), XGBoost
on the GPU; search and fit times are recorded. Parallelism changes only speed and
memory, never results: every fit is independent and seeded.

## Stage D: custom CNN

`idefect.models.custom_cnn` is implemented from scratch in PyTorch:

```
input 1x128x128
→ [Conv 3x3 (32), BatchNorm, ReLU, MaxPool 2x2]   → 32x64x64
→ [Conv 3x3 (64), BatchNorm, ReLU, MaxPool 2x2]   → 64x32x32
→ [Conv 3x3 (128), BatchNorm, ReLU, MaxPool 2x2]  → 128x16x16
→ global average pooling → dropout 0.3 → linear (6 classes)
```

* **Convolution and parameter sharing:** the same 3x3 filter is applied at
  every position, so the network detects a pattern anywhere with few parameters
  (93,670 in total).
* **Receptive field:** each conv-pool stage roughly doubles it; after three
  stages a unit sees about 22x22 input pixels, enough for local defect texture,
  and global average pooling then aggregates evidence from the whole image
  (translation invariant, no large fully connected layer to overfit).
* **BatchNorm** normalizes activations per channel, stabilizing and speeding up
  training. Its running statistics need some optimizer steps to settle, which
  explains near-chance validation scores in the first epochs.
* **Loss:** cross-entropy, `L = -sum_k y_k log p_k`, with softmax outputs.
* **Optimization:** Adam with weight decay and a cosine learning-rate schedule.
* **Augmentation:** horizontal and vertical flips and 90-degree rotations. NEU
  defects have no canonical orientation (scratches occur both vertically and
  horizontally), so these are label-preserving and effectively multiply the
  data by eight. Random parameters are drawn from PyTorch's generator inside
  each data-loader worker, which is reseeded per worker and per epoch, so every
  epoch sees new augmentations and the run remains reproducible.
* **Checkpoint selection:** the epoch with the best validation macro-F1 is kept;
  the test split is used once, at the end.
* **Training length:** chosen by a separate study (several epoch budgets x
  several seeds) on validation macro-F1 only.
* **Seeds:** the CNN is trained once per seed (five seeds) on the same split.
  The model kept as the artifact is the seed with the best *validation*
  macro-F1; test macro-F1 is reported for it and as mean and standard deviation
  over all seeds, so a lucky seed cannot pass as the result.

## Stage E: CNN architecture study and transfer learning

Four classic architectures are implemented from scratch in PyTorch
(`idefect.models`), each built for 128x128 grayscale input, and each ending in
global average pooling, dropout and one linear layer like the custom CNN. Each
answers one question about what makes a CNN work:

* **VGG-style** (`vgg_style.py`, 1.17 M parameters): does depth through
  repetition help? Four stages of two 3x3 convolutions (two stacked 3x3 layers
  see a 5x5 region with fewer parameters and one more non-linearity than one
  5x5 layer), max pooling between stages, widths 32 to 256. VGG's original
  4096-unit fully connected head is replaced by global average pooling, since
  on 1,260 images it could only memorize.
* **ResNet-18** (`resnet.py`, 2.80 M): do residual connections help?
  Each block learns a correction added to its input, `y = ReLU(F(x) + x)`, so
  gradients reach early layers through the identity path and a block with
  nothing to add can stay close to the identity (its last BatchNorm starts at
  zero). The ImageNet 7x7 stem and stem max pooling are dropped, because at
  128 px they would discard the fine texture that matters here.
* **DenseNet-BC** (`densenet.py`, 0.77 M): does feature reuse help? Every layer
  receives the concatenated maps of all earlier layers in its block and adds
  16 new ones; 1x1 bottlenecks and compressing transitions keep it narrow.
* **MobileNetV2** (`mobilenet.py`, 2.23 M): what does efficiency cost?
  Depthwise separable convolutions (a per-channel 3x3 filter, then a 1x1
  channel mix) cost about 8 to 9 times fewer multiplications than standard
  3x3 convolutions; inverted residual blocks expand, filter, and project back
  linearly.

**Transfer learning** (`idefect.models.transfer`): ResNet-18, DenseNet-121 and
MobileNetV2 with ImageNet weights (torchvision). A grayscale image is repeated
into three channels and normalized with the ImageNet mean and standard
deviation inside the model. Three fine-tuning depths are compared: **frozen**
(only a new linear head is trained; the backbone's BatchNorm statistics stay
fixed), **partial** (the last stage is unfrozen too) and **full** (every layer
trains). Unfrozen pretrained layers learn ten times slower than the new head.

**One recipe for every network.** All CNNs, scratch and pretrained, use the
custom CNN's training recipe unchanged: the same split, augmentation, Adam
(learning rate 1e-3, weight decay 1e-4), cosine schedule, 150 epochs, batch 64,
checkpoint by validation macro-F1, five seeds and full precision. Differences
in results therefore come from the architecture or the pretraining, not from
tuning effort spent on one network and not another. The trainer also supports
bfloat16 mixed precision and TensorBoard logging, both off for reported runs.

**Grad-CAM** (`idefect.evaluation.gradcam`): the last convolutional feature
maps are weighted by the average gradient of the predicted class score and
summed, `CAM = ReLU(sum_k w_k A_k)` with `w_k = mean dy/dA_k`, then upsampled.
Bright regions are those that raised the class score. A unit test checks it on
a model whose evidence is known by construction.

**Efficiency** (`idefect.evaluation.efficiency`): parameters, size on disk,
preprocessing time, single-image latency (median of 50 timed calls after
warm-up) and batch-64 throughput on CPU and GPU, and peak GPU memory for
inference and for one training step, measured for every trained model with
nothing else on the GPU.

**Sensitivity studies** (`idefect.training.cnn_studies`): input resolution
(64, 128, 200 px), CLAHE on or off, and a data-requirement curve (10 to 100
percent of the training split, class-stratified subsets, for CNNs and
classical models). Like the classical ablations, they report validation
macro-F1 only, over three seeds; the test split is never used.

## Stage F: defect segmentation with U-Net (KolektorSDD)

**Model** (`idefect.models.unet`): U-Net with four encoder stages of two 3x3
convolutions (batch norm, ReLU) and 2x2 max pooling, widths doubling from 32;
a bottleneck; a decoder of 2x2 transposed convolutions, concatenation with the
encoder map of the same size (skip connection) and two 3x3 convolutions; a 1x1
convolution gives one logit per pixel (7,762,465 parameters). Skip connections
carry the fine spatial detail that pooling removes, which a crack a few pixels
wide needs.

**Data at native resolution** (`idefect.data.kolektor_seg`): images are never
resized. Each image is placed at the top left of a 1296 x 512 canvas, and a
valid-pixel mask keeps the padding out of every loss and metric. A fold's
training, validation and test images live on the GPU as uint8, so no data
loader is needed. Normalization uses the valid pixels of the fold's training
images only.

**Loss** (`idefect.training.train_unet`): BCE over valid pixels plus lambda
times a soft Dice computed per image and only on images that contain defect
pixels. A batch-wide Dice with +1 smoothing makes "predict nothing" the
cheaper state on defect-free batches (it equals P / (P + 1) there); the first
pilot collapsed into it, and the per-image form removes the incentive. lambda
was chosen by a study (0 won: BCE only).

**Training**: whole canvases, batch 4, AdamW 1e-3 with weight decay 1e-4,
linear warm-up over 2 percent of the steps and linear decay to zero at the end
of a fixed budget (150 epochs), flips and brightness/contrast jitter, no
gradient clipping, no early stopping. Execution: bfloat16 autocast,
channels-last, deterministic cuDNN, `torch.compile` with static shapes, fused
AdamW; the allocator is capped at what the GPU can hold.

**Protocol** (`idefect.training.unet_protocol`, `scripts/unet_main.py`): stage 1
trains every lambda on every fold with one seed; a rule fixed in advance picks
lambda from the mean last-quarter validation Dice (a margin of 0.02 is needed
to replace the default); stage 2 trains the chosen lambda with four more seeds.
Every run is deterministic and saved on completion, so the 24 runs can be
spread over sessions; a later session must first reproduce a finished run
exactly, and the protocol, settings and fold file are pinned in a manifest.

**Threshold and test** (`idefect.evaluation.segmentation`,
`scripts/unet_threshold.py`, `scripts/unet_test_eval.py`): each fold's decision
threshold is chosen on that fold's own validation images (five seeds pooled,
the default 0.5 kept unless another threshold beats it by more than 0.002);
other folds' validation images are excluded because they contain this fold's
test parts. The test evaluation runs once, after the thresholds are written,
and reports both 0.5 and the chosen threshold, for the best-validation
checkpoint (primary) and the last weights (secondary, declared beforehand).

## Stage G: defect detection on DAGM 2007

**Question:** can one network tell normal from defective images across ten
different textures, when the defect covers about 1.5 percent of a 512 x 512
image?

**Data** (`idefect.data.dagm_cls`): the official Test side is the test set;
20 percent of each class's Train side (stratified by the defect flag) is the
validation set. Images are held in memory as uint8, resized once by pixel-area
averaging when a model trains below 512 px; augmentation is flips and
90-degree rotations, which keep a texture a valid texture.

**Models** (`idefect.training.train_dagm`): the Phase 2 custom CNN from
scratch and ResNet-18 from ImageNet (fully fine-tuned, pretrained layers 10
times slower), each with two outputs and cross-entropy; the classical baseline
is LBP + GLCM with logistic regression, an RBF SVM and a random forest, tuned by
cross-validation on the training split (`scripts/dagm_classical.py`). Training
follows the Phase 3 recipe: AdamW, linear warm-up and decay to zero over a
fixed 30 epochs, bfloat16 autocast, deterministic cuDNN, eager execution (the
compiled ResNet-18 picked one of two kernel variants per process, so it was
not reproducible across processes).

**Protocol** (`idefect.training.dagm_protocol`, `scripts/dagm_runs.py`),
fixed before the first run: a timing test fixes the batch; a pilot (two seeds,
256 and 512 px) chooses the input size per model (256 px unless 512 px lowers
the validation balanced error rate by at least max(seed spread, 0.005)) and
marks a configuration with validation AP below 0.5 as failed; every model that
did not fail is trained with five seeds. Runs are deterministic and saved on
completion, so they can be spread over sessions; a later session must first
reproduce a finished run exactly.

**Threshold and test** (`idefect.evaluation.detection`,
`scripts/dagm_test_eval.py`): one threshold per model from validation (five
seeds pooled, highest F1 of the defective class, 0.5 kept unless another
threshold beats it by more than 0.002), written to disk before any test image
is read; then one evaluation of the test set, reporting ROC-AUC, average
precision, and at 0.5 and at the chosen threshold the balanced error rate,
sensitivity, specificity, F1 and the errors per DAGM class, for the final
weights (primary) and the best-validation checkpoint (secondary, declared
beforehand).

## Stage H: what makes DAGM detection generalize

**Questions:** with the network fixed (ResNet-18, the Stage G recipe), how much
do the starting weights matter (random, ImageNet, or ImageNet then NEU), and
does 512 px find the small defects that 256 px misses?

**Starting weights** (`idefect.training.generalization_protocol`,
`scripts/generalization_runs.py`): the NEU weights come from the Phase 3
checkpoint, pinned by its SHA-256 hash; its 6-class head is replaced by a new
2-class head, and all other layers are loaded (`load_neu_backbone` in
`idefect.training.train_dagm`). Random weights get a budget pilot first (30,
60 or 120 epochs, validation only, the Stage G failure and margin rules). When
pilot 1 failed, a dated amendment added a second pilot with the ImageNet
learning rates, so that only the starting weights differ; both are reported.
Linear probes (`idefect.training.linear_probe`, `scripts/generalization_probes.py`)
fit a logistic regression on frozen pooled features, with C chosen by
cross-validation on the training split, to show what each starting point
offers before any training on DAGM.

**Input size by cross-validation**: the test set had been seen, so the 512 px
hypothesis from the Phase 4-3 test errors is tested on the official Train
side only: five folds stratified by class and defect flag, written once to
`data/splits/dagm_train_cv5.json` and verified on every later use. Each
image is predicted by a model that never saw it (`FoldData` in
`idefect.training.dagm_session`). The hypothesis and its test (exact McNemar
per seed, both seeds p < 0.05) were stated before the runs. The analysis
script (`scripts/generalization_cv_report.py`) first re-scores every held-out
fold and requires the logged numbers back exactly.

**Test** (`scripts/generalization_test_eval.py`): thresholds from validation
are written before any test image is read; the reused Phase 4-3 runs must
reproduce their saved test probabilities bit for bit; starting weights are
compared with Welch's t-test (nothing is chosen from it); the
cross-validation models are scored on test only as a check made after the
fact. A dry run executes the same code on validation, checks every model
against its logged numbers, and can write its outputs to a scratch folder so
that the report script is tested before the one real run.

## Stage I: the app

**Question:** can the trained models be used on a new image, honestly?

**Which models** (`scripts/app_models.py`, `configs/app.yaml`): for KolektorSDD
and DAGM, the app uses one model each, chosen by reasons fixed before the
export, that use no test result. The DAGM detector is the Phase 4-3 pilot
ResNet-18 at 512 px (Phase 4-4 favoured 512 px; this model was trained on the
Phase 4-3 training split and never scored on test), with seed 0 by convention.
The KolektorSDD U-Net is that of fold 2, the fold with the most training
images. Each model must first reproduce its logged validation numbers; the
app's float32 code path is then compared with the training code path. The
DAGM threshold comes from the model's own validation predictions by the Phase
4-3 rule; its one test check comes afterwards.

**Honest answers** (`idefect.inference`): uploads are decoded exactly as the
training code decodes files; each tab warns when an input is unlike the
training data (size, brightness, contrast, colour); the KolektorSDD and DAGM
tabs look the upload up in an exact-pixel index of the datasets and say
whether it is a training, validation or test image of that model; the NEU tab
crops non-square images to their centred square instead of stretching them,
never shows a confidence as 100 percent (float32 rounds a very confident
network output to exactly 1), and warns when the NEU
models disagree more than on 95 percent of validation images. The KolektorSDD
U-Net never resizes an upload, but it reflects up to 15 columns onto its right
side, so the image edge falls where 500 px training images ended on the
network's 16 px grid. Without this, uploads of some widths got a false
detection along their right edge on nearly every normal validation crop
(`scripts/app_kolektor_alignment.py`, experiments section 43).

## Stage J: the API and continuous integration

**Question:** can other programs use the models, and does the project install
and pass its tests on a machine that is not the one it was built on?

**The API** (`app/api.py`, FastAPI and Uvicorn) answers the same three
questions as the app, in JSON. The app and the API share one implementation
of everything they say (`idefect.inference.service`), and a test requires
them to agree on the same uploads. Masks and probability maps travel as PNG,
not as lists of numbers (a native KolektorSDD map is about 14 MB as JSON and
4 to 9 KB as PNG). Grad-CAM is optional because it makes a CPU request 4 to 5
times slower. Model calls run one at a time, because Grad-CAM hooks on a
shared network must not interleave between requests.

**Continuous integration** (`.github/workflows/tests.yml`) installs the
project on a fresh machine on every push (Python 3.10 and 3.12, CPU-only
PyTorch), checks that every package imports, and runs the tests. The tests
use synthetic images and tiny models, so they check the code without the
licensed datasets or the trained weights; the checks on the real models stay
local.

## Stage K: the Docker image

**Question:** do the services start, and give the same answers, on a machine
that has nothing but Docker?

**One image, models mounted** (`Dockerfile`, `docker-compose.yml`): the image
holds the code and its libraries; compose starts it as the API and as the
app. The trained models and the datasets are mounted read-only at run time:
they are not in git, KolektorSDD's license is non-commercial and share-alike,
and a retrained model needs no rebuild. The image is CPU-only and runs as a
user without root rights.

**Training versions** (`docker/constraints.txt`): the libraries that read the
saved models or compute their inputs (Python, NumPy, scikit-learn,
scikit-image, OpenCV) are pinned to the versions recorded in the training
metrics files, and XGBoost, which the metrics files do not record, to the
version of the training environment; every other package is pinned to the
set the image was verified with. PyTorch is the exception: the training
build has no CPU wheel, and saved weights are plain tensors, so the image
uses a current CPU release and the check below compares every answer.

**Checks:** the test suite runs inside the image without network, in CI on
every push and locally; `scripts/docker_check.py` sends held-out test images
to the container and to the API on this machine and requires every field of
every answer to agree, after checking the container's library versions
against the training environment.

## Evaluation

For NEU, `idefect.evaluation` reports, on the held-out test split (the
segmentation and detection metrics are described in Stages F and G):

* accuracy (never on its own), macro precision, recall and F1, which weight
  every class equally;
* per-class precision, recall, F1 and one-vs-rest ROC-AUC (threshold-free:
  measures how well the model *ranks* the true class);
* the confusion matrix (raw and row-normalized);
* per-image predictions with probabilities, used for error analysis
  (most-confident mistakes, most-confused class pairs).

A comparison table and chart are generated from the saved metrics, so reported
numbers cannot drift from the actual runs.

## Reproducibility

* Every run is driven by a YAML config; it is validated on load and its hash
  is stored with each result and in the run log.
* Python, NumPy and PyTorch are seeded and cuDNN runs deterministically; a rerun
  reproduces the same metrics.
* Library versions and the GPU are recorded in every metrics file.
* Trained artifacts embed their preprocessing and feature configuration, so
  inference reproduces the training pipeline exactly.
