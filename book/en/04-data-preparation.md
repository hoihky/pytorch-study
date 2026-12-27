# Chapter 04 — Data Preparation and Feature Engineering

> Companion code: `code/ch04_data_preparation/main.py`  
> Run from the repository root: `python -m code.ch04_data_preparation.main`

Chapter 03 closed a training loop on heater voltages that were already numeric, complete, and shuffled by construction. Real tables rarely arrive that way. Columns live on different units. A few rows belong to a rare class. Later rows may come from a later season. A tempting extra column may already contain the answer. This chapter is the discipline that keeps those tensors honest before Chapter 05 wraps them in a full training pipeline.

The companion lab builds a synthetic orchard table. Each row is one tree. Four measurements describe the tree. One continuous score describes harvest quality. One binary label marks whether the tree is ready to harvest. The numbers are invented for teaching. The habits transfer to any table you later collect yourself.

## Learning Objectives

By the end of this chapter you should be able to:

- Split a table into training, validation, and test portions and explain what each portion is allowed to influence.
- Shuffle indices once, then cut contiguous blocks, and contrast that procedure with a chronological split.
- Fit a per-feature standardizer on training rows only and apply those frozen statistics to validation and test rows.
- Recognize scaler leakage and target leakage, and show how each one changes a held-out score.
- Build a stratified split that keeps class rates similar across the three portions.
- Explain why accuracy can look strong on an imbalanced table while minority recall stays at zero.
- Oversample the minority class on the training split only, then re-evaluate on untouched validation and test rows.
- Wrap rows in a map-style `Dataset`, apply per-sample transforms, and draw minibatches with a `DataLoader`.
- Keep jitter and other stochastic transforms on training rows, and keep evaluation transforms deterministic.

## How to Run the Lab

From the repository root, after installing `requirements.txt`:

```bash
python -m code.ch04_data_preparation.main
```

The script seeds NumPy and PyTorch, prints four teaching demos, and writes figures under `code/ch04_data_preparation/outputs/`. Read the console next to this chapter. Every printed count, mean, and held-out score is there so you can check the story against the machine.

```mermaid
flowchart LR
  seed[set_seed] --> table[Synthetic orchard table]
  table --> split[Shuffle split and train-only scale]
  split --> leak[Leakage demo]
  leak --> imb[Imbalance and stratified split]
  imb --> ds[Dataset, transforms, DataLoader]
  ds --> plots[Write figures]
```

## Motivation: Why Preparation Comes Before the Model

A correct tensor loop can still learn the wrong lesson. Suppose you standardize every column with the mean of the whole file, then split. The training rows now carry a faint imprint of the validation and test rows. The later score looks a little better than the model deserves. Suppose you append a column that is a noisy copy of the label. The model looks brilliant, and the brilliance disappears the moment that column is unavailable at prediction time.

Preparation is the set of choices that decide which information the model is allowed to see:

```text
raw table
   |
   |  split first
   v
train / val / test
   |
   |  fit statistics on train only
   v
scaled features
   |
   |  wrap as Dataset + transforms
   v
minibatches for Chapter 05
```

The rest of this chapter stays close to that pipeline. First you learn what a prepared table must guarantee. Then you watch the lab enforce those guarantees on the orchard data.

## Core Concepts

### A table is a matrix of examples plus targets

The lab’s `make_orchard_table` returns three arrays:

```text
features : (480, 4)   soil_moisture, canopy_temp_c, leaf_count, irrigation_hours
quality  : (480,)     continuous harvest-quality score
ready    : (480,)     binary harvest-ready label
```

Each row is one example. Each column of `features` is one measurement. `quality` is a regression target. `ready` is a classification target. The same four measurements serve both tasks, which is common in practice: one sensor table, several questions.

```text
row i
  features[i] = [soil, temp, leaves, water]
  quality[i]  = a real number, roughly 13 to 34 in a seeded run
  ready[i]    = 0 or 1
```

The quality recipe mixes the four measurements with Gaussian noise. Soil moisture and irrigation raise the score. Temperature helps when it sits near 26 °C and hurts when it wanders away. Leaf count adds a smaller linear term. You do not need the recipe to split or scale. You do need to remember that the columns live on different numeric ranges, which the first demo prints:

```text
soil_moisture       min=   0.15  max=   0.85  mean=   0.48
canopy_temp_c       min=  16.10  max=  37.93  mean=  26.65
leaf_count          min=  20.79  max= 179.67  mean= 100.24
irrigation_hours    min=   0.04  max=   7.48  mean=   3.87
```

A leaf count near 100 and a soil moisture near 0.5 cannot share a raw weighted sum without one column dominating the arithmetic. Scaling is the repair. Splitting comes first, because the scaling statistics must come from training rows only.

```mermaid
flowchart TD
  table[Orchard table n=480] --> feats[4 feature columns]
  table --> quality[continuous quality]
  table --> ready[binary ready label]
  feats --> scale[different units and ranges]
  quality --> reg[later regression chapters]
  ready --> cls[imbalance demo in this chapter]
```

### Train, validation, and test have different jobs

A supervised project usually keeps three disjoint portions:

| Portion | Typical share in this lab | Allowed to influence |
|---------|---------------------------|----------------------|
| Train | 60% | scaler statistics, model weights, oversampling |
| Validation | 20% | model choice, early stopping, threshold checks |
| Test | 20% | the final reported score, after choices are frozen |

```text
480 rows
  train  288
  val     96
  test    96
```

Training rows teach the model. Validation rows answer “which version of the model should I keep?” Test rows answer “how well does the frozen choice do on data that never steered a decision?” If you peek at the test score, change a hyperparameter, and peek again, the test portion has quietly become a second validation set.

```mermaid
flowchart LR
  all[All rows] --> tr[Train: fit]
  all --> va[Val: choose]
  all --> te[Test: report once]
  tr --> scaler[Scaler mean and std]
  tr --> weights[Model parameters]
  va --> choice[Keep or revise]
  te --> final[Held-out score]
```

The lab’s `split_indices` shuffles once, then cuts contiguous blocks:

```python
order = np.random.permutation(n)
n_train = int(round(train_frac * n))
n_val = int(round(val_frac * n))
train_idx = order[:n_train]
val_idx = order[n_train : n_train + n_val]
test_idx = order[n_train + n_val :]
```

Shuffling matters when the file is sorted by time, location, or label. A prefix split on a sorted file can put every early-season tree in train and every late-season tree in test. That can be the right scientific split when you truly want to forecast the future. It is the wrong default when the rows are exchangeable.

```text
sorted file, prefix split (usually a mistake for i.i.d. rows)

  [early early early | mid mid | late late]
         train          val        test

shuffled indices, then cut

  permutation of 0..479
  first 288 -> train
  next  96  -> val
  last  96  -> test
```

### Standardization puts columns on a comparable scale

Standardization, also called a z-score transform, replaces each feature with

```text
z = (x - mean) / std
```

After a correct fit on the training split, each training column has mean near 0 and standard deviation near 1. The lab prints that check:

```text
train mean after scaling ~ [-5.77e-16  1.54e-15 -1.54e-17  1.85e-16]
train std  after scaling ~ [1. 1. 1. 1.]
```

The tiny means are floating-point dust around zero. The unit standard deviations are the point.

```text
raw leaf_count                 standardized leaf_count
     180 |        *                 2 |        *
     140 |     *                    1 |     *
     100 |  *  *                    0 |  *  *
      60 | *                       -1 | *
      20 |                         -2 |
         +-------- row                +-------- row
```

`fit_standardizer` computes the mean and standard deviation along axis 0, which is the sample axis. A near-zero standard deviation is replaced with `1.0` so a constant column does not explode:

```python
mean = x_train.mean(axis=0)
std = x_train.std(axis=0)
std = np.where(std < 1e-8, 1.0, std)
```

`apply_standardizer` then subtracts and divides. The same `mean` and `std` vectors are reused for validation and test. Validation means after scaling need not be exactly zero. In the seeded run they print as `[0.21, 0.01, 0.11, -0.08]`. That small offset is expected: validation rows were never used to estimate the statistics.

```mermaid
flowchart TD
  split[Split first] --> fit[fit_standardizer on x_train]
  fit --> stats[mean and std, shape (4,)]
  stats --> tr[scale x_train]
  stats --> va[scale x_val with train stats]
  stats --> te[scale x_test with train stats]
  tr --> model[any later model]
  va --> model
  te --> model
```

Two figures in the lab make the transform visible. `raw_leaf_count.png` plots the training leaf counts in shuffled order. `scaled_leaf_count.png` plots the same rows after the z-score. The shape of the series stays the same. The vertical axis changes from “leaves” to “standard deviations from the training mean.”

### Leakage is information that should have stayed unseen

Leakage means the training process used information that would not be available, or should not have been used, at the moment you claim to evaluate.

The lab demonstrates two kinds.

**Scaler leakage.** `run_leakage_demo` rebuilds the orchard with `seasonal_shift=True`. Later rows are warmer, wetter, and slightly higher in quality. The split is chronological: early rows train, later rows test. Training canopy temperature averages `30.47`. Test canopy temperature averages `35.68`. A train-only scaler and an all-row scaler therefore disagree:

```text
Train-only mean: [ 0.493 30.474 93.202  3.821]
All-row   mean: [ 0.504 32.397 97.537  4.168]
Mean absolute gap: 1.654
```

After scaling, the honest test canopy-temperature mean is `0.800`. The leaky test mean is `0.484`. The leaky scaler pulled the later-season temperatures toward a mean that already included those later rows. The model then sees test features that look more “ordinary” than they would have looked under the honest transform.

```text
chronological orchard with seasonal drift

  time -->
  [ cooler train rows | warmer test rows ]

honest scaler: mean and std from cooler rows only
leaky scaler:  mean and std from cooler + warmer rows
```

```mermaid
flowchart TD
  chrono[Chronological split] --> honest[Fit scaler on train]
  chrono --> leaky[Fit scaler on all rows]
  honest --> htest[Scale test with train stats]
  leaky --> ltest[Scale test with all-row stats]
  htest --> hmse[Honest test MSE]
  ltest --> lmse[Leaky test MSE]
```

On this particular ridge fit the two test MSE values print as `3.393369` and `3.393316`. The numeric gap is tiny. The protocol gap is not. The leaky score used later-season rows to choose the transform. A later chapter that selects a model by that score would be selecting with a contaminated ruler. Leakage is a property of the procedure. A small score difference on one toy table does not make the procedure honest.

**Target leakage.** The same demo appends a fifth column that is the quality label plus a little noise. Ridge regression then sees a feature that already contains the answer. Test MSE collapses to `0.0255`. That drop is not model skill. At prediction time on a real orchard you would not have tomorrow’s harvest score sitting in today’s feature table.

```text
honest features:   [soil, temp, leaves, water]
cheating features: [soil, temp, leaves, water, quality + noise]

If a column would be unknown when you need the prediction,
it does not belong in the training matrix.
```

```mermaid
flowchart LR
  label[Quality label] --> noisy[Noisy copy]
  noisy --> feat[Extra feature column]
  feat --> model[Ridge fit]
  model --> score[Tiny test MSE]
  score --> warn[Looks like skill, is leakage]
```

A practical leakage audit asks, for every column and every statistic:

1. Would this value exist at prediction time?
2. Was this statistic computed without looking at validation or test rows?
3. Did any transform, oversample, or feature selection see the held-out labels?

If any answer is no, repair the pipeline before you trust the score.

### Class imbalance changes what accuracy means

The `ready` label is deliberately rare. A seeded table prints:

```text
Full-table class counts: {0: 422, 1: 58}
```

About 12 percent of trees are harvest-ready. A classifier that always predicts “not ready” then scores about 88 percent accuracy and finds none of the ready trees. The lab’s majority baseline on the stratified test split prints exactly that pattern:

```text
Majority baseline on test: accuracy=0.885  minority_recall=0.000
```

Accuracy answered “how often was the predicted label correct?” Recall for class 1 answered “of the trees that were truly ready, how many did we catch?” On an imbalanced table those two questions diverge.

```text
test labels:  0 0 0 0 0 0 0 0 1 1     (sketch)
always-0:     0 0 0 0 0 0 0 0 0 0
accuracy high, minority recall zero
```

```mermaid
flowchart TD
  labels[Imbalanced ready labels] --> maj[Always predict class 0]
  maj --> acc[Accuracy near 0.88]
  maj --> rec[Minority recall 0]
  labels --> model[A real classifier]
  model --> both[Report accuracy and minority recall]
```

A random shuffle split can also starve a rare class in one of the portions. If only a handful of class-1 rows exist, chance can put almost all of them in train and leave validation with too few positives to measure recall. Stratified splitting repairs that by splitting each class separately, then concatenating.

`stratified_split_indices` walks `np.unique(labels)`, shuffles the indices of that class, and cuts train / val / test blocks with the same fractions. A seeded run prints:

```text
Train counts: {0: 253, 1: 35}
Val   counts: {0: 84, 1: 12}
Test  counts: {0: 85, 1: 11}
```

Each portion keeps roughly the same 12 percent minority rate as the full table.

```text
class 0 rows: split 60 / 20 / 20
class 1 rows: split 60 / 20 / 20
then concatenate and shuffle within each portion
```

```mermaid
flowchart LR
  y[Labels] --> c0[Class 0 indices]
  y --> c1[Class 1 indices]
  c0 --> s0[Split class 0]
  c1 --> s1[Split class 1]
  s0 --> join[Concatenate per portion]
  s1 --> join
  join --> out[Train, val, test with similar rates]
```

### Oversampling changes the training mix, then evaluation stays honest

The imbalance demo trains a tiny logistic model twice. First it trains on the raw stratified training mix. Then it duplicates minority training rows until both classes have 253 examples, and trains again. Validation and test rows are never oversampled.

```text
raw train mix:     {0: 253, 1: 35}
after oversample:  {0: 253, 1: 253}
val and test:      unchanged
```

A seeded run prints:

```text
Logistic on raw train mix: accuracy=0.927  minority_recall=0.455  minority_precision=0.833
Logistic after oversampling: accuracy=0.885  minority_recall=0.909  minority_precision=0.500
Validation check after oversampling: accuracy=0.885  minority_recall=1.000
```

Read those lines as a trade. The raw-mix model is more accurate and more precise on class 1, and it misses more than half of the ready trees. The oversampled model catches most ready trees, and it raises more false alarms, so precision falls. Which trade you want depends on the cost of a missed harvest versus the cost of sending a crew too early. The data-preparation lesson is narrower: if you rebalance, rebalance the training split only, and keep reporting metrics on the original validation and test mixes.

```mermaid
flowchart TD
  train[Stratified train rows] --> raw[Train logistic on raw mix]
  train --> over[Oversample minority train rows]
  over --> bal[Train logistic on balanced mix]
  raw --> test[Score on untouched test mix]
  bal --> test
  test --> report[Accuracy, recall, precision]
```

`oversample_minority` draws extra minority indices with replacement, concatenates them with the original training indices, and shuffles. Replacement means the same rare tree can appear more than once in an epoch. That is a simple baseline. Later work can use class weights inside the loss. Both tools change how often the rare class influences the update. Neither tool should rewrite the held-out labels.

The figure `imbalance_running_rate.png` plots the running fraction of class 1 in table order. On a shuffled table the curve wanders near 0.12. On a file that stored all positives at the end, the curve would stay near zero and then climb. That plot is a quick check that the table order is not hiding the rare class.

### Dataset, transforms, and DataLoader

Chapter 05 will train from minibatches. This chapter builds the objects that produce those minibatches.

A map-style `Dataset` answers two questions: how many examples exist, and what is example `i`? The lab’s `OrchardDataset` stores features and quality targets as `float32` tensors and optionally applies a transform to the feature row:

```python
def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = self.features[index]
    y = self.targets[index]
    if self.transform is not None:
        x = self.transform(x)
    return x, y
```

A transform is any callable that maps one feature tensor to another feature tensor. The lab defines three:

| Transform | Role | Where it is allowed |
|-----------|------|---------------------|
| `StandardizeTransform` | apply frozen train mean and std | train, val, and test |
| `JitterTransform` | add small Gaussian noise | training rows only |
| `ComposeTransforms` | run several transforms in order | depends on the pieces |

```python
class StandardizeTransform:
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

class JitterTransform:
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.randn_like(x) * self.std
```

Jitter is a tiny training-time augmentation. It asks the model to treat two nearby feature rows as similar. Validation and test rows stay clean, because evaluation should measure the model on the real prepared features.

```text
training row
  raw features
    -> StandardizeTransform
    -> JitterTransform
    -> noisy standardized row

validation row
  raw features
    -> StandardizeTransform
    -> clean standardized row
```

```mermaid
flowchart LR
  raw[Raw feature row] --> std[Standardize with train stats]
  std --> branch{Training?}
  branch -->|yes| jit[Optional jitter]
  branch -->|no| clean[Deterministic features]
  jit --> batch[Collate into a batch]
  clean --> batch
```

A `DataLoader` draws indices from the dataset, calls `__getitem__` for each index, and stacks the results into a batch. The lab uses batch size 32:

```text
Single train row shape=(4,)  target=29.063
Same row after jitter: delta_norm=0.0195
Train batch features=(32, 4)  targets=(32,)
Train loader batches per epoch: 9
Val   loader batches per epoch: 3
```

288 training rows with batch size 32 produce 9 batches: eight full batches of 32 and a last batch of 32 as well, because 288 divides evenly. 96 validation rows produce 3 batches. Training uses `shuffle=True` so each epoch sees a new order. Validation uses `shuffle=False` so evaluation is deterministic.

```text
Dataset length 288, batch size 32, shuffle True

epoch:
  batch 0: 32 rows
  batch 1: 32 rows
  ...
  batch 8: 32 rows
```

```mermaid
flowchart TD
  ds[OrchardDataset] --> get["__getitem__(i) -> (x, y)"]
  get --> loader[DataLoader]
  loader --> bx["batch x: (B, 4)"]
  loader --> by["batch y: (B,)"]
  bx --> train[Chapter 05 training step]
  by --> train
```

`batch_feature_means.png` plots the mean feature value of each training batch after jitter. The curve wobbles because shuffle and noise change from batch to batch. `quality_vs_soil.png` plots training quality against standardized soil moisture, with the rows sorted by soil. The upward trend is the signal that later models will try to capture. Preparation did not invent that trend. It only put the rows into a form a training loop can consume.

## Worked Example: Walking Through the Lab

Open `code/ch04_data_preparation/main.py` beside this section.

### Step 1 — seed, paths, and the orchard table

`main` calls `set_seed(42)`, creates `outputs/`, and builds the default table:

```text
Synthetic orchard table: n=480  features=4
Quality range: [13.01, 34.27]
```

`FEATURE_NAMES` is the human-readable order of the four columns. Keep that order in mind whenever a printed mean vector appears.

The `ROOT` insert matches earlier chapters:

```python
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
```

That lets `python -m code.ch04_data_preparation.main` import `code.common.seed` and `code.common.viz`.

### Step 2 — shuffle split and train-only scaling

`run_split_and_scale_demo` cuts 288 / 96 / 96, prints raw training ranges, fits the standardizer on `x_train`, and scales all three portions with those statistics. `describe_split` then prints scaled feature means and the untouched quality means. Notice that quality itself is not standardized in this demo. The classification and Dataset demos also leave targets in their original units. Chapter 07 will standardize a regression target as well; the rule stays the same: fit on train, apply everywhere.

The function returns the raw splits plus `mean` and `std`, because the Dataset demo later rebuilds transforms from those frozen statistics.

### Step 3 — leakage with a seasonal chronological table

`run_leakage_demo` does not reuse the shuffled splits. It builds a new table with seasonal drift, splits by time, and compares honest versus leaky scaling. Then it fits ridge regression twice and prints the two test MSE values. Finally it adds the noisy label column and prints the collapsed cheat MSE.

Ridge is a closed-form linear model with a small L2 penalty:

```text
xb = [x | 1]
w  = solve(xb.T @ xb + l2 * I, xb.T @ y)
```

The lab uses ridge only as a measuring instrument. The lesson is the difference between protocols.

### Step 4 — imbalance, stratification, and oversampling

`run_imbalance_demo` prints full-table class counts, builds a stratified split, scales with training statistics, scores the majority baseline, trains logistic regression on the raw mix, oversamples, trains again, and checks validation recall. The logistic trainer is a short gradient-descent loop on a bias-augmented matrix. It exists so the chapter can show metric movement without waiting for Chapter 05’s `nn.Module` pipeline.

```text
logits = xb @ w
probs  = sigmoid(logits)
grad   = xb.T @ (probs - y) / n
w      = w - lr * grad
```

Predictions threshold the logit at zero, which is the same as thresholding the probability at 0.5.

### Step 5 — Dataset, jitter, and loaders

`run_dataset_demo` builds three datasets from the raw shuffled splits:

- training rows with scaling only, used to print one clean example
- training rows with scaling then jitter, used by the shuffled training loader
- validation rows with scaling only, used by the unshuffled validation loader

It prints one row shape, the jitter delta, the batch shapes, and the number of batches per epoch. Then it walks the training loader once to collect batch means for the plot, and it draws quality against standardized soil moisture.

### Step 6 — reserve the test rows

The lab ends by printing the held-out test size and the untouched test quality mean:

```text
Held-out test rows reserved for later chapters: 96
Test quality mean (untouched labels): 23.061
```

Those 96 rows were scaled in demo 1, and they were never used to fit the scaler, never jittered, and never oversampled. That is the posture Chapter 05 will keep.

### Figures written by the lab

| File | What it shows |
|------|----------------|
| `raw_leaf_count.png` | training leaf counts before scaling |
| `scaled_leaf_count.png` | the same rows after train-only z-score |
| `imbalance_running_rate.png` | running fraction of class 1 in table order |
| `batch_feature_means.png` | mean feature value per jittered training batch |
| `quality_vs_soil.png` | training quality versus standardized soil moisture |

```text
quality
  |           *
  |        *    *
  |     *    *
  |   *   *
  | *  *
  +---------------- soil moisture (standardized)
```

If the soil scatter is a shapeless cloud, the target and the features are misaligned. If the scaled leaf-count curve still lives near 100, the standardizer was not applied.

## Common Mistakes

**Scaling before splitting.**  
The mean and standard deviation then include validation and test rows. Split first. Fit on train. Transform every portion with those frozen numbers.

**Fitting a new scaler on validation or test.**  
Each portion would then live in its own coordinate system. The model trained on training z-scores would see validation z-scores computed from a different mean. Always reuse the training statistics.

**Standardizing with axis 1.**  
`x.mean(axis=1)` averages across features and returns one value per row. Column scaling needs `axis=0`.

**Jittering validation or test rows.**  
Evaluation becomes noisy and slightly easier or harder from run to run. Stochastic transforms belong on the training dataset.

**Oversampling before the split.**  
Duplicated minority rows can land in both train and test. The test score then measures memorization of copies. Split first. Oversample the training portion only.

**Trusting accuracy on a rare positive class.**  
The majority baseline already scores 0.885 on the lab’s test split. Report minority recall, and usually precision as well.

**Using a random split when the scientific question is temporal.**  
If you must forecast later weeks from earlier weeks, a chronological split is the honest test. Then keep every statistic train-only, because later rows really are a different distribution.

**Leaving a target-derived column in the features.**  
A near-perfect score is a warning. Ask whether the column would exist at prediction time.

**Shuffling the test loader and then comparing runs.**  
Test metrics should be deterministic given the model. Use `shuffle=False` for validation and test.

**Forgetting that `DataLoader` stacks `__getitem__` results.**  
A single row of shape `(4,)` becomes a batch of shape `(32, 4)`. A missing batch axis later looks like a model bug.

**Writing through a slice that is still a view of the full table.**  
`x_train = features[train_idx]` with integer index arrays returns a copy in ordinary NumPy indexing. Boolean or slice views can alias. Copy when a subset must become an independent table.

A short audit:

```text
1. Are train, val, and test disjoint?
2. Were scaler statistics fit on train only?
3. Do val and test use those same statistics?
4. Are stochastic transforms training-only?
5. Was oversampling applied after the split, and only to train?
6. Does the reported metric match the class balance of the held-out mix?
7. Would every feature exist at prediction time?
```

## Exercises

1. **Split arithmetic.** Using `N_SAMPLES = 480`, `TRAIN_FRAC = 0.60`, and `VAL_FRAC = 0.20`, compute `n_train`, `n_val`, and `n_test` by hand with the lab’s `round` rule. Confirm against the printed split summary.

2. **Range journal.** Run demo 1 and copy the four raw training ranges into a table. Mark which column has the largest numeric span, and explain why that column would dominate an unscaled linear model.

3. **Validation means.** After train-only scaling, the lab prints validation feature means that are not exactly zero. Explain why that is expected, and say what you would suspect if the training means were far from zero.

4. **Chronological versus shuffle.** In `run_leakage_demo`, replace `chronological_split` with `split_indices`. Re-run and compare the train and test canopy-temperature means. Does the scaler gap shrink? Why?

5. **Target-leak repair.** Remove the noisy label column and confirm that test MSE returns to the honest ridge range. Write one sentence that a teammate could use as a feature-review rule.

6. **Majority baseline by hand.** Using the printed test counts `{0: 85, 1: 11}`, compute the majority-class accuracy. Confirm it matches `0.885`.

7. **Stratified counts.** Change `minority_rate` in `make_orchard_table` from `0.12` to `0.05`, re-run demo 3, and record the stratified train / val / test class counts. Did every portion still receive at least one positive row?

8. **Oversample validation by mistake.** Duplicate minority validation rows before scoring, and watch recall. Explain why the new number is not a valid validation result.

9. **Jitter off.** Build the training `DataLoader` from `identity_ds` instead of `jitter_ds`. Re-plot `batch_feature_means.png` and describe how the curve changes.

10. **Last-batch shape.** Change `BATCH_SIZE` to 50. Predict the training batch count and the size of the last batch for 288 rows, then print `batch_x.shape` from the last batch of one epoch.

11. **Transform order.** Compose jitter before standardization. Print `delta_norm` for the first training row. Why does the same `JITTER_STD` now produce a different-sized perturbation?

12. **Held-out posture.** Write a five-line checklist you will paste above any future training script, covering split, scale, transform, and test usage.

## Summary

Data preparation decides which information a model is allowed to learn from. Split first. Fit scaling statistics on training rows only. Apply those statistics everywhere. Keep stochastic transforms and oversampling on the training split. Treat validation as the portion that may steer choices, and treat test as the portion that reports a frozen choice once.

The orchard lab made those rules concrete. Four columns arrived on different ranges and left demo 1 with training means near zero and standard deviations of one. A seasonal chronological table showed scaler leakage as a shift in the test temperature mean. A noisy label column collapsed test MSE and taught the difference between skill and cheating. An imbalanced `ready` label showed a majority baseline with high accuracy and zero minority recall, then showed stratified splits and training-only oversampling. Finally, `OrchardDataset`, two transforms, and `DataLoader` turned prepared rows into `(32, 4)` minibatches.

You now have a table that is safe to train on. The next chapter wraps that table in a complete train / validation / test loop.

## Preview of Chapter 05: Machine Learning Training and Test Pipeline

Chapter 05 keeps the split-and-scale discipline and adds the rest of a training system. You will meet `nn.Module`, `CrossEntropyLoss`, and an optimizer; write `train_one_epoch` and `evaluate`; log validation loss; save the checkpoint with the best validation score; and restore that checkpoint before touching the test loader.

```mermaid
flowchart LR
  prep[Chapter 04 prepared tensors] --> loaders[Train, val, test loaders]
  loaders --> loop[Epoch loop]
  loop --> ckpt[Save best val checkpoint]
  ckpt --> test[Restore and score test once]
```

Keep the orchard habits nearby. If a later pipeline fits a scaler on the concatenated table, or evaluates with jitter still active, the model may look better than it is. Chapter 05 assumes the tensors are already honest.
