# Chapter 11 — Evaluation Metrics and Error Analysis

> Companion code: `code/ch11_metrics_error_analysis/main.py`  
> Run from the repository root: `python -m code.ch11_metrics_error_analysis.main`

Chapter 10 chose a model with validation scores and reported a test accuracy once. Accuracy is a useful headline. It is a poor last word. A classifier can look strong overall and still miss one class. A regressor can post a respectable MSE and still fail on the noisy edge of the input range. This chapter builds the inspection tools that come after the headline: confusion matrices, precision, recall, F1, learning curves, and slice errors.

The companion lab trains two small networks. The classifier sees three Gaussian blobs. The regressor sees a curved two-feature table whose noise grows with `|x0|`. After training, the lab counts mistakes, splits those mistakes by region, and retrains on growing prefixes of the training set. The generators are original to this book. The inspection habits transfer to any held-out evaluation.

## Learning Objectives

By the end of this chapter you should be able to:

- Build a confusion matrix from true and predicted class indices.
- Compute accuracy, per-class precision, recall, and F1, and macro-F1.
- Explain why blob-C can be the weak class even when overall accuracy looks high.
- Compute MAE, MSE, RMSE, and R² for a regression report.
- Draw a learning curve by retraining on growing training prefixes.
- Define data slices and measure accuracy or MAE inside each slice.
- Read a predicted-versus-true scatter together with slice MAE.
- Keep metric computation on held-out rows, with the model in eval mode.

## How to Run the Lab

From the repository root, after installing `requirements.txt`:

```bash
python -m code.ch11_metrics_error_analysis.main
```

The script seeds the run, trains a classifier and a regressor, prints reports, and writes figures under `code/ch11_metrics_error_analysis/outputs/`.

```mermaid
flowchart LR
  blobs[Three blobs] --> clf[Train classifier]
  clf --> cm[Confusion matrix and F1]
  cm --> slices[Classification slices]
  slices --> lc[Learning curve]
  table[Regression table] --> reg[Train regressor]
  reg --> mets[MAE MSE RMSE R2]
  mets --> rs[Regression slices]
```

## Motivation: One Number Hides Structure

Suppose a classifier scores 0.917 accuracy on 240 test points. That sentence is true and incomplete. Which class absorbed the mistakes? Did errors cluster near the origin? Would more training rows still help? A regressor with R² `0.956` raises the same kind of questions. Where is the leftover error?

```text
headline:     accuracy 0.917
inspection:   blob-A recall 0.875
              blob-C precision 0.857
              near-origin accuracy 0.857
              |x0| large  MAE 0.514
```

```mermaid
flowchart TD
  pred[Held-out predictions] --> head[Headline metric]
  pred --> cm[Confusion matrix]
  pred --> slice[Slice metrics]
  data[Training size] --> curve[Learning curve]
  head --> decide[What to fix next]
  cm --> decide
  slice --> decide
  curve --> decide
```

Error analysis is the habit of asking where the model fails. Metrics make that question countable. Slices make it local. Learning curves ask whether the next improvement is more data or a better model.

## Core Concepts

### Three blobs and a Softmax MLP

`make_three_blobs` draws three Gaussian clouds in two dimensions. Classes A and B sit on the left and right. Class C sits higher and uses a wider spread, so it crowds the decision region.

```text
centers:
  blob-A  [-1.4, -0.2]
  blob-B  [ 1.3, -0.3]
  blob-C  [ 0.1,  1.35]
```

The lab draws independent train, validation, and test sets: 360, 150, and 240 points. `SoftmaxMLP` maps two inputs through two ReLU layers of width 24 to three logits. Training uses Adam, cross-entropy, 60 epochs, and batch size 32. After training, `predict_classifier` returns argmax labels on the test features.

```mermaid
flowchart LR
  xy[2-D point] --> h1[Linear 24 + ReLU]
  h1 --> h2[Linear 24 + ReLU]
  h2 --> logits[3 logits]
  logits --> pred[argmax class]
```

The features already live on similar scales. The interesting structure is geometric: class C overlaps the others more often.

### Confusion matrix

A confusion matrix counts pairs `(true class, predicted class)`. Rows are true labels. Columns are predicted labels. Diagonal cells are correct. Off-diagonal cells are specific mistakes.

```text
                 pred A    pred B    pred C
true A            n_AA      n_AB      n_AC
true B            n_BA      n_BB      n_BC
true C            n_CA      n_CB      n_CC
```

The lab’s `confusion_matrix` walks the paired labels and increments `cm[true, pred]`. A seeded test evaluation printed:

```text
true\pred       blob-A    blob-B    blob-C
blob-A              70         0        10
blob-B               0        78         2
blob-C               1         7        72
accuracy=0.917  macro-F1=0.917
```

Read the rows. Of 80 blob-A test points, 70 were correct and 10 were called blob-C. Blob-A was never called blob-B. Blob-B was almost clean. Blob-C lost 1 point to A and 7 points to B.

```text
A mistakes go to C
B mistakes go to C
C mistakes go mostly to B
```

That pattern matches the geometry. C sits between and above A and B, with extra spread.

```mermaid
flowchart TD
  yt[True labels] --> cm[Count pairs]
  yp[Predicted labels] --> cm
  cm --> diag[Diagonal: correct]
  cm --> off[Off-diagonal: typed mistakes]
```

`confusion_matrix.png` draws the same counts as a heatmap. Dark diagonal cells and pale off-diagonal cells are the healthy picture. A dark off-diagonal cell is a named failure mode.

Accuracy is the trace divided by the total count:

```text
accuracy = (70 + 78 + 72) / 240 = 220 / 240 = 0.9167
```

The lab prints `0.917`. Accuracy treats every mistake equally. It does not say which class suffered.

### Precision, recall, and F1

For one class `k`:

```text
TP = cm[k, k]
FP = sum of column k, minus TP
FN = sum of row k, minus TP

precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 * precision * recall / (precision + recall)
```

Precision asks: of the points predicted as `k`, how many were truly `k`?  
Recall asks: of the points that were truly `k`, how many did we catch?  
F1 is the harmonic mean, low if either precision or recall is low.

```text
                 predicted k     predicted not k
true k              TP                 FN
true not k          FP                 TN
```

```mermaid
flowchart LR
  row[True class row] --> rec[Recall]
  col[Predicted class column] --> prec[Precision]
  rec --> f1[F1]
  prec --> f1
```

A seeded report printed:

```text
blob-A: precision=0.986  recall=0.875  F1=0.927
blob-B: precision=0.918  recall=0.975  F1=0.945
blob-C: precision=0.857  recall=0.900  F1=0.878
```

Blob-A has high precision and lower recall: when the model says A, it is almost always right, and it misses some true A points by calling them C. Blob-C has the lowest precision and the lowest F1: some A and B points were called C, so a C prediction is less trustworthy.

Macro-F1 averages the three F1 scores. On this run it printed `0.917`, matching accuracy by coincidence of rounding. Macro-F1 is the safer headline when classes are imbalanced, because it gives each class an equal vote. Chapter 04’s rare harvest class is the setting where accuracy and macro-F1 diverge sharply.

If a denominator is zero, the lab returns `0.0` for that precision, recall, or F1. A class the model never predicts has undefined precision in some textbooks; returning zero keeps the report numeric.

### Classification slices

A slice is a subset of held-out rows defined by a mask. The lab measures accuracy on five classification slices:

```text
near origin (r<1.0)           n= 56  errors=  8  acc=0.857
mid ring (1.0<=r<1.8)         n=108  errors=  7  acc=0.935
outer (r>=1.8)                n= 76  errors=  5  acc=0.934
class blob-C only             n= 80  errors=  8  acc=0.900
x1 > 0.8 (upper band)         n= 67  errors=  8  acc=0.881
```

Overall accuracy was `0.917`. Near the origin, accuracy fell to `0.857`. The upper band, where blob-C lives, fell to `0.881`. Those slices name the weak regions. The mid ring and outer ring sat slightly above the headline.

```text
radius slices

  outer ring     acc 0.934
  mid ring       acc 0.935
  near origin    acc 0.857     weaker
```

```mermaid
flowchart TD
  test[Test rows] --> r[Radius from origin]
  r --> near[r < 1]
  r --> mid[1 <= r < 1.8]
  r --> out[r >= 1.8]
  test --> c[blob-C only]
  test --> up[x1 > 0.8]
  near --> acc[Slice accuracy]
  mid --> acc
  out --> acc
  c --> acc
  up --> acc
```

`slice_accuracy.png` draws those accuracies as bars. A slice with few rows has a noisier estimate. Always print `n` beside the metric. The lab’s smallest classification slice still had 56 points, enough to take seriously.

Slice definitions should come from the problem, not from staring at test mistakes and then inventing a mask that isolates them. Radius and class identity are legitimate geometric slices for this toy. After you notice a weak slice, the next experiment belongs on validation data.

### Learning curves

A learning curve retrains the same architecture on growing prefixes of the training set and records train and validation accuracy. The lab uses sizes 40, 80, 160, 240, and 360, reseeding each time.

```text
n= 40  train_acc=0.975  val_acc=0.893
n= 80  train_acc=0.988  val_acc=0.900
n=160  train_acc=0.981  val_acc=0.933
n=240  train_acc=0.975  val_acc=0.933
n=360  train_acc=0.956  val_acc=0.947
```

```text
accuracy
  |  train
  |  *  *  *  *  *
  |           *
  |        *     val
  |     *
  |  *
  +---------------- n_train
```

Validation accuracy rose from `0.893` to `0.947` as the training prefix grew. The gap between train and validation shrank. That pattern says more data still helped. If validation accuracy had already flattened, collecting more rows of the same kind would be a weaker bet than changing the model or the features.

```mermaid
flowchart LR
  n40[n=40] --> n80[n=80]
  n80 --> n160[n=160]
  n160 --> n240[n=240]
  n240 --> n360[n=360]
  n360 --> plot[Train and val accuracy vs n]
```

Each point is a full retrain. Learning curves are more expensive than a confusion matrix. They answer a different question: is the current training set large enough?

The prefixes are `x_train[:n]`. Because the blob table was shuffled, a prefix is a random subset. On a sorted file, a prefix would be a biased slice. Shuffle before you cut prefixes.

### Regression metrics

`make_regression_table` draws two features in `[-2, 2]` and builds

```text
y = 1.8*x0 - 0.7*x1 + 0.4*x0*x1 + noise
```

Noise standard deviation is `0.15 + 0.25 * |x0|`, so large `|x0|` rows are noisier. `RegressorMLP` maps two inputs through width-32 ReLU layers to one output. Training uses MSE for 80 epochs.

After training, the lab scores 200 test rows:

```text
MAE=0.359  MSE=0.228  RMSE=0.478  R^2=0.956
```

```text
MAE  = mean |pred - y|
MSE  = mean (pred - y)^2
RMSE = sqrt(MSE)
R^2  = 1 - SS_res / SS_tot
```

R² compares the model with a constant baseline that always predicts the mean of `y`. `0.956` means the model explains most of the test variance. RMSE `0.478` is in the same units as `y`. MAE `0.359` is smaller than RMSE, which is the usual order because RMSE emphasizes large residuals.

```mermaid
flowchart TD
  yhat[Predictions] --> err[Residuals]
  y[Targets] --> err
  err --> mae[MAE]
  err --> mse[MSE]
  mse --> rmse[RMSE]
  err --> r2[R squared]
```

`reg_pred_vs_true.png` scatters predicted `y` against true `y` with the identity line. Points should hug the diagonal. `reg_val_mse.png` shows validation MSE versus epoch.

### Regression slices

The lab slices test rows by `|x0|`:

```text
|x0| < 0.7        n= 68  MAE=0.233
0.7<=|x0|<1.4     n= 67  MAE=0.337
|x0| >= 1.4       n= 65  MAE=0.514
```

MAE more than doubled from the inner slice to the outer slice. That matches the generator: noise grows with `|x0|`. A single MAE of `0.359` averages an easier region with a harder region.

```text
MAE
  |                 ██  0.514
  |          ██     ██
  |   ██     ██     ██
  +----------------------
     inner   mid    outer |x0|
```

```mermaid
flowchart LR
  xt[Test x0] --> abs[Absolute value]
  abs --> s1["|x0| < 0.7"]
  abs --> s2["0.7 to 1.4"]
  abs --> s3["|x0| >= 1.4"]
  s1 --> mae[Slice MAE]
  s2 --> mae
  s3 --> mae
```

`reg_slice_mae.png` draws those bars. If a deployed model will see many large-`|x0|` rows, the outer MAE is the operational number.

## Worked Example: Walking Through the Lab

Open `code/ch11_metrics_error_analysis/main.py` beside this section.

### Step 1 — classifier training

`main` draws the three blob splits, trains `SoftmaxMLP` for 60 epochs, and writes `clf_train_loss.png`. Training loss is a diagnostic. The report uses test predictions.

### Step 2 — confusion matrix and per-class report

`predict_classifier` labels the 240 test points. `confusion_matrix` and `classification_report` produce the printed table and the precision / recall / F1 lines. `plot_confusion` writes the heatmap. Check the printed accuracy against the diagonal sum.

### Step 3 — classification slices

Radius is `np.linalg.norm(x_test, axis=1)`. Five masks are scored. Each line prints `n`, error count, and accuracy. The bar chart uses shortened slice names.

### Step 4 — learning curve

Five prefixes retrain from a reset seed. Train accuracy is measured on the prefix itself. Validation accuracy is measured on the fixed 150-point validation set. `learning_curve.png` plots both series against training size.

### Step 5 — regression training and metrics

Independent regression splits of 400 / 120 / 200 train `RegressorMLP`. Test predictions feed `regression_metrics`. Four numbers print. Validation MSE is plotted.

### Step 6 — regression slices and scatter

Three `|x0|` masks produce slice MAE values. The predicted-versus-true scatter closes the lab.

### Figures written by the lab

| File | What it shows |
|------|----------------|
| `clf_train_loss.png` | classifier training cross-entropy |
| `confusion_matrix.png` | 3-by-3 test counts |
| `slice_accuracy.png` | classification accuracy by slice |
| `learning_curve.png` | train and val accuracy versus training size |
| `reg_val_mse.png` | regressor validation MSE |
| `reg_slice_mae.png` | regression MAE by `|x0|` slice |
| `reg_pred_vs_true.png` | regression predictions versus truth |

### Shape journal

```text
classifier x_test     (240, 2)
y_test, y_pred        (240,)
confusion matrix      (3, 3)
regressor xr_test     (200, 2)
yhat                  (200,)
```

`predict_regressor` returns a 1-D array because `RegressorMLP.forward` squeezes the last axis. Metrics then subtract two vectors of shape `(200,)`.

## From Metrics to the Next Experiment

```mermaid
flowchart TD
  report[Held-out report] --> weak{Where is the weakness?}
  weak -->|one class| cls[Inspect that class and its confusions]
  weak -->|one slice| sl[Inspect that region]
  weak -->|val still rising with n| data[Collect more similar rows]
  weak -->|train high, val flat| model[Change model or regularization]
```

A practical order after this lab:

1. Quote the headline metric on held-out rows.
2. Print the confusion matrix or the residual summary.
3. Score slices that the problem itself suggests.
4. If you need to know whether more data helps, draw a learning curve on training and validation rows.
5. Change one thing, retrain, and repeat the same report.

Do not invent a new slice after seeing test errors and then quote that slice as if it were a pre-registered result. Use test slices for understanding. Use validation slices for decisions.

## Harmonic Mean and Why F1 Uses It

F1 is the harmonic mean of precision and recall:

```text
F1 = 2 * P * R / (P + R)
```

The harmonic mean stays low if either input is low. A class with precision `1.0` and recall `0.1` has F1 near `0.18`, even though the arithmetic mean would be `0.55`. That is the desired behavior: a detector that never fires can look precise on the few times it does fire, and recall exposes the misses.

```text
P=0.986, R=0.875  ->  F1=0.927     blob-A on the seeded run
P=0.857, R=0.900  ->  F1=0.878     blob-C on the seeded run
```

Work blob-A by hand:

```text
2 * 0.986 * 0.875 / (0.986 + 0.875) ≈ 1.7255 / 1.861 ≈ 0.927
```

```mermaid
flowchart LR
  p[Precision] --> h[Harmonic mean]
  r[Recall] --> h
  h --> f1[F1]
```

When you quote one class score, say whether you mean precision, recall, or F1. They answer different operational questions. A harvest alarm that must catch ready trees cares about recall. A crew that cannot waste trips cares about precision.

## Residuals, Not Only Scatter Plots

The predicted-versus-true scatter shows overall agreement. Residuals show leftover structure. After the regression run, compute `yhat - yr_test` and plot residuals against `x0`. If the generator’s noise grows with `|x0|`, the residual cloud should fan out toward the edges.

```text
residual
  |  *                 *
  |    *             *
  |      *    *    *
  |        *  *  *
  +---------------------- x0
         fan shape: error grows with |x0|
```

```mermaid
flowchart TD
  pred[yhat] --> res[residual]
  true[y] --> res
  res --> vsx[Plot residual vs x0]
  vsx --> fan{Fan or curve?}
  fan -->|fan| noise[Heterogeneous noise]
  fan -->|curve| bias[Model missed a bend]
```

Slice MAE already summarized that fan into three numbers. The residual plot is the picture that makes the slice table believable. Use both.

## Validation Versus Test in This Lab

The classifier trains with a validation loader and plots training loss. The headline metrics, confusion matrix, slices, and regression scores use **test** rows. The learning curve uses **validation** accuracy, because it is a model-development plot: it asks whether more training data helps. That split of roles matches Chapter 10. Test answers the final report. Validation answers development questions.

```text
development:  learning curve on val accuracy
final report: test confusion matrix, test slices, test regression metrics
```

If you later tune a threshold or a slice definition, do that on validation rows, then freeze the choice and recompute the test report once.

## Common Mistakes

**Stopping at accuracy.**  
Blob-A recall was `0.875` while accuracy was `0.917`. The headline hid the weaker class.

**Transposing the confusion matrix.**  
Rows are true labels in this lab. A transposed matrix swaps precision and recall.

**Computing metrics on training predictions.**  
The lab scores `x_test`. Training metrics describe fit. They do not describe generalization.

**Macro-F1 versus micro-F1 confusion.**  
Macro averages per-class F1. Accuracy is closer to a micro average. Say which one you printed.

**Slices with tiny n.**  
A slice of 4 rows can swing wildly. Print `n`.

**Learning-curve prefixes on a sorted file.**  
Shuffle first, or the small prefixes are biased.

**Comparing R² across different test sets as if it were MAE.**  
R² depends on the variance of `y` in that set.

**Ignoring RMSE versus MAE.**  
A few large residuals pull RMSE up. Slice MAE showed that large `|x0|` rows carried more error.

**Evaluating in train mode.**  
`predict_classifier` calls `model.eval()`. Keep that.

**Using the test learning curve to choose n.**  
The lab’s curve uses validation accuracy. Test stays the final report.

**Forgetting that blob-C is wider.**  
The generator made C harder. A lower C F1 is a property of the data plus the model. Say both.

A short audit:

```text
1. model.eval() and held-out rows
2. confusion matrix rows = true labels
3. precision, recall, F1 per class
4. slice metrics with n
5. regression metrics in target units
6. learning curve uses validation
7. predicted-versus-true scatter for regression
```

## Exercises

1. **Accuracy by hand.** From the printed confusion matrix, compute accuracy as trace over 240. Confirm `0.917`.

2. **Blob-A recall.** Compute blob-A recall from the matrix: `70 / 80`. Confirm `0.875`.

3. **Blob-C precision.** The model predicted blob-C `10 + 2 + 72 = 84` times, of which 72 were correct. Compute precision and confirm `0.857`.

4. **Macro-F1.** Average the three printed F1 scores and confirm the printed macro-F1.

5. **Swap axes.** Rewrite `confusion_matrix` so rows are predictions. Recompute precision and recall. What swapped?

6. **New slice.** Add a slice for `x0 < -1.0` and report its accuracy and `n`.

7. **Learning-curve budget.** Retrain the learning-curve models for 20 epochs instead of 50. Does the validation curve still rise with `n`?

8. **R² by hand.** Using the printed MSE and the test targets, compute `SS_res` and check R². You will need `y_true.mean()` from a short extra print.

9. **RMSE check.** Confirm that `sqrt(0.228)` is near `0.478`.

10. **Noise slice.** Change the regression noise so it grows with `|x1|` instead of `|x0|`. Re-slice by `|x0|` and by `|x1|`. Which slice family now shows the rising MAE?

11. **Train metrics.** Score the classifier on the training set and compare with test accuracy. Which number belongs in the report?

12. **Inspection memo.** Write a half-page error analysis of the seeded run: headline, weakest class, weakest slice, and whether more data still helped.

## Summary

Evaluation is a report with structure. A confusion matrix names the mistakes. Precision, recall, and F1 describe each class. Macro-F1 averages those class scores. Slice metrics ask whether errors concentrate in a region. Learning curves ask whether more training rows still raise validation accuracy. Regression reports MAE, MSE, RMSE, and R², then repeats the slice habit on residuals.

The seeded classifier scored test accuracy `0.917`. Blob-C had the lowest F1. Near-origin accuracy fell to `0.857`. Validation accuracy on the learning curve rose from `0.893` at 40 rows to `0.947` at 360 rows. The regressor scored MAE `0.359` and R² `0.956`, while outer `|x0|` MAE reached `0.514`. Those sentences together are the evaluation. The headline alone was not.

Chapter 12 leaves tabular points and classifies tiny images with a convolutional network.

## Preview of Chapter 12: Convolutional Neural Networks

Chapter 12 draws 16-by-16 grayscale shapes: horizontal bars, vertical bars, crosses, and squares. A linear baseline flattens the pixels. A tiny CNN keeps the spatial layout, slides 3-by-3 filters, and pools down to a 4-by-4 map. You will compute output sizes by hand, read ASCII previews, compare test accuracy, and inspect first-layer filters.

```mermaid
flowchart LR
  metrics[Chapter 11 held-out report] --> img[Image batches NCHW]
  img --> conv[Convolution and pooling]
  conv --> acc[Per-class test accuracy]
```

Keep per-class accuracy. Chapter 12 prints it for each shape, and it prints one misclassified ASCII image when mistakes remain.
