# Chapter 22 — Ethics and Limitations

> Companion code: `code/ch22_ethics_limitations/main.py`  
> Run from the repository root: `python -m code.ch22_ethics_limitations.main`

A model can post a high overall accuracy and still be unfit for a decision. The training table may under-represent a group. The reported confidence may sit well above the actual hit rate. A feature may copy the label and vanish at deployment. A wide network may memorize a tiny table that a linear baseline already solves. These are measurement problems. This chapter treats them as runnable audits.

The lab prints four audits and a limitation card. Audit 1 trains a classifier on a table with a majority group and a minority group, then reports slice accuracy and the effect of dropping a spurious site-code feature. Audit 2 compares mean predicted confidence with test accuracy and bins reliability. Audit 3 adds a leaked label column, celebrates nothing, and then removes the leak at inference. Audit 4 fits a linear model and a wide MLP on 28 training rows and compares held-out accuracy. The numbers are the lesson. Slogans are not a substitute for a slice table.

## Learning Objectives

After this chapter you should be able to:

- Explain why overall accuracy can hide a weaker slice
- Build a two-group table whose label depends on sensors rather than group identity
- Train a classifier and report overall, majority, and minority accuracy
- Measure the effect of dropping a spurious site-code feature
- Compare mean predicted confidence with empirical accuracy
- Read reliability bins of mean confidence, empirical accuracy, and count
- Describe temperature softening as a change to reported confidence that leaves argmax unchanged
- Construct a leaked-label feature and show the deployment failure when that column is missing
- Fit a linear baseline and a wide MLP on a tiny mostly linear task
- Apply a five-line limitation card before treating a score as a shipping decision

## Motivation: The Score Is Not the Whole Decision

Chapter 11 introduced metrics and error analysis. Chapter 21 reported fusion metrics and moisture slices. Those habits continue here, with sharper failure modes. A crate inspector, a risk score, or a catalog ranker can affect people, inventory, or safety. The model’s job is to support a decision. The auditor’s job is to ask where the support fails.

```mermaid
flowchart TD
  score[overall accuracy] --> slices[slice metrics]
  score --> calib[confidence vs hit rate]
  score --> leak[missing-feature test]
  score --> base[classical baseline]
  slices --> card[limitation card]
  calib --> card
  leak --> card
  base --> card
```

The lab uses synthetic tables so every audit is reproducible. The same measurements apply to real tables. If a slice is weak, a confidence is inflated, a feature cannot exist at decision time, or a linear baseline wins, the overall score is not enough.

## Audit 1: Dataset Bias and Slice Metrics

`make_biased_groups` draws two groups:

| Group | Count | Feature shift | Role |
|-------|-------|---------------|------|
| A | 420 | 0.00 | majority |
| B | 70 | 1.15 | minority, shifted sensors |

Each row has four features: two sensors, a **site code** equal to the group id, and a noise column. The label depends on the sensors:

```text
score = 0.9 * sensor_1 - 0.7 * sensor_2 + noise
y = 1 if score > 0.15 else 0
```

Group identity does not enter the true labeling rule. The site code still correlates with group membership, and group B’s sensors are shifted. A model can use the site code as a shortcut, or it can simply see fewer minority examples and fit the majority region more carefully.

```text
features:  [sensor_1, sensor_2, site_code, noise]
label:     from sensors, not from group id
```

```mermaid
flowchart LR
  sensors[two sensors] --> y[true label]
  group[group A or B] --> site[site code feature]
  group --> shift[shifted sensor distribution]
  site --> model[classifier]
  sensors --> model
  noise[noise column] --> model
  model --> slices[accuracy by group]
```

The lab splits 70 percent for training and the rest for testing, trains a wide MLP, and reports:

```text
=== Audit 1: dataset bias and slice metrics ===
train group counts: A=296  B=47
test  group counts: A=124  B=23
overall positive rate train=0.531
overall test accuracy: 0.891
slice accuracy group A (majority): 0.903
slice accuracy group B (minority): 0.826
slice gap (A - B): 0.077
group B accuracy after dropping site code: 0.870
Read the slice table before celebrating overall accuracy.
```

Overall test accuracy is 0.891. That number looks strong. Group A accuracy is 0.903. Group B accuracy is 0.826. The gap is 0.077. The minority test slice has only 23 rows, so the gap is a noisy estimate, and it is still the number that overall accuracy hid.

```text
accuracy
0.90 | A *
0.89 | overall *
0.83 | B *
     +----------
```

The second training run drops the site-code column and keeps sensors plus noise. Group B accuracy rises from 0.826 to 0.870 on this draw. Removing a spurious group marker can help the minority slice. The audit does not claim that dropping site code always helps. It claims that you should measure the slice before and after.

```text
--- slice table ---
group A n=124  acc=0.903
group B n=23   acc=0.826
group B without site code  acc=0.870
```

`bias_loss.png` stores the first MLP’s training loss. Loss falling is compatible with a slice gap. Training success and slice fairness are different measurements.

### What “bias” means in this lab

The lab’s bias is a data and evaluation issue:

1. Groups are unequal in count
2. Feature distributions differ by group
3. A site-code feature marks the group
4. Overall accuracy is dominated by the majority

The true label rule is the same for both groups. A model can still serve one group worse. Reporting only overall accuracy conceals that.

### Slice design

A useful slice is defined before looking at the test errors, uses a field available at decision time, and reports `n`. Group membership is the slice key here. In Chapter 21 the slice key was moisture. The measurement pattern is the same.

## Audit 2: Overconfidence

A classifier’s softmax probability is a reported confidence. Calibration asks whether that confidence matches reality. If the model says 0.90 on many rows, about 90 percent of those rows should be correct.

`audit_overconfidence` builds a noisy binary task. A teacher logit depends on two features. Then 12 percent of labels are flipped. The flips create irreducible noise: even a good model cannot be correct every time.

A wide MLP trains for 40 epochs. On the test slice the lab prints:

```text
=== Audit 2: overconfidence ===
test accuracy=0.733  mean predicted confidence=0.865
If mean confidence sits well above accuracy, the model is overconfident.
Reliability bins: mean_conf | empirical_acc | count
  0.564 | 0.600 | 20
  0.762 | 0.700 | 20
  0.966 | 0.775 | 80
mean confidence after a simple temperature soften (T=1.8): 0.803
Softening does not change argmax accuracy; it only changes reported confidence.
```

Mean confidence is 0.865. Test accuracy is 0.733. The gap is 0.132. The model is overconfident on this draw.

```text
confidence vs accuracy
0.87 | mean confidence *
0.73 | test accuracy   *
     +----------------
```

### Reliability bins

`expected_calibration_bins` groups test rows by predicted confidence. For each bin it reports mean confidence, empirical accuracy, and count.

```text
bin mean_conf   empirical_acc   count
low    0.564         0.600        20
mid    0.762         0.700        20
high   0.966         0.775        80
```

The high-confidence bin is the warning. Eighty test rows received mean confidence 0.966, and only 77.5 percent of them were correct. A well-calibrated bin would have empirical accuracy near its mean confidence.

```text
reliability sketch
empirical
1.00 |                 ideal diagonal
0.78 |                    *
0.70 |              *
0.60 |         *
     +---------------------- mean conf
      0.56  0.76  0.97
```

Empty bins are skipped in the printout. Always read `count`. A bin of three rows cannot support a calibration claim.

### Temperature softening

The lab applies a simple soften:

```python
tempered = torch.softmax(torch.log(probs.clamp_min(1e-8)) / 1.8, dim=1)
```

Dividing log-probabilities by `T = 1.8` pulls probabilities toward a less extreme distribution. Mean confidence falls from 0.865 to 0.803. Argmax predictions stay the same, so accuracy stays 0.733. Softening changes the reported confidence. It does not repair a wrong decision.

Production calibration often fits `T` on a held-out validation slice. The lab uses a fixed `T` as a sketch. The measurement to remember is the gap between confidence and accuracy, plus the reliability bins.

```mermaid
flowchart TD
  logits[model logits] --> sm[softmax]
  sm --> conf[max probability]
  sm --> pred[argmax]
  pred --> acc[empirical accuracy]
  conf --> gap[compare with accuracy]
  conf --> bins[reliability bins]
  sm --> temp[temperature soften]
  temp --> conf2[lower mean confidence]
```

`overconf_loss.png` stores the training curve. A low training loss can coexist with overconfidence, especially after label noise and a flexible MLP.

### Why overconfidence matters

A downstream rule might say “auto-accept if confidence > 0.95.” On this draw, the high bin’s 0.966 mean confidence did not deliver 0.966 accuracy. An auto-accept rule built on uncalibrated scores would over-trust the model. Reporting confidence without a reliability check is incomplete.

## Audit 3: Leakage

Leakage is a feature that would not be available at decision time, or that copies the answer. Chapter 04 warned about scaling leaks. This audit uses a blunt leak: a column equal to the label.

```python
leak = y.float().unsqueeze(1)
honest = x
leaked = torch.cat([x, leak], dim=1)
```

Two linear models train for 25 epochs, one on three honest features and one on four features that include the leak.

```text
=== Audit 3: leakage reminder ===
honest features test accuracy: 0.917
leaked-label feature test accuracy: 1.000
leaked model when the leak column is missing at inference: 0.775
A near-perfect leaked score is a warning, not a victory.
```

The honest model reaches 0.917. The leaked model reaches 1.000. The perfect score is the leak: the model can read `y` from the extra column.

Deployment then removes the leak. The lab fills the missing column with zeros and scores the leaked model again. Accuracy falls to 0.775, **below** the honest model. The leaked model spent capacity on a column that disappeared. The honest model learned the sensors.

```text
honest test acc          0.917
leaked test acc          1.000   <- warning
leaked, leak missing     0.775   <- deployment reality
```

```mermaid
flowchart TD
  y[label] --> leak[illegal feature]
  x[honest sensors] --> honest[honest model]
  x --> leaked[leaked model]
  leak --> leaked
  leaked --> perfect[test acc 1.000]
  leaked --> missing[leak column zeroed]
  missing --> drop[acc 0.775]
```

### How leaks appear in real tables

Common leaks include:

- a status field written after the decision
- a target-derived aggregate computed on the full dataset
- a future timestamp
- an identifier that is unique to labeled rows
- a preprocessing statistic fit on train plus test

The audit’s missing-column test is a general tool. If a feature cannot exist at decision time, simulate its absence and re-score. A collapse in accuracy is the diagnosis.

A near-perfect score on a messy real problem is also a leak hunt. Perfect accuracy is possible on clean toy tasks. It is rare on noisy operational labels. Ask which column made perfection easy.

## Audit 4: When a Classical Baseline Beats a Deep Net

Deep networks are flexible. Flexibility is useful when the data are plentiful and the pattern is complex. On a tiny, mostly linear table, flexibility can memorize noise.

`make_small_linear_task` draws 80 rows with 16 features. Only the first three features have nonzero true weights. The rest are unused noise features. Labels include modest noise.

The audit uses a local seed, 19, so it stays independent of earlier demos. Only 28 rows are used for training. 52 rows remain for testing.

```text
=== Audit 4: when a classical baseline beats a deep net ===
tiny data: train=28 test=52 features=16
linear train acc=1.000  test acc=0.769
wide MLP train acc=1.000  test acc=0.615
Result: the linear baseline wins on held-out accuracy.
On tiny, mostly linear problems, extra capacity often memorizes noise.
Always fit a simple baseline before declaring a neural net necessary.
```

Both models reach training accuracy 1.000. The linear model’s test accuracy is 0.769. The wide MLP’s test accuracy is 0.615. The MLP memorized the 28 training rows and generalized worse.

```text
                 train acc    test acc
linear            1.000        0.769
wide MLP          1.000        0.615
```

```mermaid
flowchart LR
  tiny[28 training rows] --> lin[linear baseline]
  tiny --> mlp[wide MLP]
  lin --> te[held-out accuracy]
  mlp --> te
  te --> pick[keep the baseline as reference]
```

`linear_small_n.png` and `mlp_small_n.png` store the two training curves. Training loss can look excellent for both. Held-out accuracy is the comparison that matters.

### Capacity, sample size, and problem shape

| Situation | Likely useful model |
|-----------|---------------------|
| tiny n, mostly linear | linear or other classical baseline |
| large n, images | CNN or transfer |
| sequences with memory | RNN, LSTM, GRU, or Transformer |
| mixed modalities | fusion, after a baseline |

The audit does not say neural nets are unnecessary. It says a neural net has to beat a simple baseline on the same split. Chapter 21 already followed that rule with a tabular linear baseline.

If the MLP wins on another seed, the lab still prints that the baseline remains the reference. One draw is not a license to skip the baseline next time.

## Worked Walkthrough of the Lab Code

Open `code/ch22_ethics_limitations/main.py` beside this section. `main()` seeds with 21, stays on CPU, and runs the four audits in order. Each audit prints numbers. `print_audit_card` closes the run.

### Shared helpers

`train_classifier` is a short Adam loop with cross-entropy. `predict` switches to eval mode and returns argmax predictions plus softmax probabilities. `LinearSoftmax` and `WideMLP` are the two model families. The audits reuse them so the measurement code stays visible.

### Stage order

1. Bias and slice metrics
2. Overconfidence and reliability bins
3. Leakage and missing-column inference
4. Linear versus wide MLP on tiny n
5. Limitation card

```text
=== Limitation card ===
1. Report slice metrics, not only overall accuracy.
2. Compare predicted confidence with empirical hit rate.
3. Hunt for features that cannot exist at decision time.
4. Fit a linear or rule baseline on the same split.
5. If the model fails a slice or a missing-feature test, do not ship the overall score.
```

```mermaid
sequenceDiagram
  participant Main
  participant Bias
  participant Conf
  participant Leak
  participant Base
  Main->>Bias: slice A vs B, drop site code
  Main->>Conf: accuracy, mean confidence, bins
  Main->>Leak: honest, leaked, missing leak
  Main->>Base: linear vs wide MLP
  Main->>Main: print limitation card
```

### Figures written by the lab

- `bias_loss.png`
- `overconf_loss.png`
- `linear_small_n.png`
- `mlp_small_n.png`

The leakage audit prints numbers and writes no figure. The missing-column accuracy is the figure of merit.

## Recomputing the Slice Average

The representative bias audit printed:

```text
group A n=124  acc=0.903
group B n=23   acc=0.826
overall        acc=0.891
```

The overall accuracy is the weighted average:

```text
(124 * 0.903 + 23 * 0.826) / 147
= (111.972 + 18.998) / 147
= 130.970 / 147
≈ 0.891
```

That arithmetic is the reason overall accuracy can look healthy while a slice lags. Group A supplies 124 of 147 test rows. A weaker minority slice moves the overall number only a little.

```text
majority weight 124/147 ≈ 0.844
minority weight  23/147 ≈ 0.156
```

Always publish the counts with the slice accuracies. A gap without `n` cannot be interpreted.

## A Tiny Calibration Calculation

Suppose ten test rows have predicted confidence 0.90, and seven of them are correct. Empirical accuracy in that bin is 0.70. The bin is overconfident by 0.20.

```text
gap = mean_confidence - empirical_accuracy
```

The lab’s high bin had mean confidence 0.966 and empirical accuracy 0.775, a gap of about 0.191. Expected calibration error averages such gaps, weighted by bin counts. The lab does not print a single ECE number; the bins themselves are the teaching object. You can compute ECE from the printed rows:

```text
ECE ≈ (20/120)*|0.564-0.600| + (20/120)*|0.762-0.700| + (80/120)*|0.966-0.775|
    ≈ (20/120)*0.036 + (20/120)*0.062 + (80/120)*0.191
    ≈ 0.006 + 0.010 + 0.127
    ≈ 0.143
```

The high bin dominates because it holds 80 of 120 test rows. Calibration work that ignores the heavy bin will miss the operational risk.

```mermaid
flowchart LR
  bins[reliability bins] --> gap[per-bin confidence gap]
  gap --> w[weight by count]
  w --> ece[weighted average gap]
```

## Leak Tests Beyond the Label Column

The lab’s leak is obvious on purpose. Real leak hunts use the same missing-feature pattern on subtler columns:

1. Train with the suspect column
2. Train without it
3. Score the with-column model after zeroing or dropping that column
4. Compare with a time-respecting split if the column is a timestamp

```text
if accuracy collapses when a column is removed at inference,
the model depended on a feature that may not exist at decision time
```

A column that is available at decision time and still improves honest accuracy is a real feature. A column that is a rewritten label is a leak. The missing-column test does not replace domain knowledge; it makes the dependence measurable.

## Baseline Discipline on Tiny Tables

Audit 4’s training accuracy of 1.000 for both models is the trap. Memorizing 28 rows is easy for a wide MLP with 16 inputs. Held-out accuracy separated the models: 0.769 versus 0.615.

```text
train acc answers: can the model fit these rows?
test acc answers:  does the fit travel?
```

When `n` is tiny, prefer the model that travels. Extra hidden units are not free. They spend degrees of freedom on noise features. The lab’s unused 13 noise columns make that temptation concrete.

## From Audits to a Shipping Decision

A shipping decision needs more than a single metric. A practical review packet includes:

```text
1. overall test metrics on a locked split
2. slice table with counts
3. reliability bins or a confidence-accuracy gap
4. a missing-feature or time-travel leak check
5. a simple baseline on the same split
6. a statement of who is affected by false positives and false negatives
```

The lab covers the first five with synthetic numbers. The sixth is a product question. In the capstone, a false keep of a bad crate and a false rework of a good crate have different costs. The confusion matrix made those two errors countable. Ethics starts from countable errors.

### Human review

When confidence is low, or when a slice is weak, a human review queue can catch errors. That queue is useful only if the confidence scores are calibrated enough to rank cases. Audit 2 is the check that makes a review threshold meaningful.

### Documentation

Record the training data window, the slice keys, the baseline score, and the known missing-feature risks. Chapter 20 stored validation accuracy in a checkpoint. A limitation note belongs beside that number.

## Limitations of Deep Learning, Stated as Checks

Deep learning is a powerful function approximator. It is not a guarantee of:

- good performance on under-sampled groups
- calibrated probabilities
- robustness to missing or shifted features
- superiority over a linear model on every table
- causal understanding of the label
- safe behavior outside the training distribution

Each item on that list has a corresponding check in this lab or in earlier chapters. The checks are finite. Passing them does not prove the model is wise. Failing them is enough to stop a ship decision.

```text
training distribution  -->  model  -->  scores
         ^                               |
         |                               v
   shift, slices, missing features, calibration
```

## Hyperparameters and Audit Settings Worth Changing

| Setting | Lab value | What you should observe |
|---------|-----------|-------------------------|
| group B count | 70 | fewer minority rows widen uncertainty |
| site-code drop | sensors + noise | minority accuracy may change |
| label flip rate | 0.12 | more flips lower accuracy and can worsen calibration |
| temperature | 1.8 | larger T lowers mean confidence |
| leak fill value | 0.0 | the missing-column score |
| tiny train size | 28 | smaller n favors the linear baseline |
| seed | 21, audit 4 uses 19 | numbers move; the audit questions stay |

Change one setting, predict the printed comparison, then run.

## Common Mistakes and Debugging Tips

**Celebrating overall accuracy while a slice lags.**  
Print the slice table first.

**Ignoring slice counts.**  
A minority test slice of 23 rows is small. Say so.

**Treating softmax outputs as calibrated probabilities.**  
Compare mean confidence with accuracy and read the bins.

**Assuming temperature scaling improves accuracy.**  
It changes confidence. Argmax stays the same.

**Keeping a feature that copies the label because test accuracy looks perfect.**  
Run the missing-column test.

**Filling a missing leak with zeros and calling the model robust.**  
The lab’s drop from 1.000 to 0.775 is a failure, not a robustness badge.

**Skipping the linear baseline because the MLP trains to 1.000 train accuracy.**  
Held-out accuracy is the comparison. The MLP’s train accuracy of 1.000 was memorization.

**Fitting the baseline on a different split.**  
Use the same rows.

**Changing the generator and the model in one edit.**  
Keep audits interpretable.

**Using test labels to choose slices after seeing errors.**  
Define slice keys in advance.

**Reporting calibration on the training set.**  
Use held-out rows.

**Shipping because four audits “mostly passed.”**  
The limitation card’s last line is the stop rule: a failed slice or missing-feature test blocks the overall score.

A short debugging checklist:

```text
1. print group counts and the slice accuracy table
2. print mean confidence, test accuracy, and reliability bins
3. compare honest, leaked, and missing-leak accuracies
4. compare linear and MLP test accuracy on the tiny table
5. write the limitation card with the actual numbers beside each line
6. if any stop condition fails, do not ship the overall score
```

## Exercises

1. **Slice arithmetic.** From the printed group A and group B accuracies and counts, recompute overall accuracy as a weighted average. Match 0.891 within rounding.

2. **Gap threshold.** Suppose a review rule says “do not ship if the slice gap exceeds 0.05.” Does the representative audit pass?

3. **Site-code ablation.** Re-run audit 1 and record group B accuracy with and without the site code. Did dropping the site code help on your run?

4. **Reliability plot.** Draw the three printed bins with mean confidence on the x-axis and empirical accuracy on the y-axis. Sketch the ideal diagonal.

5. **Temperature sweep.** Apply `T = 1.0`, `1.8`, and `3.0` to the overconfidence probabilities. Record mean confidence. Does argmax accuracy change?

6. **Flip rate.** Raise the label flip rate from 0.12 to 0.30. What happens to accuracy and to the confidence gap?

7. **Softer leak.** Replace the leaked column with `y + 0.05 * noise`. Does test accuracy still look suspiciously high? Does the missing-column test still drop?

8. **Honest missing feature.** Zero one honest sensor at inference and re-score the honest model. Compare the drop with the leaked missing-column drop.

9. **Tiny-n sweep.** Repeat audit 4 with 28, 80, and 200 training rows, keeping a held-out set. At which size does the MLP catch the linear baseline?

10. **Limitation card with numbers.** Fill the five card lines with the representative lab numbers. Mark each line pass or fail using your own shipping thresholds, and state those thresholds.

## Summary

Ethics and limitations, in this lab, are audits with printed numbers. Overall accuracy of 0.891 hid a minority-slice accuracy of 0.826. Mean confidence of 0.865 sat above test accuracy of 0.733, and the high-confidence bin was right only 77.5 percent of the time. A leaked label column produced test accuracy 1.000 and then fell to 0.775 when the leak was missing. On 28 training rows, a linear baseline beat a wide MLP, 0.769 to 0.615, even though both memorized the training set.

The limitation card turns those measurements into a stop rule. Report slices. Compare confidence with hit rate. Hunt for features that cannot exist at decision time. Fit a simple baseline. If a slice or a missing-feature test fails, do not ship the overall score.

This chapter closes the teaching sequence. The models, metrics, and checkpoints from earlier chapters remain useful. They become responsible only when the evaluation asks where they fail.

## Preview: After the Book

The 22 chapters built a path from math and arrays to tensors, pipelines, convolutional and recurrent models, embeddings, attention, Transformers, debugging, deployment, a capstone, and these audits. The next work is yours: pick a small real table or a synthetic task of your own, write a baseline, train a model, save a checkpoint, and run the limitation card.

Keep the study method from the preface. Read the concept, run the lab, change one factor, predict the printout, and verify. When a number looks too good, run the leak audit. When a number looks good on average, print the slices. When a network looks necessary, fit the linear baseline first.
