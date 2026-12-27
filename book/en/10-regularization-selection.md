# Chapter 10 — Regularization and Model Selection

> Companion code: `code/ch10_regularization_selection/main.py`  
> Run from the repository root: `python -m code.ch10_regularization_selection.main`

Chapter 09 showed that a deep MLP can draw a curved boundary. Capacity is useful when the pattern is real. Capacity is dangerous when the training set is small and noisy: the same model can memorize accidents of the sample. This chapter studies that failure, then studies the repairs. Early stopping restores the epoch with the best validation loss. Weight decay penalizes large weights. A smaller architecture lowers capacity. A tiny hyperparameter search chooses among those knobs with validation scores. The test set reports the frozen choice once.

The companion lab trains on a tiny two-moons table. Two interleaving half-circles, 80 training points, additive noise. A wide MLP can drive training accuracy to 1.0. Validation loss tells you when that memorization has gone too far.

## Learning Objectives

By the end of this chapter you should be able to:

- Recognize overfitting from a widening gap between training and validation curves.
- Explain generalization gap as training accuracy minus validation accuracy.
- Implement early stopping with patience and `min_delta`, and restore the best validation checkpoint.
- Add weight decay through the optimizer and describe its effect on the train-validation gap.
- Compare a high-capacity MLP with a tiny MLP on the same noisy split.
- Run a grid search over learning rate and weight decay, selecting by validation loss.
- Keep the test set closed until the search winner is frozen.
- Read paired train/validation plots and a search heatmap.

## How to Run the Lab

From the repository root, after installing `requirements.txt`:

```bash
python -m code.ch10_regularization_selection.main
```

The script seeds the run, trains several wide and tiny models, searches a 3-by-3 grid, and writes figures under `code/ch10_regularization_selection/outputs/`.

```mermaid
flowchart LR
  moons[Tiny two-moons train set] --> over[Wide MLP, no regularization]
  over --> stop[Early stopping]
  over --> decay[Weight decay]
  moons --> tiny[Tiny MLP baseline]
  stop --> search[lr by decay grid]
  decay --> search
  tiny --> search
  search --> test[Held-out test once]
```

## Motivation: A Perfect Training Score Can Be a Warning

On a large, clean table, high training accuracy is often good news. On 80 noisy points, a wide network can store the training labels in its weights. Training loss falls toward zero. Training accuracy reaches 1.0. New points from the same moons process still carry noise the model never needed to ignore. Validation loss rises.

```text
healthy fit                     overfitting

train loss falling              train loss -> 0
val loss falling                val loss falls, then rises
train acc close to val acc      train acc 1.0, val acc lower
```

```mermaid
flowchart TD
  cap[High capacity] --> mem[Memorize training noise]
  small[Small noisy train set] --> mem
  mem --> gap[Train-val gap opens]
  gap --> repair{Repair}
  repair --> es[Early stopping]
  repair --> wd[Weight decay]
  repair --> tiny[Smaller model]
```

Regularization is any deliberate pressure that prefers a simpler fit. Model selection is the protocol that chooses among pressures using validation data. This chapter keeps those two ideas distinct. You may try several regularizers. You may not try them on the test set.

## Core Concepts

### Two moons, three splits, train-only scaling

`make_two_moons` draws two noisy half-circles. Class 0 follows `(cos theta, sin theta)`. Class 1 follows `(1 - cos theta, 0.45 - sin theta)`. Gaussian noise with standard deviation `0.22` jitters every point. The lab draws **independent** train, validation, and test sets from the same generator:

```text
n_train = 80
n_val   = 120
n_test  = 200
```

The training set is small on purpose. The validation set is larger so the selection signal is less jumpy. The test set is larger still so the final report is stable.

`standardize_fit` uses training rows only. Validation and test receive the same mean and std. `train_moons.png` shows the 80 raw training points. Look at that scatter before training. The moons are visible, and the noise is visible too. A model that traces every jitter is overfitting.

```text
class 0: upper moon
class 1: lower moon, shifted
noise:   each point nudged off the ideal curve
```

```mermaid
flowchart LR
  gen[Two-moons generator] --> tr[80 train]
  gen --> va[120 val]
  gen --> te[200 test]
  tr --> stats[Train mean and std]
  stats --> scale[Scale all three sets]
```

### Two architectures

`TinyMLP` is one hidden layer of width 8:

```text
2 -> 8 -> ReLU -> 2 logits
```

`WideMLP` is three hidden layers of width 128:

```text
2 -> 128 -> ReLU -> 128 -> ReLU -> 128 -> ReLU -> 2 logits
```

The wide model has far more parameters than training points. That is the overfitting instrument. The tiny model is the capacity baseline: enough to follow the moons, less able to chase every noisy point.

```mermaid
flowchart TD
  x[2 features] --> tiny[TinyMLP width 8]
  x --> wide[WideMLP width 128 x 3]
  tiny --> logits[2 logits]
  wide --> logits
```

Both models train with Adam, learning rate `1e-2` unless a search cell says otherwise, batch size 16, and `CrossEntropyLoss`. `fit_model` records train and validation loss and accuracy every epoch. Optional early stopping watches validation loss.

### Overfitting, read from the curves

A seeded unregularized wide run printed:

```text
final train acc=1.000  val acc=0.942  test acc=0.960
train loss 0.442 -> 0.0000  val loss min=0.116 at epoch 13, final val loss=0.519
generalization gap (train-val acc)=0.058
```

Training accuracy reached 1.0. Training loss reached `0.0000`. Validation loss bottomed at epoch 13 with value `0.116` and finished at `0.519`. The model kept training for 220 epochs after the validation minimum. Those extra epochs improved the training fit and hurt the validation loss.

```text
val loss
  | *
  |  *
  |    *                 *
  |      *             *
  |        **       **
  |          *******
  +---------------------- epoch
           epoch 13
```

```mermaid
flowchart LR
  e1[Early epochs] --> fit[Learn the moons]
  fit --> best[Val loss minimum]
  best --> mem[Memorize noise]
  mem --> rise[Val loss rises]
```

`overfit_loss.png` and `overfit_acc.png` plot train and validation curves together. Read them as a pair. Accuracy can stay fairly high while loss reveals overconfidence on mistakes. The lab’s generalization gap uses accuracy. The checkpoint rule uses loss. Both belong in the notebook.

The unregularized test accuracy was `0.960`. Test accuracy alone can hide the validation-loss story. A model can still classify many test points correctly after it has become overconfident. Loss and calibration suffer first. Chapter 11 will add more metrics. This chapter already refuses to trust training accuracy.

### Early stopping

Early stopping watches validation loss. If the loss fails to improve by at least `min_delta` for `patience` consecutive epochs, training stops. The lab uses `patience=18` and `min_delta=1e-4`. After the loop, `fit_model` reloads the best state dict, so the returned model is the checkpoint.

```text
improved = val_loss < best_val - min_delta
if improved: save state, stale = 0
else:        stale += 1
if stale >= patience: stop
reload best state
```

```mermaid
flowchart TD
  ep[Epoch] --> va[Val loss]
  va --> better{Improved by min_delta?}
  better -->|yes| save[Save best state, stale=0]
  better -->|no| stale[stale += 1]
  stale --> wait{stale >= patience?}
  wait -->|no| ep
  wait -->|yes| restore[Reload best state]
  save --> ep
```

A seeded early-stopping run printed:

```text
stopped at epoch 31  best epoch 13
restored val loss=0.116  val acc=0.958  test acc=0.960
unregularized final val loss was 0.519; early stopping keeps the epoch-13 checkpoint
```

The best epoch matched the unregularized run’s validation minimum, which is the expected result when both runs share the seed and the same first 13 epochs. Early stopping then waited 18 stale epochs and halted at epoch 31. Restored validation loss returned to `0.116`. The unregularized final validation loss stayed at `0.519`.

Patience is a waiting time. Too small, and you stop during a temporary plateau. Too large, and you waste epochs after the useful minimum. `min_delta` ignores tiny flickers that are smaller than the noise of the validation estimate.

`copy.deepcopy(model.state_dict())` stores tensors that will not change when later epochs update the live weights. A shallow copy would alias storage and silently follow the live model.

### Weight decay

Weight decay adds a penalty that pulls weights toward zero. In Adam, the lab passes `weight_decay=1e-2`. Smaller weights usually mean a smoother function. The training fit becomes a little worse. The validation fit often becomes more stable.

A seeded decay run printed:

```text
weight_decay=1e-2  train acc=0.975  val acc=0.950  test acc=0.955
generalization gap=0.025
```

Training accuracy no longer sat at 1.0. The generalization gap shrank from `0.058` to `0.025`. Test accuracy was `0.955`, close to the other runs. Decay changed the fit even when the final test accuracy barely moved. Read the gap and the loss curves.

```text
no decay:   train acc 1.000, gap 0.058
decay 1e-2: train acc 0.975, gap 0.025
```

```mermaid
flowchart LR
  loss[Cross-entropy] --> total[Training objective]
  decay[Weight decay penalty] --> total
  total --> step[Adam step]
```

Decay is a hyperparameter. Too little, and the wide model still memorizes. Too much, and the model underfits the moons. The search grid includes `0`, `1e-3`, and `1e-2` for that reason.

### Capacity as regularization

A seeded tiny-MLP run printed:

```text
tiny MLP  train acc=0.975  val acc=0.958  test acc=0.960
```

The tiny model never reached perfect training accuracy. Validation and test accuracy matched the better wide-model protocols. On this table, reducing capacity was enough. That will not always be true. Some patterns need width. The habit is to train the small model first and treat extra capacity as a choice that must earn its keep on validation data.

```mermaid
flowchart TD
  tiny[Tiny MLP] --> v1[Val score]
  wide[Wide MLP] --> v2[Val score]
  v1 --> pick{Which val score wins?}
  v2 --> pick
  pick --> test[Score that choice on test]
```

### Hyperparameter search

The lab searches learning rates `{3e-3, 1e-2, 3e-2}` and weight decays `{0, 1e-3, 1e-2}`. Each of the nine cells reseeds, builds a fresh `WideMLP`, trains up to 120 epochs with patience 16, then records validation accuracy, validation loss, and test accuracy. Selection uses **validation loss**. Test accuracy is printed for teaching, and the winner is the cell with the lowest validation loss.

A seeded search printed:

```text
lr=0.003  wd=0      val_loss=0.097  val_acc=0.958  test_acc=0.965  stopped=37
lr=0.003  wd=0.001  val_loss=0.102  val_acc=0.950  test_acc=0.960  stopped=37
lr=0.003  wd=0.01   val_loss=0.109  val_acc=0.950  test_acc=0.950  stopped=110
lr=0.01   wd=0      val_loss=0.116  val_acc=0.958  test_acc=0.960  stopped=29
lr=0.01   wd=0.001  val_loss=0.101  val_acc=0.958  test_acc=0.960  stopped=30
lr=0.01   wd=0.01   val_loss=0.107  val_acc=0.958  test_acc=0.960  stopped=120
lr=0.03   wd=0      val_loss=0.120  val_acc=0.958  test_acc=0.950  stopped=33
lr=0.03   wd=0.001  val_loss=0.086  val_acc=0.958  test_acc=0.955  stopped=25
lr=0.03   wd=0.01   val_loss=0.106  val_acc=0.958  test_acc=0.965  stopped=112

Selected by validation loss: lr=0.03  weight_decay=0.001  val_loss=0.086  val_acc=0.958  held-out test_acc=0.955
```

```text
heatmap of val accuracy, cartoon

wd:     0      1e-3    1e-2
3e-3   0.96    0.95    0.95
1e-2   0.96    0.96    0.96
3e-2   0.96    0.96    0.96
```

Validation accuracy was almost flat across the grid. Validation loss still distinguished the cells. The winner’s test accuracy, `0.955`, was not the highest test number in the printout. That is the point of the protocol. You select with validation. You report test. You do not go back and pick the cell with the best test accuracy.

```mermaid
flowchart TD
  grid[Nine candidates] --> val[Score each on validation]
  val --> win[Keep lowest val loss]
  win --> once[Evaluate that one model on test]
```

`search_heatmap.png` writes validation accuracy. Overlay the printed validation losses in your notes, because the lab selected by loss.

Reseeding every cell matters. Without `set_seed(42)` inside the loop, later cells would inherit a different random stream and the comparison would mix architecture luck with hyperparameter effects.

### The lab summary

```text
overfit wide MLP test acc     : 0.960
early-stopped wide MLP test   : 0.960
weight-decay wide MLP test    : 0.955
tiny MLP test                 : 0.960
search winner test            : 0.955
```

On this seeded draw the test accuracies clustered. The training curves did not. Overfitting was visible in validation loss even when test accuracy stayed near 0.96. A later, noisier table can move test accuracy as well. The protocol stays the same.

## Worked Example: Walking Through the Lab

Open `code/ch10_regularization_selection/main.py` beside this section.

### Step 1 — three independent draws

`main` builds train, val, and test with one `Generator`. Scaling uses training statistics. Three loaders follow: train shuffled, val and test unshuffled.

### Step 2 — overfit demo

A fresh wide model trains 220 epochs with no decay and no patience. The lab prints final accuracies, the validation-loss minimum, the final validation loss, and the generalization gap. Two paired plots are written.

### Step 3 — early stopping

The same wide architecture reseeds and trains with patience 18. After restore, the lab scores validation and test. Compare restored validation loss with the unregularized final validation loss.

### Step 4 — weight decay

A fresh wide model trains 220 epochs with `weight_decay=1e-2`. Compare train accuracy and the gap with the overfit demo.

### Step 5 — tiny baseline

`TinyMLP` trains 220 epochs with no decay. This is the capacity control.

### Step 6 — grid search

Nine cells run. The heatmap uses validation accuracy. The printed winner uses validation loss. Test accuracy of the winner is the held-out report.

### Step 7 — figures

| File | What it shows |
|------|----------------|
| `train_moons.png` | the 80 noisy training points |
| `overfit_loss.png` | wide model train vs val loss |
| `overfit_acc.png` | wide model train vs val accuracy |
| `early_stop_loss.png` | early-stopped train vs val loss |
| `early_stop_val_loss.png` | early-stopped val loss alone |
| `weight_decay_loss.png` | decay run train vs val loss |
| `tiny_mlp_loss.png` | tiny model train vs val loss |
| `search_heatmap.png` | validation accuracy over the grid |

### Shape journal

```text
x_train_s     (80, 2)
batch xb      (16, 2)
logits        (16, 2)
labels        (16,) int64
```

`fit_model` returns histories plus `best_epoch` and `stopped_epoch`. After restore, evaluation uses the best weights.

## A Selection Protocol You Can Reuse

```text
1. Split train / val / test. Fit scalers on train.
2. Train a small baseline.
3. Train the candidate with a validation curve.
4. If val loss rises, add early stopping, decay, or less capacity.
5. Search a small grid with validation scores only.
6. Freeze the winner.
7. Evaluate test once.
8. Report the validation rule and the test score together.
```

```mermaid
flowchart TD
  split[Honest splits] --> base[Small baseline]
  base --> cand[Candidate model]
  cand --> curve[Watch val curve]
  curve --> grid[Small search]
  grid --> freeze[Freeze winner]
  freeze --> test[Test once]
```

Trying twenty ideas and quoting the best test score is a different protocol. That protocol leaks the test set into model selection. This lab prints test scores for every search cell so you can see the temptation. The selected line still follows validation loss.

## Why Validation Loss Moves Before Test Accuracy

The overfit run finished with test accuracy `0.960` even though validation loss had climbed from `0.116` to `0.519`. That pairing is common. Accuracy only cares about argmax. Loss cares about the probability assigned to the true class. After the validation minimum, the wide model can keep the same labels on many points and still become overconfident. A later, slightly different test draw, or a deployment threshold that uses probabilities, will feel that change even if this particular test accuracy stayed high.

```text
epoch 13:   val loss 0.116, labels mostly right, confidence moderate
epoch 220:  val loss 0.519, labels still often right, confidence brittle
```

```mermaid
flowchart LR
  mem[Memorize train noise] --> conf[Sharper train probabilities]
  conf --> loss[Val loss rises]
  loss --> acc[Val accuracy may lag]
```

Quote both curves. Early stopping in this lab watches loss because loss is the more sensitive instrument.

## What Patience Is Waiting For

Validation loss on 120 moons points is noisy. A single epoch can tick up even while the model is still improving. Patience counts consecutive failures to beat the best loss by `min_delta`. The lab’s patience of 18 means the run must see 18 stale epochs before it stops. On the seeded early-stopping run, the best epoch was 13 and the stop epoch was 31. That gap is `18` stale epochs after the last improvement, which matches the patience setting.

```text
epoch 13: improve, stale=0
epoch 14..31: no improvement, stale grows to 18
stop, restore epoch 13
```

If you set patience to 2, a brief plateau can halt a still-useful run. If you set patience to 80, you spend many epochs after the minimum. Plot the validation curve once, then choose patience from the length of typical plateaus.

## Capacity, Decay, and Stopping as Three Pressures

The three repairs in this lab push toward simpler fits in different ways:

| Pressure | What it limits | Lab instrument |
|----------|----------------|----------------|
| Early stopping | how long the wide model trains | patience 18, restore best |
| Weight decay | how large the weights grow | `weight_decay=1e-2` |
| Tiny architecture | how many functions the model can represent | width 8, one hidden layer |

They can be combined. The search grid already combines learning rate, decay, and early stopping. A production protocol often keeps early stopping on, then searches decay and learning rate. This lab separates the pressures first so each curve is readable, then combines them in the grid.

```mermaid
flowchart TD
  wide[Wide MLP] --> stop[Stop at val minimum]
  wide --> decay[Penalize large weights]
  tiny[Tiny MLP] --> simple[Fewer parameters]
  stop --> val[Validation comparison]
  decay --> val
  simple --> val
```

## Common Mistakes

**Selecting by training accuracy.**  
The overfit wide model reached 1.0 and was the worst validation-loss story in the lab.

**Selecting by test accuracy.**  
The search printout includes test scores. Using them to pick the winner leaks the test set.

**Early stopping without restoring the best state.**  
The last epoch after patience is later than the best epoch. Reload the checkpoint.

**Patience of 1 on a noisy validation curve.**  
A single unlucky epoch then stops a still-improving run. The lab waits 18 epochs.

**Weight decay so large that the moons disappear.**  
Underfitting shows up as poor train and val accuracy together.

**Searching on the test set “just to look.”**  
Looking, then changing the grid, is still selection.

**Forgetting to reseed each search cell.**  
Initialization luck then masquerades as a hyperparameter effect.

**Standardizing with validation rows included.**  
Chapter 04’s leakage rule still applies.

**Comparing a 220-epoch unregularized run with a 120-epoch search cell as if the budgets matched.**  
Read each block against its own budget. The search uses early stopping and 120 epochs.

**Trusting a flat accuracy heatmap and skipping loss.**  
The lab’s validation accuracies clustered. Validation loss still picked a winner.

**Evaluating Dropout or BatchNorm in train mode.**  
This lab’s MLPs have neither. The habit from Chapter 09 still belongs in `evaluate`.

A short audit:

```text
1. train set small enough that overfitting is possible
2. val curves plotted with train curves
3. early stopping restores best state
4. search selects on validation
5. test scored after freeze
6. seed reset per candidate
7. scaler fit on train
```

## Exercises

1. **Gap arithmetic.** From the overfit printout, confirm that `1.000 - 0.942 = 0.058`. Compute the decay run’s gap from its printed accuracies.

2. **Patience sweep.** Run early stopping with patience 4 and patience 40. Record `stopped_epoch`, `best_epoch`, and restored val loss.

3. **min_delta.** Set `min_delta=0.01` and describe how the best epoch changes.

4. **Decay sweep.** Train the wide model with decay `0`, `1e-4`, `1e-2`, and `1e-1`. Record train acc, val acc, and gap.

5. **More training noise.** Raise `noise_std` to `0.35`. Does the tiny MLP still match the wide early-stopped test accuracy?

6. **Larger train set.** Set `n_train=400`. Does the unregularized wide model still drive train loss to `0.0000`?

7. **Select by val accuracy.** Using the printed grid, which cell would win if you selected by validation accuracy, breaking ties by val loss? Does it match the lab’s winner?

8. **Test-set temptation.** Which search cell had the highest printed test accuracy? Why is that cell the wrong automatic choice?

9. **Tiny versus wide plot.** Overlay `tiny_mlp_loss.png` and `overfit_loss.png` in your notes. Where do the validation curves diverge?

10. **No restore bug.** Comment out `model.load_state_dict(best_state)` and re-run early stopping. What happens to restored val loss?

11. **Learning rate only.** Search the three learning rates with decay fixed at `0`. Record the validation-loss winner.

12. **Protocol memo.** Write the eight-line selection protocol into your notes and tick each line against `main.py`.

## Summary

Overfitting appears when a high-capacity model memorizes a small noisy training set. Training loss falls toward zero. Validation loss reaches a minimum and then rises. The lab’s unregularized wide MLP hit train accuracy `1.000` and finished with validation loss `0.519` after a minimum of `0.116` at epoch 13.

Early stopping restored that epoch-13 checkpoint and recovered validation loss `0.116`. Weight decay kept training accuracy at `0.975` and shrank the generalization gap. A tiny MLP matched strong test accuracy with less capacity. A 3-by-3 search selected `lr=0.03` and `weight_decay=0.001` by validation loss, then reported test accuracy `0.955`. Test scores printed beside the grid were teaching output. They were not the selection rule.

Chapter 11 keeps trained classifiers and regressors and asks how to measure them: confusion matrices, precision, recall, F1, learning curves, and slice errors.

## Preview of Chapter 11: Metrics and Error Analysis

Chapter 11 trains a three-class MLP and a regressor, then refuses to stop at one accuracy or one MSE. You will build a confusion matrix, compute per-class precision, recall, and F1, draw a learning curve as the training set grows, and slice errors by radius or by `|x0|`. A single headline number can hide a weak class or a noisy region.

```mermaid
flowchart LR
  model[Trained model] --> cm[Confusion matrix]
  model --> curve[Learning curve]
  model --> slice[Slice errors]
  cm --> report[Per-class report]
  curve --> report
  slice --> report
```

Keep the validation protocol from this chapter. Chapter 11’s metrics are how you inspect the frozen model after selection is finished.

## Appendix — Regularization Drill

Re-run the Chapter 10 lab twice with the same seed after changing only one knob:

1. Disable early stopping and train to the maximum epoch count.
2. Enable early stopping with the lab’s default patience.

Write down validation loss at the chosen checkpoint in both runs. The point is not to chase a leaderboard number; it is to feel how “more training” can quietly undo a good validation minimum.

```text
run | early_stopping | best_val_epoch | best_val_loss | final_train_loss
----|----------------|----------------|---------------|-----------------
A   | off            |                |               |
B   | on             |                |               |
```

### Weight-decay intuition sketch

```text
loss_total = loss_data + lambda * ||w||^2
```

Larger `lambda` pulls parameters toward zero. Too small, and the network memorizes noise. Too large, and the model underfits even simple structure. Sweep `lambda` on a log grid when you are unsure.

### Model-selection hygiene

- Choose hyperparameters on validation only.
- Touch the test set once at the end.
- Prefer the simplest model that matches validation quality within a small margin.

### Closing checklist

1. I can sketch an overfit learning-curve pair.
2. I can explain why early stopping needs a validation split.
3. I ran `python -m code.ch10_regularization_selection.main`.
4. I can name one risk of tuning on the test set.

