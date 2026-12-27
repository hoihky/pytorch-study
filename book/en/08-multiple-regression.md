# Chapter 08 — Multiple Regression Networks

> Companion code: `code/ch08_multiple_regression/main.py`  
> Run from the repository root: `python -m code.ch08_multiple_regression.main`

Chapter 07 mapped a feature row to one continuous number. Many tables ask for several numbers at once. A ferry crossing has a duration, a fuel bill, and a deck temperature. Those targets share causes: passenger load, wind, tide, and hour of day. This chapter keeps tabular regression and widens the output. The architecture question becomes whether the targets should share a hidden trunk or grow from separate models.

The companion lab builds a synthetic harbor-ferry log. Four inputs produce three continuous outputs. Three small networks compete. Per-target MAE in original units decides which design earned its parameters.

## Learning Objectives

By the end of this chapter you should be able to:

- Represent a multi-output table as features `(N, F)` and targets `(N, K)`.
- Explain why related targets may share a representation, and when they should not.
- Build an independent linear bank, a shared trunk with one multi-output head, and a shared trunk with separate heads.
- Count parameters for each design and match batch shapes through the forward pass.
- Standardize every input column and every target column with training statistics.
- Train with MSE on the scaled target matrix and report per-target MAE and RMSE after inverse transform.
- Read a grouped bar chart of per-target errors and a three-panel predicted-versus-true figure.
- Choose a multi-output design from validation error.

## How to Run the Lab

From the repository root, after installing `requirements.txt`:

```bash
python -m code.ch08_multiple_regression.main
```

The script seeds with `7`, trains three architectures, prints per-target metrics, and writes figures under `code/ch08_multiple_regression/outputs/`.

```mermaid
flowchart LR
  ferry[Ferry logs] --> split[Train / val split]
  split --> scale[Scale X and Y on train]
  scale --> ind[Independent linear bank]
  scale --> shared[Shared multi-output head]
  scale --> heads[Shared trunk, separate heads]
  ind --> mae[Per-target MAE in original units]
  shared --> mae
  heads --> mae
```

## Motivation: One Row, Several Answers

A single-output model answers one question. Operations often need a bundle:

- How many minutes will this crossing take?
- How many liters of fuel will it burn?
- How many degrees will the deck warm?

Training three unrelated notebooks can work. It also triples the data plumbing and throws away the fact that wind and congestion push duration and fuel in related directions. A multi-output network sees one input row and emits a vector.

```text
passengers  wind_knots  tide_m  hour  |  crossing_min  fuel_liters  deck_rise_c
     120         14.0     0.4  8.5   |         27.1         19.4          1.2
      45          3.0    -0.6 13.0   |         20.4         12.1          1.5
     160         22.0     1.1 17.5   |         31.8         24.6          1.8
```

```mermaid
flowchart TD
  x[Four ferry inputs] --> model[Multi-output network]
  model --> t1[crossing minutes]
  model --> t2[fuel liters]
  model --> t3[deck rise C]
```

The teaching point is the design choice. Independent models cannot share. A shared trunk can reuse hidden features. Separate heads after that trunk can still specialize. The lab trains all three and lets validation MAE speak.

## Core Concepts

### Multi-input, multi-output shapes

The lab draws 420 ferry rows. After a 75 / 25 split:

```text
train X=(315, 4) Y=(315, 3)
val   X=(105, 4) Y=(105, 3)
```

`F = 4` inputs: passengers, wind in knots, tide in meters, hour of day.  
`K = 3` targets: crossing minutes, fuel liters, deck temperature rise.

A batch of size 32 therefore carries:

```text
xb  (32, 4)
yb  (32, 3)
pred (32, 3)
```

`nn.MSELoss()` averages squared error over every entry of the `(32, 3)` residual. Each target column contributes to the same scalar. That is convenient and slightly dangerous: a target with a huge raw scale would dominate the mean. The lab standardizes each target column so the three outputs enter the loss on comparable footing.

```mermaid
flowchart LR
  X["X (N, 4)"] --> net[Network]
  net --> Yhat["Y_hat (N, 3)"]
  Y["Y (N, 3)"] --> loss[MSE over all entries]
  Yhat --> loss
```

Printed training means on a seeded run:

```text
input means:  passengers 99.621, wind_knots 13.505, tide_m 0.14, hour 13.319
target means: crossing_min 28.916, fuel_liters 20.126, deck_rise_c 1.318
```

Deck rise lives near 1.3. Crossing time lives near 29. Without target scaling, MSE would listen mostly to minutes and liters.

### Why targets can share a trunk

Look at the generator, which you may read after training. Crossing time grows with passengers, wind, absolute tide, and a congestion bump around morning and evening rush. Fuel grows with passengers, wind, positive tide, congestion, and a wind-passenger interaction. Deck rise grows with passengers and afternoon hour, and falls with wind.

```text
shared causes
  passengers --> duration, fuel, deck
  wind       --> duration, fuel, deck (deck cools)
  congestion --> duration, fuel
  tide       --> duration, fuel, deck
```

A hidden unit that learns “this is a windy rush-hour crossing” is useful to more than one output. Sharing that unit is the argument for a trunk. The argument against sharing is interference: a representation that helps fuel might hurt deck temperature if the trunk is too narrow or the targets conflict. Separate heads after a shared trunk are a compromise. Fully independent models are the other extreme.

```mermaid
flowchart TD
  q{Do targets share causes?}
  q -->|yes| share[Try a shared trunk]
  q -->|no, or they conflict| sep[Keep separate models]
  share --> heads{Need target-specific readout?}
  heads -->|mild| one[One multi-output linear head]
  heads -->|yes| many[One small head per target]
```

### Design 1: independent linear bank

`IndependentLinearBank` builds one `nn.Linear(4, 1)` per target and concatenates the three columns:

```python
pieces = [head(x) for head in self.heads]
return torch.cat(pieces, dim=1)
```

```text
x (B, 4)
  -> head_0 -> (B, 1)
  -> head_1 -> (B, 1)
  -> head_2 -> (B, 1)
  -> concat -> (B, 3)
```

```mermaid
flowchart LR
  x[4 inputs] --> h0[Linear head 0]
  x --> h1[Linear head 1]
  x --> h2[Linear head 2]
  h0 --> cat[Concatenate]
  h1 --> cat
  h2 --> cat
  cat --> y[3 outputs]
```

No parameter is shared. Each target gets its own slopes and bias. Parameter count:

```text
3 * (4*1 + 1) = 15
```

The lab prints `params=15`. This bank is three copies of the Chapter 07 linear regressor, trained together because the loader yields all three targets at once. Because each head is linear, the bank still cannot represent the congestion bumps or the wind-passenger interaction except as average slopes.

### Design 2: shared trunk and one multi-output head

`SharedMultiOutput` builds a two-layer ReLU trunk of width 24, then one `nn.Linear(24, 3)`:

```text
x (B, 4)
  -> Linear 4 -> 24, ReLU
  -> Linear 24 -> 24, ReLU
  -> Linear 24 -> 3
  -> (B, 3)
```

```mermaid
flowchart LR
  x[4 inputs] --> t1[Linear 24 + ReLU]
  t1 --> t2[Linear 24 + ReLU]
  t2 --> head[Linear 3]
  head --> y[3 outputs]
```

The last layer’s weight matrix has shape `(3, 24)` in mathematical layout, stored by PyTorch as `(3, 24)` for `nn.Linear(24, 3)`. Each output is a different linear readout of the **same** 24 hidden features.

Parameter count, width 24:

```text
Linear 4 -> 24:   4*24 + 24 = 120
Linear 24 -> 24: 24*24 + 24 = 600
Linear 24 -> 3:  24*3  +  3 =  75
total                         795
```

The lab prints `params=795`. Most of those parameters live in the trunk. The three outputs share that investment.

### Design 3: shared trunk and separate heads

`SharedTrunkSeparateHeads` keeps the same trunk and replaces the single 3-wide head with three `nn.Linear(24, 1)` heads:

```python
hidden = self.trunk(x)
pieces = [head(hidden) for head in self.heads]
return torch.cat(pieces, dim=1)
```

```mermaid
flowchart LR
  x[4 inputs] --> trunk[Shared ReLU trunk]
  trunk --> h0[Head crossing]
  trunk --> h1[Head fuel]
  trunk --> h2[Head deck]
  h0 --> cat[Concatenate]
  h1 --> cat
  h2 --> cat
```

Parameter count:

```text
trunk: 120 + 600 = 720
three heads: 3 * (24*1 + 1) = 75
total: 795
```

The lab prints `params=795` again. Designs 2 and 3 have the **same** parameter count. Design 2 packs the readout into one matrix multiply. Design 3 uses three smaller modules. With a linear readout and no extra hidden layer in the heads, the two designs span the same family of functions: each output is still a linear map of the shared hidden vector. Training dynamics can still differ, because initialization and gradient paths through `ModuleList` are not identical to one fused layer. The lab’s job is to measure that difference on this table.

If the heads themselves contained nonlinear layers, the families would diverge. This chapter keeps the heads linear so the comparison stays clean.

### Scaling inputs and targets

`FeatureScaler` is the Chapter 07 scaler, reused for both `X` and `Y`. Fit on training rows. Transform train and validation. After prediction, `y_scaler.inverse_transform` restores minutes, liters, and degrees.

```text
Y_scaled = (Y - mean_train) / std_train     per column
Y_raw    = Y_scaled * std_train + mean_train
```

```mermaid
flowchart TD
  tr[Train rows] --> xs[Fit X scaler]
  tr --> ys[Fit Y scaler]
  xs --> xtr[Scale train and val X]
  ys --> ytr[Scale train and val Y]
  ytr --> train[Train on scaled Y]
  train --> pred[Predict scaled Y]
  pred --> inv[Inverse Y scaler]
  inv --> report[MAE and RMSE per target]
```

`nn.MSELoss` on scaled targets treats a one-standard-deviation miss on deck rise as comparable to a one-standard-deviation miss on crossing time. After inverse transform, MAE returns to original units, so a 0.14 liter error and a 0.83 minute error can be read as physical quantities. Do not average those original-unit MAEs without noticing that the units differ. The lab still prints `mean MAE` as a rough summary, and the per-target lines are the honest report.

### Training and per-target metrics

`train_multioutput` uses Adam at learning rate `0.015` for 90 epochs, batch size 32, MSE on scaled targets. It logs epoch 1, every 30th epoch, and the last epoch. Validation loss is computed on scaled targets. Human metrics are computed after inverse transform:

```python
mae  = mean(|pred_raw - y_raw|, axis=0)     # shape (3,)
rmse = sqrt(mean((pred_raw - y_raw)^2, axis=0))
```

Reducing along axis 0 keeps one number per target. Reducing along axis 1 would mix minutes with liters.

```text
axis=0: one MAE per target     correct
axis=1: one MAE per ferry row  different question
```

### Reading the lab’s seeded comparison

A seeded CPU run printed:

```text
Independent linear bank  params=15
  crossing_min    MAE=0.9468  RMSE=1.1894
  fuel_liters     MAE=0.4468  RMSE=0.5607
  deck_rise_c     MAE=0.1402  RMSE=0.1786
  mean MAE=0.5113

Shared trunk + one multi-output head  params=795
  crossing_min    MAE=0.8319  RMSE=1.0292
  fuel_liters     MAE=0.4724  RMSE=0.6311
  deck_rise_c     MAE=0.1339  RMSE=0.1703
  mean MAE=0.4794

Shared trunk + separate heads  params=795
  crossing_min    MAE=0.7307  RMSE=0.9574
  fuel_liters     MAE=0.5138  RMSE=0.6441
  deck_rise_c     MAE=0.1285  RMSE=0.1604
  mean MAE=0.4577
```

```text
mean validation MAE
independent linear : 0.5113
shared multi-output: 0.4794
shared + heads     : 0.4577
```

Read the table target by target.

- Crossing time improved as the model gained a nonlinear trunk: `0.95` to `0.83` to `0.73` minutes MAE.
- Deck rise also improved slightly with the shared models.
- Fuel liters were already fit well by the linear bank (`0.45`). The shared models did not win that column on this run.

The mean MAE favored the shared designs because crossing time, the hardest linear target, improved enough to outweigh a small fuel regression. A deployment that cared only about fuel might still keep the linear bank. Multi-output evaluation is a vector, and the report should stay a vector.

```text
per-target MAE, cartoon bars

crossing  | ████████ independent
          | ███████  shared head
          | ██████   separate heads

fuel      | ████     independent   (best on this run)
          | █████    shared
          | █████    heads

deck      | ██       all three close
```

## Worked Example: Walking Through the Lab

Open `code/ch08_multiple_regression/main.py` beside this section.

### Step 1 — seed, device, outputs

`main` calls `set_seed(7)`, selects a device, and creates `outputs/`. The seed differs from Chapter 07 on purpose: each lab is independently reproducible.

### Step 2 — ferry table

`make_ferry_batch` samples passengers in `[20, 180]`, wind in `[0, 28]`, tide in `[-1.2, 1.6]`, and hour in `[6, 21]`. Rush and evening congestion are clipped ramps. Crossing, fuel, and deck rise each mix those drivers with Gaussian noise. After you have trained, read the generator and mark which targets share congestion and which target cools with wind.

### Step 3 — split, scale, one shared loader

The three models reuse the **same** training loader of scaled `(X, Y)` pairs. That keeps the data order and batching identical. Each `run_model` call constructs a fresh architecture and a fresh Adam optimizer.

### Step 4 — count, train, inverse, score

`run_model` prints the parameter count, trains, predicts on scaled validation inputs, inverse-transforms, and prints per-target MAE and RMSE. It returns the scaled validation-loss history, the raw predictions, and the MAE vector for later plots.

### Step 5 — one training log

A seeded shared-head run printed:

```text
--- Shared trunk + one multi-output head  params=795 ---
  epoch 001  train=0.6638  val=0.1988
  epoch 030  train=0.0370  val=0.0444
  epoch 060  train=0.0361  val=0.0520
  epoch 090  train=0.0284  val=0.0437
```

Those losses are scaled MSE values. The later MAE lines are original units. The independent bank’s scaled validation MSE settled near `0.052`. The shared models reached the mid-`0.04` range. Scaled loss and original-unit MAE usually move together; they answer slightly different questions because MAE is per target and in physical units.

### Step 6 — figures

| File | What it shows |
|------|----------------|
| `independent_loss.png` | independent bank scaled val MSE |
| `shared_head_loss.png` | shared multi-output scaled val MSE |
| `separate_heads_loss.png` | separate-heads scaled val MSE |
| `per_target_mae.png` | grouped bars of original-unit MAE |
| `shared_pred_vs_true.png` | three scatter panels for the shared head |
| `heads_pred_vs_true.png` | three scatter panels for separate heads |

```text
predicted vs true panel

  pred
    |        *
    |     * *
    |   **
    | **
    +---------- true
```

On `per_target_mae.png`, compare bars within one target. Crossing-time bars are taller than deck-rise bars because the units and the noise differ. A shorter bar on the same target is the improvement that matters.

### Shape journal

```text
raw X                 (315, 4)
scaled X              (315, 4)
raw Y                 (315, 3)
scaled Y              (315, 3)
batch xb              (32, 4)
trunk hidden          (32, 24)
prediction            (32, 3)
per-target MAE        (3,)
```

If a head returns `(32,)` and concatenation uses `dim=1`, the cat fails or invents a wrong layout. The lab keeps every head output as `(B, 1)`.

## Independent Models Versus Shared Trunks

```mermaid
flowchart TD
  start[Multi-output table] --> scale[Scale X and Y on train]
  scale --> base[Train independent linear bank]
  base --> need{Val MAE acceptable on every target?}
  need -->|yes| keep[Keep the bank]
  need -->|no| trunk[Train a shared trunk]
  trunk --> cmp[Compare per-target MAE]
  cmp --> pick[Keep the design that meets each target's budget]
```

Use this order on a new table:

1. Scale inputs and targets with training statistics.
2. Train the independent linear bank as the baseline.
3. If any target still shows leftover curvature or interaction error, train a shared trunk.
4. Compare per-target MAE. A win on the mean can hide a loss on the target you care about.
5. Keep the simpler design when the gaps are tiny.

Shared trunks save duplicated feature learning. They also couple the targets: a bad batch for fuel still updates the trunk that deck rise uses. Watch every target’s curve when you change width or learning rate.

## Why Crossing Time Was the Hard Target

The generator makes crossing time depend on `abs(tide)` and on a congestion bump that rises in the morning and again in the evening. A linear bank can learn an average tide slope and an average hour slope. It cannot fold the tide axis at zero, and it cannot raise the prediction in two separate rush windows. Those leftovers land in crossing-time MAE.

Fuel shares some of those drivers and also includes a wind-passenger interaction. On the seeded run the linear bank still posted the best fuel MAE. That can happen when the interaction is mild relative to the linear wind and passenger terms, and when the shared models spend capacity on the harder crossing surface. Deck rise is smoother: passengers, afternoon hour, wind cooling, and positive tide. All three models landed near `0.13` to `0.14` degrees MAE.

```text
target difficulty, seeded lab

crossing_min   linear leftover curvature and rush bumps
fuel_liters    mostly linear, mild interaction
deck_rise_c    mostly linear, small noise
```

```mermaid
flowchart TD
  hour[Hour of day] --> rush[Morning and evening congestion]
  tide[Tide] --> fold[Absolute or positive-part tide]
  rush --> cross[Crossing time]
  fold --> cross
  rush --> fuel[Fuel]
  wind[Wind] --> fuel
  wind --> deck[Deck rise]
```

When you read a multi-output report, ask which target still has structured leftover error. A mean improvement that comes only from the easy targets is a weak reason to ship a larger trunk.

## One Loss, Three Gradients

`nn.MSELoss()` on a `(B, 3)` prediction returns one scalar. Backward then sends gradient into every head and, for the shared models, into the trunk. The trunk therefore receives a sum of target-specific signals.

```text
loss = mean over batch and over 3 targets of squared residual

d(loss)/d(trunk) = contribution from crossing
                 + contribution from fuel
                 + contribution from deck
```

If one target’s scaled residuals are systematically larger, that target shouts louder at the trunk. Standardization is what keeps the three shouts in the same range. After standardization, a stubborn target can still dominate if the model fits the other two quickly and leaves large residuals on the third. Watch per-target validation MAE during training if you extend the lab. The current script prints those numbers only at the end; adding a per-target log every 30 epochs is a useful exercise.

```mermaid
flowchart BT
  cross[crossing residual] --> loss[shared MSE]
  fuel[fuel residual] --> loss
  deck[deck residual] --> loss
  loss --> trunk[trunk gradients]
  loss --> heads[head gradients]
```

Independent heads avoid that coupling. Each linear head hears only its own residual. The price is duplicated reading of the four inputs and no shared nonlinear features.

## Validation Loss Versus Original-Unit MAE

The training curves plot scaled validation MSE. The summary prints original-unit MAE. Both are useful. Scaled MSE is the quantity the optimizer actually reduced. Original-unit MAE is the quantity a ferry operator can interpret.

A model can improve scaled MSE and still lose on one original-unit target if the inverse transform stretches that column. Always inverse-transform before the report you show to a human. Keep the scaled curve for debugging the optimizer.

```text
during training:   watch scaled val MSE for optimization health
after training:    invert, then quote minutes, liters, degrees
```

## Common Mistakes

**Leaving targets on raw scales.**  
Crossing minutes then dominate MSE. Standardize each target column, or weight the loss on purpose.

**Inverse-transforming with validation statistics.**  
Fit the target scaler on train. Reuse it at evaluation.

**Reporting only mean MAE.**  
Fuel can worsen while the mean improves. Print the vector.

**Reducing MAE along the wrong axis.**  
`axis=0` gives one score per target.

**Concatenating head outputs on `dim=0`.**  
That stacks rows. Multi-output columns need `dim=1`.

**Assuming equal parameter counts mean identical training.**  
Designs 2 and 3 both have 795 parameters and can still land on different validation MAE.

**Skipping the linear bank.**  
If three lines already meet the budget, a 795-parameter trunk is optional.

**Comparing scaled val MSE of one model with original-unit MAE of another.**  
Keep the comparison inside one metric family.

**Forgetting that deck rise, fuel, and minutes have different units.**  
A mean of those MAEs is a rough index. The per-target lines carry the physical meaning.

**Training three models on three different splits.**  
The lab reuses one split and one loader so architecture is the changing variable.

A short audit:

```text
1. X is (N, 4), Y is (N, 3)
2. scalers fit on train only
3. predictions have shape (N, 3)
4. inverse transform before MAE
5. MAE reduced over rows, one value per target
6. linear bank trained as baseline
7. every target reported
```

## Exercises

1. **Parameter counts.** Change `TRUNK_WIDTH` from 24 to 12. Compute the new shared-model parameter count by hand and confirm against the printout.

2. **Fuel column.** From the seeded summary, which architecture won fuel MAE? Which won crossing MAE? Write two sentences a ferry operator could use.

3. **No target scaling.** Train with scaled X and raw Y. Record scaled-or-raw validation MSE and the per-target MAE after any needed inverse. Which target dominates the unscaled loss?

4. **Linear shared head.** Replace the trunk in `SharedMultiOutput` with a single `nn.Linear(4, 3)`. How does that differ from `IndependentLinearBank`?

5. **Nonlinear heads.** Add a ReLU hidden layer of width 8 inside each separate head. Do parameter counts still match the fused head? Does fuel MAE move?

6. **Congestion residual.** Plot crossing-time residuals of the linear bank against hour. Do you see bumps near morning and evening?

7. **Width and interference.** Train the shared head with width 4 and with width 48. Does a narrow trunk hurt one target more than the others?

8. **Mean versus vector.** Invent a case where mean MAE improves while fuel MAE worsens. Use the lab’s three MAE vectors as a starting point.

9. **Batch shapes.** Print `pred.shape` inside `train_multioutput` for the first batch of each architecture.

10. **Hour feature.** Remove the `hour` column, retrain the three models, and record crossing MAE. Which design loses more?

11. **RMSE check.** Confirm that `RMSE >= MAE` on each printed target line. Explain why that inequality holds.

12. **Design memo.** Write a half-page recommendation for this ferry table: which model you would ship, which metric you would monitor, and which target still has the largest leftover error.

## Summary

Multiple regression maps one feature row to several continuous targets. The table becomes `X` of shape `(N, F)` and `Y` of shape `(N, K)`. Independent linear heads are the baseline: few parameters, no sharing, no curvature. A shared trunk learns hidden features once and reads out every target from that representation. Separate linear heads after the same trunk keep the same parameter count as one fused multi-output layer, and training can still land on a different validation score.

Scale each input and each target with training statistics. Train with MSE on the scaled targets. Inverse-transform. Report MAE and RMSE per target in original units. The ferry lab’s seeded means were `0.5113`, `0.4794`, and `0.4577` for the independent bank, the fused head, and the separate heads. Crossing time drove most of that ranking. Fuel stayed competitive on the linear bank. The honest report kept all three targets visible.

Chapter 09 leaves multi-output regression and studies deeper classifiers: depth, activations, initialization, BatchNorm, and Dropout.

## Preview of Chapter 09: Deep MLPs

Chapter 09 builds a three-hidden-layer classifier on a lantern-and-halo dataset that no straight line can separate. You will compare activations, probe initialization by measuring hidden standard deviation, and watch BatchNorm and Dropout change training. The decision-surface plots will show a curved boundary that the linear baseline cannot draw.

```mermaid
flowchart LR
  mlp[Chapter 07 and 08 MLPs] --> deep[Deeper hidden stacks]
  deep --> act[Activation and init choices]
  act --> bn[BatchNorm and Dropout]
  bn --> surf[Decision surfaces]
```

Keep the habit of a linear baseline. Chapter 09’s linear classifier sits near chance on the halo task, which is the evidence that depth is doing real work.
