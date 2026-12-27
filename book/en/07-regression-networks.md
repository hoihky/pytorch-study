# Chapter 07 — Regression Networks

> Companion code: `code/ch07_regression_networks/main.py`  
> Run from the repository root: `python -m code.ch07_regression_networks.main`

Chapter 06 chose losses and optimizers on small full-batch toys. This chapter puts those instruments to work on **single-output regression**: several numeric inputs, one continuous target. The model is either a linear map or a shallow multilayer perceptron. The training loop is the Chapter 05 loop. The new questions are architectural and numeric. When is a line enough? What happens if the inputs keep their raw units? How do you report error in the original target units after the network trained on scaled values?

The companion lab predicts greenhouse stem length from lamp hours, humidity, and fertilizer. The generator is original to this book. The workflow transfers to any table whose answer is a quantity.

## Learning Objectives

By the end of this chapter you should be able to:

- Frame a table as single-output regression with features `(N, F)` and targets `(N, 1)`.
- Build a linear regressor and a one-hidden-layer MLP with `nn.Module`.
- Count parameters for both models and match batch shapes through the forward pass.
- Explain why a ReLU hidden layer can fit curvature and interactions that a linear map misses.
- Standardize features and targets with statistics fit on the training split only.
- Train the linear model with SGD on raw data and on scaled data, and explain the learning-rate difference.
- Train the MLP with MSE or MAE, then report MSE, MAE, and RMSE in centimeters.
- Inverse-transform predictions before quoting human-readable errors.
- Read predicted-versus-true plots and leftover residual curvature.

## How to Run the Lab

From the repository root, after installing `requirements.txt`:

```bash
python -m code.ch07_regression_networks.main
```

The script seeds the run, trains four models, prints a validation summary, and writes figures under `code/ch07_regression_networks/outputs/`.

```mermaid
flowchart LR
  table[Greenhouse table] --> split[Train / val split]
  split --> scale[Train-only scalers]
  scale --> raw[Linear SGD on raw data]
  scale --> lin[Linear SGD on scaled data]
  scale --> mse[MLP trained with MSE]
  scale --> mae[MLP trained with MAE]
  raw --> report[cm metrics and plots]
  lin --> report
  mse --> report
  mae --> report
```

## Motivation: The Answer Is a Quantity

Many useful questions ask for a number:

- How long will this stem be on Friday?
- How many minutes will a bake cycle take?
- How many liters will a tank hold after the fill?

The inputs are measurements. The output is continuous. Classification would force those answers into bins. Regression keeps the magnitude.

```text
lamp_hours   humidity_pct   fertilizer_g   |   stem_cm
    11.2            64.0            1.8    |     22.4
     4.5            81.5            3.1    |     18.9
    14.0            42.0            0.7    |     16.1
```

```mermaid
flowchart LR
  x[Three measurements] --> f[Regression network]
  f --> yhat[Predicted stem length]
  yhat --> loss[Compare with measured length]
  loss --> upd[Update weights]
```

A healthy first instinct is to fit a line. A linear model is the baseline. The rest of the chapter asks whether the greenhouse surface is curved, and whether raw units fight the optimizer before either model gets a fair chance.

## Core Concepts

### Single-output regression as a shape contract

The lab draws `N_SAMPLES = 360` plants. Features have shape `(360, 3)`. Targets have shape `(360, 1)`. The extra target axis is deliberate: `nn.Linear(..., 1)` returns `(B, 1)`, and matching shapes prevent a silent broadcast between `(B, 1)` and `(B,)`.

```text
train X=(270, 3) y=(270, 1)
val   X=(90, 3) y=(90, 1)
```

The split keeps the first 75 percent of rows for training and the rest for validation. The generator already shuffled through the random draws. Later chapters keep a third test portion; this lab uses validation as the held-out report so the four-way comparison stays short.

| Task | Last layer | Train loss | Report |
|------|------------|------------|--------|
| Binary class | 1 or 2 logits | BCE or CE | accuracy, recall |
| Single-output regression | 1 linear unit | MSE or MAE | MAE, RMSE |
| Multi-output regression | K linear units | MSE over K | per-target MAE |

Chapter 08 widens the last layer. This chapter keeps one output so the plots stay easy to read.

### The linear regressor

A linear model computes

```text
stem_hat = w1 * lamp + w2 * humidity + w3 * fertilizer + b
```

In matrix form, a batch `X` of shape `(B, 3)` becomes `X W + b` with `W` of shape `(3, 1)`. PyTorch stores that map in `nn.Linear(3, 1)`. The lab wraps it so every experiment can call the same training function:

```python
class LinearRegressor(nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)
```

```mermaid
flowchart LR
  lamp[lamp hours] --> sum[weighted sum + bias]
  hum[humidity] --> sum
  fert[fertilizer] --> sum
  sum --> stem[stem length]
```

Parameter count: `3 * 1 + 1 = 4`. Four numbers can tilt a plane. They cannot bend it.

The lab’s generator is deliberately a little curved. Stem length rises with lamp hours, then the gain eases and turns down when the lamps stay on too long. Fertilizer also interacts with lamp hours. A linear model can learn average slopes. The leftover error is systematic.

```text
stem versus lamp hours, other inputs near average

  stem
    |              ****
    |          ****
    |       ***
    |     **
    |   **
    | **
    +------------------- lamp hours
         a line keeps climbing
         the true curve rises, then eases
```

Train the linear baseline anyway. If it already meets the error budget, extra capacity is optional. If the residual plot still bends, the MLP has a job.

### The shallow MLP

A shallow MLP in this chapter means one hidden layer, one nonlinearity, one linear readout:

```text
h     = ReLU(X W1 + b1)     shape (B, 16)
y_hat = h W2 + b2           shape (B, 1)
```

```python
class ShallowMLP(nn.Module):
    def __init__(self, in_features: int, hidden_width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
```

ReLU keeps the positive part of each hidden score and zeros the rest:

```text
ReLU(z) = max(z, 0)

      |     /
      |    /
      |   /
      |  /
------+---------- z
```

Different hidden units activate on different regions. The readout mixes those pieces into a bent surface.

```mermaid
flowchart LR
  x[3 inputs] --> fc1[Linear 3 to 16]
  fc1 --> relu[ReLU]
  relu --> fc2[Linear 16 to 1]
  fc2 --> y[stem length]
```

Parameter count with width 16:

```text
first layer:  3*16 + 16 = 64
readout:     16*1  +  1 = 17
total:                    81
```

Shapes through one batch:

```text
X        (32, 3)
hidden   (32, 16)
ReLU     (32, 16)
y_hat    (32, 1)
y        (32, 1)
```

Eighty-one parameters is still a small model. A few hundred rows can train it on a laptop.

### MSE, MAE, RMSE, and the train-versus-report split

Chapter 06 defined the training losses. This lab uses them as regression objectives and then reports three metrics in original units:

```text
MSE  = mean( (y_hat - y)^2 )
MAE  = mean( |y_hat - y| )
RMSE = sqrt(MSE)
```

RMSE lives in centimeters. If RMSE is `0.53`, a typical squared-error summary is about half a centimeter.

```mermaid
flowchart TD
  pred[y_hat] --> res[residual]
  true[y] --> res
  res --> mse[MSE]
  res --> mae[MAE]
  mse --> rmse[RMSE]
```

The lab trains one MLP with `nn.MSELoss()` and another with `nn.L1Loss()`. After training, both models are scored with MSE, MAE, and RMSE in centimeters. Train with the cost you mean. Report several metrics. Say which loss was used during training.

```text
true stem 20.0 cm
model A   21.5 cm    abs 1.5    square 2.25
model B   24.0 cm    abs 4.0    square 16.0

MSE punishes model B much more than MAE does.
```

### Feature scaling and target scaling

The lab prints raw training statistics:

```text
raw feature means: [ 8.918 62.989  2.265]
raw feature stds:  [ 4.129 16.791  1.218]
```

Humidity lives near 63 with a spread of about 17. Fertilizer lives near 2.3 with a spread of about 1.2. Gradient descent updates a weight in proportion to the input that multiplies it. One learning rate then has to serve columns with very different numeric sizes.

```text
unscaled cartoon

  loss
    | \                    /
    |  \                  /
    |   \______          /
    |          \________/     long valley along the large-scale axis
    +------------------------
```

Standardization uses training statistics only:

```text
x_scaled = (x - mean_train) / std_train
```

After the lab’s scaler:

```text
scaled feature means: [ 0.  0. -0.]
scaled feature stds:  [1. 1. 1.]
target mean=21.808  std=6.879
```

The target is standardized too. The network then predicts a z-score of stem length. Metrics convert back to centimeters before they are printed.

```mermaid
flowchart TD
  split[Split train and val] --> fit[Fit scalers on train]
  fit --> tx[Transform train X and y]
  fit --> vx[Transform val X and y]
  tx --> train[Train]
  vx --> eval[Evaluate]
  eval --> inv[Inverse-transform to cm]
```

`FeatureScaler` stores `mean_` and `std_`, floors a near-zero std at `1.0`, and refuses to transform before `fit`. `inverse_transform` restores original units:

```text
x_raw = x_scaled * std + mean
```

Two rules keep scaling honest:

1. Fit on training rows only.
2. Apply those frozen statistics to validation and to any later inference row.

### Why the linear comparison uses SGD

SGD feels feature scale directly. Adam rescales each parameter’s step and can hide the problem for a while. The lab therefore isolates scaling with plain SGD:

| Run | Data | Optimizer | Learning rate |
|-----|------|-----------|---------------|
| Linear raw | raw X and raw y | SGD | `0.00015` |
| Linear scaled | scaled X and scaled y | SGD | `0.08` |

The raw run needs a tiny rate so the humidity column does not explode the updates. The scaled run can take a much larger step. Same architecture, same 80-epoch budget, different numeric clothing.

A seeded run printed:

```text
linear SGD raw            MSE=9.8514  MAE=2.6373  RMSE=3.1387
linear SGD scaled         MSE=1.7943  MAE=1.0242  RMSE=1.3395
```

Scaling rescued the linear SGD fit. Scaling did not invent curvature. The remaining gap after the scaled line is the MLP’s job.

```mermaid
flowchart LR
  raw[Raw columns] --> tiny[Tiny SGD step]
  tiny --> slow[Leftover error]
  scaled[Standardized columns] --> brisk[Larger SGD step]
  brisk --> floor[Linear model reaches its error floor]
```

### Training loop and centimeter metrics

`train_regressor` is the Chapter 05 loop specialized to regression. Each epoch trains on shuffled minibatches of size 32, then records validation loss on the full validation tensors. Adam is the default for the MLP runs, with learning rate `0.02` and 80 epochs. The function logs epoch 1, every 20th epoch, and the last epoch.

`run_experiment` trains, predicts on validation features, optionally inverse-transforms predictions, and scores against raw validation targets. That last detail matters. A validation MSE of `0.005` on z-scored targets is not `0.005` cm.

```text
scaled val MSE     used for the training curve
centimeter MAE     used for the human summary
```

```mermaid
sequenceDiagram
  participant S as Scaler
  participant M as Model
  participant R as Report
  S->>M: scaled train batches
  M->>M: backward and step
  S->>M: scaled val X
  M->>S: scaled predictions
  S->>R: centimeter predictions
  R->>R: MSE, MAE, RMSE vs raw y
```

## Worked Example: Walking Through the Lab

Open `code/ch07_regression_networks/main.py` beside this section.

### Step 1 — seed, device, figures

`main` calls `set_seed(42)`, selects a device, and creates `outputs/`. The printed `device=cpu` on a laptop without CUDA is expected.

### Step 2 — greenhouse table and split

`make_greenhouse_batch` samples lamp hours in `[2, 16]`, humidity in `[35, 90]`, and fertilizer in `[0.2, 4.5]`. The hidden recipe mixes linear terms, an interaction `lamp * fertilizer`, and a quadratic lamp penalty, then adds noise with standard deviation `0.35`. You do not need the recipe to train. You do need to remember that the recipe is curved.

`plot_feature_scales` writes `raw_feature_scales.png`, a box plot of the three raw inputs. Read that figure before trusting any unscaled run. If one box is many times taller than another, scaling belongs in the pipeline.

### Step 3 — fit scalers on training rows

`x_scaler` and `y_scaler` see only `x_train` and `y_train`. Validation arrays are transformed with those frozen statistics. Targets keep shape `(N, 1)` through the scaler.

### Step 4 — four experiments

| Name | Model | Data | Optimizer | Train loss |
|------|-------|------|-----------|------------|
| Linear + SGD on RAW features | Linear | raw | SGD | MSE |
| Linear + SGD on SCALED features and target | Linear | scaled | SGD | MSE |
| Shallow MLP on SCALED data + MSE | MLP | scaled | Adam | MSE |
| Shallow MLP on SCALED data + MAE | MLP | scaled | Adam | MAE |

Runs 1 and 2 isolate scaling. Runs 3 and 4 isolate architecture and loss, with scaling held fixed.

### Step 5 — read one MLP log

A seeded MSE-trained MLP printed:

```text
--- Shallow MLP on SCALED data + MSE ---
  epoch 001  train=0.7655  val=0.2182
  epoch 020  train=0.0040  val=0.0052
  epoch 040  train=0.0030  val=0.0049
  epoch 060  train=0.0037  val=0.0053
  epoch 080  train=0.0031  val=0.0059
  val MSE=0.2787  MAE=0.4250  RMSE=0.5279
```

The epoch losses are in scaled target units. The last line is in centimeters. Mixing those two scales is a common reading error.

The raw linear run’s validation MSE started at `43.8185` and finished at `9.8514`. The scaled linear run’s scaled validation MSE started at `0.1654` and finished near `0.0379`, which became `1.7943` after inverse transform.

### Step 6 — the four-line summary

```text
linear SGD raw            MSE=9.8514  MAE=2.6373  RMSE=3.1387
linear SGD scaled         MSE=1.7943  MAE=1.0242  RMSE=1.3395
shallow MLP MSE           MSE=0.2787  MAE=0.4250  RMSE=0.5279
shallow MLP MAE-train     MSE=0.2248  MAE=0.3769  RMSE=0.4741
```

Read the table as a story:

1. Scaling rescued the linear SGD run.
2. The MLP cut the linear scaled error by a wide margin, which matches the curved generator.
3. The MAE-trained MLP posted the lowest MAE, which is the metric that loss was asked to chase.

Exact decimals can move with device and library versions. The ranking is the lesson.

### Step 7 — figures

| File | What it shows |
|------|----------------|
| `raw_feature_scales.png` | box plots of raw inputs |
| `linear_raw_loss.png` | raw linear validation MSE |
| `linear_scaled_loss.png` | scaled linear validation MSE |
| `mlp_mse_loss.png` | MLP validation MSE in scaled units |
| `mlp_mae_loss.png` | MLP validation MAE in scaled units |
| `mlp_vs_lamp_hours.png` | validation stems versus lamp hours, MLP overlay |
| `linear_pred_vs_true.png` | linear scaled predicted versus true |
| `mlp_pred_vs_true.png` | MLP predicted versus true |

```text
predicted vs true, healthy fit

  pred
    |           *
    |        * *
    |      **
    |    **
    |  **
    +------------- true
```

```text
predicted vs true, underfit or scale bug

  pred
    |  ********     predictions stuck in a narrow band
    |
    +------------- true
```

On `mlp_vs_lamp_hours.png`, look for a curve that rises and then eases. A straight overlay would miss that bend.

## Inference After Training

Training is half of regression. Inference takes a new plant, applies the **training** scaler, runs `model.eval()`, and inverse-transforms the output.

```text
new raw row
  -> x_scaler.transform
  -> model forward
  -> y_scaler.inverse_transform
  -> stem length in cm
```

```mermaid
flowchart LR
  raw[New raw row] --> xs[Train feature scaler]
  xs --> net[Model in eval mode]
  net --> z[Scaled prediction]
  z --> cm[Inverse target scaler]
```

If you forget the inverse transform, a printed `0.4` is a z-score. The centimeter value is `0.4 * 6.879 + 21.808`. Keep the scaler objects with the weights. A checkpoint that stores only `state_dict` is incomplete for this pipeline.

## Choosing Linear Versus Shallow MLP

```mermaid
flowchart TD
  start[New regression table] --> scale[Scale with train statistics]
  scale --> lin[Train linear baseline]
  lin --> check{Val error acceptable?}
  check -->|yes| keep[Keep the linear model]
  check -->|no| mlp[Train a shallow MLP]
  mlp --> cmp[Compare val MAE and RMSE]
  cmp --> pick[Keep the simpler model that meets the need]
```

A linear model is easier to explain: each weight is a slope in scaled units. An MLP can fit bends, and its hidden units are harder to narrate. Prefer the linear model when the validation gap is tiny. Prefer the MLP when the residual plot still shows a curve.

Width 16 is a starting point. If the MLP underfits, try 32. If it overfits, Chapter 10 adds regularization. This chapter’s job is to make both baselines run and to read their errors in centimeters.

## Common Mistakes

**Leaving features on raw scales with plain SGD.**  
Humidity can dominate the update. Scale the columns. The lab’s raw learning rate of `0.00015` is a symptom of that mismatch.

**Fitting the scaler on all rows.**  
Validation statistics leak into training. Fit on train only.

**Quoting scaled losses as centimeters.**  
Epoch logs in this lab are scaled. The summary lines after inverse transform are centimeters.

**Forgetting to inverse-transform predictions.**  
A z-score of stem length is not a stem length.

**Using cross-entropy for a continuous target.**  
Stem length needs MSE or MAE.

**Letting `y` and `y_hat` shapes drift.**  
Keep both as `(B, 1)`.

**Declaring the MLP better from training loss only.**  
Compare validation MAE and RMSE in centimeters.

**Skipping the linear baseline.**  
If the line already solves the task, the MLP adds complexity without a reason.

**Changing batch size, learning rate, and architecture in one edit.**  
Change one knob, re-run, write down what moved.

**Evaluating with `model.train()` still active.**  
Dropout is off in this MLP, and `eval()` remains the correct inference mode. Chapter 09 will make the distinction mandatory.

**Comparing the raw linear MSE with the scaled epoch MSE.**  
`9.8514` is centimeters. `0.0379` is scaled units. Convert before you compare.

A debugging checklist:

```text
1. print X and y shapes and a few raw rows
2. confirm scaler means come from train
3. check prediction and target shapes
4. plot predicted versus true
5. plot residuals against lamp hours
6. compare linear and MLP on the same split
7. re-run with the seed fixed after each change
```

```text
residual versus lamp hours

  residual
    |  *           *
    |    *       *
    |      *   *
    |        *
    +---------------- lamp hours
         U shape: leftover bend
```

## Exercises

1. **Copy the summary.** Run the lab and copy the four-line validation summary. Mark which run used raw features.

2. **Width sweep.** Set `HIDDEN_WIDTH` to 4, then 32. Record MLP RMSE. Which width is enough on this table?

3. **Adam on the scaled line.** Train the linear scaled model with Adam, keeping scaled data. Does Adam close the gap to the SGD scaled run?

4. **No target scaling.** Keep feature scaling, leave `y` in centimeters, and train the MLP with MSE. What happens to the first-epoch loss?

5. **Fourth input.** Add `soil_ph` drawn from 5.5 to 7.5 and a small linear term in the generator. Does the linear scaled model improve?

6. **Residual plot.** Plot validation residuals of the linear scaled model against lamp hours. Describe the shape.

7. **Tanh instead of ReLU.** Swap the MLP activation. Does validation RMSE move?

8. **Inference function.** Write a short function that takes one raw plant row and returns centimeters, using the trained MLP and both scalers.

9. **RMSE by hand.** Compute RMSE from the printed MSE of the linear scaled run and confirm it matches `1.3395`.

10. **Learning-rate story.** Explain why the raw SGD rate is `0.00015` while the scaled SGD rate is `0.08`.

11. **MAE-trained MSE.** The MAE-trained MLP posted MSE `0.2248`, lower than the MSE-trained MLP’s `0.2787`. Does that mean MAE is always the better training loss? What would you check next?

12. **Shape journal.** For one training batch of the MLP, write the shape after each layer.

## Summary

Single-output regression maps a feature row to one continuous number. A linear network is the right first model. A shallow MLP adds a hidden layer and a nonlinearity so the map can bend. MSE and MAE measure different costs of being wrong. Train with the cost you mean, and report several metrics on held-out data in the original units.

Feature scaling is part of the pipeline. The greenhouse lab showed humidity, lamp hours, and fertilizer on different ranges, and it showed SGD learning faster after standardization. Fit scalers on training rows only, inverse-transform before quoting centimeters, and keep a linear baseline beside every MLP.

The seeded summary told that story in four lines: raw linear RMSE `3.14` cm, scaled linear RMSE `1.34` cm, MSE-trained MLP RMSE `0.53` cm, MAE-trained MLP MAE `0.38` cm. Chapter 08 keeps the regression setting and widens the output.

## Preview of Chapter 08: Multiple Regression

Chapter 08 keeps tabular inputs and asks for several related numbers at once. A harbor ferry produces crossing time, fuel use, and deck temperature from four inputs. You will compare three independent linear models, one shared trunk with a multi-output head, and a shared trunk with separate heads. Per-target MAE in original units will decide which architecture earned its parameters.

```mermaid
flowchart LR
  one[Chapter 07 one output] --> many[Chapter 08 three outputs]
  many --> ind[Independent linear bank]
  many --> shared[Shared trunk]
  shared --> heads[One head or several]
```

Keep the centimeter habit. Chapter 08 standardizes each target column, trains with MSE on the scaled targets, and inverse-transforms before reporting MAE and RMSE per output.
