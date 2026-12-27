# Chapter 12 — Convolutional Neural Networks

> Companion code: `code/ch12_cnn/main.py`  
> Run from the repository root: `python -m code.ch12_cnn.main`

Earlier chapters classified points and tables. Images add a spatial layout: nearby pixels belong together, and a bar that slides two pixels to the right is still a bar. A convolutional neural network keeps that layout. Small filters slide across the image, share weights at every location, and build feature maps. Pooling then shrinks those maps. This chapter builds a tiny CNN from scratch on 16-by-16 grayscale shapes and compares it with a linear baseline that flattens the pixels.

The companion lab draws four classes: horizontal bars, vertical bars, crosses, and squares. The images are synthetic and small enough to print as ASCII. The ideas scale to larger photographs. Chapter 13 will reuse a pretrained backbone. This chapter is the from-scratch foundation.

## Learning Objectives

By the end of this chapter you should be able to:

- Represent a batch of grayscale images as a tensor of shape `(N, 1, H, W)`.
- Compute convolution output size from input size, kernel, stride, and padding.
- Explain weight sharing, local receptive fields, and why flattening discards layout.
- Trace `TinyCNN` from a 16-by-16 input to a 4-by-4 map with 16 channels, then to 4 logits.
- Describe max pooling as a downsample that keeps strong local responses.
- Train a linear pixel baseline and a CNN with the same loaders and loss.
- Read ASCII previews, first-layer filters, per-class accuracy, and one misclassified image.
- Count CNN parameters and relate the flatten size `16*4*4` to the head.

## How to Run the Lab

From the repository root, after installing `requirements.txt`:

```bash
python -m code.ch12_cnn.main
```

The script seeds the run, prints shape arithmetic and ASCII samples, trains two models, and writes figures under `code/ch12_cnn/outputs/`.

```mermaid
flowchart LR
  shapes[Synthetic 16x16 shapes] --> ascii[ASCII preview]
  ascii --> base[Linear flattened baseline]
  ascii --> cnn[TinyCNN]
  base --> acc[Test accuracy]
  cnn --> acc
  cnn --> filt[First-layer filters]
```

## Motivation: Pixels Have Neighbors

A 16-by-16 grayscale image holds 256 numbers. A linear classifier can flatten those numbers and learn 256 weights per class. That model can work on tiny, centered, noise-light shapes. It treats pixel `(3, 4)` and pixel `(3, 5)` as unrelated coordinates. It also treats a bar at row 4 and the same bar at row 10 as completely different patterns, unless the training set happens to cover every shift.

```text
a horizontal bar, two positions

row 4:   ................
         ################
         ................

row 10:  ................
         ................
         ################
```

A convolution filter that detects “bright horizontal stroke” can fire at either row. The same 3-by-3 weights are reused across the image. That reuse is **weight sharing**. The local window is the **receptive field**. Together they give the model a spatial inductive bias: nearby pixels interact, and a pattern can appear in more than one place.

```mermaid
flowchart TD
  img[Image with spatial layout] --> flat[Flatten to 256]
  img --> conv[Slide local filters]
  flat --> lin[Linear classifier]
  conv --> maps[Feature maps]
  maps --> head[Classifier head]
```

The lab’s linear baseline is stronger than chance because the shapes are simple. The CNN’s job is to use layout. On a seeded run the baseline reached test accuracy `0.900` and the CNN reached `0.975`. The gap is the teaching result. The ASCII mistakes show what remains hard.

## Core Concepts

### Image tensors and the four classes

PyTorch convolution expects **NCHW** layout: batch, channels, height, width. A grayscale batch is `(N, 1, 16, 16)`. Color images would use 3 channels. The lab’s `make_shape_dataset` stacks images and inserts the channel axis with `[:, None, :, :]`.

```text
train (320, 1, 16, 16)
val   (80, 1, 16, 16)
test  (120, 1, 16, 16)
```

Each class contributes 80 training images, 20 validation images, and 30 test images. Labels are integers `0..3` with names `hbar`, `vbar`, `cross`, and `square`.

The drawers place strokes at random positions and thicknesses, then add Gaussian noise and clip to `[0, 1]`. Squares are filled outlines with a dim interior. Crosses are the pixelwise maximum of a horizontal and a vertical bar.

```text
hbar     a bright horizontal stroke
vbar     a bright vertical stroke
cross    both strokes
square   a hollow-looking box with a dim fill
```

`ascii_image` maps intensities onto `" .:-=+*#%@"`. A seeded horizontal bar printed as a bright band across one row. A vertical bar printed as a bright column. Those previews are the first debugging tool: if the ASCII picture is noise, the drawer or the clip is wrong.

```text
class 0 hbar, sketch

   .      :
 @%@%@%#@%@%%%@
 ..
```

`sample_shapes.png` shows a 4-by-4 grid, one row per class. Look at that grid before training. Position varies. Thickness varies. Noise speckles the background. A useful model must ignore those accidents and keep the shape.

```mermaid
flowchart LR
  rng[Seeded RNG] --> draw[Draw one shape]
  draw --> noise[Add noise and clip]
  noise --> nchw["Stack as (N, 1, 16, 16)"]
```

### Convolution as a sliding weighted sum

A 2-D convolution with a 3-by-3 kernel looks at a local window, multiplies by learned weights, adds a bias, and writes one output pixel. The window then slides. `nn.Conv2d(1, 8, kernel_size=3, padding=1)` means: 1 input channel, 8 output channels, 3-by-3 kernels, padding 1.

```text
input window          kernel              output pixel
a b c                 w00 w01 w02
d e f        times    w10 w11 w12     ->  sum + bias
g h i                 w20 w21 w22
```

Each of the 8 output channels has its own kernel. After the first layer, the tensor is `(N, 8, H_out, W_out)`.

Padding adds a border so the window can sit on edge pixels. With padding 1, kernel 3, and stride 1, a 16-by-16 map stays 16-by-16. Stride is the step size. Stride 1 visits every location. Stride 2 skips every other location and shrinks the map.

```text
output size = floor( (size + 2*padding - kernel) / stride ) + 1
```

The lab’s `conv_output_size` implements that formula. A seeded run printed:

```text
conv 3x3 pad=1 stride=1 on 16x16 -> 16x16
max-pool 2x2 -> 8x8
second conv -> 8x8
second pool -> 4x4  then flatten 16*4*4=256
```

```text
16x16
  | conv pad 1
16x16 x 8 channels
  | max-pool 2
8x8 x 8
  | conv pad 1
8x8 x 16 channels
  | max-pool 2
4x4 x 16
  | flatten
256
```

```mermaid
flowchart TD
  in["(N, 1, 16, 16)"] --> c1["Conv 1 to 8, 3x3 pad 1"]
  c1 --> r1[ReLU]
  r1 --> p1[MaxPool 2]
  p1 --> c2["Conv 8 to 16, 3x3 pad 1"]
  c2 --> r2[ReLU]
  r2 --> p2[MaxPool 2]
  p2 --> flat["Flatten 256"]
  flat --> fc[Linear 256 to 32 + ReLU]
  fc --> out[Linear 32 to 4]
```

Work one size by hand:

```text
(16 + 2*1 - 3) / 1 + 1 = 16
(16 + 0 - 2) / 2 + 1 = 8     pool kernel 2, stride 2, pad 0
(8 + 2*1 - 3) / 1 + 1 = 8
(8 - 2) / 2 + 1 = 4
```

If you change padding and forget to recompute the flatten size, `nn.Linear(16*4*4, 32)` will receive the wrong length and fail. Print shapes after each block when you edit the architecture.

### ReLU and max pooling

ReLU follows each convolution, the same nonlinearity Chapter 09 used. Max pooling with kernel 2 and stride 2 takes each 2-by-2 block and keeps the maximum:

```text
1 3     ->  3
2 0
```

Pooling shrinks the map, reduces later computation, and keeps the strongest local response. A horizontal-bar detector that fired somewhere in a 2-by-2 neighborhood still lights up after pooling.

```text
feature map 8x8          pooled 4x4
each 2x2 block -> max
```

```mermaid
flowchart LR
  fmap[Feature map] --> relu[ReLU]
  relu --> pool[Max pool 2x2]
  pool --> small[Smaller map]
```

Pooling also adds a little translation tolerance. A stroke that shifts by one pixel may land in the same pooled cell. That is helpful on this lab, where bars appear at random rows and columns.

### TinyCNN and the linear baseline

```python
class TinyCNN(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 32),
            nn.ReLU(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))
```

The convolutional trunk builds spatial features. The head flattens the 4-by-4-by-16 volume and classifies. Flattening **after** convolution is different from flattening the raw image: the 256 numbers are pooled feature responses.

`LinearBaseline` flattens the raw `(N, 1, 16, 16)` batch to `(N, 256)` and applies one linear map to 4 logits. It has no hidden layer and no spatial sharing.

```text
LinearBaseline:  256*4 + 4 = 1028 parameters
TinyCNN:         lab prints 9604 parameters
```

The CNN has more parameters and a stronger bias. Parameter count alone does not decide the winner. Layout does.

```mermaid
flowchart TD
  img["(N, 1, 16, 16)"] --> base[Flatten pixels]
  img --> cnn[Conv trunk]
  base --> bhead[Linear 256 to 4]
  cnn --> chead[Flatten features, MLP head]
  bhead --> logits[4 logits]
  chead --> logits
```

### Training loop

Both models use the same `train_model` helper: Adam, cross-entropy, train and validation accuracy each epoch. The baseline trains 12 epochs at learning rate `5e-2`. The CNN trains 14 epochs at `1e-3`. Those rates match the two architectures on this toy. A rate that suits a linear pixel model can be too large for the CNN.

A seeded baseline log began and ended as:

```text
epoch 01  train_loss=1.325  train_acc=0.425  val_loss=1.339  val_acc=0.512
epoch 12  train_loss=0.084  train_acc=1.000  val_loss=0.324  val_acc=0.887
linear baseline test acc=0.900
```

The baseline memorized the training pixels and still reached 0.900 on test. Simple shapes leak class information even into a flattened vector: a horizontal bar lights a whole row, and a linear map can notice row sums.

A seeded CNN log:

```text
TinyCNN parameters=9604
epoch 01  train_loss=1.384  train_acc=0.250  val_loss=1.372  val_acc=0.250
epoch 07  train_loss=0.903  train_acc=0.775  val_loss=0.839  val_acc=0.787
epoch 14  train_loss=0.189  train_acc=0.969  val_loss=0.158  val_acc=1.000
TinyCNN test acc=0.975
```

Epoch 1 sat at chance, `0.250` on four classes. By epoch 14 validation accuracy reached `1.000` and test accuracy `0.975`. The CNN started slower and finished higher.

```text
val acc
  |                    * CNN
  |                 *
  |              *
  |           *     * baseline
  |        *
  |  *
  +---------------- epoch
```

```mermaid
flowchart LR
  batch["xb (B, 1, 16, 16)"] --> model[CNN or baseline]
  model --> logits["(B, 4)"]
  labels["yb (B,)"] --> loss[CrossEntropyLoss]
  logits --> loss
  loss --> step[Adam step]
```

### Filters, per-class accuracy, and mistakes

`save_first_filters` draws the eight first-layer 3-by-3 kernels. After training, some kernels often look like oriented edge or stroke detectors. They will not be perfect textbook filters. They are learned templates. `first_filters.png` is the picture to inspect.

Per-class test accuracy on the seeded run:

```text
hbar      acc=1.000  n=30
vbar      acc=1.000  n=30
cross     acc=0.967  n=30
square    acc=0.933  n=30
misclassified test images: 3 / 120
example miss: true=square  pred=vbar
```

Bars were clean. Squares were the weakest class. The printed miss showed a noisy square that the model called a vertical bar. ASCII inspection is the right next step: look at the image, not only the label pair.

```text
true=square  pred=vbar, sketch of a noisy crop

 @%@%@..
 *::-@
 @:-:@
 @   %
 @%@%@.
```

Chapter 11’s per-class habit continues here. Overall `0.975` hid a square accuracy of `0.933`.

## Worked Example: Walking Through the Lab

Open `code/ch12_cnn/main.py` beside this section.

### Step 1 — shape arithmetic

`main` prints the four size changes before any training. Confirm them with the formula. If you later change `IMG_SIZE`, recompute every line.

### Step 2 — datasets and ASCII

Three calls to `make_shape_dataset` build train, val, and test with the same noise level `0.12`. The lab prints one ASCII sample per class from the training set and writes `sample_shapes.png`.

### Step 3 — loaders

Batch size 32 for training, 64 for validation and test. Training shuffles. Evaluation does not.

### Step 4 — linear baseline

A fresh `LinearBaseline` trains 12 epochs. Test accuracy prints. This is the “pixels as a bag of numbers” control.

### Step 5 — TinyCNN

The seed is reset so CNN initialization is reproducible. Parameter count prints. Fourteen epochs of logs follow. Test accuracy prints. Training loss and validation accuracy curves are written. First-layer filters are saved.

### Step 6 — per-class report and one miss

Test predictions are compared class by class. If any mistakes remain, the first miss is printed as ASCII.

### Figures written by the lab

| File | What it shows |
|------|----------------|
| `sample_shapes.png` | 4-by-4 grid of training shapes |
| `cnn_train_loss.png` | TinyCNN training cross-entropy |
| `cnn_val_acc.png` | TinyCNN validation accuracy |
| `first_filters.png` | eight learned 3-by-3 kernels |

### Shape journal for one CNN batch

```text
input                 (32, 1, 16, 16)
after first conv      (32, 8, 16, 16)
after first pool      (32, 8, 8, 8)
after second conv     (32, 16, 8, 8)
after second pool     (32, 16, 4, 4)
after flatten         (32, 256)
logits                (32, 4)
labels                (32,) int64
```

Print those shapes if the head throws a size error.

## Why Convolution Fits Images

Three properties do the work:

1. **Local connectivity.** Each output pixel depends on a small window.
2. **Weight sharing.** The same kernel is used at every location.
3. **Hierarchical maps.** Later layers see combinations of earlier responses, over a larger effective window after pooling.

```text
layer 1: strokes and edges
layer 2: corners, crossings, box sides
head:    which shape is present
```

```mermaid
flowchart LR
  pix[Pixels] --> stroke[Stroke detectors]
  stroke --> parts[Corners and crossings]
  parts --> shape[Shape class]
```

A linear baseline can notice that some rows are bright. It cannot reuse a local stroke detector across positions except by spending separate weights on every location. On larger images that cost explodes. On this 16-by-16 toy the cost is small, and the CNN still wins on test accuracy.

## Receptive Field Grows With Depth

A first-layer 3-by-3 kernel sees a 3-by-3 patch of pixels. After pooling, a second-layer 3-by-3 kernel sees a 3-by-3 patch of pooled features, which corresponds to a larger patch of the original image. By the time the head reads the 4-by-4 map, each location summarizes a wide neighborhood.

```text
layer 1: 3x3 pixels
pool:    each cell covers 2x2
layer 2: 3x3 pooled cells, roughly a 6x6 to 8x8 pixel neighborhood
pool:    4x4 map, each cell a coarse region
```

```mermaid
flowchart LR
  p[Pixels] --> k1[3x3 local]
  k1 --> pool1[Pool]
  pool1 --> k2[3x3 on features]
  k2 --> pool2[Coarse 4x4]
```

That growth is why two small kernels can still recognize a square that spans several pixels. The head does not look at raw pixels. It looks at pooled evidence that a box-like pattern was present somewhere in a region.

If you stacked many more pools on a 16-by-16 image, the map would collapse to 1-by-1 and spatial layout would vanish. TinyCNN stops at 4-by-4 so the head still sees a coarse spatial grid.

## Weight Sharing Versus a Fully Connected Image Layer

A fully connected layer from 256 pixels to 8 hidden units would use `256*8 + 8 = 2056` parameters and would learn a separate weight for every pixel. The first CNN layer uses 8 kernels of size 3-by-3 plus biases:

```text
8 * (1*3*3) + 8 = 80 parameters
```

Those 80 parameters are reused at every spatial location. The saving is modest on 16-by-16 images and enormous on 224-by-224 photographs. Sharing also encodes the assumption that a useful stroke detector in the upper left is useful in the lower right.

```text
fully connected first layer:  one weight per pixel per hidden unit
convolutional first layer:    one small kernel per output channel, shared
```

The linear baseline in the lab is even simpler: it maps 256 pixels directly to 4 class scores. It can still succeed when class identity is visible in global pixel sums. The CNN’s advantage is reusable local structure.

## Reading a Training Log for Underfitting Versus Slow Start

The CNN’s first epoch sat at accuracy `0.250`, which is chance for four classes. That is a slow start. By epoch 7 validation accuracy was `0.787`, and by epoch 14 it was `1.000`. A slow start that later climbs is healthy. A curve that stays near `0.250` after 14 epochs would be underfitting or a broken input pipeline.

```text
chance:     0.25
slow start: 0.25 then climb
stuck:      0.25 throughout
```

The baseline started higher at epoch 1 (`val_acc=0.512`) because a linear map on these shapes can pick up coarse cues quickly. Final test accuracy still favored the CNN. Early accuracy and final held-out accuracy answer different questions.

## Common Mistakes

**Feeding `(N, 16, 16)` into `Conv2d`.**  
The channel axis is required. Use `(N, 1, 16, 16)`.

**Wrong flatten size after a padding or pool change.**  
Recompute `16*4*4` whenever spatial sizes change.

**Forgetting ReLU between convolutions.**  
Stacked linear convolutions collapse toward a linear map.

**Using the baseline learning rate on the CNN.**  
The lab uses `5e-2` for the baseline and `1e-3` for the CNN.

**Judging only overall test accuracy.**  
Squares scored `0.933` while bars scored `1.000`.

**Skipping the ASCII preview.**  
A drawer bug is obvious in ASCII and invisible in a loss curve.

**NCHW versus NHWC confusion.**  
PyTorch `Conv2d` wants channels before height and width.

**Evaluating in train mode.**  
This CNN has no BatchNorm or Dropout. `evaluate` still calls `model.eval()`.

**Comparing train accuracy of the baseline with test accuracy of the CNN.**  
The baseline reached train accuracy `1.000` and test accuracy `0.900`. Compare test with test.

**Changing `IMG_SIZE` without changing the drawers’ margins.**  
The drawers assume a 16-pixel canvas with room for strokes.

**Expecting first-layer filters to look like clean textbook edges after 14 epochs.**  
Look for orientation and contrast. Perfection is optional.

A short audit:

```text
1. batch shape (N, 1, 16, 16)
2. conv output sizes match the head
3. linear baseline trained as control
4. CNN learning rate modest
5. per-class test accuracy printed
6. one mistake inspected as ASCII
7. first-layer filters saved
```

## Exercises

1. **Size formula.** Compute the output size of a 3-by-3 convolution with padding 0 and stride 1 on a 16-by-16 map. What flatten size would TinyCNN need if both convolutions used padding 0 and pooling stayed the same?

2. **Parameter count.** Count TinyCNN parameters by hand: two conv layers and two linear layers, including biases. Confirm `9604`.

3. **No pooling.** Replace both pools with identity and fix the flatten size. Does training still run? What happens to the head input length?

4. **Baseline epochs.** Train the linear baseline for 30 epochs. Does test accuracy pass `0.900`?

5. **CNN learning rate.** Train TinyCNN at `1e-2` and at `1e-4`. Record epoch-14 validation accuracy.

6. **Noise.** Raise `noise_std` to `0.25`. Which class loses the most test accuracy?

7. **More channels.** Change the trunk to 16 then 32 channels and fix the flatten size. Does test accuracy move?

8. **ASCII miss.** If your run has mistakes, copy the printed ASCII miss into your notes and guess why the model erred.

9. **Filter sketch.** After training, sketch one first-layer kernel from `first_filters.png` and describe its orientation.

10. **Chance level.** Explain why epoch-1 CNN accuracy printed `0.250`.

11. **Flatten baseline hidden layer.** Add a hidden layer of width 32 to the baseline. Does it close the gap to the CNN?

12. **Shape journal.** For a validation batch of 64, write every tensor shape through TinyCNN.

## Summary

A CNN keeps image layout. Convolution slides shared local filters. Padding and stride set the output size. Pooling downsamples and keeps strong responses. TinyCNN maps `(N, 1, 16, 16)` through two conv-pool blocks to a 4-by-4 map with 16 channels, flattens 256 features, and emits 4 logits.

The lab’s shape arithmetic ended at `4x4` and flatten size `256`. The linear baseline reached test accuracy `0.900`. TinyCNN reached `0.975`, with square as the weakest class and 3 misses out of 120. ASCII previews, first-layer filters, and one printed mistake made the remaining errors inspectable.

Chapter 13 keeps convolutional features and asks what happens when the backbone was already trained on a larger image collection.

## Preview of Chapter 13: Transfer Learning

Chapter 13 loads a pretrained convolutional backbone, freezes or fine-tunes its weights, and trains a new classifier head on a small target set. You will compare training from scratch with reuse of earlier visual features. The NCHW batches, logits, and held-out accuracy from this chapter stay in place. The new question is which layers are allowed to change.

```mermaid
flowchart LR
  cnn[Chapter 12 from-scratch CNN] --> pre[Pretrained backbone]
  pre --> freeze[Freeze features]
  pre --> tune[Fine-tune]
  freeze --> head[New class head]
  tune --> head
```

Keep the habit of a from-scratch baseline. Transfer learning is worth shipping when it beats that baseline on the same held-out split.

## Quick Reference

```text
NCHW batch:           (N, 1, 16, 16)
conv output size:     floor((size + 2*pad - kernel) / stride) + 1
TinyCNN spatial path: 16 -> 16 -> 8 -> 8 -> 4
flatten:              16 * 4 * 4 = 256
lab:                  python -m code.ch12_cnn.main
```

```mermaid
flowchart TD
  img[16x16 shapes] --> base[Linear baseline]
  img --> cnn[TinyCNN]
  base --> test[Held-out accuracy]
  cnn --> test
  cnn --> inspect[Filters, per-class scores, ASCII misses]
```
