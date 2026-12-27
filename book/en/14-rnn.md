# Chapter 14 — Recurrent Neural Networks

> Companion code: `code/ch14_rnn/main.py`  
> Run from the repository root: `python -m code.ch14_rnn.main`

## Learning Objectives

After this chapter you should be able to:

- Explain why a feed-forward network is a poor fit for ordered sequences
- Write the Elman RNN recurrence and unroll it across time
- Trace a hidden state by hand on a short numeric sequence
- Build a tiny RNN classifier in PyTorch by looping over time steps
- Train the first-token memory task and read the hidden-state trace
- Measure how early-step gradients shrink as sequence length grows
- Name the practical limits that motivate gated cells in Chapter 15

## How to Study This Chapter

```mermaid
flowchart LR
  read[Read recurrence and unroll] --> hand[Trace a scalar hidden state]
  hand --> run[Run the Chapter 14 lab]
  run --> grads[Inspect vanishing-gradient table]
  grads --> task[Train first-token memory]
  task --> exercises[Complete the exercises]
```

Read the diagrams first. Then run the lab. Then change one setting: sequence length, hidden size, or the recurrent scale used in the gradient demo. Predict the new numbers before you re-run.

---

## 1. Motivation: Order Is Information

A bag of pixels can describe a still image. A bag of tokens cannot describe a sentence, a sensor trace, or a price path. In those problems the **order** of observations carries meaning.

Consider three short sequences of signed pulses:

```text
A:  +1, -1, -1, +1
B:  -1, +1, +1, -1
C:  +1, +1, -1, -1
```

If you sort each sequence, A and B become identical. Any model that ignores order will treat them as the same object. Sequence models keep a running summary so that “what came first” can still matter at the end.

A multilayer perceptron (MLP) from Chapter 09 expects a fixed-length vector. You can flatten a length-T sequence into T features, but that design has three costs:

1. The input width is glued to one T. A longer stream needs a new network.
2. The first position and the last position use unrelated weights, so the model cannot reuse a local pattern that slides in time.
3. Parameters grow with T even when the underlying rule is the same at every step.

A recurrent neural network (RNN) keeps a **hidden state** and applies the **same cell** at every time index. The sequence length becomes a loop bound, and the parameter count stays constant.

```text
time:     t=1        t=2        t=3        t=T
input:    x_1        x_2        x_3   ...  x_T
            |          |          |          |
cell:     [RNN] ---> [RNN] ---> [RNN] ---> [RNN]
            |          |          |          |
hidden:   h_1        h_2        h_3        h_T
                                              |
                                           readout
```

The hidden state is the network’s working memory. At step t it mixes the new input x_t with the previous summary h_{t-1}. After the last step, a linear head reads h_T and produces a class score, a regression value, or a next-token distribution.

This chapter uses a deliberately small toy: **first-token memory**. Each sequence is a stream of +1 and -1 pulses. The label is 1 if and only if the first pulse is +1. Later pulses are distractors. The only way to succeed is to carry the first bit across the remaining steps.

```mermaid
flowchart TD
  x1["x_1 = first pulse, the label bit"] --> h1[h_1 stores the bit]
  x2["x_2 distractor"] --> h2[h_2 must keep the bit]
  x3["x_3 distractor"] --> h3[h_3 must keep the bit]
  xt["x_T distractor"] --> hT[h_T still holds the bit]
  h1 --> h2 --> h3 --> hT --> y["class from h_T"]
```

If the hidden state forgets x_1, accuracy falls toward chance (50 percent). That failure mode is the teaching point of the vanishing-gradient demo later in the chapter.

---

## 2. Sequences as Tensors

PyTorch stores a batch of sequences as a 3-D tensor. Two layout conventions appear in the wild:

| Layout | Shape | Meaning |
|--------|--------|---------|
| batch-first | `(B, T, F)` | batch, time, features |
| time-first | `(T, B, F)` | time, batch, features |

This book uses **batch-first** everywhere. A single scalar stream with batch size 32 and length 12 is `(32, 12, 1)`.

```text
batch index 0:  [ x_1 | x_2 | x_3 | ... | x_T ]   each x_t has F numbers
batch index 1:  [ x_1 | x_2 | x_3 | ... | x_T ]
...
batch index B-1
```

Variable-length batches need padding and a mask. The labs in this chapter keep every sequence the same length so you can focus on the recurrence itself. Chapter 04 already covered padding as a data-preparation idea; here the sequences are synthetic and uniform.

Useful shape checks before training:

- `x.shape == (batch, seq_len, input_size)`
- `h.shape == (batch, hidden_size)`
- after unroll, `hidden_trace.shape == (batch, seq_len, hidden_size)`
- logits for classification: `(batch, n_classes)`

Print those shapes once. Most RNN bugs are silent shape bugs.

---

## 3. The Elman Recurrence

The classic Elman RNN cell is:

```text
h_t = tanh(W_xh x_t + W_hh h_{t-1} + b)
```

In matrix form, with row-batch tensors:

- `x_t` has shape `(B, F)`
- `h_{t-1}` has shape `(B, H)`
- `W_xh` maps `F -> H`
- `W_hh` maps `H -> H`
- `h_t` has shape `(B, H)`

The hyperbolic tangent squashes each coordinate into `(-1, 1)`. That keeps the state from exploding on a single step, and it also creates the saturation that later weakens gradients.

ASCII view of one step:

```text
          x_t ----+
                  |
                  v
               [ W_xh ]
                  |
h_{t-1} --> [ W_hh ] --+-->  + b  --> tanh --> h_t
                       |
                       +
```

The same weights are reused at every t. That reuse is called **weight sharing across time**. It is the sequence analogue of a convolution sharing a kernel across space.

### 3.1 Initial hidden state

The loop needs a starting memory. The usual choice is zeros:

```text
h_0 = 0
```

Zeros mean “no evidence yet.” You may also learn h_0 as a parameter. The Chapter 14 lab uses zeros so the unroll printout stays easy to read.

### 3.2 Readout styles

Different tasks tap the hidden trace in different ways:

```mermaid
flowchart TB
  subgraph many_to_one [Many-to-one]
    a1[h_1] --> a2[h_2] --> aT[h_T] --> y1[one label]
  end
  subgraph many_to_many [Many-to-many aligned]
    b1[h_1] --> yb1[y_1]
    b2[h_2] --> yb2[y_2]
    bT[h_T] --> ybT[y_T]
  end
  subgraph last_token [Language-model style]
    c1[h_1] --> yc1[next token]
    c2[h_2] --> yc2[next token]
  end
```

The first-token memory task is many-to-one: only h_T feeds the classifier. A character-level language model is many-to-many: every h_t predicts the next character.

### 3.3 Deep and bidirectional stacks

You can stack cells so that the hidden sequence of layer 1 becomes the input sequence of layer 2. You can also run a second RNN backward and concatenate the two hidden states. Those extensions help large language and speech systems. The lab stays with one forward layer so the unroll remains visible.

---

## 4. Unrolling by Hand

Unrolling means writing the recurrence as a chain of ordinary layers, one per time step, with shared weights.

Take the scalar demo from the lab:

```text
w_xh = 0.9,  w_hh = 0.6,  b = 0.05,  h_0 = 0
x = [0.8, -0.3, 0.5, 0.1, -0.6]
```

Step t=1:

```text
pre_1 = 0.9*0.8 + 0.6*0.0 + 0.05 = 0.77
h_1   = tanh(0.77) ≈ 0.6469
```

Step t=2:

```text
pre_2 = 0.9*(-0.3) + 0.6*0.6469 + 0.05 ≈ 0.1682
h_2   = tanh(0.1682) ≈ 0.1666
```

The lab prints every step. After you run it, check that your hand calculation matches the first two rows. The remaining rows are the same arithmetic with a new x_t and the previous h.

```text
t |   x_t |    pre |     h_t
--+-------+--------+--------
0 |       |        |  0.0000
1 | +0.80 | +0.770 | +0.6469
2 | -0.30 | +0.168 | +0.1666
3 | +0.50 | +0.600 | +0.5370
4 | +0.10 | +0.462 | +0.4319
5 | -0.60 | -0.231 | -0.2269
```

Notice how a negative input can pull the state through zero. The hidden value is a leaky summary: recent inputs dominate, and older inputs survive only if `w_hh` and the local slope of tanh keep them alive.

```mermaid
flowchart LR
  h0((h0=0)) --> s1[step 1]
  x1[x1=0.8] --> s1
  s1 --> h1((h1=0.65))
  h1 --> s2[step 2]
  x2[x2=-0.3] --> s2
  s2 --> h2((h2=0.17))
  h2 --> s3[step 3]
  x3[x3=0.5] --> s3
  s3 --> h3((h3=0.54))
```

Unrolling also shows why backpropagation through an RNN is called **BPTT** (backpropagation through time). The computational graph is a long chain. Gradients flow from the loss at the end, through h_T, h_{T-1}, ..., back to h_1 and to every x_t.

```text
loss
  ^
  |  readout
 h_T <--- h_{T-1} <--- h_{T-2} <--- ... <--- h_1 <--- h_0
  ^         ^           ^                    ^
 x_T       x_{T-1}     x_{T-2}              x_1
```

Each reverse arrow multiplies by a local Jacobian. A long product of Jacobians is the source of vanishing and exploding gradients.

---

## 5. A Manual Cell in PyTorch

The lab implements the cell with two linear maps:

```python
class ManualRNNCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_to_hidden = nn.Linear(input_size, hidden_size, bias=True)
        self.hidden_to_hidden = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x_t, h_prev):
        return torch.tanh(self.input_to_hidden(x_t) + self.hidden_to_hidden(h_prev))
```

`nn.Linear` already stores a weight matrix and an optional bias. Splitting input-to-hidden from hidden-to-hidden makes the recurrence readable. The hidden-to-hidden map omits bias because the input map already has one.

The classifier unrolls that cell:

```python
h = x.new_zeros(batch, hidden_size)
for t in range(seq_len):
    h = cell(x[:, t, :], h)
logits = head(h)
```

This loop is the entire sequence model. `nn.RNN` packs the same math into a fused kernel. Writing the loop yourself is the right first implementation: you can print `h` at every t, insert a breakpoint, or swap in a custom cell.

```mermaid
sequenceDiagram
  participant X as Input batch
  participant C as ManualRNNCell
  participant H as Hidden state
  participant Y as Linear head
  X->>H: h = zeros
  loop t = 1 to T
    X->>C: x[:, t, :]
    H->>C: h_prev
    C->>H: h_t = tanh(...)
  end
  H->>Y: h_T
  Y->>Y: logits
```

Keep the hidden state inside the forward pass. Do not store it on the module as a Python attribute that survives across batches unless you intentionally implement stateful streaming. Accidental leftover state leaks information from one batch into the next.

---

## 6. The First-Token Memory Task

The lab builds sequences of length 12. Each step is independently +1 or -1. The label equals 1 when the first step is +1, otherwise 0.

```text
sequence:  -1, +1, -1, -1, +1, +1, -1, +1, -1, +1, -1, +1
label:     0     because the first token is -1
```

A model that only looks at the last token scores near chance. A model that averages the whole sequence also scores near chance, because the distractors wash out the first bit. Memory is mandatory.

```mermaid
flowchart TD
  gen[Sample +/-1 pulses] --> lab["label = 1 if first pulse is +1"]
  lab --> split[Train and test tensors]
  split --> rnn[Unrolled RNN]
  rnn --> ce[Cross-entropy on last hidden state]
  ce --> acc[Test accuracy]
```

Training details used by the lab:

| Setting | Value |
|---------|--------|
| sequence length | 12 |
| train / test size | 640 / 160 |
| hidden size | 16 |
| batch size | 32 |
| optimizer | Adam, lr = 0.01 |
| epochs | 35 |
| gradient clip | max norm 1.0 |

On a typical CPU run the network sits near chance for several epochs, then snaps to perfect test accuracy. That delayed jump is common on memory tasks: the recurrent weights must first discover a path that preserves the first bit.

After training, the lab prints the mean absolute hidden activation at each step for one test sequence. You should see the state stay active through the distractor tail. The classifier only needs h_T, yet every earlier h_t is part of the path that carried the bit forward.

### 6.1 Why this task belongs in an RNN chapter

The task is synthetic on purpose. Real sequence problems hide many difficulties at once: tokenization, variable length, class imbalance, and label noise. First-token memory isolates one skill: **keep a bit alive across time**. Chapter 15 reuses the same generator with a longer length so the RNN and the LSTM face an identical rule.

### 6.2 Many-to-one training loop

The training step matches earlier chapters:

1. Move the batch to the selected device.
2. Zero gradients.
3. Forward through the unroll and the head.
4. Compute cross-entropy.
5. Backward.
6. Clip the global gradient norm.
7. Optimizer step.

Clipping matters more here than in a shallow MLP. A sudden large recurrent gradient can throw the hidden dynamics into saturation, after which learning stalls.

---

## 7. Backpropagation Through Time

Let L be a loss that depends on h_T. The gradient with respect to an early hidden state is a product:

```text
dL/dh_t = (dL/dh_T) * (dh_T/dh_{T-1}) * ... * (dh_{t+1}/dh_t)
```

Each factor `dh_{k}/dh_{k-1}` is the Jacobian of the cell. For the scalar recurrence `h_k = tanh(w_hh h_{k-1} + w_xh x_k + b)` the local derivative is:

```text
dh_k / dh_{k-1} = (1 - h_k^2) * w_hh
```

because the derivative of tanh(z) is `1 - tanh(z)^2`. Two facts follow immediately:

1. If `|w_hh|` is small, every factor is small, and the product shrinks toward zero.
2. If `|h_k|` is near 1, then `1 - h_k^2` is near 0, and the factor shrinks again.

That second fact is **saturation**. A confident hidden state can block learning even when the recurrent weight is not tiny.

```text
product length = T - t

if each factor has magnitude r < 1:
    gradient magnitude ~ r^(T-t)

T-t = 4   and r = 0.5  ->  0.0625
T-t = 16  and r = 0.5  ->  about 1.5e-5
T-t = 32  and r = 0.5  ->  about 2e-10
```

The opposite failure is exploding gradients: if the factors are larger than 1, the product grows with length. Exploding gradients produce NaNs or wild updates. Vanishing gradients produce a quieter failure: the loss barely moves, and early inputs never receive a useful teaching signal.

```mermaid
flowchart TD
  loss[Loss at final step] --> jT[Jacobian at T]
  jT --> jT1[Jacobian at T-1]
  jT1 --> dots[...]
  dots --> j1[Jacobian at step 1]
  j1 --> early[Gradient on early input]
  jT -.->|product of many factors| early
```

### 7.1 What the lab measures

The vanishing-gradient demo builds a fresh manual cell, scales the recurrent weights down, feeds a random sequence, and sets the loss to the squared L2 norm of the last hidden state. After `backward()`, it reads `x.grad`.

It reports two norms:

- `||dL/dx_0||` — how strongly the first input can still change the loss
- `||dL/dx_{T-1}||` — how strongly the last input can change the loss

With recurrent scale 0.45, a representative CPU run looks like this:

```text
T= 4   ratio ||dL/dx_0|| / ||dL/dx_T||  ~  5.9e-02
T= 8   ratio                             ~  1.9e-06
T=12   ratio                             ~  2.9e-08
T=16   ratio                             ~  6.5e-11
T=24   ratio                             ~  7.2e-21
T=32   ratio                             ~  4.1e-24
```

The last-step gradient stays on the order of 0.1 to 1. The first-step gradient collapses. That table is the operational meaning of “vanishing.”

```text
gradient
magnitude
  ^
  |  *                         last step stays large
  |  *  *
  |        *
  |           *
  |              *  .  .  .    first step falls off a cliff
  +------------------------> sequence length
```

The demo uses an untrained cell. Training can improve the picture by keeping hidden units out of saturation and by learning recurrent weights that preserve selected directions. Training cannot repeal the product-of-Jacobians structure. Longer memories remain harder for a plain RNN.

### 7.2 Exploding gradients and clipping

If you raise the recurrent scale above 1 and re-run a similar measurement, early gradients can become huge. The lab’s training loop calls `clip_grad_norm_` with max norm 1.0. Clipping rescales the whole gradient vector when its length exceeds the cap. It does not repair vanishing gradients. It only prevents a single explosive step from destroying the weights.

```mermaid
flowchart LR
  raw[Raw gradient vector] --> check{norm > max?}
  check -->|yes| scale[Rescale to max norm]
  check -->|no| keep[Leave unchanged]
  scale --> step[Optimizer step]
  keep --> step
```

### 7.3 Truncated BPTT

Production sequence trainers sometimes cut the backward graph every K steps. That trick is called truncated BPTT. It bounds memory and compute, and it also limits how far a gradient can travel. The Chapter 14 lab uses full BPTT because T is tiny. Remember the truncation idea when you later train on long logs or audio windows.

---

## 8. Hidden-State Intuition

Think of h_t as a compressed sketch of x_1 ... x_t. The sketch has only H numbers, so it cannot store the raw past. Training decides which facts survive.

For first-token memory, a successful sketch behaves like a latch:

```text
at t=1:  write the sign of x_1 into some coordinates of h
at t>1:  ignore distractors; keep the latched sign
at t=T:  read the latched sign into the class head
```

A failed sketch behaves like a short moving average. Distractors overwrite the first bit, and h_T correlates with recent pulses.

You can probe the latch after training:

- Flip only the first token of a test sequence and confirm the predicted class flips.
- Flip a middle distractor and confirm the predicted class stays put.
- Zero the hidden state halfway through the unroll and confirm accuracy collapses.

Those three probes teach more than a single accuracy number.

```text
original:   +1, -1, +1, -1, -1, +1     pred should be 1
flip first: -1, -1, +1, -1, -1, +1     pred should become 0
flip mid:   +1, -1, -1, -1, -1, +1     pred should stay 1
```

---

## 9. Worked Lab Walkthrough

Run:

```bash
python -m code.ch14_rnn.main
```

The script prints five stages.

### Stage A — scalar unroll

You should see h_0 = 0 and five updates. Confirm t=1 and t=2 against Section 4. The figure `outputs/scalar_unroll.png` plots the hidden value, including the starting zero.

### Stage B — vanishing gradients

Read the ratio column. As T grows, the first-step gradient becomes many orders of magnitude smaller than the last-step gradient. The figure `outputs/vanishing_grads.png` overlays the two norm curves against the index of the length list.

### Stage C — task tensors

The lab prints `train x=(640, 12, 1)` and one example sequence with its label. Check that the label matches the first entry.

### Stage D — training log

Expect near-chance accuracy at epoch 1, then a rise. A healthy run reaches test accuracy 1.000 on this short length. If accuracy stays near 0.5, check the learning rate, the seed, and whether the labels were built from the first token.

### Stage E — hidden trace

The lab prints `hidden shape=(1, 12, 16)` and the mean absolute activation per step. The figure `outputs/hidden_unit0.png` shows one coordinate of h_t across time for a single test sequence.

```mermaid
flowchart TB
  A[Stage A: scalar unroll] --> B[Stage B: gradient norms]
  B --> C[Stage C: build memory task]
  C --> D[Stage D: train classifier]
  D --> E[Stage E: inspect h_t]
```

Shared helpers used by the lab:

- `code.common.seed.set_seed` for reproducible pulses and weight initialization
- `code.common.device.get_device` for CUDA-or-CPU selection
- `code.common.viz.plot_curve` for loss and hidden-state figures

The repository root is inserted on `sys.path` the same way as `code/ch01_math_warmup/main.py`, so `python -m code.ch14_rnn.main` can import those helpers.

---

## 10. `nn.RNN` and When to Use It

Once the manual loop makes sense, the library module is a convenience:

```python
rnn = nn.RNN(input_size=1, hidden_size=16, batch_first=True)
# x: (B, T, F)
out, h_n = rnn(x)
# out: (B, T, H)   hidden state at every step
# h_n: (1, B, H)   last hidden state for a one-layer forward RNN
```

`out[:, -1, :]` matches `h_n[0]` for this configuration. Prefer `batch_first=True` so the layout matches the rest of this book.

Use the library module when:

- you want a fast fused implementation
- you need stacked layers or dropout between layers
- you are combining the RNN with other library modules

Keep a manual loop when:

- you are learning the recurrence
- you need a custom cell
- you want to log gates or intermediate values at every step

The Chapter 14 lab stays manual so the unroll is the code you read.

---

## 11. Design Choices That Affect Memory

### Hidden size

A larger hidden state can store more facts, but it also adds parameters and can overfit a tiny toy set. Start with 16 on the memory task. If the latch fails, try 32 before you change the architecture.

### Nonlinearity

`tanh` is the classic choice. `ReLU` RNNs exist and can help some long-range tasks, yet they can also explode more easily because ReLU does not squash. Stay with `tanh` while you study vanishing gradients.

### Input encoding

The lab feeds raw +1/-1 scalars. Real tokens usually pass through an embedding table first (Chapter 16). The recurrent math stays the same: the cell still receives a feature vector at each step.

### Sequence length curriculum

A practical trick is to train on short sequences first, then grow T. The short phase lets the latch form while gradients still reach step 1. The Chapter 14 lab uses a fixed length of 12, which a plain RNN can solve. Chapter 15 lengthens the same task until the plain RNN stalls.

```mermaid
flowchart LR
  short[Train T=8] --> mid[Train T=16]
  mid --> long[Train T=32]
  long --> eval[Evaluate on target length]
```

---

## 12. Common Mistakes

1. **Wrong tensor layout.** Feeding `(T, B, F)` into a batch-first loop silently mixes time with batch. Print `x.shape` before the first epoch.

2. **Reusing hidden state across batches.** If `h` is stored on the module and not reset, batch 2 starts with leftover memory from batch 1. Initialize zeros inside `forward`.

3. **Reading the wrong time index.** For a batch-first trace, the last state is `hidden[:, -1, :]`. Using `hidden[:, 0, :]` classifies from the first step and ignores the rest of the sequence.

4. **Forgetting the batch dimension on `h_0`.** A hidden vector of shape `(H,)` will not add cleanly to a batched linear output of shape `(B, H)`.

5. **Interpreting chance accuracy as a finished run.** On a balanced binary memory task, 50 percent means the model ignores the first token. Train longer or shorten T before declaring the architecture unfit.

6. **Skipping gradient clipping on long T.** One exploding step can fill the weights with NaNs. Clip, then inspect.

7. **Assuming `nn.RNN` returns only the last state.** The first return value is the full sequence of hidden states. Unpack both outputs.

8. **Shuffling time inside a sequence.** Shuffling examples is correct. Shuffling the time axis of one example destroys the task.

9. **Comparing models with different sequence lengths.** Chapter 15’s comparison only makes sense if RNN and LSTM see the same T, the same splits, and the same hidden size.

10. **Treating vanishing gradients as a mysterious bug.** They are the product of Jacobians. Measure them, then decide whether to shorten T, change initialization, clip, or move to a gated cell.

---

## 13. Mini Reference Card

```text
Elman cell:     h_t = tanh(W_xh x_t + W_hh h_{t-1} + b)
Start state:    h_0 = 0
Batch-first x:  (B, T, F)
Hidden trace:   (B, T, H)
Many-to-one:    logits = Linear(h_T)
BPTT:           product of dh_t / dh_{t-1} along the chain
Local slope:    (1 - h_t^2) * W_hh     (scalar tanh case)
Clip:           rescale grad if global norm exceeds a cap
Lab task:       label = 1 iff first pulse is +1
```

ASCII map of the lab model:

```text
x (B,12,1)
   |
   +--> t=1 cell --> h1
   +--> t=2 cell --> h2
   +--> ...
   +--> t=12 cell -> h12 --> Linear --> 2 logits
```

---

## 14. Exercises

1. Recompute h_3 from the scalar unroll in Section 4. Show the pre-activation and the tanh value.

2. Change the lab sequence length from 12 to 20. Re-run. Does test accuracy stay high? Relate the result to the gradient table.

3. In the vanishing-gradient demo, change `recurrent_scale` from 0.45 to 0.9. Describe how the ratio column changes.

4. Add a probe that flips the first token of 32 test sequences and counts how often the prediction flips.

5. Replace the manual unroll with `nn.RNN(..., batch_first=True)` and match test accuracy on the same seed.

6. Remove gradient clipping and raise the learning rate to 0.1. Record whether the loss stays finite.

7. Plot mean `|h_t|` for an untrained model and for the trained model on the same test sequence. What changed?

8. Build a second toy task whose label depends on the **last** token. Explain why a plain RNN finds this easier than first-token memory.

9. Write the Jacobian factor `dh_t / dh_{t-1}` for a ReLU RNN cell `h_t = relu(W_xh x_t + W_hh h_{t-1})`. When is the factor exactly zero?

10. Sketch BPTT for a many-to-many loss that sums a classification loss at every time step. Where do extra gradient paths appear?

11. Count parameters in `ManualRNNCell` plus the classifier head for input size 1, hidden size 16, and 2 classes. Compare with a flattened MLP that maps 12 inputs to 2 classes through a 16-unit hidden layer.

12. The lab seeds NumPy, Python, and PyTorch. Why can two runs still differ if you change only the batch shuffle order after seeding?

---

## 15. Summary

An RNN carries a hidden state across time and reuses one cell at every step. Unrolling turns that recurrence into a deep chain with shared weights. The first-token memory task makes the need for that chain concrete: the label lives at t=1, and the classifier reads only h_T.

Backpropagation through time multiplies one Jacobian per step. When those factors are smaller than one, early gradients vanish. The Chapter 14 lab prints that collapse as a length-versus-norm table, then trains a manual RNN on length-12 sequences.

Plain RNNs remain useful for short streams and as a baseline. When the gap between the informative step and the readout grows, gated cells become the practical tool. Chapter 15 keeps the same toy rule, lengthens the sequence, and introduces the LSTM.

## Bridge to Chapter 15

```mermaid
flowchart LR
  rnn[Ch14 RNN unroll] --> vanish[Vanishing gradients]
  vanish --> lstm[Ch15 LSTM gates and cell state]
  lstm --> compare[Same memory task, longer T]
```

Keep the first-token generator in mind. The next chapter does not change the rule. It changes the cell that must obey the rule.
