# Chapter 15 — Long Short-Term Memory Networks

> Companion code: `code/ch15_lstm/main.py`  
> Run from the repository root: `python -m code.ch15_lstm.main`

## Learning Objectives

After this chapter you should be able to:

- Explain why a plain RNN struggles when a needed fact sits far from the readout
- Name the LSTM cell state and the four gate pathways
- Compute one LSTM step from packed linear outputs
- Unroll a manual LSTM cell and classify from the last hidden state
- Train an RNN and an LSTM on the **same** first-token memory task
- Read gate values, cell traces, and the accuracy gap printed by the lab
- Decide when an LSTM is a reasonable next model after Chapter 14

## How to Study This Chapter

```mermaid
flowchart LR
  recap[Recall RNN vanishing grads] --> gates[Study the four gates]
  gates --> walk[Read the gate walkthrough]
  walk --> run[Run the Chapter 15 lab]
  run --> compare[Compare RNN vs LSTM accuracy]
  compare --> exercises[Complete the exercises]
```

Keep Chapter 14 open beside this one. The toy rule is identical: the label is 1 if and only if the first pulse is +1. The sequence length grows from 12 to 24 so the comparison has room to show a gap.

---

## 1. Motivation: Memory Needs a Protected Path

Chapter 14 showed two facts:

1. A recurrent hidden state can carry a bit across a short distractor tail.
2. The gradient that teaches that carry is a long product of Jacobians, and the product often shrinks.

On length 12 the plain RNN in the Chapter 14 lab can still latch the first token. Lengthen the same task and the product grows longer. The teaching signal that should update “write the first bit” becomes tiny. Training then stalls near chance even though the rule is unchanged.

An LSTM (Long Short-Term Memory) cell adds a second vector, the **cell state** `c_t`, and three sigmoid gates that decide what to keep, what to write, and what to expose. The cell state is an additive highway. When the forget gate stays near 1, information can ride forward with little decay.

```text
plain RNN path:
  h_{t-1} --tanh mix--> h_t --tanh mix--> h_{t+1}

LSTM path:
  c_{t-1} --forget * c + write--> c_t --forget * c + write--> c_{t+1}
                 |                              |
                 +--> gated expose --> h_t      +--> gated expose --> h_{t+1}
```

The additive path is the design idea. Multiplication by a forget gate near 1 is milder than repeated multiplication by a tanh Jacobian.

```mermaid
flowchart TD
  past[Fact at early step] --> rnnpath[Plain RNN: repeated tanh mix]
  past --> lstmpath[LSTM: cell-state highway]
  rnnpath --> fade[Fact and gradient fade]
  lstmpath --> keep[Forget gate can hold the fact]
  fade --> chance[Accuracy near chance]
  keep --> hit[Accuracy near perfect]
```

This chapter is a controlled comparison. Same generator, same hidden size, same optimizer family, same epoch budget. Only the cell changes.

---

## 2. Two Memories Instead of One

At every time step an LSTM maintains:

| Vector | Role |
|--------|------|
| `h_t` | hidden state, exposed to the next step and to the readout |
| `c_t` | cell state, internal conveyor for longer storage |

Both start at zeros in the lab:

```text
h_0 = 0
c_0 = 0
```

The hidden state is what the classifier sees. The cell state is the longer-lived store. The output gate decides how much of `tanh(c_t)` becomes `h_t`.

```text
                 +-----------------------------+
                 |         cell state c        |
                 +-----------------------------+
                    ^ forget          ^ write
                    |                 |
x_t, h_{t-1} --> gates i, f, g, o ----+
                    |
                    +--> output gate --> h_t
```

A useful mental model is a notebook:

- the forget gate erases selected lines
- the input gate chooses which new lines to write
- the candidate vector is the ink
- the output gate decides which lines are visible on the cover (`h_t`)

The notebook (`c_t`) can hold a line even when the cover hides it for a few steps.

---

## 3. The Four Gate Equations

Pack the current input and previous hidden state:

```text
z_t = concat(x_t, h_{t-1})
```

A single linear map produces four raw chunks of width H:

```text
[i_raw, f_raw, g_raw, o_raw] = W z_t + b
```

Then:

```text
i_t = sigmoid(i_raw)     # input gate,  values in (0, 1)
f_t = sigmoid(f_raw)     # forget gate, values in (0, 1)
g_t = tanh(g_raw)        # candidate,   values in (-1, 1)
o_t = sigmoid(o_raw)     # output gate, values in (0, 1)
```

Cell and hidden updates:

```text
c_t = f_t * c_{t-1} + i_t * g_t
h_t = o_t * tanh(c_t)
```

All multiplications here are elementwise. Each coordinate of the cell has its own forget valve and its own write valve. One coordinate can store the first-token bit while another coordinate tracks a running statistic of the distractors.

```mermaid
flowchart TB
  xt[x_t] --> cat[concat with h_prev]
  hp[h_prev] --> cat
  cat --> lin[Linear to 4H]
  lin --> i[input gate sigmoid]
  lin --> f[forget gate sigmoid]
  lin --> g[candidate tanh]
  lin --> o[output gate sigmoid]
  cp[c_prev] --> mulF[f * c_prev]
  f --> mulF
  i --> mulI[i * g]
  g --> mulI
  mulF --> add[c_t = keep + write]
  mulI --> add
  add --> th[tanh c_t]
  th --> mulO[h_t = o * tanh c_t]
  o --> mulO
```

### 3.1 Why sigmoids for gates

A gate must act like a soft switch. Sigmoid maps a real number to `(0, 1)`:

- near 0: block
- near 1: pass
- near 0.5: partial mix

Hard 0/1 switches would be easier to describe and harder to train, because their derivatives are zero almost everywhere. Soft gates keep a gradient.

### 3.2 Why tanh for the candidate

The candidate is new content, so it needs a signed range. `tanh` provides `(-1, 1)`. The input gate then scales that content before it enters the cell.

### 3.3 The forget gate is the memory dial

If `f_t` is near 1 and `i_t` is near 0, then `c_t ≈ c_{t-1}`. The cell copies itself forward. That copy is the LSTM’s answer to long distractor tails.

If `f_t` is near 0, the cell drops the past and becomes ready to write a new fact. A well-trained first-token model often writes at t=1 and then holds.

```text
desired latch on first-token memory:

t=1:  i high, f moderate, write sign of x_1 into c
t>1:  f high, i low, keep c stable while x_t flips
t=T:  o high enough to expose the stored sign in h_T
```

---

## 4. One Numeric Step

Suppose a one-dimensional toy (H=1) with:

```text
c_prev = 0.80
h_prev = 0.20
i = 0.10
f = 0.90
g = -0.50
o = 0.70
```

Then:

```text
c_t = 0.90 * 0.80 + 0.10 * (-0.50) = 0.72 - 0.05 = 0.67
h_t = 0.70 * tanh(0.67) ≈ 0.70 * 0.585 = 0.410
```

The forget gate preserved most of the old cell. The input gate admitted only a little new ink. The output gate exposed a damped view of the cell.

ASCII timeline for that step:

```text
c_prev=0.80 ----*0.90----> 0.72 --+
                                  +--> c_t=0.67 --> tanh --> *0.70 --> h_t≈0.41
g=-0.50 --------*0.10----> -0.05 -+
```

The Chapter 15 lab prints a real walkthrough with hidden size 3 and a four-step pulse sequence `[+1, -1, +1, -1]`. The numbers come from a freshly initialized cell, so they will not look like a trained latch. Their job is to make every gate visible:

```text
t=1 x=+1.0  i=[...]  f=[...]  g=[...]  o=[...]
     c_t=[...]  h_t=[...]
```

Read one row slowly. Check that each printed `i`, `f`, and `o` entry lies between 0 and 1, and that each `g` entry lies between -1 and 1. Then check that `h_t` is smaller in magnitude than `c_t` whenever the output gate is below 1 and `tanh` shrinks the cell.

---

## 5. Manual LSTM Cell in the Lab

The lab packs all gates into one linear layer, which matches common implementations and keeps the parameter count honest:

```python
class ManualLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        packed = input_size + hidden_size
        self.gates = nn.Linear(packed, 4 * hidden_size)

    def forward(self, x_t, h_prev, c_prev):
        raw = self.gates(torch.cat([x_t, h_prev], dim=-1))
        i_raw, f_raw, g_raw, o_raw = raw.chunk(4, dim=-1)
        i = torch.sigmoid(i_raw)
        f = torch.sigmoid(f_raw)
        g = torch.tanh(g_raw)
        o = torch.sigmoid(o_raw)
        c_t = f * c_prev + i * g
        h_t = o * torch.tanh(c_t)
        return h_t, c_t, internals
```

`chunk(4, dim=-1)` splits the last axis into four equal pieces. The order `i, f, g, o` is a lab convention. Library code may pack gates in a different order; the algebra is the same once you know the layout.

The classifier unrolls the cell and reads the last hidden state:

```python
h = zeros(batch, hidden)
c = zeros(batch, hidden)
for t in range(seq_len):
    h, c, _ = cell(x[:, t, :], h, c)
logits = head(h)
```

```mermaid
sequenceDiagram
  participant X as Inputs
  participant L as LSTM cell
  participant C as Cell state
  participant H as Hidden state
  participant Y as Head
  X->>C: c = 0
  X->>H: h = 0
  loop each time step
    X->>L: x_t
    H->>L: h_prev
    C->>L: c_prev
    L->>C: c_t
    L->>H: h_t
  end
  H->>Y: h_T
```

The lab also keeps the Chapter 14 `ManualRNNCell` as a baseline. Both models end with `nn.Linear(hidden_size, 2)`.

---

## 6. Same Toy Task, Longer Sequence

The generator is the Chapter 14 rule:

```text
each step is +1 or -1
label = 1 iff the first step is +1
```

Chapter 15 settings:

| Setting | RNN baseline | LSTM |
|---------|--------------|------|
| sequence length | 24 | 24 |
| hidden size | 16 | 16 |
| train / test | 768 / 192 | 768 / 192 |
| epochs | 40 | 40 |
| optimizer | Adam 0.01 | Adam 0.01 |
| clip max norm | 1.0 | 1.0 |

```mermaid
flowchart LR
  data[Shared first-token tensors] --> rnn[Unrolled RNN]
  data --> lstm[Unrolled LSTM]
  rnn --> accR[RNN test accuracy]
  lstm --> accL[LSTM test accuracy]
  accR --> table[Side-by-side report]
  accL --> table
```

A representative CPU run of the lab:

```text
RNN  epoch 40  test_acc ≈ 0.505
LSTM epoch 20  test_acc ≈ 1.000
LSTM epoch 40  test_acc ≈ 1.000
```

The RNN sits near chance. The LSTM leaves chance and reaches perfect test accuracy. That gap is the chapter’s empirical result. It does not prove that every LSTM beats every RNN on every dataset. It shows that on this memory rule, with this length and this budget, the gated cell finds the latch and the plain cell does not.

```text
accuracy
  1.0 |                 ________ LSTM
      |                /
  0.5 | ______________/__________ RNN stays near chance
      +--------------------------> epoch
```

### 6.1 Why length 24 matters

At length 12 the Chapter 14 RNN already solved the task. Reusing length 12 here would hide the architectural difference. Length 24 doubles the distractor tail. The RNN’s Jacobian product grows; the LSTM’s forget gates can still hold a written bit.

If you shorten Chapter 15 back to length 12, both models may succeed. That outcome is also informative: gating is most valuable when the delay is long relative to the plain cell’s memory.

### 6.2 Fair comparison checklist

When you change a hyperparameter, change it for both models:

- same train and test tensors
- same hidden size
- same number of epochs
- same optimizer and learning rate
- same gradient clip
- same seed before each model is constructed

The lab reseeds before building the RNN and again before building the LSTM so initialization noise does not silently favor one side.

---

## 7. Gradient Flow Through the Cell State

Differentiate the cell update with respect to the previous cell, treating gates as locally constant for a first sketch:

```text
c_t = f_t * c_{t-1} + i_t * g_t
dc_t / dc_{t-1} ≈ f_t
```

If the forget gate stays near 1, the cell-state Jacobian stays near 1. The product of those factors can remain usable across many steps. Hidden-state paths still exist, and they still contain tanh slopes, but the additive cell path gives BPTT a second route.

```text
RNN reverse path:
  dL/dh_t  --* Jacobian_tanh-->  dL/dh_{t-1}

LSTM reverse paths:
  dL/dc_t  --* f_t-->  dL/dc_{t-1}     (highway)
  dL/dh_t  --through gates--> earlier states
```

```mermaid
flowchart LR
  cT[c_T] -->|times f_T| cT1[c_T-1]
  cT1 -->|times f_T-1| cT2[c_T-2]
  cT2 --> dots[...]
  dots -->|times f_2| c1[c_1]
```

This sketch is intuition. The true backward pass also differentiates through the gates, because `f_t` itself depends on `h_{t-1}` and `x_t`. The highway still matters: when `f_t` is near 1, a large share of `dL/dc_t` reaches `c_{t-1}`.

Forget-gate initialization sometimes uses a positive bias so that early training starts with `f` closer to 1. The lab leaves default linear initialization in place. Even without that trick, the length-24 comparison is already clear.

---

## 8. Parameter Count

For input size F and hidden size H, the packed LSTM linear map has:

```text
weights: (F + H) * 4H
bias:    4H
```

A plain RNN cell in the lab has:

```text
input_to_hidden:  F*H + H
hidden_to_hidden: H*H
```

So an LSTM cell has roughly four times the recurrent parameters of a same-width Elman cell. The comparison in the lab keeps hidden size equal. That choice favors the LSTM on capacity. It is still the right first comparison for this book: practitioners usually pick a hidden width, then choose a cell type. If you want a stricter capacity match, shrink the LSTM hidden size until parameter counts meet, and re-run. The memory task often still favors the gated cell because the issue is gradient flow, and width alone does not create a cell-state highway.

```text
H=16, F=1

RNN cell params  ≈ 1*16 + 16 + 16*16 = 288
LSTM cell params ≈ (1+16)*64 + 64     = 1152
head params      = 16*2 + 2           = 34
```

Report parameter counts when you publish a comparison. Accuracy without capacity context is incomplete; capacity without a task that needs memory is also incomplete.

---

## 9. Reading Traces After Training

The lab prints, for one test sequence:

- the raw pulses
- the true label and the LSTM prediction
- mean `|c_t|` at each step
- mean `|h_t|` at each step

A healthy trained run often shows `|c_t|` rising over the first few steps and then staying in a stable band. The cell is holding content. `|h_t|` is typically smaller because of the output gate and the extra tanh.

```text
mean |c_t|:  low at t=1, then climbs, then plateaus or slowly drifts
mean |h_t|:  same shape, smaller magnitude
```

The figure `outputs/cell_state_unit0.png` plots one cell coordinate across time. After training, look for a coordinate that jumps when the first token arrives and then resists the distractor flips.

```mermaid
flowchart TD
  seq[Test sequence] --> unroll[LSTM unroll]
  unroll --> ctrace[cell trace c_t]
  unroll --> htrace[hidden trace h_t]
  ctrace --> plot[Plot one cell unit]
  htrace --> mag[Print mean magnitudes]
  unroll --> pred[Class from h_T]
```

Probe ideas, same spirit as Chapter 14:

1. Flip the first token; the LSTM prediction should flip.
2. Flip a late distractor; the prediction should stay.
3. Force the forget gate to zero during evaluation; memory should collapse.

Probe 3 is a surgical check that the cell highway is doing real work.

---

## 10. Worked Lab Walkthrough

Run:

```bash
python -m code.ch15_lstm.main
```

### Stage A — gate walkthrough

Confirm sigmoid ranges and tanh ranges on the printed gates. This stage uses seed 7 so the walkthrough stays stable even if you later change the training seed.

### Stage B — shared tensors

Confirm `seq_len=24` and the printed rule. The train tensor shape is `(768, 24, 1)`.

### Stage C — RNN baseline

Watch test accuracy. On the default settings it remains near 0.5 through epoch 40. Train loss may drift down a little without producing a useful classifier.

### Stage D — LSTM training

Watch for the jump from chance to high accuracy. In a representative run the jump appears by epoch 20.

### Stage E — traces and comparison

Read the final two accuracy lines. Then open `outputs/rnn_vs_lstm_loss.png`. The LSTM loss should fall toward zero. The RNN loss should remain near the chance cross-entropy of a balanced binary task, which is about `log(2) ≈ 0.693`.

```text
chance cross-entropy ≈ 0.693
LSTM final train loss ≈ 0.0001
RNN  final train loss ≈ 0.62   (still near chance)
```

Shared helpers match the rest of the repository: `set_seed`, `get_device`, and `plot_curve`, with the repository root inserted on `sys.path`.

---

## 11. `nn.LSTM` After the Manual Cell

The library module is the production form of the same algebra:

```python
lstm = nn.LSTM(input_size=1, hidden_size=16, batch_first=True)
out, (h_n, c_n) = lstm(x)
```

Shapes for a one-layer forward LSTM with `batch_first=True`:

| Tensor | Shape |
|--------|--------|
| `x` | `(B, T, F)` |
| `out` | `(B, T, H)` |
| `h_n` | `(1, B, H)` |
| `c_n` | `(1, B, H)` |

`out[:, -1, :]` matches `h_n[0]`. The cell state is returned separately because some streaming systems carry `(h, c)` to the next window.

Use `nn.LSTM` when you want speed and stacking. Keep the manual cell when you want to print gates. The lab chooses the manual cell so the four pathways stay readable.

Bidirectional and stacked LSTMs follow the same pattern as stacked RNNs. This chapter stays one-layer and forward-only.

---

## 12. GRU as a Nearby Cousin

A Gated Recurrent Unit (GRU) merges some LSTM pathways. It keeps a hidden state and uses reset and update gates. It has no separate cell vector. GRUs often match LSTMs on medium-length tasks with fewer parameters.

```text
LSTM: h and c, three sigmoid gates + candidate
GRU:  h only, update gate + reset gate
RNN:  h only, no gates
```

```mermaid
flowchart LR
  rnn[Plain RNN] --> gru[GRU]
  gru --> lstm[LSTM]
  rnn -.->|fewest gates| rnn
  lstm -.->|explicit cell state| lstm
```

This book teaches the LSTM in full because the cell state makes the memory highway easy to draw. After you can unroll an LSTM by hand, a GRU paper or docstring is readable.

---

## 13. Practical Training Notes

### Saturating gates

If every forget gate sits near 0.5 and every input gate sits near 0.5, the cell behaves like a noisy mixer. Watch gate histograms on a validation batch. Trained memory models often push some gates toward the rails.

### Learning rate

LSTMs tolerate the same Adam defaults used for the RNN in this lab. If the loss oscillates, lower the learning rate before you add more layers.

### Sequence length

LSTMs extend usable memory. They do not create infinite memory. Extremely long streams still need truncation, attention, or a Transformer (Chapters 17 and 18).

### Dropout

Dropout on recurrent connections is a specialized topic. For these tiny labs, skip dropout. On larger sequence models, apply dropout to inputs and outputs with care, and read the library notes for recurrent dropout variants.

### Stateful streaming

If you process a long recording in windows, carry `(h, c)` from one window to the next and detach them from the previous graph. Detach stops BPTT from growing without bound. The Chapter 15 lab uses independent sequences, so each forward starts from zeros.

---

## 14. Common Mistakes

1. **Comparing RNN and LSTM on different tasks.** Chapter 15’s claim only holds because the generator, length, and budget match.

2. **Forgetting to reset `c_0`.** A leftover cell state leaks labels across batches.

3. **Feeding `h` into the head and ignoring that `h` already depends on `c`.** You do not concatenate `c` unless you intentionally design that readout. The lab uses `h_T` only.

4. **Misreading gate order after `chunk`.** If you swap forget and input slices, the cell may still run and still fail to learn. Print gate ranges.

5. **Expecting untrained gates to look like a latch.** The walkthrough uses random weights. Latch-like gates appear after training, and even then only on some coordinates.

6. **Declaring victory from train accuracy alone.** Always read the held-out test accuracy printed by the lab.

7. **Using a hidden size so small that even the LSTM cannot store the bit.** If both models fail, raise H before you abandon gating.

8. **Blaming the optimizer when T is the real issue.** If the RNN fails at T=24 and succeeds at T=8, the cell and the delay are the story.

9. **Copying `nn.LSTM` outputs without unpacking `(h_n, c_n)`.** The second return value is a pair.

10. **Assuming gates remove the need for gradient clipping.** LSTMs can still explode. The lab keeps the same clip as Chapter 14.

---

## 15. Mini Reference Card

```text
pack:     z = concat(x_t, h_{t-1})
gates:    i, f, o = sigmoid(...);  g = tanh(...)
cell:     c_t = f * c_{t-1} + i * g
hidden:   h_t = o * tanh(c_t)
start:    h_0 = 0, c_0 = 0
readout:  logits = Linear(h_T)
lab T:    24
lab H:    16
compare:  same data for RNN and LSTM
chance:   accuracy 0.5, cross-entropy ~ 0.693
```

ASCII of one LSTM step:

```text
x_t, h_prev --> [linear 4H] --> i f g o
c_prev --*f--> keep
g ------*i--> write
keep + write --> c_t --> tanh --> *o --> h_t
```

---

## 16. Exercises

1. Using the numeric values in Section 4, recompute `c_t` and `h_t`. Show every multiply.

2. Change `SEQ_LEN` in the lab from 24 to 12. Do both models succeed? Write two sentences that connect the result to Chapter 14.

3. Change `SEQ_LEN` to 36. Does the LSTM still reach high accuracy within 40 epochs? If not, raise epochs or hidden size and report what changed.

4. After training, print mean forget-gate values at t=1 and at t=12 for a batch of test sequences. Is the forget gate higher later in the sequence?

5. Replace `ManualLSTMCell` with `nn.LSTM` and match the comparison protocol.

6. Count parameters for hidden size 32. Re-run the comparison. Does the RNN recover?

7. Force `f_t = 1` and `i_t = 0` after t=1 during evaluation of a trained LSTM. Does accuracy survive? What does that say about the learned latch?

8. Initialize the forget-gate bias to +1.0. Does the LSTM leave chance earlier?

9. Build a GRU cell with update and reset gates and run it on the same length-24 task.

10. Plot RNN and LSTM test accuracy versus epoch on one figure. Mark the epoch where the LSTM first exceeds 0.9.

11. Explain why chance cross-entropy for balanced binary labels is near 0.693. Compute it from `-log(0.5)`.

12. The lab reseeds before constructing each model. What unfair advantage could appear if you skipped the second seed?

---

## 17. Summary

An LSTM keeps a cell state beside the hidden state. Forget, input, and output gates, plus a tanh candidate, decide what the cell stores and what the hidden state exposes. The cell update is additive, so a forget gate near 1 can carry a fact across a long distractor tail.

The Chapter 15 lab prints a gate walkthrough, then trains a plain RNN and an LSTM on the same first-token memory task at length 24. The RNN remains near chance. The LSTM reaches perfect test accuracy. That controlled gap is the practical reason gated cells replaced plain RNNs for many medium-length sequence problems.

Gating extends memory. It still compresses the past into a fixed-width state. Later chapters introduce embeddings for discrete tokens, attention for content-based lookup, and Transformers that mix every position with every other position.

## Bridge to Chapter 16

```mermaid
flowchart LR
  lstm[Ch15 gated memory] --> tokens[Discrete tokens need vectors]
  tokens --> emb[Ch16 embedding tables]
  emb --> attn[Ch17 attention lookup]
```

Sequence models so far consumed numeric pulses. Language, catalogs, and event codes arrive as discrete ids. Chapter 16 turns those ids into trainable vectors.
