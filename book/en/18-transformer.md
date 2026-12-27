# Chapter 18 — Transformer Networks

> Companion code: `code/ch18_transformer/main.py`  
> Run from the repository root: `python -m code.ch18_transformer.main`

## Learning Objectives

After this chapter you should be able to:

- Describe a Transformer encoder as stacked blocks of attention, feed-forward maps, residuals, and LayerNorm
- Explain sinusoidal positional encodings and why order-free attention needs them
- Implement multi-head self-attention with linear maps and scaled dots
- Relate that implementation to `nn.MultiheadAttention` without treating `nn.Transformer` as a black box
- Train a tiny encoder on the A-before-B order task
- Compare runs with and without positional encodings
- Read attention-weight shapes and test accuracy from the lab

## How to Study This Chapter

```mermaid
flowchart LR
  attn[Ch17 QKV lookup] --> mha[Multi-head self-attention]
  mha --> block[Encoder block]
  block --> pe[Positional encoding]
  pe --> run[Run the Chapter 18 lab]
  run --> compare[PE vs no-PE accuracy]
  compare --> exercises[Complete the exercises]
```

Chapter 17 retrieved a value from a memory bank with one query. This chapter lets every position in a sequence query every other position, then asks the encoder to decide whether token A appears before token B.

---

## 1. Motivation: Mix Every Position in One Hop

Recurrent encoders pass information along a chain. Position 1 reaches position 8 only after seven cell updates. Attention lets position 8 read position 1 directly.

```text
RNN mixing:
  t1 -> t2 -> t3 -> t4 -> t5 -> t6 -> t7 -> t8

Self-attention mixing:
  t8 can read t1, t2, t3, t4, t5, t6, t7, t8 in one layer
```

```mermaid
flowchart LR
  t1((t1)) --- t8((t8))
  t2((t2)) --- t8
  t3((t3)) --- t8
  t4((t4)) --- t8
  t5((t5)) --- t8
  t6((t6)) --- t8
  t7((t7)) --- t8
  t8 --- t8
```

That one-hop mix is powerful and also incomplete. The attention weights depend on content. If two sequences contain the same tokens in different orders, a bag of content vectors looks identical unless positions are marked. The lab’s toy task is built on that fact:

```text
sequence:  X Y Y A Y B Y Y     A before B  -> label 1
sequence:  X Y Y B Y A Y Y     B before A  -> label 0
```

Both sequences contain one A, one B, and the same kind of filler. A model that ignores order sees the same multiset. Positional encodings break the tie.

The Chapter 18 lab therefore trains two tiny encoders:

- with sinusoidal positional encodings
- without positional encodings

A representative CPU run:

```text
WITH PE     test_acc ≈ 1.000
WITHOUT PE  test_acc ≈ 0.484
```

The gap is the chapter’s empirical result.

---

## 2. Encoder Overview

A minimal encoder classifier has five stages:

1. Token embedding
2. Add positional encoding
3. Stack of encoder layers
4. Pool across time
5. Linear class head

```text
token ids (B, T)
    -> Embedding (B, T, D)
    -> + positional code
    -> EncoderLayer x N
    -> LayerNorm
    -> mean pool over T
    -> Linear -> class logits
```

```mermaid
flowchart TD
  ids[Token ids] --> emb[Embedding table]
  emb --> add[Add positional encoding]
  add --> L1[Encoder layer 1]
  L1 --> L2[Encoder layer 2]
  L2 --> norm[Final LayerNorm]
  norm --> pool[Mean pool]
  pool --> head[Classifier head]
```

The lab uses:

| Setting | Value |
|---------|--------|
| vocab | PAD, A, B, X, Y |
| sequence length | 8 |
| d_model | 32 |
| heads | 4 |
| feed-forward width | 64 |
| layers | 2 |
| train / test | 1024 / 256 |
| epochs | 25 |
| optimizer | Adam, lr = 0.003 |

This is a teaching encoder. Production models use larger widths, more layers, and carefully tuned schedules. The algebra is the same.

The lab builds every piece from modules. It does **not** call `nn.Transformer` or `nn.TransformerEncoder` as a sealed box. You can read the residual adds, the LayerNorms, and the attention matmuls in `code/ch18_transformer/main.py`.

---

## 3. Positional Encoding

Self-attention is permutation-sensitive only through content. If you permute tokens and permute the outputs the same way, the layer follows the permutation. Position must be injected.

### 3.1 Sinusoidal codes

The classic code for position `pos` and dimension index `i` is:

```text
PE(pos, 2i)   = sin(pos / 10000^(2i / D))
PE(pos, 2i+1) = cos(pos / 10000^(2i / D))
```

Even channels use sine. Odd channels use cosine. Low dimensions oscillate quickly. High dimensions oscillate slowly. The resulting vector is a multi-scale clock.

```text
pos 0:  +0.000, +1.000, +0.000, +1.000, ...
pos 1:  +0.841, +0.540, +0.100, +0.995, ...
pos 2:  +0.909, -0.416, +0.199, +0.980, ...
```

The lab prints the first six positions for `d_model=8` and reports:

```text
cosine(pos0, pos1) ≈ 0.884
cosine(pos0, pos5) ≈ 0.790
```

Nearby positions are more similar than distant ones, which gives the encoder a smooth notion of locality while still making every index unique.

```mermaid
flowchart LR
  pos[Position index] --> angles[Frequencies across channels]
  angles --> sincos[Sine on even, cosine on odd]
  sincos --> pe[PE vector]
  tok[Token embedding] --> sum[token + PE]
  pe --> sum
```

The encoding is added, not concatenated:

```text
x = embedding(token_ids) + PE[:T]
```

Addition keeps width D. Concatenation would widen the tensor and force every later layer to change.

### 3.2 Learned position embeddings

Another common choice is `nn.Embedding(max_len, d_model)` for positions `0..T-1`. Learned positions work well when training sequences stay inside `max_len`. Sinusoids can be evaluated at unseen positions, which is why the original Transformer paper used them. The lab uses sinusoids so the clock formula stays visible.

### 3.3 What happens without positions

Without PE, the A-before-B task is almost unsolvable for a permutation-equivariant encoder plus mean pool. Mean pooling discards order. Attention without positions can still use accidental asymmetries in initialization, yet the lab’s no-PE run stays near chance. That is the expected teaching outcome.

```text
same tokens, two orders:

  A ... B     label 1
  B ... A     label 0

content multiset: identical
position pattern: different
```

---

## 4. Multi-Head Self-Attention

Chapter 17 computed one head for one query. Encoder self-attention does the following for every position:

1. Project the sequence to Q, K, and V
2. Split each into `n_heads` chunks
3. Run scaled dot-product attention inside each head
4. Concatenate heads
5. Apply an output projection

```text
x: (B, T, D)
qkv = Linear(x) -> (B, T, 3D)
split into Q, K, V each (B, T, D)
reshape to (B, n_heads, T, d_head) with d_head = D / n_heads
scores = Q K^T / sqrt(d_head)          # (B, n_heads, T, T)
weights = softmax(scores over keys)
mixed = weights V
merge heads -> (B, T, D)
output = Linear(mixed)
```

```mermaid
flowchart TD
  x[Sequence x] --> qkv[Linear to Q K V]
  qkv --> split[Split heads]
  split --> scores[Scaled dots]
  scores --> sm[Softmax]
  sm --> mix[Mix V]
  mix --> merge[Merge heads]
  merge --> out[Output projection]
```

The lab’s `MultiHeadSelfAttention` module follows that list exactly. Head width must divide `d_model`. With D=32 and 4 heads, each head has width 8, and the scale is `sqrt(8)`.

### 4.1 Why several heads

One head produces one T-by-T weight matrix. Several heads produce several matrices. One head can focus on the A token while another focuses on nearby fillers. After concatenation, the output projection mixes those views.

```text
head 0 weights:  T x T
head 1 weights:  T x T
head 2 weights:  T x T
head 3 weights:  T x T
```

The lab prints `last-layer attention weights shape=(1, 4, 8, 8)` for one test sequence: batch 1, four heads, eight queries, eight keys.

### 4.2 `nn.MultiheadAttention` is the same family of operation

PyTorch provides:

```python
mha = nn.MultiheadAttention(embed_dim=32, num_heads=4, batch_first=True)
out, weights = mha(x, x, x, need_weights=True, average_attn_weights=True)
```

Passing `x` three times means self-attention: queries, keys, and values all come from `x`. The library module packs the projections, head split, softmax, and output map into a fused implementation. The lab still writes an explicit module so you can see those steps. It also runs a shape check on `nn.MultiheadAttention`:

```text
input (2, 5, 16) -> output (2, 5, 16) weights (2, 5, 5)
```

Use the library module in production code when you want speed and tested edge cases. Use the explicit module while you are learning. Both implement multi-head attention. Neither one, by itself, is a full Transformer: you still need residuals, LayerNorm, the feed-forward block, and positions.

### 4.3 Masks

Encoder self-attention on the lab task uses no mask. Every position may read every position, including itself. Decoder self-attention would add a causal mask so a position cannot read the future. Padding masks hide PAD keys. Masks enter as large negative additions to the scores before softmax, the same trick mentioned in Chapter 17.

```text
scores[forbidden] = -1e9
softmax -> weight near 0
```

---

## 5. Position-Wise Feed-Forward Network

After attention mixes information across time, each position still needs a local nonlinear transform. The feed-forward network (FFN) is an MLP applied independently at every t:

```text
FFN(x_t) = Linear_2( GELU( Linear_1(x_t) ) )
```

`Linear_1` widens D to `d_ff` (32 to 64 in the lab). `Linear_2` projects back to D. Weights are shared across positions, which is the sequence analogue of a 1-by-1 convolution.

```text
position t:  D -> d_ff -> D
position t+1 uses the same two matrices
```

```mermaid
flowchart LR
  xt[Token vector] --> up[Linear D to d_ff]
  up --> act[GELU]
  act --> down[Linear d_ff to D]
```

Attention answers “whom should I read?” The FFN answers “how should I rewrite my own vector after reading?” Both are required. An encoder made only of attention stays closer to a linear mix of inputs. The FFN supplies channel mixing and nonlinearity.

The original Transformer used ReLU. The lab uses GELU, a smooth alternative common in later encoder stacks. Either activation is acceptable for this toy task.

---

## 6. Residuals and LayerNorm

Deep stacks train more reliably when each sublayer learns a residual correction:

```text
x = x + Sublayer(Norm(x))     # pre-norm, used by the lab
```

The original paper used post-norm:

```text
x = Norm(x + Sublayer(x))
```

Pre-norm keeps a clean identity path from input to output, which helps gradients in deeper stacks. The lab uses pre-norm and a final LayerNorm after the last layer.

```mermaid
flowchart TD
  x[Input x] --> n1[LayerNorm]
  n1 --> attn[Multi-head self-attention]
  attn --> add1[Add residual]
  x --> add1
  add1 --> n2[LayerNorm]
  n2 --> ffn[Feed-forward]
  ffn --> add2[Add residual]
  add1 --> add2
  add2 --> y[Layer output]
```

ASCII of one encoder layer:

```text
x ----------------------+
 |                      |
 LayerNorm              |
 |                      |
 Multi-head attention   |
 |                      |
 + <--------------------+
 |
 +----------------------+
 |                      |
 LayerNorm              |
 |                      |
 FFN                    |
 |                      |
 + <--------------------+
 y
```

### 6.1 Why LayerNorm rather than BatchNorm

LayerNorm normalizes across the feature axis of each token vector. It does not depend on other examples in the batch. Sequence models see variable padding and small batches, so a per-token normalizer is a natural fit. BatchNorm remains common in CNNs (Chapter 12).

For a vector u of width D:

```text
mean = average(u)
var  = average((u - mean)^2)
u_hat = (u - mean) / sqrt(var + eps)
out = gamma * u_hat + beta
```

`gamma` and `beta` are learned length-D parameters. `nn.LayerNorm(d_model)` implements this.

### 6.2 Residuals keep a gradient highway

The add `x + Sublayer(...)` gives backpropagation a path that skips the sublayer. That path is the Transformer’s analogue of the LSTM cell highway from Chapter 15. Attention can still mix content; the residual lets the original token vector survive if the sublayer has little to add.

---

## 7. The A-before-B Task

Vocabulary ids:

```text
0 PAD   (reserved, unused in the generated sequences)
1 A
2 B
3 X
4 Y
```

Generator rules:

- length T=8
- fillers are X or Y
- exactly one A and one B occupy two distinct positions
- label 1 if the index of A is smaller than the index of B
- label 0 otherwise

```text
example tokens: [3, 4, 4, 4, 3, 1, 2, 4]
                 X  Y  Y  Y  X  A  B  Y
label 1 because A sits before B
```

```mermaid
flowchart TD
  fill[Fill sequence with X/Y noise] --> place[Place A and B at two positions]
  place --> lab["label = 1 if pos(A) < pos(B)"]
  lab --> enc[Tiny encoder]
  enc --> acc[Test accuracy]
```

The positive rate stays near 0.5, so chance accuracy is about 0.5 and chance cross-entropy is about 0.693.

Mean pooling after the encoder is allowed because positional encodings have already written order into the token vectors. Pooling then summarizes a sequence whose vectors know where they sat.

---

## 8. Tiny Encoder Implementation Map

Read `main.py` in this order:

1. `SinusoidalPositionalEncoding` — builds a `(1, max_len, D)` buffer and adds a prefix of it
2. `MultiHeadSelfAttention` — QKV linear, head reshape, scaled dots, merge, output projection
3. `FeedForward` — two linears with GELU
4. `EncoderLayer` — pre-norm residual attention, then pre-norm residual FFN
5. `TinyTransformerEncoder` — embed, optional PE, stacked layers, final norm, mean pool, head

```text
TinyTransformerEncoder
  embed
  pos
  layers[0]: EncoderLayer
  layers[1]: EncoderLayer
  final_norm
  mean over time
  head
```

The flag `use_positional_encoding` lets the same class train both comparison models. When the flag is false, the encoder sees content without clocks.

Parameter intuition for the lab width:

```text
embedding:     5 * 32
one attn QKV:  32 * 96 + biases
one attn out:  32 * 32
one FFN:       32*64 + 64*32
LayerNorms:    small
head:          32*2
```

The model is small enough for CPU training in seconds, and large enough to solve the order task when positions are present.

---

## 9. Worked Lab Walkthrough

Run:

```bash
python -m code.ch18_transformer.main
```

### Stage A — positional encoding printout

Check that even channels start at 0 and odd channels start at 1 for position 0, matching `sin(0)=0` and `cos(0)=1`. Confirm nearby-position cosine exceeds distant-position cosine.

### Stage B — library MHA shape check

Read the printed shapes. This stage exists to connect the explicit lab module with `nn.MultiheadAttention`. The trained encoder does not call the library module.

### Stage C — task tensors

Confirm one A and one B in the example, and confirm the label matches their order. Check that the train positive rate is near 0.5.

### Stage D — train with PE

Accuracy should rise quickly. A representative run reaches 1.000 by epoch 5.

### Stage E — train without PE

Accuracy should stay near chance through epoch 25. Loss stays near 0.693.

### Stage F — inspection

The lab prints one test sequence, the true label, the PE model’s prediction, and the last-layer attention shape `(B, heads, T, T)`. Then it prints both final accuracies.

Figures:

- `outputs/encoder_pe_loss.png`
- `outputs/pe_vs_no_pe_loss.png`

```mermaid
flowchart TB
  A[PE numeric demo] --> B[MHA shape check]
  B --> C[Build order task]
  C --> D[Train with PE]
  D --> E[Train without PE]
  E --> F[Compare accuracy]
```

Shared helpers match earlier labs: `set_seed`, `get_device`, `plot_curve`, and the Chapter 01 `sys.path` pattern.

---

## 10. Reading Attention Maps

A weight tensor `(heads, T, T)` can be drawn as heatmaps. Row i is the query position. Column j is the key position. A bright cell means query i mixed key j strongly.

```text
query \ key  0  1  2  3  4  5  6  7
0            .  .  .  .  .  #  .  .
1            .  .  .  .  .  .  #  .
...
```

On the A-before-B task, a useful head often places mass on the A and B positions. Do not expect every head to look interpretable. Some heads track fillers. Some heads stay diffuse. Use maps as diagnostics, then trust held-out accuracy for the scientific claim.

You can ablate a head at evaluation time by zeroing its slice and measuring the accuracy drop. A large drop means the classifier relied on that head for this toy task.

---

## 11. Encoder, Decoder, and Full Transformer

This chapter implements an **encoder**: every position may read every position, and the output is a pooled class score.

A **decoder** adds:

- causal self-attention
- cross-attention over encoder outputs
- typically a next-token head

```text
encoder:  bidirectional self-attention + FFN
decoder:  causal self-attention + cross-attention + FFN
```

```mermaid
flowchart LR
  src[Source tokens] --> enc[Encoder stack]
  enc --> mem[Memory keys and values]
  tgt[Target tokens] --> dec[Decoder stack]
  mem --> dec
  dec --> next[Next-token logits]
```

Machine translation uses the full encoder-decoder. Classification and embedding models often use encoder-only stacks. Autoregressive language models often use decoder-only stacks with causal masks. The lab’s encoder is the right first build because the order task needs bidirectional reading and a single label.

`nn.Transformer` packages encoder and decoder stacks. Calling it without understanding the blocks hides residuals, norms, and masks. After you can draw one `EncoderLayer`, the library class becomes a convenience rather than a mystery.

---

## 12. Training Notes for Tiny Transformers

### Learning rate

Attention stacks are sensitive to large learning rates. The lab uses 0.003 with Adam and clips gradients at max norm 1.0. If loss becomes NaN, lower the learning rate before you change the architecture.

### Depth

Two layers suffice for T=8. Extra layers help harder tasks and need more careful normalization. Pre-norm is already in place if you add layers in an exercise.

### Width and heads

Keep `d_model % n_heads == 0`. If you set `n_heads=3` with `d_model=32`, the lab raises an error on purpose.

### Pooling choices

Mean pool is simple. Another common choice is a dedicated CLS token prepended to the sequence, with the classifier reading only that position. CLS pooling needs an extra embedding and a position. Mean pool is enough here.

### Data size

The order task is easy once positions exist. 1024 training sequences are plenty. If you shrink the training set to 64, watch for overfitting and report test accuracy.

---

## 13. From RNN Memory to Transformer Mixing

| Theme | RNN / LSTM | Transformer encoder |
|-------|------------|---------------------|
| Mix past | recurrent carry | self-attention |
| Order | built into the time loop | injected by positional codes |
| Path length | grows with T | one hop per layer |
| Parallelism over T | limited by the loop | high, all positions at once |
| Memory of long T | gated state, still compressed | every position remains addressable |

```mermaid
flowchart LR
  rnn[Ch14 RNN] --> lstm[Ch15 LSTM]
  lstm --> emb[Ch16 embeddings]
  emb --> attn[Ch17 attention]
  attn --> xf[Ch18 Transformer encoder]
```

Transformers did not make recurrence useless. Streaming sensors, tiny devices, and some online filters still favor recurrent cells. Transformers dominate many text and vision settings because parallel mixing and direct long-range reads scale well on modern accelerators.

The educational path in this book is cumulative: you needed hidden states to understand memory, embeddings to feed discrete tokens, and QKV attention to understand the mix that each encoder layer performs.

---

## 14. Common Mistakes

1. **Calling `nn.Transformer` and skipping the block diagram.** Learn the residual attention-FFN pattern first.

2. **Forgetting positional encodings on an order-sensitive task.** The lab’s no-PE run is the cautionary baseline.

3. **Setting `d_model` not divisible by `n_heads`.** Head reshape will fail.

4. **Softmax over the feature axis.** Softmax belongs on the key axis of the T-by-T scores.

5. **Scaling by `sqrt(d_model)` instead of `sqrt(d_head)`.** Each head’s dots use head width.

6. **Dropping residuals.** Deep stacks become hard to train, and the identity path disappears.

7. **Using BatchNorm over the batch of sequences without care.** LayerNorm is the default token normalizer here.

8. **Mean-pooling a no-PE encoder and expecting order accuracy.** Pooling cannot invent positions.

9. **Reading `nn.MultiheadAttention` weights without checking `average_attn_weights`.** Averaging heads changes the returned shape.

10. **Leaking labels through token identity.** The task uses both A and B in every sequence so the classifier cannot succeed by detecting presence alone.

11. **Training only the PE model and skipping the ablation.** The comparison is the evidence that positions matter.

12. **Assuming attention maps are a full explanation of the decision.** Later FFN layers and pooling also shape the logits.

---

## 15. Mini Reference Card

```text
input:        token ids (B, T)
embed + PE:   (B, T, D)
MHA:          Q,K,V split into heads; softmax(QK^T / sqrt(d_head)) V
FFN:          D -> d_ff -> D at each position
block:        residual + LayerNorm around MHA and FFN
pool:         mean over T
lab task:     label 1 iff A appears before B
lab result:   PE succeeds; no PE stays near chance
library note: nn.MultiheadAttention matches the MHA family
```

ASCII of the lab encoder:

```text
ids -> Embed -> +PE -> [MHA + FFN] -> [MHA + FFN] -> Norm -> mean -> logits
                         ^ residual      ^ residual
                         ^ LayerNorm     ^ LayerNorm
```

---

## 16. Exercises

1. Compute `PE(0)` and `PE(1)` by hand for `d_model=4`. Use the formula in Section 3.

2. Change `N_LAYERS` from 2 to 1. Does the PE model still solve the task?

3. Replace sinusoidal PE with a learned `nn.Embedding(SEQ_LEN, D_MODEL)`. Compare test accuracy.

4. Swap mean pool for “read position 0 only” after inserting a CLS token. Report accuracy.

5. Set `use_positional_encoding=False` and also concatenate a one-hot position id onto each embedding. Does the ablation recover?

6. Replace the explicit `MultiHeadSelfAttention` with `nn.MultiheadAttention` inside `EncoderLayer`. Match PE accuracy.

7. Add a padding mask after appending two PAD tokens to every sequence. Confirm shapes still line up.

8. Visualize one head’s 8-by-8 attention matrix for a test sequence where A is at index 1 and B is at index 6.

9. Count parameters of `TinyTransformerEncoder` with the lab widths. Show the embedding, attention, FFN, and head contributions.

10. Train with `N_HEADS=1` and with `N_HEADS=8`. Keep `d_model=32`. Compare speed and accuracy.

11. Explain why the no-PE model cannot use “A is present” as a feature to solve the task.

12. Draw post-norm and pre-norm residual diagrams. Mark where LayerNorm sits in each.

---

## 17. Summary

A Transformer encoder embeds tokens, adds positional codes, and stacks layers that combine multi-head self-attention, a position-wise feed-forward network, residual connections, and LayerNorm. Self-attention lets every position read every other position in one hop. Positional codes supply the order that content-only attention lacks.

The Chapter 18 lab builds that encoder from modules, checks shapes against `nn.MultiheadAttention`, and trains on the A-before-B task. With positional encodings, test accuracy reaches 1.000. Without them, accuracy stays near chance. That ablation shows why a Transformer is more than an attention call: the surrounding clocks, residuals, norms, and feed-forward maps are part of the architecture.

You now have the sequence-model spine of this book: RNN memory, LSTM gates, embeddings, attention, and a tiny Transformer encoder. Later chapters turn to debugging, saving, and the limits of these systems.

## Bridge to Chapter 19

```mermaid
flowchart LR
  xf[Ch18 tiny encoder] --> dbg[Ch19 debugging training]
  dbg --> shapes[Shapes, NaNs, dead units]
  shapes --> triage[Learning-rate triage]
```

When a Transformer run fails, the first suspects are the same as in earlier chapters: tensor shapes, unstable logits, and a learning rate that is too large. Chapter 19 organizes that triage.
