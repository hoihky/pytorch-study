# Chapter 17 — Attention Primer

> Companion code: `code/ch17_attention_primer/main.py`  
> Run from the repository root: `python -m code.ch17_attention_primer.main`

## Learning Objectives

After this chapter you should be able to:

- Explain soft attention as a weighted average with learned or computed weights
- Compute alignment scores, scale them, and turn them into a distribution with softmax
- Distinguish queries, keys, and values in a retrieval picture
- Implement single-head scaled dot-product attention with matrix multiplies
- Train a tiny QKV retriever that copies the value from the matching memory slot
- Read attention weights and alignment accuracy from the lab
- See how this lookup becomes the core of a Transformer block in Chapter 18

## How to Study This Chapter

```mermaid
flowchart LR
  bottleneck[RNN memory bottleneck] --> soft[Soft attention weights]
  soft --> scores[Alignment scores]
  scores --> qkv[Query key value]
  qkv --> run[Run the Chapter 17 lab]
  run --> heat[Read the attention heatmap]
  heat --> exercises[Complete the exercises]
```

Work the numeric demo in Section 4 with a calculator or a short Python snippet before you train anything. The lab’s first printout is that same arithmetic.

---

## 1. Motivation: A Fixed Hidden State Is a Narrow Pipe

An RNN or LSTM reads a sequence and compresses it into a hidden vector of width H. For a short memory task that compression can succeed. For a long source sentence, a captioning encoder, or a memory bank with many slots, one vector becomes a bottleneck.

```text
x_1, x_2, ..., x_T  -->  RNN  -->  h_T  -->  decoder
                              ^
                              |
                     all past must fit here
```

Attention offers a different interface. Keep a set of vectors, one per source position or memory slot. When the model needs information, it builds a **query**, compares that query with every **key**, and mixes the corresponding **values**.

```text
memory slots:   (k_1, v_1), (k_2, v_2), (k_3, v_3), (k_4, v_4)
query:          q  matches  k_3
weights:        small, small, large, small
output:         mostly v_3
```

```mermaid
flowchart TD
  q[Query] --> cmp[Compare with every key]
  k1[Key 1] --> cmp
  k2[Key 2] --> cmp
  k3[Key 3] --> cmp
  cmp --> w[Softmax weights]
  v1[Value 1] --> mix[Weighted sum]
  v2[Value 2] --> mix
  v3[Value 3] --> mix
  w --> mix
  mix --> ctx[Context vector]
```

The mix is **soft**. Every slot can contribute a little. Soft weights are differentiable, so gradient descent can train the comparison. Hard selection (pick the single best slot) is easier to describe and harder to train, because the argmax has zero gradient almost everywhere.

This chapter stays with one query and one head. Chapter 18 stacks many queries, many heads, and position codes into a Transformer encoder.

---

## 2. Soft Attention in One Equation

Given a query vector q and a list of source states s_1 ... s_S:

```text
score_j     = align(q, s_j)
weight_j    = softmax(score)_j
context     = sum_j weight_j * s_j
```

If the source states play both the key role and the value role, this is classical additive or dot-product attention over encoder outputs. The QKV form splits those roles:

```text
key_j   = K_proj(source_j)
value_j = V_proj(source_j)
query   = Q_proj(cue)
```

Then the same three lines run on the projected vectors.

```text
        keys                 values
     k1 k2 k3 k4          v1 v2 v3 v4
      \ |  | /              \ |  | /
       scores vs q           weighted by softmax
            |                      |
         softmax weights ----------+
                                   |
                                context
```

Properties to remember:

- weights are nonnegative
- weights sum to 1
- the context has the same width as a value vector
- a sharp distribution copies one value; a flat distribution averages many values

---

## 3. Alignment Scores

An alignment score answers: how well does this query match this key?

### 3.1 Dot product

```text
score(q, k) = q · k
```

If both vectors are length-normalized, the dot product equals cosine similarity from Chapter 16. Unnormalized dots also grow with vector length, which can saturate softmax.

### 3.2 Scaled dot product

The Transformer convention divides by the square root of the key width D:

```text
score(q, k) = (q · k) / sqrt(D)
```

If coordinates of q and k are roughly independent with variance 1, the raw dot product has variance about D. Dividing by `sqrt(D)` brings the variance back toward 1, so softmax stays in a sensitive range.

```text
D=4,   sqrt(D)=2
raw scores:     [0.92, 0.24, -0.47]
scaled scores:  [0.46, 0.12, -0.235]
```

The lab’s numeric demo uses D=3, so it divides by `sqrt(3)`.

### 3.3 Additive alignment

Older seq2seq models used a small MLP:

```text
score(q, k) = v^T tanh(W_q q + W_k k)
```

Additive scores can work well when q and k have different widths. Scaled dots dominate modern Transformer code because they map onto fast matrix multiplies. This chapter teaches scaled dots and mentions additive scores so older diagrams remain readable.

```mermaid
flowchart LR
  q[Query] --> dot[Dot product]
  k[Key] --> dot
  dot --> scale[Divide by sqrt D]
  scale --> soft[Softmax over keys]
```

---

## 4. Worked Numeric Demo

The lab starts with a fixed query, three keys, and three 2-D values:

```text
query = [1.0, 0.2, -0.1]

keys:
  k1 = [ 0.9, 0.1, 0.0]
  k2 = [ 0.1, 0.8, 0.2]
  k3 = [-0.4, 0.0, 0.7]

values:
  v1 = [1.0, 0.0]
  v2 = [0.0, 1.0]
  v3 = [0.5, 0.5]
```

Raw dots with the query:

```text
q·k1 = 1.0*0.9 + 0.2*0.1 + (-0.1)*0.0 = 0.92
q·k2 = 1.0*0.1 + 0.2*0.8 + (-0.1)*0.2 = 0.24
q·k3 = 1.0*(-0.4) + 0.2*0.0 + (-0.1)*0.7 = -0.47
```

Scale by `sqrt(3) ≈ 1.732`:

```text
scaled ≈ [0.531, 0.139, -0.271]
```

Softmax (after the usual max-subtraction for stability):

```text
weights ≈ [0.471, 0.318, 0.211]
sum     = 1.000
```

Context:

```text
context = 0.471*v1 + 0.318*v2 + 0.211*v3
        ≈ [0.576, 0.424]
```

```text
weight
  0.47 |  *
  0.32 |      *
  0.21 |          *
       +----------------
         k1   k2   k3
```

The query leans toward k1, so the context leans toward v1 = `[1, 0]`, with noticeable mass still on v2 and v3. Soft attention rarely produces a pure one-hot unless the matching score dominates.

Recompute softmax yourself:

```text
exp(0.531) ≈ 1.701
exp(0.139) ≈ 1.149
exp(-0.271) ≈ 0.763
sum ≈ 3.613
weights ≈ [0.471, 0.318, 0.211]
```

The lab prints the same rounded figures. If your hand values drift in the third decimal, check whether you scaled before softmax.

---

## 5. Softmax as a Differentiable Lookup

A hard dictionary lookup returns one value. Soft attention returns a blend. The blend is useful for two reasons:

1. Gradients flow into the scores, so the model can learn what “match” means.
2. Partial matches can contribute when the cue is noisy.

```mermaid
flowchart TD
  scores[Alignment scores] --> stable[Subtract max]
  stable --> exp[Exponentiate]
  exp --> norm[Divide by sum]
  norm --> w[Weights]
  w --> mix[Mix values]
```

Temperature is an optional extra divisor on the scores. Higher temperature flattens the weights. Lower temperature sharpens them. The lab uses temperature 1 after the `sqrt(D)` scale.

Masking is the other common softmax companion. Set forbidden positions to a large negative score before softmax, and their weights become ~0. Padding masks and causal masks in Chapter 18 are exactly this trick. The Chapter 17 memory bank has no padding, so every slot is visible.

---

## 6. Queries, Keys, and Values

The three names come from information retrieval:

| Role | Everyday analogue | Tensor in the lab |
|------|-------------------|-------------------|
| Query | the search phrase | cue projected to attention width |
| Key | the index card on each record | each memory key projected |
| Value | the record body | each memory value projected |

A library search does not compare the phrase with the book’s full text first. It compares the phrase with catalog keys, then returns the matching books. QKV attention is that pattern with vectors.

```text
cue  --Q_proj--> q
keys --K_proj--> K
vals --V_proj--> V

weights = softmax(q K^T / sqrt(D))
context = weights V
pred    = out_proj(context)
```

Why project at all? The raw cue and the raw keys may already live in a useful space, as they do in the numeric demo. Learned projections let the model choose a comparison space and a value space. In self-attention, the same token vectors produce Q, K, and V through three maps. Chapter 18 uses that self-attention form.

```mermaid
flowchart LR
  cue[Cue] --> Q[Q projection]
  keys[Keys] --> K[K projection]
  vals[Values] --> V[V projection]
  Q --> attn[Scaled dot attention]
  K --> attn
  V --> attn
  attn --> out[Output projection]
```

The lab uses bias-free linear maps for Q, K, and V, attention width 8, key width 4, and value width 3.

---

## 7. Single-Head Retrieval Task

Each training example builds four memory slots.

- Keys are random 4-D vectors, L2-normalized.
- Slot s stores a value pattern based on a one-hot of width 3, plus a 0.25 spill into the next coordinate.
- A target slot is chosen uniformly.
- The cue is a copy of that slot’s key.
- The target is that slot’s value.

```text
slot 0 key:  random unit vector    value: [1.00, 0.25, 0.00]
slot 1 key:  random unit vector    value: [0.00, 1.00, 0.25]
slot 2 key:  random unit vector    value: [0.25, 0.00, 1.00]
slot 3 key:  random unit vector    value: [1.00, 0.25, 0.00]
cue = key of the chosen slot
target = value of the chosen slot
```

The model never receives the slot index. It must compare the cue with the keys, place attention on the matching slot, and reconstruct the value.

```mermaid
flowchart TD
  gen[Sample four keys] --> pick[Pick target slot]
  pick --> cue[Cue = matching key]
  pick --> tgt[Target = matching value]
  cue --> model[Single-head retriever]
  keys[All keys] --> model
  vals[All values] --> model
  model --> mse[MSE vs target]
  model --> acc[Argmax weight vs true slot]
```

Two metrics matter:

- **MSE** between predicted and target values
- **alignment accuracy**: whether `argmax(weights)` equals the true slot

A representative CPU run:

```text
epoch 01  test_mse ≈ 0.111  align_acc ≈ 0.977
epoch 05  test_mse ≈ 0.012  align_acc ≈ 1.000
epoch 30  test_mse ≈ 0.004  align_acc ≈ 1.000
```

After training, printed weights look nearly one-hot on the true slot, and the predicted value matches the target pattern.

```text
ex0: true_slot=1  weights=[0.0, 1.0, 0.0, 0.0]
ex1: true_slot=3  weights=[0.0, 0.0, 0.0, 1.0]
```

The figure `outputs/attention_heatmap.png` shows 12 test rows. A successful heatmap is a bright cell on the true slot of each row and dark cells elsewhere.

```text
example \ slot   0    1    2    3
0                .    #    .    .
1                .    .    .    #
2                #    .    .    .
```

---

## 8. Matrix Form of Single-Head Attention

For one query row and S keys:

```text
Q: (1, D)
K: (S, D)
V: (S, D_v)

scores  = Q K^T / sqrt(D)     # (1, S)
weights = softmax(scores)     # (1, S)
context = weights V           # (1, D_v)
```

The lab writes this with batch dimensions:

```python
def scaled_dot_product_attention(query, key, value):
    d = query.shape[-1]
    scores = torch.matmul(query, key.transpose(-2, -1)) / (d ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    context = torch.matmul(weights, value)
    return context, weights
```

Shapes in the retriever:

```text
cue:     (B, key_dim)
keys:    (B, S, key_dim)
values:  (B, S, value_dim)
q:       (B, 1, attn_dim)
k:       (B, S, attn_dim)
v:       (B, S, attn_dim)
weights: (B, S)
pred:    (B, value_dim)
```

Print these shapes once. Attention bugs are usually swapped axes in the `K^T` multiply.

```text
Q (B, 1, D)  x  K^T (B, D, S)  -> scores (B, 1, S)
weights (B, 1, S)  x  V (B, S, D) -> context (B, 1, D)
```

---

## 9. Self-Attention Versus Cross-Attention

This chapter’s retriever is a form of **cross-attention**: the query comes from the cue, and the keys/values come from the memory bank.

**Self-attention** builds Q, K, and V from the same sequence. Every position queries every position.

```text
cross-attention:
  Q from decoder or cue
  K, V from encoder or memory

self-attention:
  Q, K, V from one sequence
```

```mermaid
flowchart TB
  subgraph cross [Cross-attention retrieval]
    cue2[Cue] --> q2[Q]
    mem[Memory] --> kv[K and V]
    q2 --> mix2[Context]
    kv --> mix2
  end
  subgraph self [Self-attention]
    seq[Sequence] --> qkv[Q K V from same tokens]
    qkv --> mix3[Each position reads the sequence]
  end
```

Encoder self-attention lets token 3 read token 7 in one hop. An RNN needs several recurrent steps to mix those positions. That one-hop mixing is a central reason Transformers replaced recurrent encoders in many NLP systems. Chapter 18 implements the encoder form.

Causal self-attention adds a mask so position t cannot read positions greater than t. The Chapter 17 lab has no causal mask because retrieval is allowed to inspect every slot.

---

## 10. Attention as Soft Dictionary Lookup

You can treat the memory bank as a differentiable dictionary:

```text
dictionary = { key_s : value_s  for s in slots }
query      = cue
result     = soft_lookup(dictionary, query)
```

Hard dictionaries need exact key equality. Soft lookup uses similarity, so a noisy cue can still retrieve if the projections learn to ignore the noise. In the lab the cue is an exact copy of one key, which makes the task clean. After you finish the exercises, add a little Gaussian noise to the cue and watch alignment accuracy.

```text
exact cue:   align_acc high, weights sharp
noisy cue:   align_acc may drop, weights spread
```

That experiment connects attention back to cosine similarity: retrieval succeeds while the cue remains closer to the true key than to the distractor keys.

---

## 11. Worked Lab Walkthrough

Run:

```bash
python -m code.ch17_attention_primer.main
```

### Stage A — numeric soft attention

Match the printed raw scores, scaled scores, weights, and context against Section 4. Confirm the weights sum to 1.

### Stage B — retrieval tensors

Read the example cue, the 4-by-4 key matrix, the target slot, and the target value. Check that the cue equals the key row of the target slot.

### Stage C — training

Watch MSE fall and alignment accuracy rise. Alignment often reaches 1.0 before MSE reaches its floor, because the argmax can be correct while the copied value is still slightly off.

### Stage D — inspection

Read three test examples. Weights should peak on the true slot. Predictions should sit near the target triples.

### Stage E — figures

- `outputs/retrieval_loss.png`
- `outputs/attention_heatmap.png`

Shared helpers: `set_seed`, `get_device`, `plot_curve`. The repository root is on `sys.path`, matching Chapter 01.

```mermaid
flowchart TB
  A[Numeric demo] --> B[Build retrieval batches]
  B --> C[Train QKV retriever]
  C --> D[Print weights and predictions]
  D --> E[Save loss curve and heatmap]
```

---

## 12. Multi-Head Attention Preview

One head produces one set of weights. Multi-head attention runs several QKV projections in parallel, each with a smaller width, then concatenates the head outputs.

```text
head 1:  maybe match on identity
head 2:  maybe match on a secondary cue
concat + output projection -> mixed vector
```

```mermaid
flowchart LR
  x[Input] --> h1[Head 1]
  x --> h2[Head 2]
  x --> h3[Head 3]
  x --> h4[Head 4]
  h1 --> cat[Concatenate]
  h2 --> cat
  h3 --> cat
  h4 --> cat
  cat --> proj[Output projection]
```

Heads can specialize. On the retrieval toy, one head is enough because a single cue identifies the slot. On language, one head may track syntax while another tracks coreference. Chapter 18 uses four heads on a width-32 encoder.

The scaling rule inside each head uses the **head** dimension, not the full model width. If `d_model=32` and `n_heads=4`, each head has width 8, and the divisor is `sqrt(8)`.

---

## 13. What Attention Does Not Automatically Provide

Attention mixes content. It does not, by itself, encode order. If you shuffle the memory slots and shuffle the values with them, the same cue still retrieves the same value. Order-free lookup is a strength for dictionaries and a weakness for sequences whose meaning depends on position.

Chapter 18 therefore adds positional encodings before the encoder stack. Without those codes, the A-before-B toy task stays near chance.

Attention also does not create information that the values lack. If every value is zero, the context is zero no matter how sharp the weights are.

Finally, attention weights are a useful diagnostic and an incomplete explanation. A high weight means the head mixed that slot strongly. It does not prove that the slot caused the final class decision after later layers.

---

## 14. Common Mistakes

1. **Softmax over the wrong axis.** Softmax must run over slots (keys), not over feature channels.

2. **Forgetting `sqrt(D)`.** Unscaled dots can make softmax extremely peaked at initialization and slow the early gradient.

3. **Using `K` without a transpose in the score multiply.** Check that scores have shape `(..., n_queries, n_keys)`.

4. **Mixing key width and value width.** Scores compare Q with K. The mix uses V. Those widths can differ; the lab keeps them distinct on purpose.

5. **Reporting only MSE.** A model can lower MSE by predicting the average value. Alignment accuracy checks that the right slot was found.

6. **Interpreting untrained weights.** Random projections produce messy heatmaps. Train first.

7. **Leaking the slot index into the model.** The cue must be the key vector, not the integer slot id.

8. **Assuming attention replaces the need for a loss.** Weights are intermediate. The lab still trains with MSE on the reconstructed value.

9. **Applying a causal mask on a retrieval bank that should be fully visible.** Masks encode constraints. Use them only when the constraint is real.

10. **Comparing queries and keys of different widths without a projection.** Dot products need equal last dimensions.

11. **Dropping the output projection and expecting value-width outputs from attention-width contexts.** The lab’s `out` layer maps attention width back to value width.

12. **Treating attention as a recurrent state.** Each query reads the bank directly. There is no hidden carry unless you add one.

---

## 15. Mini Reference Card

```text
score:     (q · k) / sqrt(D)
weights:   softmax(scores) over keys
context:   sum_j weight_j * value_j
QKV:       q = Q(cue), k = K(keys), v = V(values)
lab slots: 4
lab heads: 1
metrics:   MSE and alignment accuracy
success:   weights peak on the true slot
next:      multi-head self-attention in Ch 18
```

ASCII of the lab retriever:

```text
cue ---- Q_proj ---- q --+
                         |  scores / sqrt(D) -> softmax -> weights
keys --- K_proj ---- K --+
values - V_proj ---- V -------- weighted sum -> context -> out -> pred
```

---

## 16. Exercises

1. Recompute the Section 4 softmax weights from the scaled scores. Show the exponentials.

2. Repeat the numeric demo **without** dividing by `sqrt(D)`. How do the weights change?

3. Add Gaussian noise with standard deviation 0.05 to the retrieval cue. Report alignment accuracy.

4. Increase `N_SLOTS` from 4 to 8 and widen the value rule as needed. Does alignment stay high?

5. Remove the Q/K/V projections and attend with raw keys and values after padding values to width 4. What happens?

6. Replace scaled dots with an additive score MLP. Match alignment accuracy on the same seed.

7. Force uniform weights at evaluation time. What MSE do you observe, and why?

8. Plot a histogram of the maximum attention weight on the test set after epoch 1 and after the final epoch.

9. Implement a padding mask for a fifth dummy slot whose key is zeros. Confirm its weight stays near zero after training.

10. Write the batched shape of `scores` when `query` is `(B, T, D)` and `key` is `(B, S, D)`. This is the self-attention shape used in Chapter 18.

11. Explain why alignment accuracy can be 1.0 while MSE is still above zero.

12. The numeric demo’s context is about `[0.576, 0.424]`. Which value vector would you expect if the weights collapsed to a one-hot on k1?

---

## 17. Summary

Soft attention compares a query with a set of keys, turns the scores into weights, and returns a weighted sum of values. Scaled dot products keep softmax in a stable range. The Chapter 17 lab first prints a fully numeric three-key example, then trains a single-head QKV retriever on a four-slot memory bank. After training, attention mass concentrates on the matching slot and the predicted value copies the stored pattern.

This lookup is the computational heart of the Transformer. Chapter 18 adds multiple heads, feed-forward blocks, residual paths, LayerNorm, and positional encodings, then trains a tiny encoder on a sequence task that order alone can solve.

## Bridge to Chapter 18

```mermaid
flowchart LR
  primer[Ch17 single-head QKV] --> mha[Ch18 multi-head self-attention]
  mha --> block[Residual FFN LayerNorm]
  block --> pe[Positional encoding]
  pe --> toy[A-before-B encoder task]
```

Keep the score-softmax-mix loop in mind. A Transformer layer runs that loop for every position, then applies a small MLP at each position.
