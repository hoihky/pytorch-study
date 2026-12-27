# Chapter 16 — Vector Embeddings

> Companion code: `code/ch16_embeddings/main.py`  
> Run from the repository root: `python -m code.ch16_embeddings.main`

## Learning Objectives

After this chapter you should be able to:

- Explain why discrete tokens need dense vectors before a neural net can mix them
- Describe an embedding table as a trainable lookup
- Compute cosine similarity between two embedding rows
- Train a skip-gram style model on a synthetic catalog vocabulary
- Read nearest-neighbor lists and a similarity heatmap
- Train a toy next-item predictor that uses the same table idea
- Avoid common embedding mistakes: frozen random ids, leaking the pad row, and judging raw Euclidean distance on unnormalized vectors

## How to Study This Chapter

```mermaid
flowchart LR
  ids[Token ids] --> table[Embedding lookup]
  table --> sim[Cosine similarity]
  sim --> train[Train skip-gram lab]
  train --> nn[Nearest neighbors]
  nn --> next[Next-item prediction]
  next --> exercises[Complete the exercises]
```

Chapters 14 and 15 consumed numeric pulses. This chapter switches to discrete names: `cat`, `car`, `apple`, and a few glue tokens. The names themselves never enter a matrix multiply. Their row indices do.

---

## 1. Motivation: Names Are Not Numbers

A network multiplies matrices. The token `cat` is not a matrix. You can assign `cat -> 1`, `dog -> 2`, `car -> 5`, but those integers invent a false geometry:

```text
id(cat)=1, id(dog)=2, id(car)=5
|1 - 2| = 1
|1 - 5| = 4
```

The arithmetic says `cat` is closer to `dog` than to `car` only because of the order you typed the vocabulary. Swap two rows in the dictionary and the geometry changes. The model would be learning the clerical order of a Python list.

One-hot vectors remove the fake order and keep a different problem. With vocabulary size V=15, `cat` becomes a length-15 vector with a single 1. One-hot rows are orthogonal: every pair of distinct tokens has cosine similarity 0. The representation says `cat` is unrelated to `dog` and unrelated to `car`. It also wastes space when V grows to tens of thousands.

An **embedding** assigns each token a short dense vector, for example length 8. Similar tokens can share directions. Dissimilar tokens can sit farther apart. The vectors start random and become useful through training.

```text
one-hot cat:  [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
embed   cat:  [+0.19, +0.47, -0.07, -0.00, -0.12, -0.42, +0.24, -0.50]
```

```mermaid
flowchart TD
  token["token string: cat"] --> id["integer id: 1"]
  id --> row["row 1 of table E"]
  row --> vec["dense vector e_cat in R^d"]
  vec --> model[RNN, MLP, attention, or decoder]
```

Embeddings are the standard bridge from symbols to the sequence models in the surrounding chapters. An RNN cell wants a feature vector `x_t`. An embedding table produces that vector from a token id.

---

## 2. The Embedding Table

Let V be the vocabulary size and D the embedding dimension. The table is a matrix:

```text
E in R^{V x D}
```

Lookup for a batch of ids is row selection:

```text
ids:     [1, 5, 9]          # cat, car, apple
vectors: [E[1], E[5], E[9]] # shape (3, D)
```

In PyTorch:

```python
table = nn.Embedding(num_embeddings=15, embedding_dim=8)
ids = torch.tensor([1, 5, 9])
vectors = table(ids)   # shape (3, 8)
```

`nn.Embedding` stores `weight` with shape `(V, D)`. The forward pass is differentiable with respect to the selected rows. Rows that never appear in the batch receive zero gradient on that step.

```text
        dim 0   dim 1   dim 2  ...  dim D-1
id 0    e00     e01     e02         e0,D-1     <pad>
id 1    e10     e11     e12         e1,D-1     cat
id 2    ...
id V-1  ...
```

ASCII lookup:

```text
ids ----> [ row gather ] ----> vectors
              ^
              |
         table E (V, D)
```

### 2.1 Padding index

Sequence batches often pad shorter examples with a reserved id, commonly 0. `nn.Embedding(..., padding_idx=0)` keeps that row at zeros and blocks its gradient. The Chapter 16 vocabulary includes `<pad>` even though the skip-gram sentences are unpadded, so you can see the reserved row in neighbor lists.

### 2.2 Initialization

The lab draws uniform values in `[-0.5, 0.5]`. Other common choices are small normals. The exact draw matters less than the later training signal. Untrained neighbors are meaningless; the lab prints three untrained rows so you can compare them with the trained neighbor lists.

### 2.3 Parameter count

```text
parameters = V * D
```

A 50,000-token vocabulary with D=128 already holds 6.4 million embedding parameters. Embeddings are often the largest table in a text model. The Chapter 16 lab keeps V=15 and D=8 so every row can be printed.

---

## 3. Similarity: Cosine First

Once tokens are vectors, “similar” needs a numeric definition. Two standard scores:

**Dot product**

```text
dot(u, v) = sum_i u_i v_i
```

**Cosine similarity**

```text
cos(u, v) = dot(u, v) / (||u|| * ||v||)
```

Cosine ignores length and compares direction. Two vectors that point the same way score 1. Orthogonal vectors score 0. Opposite vectors score -1.

```text
        ^ v
        |   /
        |  /  small angle -> cosine near 1
        | /
        |/______> u

        ^ v
        |
        |______> u     right angle -> cosine near 0
```

The lab L2-normalizes every row, then multiplies the matrix by its transpose:

```python
normed = F.normalize(weight, dim=1)
sim = normed @ normed.T
```

`sim[i, j]` is cosine similarity between tokens i and j. The diagonal is 1.

```mermaid
flowchart LR
  E[Embedding matrix] --> N[L2 normalize rows]
  N --> S[S = N N^T]
  S --> heat[Heatmap]
  S --> knn[Nearest neighbors of a query row]
```

Nearest neighbors of token q are the other rows with the highest cosine to q. After a successful catalog training run, the lab reports:

```text
cat   -> wolf, dog, fox, ...
car   -> bus, van, truck, ...
apple -> soup, bread, rice, ...
cosine(cat, dog) ≈ 0.99
cosine(cat, car) ≈ -0.13
```

Those numbers are the teaching check. Same-family items should cluster. Cross-family pairs should score much lower.

### 3.1 Why not raw Euclidean distance

If two vectors point the same way and one is twice as long, cosine stays 1 while Euclidean distance grows. Embedding training does not always control length. Normalize before you rank neighbors, or use cosine directly.

### 3.2 Similarity is not a human definition of meaning

The lab’s families are animals, vehicles, and foods because the synthetic sentences keep those words together. The embedding learns **distributional** similarity: tokens that share contexts receive similar vectors. In a real corpus, `cat` and `dog` share contexts such as pets, food, and sleep. In this lab, they share family sequences generated by the script.

---

## 4. Synthetic Catalog Vocabulary

The lab vocabulary is:

```text
<pad>
animals:  cat dog wolf fox
vehicles: car bus truck van
foods:    apple bread rice soup
glue:     the a
```

Sentences are short same-family sequences, length 4 to 6, with an occasional leading `the`:

```text
the wolf dog dog fox cat wolf
truck van truck van truck car
apple apple rice soup apple
```

```mermaid
flowchart TD
  pick[Pick a family] --> draw[Draw 4 to 6 items with replacement]
  draw --> glue{Add leading the?}
  glue -->|rarely| sent[Sentence]
  glue -->|usually| sent
  sent --> pairs[Skip-gram pairs]
```

Same-family generation is deliberate. If every sentence used the template `the X a a Y` with glue tokens everywhere, the hubs `the` and `a` would co-occur with every content word. Skip-gram would then pull animals, vehicles, and foods toward one shared direction. The first draft of a catalog model can fail for that data reason even when the optimizer is healthy. The lab therefore keeps glue rare.

Print a few sentences when you run the lab. Confirm that a sentence never mixes `cat` with `car`.

---

## 5. Skip-Gram Style Training

Skip-gram asks a center token to predict nearby context tokens. With window size 2, a sentence

```text
truck van truck van truck
```

yields pairs such as:

```text
center=van  context=truck
center=van  context=truck
center=van  context=van
...
```

```text
window = 2

index:  0      1     2      3     4
token:  truck  van   truck  van   truck
                 ^
              center
         |------|------|
         left          right
```

The lab model is:

```python
vectors = table(center_ids)          # (B, D)
logits  = decoder(vectors)           # (B, V)
loss    = cross_entropy(logits, context_ids)
```

`decoder` is a linear map from D to V with no bias. For a tiny vocabulary, full softmax over all tokens is cheap. Large vocabularies often use negative sampling or hierarchical softmax. Those tricks reduce compute. They do not change the geometric goal: centers that share contexts should land near each other.

```mermaid
flowchart LR
  center[Center id] --> emb[Embedding row]
  emb --> dec[Linear decoder]
  dec --> logits[Scores for every vocab item]
  logits --> ce[Cross-entropy vs true context id]
  ce --> upd[Update table and decoder]
```

Training settings in the lab:

| Setting | Value |
|---------|--------|
| sentences | 900 |
| window | 2 |
| embed dim | 8 |
| batch size | 64 |
| epochs | 25 |
| optimizer | Adam, lr = 0.05 |

A representative run drops skip-gram loss from about 1.58 to about 1.51. The absolute loss stays above zero because a center word has several plausible family neighbors, so the target distribution is not a single deterministic token. Neighbor quality matters more than driving loss to zero.

### 5.1 What the decoder learns

The decoder rows can be read as output embeddings. Some word2vec writeups keep a separate input table and output table. The lab uses `nn.Embedding` plus `nn.Linear` for clarity. After training, neighbor search uses the input table `model.table.weight`.

### 5.2 CBOW as the reverse task

Continuous bag-of-words (CBOW) averages context embeddings and predicts the center. Skip-gram predicts context from the center. Both produce useful tables. The lab implements skip-gram because the pair construction is easy to print and to count.

```text
skip-gram:  center  -> each context token
CBOW:       mean(context tokens) -> center
```

---

## 6. Toy Next-Item Prediction

A second lab stage treats the catalog as a next-item problem. Given a current item, predict a different item from the same family:

```text
cat  -> dog or wolf or fox
bus  -> car or van or truck
rice -> apple or bread or soup
```

The model is again a table plus a linear head:

```python
logits = head(table(item_ids))
```

This stage is closer to a recommender or a next-token classifier. Accuracy stays modest because three successors are valid and the labels are sampled uniformly among them. The useful check is the top-3 list:

```text
given   cat -> dog, wolf, fox
given   bus -> car, van, truck
given  rice -> bread, soup, apple
```

If those lists stay inside the family, the embedding-plus-head pipeline has learned the catalog rule.

```mermaid
flowchart TD
  cur[Current item id] --> row[Lookup embedding]
  row --> head[Linear scores over vocab]
  head --> top[Top-3 next items]
  top --> check{Same family?}
```

Skip-gram and next-item prediction share a moral: **the table is a reusable representation**. One training objective shapes the rows; another head can consume them. Chapter 13 made a similar point with pretrained vision backbones. Here the backbone is a lookup table.

---

## 7. From Embeddings to Sequence Models

A token RNN step looks like this:

```text
id_t  ->  e_t = E[id_t]  ->  h_t = RNNCell(e_t, h_{t-1})
```

```text
ids:     1    2    4    3
embed:  e1   e2   e4   e3
         |    |    |    |
RNN:    h1 -> h2 -> h3 -> h4 -> readout
```

The embedding can be trained jointly with the RNN, or initialized from a skip-gram table and then fine-tuned. Joint training lets the task reshape the vectors. Pretraining helps when labeled sequences are scarce and unlabeled text is plentiful.

Transformers in Chapter 18 also start with an embedding table. They add positional encodings because attention alone does not know order. Embeddings answer “which token is this?” Positions answer “where does it sit?”

```mermaid
flowchart LR
  ids[Token ids] --> E[Embedding]
  E --> plus[Add position code]
  plus --> enc[Encoder or RNN]
```

---

## 8. Worked Lab Walkthrough

Run:

```bash
python -m code.ch16_embeddings.main
```

### Stage A — vocabulary and sentences

Confirm `vocab_size=15`. Read four example sentences and check family purity.

### Stage B — untrained lookup

The lab prints ids and 8-D vectors for `cat`, `car`, and `apple`. These rows are random. Do not interpret them.

### Stage C — skip-gram training

Watch the loss. Then read nearest neighbors. Content words should retrieve same-family partners. Glue tokens have weaker, less meaningful neighbors because they appear rarely.

### Stage D — cosine check

```text
cosine(cat, dog)  high, near 1
cosine(cat, car)  low or negative
```

If both numbers are high, inspect the sentence generator. Mixed-family sentences or dominant glue tokens are the usual cause.

### Stage E — next-item top-3

Each probe should return three same-family names. Exact order among those three can vary.

### Stage F — figures

- `outputs/skipgram_loss.png` — training curve
- `outputs/cosine_heatmap.png` — V by V similarity
- `outputs/embedding_pca.png` — 2-D PCA scatter with token labels

On the heatmap, look for three bright blocks along the diagonal corresponding to animals, vehicles, and foods. On the PCA plot, look for three clusters.

```text
heatmap sketch (bright = similar):

         cat dog wolf fox car bus ...
cat       1   *   *    *   .   .
dog       *   1   *    *   .   .
wolf      *   *   1    *   .   .
fox       *   *   *    1   .   .
car       .   .   .    .   1   *
bus       .   .   .    .   *   1
```

Shared helpers: `set_seed`, `get_device`, `plot_curve`, plus local heatmap and PCA plots. PCA uses a NumPy SVD so the lab stays inside the repository’s existing dependencies.

---

## 9. Geometry After Training

A trained 8-D table is hard to picture directly. Two reductions help:

1. **Similarity matrix** — keeps all pairwise cosines.
2. **PCA scatter** — projects rows onto the two directions of largest variance.

PCA can overlap clusters that are separate in 8-D. Trust nearest neighbors and cosine pairs first. Use the scatter as a visual aid.

```mermaid
flowchart TD
  table[Trained table] --> cos[Cosine neighbors]
  table --> heat[Heatmap]
  table --> pca[PCA scatter]
  cos --> decision[Did families cluster?]
  heat --> decision
  pca --> decision
```

You can also measure a simple family score: average cosine among animal pairs, minus average cosine between animals and vehicles. A positive gap means the geometry matches the catalog.

---

## 10. Implementation Notes in PyTorch

### Integer dtype

Embedding ids must be `torch.long`. Float ids raise an error. Cast after any arithmetic on indices.

### Device movement

Move the table and the id tensor to the same device. `get_device` in the lab selects CUDA when it is available.

### Out-of-range ids

An id equal to V or larger crashes. Build `TOKEN_TO_ID` from the same `VOCAB` list that sizes the table.

### Weight tying

Language models sometimes share the embedding matrix with the output projection. Tying saves parameters and couples input and output geometry. The skip-gram lab keeps a separate decoder so the two roles stay visible.

### Freezing

Set `table.weight.requires_grad = False` to freeze a pretrained table. Freezing is useful when the downstream set is tiny. The Chapter 16 lab trains the table, so gradients stay on.

### Sparse gradients

`nn.Embedding(..., sparse=True)` produces sparse gradients. Sparse optimizers can help huge tables. The lab uses the default dense gradients.

---

## 11. Embeddings Beyond Words

The same lookup works for any discrete id:

| Domain | Token | Typical neighbor meaning |
|--------|--------|---------------------------|
| text | word or subword | similar usage |
| catalog | product id | co-viewed or co-bought items |
| music | track id | shared playlists |
| code | opcode or API name | similar call sites |
| biology | discrete event code | co-occurring measurements |

The Chapter 16 catalog is a stand-in for those domains. “Next-item prediction” is the catalog analogue of next-token prediction.

Subword vocabularies (pieces of words) reduce unknown-token problems. The lab uses whole-word tokens because V is tiny and every token is known.

Unknown tokens in a real system need a policy: a reserved `<unk>` row, a subword fallback, or a hashing trick. Pick one policy and keep it identical at train and serve time.

---

## 12. Common Mistakes

1. **Feeding raw integer ids into a linear layer.** The layer will treat id 5 as five times id 1. Use an embedding lookup.

2. **Judging untrained neighbors.** Random rows produce random friends. Train first.

3. **Forgetting to normalize before cosine ranking.** The lab normalizes inside `cosine_similarity_matrix`.

4. **Letting glue tokens dominate the corpus.** Hub tokens warp the geometry. Inspect sentence templates.

5. **Mixing families in the synthetic generator and still expecting clean clusters.** The training data defines the similarity.

6. **Using `float` ids.** Cast to `long`.

7. **Comparing models with different vocabularies as if rows aligned.** Row 3 is `wolf` only because of this lab’s list order.

8. **Ignoring the pad row.** If pad participates in skip-gram pairs, it becomes a fake neighbor. Keep pad out of pair construction unless you intend to model it.

9. **Expecting next-item accuracy near 1.0.** Three successors are valid. Read top-3 family membership.

10. **Evaluating cosine on the decoder matrix while reporting input-table neighbors.** Pick one matrix and name it.

11. **PCA as the only quality check.** Always print neighbors for a few query tokens.

12. **Training with window 0.** A window of zero yields no pairs. The lab uses window 2.

---

## 13. Mini Reference Card

```text
table:        E shape (V, D)
lookup:       vectors = E[ids]
cosine:       dot(u, v) / (||u|| ||v||)
neighbors:    highest cosine, excluding the query itself
skip-gram:    center predicts context inside a window
lab V, D:     15, 8
lab window:   2
success:      cat near dog; cat far from car
next-item:    top-3 stay inside the family
```

ASCII pipeline:

```text
sentence tokens
    -> ids
    -> skip-gram pairs (center, context)
    -> Embedding + Linear decoder
    -> cross-entropy
    -> trained rows
    -> cosine neighbors and heatmap
```

---

## 14. Exercises

1. Write the one-hot vector for `bus` using the lab vocabulary order.

2. Compute cosine similarity between `[1, 0, 0]` and `[1, 1, 0]` by hand.

3. Change `EMBED_DIM` from 8 to 2. Do family neighbors survive? Inspect the PCA plot.

4. Change `WINDOW` from 2 to 1. Describe neighbor-list changes.

5. Add the sentence template `the X a a Y` back into the generator, re-run, and report `cosine(cat, car)`.

6. Freeze the skip-gram table after training and fit a new next-item head on top of the frozen rows.

7. Implement CBOW: average the context embeddings and predict the center token.

8. Measure average within-family cosine and average cross-family cosine. Report the gap.

9. Remove L2 normalization from neighbor search and rank by raw dot product. Do the top neighbors change?

10. Add an `<unk>` token and replace one animal name with `<unk>` at evaluation time. What nearest neighbors appear?

11. Count skip-gram pairs for the sentence `cat dog wolf fox` with window 2.

12. Explain why a length-V one-hot table is a special case of an embedding whose rows are fixed and orthogonal.

---

## 15. Summary

Discrete tokens become neural inputs through an embedding table: each id selects a dense row. Cosine similarity compares those rows by direction. Skip-gram training pulls tokens together when they share nearby contexts. On the lab’s synthetic catalog, animals, vehicles, and foods form separate neighborhoods, and a next-item head predicts same-family successors.

Embeddings feed RNNs, LSTMs, attention layers, and Transformers. They answer identity. They do not, by themselves, answer which memory slot matches a query. Chapter 17 introduces soft attention as a differentiable lookup over a set of vectors.

## Bridge to Chapter 17

```mermaid
flowchart LR
  emb[Ch16 token vectors] --> keys[Keys and values in memory]
  keys --> attn[Ch17 soft attention]
  attn --> qkv[Single-head QKV retrieval]
```

Keep cosine similarity in mind. Attention scores are another way to compare a query vector with a set of key vectors, then mix the matching values.
