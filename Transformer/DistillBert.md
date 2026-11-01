# DistilBERT: Architecture, Training, and Why It Works

> **One-paragraph summary.** DistilBERT (Sanh, Debut, Chaumond & Wolf, 2019) is a 6-layer, 768-hidden, 12-head Transformer **encoder** that is architecturally a "half-depth BERT-base". It keeps BERT's width and attention heads, throws away the parts that existed only to serve Next-Sentence-Prediction (the token-type embeddings and the pooler), and is trained by **knowledge distillation** from a frozen `bert-base-uncased` teacher using a *triple loss*: a soft-target distillation loss, the ordinary masked-language-modeling loss, and a cosine-distance loss on hidden states. The result has **66M parameters instead of ~110M (40% smaller)**, runs **~1.6x faster (60% faster in the paper's phrasing)**, and retains **97% of BERT-base's GLUE score**.

Everything below is sourced from the original paper, the released model configuration, and the official Hugging Face implementation/training code (links in [§12](#12-references)).

---

## Table of Contents

1. [TL;DR card](#1-tldr-card)
2. [Context: what problem is being solved](#2-context-what-problem-is-being-solved)
3. [Architecture blueprint](#3-architecture-blueprint)
4. [Parameter accounting](#4-parameter-accounting)
5. [How the architecture is obtained: distillation training](#5-how-the-architecture-is-obtained-distillation-training)
6. [Why reduce depth instead of width?](#6-why-reduce-depth-instead-of-width)
7. [Results](#7-results)
8. [The Distil\* family and comparisons](#8-the-distil-family-and-comparisons)
9. [Using it in code](#9-using-it-in-code)
10. [Limitations and gotchas](#10-limitations-and-gotchas)
11. [Cheat sheet](#11-cheat-sheet)
12. [References](#12-references)
13. [BibTeX](#13-bibtex)

---

## 1. TL;DR card

| Property                       | Value                                                                                                                                                               |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Paper                          | *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter* (NeurIPS EMC² Workshop 2019) — [arXiv:1910.01108](https://arxiv.org/abs/1910.01108) |
| Authors                        | Victor Sanh, Lysandre Debut, Julien Chaumond, Thomas Wolf (Hugging Face)                                                                                            |
| Family                         | Encoder-only Transformer (BERT-style), bidirectional, **post-LN** residuals (not pre-LN)                                                                            |
| Layers                         | **6** (teacher `bert-base-uncased`: 12)                                                                                                                             |
| Hidden size / heads / head dim | **768 / 12 / 64** (identical to BERT-base)                                                                                                                          |
| FFN inner size                 | **3072**, activation **GELU**                                                                                                                                       |
| Vocabulary / tokenizer         | **30,522** WordPiece (same as BERT), max positions **512**                                                                                                          |
| Parameters                     | **~66.4M** encoder vs ~109M for BERT-base (**−39%**)                                                                                                                |
| GLUE macro-score               | **77.0** vs 79.5 for BERT-base (**97%** retained)                                                                                                                   |
| Inference                      | **668 s → 410 s** CPU full pass on STS-B, batch 1 (**1.63x / "60% faster"**)                                                                                        |
| Training cost                  | 8 × 16GB V100, **~90 hours**                                                                                                                                        |
| Teacher                        | `bert-base-uncased` (frozen)                                                                                                                                        |
| Removed vs BERT                | **token-type embeddings**, **pooler**, **NSP objective**, **6 of 12 layers**                                                                                        |
| Kept vs BERT                   | embedding width, hidden size, 12 heads, FFN size, vocab, positional embedding scheme, post-LN blocks                                                                |

---

## 2. Context: what problem is being solved

BERT-base has ~110M parameters and is expensive to serve. The DistilBERT paper frames three motivations:

1. **Environmental / compute cost.** Scaling pre-training compute keeps buying accuracy, but the energy and dollar cost grow with it (the paper cites Schwartz et al. 2019 and Strubell et al. 2019).
2. **On-device inference.** Running real-time NLP on phones and edge hardware needs models that fit in a small memory budget and produce low latency.
3. **Reusability.** Prior compression work mostly built *task-specific* small models. DistilBERT instead produces a **general-purpose** small pre-trained encoder that can be fine-tuned on any downstream task, exactly like BERT.

The key idea that distinguishes it from earlier BERT-compression attempts: distill **during pre-training**, not only during task-specific fine-tuning, and let the student learn from the teacher's *full output distribution* rather than from gold labels alone.

Where it sits in the lineage:

```
Transformer (Vaswani 2017)
   └── BERT (Devlin 2018)  ── encoder, 12 layers, 110M, MLM + NSP
         ├── RoBERTa (Liu 2019)  ── better BERT recipe: dynamic masking, no NSP, big batches
         │      └── DistilRoBERTa (82M)
         ├── DistilBERT (Sanh 2019)  ← THIS DOCUMENT: 6 layers, 66M
         │      ├── DistilGPT2 (82M, decoder cousin)
         │      └── DistilmBERT (134M, 104 languages)
         ├── ALBERT (Lan 2019)     ── cross-layer parameter sharing
         ├── TinyBERT (Jiao 2019)  ── layer-wise Transformer distillation, 4 layers
         └── MobileBERT (Sun 2020) ── thin/bottleneck BERT_LARGE
```

DistilBERT deliberately borrows RoBERTa's *training recipe* (dynamic masking, no NSP, very large effective batches via gradient accumulation) while keeping BERT's *architecture family*.

---

## 3. Architecture blueprint

### 3.1 What changes relative to BERT-base

The paper is explicit about the surgical edits ("Student architecture"):

| Component | BERT-base | DistilBERT | Why |
|---|---|---|---|
| Encoder blocks | 12 | **6** | Halves depth, the dominant compute term |
| Token-type embeddings | yes (2 × 768) | **removed** | Only useful for NSP, and NSP is dropped |
| Pooler (dense + tanh on `[CLS]`) | yes | **removed** | Its output is only consumed by the NSP head |
| NSP objective | yes | **not used** | RoBERTa showed it is unnecessary |
| Hidden size | 768 | 768 (unchanged) | Keeps teacher/student hidden dims compatible so weights can be copied |
| Attention heads | 12 | 12 (unchanged) | Same reason |
| Vocabulary | 30,522 | 30,522 (unchanged) | Teacher and student must share a softmax space for the distillation loss |

That the *width* is untouched is not incidental: it is what makes the teacher-to-student weight copy in [§5.2](#52-student-initialization-copy-one-layer-out-of-two) possible at all.

Architecturally DistilBERT *is* BERT-base with the depth halved, so the clearest way to state the architecture is to trace the whole forward pass. The diagram below runs from raw text down to the point where a task-specific head is attached:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
    TEXT["Input text<br/>the cat sat on the mat"]
    TOK["WordPiece tokenizer<br/>vocab 30,522 · max 512 tokens"]
    IDS["input_ids · attention_mask"]

    subgraph EMB["Embedding layer · 23.8M params"]
        direction TB
        T1["Token embedding<br/>30,522 × 768"]
        T2["Position embedding<br/>512 × 768, learned"]
        ADD["Add"]
        LN0["LayerNorm · eps 1e-12"]
        DP0["Dropout · p = 0.1"]
        T1 --> ADD
        T2 --> ADD
        ADD --> LN0 --> DP0
    end

    H0["H0 · n × 768"]

    subgraph ENC["Encoder · 6 blocks · 42.5M params"]
        direction LR
        B1["Block 1"] --> B2["Block 2"] --> B3["Block 3"] --> B4["Block 4"] --> B5["Block 5"] --> B6["Block 6"]
    end

    H6["H6 · n × 768<br/>no pooler"]

    C1["Classification<br/>CLS → Linear → ReLU<br/>→ Dropout 0.2 → Linear C"]
    C2["Question answering<br/>Dropout 0.1 → Linear 2"]
    C3["Token classification<br/>Dropout 0.1 → Linear K"]
    C4["Masked LM<br/>Linear → GELU → LayerNorm<br/>→ Linear 30,522"]

    TEXT --> TOK --> IDS --> EMB
    EMB --> H0
    H0 --> ENC
    ENC --> H6
    H6 --> C1
    H6 --> C2
    H6 --> C3
    H6 --> C4
```

Reading it: everything from the embedding layer to `H6` is the pre-trained model, and its parameter counts are the ones in [§4](#4-parameter-accounting). The four heads at the bottom are alternatives, not a stack — at fine-tuning you attach exactly **one** of them and discard the rest. Note what is absent: there is no token-type embedding feeding the `Add`, and no pooler between `H6` and the heads.

### 3.2 The exact released configuration

Verbatim from the `distilbert-base-uncased` `config.json`:

```json
{
  "activation": "gelu",
  "attention_dropout": 0.1,
  "dim": 768,
  "dropout": 0.1,
  "hidden_dim": 3072,
  "initializer_range": 0.02,
  "max_position_embeddings": 512,
  "model_type": "distilbert",
  "n_heads": 12,
  "n_layers": 6,
  "pad_token_id": 0,
  "qa_dropout": 0.1,
  "seq_classif_dropout": 0.2,
  "sinusoidal_pos_embds": false,
  "tie_weights_": true,
  "vocab_size": 30522
}
```

Notes on the less obvious fields:

* `"dim"` is DistilBERT's name for BERT's `hidden_size`.
* `sinusoidal_pos_embds: false` → **learned** absolute position embeddings, not sinusoidal.
* `seq_classif_dropout: 0.2` and `qa_dropout: 0.1` are **head-specific** dropouts, distinct from the encoder's `dropout: 0.1`.
* LayerNorm uses `eps = 1e-12` in the implementation (not the PyTorch default `1e-5`), matching BERT.

### 3.3 Data flow

Concretely, for a batch of sequences: the tokenizer turns text into `input_ids`, plus an `attention_mask` that marks padding; the embedding layer maps every id to a 768-d vector and adds a learned position vector; the six blocks contextualize those vectors, each block attending over the whole sequence; and `H6` comes out with one 768-d vector per token. Nothing is pooled afterwards — a task head reads either the `[CLS]` slot for sentence-level tasks or every position for tagging, QA, and masked LM. Apart from the batch and sequence axes, every tensor in the model has shape `n × 768`.

The same path as a text schematic, kept for renderers that cannot draw Mermaid (PDF export, for instance):

<details>
<summary>Text-only schematic</summary>

```
              "the cat sat on the mat"
                        │
        WordPiece tokenizer (shared with bert-base-uncased, 30,522)
                        │
        input_ids  (1 × n)     attention_mask (1 × n)
                        │
        ┌───────────────▼─────────────────────────────┐
        │ Embeddings                                  │
        │   token_emb[input_ids]  +  pos_emb[0..n-1]  │  both 768-d
        │   LayerNorm(eps=1e-12) → Dropout(0.1)        │  NO token-type emb
        └───────────────┬─────────────────────────────┘
                        │  H0 : n × 768
        ┌───────────────▼─────────────────────────────┐
        │ TransformerBlock #1 … #6   (6 blocks total)  │
        │   ┌───────────────────────────────────────┐ │
        │   │ MultiHeadSelfAttention (12 heads)      │ │
        │   │ X ← LayerNorm(X + attn(X))              │ │  <- post-LN
        │   │ X ← LayerNorm(X + FFN(X))               │ │  <- post-LN
        │   │ FFN: 768 → 3072 → GELU → 768            │ │
        │   └───────────────────────────────────────┘ │
        └───────────────┬─────────────────────────────┘
                        │  H6 : n × 768   (no pooler on top)
        ┌───────────────▼─────────────────────────────┐
        │ Task head (added only at fine-tuning)        │
        │  classification: H6[:,0] → Linear(768) →     │
        │                  ReLU → Dropout(.2) →        │
        │                  Linear(768, C)              │
        │  QA:             Dropout(.1) → Linear(768,2) │
        │  token cls:      Dropout(.1) → Linear(768,K) │
        │  MLM:            Linear(768,768) → GELU →    │
        │                  LayerNorm → Linear(768,V)   │
        └─────────────────────────────────────────────┘
```

</details>

### 3.4 The embedding layer

For a token sequence of length $n$:

$$
H_0 = \mathrm{Dropout}\Big(\mathrm{LN}\big(E_{\text{tok}}[\text{ids}] + E_{\text{pos}}[0{:}n]\big)\Big) \in \mathbb{R}^{n\times 768}
$$

* $E_{\text{tok}} \in \mathbb{R}^{30522\times 768}$, tied to vocabulary index; `pad_token_id = 0` is zero-initialized and excluded from gradients via `padding_idx`.
* $E_{\text{pos}} \in \mathbb{R}^{512\times 768}$ is **learned**. Positions are simply `0..n-1`, which is why DistilBERT has no `position_ids` argument in its forward signature.
* There is **no** `E_{type}` term, so the model's forward pass does not accept `token_type_ids` at all.

### 3.5 Inside one encoder block

One block, drawn out. Both sublayers are wrapped in a residual add followed by LayerNorm, so the only edges that bypass computation are the two residual paths:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
    X["X · n × 768"]

    subgraph MHSA["Multi-head self-attention · 12 heads · d_k = 64"]
        direction TB
        Q["Q = X W_Q<br/>768 → 768"]
        K["K = X W_K"]
        V["V = X W_V"]
        SC["scores = Q Kᵀ / √d_k<br/>softmax → A"]
        DR["Dropout · p = 0.1"]
        AV["A · V per head<br/>concat 12 heads → 768"]
        WO["W_O · 768 → 768"]
        Q --> SC
        K --> SC
        SC --> DR
        DR --> AV
        V --> AV
        AV --> WO
    end

    P1["⊕"]
    LN1["LayerNorm"]
    subgraph FFN["Feed-forward · 4.7M params"]
        direction TB
        L1["Linear · 768 → 3072"]
        G["GELU"]
        L2["Linear · 3072 → 768"]
        D2["Dropout · p = 0.1"]
        L1 --> G --> L2 --> D2
    end
    P2["⊕"]
    LN2["LayerNorm"]
    Y["Y · n × 768"]

    X --> MHSA
    MHSA --> P1
    X --> P1
    P1 --> LN1
    LN1 --> FFN
    LN1 --> P2
    FFN --> P2
    P2 --> LN2
    LN2 --> Y
```

The equations below are that same wiring written out.

With $X\in\mathbb{R}^{n\times 768}$ and 12 heads of dimension $d_k = 768/12 = 64$, head $i$ computes

$$
\mathrm{head}_i = \mathrm{softmax}\!\left(\frac{(XW_i^Q)(XW_i^K)^\top}{\sqrt{d_k}} + M\right)(XW_i^V),
\qquad
\mathrm{MHSA}(X) = \big[\mathrm{head}_1;\dots;\mathrm{head}_{12}\big]\,W^O
$$

where $M_{jk} = 0$ for attended positions and $-\infty$ for padding (the implementation fills `torch.finfo(dtype).min`). The block then applies **post-LN residuals** exactly as in BERT:

$$
U = \mathrm{LN}\big(X + \mathrm{MHSA}(X)\big), \qquad
Y = \mathrm{LN}\big(U + \mathrm{FFN}(U)\big)
$$

$$
\mathrm{FFN}(u) = W_2\,\mathrm{GELU}(W_1u + b_1) + b_2,
\qquad W_1\in\mathbb{R}^{768\times 3072},\; W_2\in\mathbb{R}^{3072\times 768}
$$

Then $H_{6} = \mathrm{Block}_6(\dots \mathrm{Block}_1(H_0))$. Two implementation details worth knowing when reading the HF source:

* Q/K/V/O are **four separate** `nn.Linear(768, 768)` layers (not a fused QKV projection), each with bias.
* The $1/\sqrt{d_k}$ scaling is applied to $Q$ *before* the matmul ($q = q/\sqrt{64}$), which is numerically equivalent to scaling the logits.
* Dropout is applied to (a) embedding output, (b) attention weights (`attention_dropout`), (c) FFN output.

### 3.6 Task heads

DistilBERT's pooler removal is compensated at the head level. For **sequence classification** the model takes the raw `[CLS]` hidden state and pushes it through a *learned* two-layer MLP:

```python
hidden_state  = distilbert(...)[0]        # (bs, n, 768)
pooled_output = hidden_state[:, 0]        # (bs, 768)  raw [CLS]
pooled_output = self.pre_classifier(pooled_output)   # Linear(768, 768)
pooled_output = nn.ReLU()(pooled_output)
pooled_output = self.dropout(pooled_output)          # p = 0.2
logits        = self.classifier(pooled_output)       # Linear(768, num_labels)
```

So DistilBERT replaces BERT's `dense + tanh` pooler with `Linear + ReLU + Dropout`, applied inside each task head rather than in the backbone. This is why `DistilBertForSequenceClassification` contains a `pre_classifier` that `BertForSequenceClassification` does not.

The MLM head (used during distillation, `DistilBertForMaskedLM`) is a 768→768 transform, GELU, LayerNorm, then a 768→30,522 projection.

---

## 4. Parameter accounting

Counting with `d = 768`, `f = 3072`, `V = 30,522`, `L = 512`. Per block, each $\mathbb{R}^{768\times768}$ linear layer costs $768^2 + 768 = 590{,}592$:

| Component | Count |
|---|---|
| 1 attention block: 4 × 590,592 | 2,362,368 |
| 1 FFN: $(768\cdot3072 + 3072) + (3072\cdot768 + 768)$ | 4,722,432 |
| 1 pair of LayerNorms: 2 × (768 + 768) | 3,072 |
| **Per encoder block** | **7,087,872** |
| 6 blocks | 42,527,232 |
| Word embeddings: 30,522 × 768 | 23,440,896 |
| Position embeddings: 512 × 768 | 393,216 |
| Embedding LayerNorm | 1,536 |
| **Total (encoder)** | **66,362,880 ≈ 66.4M** |

For comparison, `bert-base-uncased` adds 6 more blocks (+42.5M), a token-type embedding table (+1,536), and a pooler (+590,592), landing at **≈109M**. Hence:

$$
\frac{66.36\text{M}}{108.89\text{M}} = 60.9\% \quad\Longrightarrow\quad 39.1\% \text{ fewer parameters}
$$

which is the paper's "40% smaller".

**A useful observation for analysis:** because only depth changed, the embedding matrix is a much larger share of the student than of the teacher — **35.9%** of DistilBERT's parameters versus **21.9%** of BERT-base's. Consequently the parameter reduction (39%) understates the *compute* reduction: per-token FLOPs in the encoder drop by nearly 2x, since block work scales with the number of layers. Embedding lookups are cheap, so halving depth is a better FLOPs-for-parameters trade than halving width would be.

---

## 5. How the architecture is obtained: distillation training

Architecture alone does not explain why a 6-layer model reaches 97% of BERT. The training procedure carries most of the weight.

### 5.1 Teacher and data

* **Teacher:** `bert-base-uncased` (12 layers, 110M), kept **frozen** and run in `eval()` mode to produce soft targets on the fly.
* **Data:** exactly BERT's corpus — English Wikipedia + Toronto Book Corpus. No labels are needed; the "supervision" is the teacher's own distribution.
* **Recipe:** RoBERTa-style best practices — **dynamic masking** (masks generated on the fly for every batch, instead of BERT's fixed pre-computed masks), **no NSP**, batches up to **4,096** sequences via gradient accumulation, `mlm_mask_prop = 0.15`, and 80/10/10 mask/replace/keep.
* **Compute:** 8 × 16GB V100 for ~90 hours. (The paper notes RoBERTa needed 1 day on 1024 × 32GB V100, as a scale contrast.)

### 5.2 Student initialization: copy one layer out of two

From the paper: *"Taking advantage of the common dimensionality between teacher and student networks, we initialize the student from the teacher by taking one layer out of two."*

Because hidden size, head count, FFN size and vocabulary are all unchanged, every weight tensor in a student block has an identically shaped counterpart in some teacher block. Every other teacher block is therefore copied straight across into the 6 student slots; the shared embedding matrix is copied directly and the position embeddings are truncated to the same 512 rows. The released scripts that do this are `scripts/extract.py` and `scripts/extract_distilbert.py`.

This initialization is *not* cosmetic. In the ablation, replacing it with random initialization costs **−3.69 GLUE macro-score**, the single largest degradation measured — more than removing either distillation loss term.

### 5.3 The triple loss

The student is optimized with three terms:

$$
\mathcal{L} = \alpha_{ce}\,\mathcal{L}_{ce} \;+\; \alpha_{mlm}\,\mathcal{L}_{mlm} \;+\; \alpha_{cos}\,\mathcal{L}_{cos}
$$

**(a) Distillation loss $\mathcal{L}_{ce}$ — match the teacher's output distribution.**

With a shared softmax temperature $T$:

$$
p_i^{T} = \frac{\exp(z_i^{T}/T)}{\sum_j \exp(z_j^{T}/T)},
\qquad
p_i^{S} = \frac{\exp(z_i^{S}/T)}{\sum_j \exp(z_j^{S}/T)}
$$

$$
\mathcal{L}_{ce} = \mathrm{KL}\!\left(p^{T}\,\big\|\,p^{S}\right)
= \sum_{i=1}^{V} p_i^{T}\log\frac{p_i^{T}}{p_i^{S}}
$$

The paper writes it as $L_{ce} = \sum_i t_i \log(s_i)$ (cross-entropy against the teacher's probabilities, which is KL up to the constant entropy of the teacher). The implementation is exactly the KL form, with the standard $T^2$ factor that restores gradient magnitudes when temperatures are used:

```python
loss_ce = KLDivLoss(reduction="batchmean")(
              log_softmax(s_logits / T, dim=-1),      # student, log-prob
              softmax(t_logits / T, dim=-1)) * T**2   # teacher, prob
```

Why soft targets help: BERT's near-zero probabilities are not uninformative. The paper's example is a masked token in *"I think this is the beginning of a beautiful \[MASK\]"*, where the teacher puts mass on both *day* and *life* plus a long tail (*future, story, world*). That ranked tail encodes the teacher's similarity structure over the vocabulary, and it is a much richer signal per example than a one-hot label. At inference $T$ reverts to 1.

**(b) Masked language modeling loss $\mathcal{L}_{mlm}$ — keep the real task.**

The ordinary BERT MLM cross-entropy, computed on the student's own MLM head against the true masked tokens. In the official code, the tokens chosen for masking are drawn *without replacement* with probability proportional to $(\text{frequency})^{-0.7}$, which deliberately over-samples rare tokens (XLM's smoothing trick). Optionally (`--restrict_ce_to_mask`) the distillation loss is restricted to those positions; the reference recipe does **not** set that flag, so $\mathcal{L}_{ce}$ is applied at every non-padding position.

**(c) Cosine embedding loss $\mathcal{L}_{cos}$ — align internal geometry.**

Applied between the student's and teacher's **last hidden states**, over all non-padding positions:

$$
\mathcal{L}_{cos} = \frac{1}{N}\sum_{j=1}^{N}\Big(1 - \cos\big(h_j^{S},\, h_j^{T}\big)\Big)
$$

(implemented as `CosineEmbeddingLoss` with target $=1$). This is a directional, norm-agnostic penalty: it does not force the student's activations to have the teacher's magnitude, only its orientation. It is cheap, requires no extra parameters or projections (thanks again to matching hidden dims), and empirically matters more than the MLM term.

### 5.4 The hyperparameters actually used

From the official `train.py`/`README.md` recipe for `distilbert-base-uncased`:

```bash
python train.py \
    --student_type distilbert \
    --student_config training_configs/distilbert-base-uncased.json \
    --teacher_type bert \
    --teacher_name bert-base-uncased \
    --alpha_ce 5.0 --alpha_mlm 2.0 --alpha_cos 1.0 \
    --mlm \
    --dump_path serialization_dir/my_first_training \
    --data_file data/binarized_text.bert-base-uncased.pickle \
    --token_counts data/token_counts.bert-base-uncased.pickle
```

| Hyperparameter | Value |
|---|---|
| Temperature $T$ | **2.0** (code default; the reference recipe does not override it) |
| $\alpha_{ce}$ / $\alpha_{mlm}$ / $\alpha_{cos}$ | **5.0 / 2.0 / 1.0** |
| Masking | 15% of tokens, 80% `[MASK]` / 10% random / 10% unchanged |
| Optimizer | AdamW, $\beta=(0.9, 0.98)$, LR $5\times10^{-4}$, `max_grad_norm = 5.0`, `weight_decay = 0` |
| Schedule | linear warmup (5% of steps) + linear decay |
| Batch | up to 4,096 sequences, reached via gradient accumulation |
| Epochs | 3 passes over the corpus |

Note that the *defaults* in `train.py` are generic ($\alpha_{ce}=0.5$, $\alpha_{mlm}=0$, $\alpha_{cos}=0$) because that file also supports DistilGPT2-style CLM distillation; the DistilBERT numbers are the ones above.

### 5.5 Ablation: which pieces matter

Relative GLUE macro-score, all deltas measured against "triple loss + teacher initialization" (paper Table 4; $\emptyset$ marks the dropped term):

| Variant | Δ GLUE |
|---|---|
| Remove $\mathcal{L}_{ce}$ (keep $\mathcal{L}_{cos} + \mathcal{L}_{mlm}$) | **−2.96** |
| Remove $\mathcal{L}_{cos}$ (keep $\mathcal{L}_{ce} + \mathcal{L}_{mlm}$) | **−1.46** |
| Remove $\mathcal{L}_{mlm}$ (keep $\mathcal{L}_{ce} + \mathcal{L}_{cos}$) | **−0.31** |
| Triple loss, but random init instead of teacher init | **−3.69** |

Reading: the **two distillation terms do the heavy lifting**, plain MLM contributes little once distillation is present, and **initialization is the single most important ingredient**. A 6-layer model trained with the normal BERT objective alone would land far lower — that is essentially the finding Turc et al. (2019) reported for naively small students, and it is why "just cut BERT in half" does not reproduce DistilBERT.

---

## 6. Why reduce depth instead of width?

The paper's stated reasoning:

> "Most of the operations used in the Transformer architecture (linear layer and layer normalisation) are highly optimized in modern linear algebra frameworks and our investigations showed that variations on the last dimension of the tensor (hidden size dimension) have a smaller impact on computation efficiency (for a fixed parameters budget) than variations on other factors like the number of layers. Thus we focus on reducing the number of layers."

Two practical corollaries:

1. **Hardware reality.** A $768\times768$ matmul is large enough to saturate GPU tensor cores. Shrinking to $384\times384$ tends to under-utilize the hardware (lower arithmetic intensity, more launch overhead), so a *narrow* model can be no faster in wall-clock terms even with the same parameter count. Halving depth removes whole sequential matmul chains, which does translate into real speedup.
2. **Initialization compatibility.** Keeping width fixed is what allows the one-layer-out-of-two copy. A width-reduced student could not inherit teacher weights without introducing projection matrices.

The trade-off DistilBERT accepts: 6 layers means **half the representational depth**, so gains from fine-tuning tend to be larger on tasks that need shallow pattern extraction (sentiment) and smaller on tasks that benefit from deeper compositional reasoning. The GLUE table in §7.1 shows the biggest relative drops on RTE (59.9 vs 69.3, entailment) and CoLA (51.3 vs 56.3, syntactic acceptability), while SST-2 (91.3 vs 92.7) holds up almost perfectly.

---

## 7. Results

### 7.1 GLUE dev sets (paper Table 1, median of 5 seeds)

| Model | Score | CoLA | MNLI | MRPC | QNLI | QQP | RTE | SST-2 | STS-B | WNLI |
|---|---|---|---|---|---|---|---|---|---|---|
| ELMo | 68.7 | 44.1 | 68.6 | 76.6 | 71.1 | 86.2 | 53.4 | 91.5 | 70.4 | 56.3 |
| BERT-base | **79.5** | 56.3 | 86.7 | 88.6 | 91.8 | 89.6 | 69.3 | 92.7 | 89.0 | 53.5 |
| **DistilBERT** | **77.0** | 51.3 | 82.2 | 87.5 | 89.2 | 88.5 | 59.9 | 91.3 | 86.9 | 56.3 |

$77.0/79.5 = 96.9\%$ → the "97% of BERT" claim.

> **Numbering caveat:** exact figures differ slightly between sources. The Hugging Face `README.md` table reports 82.1/84.7 for DistilBERT/BERT MNLI, and the distil\* repo notes a **January 20, 2020 bug fix** in their evaluation scripts that had *over-estimated* reported metrics, with all numbers subsequently updated. If you need one canonical set, cite the paper's Table 1 and say so explicitly.

### 7.2 Downstream tasks (paper Table 2)

| Model | IMDb (acc.) | SQuAD 1.1 (EM / F1) |
|---|---|---|
| BERT-base | 93.46 | 81.2 / 88.5 |
| DistilBERT | 92.82 | 77.7 / 85.8 |
| DistilBERT + task-specific distillation **(D)** | — | 79.1 / 86.9 |

"(D)" is a *second* distillation pass during fine-tuning, using a BERT model already fine-tuned on SQuAD as teacher. It recovers roughly a third of the remaining F1 gap (85.8 → 86.9, against BERT's 88.5) without adding parameters, which shows the recipe stacks: you can distill again at adaptation time.

### 7.3 Size and latency (paper Table 3)

Full forward pass over the STS-B dev set, CPU (Intel Xeon E5-2690 v3 @2.9GHz), batch size 1:

| Model | Parameters | Inference time |
|---|---|---|
| ELMo | 180M | 895 s |
| BERT-base | 110M | 668 s |
| **DistilBERT** | **66M** | **410 s** |

$668/410 = 1.63\times$ speedup, reported as "60% faster". On an iPhone 7 Plus, excluding tokenization, the QA model was **71% faster** than the BERT-base equivalent and weighed **207 MB** (further reducible with quantization).

---

## 8. The Distil\* family and comparisons

Same recipe, different students (from the official Distil\* repo):

| Model | Teacher | Params (student vs teacher) | Quality claim |
|---|---|---|---|
| `distilbert-base-uncased` | `bert-base-uncased` | 66M vs 110M | 97% of BERT on GLUE |
| `distilbert-base-cased` | `bert-base-cased` | 65M vs 110M | 75.9 vs 78.2 GLUE |
| `distilroberta-base` | `roberta-base` | 82M vs 125M | 95% of RoBERTa on GLUE, ~2x faster, 35% smaller |
| `distilgpt2` | `gpt2` | 82M vs 124M | ~2x faster |
| `distilbert-base-multilingual-cased` | `bert-base-multilingual-cased` | 134M vs 177M | 92% of mBERT on XNLI, 104 languages |
| `distilbert-base-german-cased` | German DBMDZ BERT | — | 99% of teacher on German NER |

Other compression families, for contrast:

* **ALBERT** (Lan et al., 2019) attacks *parameter count* via **cross-layer weight sharing** and factorized embeddings — a much smaller checkpoint, but still 12 sequential blocks, so the depth-driven latency stays.
* **TinyBERT** (Jiao et al., 2019) does layer-wise Transformer distillation (attention matrices, hidden states, embeddings, and predictions) across both pre-training and task-specific stages; its 4-layer model reaches >96.8% of BERT-base on GLUE while being 7.5x smaller and 9.4x faster.
* **MobileBERT** (Sun et al., 2020) keeps 24 layers but makes them *thin* with bottleneck/inverted-bottleneck blocks, reaching GLUE 77.7 — 0.6 below BERT-base — while being 4.3x smaller and 5.5x faster.

DistilBERT's niche: the simplest possible edit (drop every other block), the cheapest to reproduce, and a strong accuracy/efficiency point that made it the default "small BERT" for years.

---

## 9. Using it in code

Loading and fine-tuning is nearly identical to BERT, with one API difference:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2
)

batch = tok(["DistilBERT is a distilled BERT."], padding=True,
            truncation=True, return_tensors="pt")
# batch has ONLY input_ids and attention_mask -- no token_type_ids
out = model(**batch)
```

Differences that bite when porting BERT code:

| BERT code | DistilBERT equivalent |
|---|---|
| `outputs.last_hidden_state` / `outputs[0]` | same |
| `outputs.pooler_output` | **does not exist** — use `last_hidden_state[:, 0]` |
| `tokenizer(..., return_token_type_ids=True)` | silently omitted; the model never consumes them |
| `BertModel(...)` | `DistilBertModel(...)` |

Bare-encoder feature extraction:

```python
from transformers import DistilBertTokenizer, DistilBertModel
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
model     = DistilBertModel.from_pretrained("distilbert-base-uncased")
inputs    = tokenizer("Replace me by any text you'd like.", return_tensors="pt")
last_hidden = model(**inputs).last_hidden_state     # (1, n, 768)
```

Pretrained checkpoints worth knowing: `distilbert-base-uncased`, `-cased`, `-multilingual-cased`, `-german-cased`, `-uncased-distilled-squad` (SQuAD 1.1 F1 86.9), `-cased-distilled-squad`, `-uncased-finetuned-sst-2-english`.

---

## 10. Limitations and gotchas

1. **No pooler.** Any pipeline that expects a `[CLS]`-pooled vector must take `last_hidden_state[:, 0]` and add its own projection.
2. **No token-type embeddings → no segment identity.** With no NSP training and no type vectors, the model distinguishes sentence pairs only through the `[SEP]` token and position. Pair tasks (MNLI, QQP) still work, but this is a genuine informational loss versus BERT and probably explains part of the MNLI gap (82.2 vs 86.7).
3. **512-token limit.** Inherited from BERT's learned position table.
4. **Encoder-only.** It cannot generate text; that is what `distilgpt2` is for. It is intended for sentence-level, token-level, QA, and masked-LM style tasks.
5. **Half the depth.** Tasks that benefit from deep compositional structure (CoLA-style syntax judgments, RTE-style entailment) lose the most. Check per-task numbers rather than relying on the aggregate 97%.
6. **Inherited bias.** The model card documents that the teacher's social biases pass through to the student (e.g. occupation predictions conditioned on gender/ethnicity in fill-mask probes). Distillation does not sanitize a teacher.
7. **The default base is English-only.** Use `distilbert-base-multilingual-cased` for non-English work.
8. **Reported numbers vary by source.** See the caveat in §7.1 regarding the Jan-2020 evaluation fix.

---

## 11. Cheat sheet

| Question | Short answer |
|---|---|
| Is DistilBERT a new architecture? | No — it is BERT-base with 6 of 12 blocks, minus token-type embeddings and pooler. |
| What is the actual "architecture" contribution? | Depth halving with width preserved, which enables teacher weight initialization; head-level substitution of a learned `pre_classifier` for the removed pooler. |
| How is it trained? | Knowledge distillation from frozen `bert-base-uncased`: $\mathcal{L} = 5\mathcal{L}_{ce} + 2\mathcal{L}_{mlm} + 1\mathcal{L}_{cos}$, with $T=2$ and the $T^2$ logit scaling. |
| Does it need labels? | No — supervision is the teacher's soft distribution over BERT's corpus. |
| Which loss matters most? | Distillation ($\mathcal{L}_{ce}$, −2.96 if removed) and initialization (−3.69 if random). MLM alone barely matters (−0.31). |
| How much smaller / faster? | 66M vs 110M (−40%), 410 s vs 668 s (−39% time, 1.63x). |
| How much accuracy lost? | GLUE 77.0 vs 79.5 (97% retained). |
| Why 6 layers and not narrower? | Depth is the efficiency lever; width reduction is worse for GPU utilization and blocks weight copying. |

---

## 12. References

**Primary source**

1. Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* NeurIPS EMC² Workshop. [arXiv:1910.01108](https://arxiv.org/abs/1910.01108) · [full text (ar5iv)](https://ar5iv.labs.arxiv.org/html/1910.01108)

**Model configuration and implementation**

2. Hugging Face Transformers — DistilBERT model documentation: <https://huggingface.co/docs/transformers/model_doc/distilbert>
3. `distilbert-base-uncased` configuration file (all values in §3.2): <https://huggingface.co/distilbert/distilbert-base-uncased/blob/main/config.json>
4. `distilbert-base-uncased` model card / README (training data, hyperparameters, GLUE test results, bias examples): <https://huggingface.co/distilbert/distilbert-base-uncased>
5. Reference implementation of the encoder blocks, embeddings, and task heads, `modeling_distilbert.py`: <https://github.com/huggingface/transformers/blob/v4.30.0/src/transformers/models/distilbert/modeling_distilbert.py>
6. Official distillation loss implementation, `distiller.py` (KL with temperature and $T^2$, cosine loss, MLM loss): <https://github.com/huggingface/transformers/blob/v4.30.0/examples/research_projects/distillation/distiller.py>
7. Official training entry point and hyperparameter defaults, `train.py`: <https://github.com/huggingface/transformers/blob/v4.30.0/examples/research_projects/distillation/train.py>
8. Distil\* repository README (the $\alpha_{ce}=5.0$, $\alpha_{mlm}=2.0$, $\alpha_{cos}=1.0$ recipe, DistilRoBERTa / DistilGPT2 / DistilmBERT figures, Jan-2020 evaluation bug fix): <https://github.com/huggingface/transformers/tree/v4.30.0/examples/research_projects/distillation>

**Background and related methods**

9. Vaswani, A. et al. (2017). *Attention Is All You Need.* [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
10. Devlin, J. et al. (2018). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
11. Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network.* [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) — the soft-target/temperature idea DistilBERT builds on.
12. Liu, Y. et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* [arXiv:1907.11692](https://arxiv.org/abs/1907.11692) — source of the dynamic-masking, no-NSP, large-batch recipe.
13. Lan, Z. et al. (2019). *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations.* [arXiv:1909.11942](https://arxiv.org/abs/1909.11942)
14. Jiao, X. et al. (2019). *TinyBERT: Distilling BERT for Natural Language Understanding.* [arXiv:1909.10351](https://arxiv.org/abs/1909.10351)
15. Sun, Z. et al. (2020). *MobileBERT: a Compact Task-Agnostic BERT for Resource-Limited Devices.* [arXiv:2004.02984](https://arxiv.org/abs/2004.02984)
16. Turc, I. et al. (2019). *Well-Read Students Learn Better: On the Importance of Pre-training Compact Models.* [arXiv:1908.08962](https://arxiv.org/abs/1908.08962) — the "small student, normal objective" baseline that motivates DistilBERT's approach.
17. Wang, A. et al. (2018). *GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding.* [arXiv:1804.07461](https://arxiv.org/abs/1804.07461)
18. Rajpurkar, P. et al. (2016). *SQuAD: 100,000+ Questions for Machine Comprehension of Text.* [arXiv:1606.05250](https://arxiv.org/abs/1606.05250)

---

## 13. BibTeX

```bibtex
@inproceedings{sanh2019distilbert,
  title     = {DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter},
  author    = {Sanh, Victor and Debut, Lysandre and Chaumond, Julien and Wolf, Thomas},
  booktitle = {NeurIPS EMC^2 Workshop},
  year      = {2019},
  eprint    = {1910.01108},
  archivePrefix = {arXiv}
}

@inproceedings{hinton2015distilling,
  title     = {Distilling the Knowledge in a Neural Network},
  author    = {Hinton, Geoffrey and Vinyals, Oriol and Dean, Jeff},
  booktitle = {NIPS Deep Learning and Representation Learning Workshop},
  year      = {2015},
  eprint    = {1503.02531},
  archivePrefix = {arXiv}
}
```
