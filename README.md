# SMS Spam Detection: Character-Level BiLSTM vs. Fine-Tuned DistilBERT

## Introduction

Text-message scams are a growing problem: the U.S. FTC reported that consumers lost \$470 million to them in 2024, more than five times the 2020 figure. SMS messages are short and full of abbreviations, slang, and misspellings, so filters that look for specific keywords miss a lot.

In this project we build and compare two deep learning models for **binary SMS spam classification**. Each model takes the text of a message and outputs P(spam):

1. **A character-level bidirectional LSTM (BiLSTM)** trained from scratch (207,233 parameters)
2. **A fine-tuned DistilBERT Transformer** (`distilbert-base-uncased` with a classification head, about 67M parameters) that uses transfer learning from a pretrained language model

Both models are trained and evaluated on identical splits of the Super SMS Dataset (about 67,000 messages). We compare them using spam-class precision, recall, and F1. The question is whether a pretrained Transformer beats a small recurrent model trained from scratch.

---

## Model

### Architecture

#### Bidirectional LSTM (baseline)

<img src="Diagram/LSTM%20Architecture.png" alt="BiLSTM architecture" width="450">

The input is characters rather than words. This keeps signals such as digits, phone numbers, `$`/`%`, links, and deliberate misspellings (e.g. "mqssed calk"). 87% of the distinct URLs in the test split never appear in training, but only 3 of the 13,397 test messages contain a character that is not in the training vocabulary.

Forward pass:

1. **Character embedding:** each character index is mapped to a learned 64-dimensional vector. The vocabulary has 130 entries: 128 characters seen in training, plus `<pad>` and `<unk>`.
2. **BiLSTM layer:** one layer with 128 hidden units per direction. The forward LSTM reads characters 1…T and the backward LSTM reads T…1, each with its own weights. Sequences are packed by length, so padding is skipped and no message is truncated.
3. **Message vector:** the final forward state and the final backward state are concatenated: z = [h→_T ; h←_1] ∈ ℝ²⁵⁶.
4. **Classifier:** dropout (p = 0.3), then a linear layer from 256 to 1, then a sigmoid gives ŷ = P(spam). A message is predicted spam if ŷ ≥ 0.5.

#### DistilBERT

<img src="Diagram/DistilBERT%20Architecture-2.png" alt="DistilBERT architecture" width="550">

Forward pass:

1. **Tokenization:** the message is split into subword tokens with the `distilbert-base-uncased` WordPiece vocabulary (30,522 tokens) and wrapped as `[CLS] t₁ … tₙ [SEP]`. Unseen URLs, phone numbers, and misspellings are broken into subword pieces instead of becoming `<unk>`. An attention mask hides padding. Messages are truncated to 128 tokens, which affects 0.2% of training messages.
2. **Embeddings:** xᵢ = E_token[tᵢ] + E_pos[i] ∈ ℝ⁷⁶⁸, followed by layer normalization.
3. **Transformer encoder:** 6 layers. Each layer applies 12-head self-attention (head dimension 64, softmax(QKᵀ/√64)V), a residual connection with LayerNorm, a feed-forward network (768 → 3072 → 768, GELU), and a second residual connection with LayerNorm.
4. **Classification head:** the final hidden state of `[CLS]` passes through a pre-classifier layer (768 → 768) with ReLU, then dropout (p = 0.2), then a linear layer (768 → 2), then a softmax that gives ŷ = P(spam). A message is predicted spam if ŷ ≥ 0.49, a threshold chosen on the validation split.

### Parameter Count

**BiLSTM: 207,233 trainable parameters**

| Component | Where the count comes from | Weights | Biases | Total |
|---|---|---:|---:|---:|
| Embedding | 130 characters × 64 dimensions | 8,320 | 0 | 8,320 |
| BiLSTM | 2 directions × 4 gates × (64 input + 128 hidden) × 128, plus 2 bias vectors per gate per direction | 196,608 | 2,048 | 198,656 |
| Linear | 256 → 1 | 256 | 1 | 257 |
| **Total** | | **205,184** | **2,049** | **207,233** |

**DistilBERT: 66,955,010 parameters, all fine-tuned**

| Component | Where the count comes from | Weights | Biases | Total |
|---|---|---:|---:|---:|
| Token embedding | 30,522 vocab × 768 | 23,440,896 | 0 | 23,440,896 |
| Position embedding | 512 positions × 768 | 393,216 | 0 | 393,216 |
| Embedding LayerNorm | 768 | 768 | 768 | 1,536 |
| Transformer encoder | 6 layers × (Q, K, V, and output projections + FFN 768↔3072 + 2 LayerNorms) | 42,476,544 | 50,688 | 42,527,232 |
| Pre-classifier | 768 → 768 | 589,824 | 768 | 590,592 |
| Classifier | 768 → 2 | 1,536 | 2 | 1,538 |
| **Total** | | **66,902,784** | **52,226** | **66,955,010** |

All weights except the two classification-head layers come from pretraining. The head is initialized randomly. The BiLSTM has about 0.3% as many parameters as DistilBERT.

### Example Predictions (Test Set)

> **TODO:** fill in with real outputs from the trained models.

**Successful example**

| | |
|---|---|
| Message | `...` |
| True label | spam / ham |
| BiLSTM P(spam) | ... |
| DistilBERT P(spam) | ... |

*Why it worked:* ...

**Unsuccessful example**

| | |
|---|---|
| Message | `...` |
| True label | spam / ham |
| BiLSTM P(spam) | ... |
| DistilBERT P(spam) | ... |

*Why it likely failed:* ... (e.g. a long spam message with no URL or digits, or a ham message containing promotional words such as "free" or "call")

---

## Data

### Source

We use the **[Super SMS Dataset](https://github.com/smspamresearch/spstudy/)** (Salman et al., 2024). It is one of the largest public SMS spam datasets and combines messages from volunteers, earlier public datasets, and Twitter. Each row is one message (`SMSes`) with a label (`Labels`): 1 = spam, 0 = ham.

### Summary Statistics

| Statistic | Value |
|---|---|
| Total messages | 67,008 |
| Spam / ham | 39% / 61% (over 20,000 spam messages) |
| Empty or whitespace-only messages | 0 |
| Duplicate messages | 22 (no conflicting labels) |
| Missing labels | 2 |
| Median length, spam | 136 characters |
| Median length, ham | 50 characters |

<img src="Diagram/dataset-histogram.png" alt="Message length distribution by class" width="550">

Spam and ham differ in several surface features:

| Feature | Spam | Ham |
|---|---:|---:|
| Contains a URL | 26.82% | 0.19% |
| Currency symbol or call-to-action word ("call", "free", "click", "offers") | 61.18% | 4.92% |
| Question mark | 1.94% | 29.21% |
| Exclamation mark | 5.23% | 20.14% |
| Laughter token ("lol", "haha", "omg") | 0.09% | 16.74% |

### Data Transformation

Preprocessing is in [Data/data_processed/data_cleaning.py](Data/data_processed/data_cleaning.py):

1. Drop rows with a missing message or label
2. Strip leading and trailing whitespace and lowercase all text
3. Remove duplicate messages
4. Cast labels to integers (0 = ham, 1 = spam)

We keep normalization minimal on purpose. Punctuation, URLs, phone numbers, and currency symbols are strong spam signals, so we don't remove them. We use no data augmentation.

- **BiLSTM:** a character vocabulary is built **from the training split only**. Characters not seen in training map to `<unk>`. Batches are padded and packed by length.
- **DistilBERT:** the pretrained `distilbert-base-uncased` tokenizer is used, with dynamic padding per batch and truncation at 128 tokens.

### Train / Validation / Test Split

| Split | Share | Messages |
|---|---:|---:|
| Train | 60% | ~40,200 |
| Validation | 20% | ~13,400 |
| Test | 20% | 13,397 |

- **Stratified** by label, so each split keeps the 39/61 spam/ham ratio
- Fixed seed (`random_state=42`), so **both models use exactly the same splits**
- Duplicates are removed before splitting, so the same message cannot appear in both train and test
- Vocabulary is built from the training split only, to avoid leakage

---

## Training

### Training Curves

**BiLSTM**

<img src="Diagram/lstm_training_curve.png" alt="BiLSTM training curve" width="700">

Training is unstable at epoch 2, then the training and validation losses fall together and stay close throughout. Validation F1 peaks at **0.985 at epoch 8**, and early stopping ends training at epoch 11 (about 6 minutes, about 35 s per epoch on an RTX 4060 Laptop GPU).

**DistilBERT**

<img src="Diagram/distilbert_training_curve.png" alt="DistilBERT training curve" width="700">

Both losses fall in epoch 1. After that the training loss drops to almost zero (0.0004) while the validation loss rises from 0.029 to 0.054, so the model **starts to overfit after the first epoch**. Validation F1 still peaks at **0.993 at epoch 4**, and those weights are kept. Fine-tuning takes about 168 s.

### Hyperparameters and Tuning

Both models use:
- **Class-weighted cross-entropy:** spam errors are weighted by N_ham / N_spam = 1.56 to offset the class imbalance
- **Model selection on validation spam-F1:** we evaluate after each epoch, keep the best weights, and stop early once F1 stops improving
- Random seed 42

| Setting | BiLSTM | DistilBERT |
|---|---|---|
| Optimizer | Adam | AdamW, weight decay 0.01 |
| Learning rate | 1e-3 | 5e-5 (classifier head 1e-3) |
| LR schedule | constant | 10% linear warm-up, then linear decay |
| Batch size | 64 | 32 |
| Max epochs | 20 | 5 |
| Early-stopping patience | 3 epochs | 2 epochs |
| Other | – | gradient clipping at 1.0, mixed precision |

**How we tuned:** for the BiLSTM, the embedding size, hidden size, dropout, learning rate, and batch size are common defaults and were not tuned. Only the number of epochs was chosen, through early stopping on the validation split. For DistilBERT we used standard fine-tuning settings: a small learning rate for the pretrained weights and a larger one for the new head. We chose the number of epochs by early stopping and the decision threshold (0.49) on the validation split. We did not run a wider hyperparameter search.

---

## Results

### Evaluation Metrics

We report **precision, recall, and F1 for the spam class** on the held-out test split (13,397 messages). Since 61% of test messages are ham, accuracy alone would overstate performance.
- **Precision:** the share of flagged messages that are actually spam. Low precision means legitimate messages get blocked.
- **Recall:** the share of spam that gets caught. Low recall means scams get through.
- **F1:** the harmonic mean of the two.

### Quantitative Results

| Model | Precision | Recall | F1 | Accuracy | Ham flagged as spam | Spam missed | Total errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| BiLSTM | 0.985 | 0.984 | 0.984 | 0.988 | 78 / 8,165 (1.0%) | 86 / 5,232 (1.6%) | 164 |
| DistilBERT | **0.993** | **0.990** | **0.993** | **0.993** | 37 / 8,165 (0.45%) | 53 / 5,232 (1.0%) | **90** |

Error rate by message length:

| Message length | BiLSTM | DistilBERT |
|---|---:|---:|
| ≤ 40 characters | 0.3% | 0.25% |
| > 160 characters | 2.2% | 1.2% |

### Qualitative Results

- Both models are almost perfect on **short messages**. These are mostly casual ham like "lol ok see u there", where the style alone gives the label away.
- Most errors are on **long messages** (> 160 characters), and that is where DistilBERT improves most (2.2% → 1.2%). Long messages are where spam and ham look most alike, e.g. long legitimate notifications or long spam without a URL. Telling them apart needs the meaning of whole phrases, and DistilBERT's pretrained word knowledge and self-attention capture that better than a character-level recurrent model.
- DistilBERT cuts both error types: it flags about half as many ham messages as spam and misses fewer spam messages.

### Is This Reasonable?

**Yes, both models perform reasonably given the difficulty of the problem**:
- Exploratory analysis shows the classes are **highly separable by surface features** (URLs, call-to-action words, message length, laughter tokens, question marks). High scores from both models are expected rather than a sign of leakage, especially as duplicates were removed before splitting and the vocabulary was built from the training split only.
- The BiLSTM's validation and test F1 match (0.985 vs. 0.984) and its training and validation losses stay close, so it generalizes well within this dataset.
- DistilBERT's advantage is consistent with transfer learning. It starts with general English knowledge, so it does better on longer messages that need context.

**Caveats:**
- The DistilBERT gain (+0.009 F1) comes from **a single training run** per model, so part of it may be run-to-run noise rather than a real architectural difference.
- DistilBERT **overfits** after epoch 1 (training loss 0.0004 vs. validation loss 0.054), even though validation F1 stays high.
- DistilBERT is about **320× larger** (268 MB). The BiLSTM gets within 1 F1 point with 0.3% of the parameters, so it may be the better choice for on-device filtering. We did not measure inference latency or memory.
- Scores this high on one dataset may not hold on newer spam or deliberately disguised spam (see below).

---

## Ethical Considerations

**Data collection and privacy**
- The dataset combines volunteer messages, older public datasets, and Twitter posts. It is unclear what consent was given, or whether that consent covers reuse in Super SMS.
- Ham messages are pieces of personal conversations and may contain sensitive information.

**Bias and labelling limitations**
- The data does not represent all demographics, regions, or dialects. The model may be biased against writing styles it rarely saw, e.g. by flagging spelling or grammar mistakes from people who are not fluent in English.
- The dataset labels all promotional messages and unknown URLs as spam. Promotions a user signed up for, or links to a legitimate local business, may therefore be blocked, which hurts some groups more than others.
- The data is English-only and lowercased, so the models cannot use capitalization cues.

**Use and misuse**
- **False positives:** health alerts, appointment reminders, and bank or delivery notifications could be filtered as spam, and missing them could cause real harm.
- **Adversarial use:** spammers could probe the model to find messages that slip past it. Salman et al. (2024) show that inserting spaces into words evades most deep learning filters. Our models were trained on a fixed snapshot, so they would likely get worse as spam tactics change.
- **Surveillance:** a message classifier could be repurposed to scan people's private messages without their knowledge.

---

## Authors

- **Angela:** Literature research, abstract, introduction, background, related work, and exploratory analysis.
- **Miranda:** Dataset selection, exploratory analysis, preprocessing, and ethical considerations.
- **Mustafa:** DistilBERT implementation and architecture documentation.
- **Yoyo:** BiLSTM implementation and architecture documentation.

All team members jointly planned the experiments, agreed on evaluation metrics, and compared the two models. Mustafa and Yoyo implemented and tested their models in parallel, while Angela and Miranda prepared the associated report sections. The team contributed to final result analysis and report revisions.

---

## Repository Structure

```
Data/
  SuperSMS/                  # raw dataset (git submodule)
  data_processed/            # cleaning script + train/val/test CSVs
  data_explore.ipynb         # exploratory data analysis
LSTM/
  bilstm.py                  # BiLSTM: `python LSTM/bilstm.py train` / `test`
  train_log.csv              # per-epoch losses and validation metrics
Diagram/                     # architecture figures, data plots, training curves
report.tex / report.pdf      # full project report
```
