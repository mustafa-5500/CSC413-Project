# SMS Spam Detection: Character-Level BiLSTM vs. Fine-Tuned DistilBERT

## Introduction

Text messaging has become a widely used means of communication, creating more opportunities for scammers to reach potential victims. This project investigates SMS spam detection by
comparing two deep learning approaches: a pretrained DistilBERT Transformer fine-tuned through transfer learning
and a Bidirectional Long Short-Term Memory (BiLSTM) network trained from scratch. We will use the Super SMS
Dataset, which contains approximately 67,000 messages labeled as spam or legitimate (ham). The BiLSTM will process messages at the character level, while DistilBERT will use pretrained subword tokenization to capture contextual
relationships within messages. Both models will be trained and evaluated using identical data splits to ensure a fair
comparison. Their performance will be assessed using precision, recall, and F1 score for the spam class. Our goal is
to determine whether DistilBERT offers a performance advantage over BiLSTM for SMS spam classification.

---

## Model

### Architecture

#### Bidirectional LSTM (baseline)

<img src="Diagram/LSTM%20Architecture.png" alt="BiLSTM architecture" width="450">

Code: [LSTM/bilstm.py](LSTM/bilstm.py). The model reads a message one character at a time. Forward pass for one message of $T$ characters:

1. **Character embedding** 
2. **BiLSTM layer** 
3. **Message vector** 
4. **Classifier**

**Number of parameters (207,233 in total)**

**Examples from the test set**:

| | Message (after preprocessing) | True label | $P(\text{spam})$ | Prediction |
|---|---|---|---:|---|
| Successful | airtel hellotune activation par  ka discount wo bhi free unlimited hellotune download par call tollfree anya offers  call  ya  tollfree | spam | 1.000 | spam |
| Unsuccessful | nicholas this be brian with ca healthy nail salon collaborative www.cahealthynailsalons.org are you vote today | spam | 0.404 | ham |

The first message has typical spam cues ("free", "discount", "call", "tollfree", "offers"), so the model is certain. The second one is written more like a personal message: it greets the reader by name and asks a question. The link is a clue, but the model sees few other spam signals, so its score stays close but below the 0.5 threshold.

#### DistilBERT

<img src="Diagram/DistilBERT%20Architecture-2.png" alt="DistilBERT architecture" width="550">

---

## Data

### Source

We use the **[Super SMS Dataset](https://github.com/smspamresearch/spstudy/)** (Salman et al., 2024). It is one of the largest public SMS spam datasets and combines messages from volunteers, earlier public datasets, and Twitter. Each row is one message (`SMSes`) with a label (`Labels`): 1 = spam, 0 = ham.

<img src="Diagram/dataset-histogram.png" alt="Message length distribution by class" width="550">

### Data Transformation

Preprocessing is in [Data/data_processed/data_cleaning.py](Data/data_processed/data_cleaning.py):

---

## Training

### Training Curves

**BiLSTM**

<img src="Diagram/lstm_training_curve.png" alt="BiLSTM training curve" width="700">

Run `python LSTM/bilstm.py train` to train. It writes one row per epoch to [LSTM/train_log.csv](LSTM/train_log.csv), and `python LSTM/plot_training_curve.py` draws the figure above from that log. 

### BiLSTM Hyperparameters

| Setting | Value |
|---|---|
| Embedding size / hidden size per direction | 64 / 128 |
| Dropout | 0.3 |
| Optimizer, learning rate | Adam, 0.001 |
| Batch size | 64 |
| Loss | binary cross-entropy, spam weighted by N_ham / N_spam = 1.56 |
| Epochs | at most 20, early stopping after 3 epochs without a better validation F1 |
| Random seed | 42 |

**Tuning:** the embedding size, dropout, learning rate and batch size are common default values and were not tuned. The only setting chosen on the validation split is the number of epochs: after each epoch the model is evaluated on the validation split, and the weights with the best spam class F1 score are kept.

**DistilBERT**
<img src="Diagram/distilbert_training_curve.png" alt="DistilBERT training curve" width="700">

---

## Results

### Metric

61% of the test messages are ham, so accuracy would overstate performance. We report precision, recall and F1 score of the spam class: precision is the share of flagged messages that are truly spam, and recall is the share of spam that is caught.

### BiLSTM (baseline)

`python LSTM/bilstm.py test` evaluates the saved model on the 13,397 test messages:

| Precision | Recall | F1 score |
|---:|---:|---:|
| 0.985 | 0.984 | 0.984 |

---

## Ethical Considerations

---

## Authors

- **Angela:** Literature research, abstract, introduction, background, related work, and exploratory analysis.
- **Miranda:** Dataset selection, exploratory analysis, preprocessing, and ethical considerations.
- **Mustafa:** DistilBERT implementation and architecture documentation.
- **Yoyo:** BiLSTM implementation and architecture documentation.
