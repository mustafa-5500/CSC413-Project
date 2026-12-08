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

**DistilBERT**
<img src="Diagram/distilbert_training_curve.png" alt="DistilBERT training curve" width="700">

---

## Results

---

## Ethical Considerations

---

## Authors

- **Angela:** Literature research, abstract, introduction, background, related work, and exploratory analysis.
- **Miranda:** Dataset selection, exploratory analysis, preprocessing, and ethical considerations.
- **Mustafa:** DistilBERT implementation and architecture documentation.
- **Yoyo:** BiLSTM implementation and architecture documentation.
