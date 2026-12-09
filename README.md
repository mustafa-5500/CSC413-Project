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

We use the **[Super SMS Dataset](https://github.com/smspamresearch/spstudy/)** (Salman et al., 2024). As of 2024, it is one of the largest publicly available SMS spam datasets, compiled from scam observatory websites, existing public datasets, Twitter, and contributions from university student volunteers. 
Each row contains a SMS message in the `SMSes` column and its corresponding classification in the `Labels` column, where 1 indicates spam and 0 indicates ham (legitimate message). There are 67008 messages in total.

An overview of the dataset's total size and class distribution is shown in the table below. 

| Class | Count | Percentage | 
|---|---|---|
| Ham | 40830 | 61% |
| Spam |  26178 | 39% | 

Beyond message volume, message length also varies by class. The histogram below illustrates the distribution of character count across ham and spam texts:

<img src="Diagram/dataset-histogram.png" alt="Message length distribution by class" width="850">


As the distribution suggests, spam texts tend to be longer than ham texts. The following table summarizes the key character count statistics for each class:

| Class | Mean | Median | Max | 
|---|---|---|---|
| Ham | 65.190 | 50.0 | 1474.0 | 
| Spam | 144.298 | 136.0 | 2695.0 | 

Additionally, several text patterns were analyzed. The table below compares how frequently each of these features appears across both classes:

| Feature | Ham | Spam |
|---|---|---|
| URLs | 0.19% | 26.82% |
| Currency symbols and call-to-action words | 4.92% | 61.18% |
| Question marks | 29.21% | 1.94% | 
| Exclamation marks | 20.14% | 5.23% |
| Laughter tokens | 16.74% | 0.09% | 

### Dataset Transformation and Split

Our preprocessing script is located in [Data/data_processed/data_cleaning.py](Data/data_processed/data_cleaning.py). During cleaning, we remove entries with missing values or duplicate messages, strip leading and trailing whitespace, and convert all text to lowercase. We keep text preprocessing minimal beyond these steps, since our analysis showed that features such as punctuation, numbers, and symbols are strong indicators for distinguishing spam from ham. 

We use stratified sampling to split the dataset into 60% for training, 20% for validation, and 20% for testing, preserving the original class distribution across all three subsets.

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

While the models are designed to help people identify scams, there are possible ethical risks. For example, false positives could cause users to miss legitimate, time-sensitive messages such as medical alerts or appointment reminders, while spammers could exploit the models to test and refine evasion tactics to bypass detection. Malicious actors could also modify the system to log or intercept private user messages without consent. 

The training data also presents several limitations. Since the data aggregates messages from Twitter, volunteer contributions, and other public sources, it raises concerns regarding user consent and the inclusion of private message snippets. Additionally, broadly labeling all promotional texts and unknown URLs as spam may unfairly penalize legitimate local businesses, while limited demographic representation risks misclassifying regional dialects and non-native English writing styles. 

The models also face technical constraints. As they are trained on a static dataset, both models are vulnerable to evolving evasion techniques and their performance may degrade as spammers adopt new tactics. Both architectures are also prone to overfitting on dataset-specific patterns when trained without extensive hyperparameter tuning. Furthermore, in terms of deployment, each model presents practical trade-offs: DistilBERT's heavy compute and memory footprint makes real-time, on-device SMS filtering difficult, while the BiLSTM's sequential processing can introduce latency on longer messages or high-volume traffic.

---

## Authors

- **Angela:** Abstract, introduction, background & related work, exploratory analysis, and conclusion.
- **Miranda:** Dataset selection, exploratory analysis, preprocessing, data, and ethical considerations.
- **Mustafa:** DistilBERT implementation, architecture documentation, results, and limitations.
- **Yoyo:** BiLSTM implementation, architecture documentation, results, and discussion.
