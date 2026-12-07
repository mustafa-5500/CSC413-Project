# SMS Spam Detection: Character-Level BiLSTM vs. Fine-Tuned DistilBERT

## Introduction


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
