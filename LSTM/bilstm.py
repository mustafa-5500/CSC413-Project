# Character level BiLSTM spam classifier
# Run from the repo root:
#   pip install torch             -- for GPU, use install command for the CUDA version from pytorch.org
#   python LSTM/bilstm.py train   -- train, validating each epoch, and save the best model
#   python LSTM/bilstm.py test    -- load the saved model and evaluate it on the test split
import csv
import sys
import time
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

# ============================================================
# Global variables
# ============================================================

DATA_DIRECTORY = "Data/data_processed"
SAVE_PATH = "LSTM/bilstm.pt"
LOG_PATH = "LSTM/train_log.csv"   # one row per epoch, for the training curve
TEXT_COLUMN = "SMSes"
LABEL_COLUMN = "Labels"

# --- vocabulary ---
PADDING_TOKEN = "<pad>"
UNKNOWN_TOKEN = "<unk>"
PADDING_INDEX = 0
UNKNOWN_INDEX = 1

# --- model ---
EMBEDDING_DIMENSION = 64     # size of the learned vector for each character
HIDDEN_DIMENSION = 128       # hidden units in each direction of the BiLSTM
DROPOUT_PROBABILITY = 0.3    # for avoiding overfitting

# --- training ---
SEED = 42
LEARNING_RATE = 0.001
BATCH_SIZE = 64
MAX_EPOCHS = 20
STOPPING_EPOCHS = 3          # stop after this many epochs without a better validation F1
THRESHOLD = 0.5              # predict spam when P(spam) >= THRESHOLD
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# Data
# ============================================================

def extract_data(split_name):
    """Read one split ("train", "val" or "test").
    Returns a list of texts and a float tensor of labels (1 = spam, 0 = ham)."""
    texts = []
    labels = []
    with open(f"{DATA_DIRECTORY}/{split_name}_dataset.csv", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            texts.append(row[TEXT_COLUMN])
            labels.append(float(row[LABEL_COLUMN]))
    return texts, torch.tensor(labels)


def build_vocabulary(texts):
    """Give every character in the training texts an index. 0 and 1 are <pad> and <unk>."""
    characters = set()
    for text in texts:
        for character in text:
            characters.add(character)

    vocabulary = {PADDING_TOKEN: PADDING_INDEX, UNKNOWN_TOKEN: UNKNOWN_INDEX}
    for character in sorted(characters):
        vocabulary[character] = len(vocabulary)
    return vocabulary


def encode(text, vocabulary):
    """Turn a text into a tensor of character indices. Unseen characters become <unk>."""
    indices = []
    for character in text:
        if character in vocabulary:
            indices.append(vocabulary[character])
        else:
            indices.append(UNKNOWN_INDEX)
    if len(indices) == 0:
        indices.append(UNKNOWN_INDEX)   # the LSTM needs at least one character
    return torch.tensor(indices)


def make_batch(texts, vocabulary):
    """Encode a list of texts and pad them to the same length.
    Returns a (batch size, longest length) tensor of indices and a tensor of the true lengths."""
    sequences = []
    lengths = []
    for text in texts:
        sequence = encode(text, vocabulary)
        sequences.append(sequence)
        lengths.append(len(sequence))
    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=PADDING_INDEX)
    return padded_sequences, torch.tensor(lengths)


# ============================================================
# Model
# ============================================================

def create_model(vocabulary_size):
    """The three layers of the BiLSTM classifier, stored in a dictionary."""
    model = {
        "embedding": nn.Embedding(vocabulary_size, EMBEDDING_DIMENSION, padding_idx=PADDING_INDEX).to(DEVICE),
        "lstm": nn.LSTM(EMBEDDING_DIMENSION, HIDDEN_DIMENSION, batch_first=True, bidirectional=True).to(DEVICE),
        "classifier": nn.Linear(2 * HIDDEN_DIMENSION, 1).to(DEVICE),
    }
    return model


def get_parameters(model):
    """All learnable parameters of the model, as one list (for the optimizer)."""
    parameters = []
    for layer in model.values():
        for parameter in layer.parameters():
            parameters.append(parameter)
    return parameters


def forward(model, texts, vocabulary, training):
    """Spam logits for a list of texts, one per text. sigmoid(logit) = P(spam).

    Arguments:
        model      -- dictionary from create_model
        texts      -- list of strings
        vocabulary -- dictionary from build_vocabulary
        training   -- True to apply dropout (training), False otherwise (evaluation)
    """
    character_indices, lengths = make_batch(texts, vocabulary)
    embedded = model["embedding"](character_indices.to(DEVICE))   # (batch, length, 64)

    # packing makes the LSTM skip the padding, so each message is read at its true length
    packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
    all_outputs, (final_hidden_states, final_cell_states) = model["lstm"](packed)   # hidden: (2, batch, 128)

    forward_hidden_state = final_hidden_states[0]     # forward LSTM after reading the last character  (h_T)
    backward_hidden_state = final_hidden_states[1]    # backward LSTM after reading the first character (h_1)
    message_vector = torch.cat([forward_hidden_state, backward_hidden_state], dim=1)   # (batch, 256)

    message_vector = nn.functional.dropout(message_vector, p=DROPOUT_PROBABILITY, training=training)
    logits = model["classifier"](message_vector)      # (batch, 1)
    return logits.squeeze(1)


# ============================================================
# Training and evaluation
# ============================================================

def train_one_epoch(model, optimizer, loss_function, texts, labels, vocabulary):
    """One pass over the shuffled training set. Returns the average training loss."""
    shuffled_order = torch.randperm(len(texts))
    total_loss = 0.0

    for start in range(0, len(texts), BATCH_SIZE):
        batch_indices = shuffled_order[start:start + BATCH_SIZE]
        batch_texts = []
        for index in batch_indices:
            batch_texts.append(texts[index])
        batch_labels = labels[batch_indices].to(DEVICE)

        optimizer.zero_grad()
        logits = forward(model, batch_texts, vocabulary, training=True)
        loss = loss_function(logits, batch_labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch_indices)

    return total_loss / len(texts)


def evaluate(model, texts, labels, vocabulary, loss_function):
    """Precision, recall and F1 score of the spam class, and the average loss.
    Pass loss_function=None to skip the loss (it is then returned as 0)."""
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    total_loss = 0.0

    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch_texts = texts[start:start + BATCH_SIZE]
            batch_labels = labels[start:start + BATCH_SIZE]

            logits = forward(model, batch_texts, vocabulary, training=False)
            if loss_function is not None:
                loss = loss_function(logits, batch_labels.to(DEVICE))
                total_loss += loss.item() * len(batch_texts)
            probabilities = torch.sigmoid(logits).cpu()
            predictions = (probabilities >= THRESHOLD).float()

            true_positives += ((predictions == 1) & (batch_labels == 1)).sum().item()
            false_positives += ((predictions == 1) & (batch_labels == 0)).sum().item()
            false_negatives += ((predictions == 0) & (batch_labels == 1)).sum().item()

    precision = 0.0
    if true_positives + false_positives > 0:
        precision = true_positives / (true_positives + false_positives)

    recall = 0.0
    if true_positives + false_negatives > 0:
        recall = true_positives / (true_positives + false_negatives)

    f1_score = 0.0
    if precision + recall > 0:
        f1_score = 2 * precision * recall / (precision + recall)

    average_loss = total_loss / len(texts)
    return precision, recall, f1_score, average_loss


def save_model(model, vocabulary):
    torch.save({
        "embedding": model["embedding"].state_dict(),
        "lstm": model["lstm"].state_dict(),
        "classifier": model["classifier"].state_dict(),
        "vocabulary": vocabulary,
    }, SAVE_PATH)


def load_model():
    """Rebuild the model saved by save_model. Returns the model and its vocabulary."""
    checkpoint = torch.load(SAVE_PATH, map_location=DEVICE)
    vocabulary = checkpoint["vocabulary"]
    model = create_model(len(vocabulary))
    model["embedding"].load_state_dict(checkpoint["embedding"])
    model["lstm"].load_state_dict(checkpoint["lstm"])
    model["classifier"].load_state_dict(checkpoint["classifier"])
    return model, vocabulary


# ============================================================
# Main
# ============================================================

def train():
    """Train on the training split, validate each epoch, and save the best model."""
    torch.manual_seed(SEED)

    # data: the vocabulary is built from the training split only
    train_input, train_target = extract_data("train")
    validation_input, validation_target = extract_data("val")
    vocabulary = build_vocabulary(train_input)
    print(f"train: {len(train_input)} messages, validation: {len(validation_input)} messages, "
          f"vocabulary size: {len(vocabulary)}")

    # model
    model = create_model(len(vocabulary))
    parameters = get_parameters(model)
    number_of_parameters = 0
    for parameter in parameters:
        number_of_parameters += parameter.numel()
    print(f"number of parameters: {number_of_parameters}, device: {DEVICE}")

    # loss: spam is weighted by (number of ham) / (number of spam) because there are fewer spam messages
    number_of_spam = train_target.sum()
    number_of_ham = len(train_target) - number_of_spam
    spam_weight = number_of_ham / number_of_spam
    print(f"spam weight: {spam_weight:.3f}")
    loss_function = nn.BCEWithLogitsLoss(pos_weight=spam_weight.to(DEVICE))
    optimizer = torch.optim.Adam(parameters, lr=LEARNING_RATE)

    # the log file starts with a header row, then gets one row per epoch
    with open(LOG_PATH, "w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerow(["epoch", "train_loss", "validation_loss", "validation_precision",
                                   "validation_recall", "validation_f1", "seconds"])

    # training with early stopping on validation F1 score
    best_f1_score = 0.0
    epochs_without_improvement = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        start_time = time.time()
        train_loss = train_one_epoch(model, optimizer, loss_function, train_input, train_target, vocabulary)
        precision, recall, f1_score, validation_loss = evaluate(
            model, validation_input, validation_target, vocabulary, loss_function)
        seconds = time.time() - start_time
        print(f"epoch {epoch:2d}: train loss {train_loss:.4f}, validation loss {validation_loss:.4f} | "
              f"validation precision {precision:.4f}, recall {recall:.4f}, F1 {f1_score:.4f} | {seconds:.1f}s")

        with open(LOG_PATH, "a", encoding="utf-8", newline="") as file:
            csv.writer(file).writerow([epoch, round(train_loss, 6), round(validation_loss, 6), round(precision, 6),
                                       round(recall, 6), round(f1_score, 6), round(seconds, 2)])

        if f1_score > best_f1_score:
            best_f1_score = f1_score
            epochs_without_improvement = 0
            save_model(model, vocabulary)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement == STOPPING_EPOCHS:
                print("early stopping")
                break

    print(f"best validation F1: {best_f1_score:.4f}, model saved to {SAVE_PATH}")


def test():
    """Evaluate the saved model on the test split."""
    model, vocabulary = load_model()
    test_input, test_target = extract_data("test")
    precision, recall, f1_score, unused_loss = evaluate(model, test_input, test_target, vocabulary, None)
    print(f"test: {len(test_input)} messages | precision {precision:.4f}, recall {recall:.4f}, F1 {f1_score:.4f}")


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("train", "test"):
        print("usage: python LSTM/bilstm.py train|test")
        return
    if sys.argv[1] == "train":
        train()
    else:
        test()


if __name__ == "__main__":
    main()
