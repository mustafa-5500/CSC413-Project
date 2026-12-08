
import hashlib
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, DataCollatorWithPadding



DATA_DIR = Path("Data/data_processed")

def load_split(name: str, data_dir: str | Path | None = None) -> pd.DataFrame:
    """
    Load a split with the defensive settings required by the plan.

    - keep_default_na=False: don't turn "NA"/"null"/"None"/"" etc. into NaN
    - dtype=str: keep message text and labels as strings
    - encoding="utf-8": explicit, because the cleaning script wrote UTF-8
    """
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    path = base / f"{name}_dataset.csv"
    return pd.read_csv(
        path,
        keep_default_na=False,
        dtype=str,
        encoding="utf-8",
    )

def get_tokenizer(model_name:str):
    """
    Return the fast (RUST) tokenizer for the given model
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    assert tokenizer.is_fast, (
        f"expected a fast tokeninzer, got {type(tokenizer).__name__}"
    )
    return tokenizer

def tokenize_and_cache(
        model_name: str,
        texts: list[str],
        labels: list[int] | list[str],
        max_length: int = 128,
        cache_dir: str | Path = "Transformer/results/cache",
        cache_key: str | None = None,
        batch_size: int = 4096,
) -> dict:
    """
    Tokenize list of texts once and cache result to disk.

    - `truncation=True`, `padding=False`, `max_length (default=128)`.
        No global paddding: dynamic padding happens later
    - The cache is keyed by:
        `model + max_length + text content`
        So changing any of them invalidates the cache automatically.
        Pass a `cache_key` (a CSV hash) to override invalidation.

    Returns {"input_ids": list[list[int]], "attention_mask": list[list[int]],
             "labels": list[int]} with 0 = ham, 1 = spam.
    """
    # Labels must line up with texts, and must be the binary 0/1 encoding.
    if len(texts) != len(labels):
        raise ValueError(
            f"texts ({len(texts)}) and labels ({len(labels)}) differ in length"
        )
    labels = [int(y) for y in labels]
    invalid = set(labels) - {0, 1}
    if invalid:
        raise ValueError(f"labels must be 0 (ham) or 1 (spam), found {invalid}")

    # Not given CSV cache_key
    if cache_key is None:
        # Create incremental hashing object
        h = hashlib.sha256()
        
        # Encode model name and max_length into a single SHA-256 hash
        h.update(model_name.encode("utf-8"))
        h.update(str(max_length).encode())

        # Hash every given text
        for t in texts:
            h.update(t.encode("utf-8"))

        # Labels are part of the cached content, so hash them too
        # (0/1 ints -> one byte each via bytes()).
        h.update(bytes(labels))
        cache_key = h.hexdigest()[:16]
        # The resulting is one hash representing all the given texts
        #   We are hashing to keep track of model architecture parameters 
        #   and training data.

    cache_path = Path(cache_dir) / f"tokenized_{cache_key}.pt"
    if cache_path.exists():
        return torch.load(cache_path)

    # Get tokenizer and initialize output
    tokenizer = get_tokenizer(model_name)
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []

    # Encode every given text
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i : i + batch_size],
            truncation=True,
            padding=False,
            max_length=max_length,
        )

        # Store the input id and attention mask for the encoding
        # The id is the vocab id
        # The attention mask is whether info or padding
        input_ids.extend(enc["input_ids"])
        attention_mask.extend(enc["attention_mask"])

    result = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, cache_path)
    return result


class SMSDataset(Dataset):
    """
    PyTorch Dataset pairing tokenized features with their labels.

    `input_ids` and `attention_masks` are variable-length (no padding yet),
    padding is applied per batch by `DataCollatorWithPadding`.
    """

    def __init__(
        self,
        input_ids: list[list[int]],
        attention_masks: list[list[int]],
        labels: list[int],
    ) -> None:
        # The three sequences must line up row-for-row.
        if not (len(input_ids) == len(attention_masks) == len(labels)):
            raise ValueError(
                "input_ids, attention_masks, labels must have equal length: got "
                f"{len(input_ids)}, {len(attention_masks)}, {len(labels)}"
            )

        # Catch a 0/1 label-mapping mistake early (0 = ham, 1 = spam).
        invalid = set(labels) - {0, 1}
        if invalid:
            raise ValueError(f"labels must be 0 (ham) or 1 (spam), found {invalid}")

        # Construct the SMSDataset object
        self.input_ids = input_ids
        self.attention_masks = attention_masks
        self.labels = labels

    def __len__(self) -> int:
        """
        Returns the length of data points, `len(labels)`
        """
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        """
        Return the encoding sequence, attention mask sequence and label
            for the given index
        """
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_masks[idx], dtype=torch.long),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def make_loader(
    dataset: Dataset,
    tokenizer,
    batch_size: int = 32,
    shuffle: bool = False,
    seed: int = 42,
    num_workers: int = 0,
) -> DataLoader:
    """
    Construct the Transformer Data Loader
    """
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        generator=generator,
        num_workers=num_workers,
    )
