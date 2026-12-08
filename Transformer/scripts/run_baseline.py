"""Fine-tune DistilBERT on the SuperSMS splits.

Run from the repo root:
    python Transformer/scripts/run_baseline.py --config Transformer/configs/distilbert_uncased.json
"""

import argparse
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Transformer.src.data import (
    SMSDataset,
    get_tokenizer,
    load_split,
    make_loader,
    tokenize_and_cache,
)
from Transformer.src.metrics import binary_metrics, select_threshold
from Transformer.src.model import build_model, count_parameters
from Transformer.src.train import evaluate, make_loss_function, train_model

# Set randomization seeds for reproducability
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Pipeline Git commit being used
def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None

# Load data csv 
def split_rows(name: str, cfg: dict, limit: int | None):
    df = load_split(name, cfg["data_dir"])
    if limit:
        df = df.head(limit)
    return df["SMSes"].tolist(), [int(label) for label in df["Labels"]]

# Get configured run id
def resolve_run_id(cfg: dict, seed: int | None, run_id: str | None, limit: int | None) -> str:
    if run_id:
        resolved = run_id
    else:
        resolved = cfg["run_id"]
        if seed is not None:
            base = resolved.split("_seed")[0] if "_seed" in resolved else resolved
            resolved = f"{base}_seed{seed}"
    return f"{resolved}_smoke" if limit else resolved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="Transformer/configs/distilbert_uncased.json")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-id")
    parser.add_argument("--device")
    args = parser.parse_args()

    started = time.time()

    # Load configs
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    # Override config with optional flags
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.batch_size:
        cfg["per_device_batch_size"] = args.batch_size
    if args.seed is not None:
        cfg["seed"] = args.seed

    # Check available devices
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(cfg["seed"])

    # Split the data
    train_texts, train_labels = split_rows("train", cfg, args.limit)
    val_texts, val_labels = split_rows("val", cfg, args.limit)
    test_texts, test_labels = split_rows("test", cfg, args.limit)

    # The automatic weight is dependent on frequency of spam relative to ham, since uneven
    if cfg.get("class_weights", "auto") == "auto":
        spam = sum(train_labels)
        cfg["class_weights"] = [1.0, (len(train_labels) - spam) / spam]

    # Get tokenizer and cache
    tokenizer = get_tokenizer(cfg["model_name"])
    cache_dir = cfg.get("cache_dir", "Transformer/results/cache")

    # Set loaders for each data spit
    loaders = {}
    for name, texts, labels, shuffle in [
        ("train", train_texts, train_labels, True),
        ("val", val_texts, val_labels, False),
        ("test", test_texts, test_labels, False),
    ]:
        # Persistent Tokenized dictionary
        enc = tokenize_and_cache(
            cfg["model_name"],
            texts,
            labels,
            max_length=cfg["max_length"],
            cache_dir=cache_dir,
        )

        # Construct loaded dataset
        dataset = SMSDataset(enc["input_ids"], enc["attention_mask"], enc["labels"])

        # Construct data loader per split
        loaders[name] = make_loader(
            dataset,
            tokenizer,
            batch_size=cfg["per_device_batch_size"],
            shuffle=shuffle,
            seed=cfg["seed"],
        )

    # Set run result location
    run_id = resolve_run_id(cfg, args.seed, args.run_id, args.limit)
    run_dir = Path(cfg["output_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (run_dir / "train_log.csv").unlink(missing_ok=True)

    # Load model from config
    model = build_model(cfg["model_name"], cfg["num_labels"]).to(device)
    print({"device": str(device), "params": count_parameters(model), "run_dir": str(run_dir)})

    # Create loss function
    loss_function = make_loss_function(cfg, device)

    # Start training
    model, history, best_val_f1 = train_model(
        model,
        loaders["train"],
        loaders["val"],
        cfg,
        device,
        loss_function,
        run_dir / "train_log.csv",
    )

    # Evaluate against validation set
    _, val_prob, val_true = evaluate(model, loaders["val"], device, loss_function)
    threshold, sweep = select_threshold(val_true, val_prob)
    pd.DataFrame(sweep).to_csv(run_dir / "val_threshold_sweep.csv", index=False)
    pd.DataFrame(
        {"row_id": range(len(val_true)), "label": val_true, "prob_spam": val_prob}
    ).to_csv(run_dir / "val_predictions.csv", index=False)

    # Evaluate against test set
    _, test_prob, test_true = evaluate(model, loaders["test"], device, loss_function)
    test = binary_metrics(test_true, test_prob, threshold)
    pd.DataFrame(
        {
            "row_id": range(len(test_true)),
            "label": test_true,
            "prob_spam": test_prob,
            "pred_spam": (test_prob >= threshold).int(),
            "model": cfg["model_name"],
            "seed": cfg["seed"],
            "threshold": threshold,
        }
    ).to_csv(run_dir / "test_predictions.csv", index=False)

    # complete run metrics
    metrics = {
        "run_id": run_id,
        "model_name": cfg["model_name"],
        "seed": cfg["seed"],
        "max_length": cfg["max_length"],
        "params": count_parameters(model),
        "device": str(device),
        "class_weights": cfg["class_weights"],
        "best_val_f1": best_val_f1,
        "val_at_0.5": binary_metrics(val_true, val_prob, 0.5),
        "val_at_tuned": binary_metrics(val_true, val_prob, threshold),
        "tuned_threshold": threshold,
        "test": test,
        "history": history,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Save model on disk
    model.save_pretrained(run_dir / "model")
    tokenizer.save_pretrained(run_dir / "model")

    # Device and pipeline meta data
    run_meta = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(device),
        "wall_time_s": round(time.time() - started, 2),
        "config": cfg,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    print(json.dumps({"threshold": threshold, "test": test}, indent=2))


if __name__ == "__main__":
    main()
