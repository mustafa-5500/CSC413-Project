"""
Evaluate a saved run on validation or test.

Run from the repo root:
    python Transformer/scripts/evaluate.py --run-dir Transformer/results/runs/distilbert_uncased_seed42 --split test
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Transformer.src.data import (
    SMSDataset,
    get_tokenizer,
    load_split,
    make_loader,
    tokenize_and_cache,
)
from Transformer.src.metrics import binary_metrics
from Transformer.src.model import build_model
from Transformer.src.train import evaluate, make_loss_function


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()

    # Load configurations and metric 
    run_dir = Path(args.run_dir)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    metrics_path = run_dir / "metrics.json"
    saved = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    threshold = args.threshold if args.threshold is not None else saved.get("tuned_threshold", 0.5)

    # Set device
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # Load tokenizer and model
    model_dir = run_dir / "model"
    tokenizer_path = model_dir if (model_dir / "tokenizer_config.json").exists() else cfg["model_name"]
    tokenizer = get_tokenizer(tokenizer_path)
    model = build_model(model_dir, cfg["num_labels"]).to(device)

    # Make loss function
    loss_function = make_loss_function(cfg, device)

    # Split the test/val data into inputs and labels
    df = load_split(args.split, cfg["data_dir"])
    if args.limit:
        df = df.head(args.limit)
    texts = df["SMSes"].tolist()
    labels = [int(label) for label in df["Labels"]]

    # create Token cache
    enc = tokenize_and_cache(
        cfg["model_name"],
        texts,
        labels,
        max_length=cfg["max_length"],
        cache_dir=cfg.get("cache_dir", "Transformer/results/cache"),
    )

    # create dataset
    dataset = SMSDataset(enc["input_ids"], enc["attention_mask"], enc["labels"])

    # Constrct Loader
    loader = make_loader(
        dataset,
        tokenizer,
        batch_size=cfg["per_device_batch_size"],
        shuffle=False,
        seed=cfg["seed"],
    )

    # Run forward pass
    loss, prob, true = evaluate(model, loader, device, loss_function)
    result = binary_metrics(true, prob, threshold)

    # Store evaluation metrics
    pd.DataFrame(
        {
            "row_id": range(len(true)),
            "label": true,
            "prob_spam": prob,
            "pred_spam": (prob >= threshold).int(),
            "model": cfg["model_name"],
            "seed": cfg["seed"],
            "threshold": threshold,
        }
    ).to_csv(run_dir / f"{args.split}_predictions.csv", index=False)

    output = {
        "run_id": run_dir.name,
        "split": args.split,
        "checkpoint": str(model_dir),
        "loss": loss,
        "metrics": result,
        "rows": len(true),
        "limit": args.limit,
    }
    (run_dir / f"eval_{args.split}_metrics.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
