import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import get_linear_schedule_with_warmup

from Transformer.src.metrics import binary_metrics


def make_loss_function(cfg: dict, device: torch.device) -> nn.CrossEntropyLoss:
    """
    Construct weighted cross-entropy loss function
    """
    weights = torch.tensor(cfg["class_weights"], dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=weights)


def make_optimizer(model, cfg: dict) -> torch.optim.Optimizer:
    """
    Construct the Adam Optimizer
    """
    head, decay, no_decay = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("pre_classifier", "classifier")):
            head.append(param)
        elif name.endswith("bias") or "LayerNorm" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "lr": cfg["learning_rate"], "weight_decay": cfg["weight_decay"]},
            {"params": no_decay, "lr": cfg["learning_rate"], "weight_decay": 0.0},
            {"params": head, "lr": cfg["head_learning_rate"], "weight_decay": cfg["weight_decay"]},
        ]
    )


def evaluate(model, loader, device: torch.device, loss_function) -> tuple[float, torch.Tensor, torch.Tensor]:
    """
    Run forward Pass, returns average loss over data set
    """ 
    # model evaluation mode
    model.eval()
    loss_sum, probs, labels = 0.0, [], []


    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            loss_sum += loss_function(logits, batch["labels"]).item() * len(batch["labels"])
            probs.append(torch.softmax(logits, dim=-1)[:, 1].cpu())
            labels.append(batch["labels"].cpu())
    return loss_sum / len(loader.dataset), torch.cat(probs), torch.cat(labels)


def _append_row(path: Path, row: dict) -> None:
    """
    Write row into given csv file
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def train_model(model, train_loader, val_loader, cfg: dict, device: torch.device, loss_function, log_path: Path):
    """
    
    """
    # Construct Adam Opimizer
    optimizer = make_optimizer(model, cfg)
    total_steps = len(train_loader) * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(cfg["warmup_ratio"] * total_steps), total_steps
    )

    # Iterate each epoch, tracking best metrics
    best_f1, best_state, bad_epochs, history = -1.0, None, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        start = time.time()
        running, seen = 0.0, 0

        # Iterate through each batch
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            # calculate gradients
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            loss = loss_function(logits, batch["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])

            # apply gradients on Adam optimizer and learning decay
            optimizer.step()
            scheduler.step()

            # running average loss, number of examples in the batch
            running += loss.item() * len(batch["labels"])
            seen += len(batch["labels"])

        # Per Epoch Validation Loss
        val_loss, val_prob, val_true = evaluate(model, val_loader, device, loss_function)
        val = binary_metrics(val_true, val_prob, 0.5)
        row = {
            "epoch": epoch,
            "train_loss": running / seen,
            "val_loss": val_loss,
            "val_f1": val["f1"],
            "val_pr_auc": val["pr_auc"],
            "lr": scheduler.get_last_lr()[0],
            "seconds": round(time.time() - start, 2),
        }
        history.append(row)
        _append_row(log_path, row)
        print(row)

        # Store the best f1 score parameters
        if val["f1"] > best_f1:
            best_f1 = val["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        # check for early stopping threshold
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["early_stopping_patience"]:
                break

    # Load best parameters, and return
    model.load_state_dict(best_state)
    return model, history, best_f1
