# Train a causal transformer language model.
# we used different settings like :
#--d-model 256 --blocks 4 --heads 4 --ffn 1024 --name small_b and 
#--d-model 256 --blocks 4 --heads 4 --ffn 1024 --conditional --p-drop 0.15 --name small_b_cfg etc.

import argparse
import copy
import csv
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from protgen.data.make_data import (
    FAMILIES,
    IGNORE_INDEX,
    VOCABULARY_SIZE,
    ProteinDataset,
)
from protgen.models.transformer import Transformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--ffn", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="transformer")
    parser.add_argument(
        "--conditional",
        action="store_true",
        help="use family labels as an extra input",
    )
    parser.add_argument(
        "--p-drop",
        type=float,
        default=0.15,
        help="chance of replacing the family label with the null label",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    config = {
        "d_model": args.d_model,
        "heads": args.heads,
        "blocks": args.blocks,
        "ffn": args.ffn,
        "dropout": args.dropout,
        "num_labels": len(FAMILIES) if args.conditional else 0,
    }
    model = Transformer(**config).to(DEVICE)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"{args.name}: {parameter_count:,} parameters, config {config}")
    label_drop_probability = args.p_drop if args.conditional else 0.0

    train_loader = DataLoader(
        ProteinDataset("data/train.csv"),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        ProteinDataset("data/val.csv"), batch_size=args.batch_size
    )
    test_loader = DataLoader(
        ProteinDataset("data/test.csv"), batch_size=args.batch_size
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_score = float("inf")
    best_state = None
    bad_epochs = 0
    history = []

    for epoch in range(args.max_epochs):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, label_drop_probability
        )
        val_loss = evaluate(model, val_loader, use_labels=True)
        val_null_loss = (
            evaluate(model, val_loader, use_labels=False)
            if args.conditional
            else float("nan")
        )
        score = (
            (val_loss + val_null_loss) / 2
            if args.conditional
            else val_loss
        )
        history.append((epoch + 1, train_loss, val_loss, val_null_loss))

        null_loss_text = (
            f", validation loss with null label {val_null_loss:.4f}"
            if args.conditional
            else ""
        )
        print(
            f"epoch {epoch + 1}: training loss {train_loss:.4f}, "
            f"validation loss {val_loss:.4f}{null_loss_text}"
        )

        if score < best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs > args.patience:
                print(f"Stopping after {epoch + 1} epochs.")
                break

    model.load_state_dict(best_state)
    test_loss = evaluate(model, test_loader, use_labels=True)
    test_null_loss = (
        evaluate(model, test_loader, use_labels=False)
        if args.conditional
        else float("nan")
    )
    test_null_text = (
        f", test loss with null label {test_null_loss:.4f}"
        if args.conditional
        else ""
    )
    print(
        f"best validation score {best_score:.4f}, test loss {test_loss:.4f}"
        f"{test_null_text}"
    )

    os.makedirs("results/lm", exist_ok=True)

    history_path = f"results/lm/{args.name}_history.csv"
    with open(history_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_loss_null_label"])
        writer.writerows(history)
        writer.writerow(["test", "", test_loss, test_null_loss])


def forward_with_labels(model: nn.Module, x, y, use_labels: bool):
    """Run the model with family labels, or as an unconditional model."""
    if model.num_labels > 0 and use_labels:
        return model(x, y)
    return model(x)


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    optimizer: Optimizer,
    p_drop: float = 0.0,
):
    model.train()
    total_loss = 0.0

    for x, x_shifted, y, _ in data_loader:
        x = x.to(DEVICE)
        x_shifted = x_shifted.to(DEVICE)
        y = y.to(DEVICE)

        if model.num_labels > 0:
            drop_label = torch.rand(len(y), device=DEVICE) < p_drop
            null_labels = torch.full_like(y, model.num_labels)
            y = torch.where(drop_label, null_labels, y)
            logits = model(x, y)
        else:
            logits = model(x)

        loss = F.cross_entropy(
            logits.reshape(-1, VOCABULARY_SIZE),
            x_shifted.reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="mean",
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(data_loader)


@torch.no_grad()
def evaluate(model: nn.Module, data_loader: DataLoader, use_labels: bool = True):
    model.eval()
    loss_sum = 0.0
    token_count = 0

    for x, x_shifted, y, _ in data_loader:
        x = x.to(DEVICE)
        x_shifted = x_shifted.to(DEVICE)
        y = y.to(DEVICE)
        logits = forward_with_labels(model, x, y, use_labels)
        targets = x_shifted.reshape(-1)
        loss_sum += F.cross_entropy(
            logits.reshape(-1, VOCABULARY_SIZE),
            targets,
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        ).item()
        token_count += (targets != IGNORE_INDEX).sum().item()

    return loss_sum / token_count


if __name__ == "__main__":
    main()

