# Train the family classifier on features from a frozen transformer.
# The transformer stays frozen while the classifier is trained.
# the classifier also sees incomplete sequences.
import argparse
import copy
import csv
import os
import random
import numpy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from protgen.data import FAMILIES, ProteinDataset
from protgen.models.classifier_head import FamilyHead, position_mask
from protgen.models.transformer import Transformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PREFIXES_TO_REPORT = [0, 1, 2, 5, 10, 20, 30, 50, 75, 100]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_backbone(path: str):
    saved = torch.load(path, weights_only=True, map_location=DEVICE)
    # New checkpoints include a config; older ones contain just the weights.
    config, state = (
        (saved["config"], saved["state"])
        if "state" in saved
        else ({}, saved)
    )
    backbone = Transformer(**config).to(DEVICE)
    backbone.load_state_dict(state)
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    return backbone


def head_loss_and_logits(backbone, head, batch):
    x, _, labels, lengths = (tensor.to(DEVICE) for tensor in batch)
    with torch.no_grad():
        features = backbone.features(x)

    logits = head(features)
    mask = position_mask(lengths, x.shape[1])
    targets = labels[:, None].expand_as(mask)
    return logits, targets, mask


def train_one_epoch(backbone, head, loader, optimizer):
    head.train()
    total_loss = 0.0

    for batch in loader:
        logits, targets, mask = head_loss_and_logits(backbone, head, batch)
        loss = F.cross_entropy(logits[mask], targets[mask])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(backbone, head, loader):
    """Return average loss, accuracy, and statistics for each prefix position."""
    head.eval()
    max_positions = 129
    correct = torch.zeros(max_positions)
    count = torch.zeros(max_positions)
    nll = torch.zeros(max_positions)

    for batch in loader:
        logits, targets, mask = head_loss_and_logits(backbone, head, batch)
        token_nll = F.cross_entropy(
            logits.permute(0, 2, 1), targets, reduction="none"
        )
        hits = (logits.argmax(-1) == targets).float()
        sequence_length = mask.shape[1]
        correct[:sequence_length] += (hits * mask).sum(0).cpu()
        nll[:sequence_length] += (token_nll * mask).sum(0).cpu()
        count[:sequence_length] += mask.sum(0).cpu()

    overall_loss = (nll.sum() / count.sum()).item()
    overall_accuracy = (correct.sum() / count.sum()).item()
    per_position = {"correct": correct, "count": count, "nll": nll}
    return overall_loss, overall_accuracy, per_position


@torch.no_grad()
def complete_sequence_accuracy(backbone, head, loader):
    """Return accuracy and a confusion matrix for completed proteins."""
    head.eval()
    correct = 0
    total = 0
    confusion = torch.zeros(len(FAMILIES), len(FAMILIES), dtype=torch.long)

    for batch in loader:
        x, _, labels, lengths = (tensor.to(DEVICE) for tensor in batch)
        features = backbone.features(x)
        last_features = features[torch.arange(len(x)), lengths + 1]
        predictions = head(last_features).argmax(-1)
        correct += (predictions == labels).sum().item()
        total += len(labels)

        for true_label, predicted_label in zip(
            labels.tolist(), predictions.tolist()
        ):
            confusion[true_label, predicted_label] += 1

    return correct / total, confusion


def save_curve(per_position, path_csv, path_png, title):
    positions = torch.arange(len(per_position["count"]))
    keep = per_position["count"] > 50
    rows = []

    for position in positions[keep].tolist():
        n = per_position["count"][position].item()
        accuracy = per_position["correct"][position].item() / n
        mean_nll = per_position["nll"][position].item() / n
        rows.append((position, int(n), accuracy, mean_nll))

    with open(path_csv, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["prefix_length", "n", "accuracy", "nll"])
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot([row[0] for row in rows], [row[2] for row in rows], lw=1.5)
    ax.axhline(
        1 / len(FAMILIES), color="gray", ls="--", lw=1, label="chance (1/3)"
    )
    ax.set_xlabel("number of residues seen")
    ax.set_ylabel("family accuracy")
    ax.set_title(title)
    ax.set_ylim(0, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path_png, dpi=200)
    plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone",
        default="transformer_1dot5one_weights_1794778911.2550974.pt",
    )
    parser.add_argument("--out", default="checkpoints/family_head.pt")
    parser.add_argument("--results", default="results/classifier")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    checkpoint_dir = os.path.dirname(args.out)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(args.results, exist_ok=True)

    backbone = load_backbone(args.backbone)
    head = FamilyHead(backbone.config["d_model"]).to(DEVICE)
    parameter_count = sum(parameter.numel() for parameter in head.parameters())
    print(f"head parameters: {parameter_count:,} (backbone frozen)")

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

    optimizer = torch.optim.Adam(head.parameters(), lr=args.lr)
    best_loss = float("inf")
    best_state = None
    bad_epochs = 0
    history = []

    for epoch in range(args.max_epochs):
        train_loss = train_one_epoch(backbone, head, train_loader, optimizer)
        val_loss, val_accuracy, _ = evaluate(backbone, head, val_loader)
        history.append((epoch + 1, train_loss, val_loss, val_accuracy))
        print(
            f"epoch {epoch + 1}: train loss {train_loss:.4f}  "
            f"val loss {val_loss:.4f}  "
            f"val acc (all prefixes) {val_accuracy:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(head.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs > args.patience:
                print(f"Stopping after {epoch + 1} epochs.")
                break

    head.load_state_dict(best_state)
    torch.save(
        {"head": best_state, "backbone": args.backbone, "seed": args.seed},
        args.out,
    )

    history_path = os.path.join(args.results, "head_training_history.csv")
    with open(history_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_acc_all_prefixes"])
        writer.writerows(history)

    # Use validation results for selection and report test results at the end.
    for name, loader in (("val", val_loader), ("test", test_loader)):
        loss, accuracy, per_position = evaluate(backbone, head, loader)
        complete_accuracy, confusion = complete_sequence_accuracy(
            backbone, head, loader
        )
        csv_path = os.path.join(
            args.results, f"accuracy_by_prefix_{name}.csv"
        )
        png_path = os.path.join(
            args.results, f"accuracy_by_prefix_{name}.png"
        )
        rows = save_curve(
            per_position,
            csv_path,
            png_path,
            f"Noisy predictor, {name} set",
        )

        print(
            f"\n[{name}] loss over all prefixes {loss:.4f}, "
            f"accuracy over all prefixes {accuracy:.4f}, "
            f"accuracy on complete proteins {complete_accuracy:.4f}"
        )
        print(
            f"[{name}] confusion (rows = true {FAMILIES}, "
            f"columns = predicted):\n{confusion.numpy()}"
        )
        accuracy_by_prefix = {row[0]: row[2] for row in rows}
        reported = ", ".join(
            f"{position}: {accuracy_by_prefix[position]:.3f}"
            for position in PREFIXES_TO_REPORT
            if position in accuracy_by_prefix
        )
        print(f"[{name}] accuracy by number of residues seen: {reported}")


if __name__ == "__main__":
    main()

