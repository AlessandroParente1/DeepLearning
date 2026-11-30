# Classifier-free guidance generation of sequences with selected settings. 
import argparse
import csv
import os

import torch
import torch.nn.functional as F

from protgen.data import FAMILY_TO_INDEX, MAX_DATA_LENGTH
from protgen.models.classifier_head import FamilyHead
from generate_guided import (
    BOS,
    CANDIDATES,
    EOS,
    INDEX_TO_TOKEN,
    PAD,
    predicted_family,
)
from train_classifier_head import DEVICE, load_backbone, set_seed


@torch.no_grad()
def generate_batch(model, target, weight, batch_size, temperature, generator):
    candidates = CANDIDATES.to(DEVICE)  # EOS and the 20 amino acids

    # The first half uses the target label, the second half uses the null label.
    labels = torch.cat(
        [
            torch.full((batch_size,), target, device=DEVICE),
            torch.full((batch_size,), model.num_labels, device=DEVICE),
        ]
    )

    tokens = torch.full(
        (batch_size, MAX_DATA_LENGTH), PAD, dtype=torch.long, device=DEVICE
    )
    tokens[:, 0] = BOS
    finished = torch.zeros(batch_size, dtype=torch.bool, device=DEVICE)

    for position in range(MAX_DATA_LENGTH - 1):
        prefix = tokens[:, : position + 1]
        logits = model(prefix.repeat(2, 1), labels)[:, position][:, candidates]
        conditional, unconditional = logits.chunk(2)

        conditional = F.log_softmax(conditional / temperature, dim=-1)
        unconditional = F.log_softmax(unconditional / temperature, dim=-1)
        scores = (1 + weight) * conditional - weight * unconditional

        if position == MAX_DATA_LENGTH - 2:
            scores[:, 1:] = float("-inf")

        choice = torch.multinomial(
            F.softmax(scores, dim=-1), 1, generator=generator
        ).squeeze(1)
        next_token = candidates[choice]
        next_token = torch.where(finished, torch.full_like(choice, PAD), next_token)
        tokens[:, position + 1] = next_token
        finished |= next_token == EOS

        if finished.all():
            break

    sequences = []
    for row in tokens.tolist():
        residues = []
        for token in row[1:]:
            if token == EOS or token == PAD:
                break
            residues.append(INDEX_TO_TOKEN[token])
        sequences.append("".join(residues))

    return sequences, tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="checkpoints/small_b_cfg.pt",
        help="conditional transformer checkpoint",
    )
    parser.add_argument(
        "--judge-head",
        default="checkpoints/family_head_small_b.pt",
        help="family head used to evaluate the samples",
    )
    parser.add_argument("--target", default="HU", choices=list(FAMILY_TO_INDEX))
    parser.add_argument("--ws", type=float, nargs="+", default=[0, 0.5, 1, 2, 4])
    parser.add_argument("--n", type=int, default=64, help="sequences per weight")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--out",
        default=None,
        help="output CSV (default: results/sequences/cfg_<target>.csv)",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    generator = torch.Generator(device=DEVICE).manual_seed(args.seed)
    model = load_backbone(args.model)
    assert model.num_labels > 0, (
        f"{args.model} is not conditional; train it with --conditional"
    )

    checkpoint = torch.load(
        args.judge_head, weights_only=True, map_location=DEVICE
    )
    judge_backbone = load_backbone(checkpoint["backbone"])
    judge_head = FamilyHead(judge_backbone.config["d_model"]).to(DEVICE)
    judge_head.load_state_dict(checkpoint["head"])
    judge_head.eval()

    target = FAMILY_TO_INDEX[args.target]
    out = args.out or f"results/sequences/cfg_{args.target}.csv"
    output_dir = os.path.dirname(out)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    rows = []
    for weight in args.ws:
        sequences = []
        verdicts = []

        for start in range(0, args.n, args.batch_size):
            batch_size = min(args.batch_size, args.n - start)
            batch_sequences, tokens = generate_batch(
                model, target, weight, batch_size, args.temperature, generator
            )
            sequences.extend(batch_sequences)
            verdicts.extend(
                predicted_family(judge_backbone, judge_head, tokens).tolist()
            )

        family_share = sum(v == target for v in verdicts) / len(verdicts)
        mean_length = sum(map(len, sequences)) / len(sequences)
        print(
            f"w {weight:>5}: judge says {args.target} for {family_share:.2%}, "
            f"mean length {mean_length:.1f}, "
            f"unique {len(set(sequences))}/{len(sequences)}"
        )

        for sequence, verdict in zip(sequences, verdicts):
            rows.append(
                {
                    "setting": f"{args.target}_w{weight:g}",
                    "w": weight,
                    "target": args.target,
                    "predicted_by_judge": verdict == target,
                    "sequence": sequence,
                }
            )

    with open(out, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} sequences to {out}")


if __name__ == "__main__":
    main()
