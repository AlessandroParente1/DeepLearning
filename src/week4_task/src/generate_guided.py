# At each step, the transformer evaluates 21 possible next tokens (20 amino acids and EOS), and the family head scores them.
# The guidance weight controls how much those scores affect sampling.
import argparse
import csv
import os

import torch
import torch.nn.functional as F

from protgen.data import (
    ALL_TOKENS,
    FAMILY_TO_INDEX,
    MAX_DATA_LENGTH,
    VOCABULARY,
    ProteinDataset,
)
from protgen.models.classifier_head import FamilyHead
from train_classifier_head import DEVICE, load_backbone, set_seed

EOS = VOCABULARY["<EOS>"]
PAD = VOCABULARY["<PAD>"]
BOS = VOCABULARY["<BOS>"]
INDEX_TO_TOKEN = {index: token for token, index in VOCABULARY.items()}
CANDIDATES = torch.tensor([EOS] + [VOCABULARY[aa] for aa in ALL_TOKENS[3:]])


@torch.no_grad()
def generate_batch(backbone, head, target, gamma, batch_size, temperature, generator):
    candidates = CANDIDATES.to(DEVICE)
    num_candidates = len(candidates)
    tokens = torch.full(
        (batch_size, MAX_DATA_LENGTH), PAD, dtype=torch.long, device=DEVICE
    )
    tokens[:, 0] = BOS
    finished = torch.zeros(batch_size, dtype=torch.bool, device=DEVICE)

    for position in range(MAX_DATA_LENGTH - 1):
        prefix = tokens[:, : position + 1]
        copies = prefix[:, None, :].expand(
            batch_size, num_candidates, position + 1
        )
        candidates_at_position = candidates.view(1, -1, 1).expand(
            batch_size, -1, 1
        )
        trial_sequences = torch.cat([copies, candidates_at_position], dim=2)

        features = backbone.features(
            trial_sequences.reshape(batch_size * num_candidates, position + 2)
        )
        features = features.view(batch_size, num_candidates, position + 2, -1)

        # The next-token scores only depend on the prefix, so one copy is enough.
        next_token_logits = backbone.to_logits(features[:, 0, position])[:, candidates]
        scores = F.log_softmax(next_token_logits / temperature, dim=-1)

        if gamma != 0:
            family_scores = F.log_softmax(
                head(features[:, :, position + 1]), dim=-1
            )[..., target]
            scores = scores + gamma * family_scores

        if position == MAX_DATA_LENGTH - 2:
            scores[:, 1:] = float("-inf")

        choice = torch.multinomial(
            F.softmax(scores, dim=-1), 1, generator=generator
        ).squeeze(1)
        next_token = candidates[choice]
        next_token = torch.where(
            finished, torch.full_like(choice, PAD), next_token
        )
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


@torch.no_grad()
def predicted_family(backbone, head, tokens):
    """Return predictions from the guiding head; this score can be optimistic."""
    end_positions = (tokens == EOS).float().argmax(1)
    features = backbone.features(tokens)
    last_features = features[torch.arange(len(tokens)), end_positions]
    return head(last_features).argmax(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="HU", choices=list(FAMILY_TO_INDEX))
    parser.add_argument(
        "--gammas", type=float, nargs="+", default=[0, 1, 2, 4, 8]
    )
    parser.add_argument("--n", type=int, default=64, help="sequences per gamma")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--head", default="checkpoints/family_head.pt")
    parser.add_argument(
        "--out",
        default=None,
        help="output CSV (default: results/sequences/guided_<target>.csv)",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    generator = torch.Generator(device=DEVICE).manual_seed(args.seed)
    checkpoint = torch.load(args.head, weights_only=True, map_location=DEVICE)
    backbone = load_backbone(checkpoint["backbone"])
    head = FamilyHead(backbone.config["d_model"]).to(DEVICE)
    head.load_state_dict(checkpoint["head"])
    head.eval()
    target = FAMILY_TO_INDEX[args.target]

    out = args.out or f"results/sequences/guided_{args.target}.csv"
    output_dir = os.path.dirname(out)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    rows = []
    for gamma in args.gammas:
        sequences = []
        verdicts = []

        for start in range(0, args.n, args.batch_size):
            batch_size = min(args.batch_size, args.n - start)
            batch_sequences, tokens = generate_batch(
                backbone,
                head,
                target,
                gamma,
                batch_size,
                args.temperature,
                generator,
            )
            sequences.extend(batch_sequences)
            verdicts.extend(predicted_family(backbone, head, tokens).tolist())

        family_share = sum(value == target for value in verdicts) / len(verdicts)
        mean_length = sum(map(len, sequences)) / len(sequences)
        print(
            f"gamma {gamma:>5}: head says {args.target} for {family_share:.2%}, "
            f"mean length {mean_length:.1f}, "
            f"unique {len(set(sequences))}/{len(sequences)}"
        )

        for sequence, verdict in zip(sequences, verdicts):
            rows.append(
                {
                    "setting": f"{args.target}_gamma{gamma:g}",
                    "gamma": gamma,
                    "target": args.target,
                    "predicted_by_guiding_head": verdict == target,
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

