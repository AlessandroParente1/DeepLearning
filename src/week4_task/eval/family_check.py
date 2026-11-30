# we check sample families using their nearest training sequence.
# The nearest training sequence gives an independent check of the family head used for guidance
# and is a good way to validate the results istead of only trusting the classifier.

import argparse

import pandas as pd

from protgen.metrics.sequences import NearestFinder, is_valid


def first_present(table, *names):
    """Return the first column name that exists (the two generation scripts differ)."""
    return next(name for name in names if name in table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", required=True,
                        help="CSV with sequence, target and setting columns")
    parser.add_argument("--reference", default="data/train.csv")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    samples = pd.read_csv(args.samples)
    reference = pd.read_csv(args.reference)
    finder = NearestFinder(reference["sequence"].tolist())

    # Family and identity of each sample's nearest training sequence (none if invalid).
    families, identities = [], []
    for sequence in samples["sequence"]:
        if is_valid(sequence):
            index, identity = finder.nearest(sequence)
            families.append(reference["family"].iloc[index])
            identities.append(identity)
        else:
            families.append(None)
            identities.append(float("nan"))

    samples["neighbour_family"] = families
    samples["nearest_identity"] = identities
    samples["neighbour_is_target"] = samples["neighbour_family"] == samples["target"]

    strength = first_present(samples, "w", "gamma")
    verdict = first_present(samples, "predicted_by_judge", "predicted_by_guiding_head")

    summary = samples.groupby("setting", sort=False).agg(
        strength=(strength, "first"),
        n=("sequence", "size"),
        head_says_target=(verdict, "mean"),
        neighbour_is_target=("neighbour_is_target", "mean"),
        median_nearest_identity=("nearest_identity", "median"),
        mean_length=("sequence", lambda s: s.str.len().mean()),
        unique=("sequence", lambda s: s.nunique() / len(s)),
    )
    print(summary.round(3).to_string())

    out = args.out or args.samples.removesuffix(".csv") + "_family_check.csv"
    summary.to_csv(out)
    samples.to_csv(out.removesuffix(".csv") + "_per_sample.csv", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
