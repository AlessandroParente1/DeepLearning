# we create more figures than are used in the report, so that we can explore the data and pick the best ones.

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = os.environ.get("REPORT_FIG_DIR", "report/figures")

BLUE, ORANGE, GREEN, GREY, BLACK = "#0072B2", "#E69F00", "#009E73", "#888888", "#222222"

# Reference values shared by several figures.
REAL_IDENTITY = 0.70      # median nearest identity of real proteins
SHUFFLED_IDENTITY = 0.25  # same, for shuffled sequences
CHANCE = 1 / 3            # three protein families
STRENGTH_TICKS = [0, 0.5, 1, 2, 4, 8, 16]

# Plot style of the two guidance methods.
CG = dict(label=r"classifier guidance ($\gamma$)", color=BLUE, marker="o")
CFG = dict(label=r"classifier-free guidance ($w$)", color=ORANGE, marker="s")

plt.rcParams.update({
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#555555",
    "axes.titlesize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

# model, validation loss, test loss, parameters
LOSSES = [
    ("Uniform guess (21 tokens)", 3.0445, 3.0445, 0),
    ("MLP, context 3", 2.3597, 2.3534, 11_927),
    ("MLP, context 32", 1.6639, 1.6521, 113_815),
    ("Transformer small_a", 1.6607, 1.6857, 419_223),
    ("Transformer small_b", 1.5024, 1.5095, 3_204_375),
    ("Transformer big", 1.5132, 1.5089, 19_000_000),
]


# ---------- helpers ----------

def save(fig, name, rect=None):
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout(rect=rect)
    path = f"{OUT}/{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def save_table(table, name, index=False):
    table.to_csv(f"{OUT}/{name}.csv", index=index)


def std_err(values):
    return values.std() / len(values) ** 0.5


def strength_axis(ax):
    """Symlog x axis for guidance strengths 0 to 16."""
    ax.set_xscale("symlog", linthresh=0.5)
    ax.set_xticks(STRENGTH_TICKS, [f"{t:g}" for t in STRENGTH_TICKS])
    ax.minorticks_off()
    ax.set_xlabel("guidance strength")


def by_method(cg, cfg):
    """Stack the classifier-guidance and classifier-free results into one table."""
    return pd.concat([
        cg.assign(method="classifier guidance"),
        cfg.assign(method="classifier-free guidance"),
    ])


# ---------- figures ----------

def fig1_loss_comparison():
    table = pd.DataFrame(LOSSES, columns=["model", "val_loss", "test_loss", "parameters"])
    rows = table[::-1]  # barh draws bottom-up, so reverse to keep the list order top-down
    colours = [
        GREY if "Uniform" in m else ORANGE if "MLP" in m else BLUE
        for m in rows["model"]
    ]

    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.barh(list(rows["model"]), list(rows["test_loss"]), color=colours, height=0.6)
    for y, value in enumerate(rows["test_loss"]):
        ax.text(value + 0.03, y, f"{value:.2f}", va="center", color=BLACK)
    ax.set_xlabel("test loss (lower is better)")
    ax.set_xlim(0, 3.5)
    save(fig, "fig1_loss_comparison")
    save_table(table, "table_losses")


def fig2_training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.2), sharey=True)
    for ax, (name, params) in zip(axes, [("small_a", "0.4M"), ("small_b", "3.2M")]):
        history = pd.read_csv(f"results/lm/{name}_history.csv")
        history = history[history["epoch"] != "test"].astype(
            {"epoch": int, "train_loss": float, "val_loss": float}
        )
        ax.plot(history["epoch"], history["train_loss"], color=BLUE, label="train")
        ax.plot(history["epoch"], history["val_loss"], color=ORANGE, label="validation")
        best = history.loc[history["val_loss"].idxmin()]
        ax.scatter([best["epoch"]], [best["val_loss"]], color=ORANGE, s=14, zorder=3)
        ax.set_title(f"{name} ({params} params)")
        ax.set_xlabel("epoch")

    axes[0].set_ylabel("loss")
    axes[0].legend(frameon=False)
    save(fig, "fig2_training_curves")


def fig3_novelty_vs_plddt():
    # label, results folder, colour, label offset in points
    sample_sets = [
        ("MLP ctx 3", "mlp_data_01_sample", ORANGE, (-6, -3)),
        ("MLP ctx 32 (inferred)", "mlp_data_02_sample", ORANGE, (6, 3)),
        ("Transformer T=1", "transformer_data_01_sample", BLUE, (-6, -3)),
        ("Transformer T=2", "transformer_data_02_temperature_sample", BLUE, (6, 5)),
        ("Transformer T=0.5", "transformer_data_03_templow_samples", BLUE, (-6, 4)),
    ]

    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.axvline(REAL_IDENTITY, color=GREEN, lw=1, ls="--")
    ax.axvline(SHUFFLED_IDENTITY, color=GREY, lw=1, ls="--")
    ax.text(0.71, 36, "real proteins\n(0.70)", color=GREEN, fontsize=7, va="bottom")
    ax.text(0.26, 36, "shuffled\n(0.25)", color=GREY, fontsize=7, va="bottom")

    rows = []
    for label, folder, colour, offset in sample_sets:
        summary = pd.read_csv(f"results/eval/{folder}/summary.csv").iloc[0]
        x, y = summary["nearest_identity_median"], summary["mean_plddt"]
        ax.scatter(x, y, color=colour, s=28, edgecolor="white", zorder=3)
        ax.annotate(
            label, (x, y), textcoords="offset points", xytext=offset,
            fontsize=7, color=BLACK, ha="left" if offset[0] > 0 else "right",
        )
        rows.append({"set": label, **summary.to_dict()})

    ax.set_xlim(0.1, 1.05)
    ax.set_ylim(35, 100)
    ax.set_xlabel("nearest identity to training set (median)")
    ax.set_ylabel("ESMFold pLDDT (mean)")
    save(fig, "fig3_novelty_vs_plddt")
    save_table(pd.DataFrame(rows), "table_samples")


def fig4_predictor_by_prefix():
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for folder, label, colour in [
        ("classifier", "head on big transformer", BLUE),
        ("classifier_small_b", "head on small_b", ORANGE),
    ]:
        data = pd.read_csv(f"results/{folder}/accuracy_by_prefix_test.csv")
        ax.plot(data["prefix_length"], data["accuracy"], color=colour, label=label, lw=1.4)

    ax.axhline(CHANCE, color=GREY, ls="--", lw=1)
    ax.text(100, 0.35, "chance", color=GREY, fontsize=7, ha="right")
    ax.set_xlabel("residues of the protein seen so far")
    ax.set_ylabel("family accuracy (test)")
    ax.set_ylim(0.25, 1.02)
    ax.legend(frameon=False, loc="center right")
    save(fig, "fig4_predictor_by_prefix")


def fig5_guidance_vs_gamma():
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    tables = []
    for tag, label, colour in [
        ("guided_HU", "big transformer", BLUE),
        ("guided_small_b_HU", "small_b", ORANGE),
    ]:
        data = pd.read_csv(f"results/sequences/{tag}_family_check.csv")
        x = range(len(data))  # evenly spaced; the real gamma values go on the tick labels
        ax.plot(x, data["head_says_target"], color=colour, marker="o", ms=4, lw=1.4,
                label=f"{label}: guiding head")
        ax.plot(x, data["neighbour_is_target"], color=colour, marker="s", ms=4, lw=1.2,
                ls="--", label=f"{label}: nearest training protein")
        ax.set_xticks(list(x), [f"{g:g}" for g in data["gamma"]])
        tables.append(data.assign(backbone=label))

    ax.axhline(CHANCE, color=GREY, ls=":", lw=1)
    ax.set_xlabel(r"guidance strength $\gamma$")
    ax.set_ylabel("share of samples that are HU")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=6.5, loc="center right", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig5_guidance_vs_gamma")
    save_table(pd.concat(tables), "table_guidance")


def fig6_cg_vs_cfg():
    """Classifier guidance vs classifier-free guidance on three panels."""
    cg_path = "results/sequences/guided_small_b_HU_n256_family_check.csv"
    if not os.path.exists(cg_path):
        cg_path = "results/sequences/guided_small_b_HU_family_check.csv"
    cg = pd.read_csv(cg_path).rename(columns={"gamma": "strength"})
    cfg = pd.read_csv("results/sequences/cfg_small_b_HU_n256_family_check.csv")
    real_length = pd.read_csv("results/sequences/control_real.csv")["sequence"].str.len().mean()

    panels = [
        ("neighbour_is_target", "share of samples that are HU"),
        ("median_nearest_identity", "nearest identity to training set"),
        ("mean_length", "mean length (residues)"),
    ]

    with plt.rc_context({"font.size": 9, "axes.titlesize": 9}):
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))
        for ax, (column, ylabel) in zip(axes, panels):
            for frame, style in [(cg, CG), (cfg, CFG)]:
                ax.plot(frame["strength"], frame[column], ms=4, lw=1.4, **style)
            strength_axis(ax)
            ax.set_ylabel(ylabel)

        share, identity, length = axes
        share.axhline(CHANCE, color=GREY, ls=":", lw=1)
        share.set_ylim(0, 1.05)

        identity.axhline(REAL_IDENTITY, color=GREEN, ls="--", lw=1)
        identity.axhline(SHUFFLED_IDENTITY, color=GREY, ls="--", lw=1)
        identity.text(0.2, 0.68, "real proteins", color=GREEN, fontsize=8, va="top")
        identity.text(0.2, 0.27, "shuffled", color=GREY, fontsize=8, va="bottom")
        identity.set_ylim(0, 1)

        length.axhline(real_length, color=GREEN, ls="--", lw=1)
        length.text(0.2, real_length + 2, "real proteins", color=GREEN, fontsize=8, va="bottom")
        length.set_ylim(0, 118)

        fig.legend(*share.get_legend_handles_labels(), frameon=False, fontsize=9,
                   loc="upper center", ncol=2)
        save(fig, "fig6_cg_vs_cfg", rect=(0, 0, 1, 0.9))

    save_table(by_method(cg, cfg), "table_cg_vs_cfg")


# ---------- figures 7 and 8: structure scores (ESMFold) ----------

def load_structure_results(eval_name, family_check_name):
    """Per-sample pLDDT joined with the family check, summarised per guidance strength.

    The two files hold the same samples in the same order; the family check may hold
    more samples per setting, so it is cut to match.
    """
    folded = pd.read_csv(f"results/eval/{eval_name}/eval.csv")
    family = pd.read_csv(f"results/sequences/{family_check_name}_family_check_per_sample.csv")
    per_setting = len(folded) // folded["setting"].nunique()
    family = family.groupby("setting", sort=False).head(per_setting).reset_index(drop=True)

    assert len(folded) == len(family) and (
        folded["sequence"].values == family["sequence"].values
    ).all(), "sample order differs"

    folded["neighbour_is_target"] = family["neighbour_is_target"].values
    folded["strength"] = folded["gamma"] if "gamma" in folded else folded["w"]

    grouped = folded.groupby("strength", sort=True)
    counts = grouped.size()
    return pd.DataFrame({
        "n": counts,
        "mean_plddt": grouped["mean_plddt"].mean(),
        "se": grouped["mean_plddt"].std() / counts**0.5,
        "share_below_70": grouped["mean_plddt"].apply(lambda s: (s < 70).mean()),
        "share_HU": grouped["neighbour_is_target"].mean(),
        "median_identity": grouped["nearest_identity"].median(),
    })


def fig7_and_8_structure():
    cg = load_structure_results("guided_small_b_HU_n256_f256", "guided_small_b_HU_n256")
    cfg = load_structure_results("cfg_small_b_HU_n256_f256", "cfg_small_b_HU_n256")
    real = pd.read_csv("results/eval/control_real_f256/eval.csv")["mean_plddt"]
    shuffled = pd.read_csv("results/eval/control_shuffled_f256/eval.csv")["mean_plddt"]

    # Figure 7: pLDDT against guidance strength, with the two controls as bands.
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for frame, style in [(cg, CG), (cfg, CFG)]:
        ax.errorbar(frame.index, frame["mean_plddt"], yerr=frame["se"],
                    ms=4, lw=1.4, capsize=2, **style)
    for values, name, colour, text_y in [
        (real, "real proteins", GREEN, 93),
        (shuffled, "shuffled", GREY, 43),
    ]:
        mean, se = values.mean(), std_err(values)
        ax.axhline(mean, color=colour, ls="--", lw=1)
        ax.axhspan(mean - se, mean + se, color=colour, alpha=0.2, lw=0)
        ax.text(0.2, text_y, name, color=colour, fontsize=7, va="center")
    strength_axis(ax)
    ax.set_ylim(30, 100)
    ax.set_ylabel("ESMFold pLDDT (mean, 256 per point)")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.45))
    save(fig, "fig7_plddt_vs_strength")

    # Figure 8: share of HU samples against pLDDT (the trade-off).
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for frame, style in [(cg, CG), (cfg, CFG)]:
        ax.errorbar(frame["share_HU"], frame["mean_plddt"], yerr=frame["se"],
                    ms=4, lw=0.8, capsize=2, **style)

    def note(text, xy, xytext):
        ax.annotate(text, xy, xytext=xytext, fontsize=7, color=BLACK, ha="center",
                    va="center", arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6))

    def point(frame, strength):
        return frame.loc[strength, "share_HU"], frame.loc[strength, "mean_plddt"]

    note(r"$\gamma=0$", point(cg, 0), (0.36, 82))
    note(r"$\gamma=1,\,8$", (0.975, 86.9), (0.74, 83))  # points placed by hand: they overlap
    note(r"$\gamma\geq 2$, $w\leq 4$", (0.998, 91.2), (0.80, 96))
    note(r"$w=8$", point(cfg, 8), (0.90, 80.5))
    note(r"$w=16$", point(cfg, 16), (0.90, 67))
    ax.axhline(real.mean(), color=GREEN, ls="--", lw=1)
    ax.text(0.31, real.mean() + 1.5, "real proteins", color=GREEN, fontsize=7)
    ax.set_xlabel("share of samples that are HU")
    ax.set_ylabel("ESMFold pLDDT (mean)")
    ax.set_ylim(60, 100)
    ax.set_xlim(0.28, 1.04)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    save(fig, "fig8_family_vs_structure")

    save_table(by_method(cg, cfg).rename_axis("strength"), "table_plddt", index=True)
    save_table(pd.DataFrame({
        "set": ["real proteins", "shuffled"],
        "mean_plddt": [real.mean(), shuffled.mean()],
        "se": [std_err(real), std_err(shuffled)],
        "n": [len(real), len(shuffled)],
    }), "table_plddt_controls")


if __name__ == "__main__":
    fig1_loss_comparison()
    fig2_training_curves()
    fig3_novelty_vs_plddt()
    fig4_predictor_by_prefix()
    fig5_guidance_vs_gamma()
    fig6_cg_vs_cfg()
    fig7_and_8_structure()
