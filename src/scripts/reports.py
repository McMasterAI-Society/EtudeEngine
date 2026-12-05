"""
TO RUN:

$env:PYTHONPATH = "src"
uv run python -m src.scripts.reports
"""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ==================== Settings: paths, orders, colours, feature list ====================
skills_path = Path("results/skills.csv")
metadata_path = Path("data/majeppa/metadata.csv")
batch_path = Path("data/alignment_batch/batch_summary.csv")
skipped_path = Path("data/alignment_batch/skipped.csv")
quality_path = Path("feature_output/feature_quality.csv")
catalog_path = Path("results/catalog.csv")
features_path = ("feature_output/performance_features.csv")
out_dir = Path("results/figures")

#colour_mapping = {"beginner":"#c6dbef", "intermediate": "#6baed6", "advanced": "#2171b5"}
colour_mapping = {"beginner":"#56B4E9", "intermediate": "#E69F00", "advanced": "#CC79A7"}


expertise_levels = ["child_beginner", "adult_beginner", "adult_intermediate",
                    "piano_teacher", "child_professional", "virtuoso"]

group_order = ["beginner", "intermediate", "advanced"]
feature_list = [
    "missing_note_rate",
    "extra_note_rate",
    "possible_wrong_note_rate",
    "timing_irregularity_beats",
    "tempo_instability_log",
    "chord_onset_spread_ms",
    "velocity_range_p5_p95",
    "dynamics_following_rho",
]
feature_category = {
    "missing_note_rate": "pitch",
    "extra_note_rate": "pitch",
    "possible_wrong_note_rate": "pitch",
    "timing_irregularity_beats": "timing",
    "tempo_instability_log": "timing",
    "chord_onset_spread_ms": "chord",
    "velocity_range_p5_p95": "dynamics",
    "dynamics_following_rho": "dynamics",
}
category_colours = {"pitch": "#0072B2", "timing": "#009E73", "chord": "#D55E00", "dynamics": "#5E3C99"}


# ==================== Loading ====================
def load_skills(path):
    skills = pd.read_csv(path)

    #make expertise levels categorical
    skills["expertise_level"] = pd.Categorical(
        skills["expertise_level"],
        categories=expertise_levels,
        ordered=True,
    )
    #make proficiency categorical
    skills["proficiency_group"] = pd.Categorical(
        skills["proficiency_group"],
        categories=group_order,
        ordered=True,
    )
    return skills

def load_features(path):
    features = pd.read_csv(path)
        #make proficiency categorical
    features["proficiency_group"] = pd.Categorical(
        features["proficiency_group"],
        categories=group_order,
        ordered=True,
    )
    return features


# ==================== Summary: compute the numbers, write summary.md ====================
def data_summary(batch, skipped, skills, catalog):
    """Counts for the 'what went in' section."""
    return {
        "pairs_total": len(batch) + len(skipped),
        "aligned": len(batch),
        "skipped_pairs": len(skipped),
        "with_theta": len(skills),
        "pieces_total": len(catalog),
        "pieces_psyllabus": int((catalog["source"] == "psyllabus").sum()),
        "pieces_model": int((catalog["source"] == "model").sum()),
    }


def data_summary_markdown(s):
    """The 'Data' section of summary.md, as text."""
    lines = [
        "## Data",
        "",
        "| | Count |",
        "|---|---|",
        f"| Score–performance pairs | {s['pairs_total']:,} |",
        f"| Aligned | {s['aligned']:,} |",
        f"| Skipped pairs (could not be aligned) | {s['skipped_pairs']:,} |",
        f"| Performances with a θ | {s['with_theta']:,} |",
        "",
    ]
    return "\n".join(lines)

def write_summary(text, out_dir):
    """Write summary.md into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.md"
    out_path.write_text(text, encoding="utf-8")
    print(f"saved {out_path}")

def spearman_with_group(skills, column):
    """Spearman rank correlation of a column with group order (beginner 0 < intermediate 1 < advanced 2)."""
    rows = skills[skills["proficiency_group"].notna() & skills[column].notna()]
    group_rank = rows["proficiency_group"].cat.codes      # 0, 1, 2 in group_order
    return group_rank.rank().corr(rows[column].rank())

def figure_summary(skills):
    """Rank correlations of d, q and theta with group order."""
    return {
        "spearman_theta_group": spearman_with_group(skills, "theta"),
        "spearman_quality_group": spearman_with_group(skills, "quality"),
        "spearman_difficulty_group": spearman_with_group(skills, "difficulty"),
    }


def figure_summary_markdown(s):
    """One section per figure, each with its image and its number."""
    lines = [
        "## Estimated skill θ by expertise level",
        "",
        "![](theta_by_expertise.png)",
        "",
        f"Spearman ρ(θ, group): {s['spearman_theta_group']:.3f}",
        "",
        "## Performance quality q by expertise level",
        "",
        "![](quality_by_expertise.png)",
        "",
        f"Spearman ρ(q, group): {s['spearman_quality_group']:.3f}",
        "",
        "## Piece difficulty d vs θ",
        "",
        "![](difficulty_vs_theta.png)",
        "",
        f"Spearman ρ(d, group): {s['spearman_difficulty_group']:.3f}",
        "",
        "## Feature validity",
        "",
        "![](feature_validity.png)",
        "",
        "![](feature_validity_by_group.png)",
        "",
    ]
    return "\n".join(lines)

def markdown_table(df):
    """A DataFrame as a markdown table (index becomes the first column)."""
    header = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for index, row in df.iterrows():
        cells = [str(int(v)) if isinstance(v, float) and v.is_integer() else str(v) for v in row]
        lines.append("| " + " | ".join([str(index)] + cells) + " |")
    return "\n".join(lines)


def piece_table(catalog):
    """Pieces per difficulty source, with their median and mean level."""
    table = catalog.groupby("source")["level"].agg(["count", "median", "mean"]).round(2)
    table.columns = ["pieces", "median level", "mean level"]
    return table


def group_table(skills):
    """n and median d, q, theta per proficiency group (should match anchor_demo)."""
    table = skills.groupby("proficiency_group", observed=True).agg(
        n=("theta", "size"),
        median_d=("difficulty", "median"),
        median_q=("quality", "median"),
        median_theta=("theta", "median"),
    ).round(3)
    table.columns = ["n", "median d", "median q", "median θ"]
    return table


def validity_table(features):
    """% of performances where each feature is valid (not blank), most usable first."""
    percent = (features[feature_list].notna().mean() * 100).round(1).sort_values(ascending=False)
    table = percent.to_frame("% valid")
    table.index.name = "feature"
    return table


# ==================== Figures: one function per figure ====================
def boxplot_theta_by_expertise(skills):
    counts = skills["expertise_level"].value_counts(sort=False)

    fig, axis = plt.subplots(figsize=(10,6))
    sns.boxplot(data=skills, x="expertise_level", y="theta", ax=axis, showfliers=False,hue="proficiency_group",palette=colour_mapping, dodge=False,whis=(5, 95), medianprops={"color": "black", "linewidth": 1.5})
    sns.stripplot(data=skills, x="expertise_level", y="theta", ax=axis, size=3, jitter=0.2, alpha=0.3, color="#333333")
    axis.tick_params(axis="both", labelsize=7) #make axis ticks smaller more readable
    labels = [f"{level}\nn={count}" for level, count in counts.items()]
    axis.set_xticks(range(len(labels)), labels)
    # one coloured square per group, in order
    handles = [Patch(facecolor=colour_mapping[g], edgecolor="black", label=g)
               for g in group_order]

    # plus one entry for the median line
    handles.append(Line2D([0], [0], color="black", linewidth=1.5, label="Median"))

    #axis labels
    axis.set_xlabel("Expertise level", fontsize=11)
    axis.set_ylabel("θ (estimated skill)", fontsize=11)
    axis.set_title("Estimated skill θ by expertise level", fontsize=13, loc="left")

    axis.legend(handles=handles, title="Proficiency Group",
          loc="upper right", bbox_to_anchor=(-0.09, 1), frameon=False)

    axis.text(-0.09, 0.62,
          "How to read this plot\n"
          "Box: middle 50%\n"
          "Line: median\n"
          "Whiskers: 5th–95th pct\n"
          "Dots: performances",
          transform=axis.transAxes, ha="right", va="top", multialignment="left", fontsize=7,
          bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="lightgray"))

    fig.tight_layout()
    return fig

def boxplot_quality_by_expertise(skills):
    counts = skills["expertise_level"].value_counts(sort=False)

    fig, axis = plt.subplots(figsize=(10,6))
    sns.boxplot(data=skills, x="expertise_level", y="quality", ax=axis, showfliers=False,hue="proficiency_group",palette=colour_mapping, dodge=False, whis=(5, 95), medianprops={"color": "black", "linewidth": 1.5})
    sns.stripplot(data=skills, x="expertise_level", y="quality", ax=axis, size=3, jitter=0.2, alpha=0.3, color="#333333")
    axis.tick_params(axis="both", labelsize=7) #make axis ticks smaller more readable
    labels = [f"{level}\nn={count}" for level, count in counts.items()]
    axis.set_xticks(range(len(labels)), labels)
    axis.set_ylim(-0.05, 1.05)
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
    # one coloured square per group, in order
    handles = [Patch(facecolor=colour_mapping[g], edgecolor="black", label=g)
               for g in group_order]

    # plus one entry for the median line
    handles.append(Line2D([0], [0], color="black", linewidth=1.5, label="Median"))

    axis.legend(handles=handles, title="Proficiency Group",
              loc="upper right", bbox_to_anchor=(-0.09, 1), frameon=False)

    axis.text(-0.09, 0.62,
              "How to read this plot\n"
              "Box: middle 50%\n"
              "Line: median\n"
              "Whiskers: 5th–95th pct\n"
              "Dots: performances\n"
              "q: percentile vs others\n"
              "on the same piece\n"
              "q = 0.5: average for piece",
              transform=axis.transAxes, ha="right", va="top", multialignment="left", fontsize=7,
              bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="lightgray"))

    #axis labels
    axis.set_xlabel("Expertise level", fontsize=11)
    axis.set_ylabel("q (performance quality)", fontsize=11)
    axis.set_title("Performance quality q by expertise level", fontsize=13, loc="left")

    fig.tight_layout()
    return fig

def plot_difficulty_vs_theta(skills):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharex=True, sharey=True, layout="constrained")

    for group, axis in zip(group_order, axes):
        group_rows = skills[skills["proficiency_group"] == group]
        sns.scatterplot(data=group_rows, x="difficulty", y="theta", ax=axis,
                        color=colour_mapping[group], s=25, alpha=0.6, linewidth=0)
        axis.axline((0, 0), slope=1, color="dimgray", linestyle="--", linewidth=1)
        axis.set_title(f"{group} (n={len(group_rows)})", fontsize=11)
        axis.set_aspect("equal")
        axis.set_xlabel("Piece difficulty d", fontsize=10)
    axis.set_xticks(range(0, 11))
    axis.set_yticks(range(0, 11))

    axes[0].set_ylabel("θ (estimated skill)", fontsize=10)
    fig.suptitle("Piece difficulty d vs estimated skill θ, by proficiency group", fontsize=13)
    fig.get_layout_engine().set(w_pad=0.2, h_pad=0.2)
    return fig

def plot_feature_validity_bars(features):
    valid_counts = features[feature_list].notna().sum()    # valid per feature
    total = len(features)                                  # number of performances
    valid_percent = valid_counts / total * 100

    # sort smallest first: barh draws the first bar at the bottom, so the most usable feature ends up on top
    valid_percent = valid_percent.sort_values()
    valid_counts = valid_counts[valid_percent.index]

    fig, axis = plt.subplots(figsize=(8, 5))
    bar_colours = [category_colours[feature_category[f]] for f in valid_percent.index]
    axis.barh(valid_percent.index, valid_percent.values, color=bar_colours)

    # legend: one square per category
    handles = [Patch(facecolor=colour, label=category) for category, colour in category_colours.items()]
    axis.legend(handles=handles, title="Feature type", loc="lower right", fontsize=8, title_fontsize=9)

    # label each bar with its percentage and count
    for i, (percent, count) in enumerate(zip(valid_percent, valid_counts)):
        axis.text(percent + 1, i, f"{percent:.1f}% ({count:,} / {total:,})", va="center", fontsize=8)

    axis.set_xlim(0, 125)
    axis.set_xticks(range(0, 101, 20))
    axis.tick_params(axis="both", labelsize=8)
    axis.set_xlabel("% of performances where the feature is valid", fontsize=10)
    axis.set_title("How often each feature could be measured reliably", fontsize=13, loc="left")

    fig.tight_layout()
    return fig

def plot_feature_validity_by_group(features):
    valid = features[feature_list].notna()                       # True where the feature has a value
    percent_by_group = valid.groupby(features["proficiency_group"], observed=True).mean() * 100
    overall_percent = valid.mean() * 100
    feature_order = overall_percent.sort_values().index
    percent_by_group = percent_by_group[feature_order]
    fig, axis = plt.subplots(figsize=(8, 5))
    y_positions = range(len(feature_order))

    # faint guide line along each row
    for y in y_positions:
        axis.axhline(y, color="lightgray", linewidth=0.8, zorder=0)

    # one set of dots per group
    for group in group_order:
        axis.scatter(percent_by_group.loc[group], y_positions,
                     color=colour_mapping[group], s=100, edgecolor="white", linewidth=0.5,
                     label=group, zorder=2)

    # feature names on the y-axis
    axis.set_yticks(y_positions, feature_order)

    axis.set_xlim(45, 102)
    axis.tick_params(axis="both", labelsize=8)
    axis.set_xlabel("% of performances where the feature is valid", fontsize=10)
    axis.set_title("Feature validity by proficiency group", fontsize=13, loc="left")
    axis.legend(title="Proficiency Group", loc="lower right", fontsize=8, title_fontsize=9)

    fig.tight_layout()
    return fig


# ==================== Saving ====================
def save_figure(fig, out_dir, filename):
    """Save fig as a PNG in out_dir (created if missing) and close it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


# ==================== main ====================
def main():
    parser = argparse.ArgumentParser(description="Draw the results figures into results/figures/.")
    parser.add_argument("--out", type=Path, default=out_dir, help="folder to write the PNGs to")
    parser.add_argument("--show", action="store_true", help="also open the figures in a window")
    args = parser.parse_args()

    skills = load_skills(skills_path)
    features = load_features(features_path)
    figures = {
        "theta_by_expertise.png": boxplot_theta_by_expertise(skills),
        "difficulty_vs_theta.png": plot_difficulty_vs_theta(skills),
        "quality_by_expertise.png": boxplot_quality_by_expertise(skills),
        "feature_validity.png": plot_feature_validity_bars(features),
        "feature_validity_by_group.png": plot_feature_validity_by_group(features),
    }

    if args.show:
        plt.show()
    for filename, fig in figures.items():
        save_figure(fig, args.out, filename)

    summary = data_summary(pd.read_csv(batch_path), pd.read_csv(skipped_path), skills, pd.read_csv(catalog_path))
    catalog = pd.read_csv(catalog_path)
    text = ("# Results summary\n\n"
            + data_summary_markdown(summary)
            + "\n" + markdown_table(piece_table(catalog)) + "\n\n"
            + "## Per group\n\n" + markdown_table(group_table(skills)) + "\n\n"
            + figure_summary_markdown(figure_summary(skills))
            + "\n" + markdown_table(validity_table(features)) + "\n")
    write_summary(text, args.out)


if __name__ == "__main__":
    main()