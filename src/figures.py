import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import PASS_MARK, RESULTS
from src.models import BASELINES

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

MODEL_STYLE = {
    "logistic_regression": ("Logistic regression", BLUE, "o"),
    "random_forest": ("Random forest", ORANGE, "s"),
    "gradient_boosting": ("Gradient boosting", AQUA, "D"),
}
FEATURE_SET_LABELS = {
    "background": "Background only\n(main model)",
    "background_without_groups": "Background without\nsex, school, address",
    "background_absences": "Background\n+ absences",
    "background_absences_G1": "Background\n+ absences + G1",
    "background_absences_G1_G2": "Background\n+ absences + G1 + G2",
}
GROUP_LABELS = {
    ("sex", "F"): "Sex: female",
    ("sex", "M"): "Sex: male",
    ("school", "GP"): "School: GP",
    ("school", "MS"): "School: MS",
    ("address", "R"): "Address: rural",
    ("address", "U"): "Address: urban",
}


def new_axes(width, height, grid_axis):
    figure, axes = plt.subplots(figsize=(width, height), layout="constrained")
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.tick_params(length=0, colors=MUTED)
    axes.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    return figure, axes


def add_title(axes, text):
    axes.set_title(text, loc="left", color=INK, fontsize=12, pad=12)


def add_legend(axes, columns):
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=columns,
                frameon=False, labelcolor=INK)


def save(figure, name):
    figure.savefig(RESULTS / name, dpi=160, facecolor="white")
    plt.close(figure)


def draw_grades():
    grades = pd.read_csv(RESULTS / "grade_distribution.csv")
    failed = grades["G3"] < PASS_MARK
    figure, axes = new_axes(8, 4.2, "y")
    for part, label, color in [
        (grades[failed], "Failed", ORANGE), (grades[~failed], "Passed", BLUE),
    ]:
        axes.bar(part["G3"], part["students"], width=0.8, color=color,
                 label=f"{label} ({part['students'].sum()} students)")
    axes.set_xticks(range(0, 21, 2))
    axes.set_xlabel("Final grade G3", color=MUTED)
    axes.set_ylabel("Students", color=MUTED)
    add_title(axes, f"Final grades, with the pass mark at {PASS_MARK}")
    axes.legend(loc="upper left", frameon=False, labelcolor=INK)
    save(figure, "grade_distribution.png")


def draw_model_scores():
    scores = pd.read_csv(RESULTS / "cv_scores.csv")
    figure, axes = new_axes(8, 5.2, "x")
    positions = {name: i for i, name in enumerate(FEATURE_SET_LABELS)}
    for offset, (model, (label, color, marker)) in zip([-0.2, 0, 0.2], MODEL_STYLE.items()):
        part = scores[scores["model"] == model]
        axes.errorbar(
            part["macro_f1_mean"], part["feature_set"].map(positions) + offset,
            xerr=part["macro_f1_sd"], fmt=marker, color=color, markersize=8,
            elinewidth=2, label=label,
        )
    baseline = scores.loc[scores["model"].isin(BASELINES), "macro_f1_mean"].max()
    axes.axvline(baseline, color=MUTED, linewidth=1.5, linestyle="--", label="Best dummy model")
    axes.set_yticks(list(positions.values()), list(FEATURE_SET_LABELS.values()), color=INK)
    axes.invert_yaxis()
    axes.set_xlabel("Macro F1, mean and one standard deviation over 50 folds", color=MUTED)
    add_title(axes, "Cross-validated macro F1 by available information")
    add_legend(axes, 2)
    save(figure, "model_scores.png")


def draw_importance():
    top = pd.read_csv(RESULTS / "permutation_importance.csv").head(10)
    figure, axes = new_axes(8, 4.6, "x")
    axes.barh(top["feature"], top["macro_f1_drop_mean"], height=0.6, color=BLUE)
    axes.errorbar(top["macro_f1_drop_mean"], top["feature"], xerr=top["macro_f1_drop_sd"],
                  fmt="none", ecolor=INK, elinewidth=1.2)
    axes.axvline(0, color=MUTED, linewidth=1)
    axes.invert_yaxis()
    axes.tick_params(axis="y", colors=INK)
    axes.set_xlabel("Drop in macro F1 when shuffled, mean and one standard deviation "
                    "over 5 folds", color=MUTED)
    add_title(axes, "Ten features with the largest permutation importance")
    save(figure, "permutation_importance.png")


def draw_group_recall():
    table = pd.read_csv(RESULTS / "group_errors.csv")
    figure, axes = new_axes(8, 5, "x")
    positions = {key: i for i, key in enumerate(GROUP_LABELS)}
    styles = [("cross-validation", "Cross-validation", BLUE, "o", -0.14),
              ("test", "Test set", ORANGE, "s", 0.14)]
    for sample, label, color, marker, offset in styles:
        part = table[table["sample"] == sample]
        rows = [positions[key] + offset for key in zip(part["attribute"], part["group"])]
        recall = part["failure_recall"]
        axes.errorbar(
            recall, rows, xerr=[recall - part["recall_low"], part["recall_high"] - recall],
            fmt=marker, color=color, markersize=8, elinewidth=2, label=label,
        )
        for row, caught, failed in zip(rows, part["caught"], part["failed"]):
            axes.text(1.02, row, f"{caught} of {failed}", va="center", color=MUTED, fontsize=9)
    axes.set_yticks(list(positions.values()), list(GROUP_LABELS.values()), color=INK)
    axes.invert_yaxis()
    axes.set_xlim(0, 1)
    axes.set_xlabel("Failure recall with 95% Wilson interval", color=MUTED)
    add_title(axes, "Share of failing students caught in each group")
    add_legend(axes, 2)
    save(figure, "group_recall.png")


def run():
    draw_grades()
    draw_model_scores()
    draw_importance()
    draw_group_recall()
