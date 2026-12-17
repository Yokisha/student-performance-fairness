from string import Template

import pandas as pd

from src.config import (
    FOLDS, GROUPS, MAIN_FEATURE_SET, MIN_FAILURES_PER_GROUP, PASS_MARK, REPEATS,
    RESULTS, ROOT, SEED, TEST_SHARE,
)
from src.experiments import choose_model
from src.features import FEATURE_SETS
from src.figures import FEATURE_SET_LABELS
from src.models import make_estimators

TEMPLATE = ROOT / "README.template.md"
README = ROOT / "README.md"


def readable(name):
    return name.replace("_", " ")


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def spread(row, metric):
    return f"{row[f'{metric}_mean']:.3f} ± {row[f'{metric}_sd']:.3f}"


def model_table(scores):
    part = scores[scores["feature_set"] == MAIN_FEATURE_SET]
    return markdown_table(
        ["Model", "Macro F1", "Balanced accuracy", "Failure recall", "Accuracy"],
        [[readable(row["model"])] + [spread(row, metric) for metric in
         ["macro_f1", "balanced_accuracy", "failure_recall", "accuracy"]]
         for _, row in part.iterrows()],
    )


def feature_set_table(scores, model):
    part = scores[scores["model"] == model]
    return markdown_table(
        ["Information used", "Macro F1", "Failure recall"],
        [[FEATURE_SET_LABELS[row["feature_set"]].replace("\n", " "), spread(row, "macro_f1"), spread(row, "failure_recall")]
         for _, row in part.iterrows()],
    )


def test_table(scores):
    return markdown_table(
        ["Model", "Macro F1", "Balanced accuracy", "Failure recall", "Accuracy",
         "Caught", "Missed", "False alarms"],
        [[readable(row.model), f"{row.macro_f1:.3f}", f"{row.balanced_accuracy:.3f}",
          f"{row.failure_recall:.3f}", f"{row.accuracy:.3f}", row.failures_caught,
          row.failures_missed, row.false_alarms] for row in scores.itertuples()],
    )


def group_table(errors):
    return markdown_table(
        ["Sample", "Attribute", "Group", "Students", "Failed", "Caught",
         "Failure recall (95% interval)", "False alarm rate", "Too small"],
        [[row.sample, row.attribute, row.group, row.students, row.failed, row.caught,
          f"{row.failure_recall:.2f} ({row.recall_low:.2f} to {row.recall_high:.2f})",
          f"{row.false_alarm_rate:.2f}", "yes" if row.too_small else "no"]
         for row in errors.itertuples()],
    )


def gap_table(gaps):
    return markdown_table(
        ["Sample", "Attribute", "Comparison", "Recall gap (95% interval)"],
        [[row.sample, row.attribute, row.comparison,
          f"{row.recall_gap:+.2f} ({row.gap_low:+.2f} to {row.gap_high:+.2f})"]
         for row in gaps.itertuples()],
    )


def collect_values():
    overview = pd.read_csv(RESULTS / "data_overview.csv").iloc[0]
    scores = pd.read_csv(RESULTS / "cv_scores.csv")
    test = pd.read_csv(RESULTS / "test_scores.csv")
    importance = pd.read_csv(RESULTS / "permutation_importance.csv")
    errors = pd.read_csv(RESULTS / "group_errors.csv")
    gaps = pd.read_csv(RESULTS / "group_recall_gaps.csv")
    data_groups = pd.read_csv(RESULTS / "data_groups.csv").set_index(["attribute", "group"])
    model = choose_model(scores)
    chosen = scores[scores["model"] == model].set_index("feature_set")
    final = test.set_index("model").loc[model]
    cross_validated = errors[errors["sample"] == "cross-validation"].set_index(
        ["attribute", "group"])
    top = importance.iloc[0]
    return {
        "students": int(overview["students"]),
        "columns": int(overview["columns"]),
        "missing": int(overview["missing_values"]),
        "duplicates": int(overview["duplicate_rows"]),
        "failed": int(overview["failed"]),
        "failure_share": f"{overview['failure_rate']:.1%}",
        "zeros": int(overview["final_grade_zero"]),
        "corr_g1": f"{overview['corr_G1_G3']:.2f}",
        "corr_g2": f"{overview['corr_G2_G3']:.2f}",
        "gp_rate": f"{data_groups.loc[('school', 'GP'), 'failure_rate']:.1%}",
        "ms_rate": f"{data_groups.loc[('school', 'MS'), 'failure_rate']:.1%}",
        "gp_recall": f"{cross_validated.loc[('school', 'GP'), 'failure_recall']:.2f}",
        "ms_recall": f"{cross_validated.loc[('school', 'MS'), 'failure_recall']:.2f}",
        "gp_failed": int(cross_validated.loc[("school", "GP"), "failed"]),
        "gp_alarms": f"{cross_validated.loc[('school', 'GP'), 'false_alarm_rate']:.0%}",
        "ms_alarms": f"{cross_validated.loc[('school', 'MS'), 'false_alarm_rate']:.0%}",
        "test_failed": int(final["failures_caught"] + final["failures_missed"]),
        "test_caught": int(final["failures_caught"]),
        "test_false_alarms": int(final["false_alarms"]),
        "test_f1": f"{final['macro_f1']:.2f}",
        "dummy_accuracy": f"{test.set_index('model').loc['always_pass', 'accuracy']:.1%}",
        "model_accuracy": f"{final['accuracy']:.1%}",
        "model": readable(model),
        "f1_background": f"{chosen.loc['background', 'macro_f1_mean']:.2f}",
        "f1_g1": f"{chosen.loc['background_absences_G1', 'macro_f1_mean']:.2f}",
        "f1_g2": f"{chosen.loc['background_absences_G1_G2', 'macro_f1_mean']:.2f}",
        "top_feature": top["feature"],
        "top_drop": f"{top['macro_f1_drop_mean']:.3f}",
        "small_groups": int(errors.loc[errors["sample"] == "test", "too_small"].sum()),
        "all_groups": int((errors["sample"] == "test").sum()),
        "pass_mark": PASS_MARK,
        "seed": SEED,
        "test_share": f"{TEST_SHARE:.0%}",
        "folds": FOLDS,
        "repeats": REPEATS,
        "min_failures": MIN_FAILURES_PER_GROUP,
        "group_names": ", ".join(GROUPS),
        "background_count": len(FEATURE_SETS[MAIN_FEATURE_SET]),
        "model_count": len(make_estimators()),
        "model_table": model_table(scores),
        "feature_set_table": feature_set_table(scores, model),
        "test_table": test_table(test),
        "group_table": group_table(errors),
        "gap_table": gap_table(gaps),
    }


def render():
    return Template(TEMPLATE.read_text()).substitute(collect_values())


def run():
    README.write_text(render())
