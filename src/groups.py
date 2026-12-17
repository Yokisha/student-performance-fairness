from math import sqrt

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import (
    FOLDS, GROUPS, MAIN_FEATURE_SET, MIN_FAILURES_PER_GROUP, RESULTS, SEED, TARGET,
)
from src.features import FEATURE_SETS
from src.models import make_pipeline

Z_95 = 1.96


def wilson_interval(successes, total):
    if total == 0:
        return float("nan"), float("nan")
    share = successes / total
    centre = share + Z_95**2 / (2 * total)
    margin = Z_95 * sqrt(share * (1 - share) / total + Z_95**2 / (4 * total**2))
    scale = 1 + Z_95**2 / total
    return (centre - margin) / scale, (centre + margin) / scale


def measure_groups(frame, predicted, sample):
    scored = frame.assign(predicted=predicted)
    rows = []
    for attribute in GROUPS:
        for value, part in scored.groupby(attribute):
            failed = part[part[TARGET] == 1]
            passed = part[part[TARGET] == 0]
            caught = int(failed["predicted"].sum())
            false_alarms = int(passed["predicted"].sum())
            recall = caught / len(failed)
            false_alarm_rate = false_alarms / len(passed)
            low, high = wilson_interval(caught, len(failed))
            rows.append({
                "sample": sample,
                "attribute": attribute,
                "group": value,
                "students": len(part),
                "failed": len(failed),
                "caught": caught,
                "failure_recall": recall,
                "recall_low": low,
                "recall_high": high,
                "false_alarms": false_alarms,
                "false_alarm_rate": false_alarm_rate,
                "balanced_accuracy": (recall + 1 - false_alarm_rate) / 2,
                "too_small": len(failed) < MIN_FAILURES_PER_GROUP,
            })
    return pd.DataFrame(rows)


def recall_differences(table):
    rows = []
    for (sample, attribute), pair in table.groupby(["sample", "attribute"], sort=False):
        first, second = pair.iloc[0], pair.iloc[1]
        gap = first["failure_recall"] - second["failure_recall"]
        below = sqrt((first["failure_recall"] - first["recall_low"])**2
                     + (second["recall_high"] - second["failure_recall"])**2)
        above = sqrt((first["recall_high"] - first["failure_recall"])**2
                     + (second["failure_recall"] - second["recall_low"])**2)
        rows.append({
            "sample": sample,
            "attribute": attribute,
            "comparison": f"{first['group']} minus {second['group']}",
            "recall_gap": gap,
            "gap_low": gap - below,
            "gap_high": gap + above,
        })
    return pd.DataFrame(rows)


def run(model_name, train, test, test_predicted):
    columns = FEATURE_SETS[MAIN_FEATURE_SET]
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    train_predicted = cross_val_predict(
        make_pipeline(model_name, columns), train[columns], train[TARGET], cv=folds
    )
    table = pd.concat([
        measure_groups(train, train_predicted, "cross-validation"),
        measure_groups(test, test_predicted, "test"),
    ])
    table.to_csv(RESULTS / "group_errors.csv", index=False)
    recall_differences(table).to_csv(RESULTS / "group_recall_gaps.csv", index=False)
    for row in table[table["too_small"]].itertuples():
        print(f"WARNING {row.sample}: {row.attribute}={row.group} has only "
              f"{row.failed} failing students")
