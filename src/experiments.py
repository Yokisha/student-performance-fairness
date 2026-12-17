import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from src.config import FOLDS, MAIN_FEATURE_SET, REPEATS, RESULTS, SEED, TARGET
from src.features import FEATURE_SETS
from src.models import BASELINES, make_estimators, make_pipeline

SCORERS = {
    "macro_f1": "f1_macro",
    "balanced_accuracy": "balanced_accuracy",
    "failure_recall": "recall",
    "accuracy": "accuracy",
}


def cross_validate_all(train):
    folds = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED)
    rows = []
    for set_name, columns in FEATURE_SETS.items():
        for model_name in make_estimators():
            scores = cross_validate(
                make_pipeline(model_name, columns), train[columns], train[TARGET],
                cv=folds, scoring=SCORERS,
            )
            row = {"feature_set": set_name, "model": model_name}
            for metric in SCORERS:
                row[f"{metric}_mean"] = scores[f"test_{metric}"].mean()
                row[f"{metric}_sd"] = scores[f"test_{metric}"].std(ddof=1)
            rows.append(row)
    return pd.DataFrame(rows)


def choose_model(scores):
    candidates = scores[
        (scores["feature_set"] == MAIN_FEATURE_SET) & ~scores["model"].isin(BASELINES)
    ]
    return candidates.loc[candidates["macro_f1_mean"].idxmax(), "model"]


def evaluate_on_test(model_name, train, test):
    columns = FEATURE_SETS[MAIN_FEATURE_SET]
    rows = []
    predictions = {}
    for name in ["always_pass", model_name]:
        pipeline = make_pipeline(name, columns).fit(train[columns], train[TARGET])
        predicted = pipeline.predict(test[columns])
        predictions[name] = predicted
        tn, fp, fn, tp = confusion_matrix(test[TARGET], predicted).ravel()
        rows.append({
            "model": name,
            "macro_f1": f1_score(test[TARGET], predicted, average="macro"),
            "balanced_accuracy": balanced_accuracy_score(test[TARGET], predicted),
            "failure_recall": recall_score(test[TARGET], predicted),
            "accuracy": accuracy_score(test[TARGET], predicted),
            "failures_caught": tp,
            "failures_missed": fn,
            "false_alarms": fp,
            "passes_correct": tn,
        })
    return pd.DataFrame(rows), predictions[model_name]


def run(train, test):
    scores = cross_validate_all(train)
    scores.to_csv(RESULTS / "cv_scores.csv", index=False)
    model_name = choose_model(scores)
    table, predicted = evaluate_on_test(model_name, train, test)
    table.to_csv(RESULTS / "test_scores.csv", index=False)
    return model_name, predicted
