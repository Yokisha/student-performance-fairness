import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold

from src.config import FOLDS, MAIN_FEATURE_SET, RESULTS, SEED, TARGET
from src.features import FEATURE_SETS
from src.models import make_pipeline


def run(model_name, train):
    columns = FEATURE_SETS[MAIN_FEATURE_SET]
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    drops = []
    for fit_rows, check_rows in folds.split(train, train[TARGET]):
        fit_part, check_part = train.iloc[fit_rows], train.iloc[check_rows]
        pipeline = make_pipeline(model_name, columns).fit(fit_part[columns], fit_part[TARGET])
        result = permutation_importance(
            pipeline, check_part[columns], check_part[TARGET],
            scoring="f1_macro", n_repeats=30, random_state=SEED,
        )
        drops.append(result.importances_mean)
    table = pd.DataFrame({
        "feature": columns,
        "macro_f1_drop_mean": np.mean(drops, axis=0),
        "macro_f1_drop_sd": np.std(drops, axis=0, ddof=1),
    })
    table.sort_values("macro_f1_drop_mean", ascending=False).to_csv(
        RESULTS / "permutation_importance.csv", index=False
    )
