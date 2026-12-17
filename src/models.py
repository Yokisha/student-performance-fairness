from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import SEED
from src.features import split_by_type

BASELINES = ["always_pass", "random_by_class_share"]


def make_estimators():
    return {
        "always_pass": DummyClassifier(strategy="constant", constant=0),
        "random_by_class_share": DummyClassifier(strategy="stratified", random_state=SEED),
        "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=2000),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=100,
            max_depth=3,
            class_weight="balanced",
            early_stopping=False,
            random_state=SEED,
        ),
    }


def make_pipeline(name, columns):
    numeric, categorical = split_by_type(columns)
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                      sparse_output=False), categorical),
    ])
    return Pipeline([("preprocess", preprocess), ("model", make_estimators()[name])])
