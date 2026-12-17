import pytest

from src.config import GROUPS, MAIN_FEATURE_SET, TARGET
from src.data import load_split
from src.features import FEATURE_SETS, split_by_type
from src.models import make_pipeline


@pytest.mark.parametrize("columns", FEATURE_SETS.values(), ids=FEATURE_SETS.keys())
def test_no_feature_set_contains_the_answer(columns):
    assert {"G3", TARGET}.isdisjoint(columns)


def test_main_features_are_known_before_the_course():
    assert {"G1", "G2", "absences"}.isdisjoint(FEATURE_SETS[MAIN_FEATURE_SET])


def test_group_columns_are_removed_when_requested():
    assert set(GROUPS).isdisjoint(FEATURE_SETS["background_without_groups"])


def test_scaler_learns_only_from_training_rows():
    train, test = load_split()
    columns = FEATURE_SETS[MAIN_FEATURE_SET]
    pipeline = make_pipeline("logistic_regression", columns).fit(train[columns], train[TARGET])
    numeric, _ = split_by_type(columns)
    learned = pipeline.named_steps["preprocess"].named_transformers_["numeric"].mean_
    assert learned == pytest.approx(train[numeric].mean().to_numpy())


def test_columns_outside_the_feature_set_do_not_change_predictions():
    train, test = load_split()
    columns = FEATURE_SETS[MAIN_FEATURE_SET]
    pipeline = make_pipeline("logistic_regression", columns).fit(train[columns], train[TARGET])
    altered = test.assign(G1=0, G2=0, G3=0)
    assert (pipeline.predict(test) == pipeline.predict(altered)).all()
