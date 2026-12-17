import pandas as pd
import pytest

from src.config import PASS_MARK, TARGET
from src.data import add_target, check_hash, load_raw, load_split


def test_raw_file_has_expected_shape_and_no_gaps():
    frame = load_raw()
    assert frame.shape == (649, 33)
    assert frame.isna().sum().sum() == 0
    assert frame["G3"].between(0, 20).all()


def test_changed_file_is_rejected():
    with pytest.raises(ValueError):
        check_hash(b"changed content")


def test_pass_mark_itself_is_a_pass():
    grades = pd.DataFrame({"G3": [PASS_MARK - 1, PASS_MARK]})
    labelled = add_target(grades)
    assert labelled[TARGET].tolist() == [1, 0]
    assert TARGET not in grades.columns


def test_split_is_complete_stratified_and_repeatable():
    train, test = load_split()
    assert len(train) + len(test) == 649
    assert set(train.index).isdisjoint(test.index)
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.01
    assert load_split()[1].index.equals(test.index)
