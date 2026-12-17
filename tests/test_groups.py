import math

import pandas as pd
import pytest

from src.config import TARGET
from src.groups import measure_groups, recall_differences, wilson_interval


@pytest.fixture
def table():
    frame = pd.DataFrame({
        "sex": ["F"] * 4 + ["M"] * 4,
        "school": ["GP", "MS"] * 4,
        "address": ["R", "U"] * 4,
        TARGET: [1, 1, 0, 0, 1, 1, 0, 0],
    })
    return measure_groups(frame, [1, 0, 1, 0, 1, 1, 0, 0], "example")


def test_group_counts_match_hand_calculation(table):
    female = table[table["group"] == "F"].iloc[0]
    assert (female["students"], female["failed"], female["caught"]) == (4, 2, 1)
    assert female["failure_recall"] == 0.5
    assert female["false_alarm_rate"] == 0.5
    assert female["balanced_accuracy"] == 0.5
    assert female["too_small"]


def test_gap_is_first_group_minus_second(table):
    gap = recall_differences(table).set_index("attribute").loc["sex"]
    assert gap["comparison"] == "F minus M"
    assert gap["recall_gap"] == -0.5
    assert gap["gap_low"] < -0.5 < gap["gap_high"]


def test_wilson_interval_solves_its_defining_equation():
    for bound in wilson_interval(8, 10):
        assert abs(0.8 - bound) == pytest.approx(1.96 * math.sqrt(bound * (1 - bound) / 10))


def test_wilson_interval_without_cases_is_undefined():
    assert all(math.isnan(bound) for bound in wilson_interval(0, 0))
