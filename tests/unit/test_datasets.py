import pandas as pd
import pytest

from sunsail_uq.datasets import (
    DESIGN_INFO,
    OUTPUT,
    load_info,
    load_points,
    load_simulated,
    save_points,
    save_stresses,
    split,
)
from sunsail_uq.design import random_points
from sunsail_uq.inputs import INPUT_NAMES, load_inputs, to_physical

POINTS = to_physical(load_inputs(), random_points(10, 6, seed=1))


def test_points_survive_the_file_exactly(tmp_path):
    save_points(tmp_path, POINTS)
    pd.testing.assert_frame_equal(load_points(tmp_path), POINTS, check_exact=True)


def test_only_the_first_points_are_simulated(tmp_path):
    save_points(tmp_path, POINTS)
    save_stresses(tmp_path, [1.5, 2.5, 3.5])
    data = load_simulated(tmp_path)
    assert list(data.columns) == [*INPUT_NAMES, OUTPUT]
    assert data[OUTPUT].tolist() == [1.5, 2.5, 3.5]
    pd.testing.assert_frame_equal(data[list(INPUT_NAMES)], POINTS.head(3), check_exact=True)


def test_more_stresses_than_points_is_an_error(tmp_path):
    save_points(tmp_path, POINTS)
    save_stresses(tmp_path, [1.0] * 11)
    with pytest.raises(ValueError, match="11 stresses for 10 points"):
        load_simulated(tmp_path)


def test_no_info_without_a_file(tmp_path):
    assert load_info(tmp_path, DESIGN_INFO) is None


def test_split_is_repeatable_and_complete():
    training, test = split(POINTS, test_size=0.2, seed=42)
    again, _ = split(POINTS, test_size=0.2, seed=42)
    assert (len(training), len(test)) == (8, 2)
    assert training.index.tolist() == again.index.tolist()
    assert sorted([*training.index, *test.index]) == list(range(10))
