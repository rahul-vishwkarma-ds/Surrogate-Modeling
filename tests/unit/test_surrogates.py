import numpy as np
import pytest

from sunsail_uq.datasets import OUTPUT
from sunsail_uq.design import random_points
from sunsail_uq.inputs import INPUT_NAMES, load_inputs, to_physical
from sunsail_uq.surrogates import ModelConfig, fit_surrogate, predict

SMALL = {"svr_C": (100, 1000), "svr_epsilon": (0.1,), "svr_gamma": (0.01,), "polynomial_degrees": (1, 2),
         "gpr_restarts": 1}


@pytest.fixture(scope="module")
def data():
    """60 points with a smooth, known output."""
    points = to_physical(load_inputs(), random_points(60, 6, seed=3))
    return points.assign(**{OUTPUT: 3000 + points["sigma_mem"] / 2 + 900 * points["f_mem"]})


@pytest.fixture(scope="module", params=["svr", "svr_standardized", "polynomial", "gpr", "gpr_ard"])
def fitted(request, data):
    """(name, model, tuning), trained on the first 45 points."""
    cfg = ModelConfig.from_yaml(surrogate=request.param, **SMALL)
    return request.param, *fit_surrogate(data.head(45), cfg, seed=1)


def test_learns_a_smooth_function(fitted, data):
    _, model, tuning = fitted
    unseen = data.tail(15)
    errors = predict(model, unseen) - unseen[OUTPUT]
    assert np.sqrt(np.mean(errors**2)) < 0.3 * unseen[OUTPUT].std()
    assert tuning["chosen"]


def test_order_of_the_columns_does_not_matter(fitted, data):
    _, model, _ = fitted
    np.testing.assert_array_equal(predict(model, data), predict(model, data[data.columns[::-1]]))


def test_a_missing_input_is_an_error(fitted, data):
    with pytest.raises(KeyError, match="E_mem"):
        predict(fitted[1], data.drop(columns="E_mem"))


def test_only_a_gpr_gives_an_sd(fitted, data):
    name, model, _ = fitted
    if name.startswith("gpr"):
        mean, sd = predict(model, data, return_std=True)
        assert mean.shape == sd.shape == (60,) and (sd > 0).all()
    else:
        with pytest.raises(TypeError):
            predict(model, data, return_std=True)


def test_one_length_scale_per_input(data):
    """Only the snow load and the pre-stress of the membrane matter in this data: the stress reacts more
    slowly (a longer length scale) to every other input."""
    cfg = ModelConfig.from_yaml(surrogate="gpr_ard", **SMALL)
    scales = fit_surrogate(data.head(45), cfg, seed=1)[1]["chosen"]["length_scale"]
    assert list(scales) == list(INPUT_NAMES)
    relevant = {"f_mem", "sigma_mem"}
    assert max(scales[name] for name in relevant) < min(scales[name] for name in set(scales) - relevant)


@pytest.mark.parametrize("name, same", [("svr", False), ("svr_standardized", True)])
def test_the_unit_of_the_stress(data, name, same):
    """The settings of the svr are in the unit of the output: in Pa instead of kPa it is another model.
    With a standardized output the unit does not matter, up to the tolerance of the solver (below 1 kPa)."""
    cfg = ModelConfig.from_yaml(surrogate=name, **SMALL)
    in_kpa, _ = fit_surrogate(data.head(45), cfg, seed=1)
    in_pa, _ = fit_surrogate(data.head(45).assign(**{OUTPUT: 1000 * data[OUTPUT]}), cfg, seed=1)
    difference = np.abs(predict(in_pa, data) / 1000 - predict(in_kpa, data)).max()
    assert (difference < 1) == same


@pytest.mark.parametrize("wrong", [{"svr_C": ["1e5"]}, {"svr_C": 1000}, {"polynomial_degrees": ["two"]}])
def test_wrong_grids_are_errors(wrong):
    """YAML reads 1e5 (without a dot) as text."""
    with pytest.raises(ValueError, match=f"{next(iter(wrong))} must be a list of numbers"):
        ModelConfig.from_yaml(**wrong)


def test_unknown_surrogate_is_an_error():
    with pytest.raises(ValueError, match="unknown surrogate 'forest'"):
        ModelConfig.from_yaml(surrogate="forest")
