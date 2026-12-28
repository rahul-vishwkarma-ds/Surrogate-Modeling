import numpy as np
import pytest

from sunsail_uq.inputs import InputVariable, load_inputs, to_physical

INPUTS = load_inputs()


@pytest.mark.parametrize("variable", INPUTS.values(), ids=INPUTS)
def test_distributions_have_the_mean_and_sd_of_the_config(variable):
    """The original design had lognormal inputs with an SD that was 30 % too small."""
    assert variable.frozen.mean() == pytest.approx(variable.mean, rel=1e-9)
    assert variable.frozen.std() == pytest.approx(variable.sd, rel=1e-9)


@pytest.mark.parametrize("variable", INPUTS.values(), ids=INPUTS)
def test_quantile_inverts_the_distribution_function(variable):
    u = np.array([0.001, 0.3, 0.999])
    np.testing.assert_allclose(variable.frozen.cdf(variable.quantile(u)), u)


def test_the_config_must_have_the_inputs_in_order(tmp_path):
    (tmp_path / "inputs.yaml").write_text("inputs: {sigma_mem: {distribution: uniform, mean: 0, sd: 1}}")
    with pytest.raises(ValueError, match="expected the inputs"):
        load_inputs(tmp_path / "inputs.yaml")


def test_wrong_distributions_are_errors():
    with pytest.raises(ValueError, match="unknown distribution 'normal'"):
        InputVariable("x", "normal", 0, 1)
    with pytest.raises(ValueError, match="sd must be positive"):
        InputVariable("x", "uniform", 0, 0)


def test_to_physical():
    points = to_physical(INPUTS, np.full((3, 6), 0.5))
    assert list(points) == list(INPUTS)
    assert points["nu_mem"].tolist() == pytest.approx([0.4] * 3)
    with pytest.raises(ValueError, match="shape \\(3, 5\\)"):
        to_physical(INPUTS, np.full((3, 5), 0.5))
