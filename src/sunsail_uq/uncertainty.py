"""
uncertainty.py
==============
The distribution of the maximal stress when the inputs are random (Monte Carlo).

    stresses = predict(model, points)        # points: a random sample of the inputs
    summarize(stresses, (0.025, 0.975))      # mean, SD, quantiles
    fit_distributions(stresses)              # lognormal and gamma, compared by AIC

AIC = 2 k - 2 log L, with the k parameters that maximize the likelihood L. The differences grow with the
number of draws, which we choose: they rank the fits to this sample, and are no evidence about real sails.
"""

import numpy as np
import pandas as pd
from scipy import stats

# name -> (distribution, has a shift). Without a shift, both start at 0 and have 2 parameters
CANDIDATES = {
    "lognormal": (stats.lognorm, False),
    "gamma": (stats.gamma, False),
    "lognormal_shifted": (stats.lognorm, True),
    "gamma_shifted": (stats.gamma, True),
}


def summarize(values, quantiles):
    """Mean, SD, range and quantiles, as plain numbers: {"mean": ..., "q0.025": ..., ...}"""
    values = np.asarray(values)
    return {"n": len(values), "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
            "min": float(values.min()), "max": float(values.max()),
            **{f"q{q:g}": float(np.quantile(values, q)) for q in quantiles}}


def fit_distributions(values):
    """Maximum likelihood fits of all candidates, best AIC first. Index: the names in CANDIDATES;
    columns: parameters (shape, shift, scale), k, log_likelihood, aic, delta_aic."""
    values = np.asarray(values)
    if values.min() <= 0:
        raise ValueError(f"stresses must be positive, the smallest is {values.min()}")
    rows = {name: _fit(distribution, shifted, values) for name, (distribution, shifted) in CANDIDATES.items()}
    table = pd.DataFrame.from_dict(rows, orient="index").sort_values("aic")
    return table.assign(delta_aic=table["aic"] - table["aic"].min())


def _fit(distribution, shifted, values):
    parameters = distribution.fit(values, floc=0)
    if shifted:   # start from the fit without a shift, which is the special case shift = 0
        shape, shift, scale = parameters
        parameters = distribution.fit(values, shape, loc=shift, scale=scale)
    k = 3 if shifted else 2
    log_likelihood = distribution.logpdf(values, *parameters).sum()
    return {"parameters": tuple(float(p) for p in parameters), "k": k,
            "log_likelihood": float(log_likelihood), "aic": float(2 * k - 2 * log_likelihood)}
