"""
sunsail_uq
==========
Surrogate models and uncertainty quantification for the maximal stress in a prestressed sun sail.

    config       YAML files <-> read-only config objects, project folders
    inputs       InputVariable: the random inputs
    design       optimized Latin hypercube, random points
    simulator    SunSailSimulator: inputs -> maximal stress (Kratos Multiphysics)
    datasets     load and save simulated data, split into training and test data
    surrogates   support vector regression (stress in kPa or standardized), polynomial, Gaussian process (one
                 length scale, or one per input)
    uncertainty  summary of the Monte Carlo stresses, fitted distributions, AIC
    evaluation   error metrics, coverage of the prediction intervals
    experiments  HypothesisPlan and Run: plans, run folders and what is recorded in them
    plotting     mesh, inputs, residuals, distribution of the stress
"""

__version__ = "0.1.0"
