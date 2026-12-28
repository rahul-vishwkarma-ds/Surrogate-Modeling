# Restructure of the sun sail surrogate project: design

Date: 2026-12-28. Branch: `restructure`. Status: approved by the owner on 2026-12-28 ("analyze the slides
first, then do the restructuring").

Items marked **(my call)** were decided by Claude while writing, not by the owner.

## Intent

The repository holds a finished group project: surrogate models for the maximal stress in a prestressed sun
sail, and Monte Carlo uncertainty propagation with the best one. The code exists three times (two notebooks,
one script), the simulator is missing, and the original analysis has two errors (below). The owner wants the
repository to have the same structure as two of their other projects: `Estimating-Cosmological-Parameters`
(package `cosmo_abi`) and their thesis repository (package `galaxy_abi`).

Assumed readers: people who arrive from the owner's portfolio page. They should see within a minute what was
done and what came out, and be able to run it.

## Goals

1. Same structure and conventions as `cosmo_abi`: `src/` package, YAML configs read into frozen dataclasses,
   thin scripts, experiment plans with run folders, unit and regression tests, `archive/`.
2. The repository shows the **corrected** analysis only. The original analysis is in `archive/`.
3. The simulator is part of the project: Kratos Multiphysics runs from a script, and a test proves that it
   gives the original 200 stresses.
4. One command repeats everything: design, simulations, three models, evaluation.

## Non-goals

- New analyses: failure probability, sensitivity analysis, active learning, other surrogates.
- A new written report. The README and the results notebook carry the results.
- Rewriting the git history (it stays about 280 MB).
- Changes to `main`, pushing, or the portfolio site. The owner pushes and merges.

## Anti-goals

- Numbers in the README that no script produces.
- Hiding that the new numbers differ from the report. The README says it and why, in a few lines.
- More machinery than the cosmology project has. Three small models do not need it.

## What the course material says

All lecture slides and the weekly slides of the groups were read (they are in the git history, `Collections/`).

- Week 1: geometry, material values, supports, isotropic prestress, linear elastic law with wrinkling, snow load, output.
  At most 200 runs of the computer model. **Training stays within 200 runs; the 1000 check runs are for validation only.**
- Week 2, possible questions: model accuracy, uncertainty, design choice, failure probability, sensitivity. The project
  answers the first two. The last two stay out and are named in the README as next steps.
- Week 3: the formulas from mean and SD to the parameters of every distribution. The lognormal formula there is right;
  the extra square root is a slip in the project code.
- Week 4: the groups handed in a CSV file with their design, the course returned the stresses. No group had a
  simulator, so ours is a reconstruction.
- Week 7: "Quantify uncertainty in model predictions." The report does not do this for the GPR. The evaluation adds one
  number: how often the 95 % prediction interval of the GPR contains the true stress **(my call)**.
- The presentation gives mean ± 2 SD (4092 to 6532 kPa) as the 95 % interval, the report the quantiles (4267 to 6648).
  The distribution is skewed, so the new analysis uses quantiles only.

## What was wrong in the original analysis

1. **Design too narrow.** `get_lognormal_params` in `Code/lhs_optimizer.py` has an extra square root:
   `sigma = sqrt(log(sqrt(1 + cv^2)))`. The five lognormal inputs got standard deviations about 30 % too small
   (pre-stress: 563 instead of 800 kPa). The Monte Carlo sample is right, so 22 % of its points lie outside the
   range of the training data in at least one input.
2. **AIC without a likelihood.** `n*log(RSS/n) + 2k`, with the RSS around the mean of each fitted distribution,
   does not measure the fit. Both fits have the same mean, so the reported difference of 2 is only the penalty
   for the third parameter of the gamma distribution. With the likelihood, the AIC on the same predictions is
   156249.2 (lognormal, 2 parameters), 156339.1 (gamma, 2 parameters), 156203.9 (gamma with a shift,
   3 parameters; the fit in the report).

The structure is a garden sun sail (shade canopy, 6 m side, 3 m high) under a snow load, not a solar sail.
The project text says "sun sail" everywhere; the PDF report keeps its title.

## Feasibility: checked

All of this was run in a throwaway script on 2026-12-28 (Python 3.12, scikit-learn 1.10.0, Kratos 10.4.4).

- The three models refitted on the original data give the reported MSEs (train/test): SVR 693.72/1080.81,
  polynomial 110.25/137.58, GPR 67.64/80.28; the Monte Carlo summary also agrees (mean 5312.27, SD 610.02).
- The Kratos model below gives all 200 original stresses: largest error 0.41 kPa, mean error 0.05 kPa. One
  simulation takes about 0.3 s; 800 took 94 s with 5 processes. None failed to converge.
- With the corrected standard deviations (the original design points mapped again), the GPR has test MSE 195,
  and MSE 1081 on 400 Monte Carlo points simulated with Kratos. The original GPR has 80 and 1818.
  Final numbers will differ a little, because the design is made again with a seed.
- The genetic algorithm with a seed takes about a minute in 6 dimensions and repeats exactly.

### The Kratos model that reproduces the data

Sources: slides 2 to 5 of the course (`git show 3e342722:Collections/Week_1_Computer_Experiments.pdf`) give the
geometry, the supports (drawing), all material values, the isotropic prestress, the linear elastic law with
wrinkling, the snow load and the output. They do not give element types, solver settings, the exact definition of the
load or which Cauchy stress is meant; no Kratos input file is in the history. Those were chosen so that the model
reproduces the 200 original stresses.

Units: m, kN, kPa. Mesh: `Finite_Element_Mesh.npz`, in the history of this repository
(`git show 3e342722:Collections/Week_1/Finite_Element_Mesh.npz`, with `Finite_Element_Mesh_Info.txt`): 349 nodes,
616 membrane triangles, 68 edge cable elements, 4 support cables, 2 struts. Node numbers in the file start at 0,
Kratos needs them to start at 1. **The z axis points down**: struts and ground anchors end at z = 3, the two high
corners are at z = 0.

| Part | Element | Law | Settings |
|---|---|---|---|
| Membrane | `MembraneElement3D3N` | `WrinklingLinear2DLaw` around `LinearElasticPlaneStress2DLaw` | thickness 0.001, `PRESTRESS_VECTOR` = [σ_mem, σ_mem, 0], E_mem, ν_mem |
| Edge cables | `TrussElement3D2N` | `TrussConstitutiveLaw` | E 205e6, area π·0.012²/4, `TRUSS_PRESTRESS_PK2` = σ_edg |
| Support cables | `TrussElement3D2N` | `TrussConstitutiveLaw` | E 205e6, area π·0.012²/4, `TRUSS_PRESTRESS_PK2` = σ_sup |
| Struts | `TrussElement3D2N` | `TrussConstitutiveLaw` | E 205e6, area 25e-4, no prestress |

- Wrinkling: the course slides say that "deformation due to tension loss is taken into account". The law is in
  `KratosConstitutiveLawsApplication`; the linear law goes into a sub-property of the membrane property
  (`AddSubProperties`), with the same material values and prestress.
- Density 0 everywhere. No form-finding step: the mesh is the starting geometry.
- Fixed in x, y, z: nodes 0, 1, 12, 332, 347, 348 (free ends of struts and support cables) and 151, 290 (the two
  ground corners of the membrane, (6, 0, 3) and (0, 6, 3)); numbers as in the file.
- Load: `SurfaceLoadCondition3D3N` with `SURFACE_LOAD` = [0, 0, +f_mem] (snow, downwards, per surface area, does
  not follow the deformation), in one step.
- Solver: static, geometrically nonlinear Newton-Raphson, residual criterion 1e-8.
- Output: the largest first principal Cauchy stress (`PRINCIPAL_CAUCHY_STRESS_VECTOR`) over all membrane elements.

The 200 stresses were reproduced with the linear law alone. Wrinkling makes no difference there: in the 40 points
with the highest ratio of load to pre-stress, the whole membrane stays in tension, also in the corrected design (60
points checked). Of the 100 most extreme of the 10 000 original Monte Carlo points, 3 have compression; there the
wrinkling law raises the maximal stress by about 3 % (180 to 196 kPa). Without compression, both laws agree within
0.001 kPa. The full check of all 200 points with the wrinkling law is the `slow` regression test.

Upward loads, loads per projected area, pressure loads and the von Mises stress were tried and do not fit.

## Approaches

| | What | Trade-off |
|---|---|---|
| **A (chosen)** | Structure of the cosmology project; the three models are runs of one experiment | Matches the other repositories; a little more code than the analysis strictly needs |
| B | Package, scripts and tests, one `results/` folder, no plans or run records | Less code, but does not match |
| C | A plus the extras of the thesis: lesson notes, hypothesis pages, small teaching steps | Most work; little use for the readers |

The owner chose A on 2026-12-28, and decided that the original analysis goes to `archive/` instead of
being an experiment of its own.

## Structure

```
README.md  pyproject.toml  requirements-lock.txt  .gitignore
src/sunsail_uq/
  config.py         YamlConfig, Paths, KEY=VALUE changes (as in cosmo_abi)
  inputs.py         the random inputs: mean and SD -> distribution; sample, quantile function
  design.py         optimized Latin hypercube (genetic algorithm), force criterion
  simulator.py      SunSailSimulator: six inputs -> maximal stress (Kratos)
  datasets.py       load and save simulated points and their simulation_info.json; training/test split
  surrogates.py     SVR, polynomial, GPR: build, tune, fit, save, load
  uncertainty.py    Monte Carlo summary, distribution fits, AIC
  evaluation.py     error metrics
  experiments.py    HypothesisPlan, Run, records (as in cosmo_abi)
  plotting.py       mesh, inputs, residuals, stress distribution
configs/            paths, inputs, design, simulator, model, evaluation (one YAML file each)
scripts/            make_design.py, simulate.py, train.py, evaluate.py, run_hypothesis.py
experiments/01_surrogate_comparison/
  hypothesis.yaml   statement, data, seeds, runs
  r01_svr/  r02_polynomial/  r03_gpr/
data/mesh/          the mesh and a README on its origin
data/sim/           design_200/ and monte_carlo_10k/: inputs, stresses, simulation_info.json (in git: about 2 MB)
notebooks/          01_simulator.ipynb, 02_results.ipynb
tests/unit/  tests/regression/
report/figures/     the figures shown in the README
archive/            the original analysis, report and slides, with a README
```

`config.py` and the parts of `experiments.py` that are not about BayesFlow are taken over from `cosmo_abi`.
Docstrings, naming, comments and `ruff` settings follow that project.

## Behaviour

**Inputs** (`configs/inputs.yaml`, kPa): name, distribution, mean, SD. Gumbel: f_mem (0.4, 0.12). Lognormal:
σ_mem (4000, 800), E_mem (600000, 90000), σ_edg (353677.6513, 70735.53026), σ_sup (400834.6715, 80166.9343).
Uniform: ν_mem (0.4, 0.01154700538). The rupture stress is not an input of the simulator and is left out; the
design has 6 dimensions, as the report says (the original code used 7) **(my call)**.

**Design** (`make_design.py`): 200 points, same algorithm and settings as the original (population 50, mutation
0.1, tolerance 1e-7 checked every 10 generations, at most 5000), but with a seed. A second kind of design, plain
random sampling, makes the 10 000 Monte Carlo points, also with a seed.

**Simulation** (`simulate.py`): runs Kratos on the points of a folder in parallel processes, one thread each. The
result does not depend on the number of processes. A simulation that does not converge is reported and stops the
script; no missing values are saved. All 200 design points are simulated, and the first 1000 Monte Carlo points as
a check set (about 2 minutes) **(my call: enough for a stable error estimate, short enough to repeat; the number
is a setting)**.

**Models** (`train.py`, one run each), settings as in the original:

- SVR: RBF kernel, standardized inputs, grid over C, epsilon and gamma, 5-fold cross-validation.
- Polynomial: degree 1 to 6 by 5-fold cross-validation, standardized features, least squares.
- GPR: constant · RBF + white noise, standardized inputs and output, 10 restarts, now with a seed.

Statement of the plan: "A Gaussian process regression predicts the maximal membrane stress more accurately than a
support vector regression and a polynomial regression, on inputs drawn from their real distribution."

**What decides**: the MSE on the 1000 Kratos check points, fixed here before the results are known. These points follow
the distribution the surrogate is used on, and 40 test points give a noisy MSE. The README table shows the test MSE
next to it, for comparison with the report. The best model by this rule gives the headline stress distribution, the
main figure and the usage example **(my call)**.

Split 160/40 with `random_state=42`, as in the original. The runs differ only in `model.surrogate`
(`svr`, `polynomial`, `gpr`); one `configs/model.yaml` holds the settings of all three.

**Evaluation** (`evaluate.py`) writes for every run:

- MSE, RMSE and R² on the training data, the 40 test points and the 1000 check points; for the check points also
  separately inside and outside the range of the training data;
- for the GPR, the coverage of its 95 % prediction intervals on the check points;
- residual plots;
- the Monte Carlo distribution of the stress from 10 000 predictions: mean, SD, quantiles, histogram; and the same
  summary of predictions and Kratos on the 1000 check points;
- fits of lognormal and gamma, each with 2 parameters and with a shift (3 parameters), compared by the AIC from
  the likelihood. The notebook says that the AIC differences grow with the number of Monte Carlo draws, which we
  choose, so they rank the fits but are not evidence about the real structure **(my call)**.

**Records.** Every run folder holds its settings, seed, metrics, git commit and package versions. Trained models
(`model.joblib`) are in git, as in the cosmology project; loading stops if the scikit-learn version differs from
the one used for training.

**Plan.** `run_hypothesis.py experiments/01_surrogate_comparison` makes the design and simulates it if the data does
not exist, then trains and evaluates; finished steps are skipped; `--dry-run` and `--out` as in the cosmology project.

**Dependencies.** Python 3.12. Kratos is an optional extra (`pip install -e ".[simulate]"`: `KratosMultiphysics`, `KratosStructuralMechanicsApplication`, `KratosConstitutiveLawsApplication`): the simulated data and
the models are in git, so everything except `simulate.py` works without it **(my call)**. Exact versions in
`requirements-lock.txt`.

## README

Same order as the cosmology README: one paragraph, one figure, results table, what the results mean, method table,
setup, use a trained model, reproduce, repository tree, tests. Also:

- a short section "Changes since the report": both errors, what they changed, link to `archive/`;
- credit: group project with Anirudh Parameswaran and Harsh Yadav, course Case Studies II, TU Dortmund (Prof. Dr. Katja
  Ickstadt, Dr. Henrike Weinert, Yassine Talleb, Carmen van Meegen);
- origin of the simulator: the computer model, its mesh and the 200 original results come from the course. The simulator
  here is a reconstruction of that model, checked against those results. It is not presented as the original
  **(my reading: no simulator file was ever in the repository; the owner confirms, also that the mesh may be in the
  current tree. It is public already, in the history of `main`)**;
- an honest line on cost: this mesh takes about 0.3 s per simulation, so the surrogate is a demonstration of the
  method, and that is why it can be checked against the real simulator.

If the GPR is not the best model by the rule above, the README says so. The comparison with the original GPR on the
check points is the last section of `02_results.ipynb`.

## Archive

Moved with `git mv`: both notebooks, `code_source.py`, `lhs_optimizer.py`, `sunsail.py`, `surrogate_models.html`, the CSV
files, `gpr.pkl`, `results/`, `images/`, `correlation_heatmap.png`, the report, the slides, `notebook_to_medium.py` with its
CSS file, and the old `README`. `archive/README.md` lists each file and names the two errors.

Deleted **(my call)**: two `.DS_Store` files, and `Submission.zip`, whose four files are all in the archive (checked:
identical apart from line endings in one CSV file).

## Tests

Unit:

- every input distribution has the mean and SD of the config (this test would have caught error 1);
- the design is a Latin hypercube, improves the criterion, and repeats with the same seed;
- the AIC equals `2k - 2 log L` computed directly for a known case;
- configs, plans, run folders, skipping of finished steps; a small fit, save and load of every surrogate.

Regression, against `archive/`:

- Kratos gives the original stresses within 0.5 kPa: 20 points by default, all 200 in a test marked `slow`;
  skipped without Kratos;
- the package fitted on the original data gives the MSEs of the report to 2 decimals (SVR within 0.1), and the
  original Monte Carlo mean and SD within 0.1 kPa.

The default test run stays under a minute.

## Done when

- `python -m pytest`, `python -m pytest -m slow` and `ruff check` pass in a fresh environment from the lock file.
- `run_hypothesis.py --out <new folder>` gives the committed metrics again.
- Both notebooks run from top to bottom.
- Every number in the README is in a committed record.
- `git status` is clean, `main` is unchanged, nothing is pushed.

## Left to the builder

Function and class names inside the modules, file formats inside `data/sim/`, plot styling, number of worker processes
(the owner's laptop has 8 cores and often only 3 GB of free memory: at most 5), order of the commits.

This file and the plan in `docs/superpowers/` are working notes. The last commit of the branch removes them, so the
repository ends with the structure above **(my call)**.
