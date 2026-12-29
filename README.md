# Surrogate Models and Uncertainty Quantification for a Sun Sail

Course project "Computer Experiments" (Case Studies II), TU Dortmund University, winter term 2025/26.
Anirudh Parameswaran, Rahul Vishwkarma and Harsh Yadav.

How large does the stress in a garden sun sail get under a snow load, if load, pre-stress and material are uncertain? A
finite element model answers this for one set of inputs. The budget of the course was 200 runs of this model, so the
inputs of these runs were chosen with an optimized Latin hypercube, which covers all six inputs evenly with few points.
Machine learning models learn the stress from 160 of the runs. The best model then predicts it for
10 000 random inputs in a tenth of a second, which gives the whole distribution of the stress.

![First principal stress in the membrane at the mean inputs](report/figures/sail.png)

## Results

Error of the models on 1000 simulated check points, drawn from the real distribution of the inputs. The stresses are
around 5300 kPa. The check points are outside the budget: they became possible when the simulator was rebuilt after the
course, and no model was trained or tuned on them.

| Model | MSE [kPa²] | RMSE [kPa] | Largest error [kPa] | MSE on 40 test points of the design |
|---|---|---|---|---|
| Support vector regression | 834 | 28.9 | 485 | 273 |
| Polynomial of degree 2 | 637 | 25.2 | **205** | 399 |
| **Gaussian process** | **532** | **23.1** | 303 | **157** |
| *With the settings of the first report:* | | | | |
| Support vector regression, stress in kPa | 8633 | 92.9 | 847 | 5550 |
| Gaussian process, one length scale for all inputs | 582 | 24.1 | 328 | 307 |

![Errors on the check points](report/figures/errors.png)

- **The Gaussian process is the best model inside the range of the training data; over all check points this is not
  shown.** Inside, its MSE is 202 kPa², against 368 for the support vector regression (difference 166, 95 % bootstrap
  interval 99 to 243) and 524 for the polynomial (322, 247 to 402). Over all points it also has the smallest MSE, but
  the intervals of the differences contain 0 (−26 to 747 and −152 to 317). On the 47 points outside, the polynomial is
  better.
- **The support vector regression needs a standardized stress.** `C` limits how strongly one training point can pull on
  the curve, in the unit of the output. In the first report, the largest `C`, 1000 kPa, was only 1.6 standard deviations of
  the stress, so the model underfits. With the same grid and a standardized stress, the MSE falls from 8633 to 834 kPa²,
  with a wider grid to 608.
- **The Gaussian process needs one length scale per input.** With one for all, it assumes that the stress depends equally
  smoothly on every input. Inside the training range, the MSE falls from 352 to 202 kPa² (interval of the difference 99 to
  204). Over all check points the gain is not shown (−225 to 255).
- **95 % of the maximal stresses lie between 4231 and 6656 kPa** (mean 5305, SD 618). On the check points, the Gaussian
  process and the simulator give means that differ by 2 kPa and quantiles that differ by less than 30 kPa.
- **The highest stresses are predicted too low**: all 7 above 7000 kPa, by 32 to 303 kPa. Inside the training range, the
  95 % prediction intervals are too wide (they contain 99.6 % of the stresses), outside they contain 94 %.

The comparison was planned with the settings of the first report. The better settings were chosen on the training points,
but tried only after those results were known. The planned comparison gives the same answer: the Gaussian process is better
than the polynomial inside the training range (interval 115 to 233), over all points it is not shown (−218 to 265).

![Distribution of the maximal stress](report/figures/stress_distribution.png)

There is one design and one split into training and test data, so small differences mean nothing.

On two pages: [report on this experiment](report/01_surrogate_comparison/01_surrogate_comparison_report.pdf)
([Markdown](report/01_surrogate_comparison/01_surrogate_comparison_report.md)).
All tables and figures: [`notebooks/02_results.ipynb`](notebooks/02_results.ipynb).

### Changes since the first report

The [first report](archive/Report_Computer_Experiment.pdf) and the original code are in [`archive/`](archive/README.md).
(The title of the report says "solar sail"; the structure is a sun sail, a shade canopy.) They contain four errors or
weak points, which are corrected here:

1. **The design was too narrow.** A formula had one square root too many, so the lognormal inputs varied about 30 % less
   than they should. The stress distribution hardly changes with the right design (report: mean 5312, SD 610 kPa), but
   the model looked too accurate: the report gives a test MSE of 80 kPa², but on the check points above, the same model
   has 731 kPa². With the right design and the better settings it is 157 and 532. That the new model is really better on
   the check points is not shown: the interval of the difference (−120 to 459) contains 0.
2. **The AIC did not measure the fit.** It used only the mean of each distribution, so gamma and lognormal differed only by
   the penalty for one parameter. With the likelihood, a shifted lognormal distribution fits the predicted stresses
   best; a shifted gamma distribution is close (ΔAIC 1.4).
3. **The support vector regression had an unscaled stress**, see above.
4. **The Gaussian process had one length scale for all six inputs**, see above.

## Method

| Step | Choice | Settings |
|---|---|---|
| Inputs | snow load (Gumbel), pre-stress of membrane, edge and support cables and Young's modulus (lognormal), Poisson's ratio (uniform) | `configs/inputs.yaml` |
| Design | 200 points, the budget of the course: Latin hypercube, spread out by a genetic algorithm | `configs/design.yaml` |
| Simulator | static, geometrically nonlinear finite element model in Kratos Multiphysics; output: largest first principal Cauchy stress in the membrane | `configs/simulator.yaml` |
| Models | support vector regression for a standardized stress and polynomial (tuned by 5-fold cross-validation), Gaussian process with one length scale per input (maximum likelihood); 160 training and 40 test points | `configs/model.yaml` |
| Evaluation | 1000 simulated check points; their MSE decides, as fixed before the results were known | `configs/evaluation.yaml` |
| Uncertainty | 10 000 random inputs through the best model; lognormal and gamma fits, compared by AIC | |

**The simulator is a reconstruction.** In the course, the group handed in the 200 points of its optimized Latin hypercube,
and the lecturers simulated them with their own Kratos model. This repository rebuilds that model from the course slides
and the course mesh. It gives all 200 stresses with an error of at most 0.5 kPa
([`docs/course_model.md`](docs/course_model.md)).

**Is a surrogate needed here?** Not really: one simulation takes about 0.3 s. That makes this a good test case, because the
surrogates can be checked against 1000 real simulations. The method pays off for models that run for hours.

## Setup

Python 3.12, with the exact package versions of the results:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[simulate,dev]" -c requirements-lock.txt
source .venv/bin/activate
```

Only new simulations need Kratos. Without it, leave out `simulate`: the simulated data and the trained models are in the
repository.

## Use a trained model

```python
import pandas as pd

from sunsail_uq.experiments import Run
from sunsail_uq.surrogates import predict

points = pd.DataFrame({"f_mem": [0.4], "sigma_mem": [4000], "E_mem": [600_000], "nu_mem": [0.4],
                       "sigma_edg": [353_678], "sigma_sup": [400_835]})   # kPa
model = Run("experiments/01_surrogate_comparison/r05_gpr_ard").load_model()
mean, sd = predict(model, points, return_std=True)   # 5223 and 20 kPa; the simulator gives 5227
```

## Reproduce

```bash
# metrics and plots of a trained model (seconds)
python scripts/evaluate.py experiments/01_surrogate_comparison/r05_gpr_ard

# train and evaluate all five models again, into a new folder (about a minute)
python scripts/run_hypothesis.py experiments/01_surrogate_comparison --out repeat

# one model with other settings
python scripts/train.py --name svr_wider --set surrogate=svr_standardized --set "svr_C=[1000, 10000]"

# the report again, from the records of the runs (the PDF needs pdflatex)
python scripts/make_report.py

# new data: 100 points, simulated in 4 processes (needs Kratos)
python scripts/make_design.py data/sim/design_100 --design optimized_lhs --points 100 --seed 7
python scripts/simulate.py data/sim/design_100 --workers 4
```

`run_hypothesis.py` makes and simulates the data of a plan if it is missing, and skips every finished step. It stops
if existing data or runs were made with other settings than the plan. Every run folder holds its settings, seed,
metrics, git commit and package versions.

The whole plan, started without data and models in a new environment, takes about 4 minutes on a laptop and gives exactly
the same data and metrics, whatever the number of processes. Another computer or another number of threads may round
differently.

## Repository

```
src/sunsail_uq/   the package
  config.py         YamlConfig: YAML files <-> read-only config objects; Paths
  inputs.py         the random inputs: mean and SD -> distribution
  design.py         optimized Latin hypercube, random points
  simulator.py      SunSailSimulator: six inputs -> stress (Kratos)
  datasets.py       load and save simulated points, training and test split
  surrogates.py     the models: tune, fit, predict
  evaluation.py     errors, prediction intervals, comparison of two models
  uncertainty.py    stress distribution, fits, AIC
  experiments.py    HypothesisPlan, Run
  plotting.py       all figures
configs/          default settings, one file per section
scripts/          make_design.py, simulate.py, train.py, evaluate.py, run_hypothesis.py (all four),
                  make_report.py
experiments/      one folder per plan (hypothesis.yaml), one run folder per model
notebooks/        01 simulator, 02 results
tests/            unit tests; regression tests against the course data and the original report
data/             mesh/: the finite element mesh of the course; sim/: the simulated data sets
docs/             course_model.md: what the course gives about the simulator, and what was inferred;
                  lecture_notes/, weekly_slides/: course material, by the lecturers and the student groups
report/           one short report per experiment; figures/: the figures of this page and the report
archive/          the original analysis, first report and slides
```

A variant is a change on the command line or in a plan, not a new file: `--set KEY=VALUE`.

## Tests

```bash
python -m pytest            # 97 tests, about a minute
python -m pytest -m slow    # all 200 points of the course, and the whole chain of scripts: about a minute
ruff check
```

## Next steps

Two questions of the course are open: how likely the stress exceeds the strength of the membrane, and which inputs matter
most. The first one needs more simulations with high stresses, where the surrogate is too low.

## Credits

Course: Prof. Dr. Katja Ickstadt, Dr. Henrike Weinert, Yassine Talleb and Carmen van Meegen, TU Dortmund University. They
provided the task, the computer model, its mesh and the 200 original simulations.
