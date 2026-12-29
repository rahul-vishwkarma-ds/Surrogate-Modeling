# Sun Sail: Surrogate Models for the Membrane Stress

Rahul Vishwkarma · Course project with Anirudh Parameswaran and Harsh Yadav, TU Dortmund · 29 December 2026

PDF: [01_surrogate_comparison_report.pdf](01_surrogate_comparison_report.pdf). Made by `scripts/make_report.py`.

## Question

How large does the stress in a garden sun sail get under a snow load, if load, pre-stress and material are uncertain? A finite element model gives the largest stress in the membrane for one set of six inputs. The course allowed 200 runs of it. An optimised Latin hypercube spreads these few runs evenly over the inputs, and surrogate models learn the stress from them. **Hypothesis:** on inputs drawn from their real distribution, a Gaussian process regression (GPR) predicts this stress more accurately than a support vector regression (SVR) and a polynomial. The mean squared error (MSE) on 1,000 further simulations decides; this was fixed before the results were known. They are outside the budget: they became possible when the simulator was rebuilt after the course, and no model was trained or tuned on them.

## Setup

| Simulator and data |  |
| --- | --- |
| Simulator | static, geometrically nonlinear finite element model in Kratos 10.4.4, rebuilt from the course material |
| Output | largest first principal stress in the membrane |
| Inputs | snow load (Gumbel); pre-stress of membrane, edge and support cables, Young's modulus (lognormal); Poisson's ratio (uniform); standardised for all models |
| Design | 200 points (the budget), optimised Latin hypercube (seed 1): 160 training, 40 test |
| Check points | 1,000 random points from the input distributions (seed 2) |
| Software | scikit-learn 1.10.0, Python 3.12.3; seed 2025 |

| Models |  |
| --- | --- |
| SVR | RBF kernel; best of 150 settings: C = 1000, ε = 1, γ = 0.01; C and ε in kPa |
| SVR † | same grid, but C and ε in standard deviations of the stress: C = 1000, ε = 0.001, γ = 0.01 |
| Polynomial | least squares; best of the degrees 1 to 6: 2 |
| Tuning | SVR, polynomial: 5-fold cross-validation |
| GPR | RBF kernel + noise term, maximum likelihood, 10 restarts; length scale 10.8 for all inputs |
| GPR † | one length scale per input, from 4.5 (pre-stress of the membrane) to 1000 (Poisson's ratio) |

## Comparison of the models

| Model | MSE training (160) | MSE test (40) | MSE all (1,000) | MSE inside (953) | MSE outside (47) | RMSE | Max. error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Support vector regression | 6854 | 5550 | 8633 | 5258 | 77072 | 92.9 | 847 |
| Polynomial regression | 363 | 399 | 637 | 524 | **2931** | 25.2 | **205** |
| Gaussian process regression | 207 | 307 | 582 | 352 | 5243 | 24.1 | 328 |
| SVR, standardised stress † | 121 | 273 | 834 | 368 | 10290 | 28.9 | 485 |
| GPR, one length scale per input † | **111** | **157** | **532** | **202** | 7218 | **23.1** | 303 |

MSE and RMSE of the stress in kPa² and kPa; bold = best. Inside / outside: check points inside the range of the training data in all six inputs, or outside in at least one. † Added after the results of the three planned models were known.

## Findings

**Of the three planned models, the Gaussian process has the smallest MSE, but the polynomial is about as good.** The difference of 56 kPa² has a 95 % bootstrap interval from −218 to 265, so the hypothesis is not shown against the polynomial. Inside the training range the Gaussian process is better (difference 172, interval 115 to 233); the 47 points outside do not decide it.

**The support vector regression is far behind because the stress was not scaled, not because of the method.** C limits how strongly one training point can pull on the curve, in the unit of the output. The largest C of the grid, 1000 kPa, is only 1.6 standard deviations of the stress, so the model underfits: 147 of the 159 support vectors are at this limit. With the same grid and a standardised stress, the MSE falls from 8633 to 834 kPa², with a wider grid to 608. The Gaussian process is not shown to be better than either (intervals −64 to 722 and −102 to 120).

**The Gaussian process gets better with one length scale per input, but only inside the training range.** With one for all, it assumes that the stress depends equally smoothly on every input. In fact it depends least smoothly on the pre-stress of the membrane and the edge cables, and hardly at all on Poisson's ratio. Inside the range the MSE falls from 352 to 202 (difference 150, interval 99 to 204). Over all check points the gain is not shown (interval −225 to 255), and outside the range the polynomial is better.

![Errors on the check points: simulated minus predicted stress. The stresses are around 5300 kPa.](../figures/errors.png)

Errors on the check points: simulated minus predicted stress. The stresses are around 5300 kPa.

## Stress distribution

![Predicted and simulated largest stresses in the membrane.](../figures/stress_distribution.png)

Predicted and simulated largest stresses in the membrane.

| Stress [kPa] | GPR, all | GPR, check | Kratos, check |
| --- | ---: | ---: | ---: |
| Mean | 5306 | 5317 | 5318 |
| Standard deviation | 618 | 620 | 626 |
| 2.5 % quantile | 4238 | 4257 | 4243 |
| 25 % quantile | 4864 | 4889 | 4890 |
| Median | 5262 | 5290 | 5288 |
| 75 % quantile | 5689 | 5697 | 5692 |
| 97.5 % quantile | 6649 | 6660 | 6674 |

All: 10,000 random inputs. Check: the 1,000 of them that were also simulated with Kratos.

| Distribution | Parameters | AIC | ΔAIC |
| --- | ---: | ---: | ---: |
| Lognormal with a shift | 3 | 156551.1 | 0.0 |
| Gamma with a shift | 3 | 156554.0 | 2.9 |
| Lognormal | 2 | 156575.0 | 23.9 |
| Gamma | 2 | 156645.8 | 94.7 |

Maximum likelihood fits to the 10,000 predicted stresses; a smaller AIC is better.

**95 % of the largest stresses lie between 4238 and 6649 kPa.** The mean is 5306 kPa, the standard deviation 618 kPa.

**Surrogate and simulator agree on the distribution.** On the 1,000 check points their means differ by 0.5 kPa and the quantiles in the table by at most 14 kPa. The Gaussian process with one length scale per input gives nearly the same distribution for the 10,000 inputs (mean 5305, standard deviation 618, 95 % between 4231 and 6656 kPa).

**The Gaussian process does not know where it extrapolates badly.** Its 95 % prediction intervals contain 98.5 % of the simulated stresses inside the training range, but only 87 % outside. It predicts 6 of the 7 stresses above 7000 kPa too low, by 77 to 328 kPa.

**A lognormal distribution with a shift fits the predicted stresses best.** A gamma distribution with a shift is close (ΔAIC = 2.9). Both are clearly better than the same distributions without a shift.

## What changed since the first report

**The design was too narrow.** A formula had one square root too many, so the lognormal inputs varied about 30 % less than they should. The stress distribution hardly changes with the right design (first report: mean 5312, standard deviation 610 kPa), but the model looked too accurate: its test MSE was 80 kPa², on the check points it is 731. The new model has 307 and 582. That it is really better on the check points is not shown (difference 150, interval −44 to 319).

**The AIC did not measure the fit.** It used only the mean of each distribution, so lognormal and gamma differed only by the penalty for one parameter. Now it uses the likelihood.

**Two models were not at their best.** The first report used the same settings as the planned models here: an unscaled stress for the support vector regression, which was the worst model there as well, and one length scale for the Gaussian process.

**The simulator is new.** In the course, the lecturers ran their own Kratos model. The rebuilt one gives all 200 stresses of the course with an error of at most 0.5 kPa. This made the check points possible, beyond the budget of the course.

## Limits

All results rest on one design, one split and one set of check points; the bootstrap intervals cover only the choice of the check points. The models marked † and the wider grid were tried after the results of the planned models were known. The probability that the stress exceeds the strength of the membrane is still open: it needs more simulations with high stresses, where the surrogate is too low. One simulation takes only about 0.3 s, so a surrogate is not really needed here. That makes this a good test case: the models can be checked against 1,000 real simulations.
