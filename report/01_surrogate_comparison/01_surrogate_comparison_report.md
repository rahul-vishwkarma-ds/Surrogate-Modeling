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
| Inputs | snow load (Gumbel); pre-stress of membrane, edge and support cables, Young's modulus (lognormal); Poisson's ratio (uniform); all standardised |
| Design | 200 points (the budget), optimised Latin hypercube (seed 1): 160 training, 40 test |
| Check points | 1,000 random points of the inputs (seed 2) |
| Software | scikit-learn 1.10.0, Python 3.12.3; seed 2025 |

| Models |  |
| --- | --- |
| SVR | RBF kernel, standardised stress; best of 150 settings: C = 1000, ε = 0.001 (standard deviations), γ = 0.01 |
| Polynomial | least squares; best of the degrees 1 to 6: 2 |
| Tuning | SVR, polynomial: 5-fold cross-validation |
| GPR | RBF kernel + noise term, maximum likelihood, 10 restarts; one length scale per input, from 4.5 (pre-stress of the membrane) to 1000 (Poisson's ratio) |
| First report | SVR with the stress in kPa: C = 1000, ε = 1, γ = 0.01; GPR with one length scale for all inputs: 10.8 |

## Comparison of the models

**Improved settings**

| Model | MSE training (160) | MSE test (40) | MSE all (1,000) | MSE inside (953) | MSE outside (47) | RMSE | Max. error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Support vector regression | 121 | 273 | 834 | 368 | 10290 | 28.9 | 485 |
| Polynomial regression | 363 | 399 | 637 | 524 | **2931** | 25.2 | **205** |
| Gaussian process regression | **111** | **157** | **532** | **202** | 7218 | **23.1** | 303 |

**Settings of the first report (the polynomial is the same)**

| Model | MSE training (160) | MSE test (40) | MSE all (1,000) | MSE inside (953) | MSE outside (47) | RMSE | Max. error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SVR, stress in kPa | 6854 | 5550 | 8633 | 5258 | 77072 | 92.9 | 847 |
| GPR, one length scale | 207 | 307 | 582 | 352 | 5243 | 24.1 | 328 |

MSE and RMSE of the stress in kPa² and kPa; bold = best. Inside / outside: check points inside the range of the training data in all six inputs, or outside in at least one.

## Findings

**The Gaussian process is the best model inside the training range; over all check points this is not shown.** Inside, its MSE is 202, against 368 for the SVR (difference 166, 95 % bootstrap interval 99 to 243) and 524 for the polynomial (322, 247 to 402). Over all points it also has the smallest MSE, but the intervals of the differences contain 0 (−26 to 747 and −152 to 317). On the 47 points outside, the polynomial is better.

**The support vector regression needs a standardised stress.** C limits how strongly one training point can pull on the curve, in the unit of the output. In the first report, the largest C, 1000 kPa, was only 1.6 standard deviations of the stress, so the model underfits: 147 of the 159 support vectors are at this limit. With the same grid and a standardised stress, the MSE falls from 8633 to 834 kPa², with a wider grid to 608.

**The Gaussian process needs one length scale per input.** With one for all, it assumes that the stress depends equally smoothly on every input. In fact it depends least smoothly on the pre-stress of the membrane and the edge cables, and hardly at all on Poisson's ratio. Inside the range the MSE falls from 352 to 202 (interval of the difference 99 to 204); over all check points the gain is not shown (−225 to 255).

![Errors on the check points: simulated minus predicted stress. The stresses are around 5300 kPa.](../figures/errors.png)

Errors on the check points: simulated minus predicted stress. The stresses are around 5300 kPa.

## Stress distribution

![Predicted and simulated largest stresses in the membrane.](../figures/stress_distribution.png)

Predicted and simulated largest stresses in the membrane.

| Stress [kPa] | GPR, all | GPR, check | Kratos, check |
| --- | ---: | ---: | ---: |
| Mean | 5305 | 5316 | 5318 |
| Standard deviation | 618 | 619 | 626 |
| 2.5 % quantile | 4231 | 4256 | 4243 |
| 25 % quantile | 4864 | 4888 | 4890 |
| Median | 5262 | 5287 | 5288 |
| 75 % quantile | 5691 | 5693 | 5692 |
| 97.5 % quantile | 6656 | 6647 | 6674 |

All: 10,000 random inputs. Check: the 1,000 of them that were also simulated with Kratos.

| Distribution | Parameters | AIC | ΔAIC |
| --- | ---: | ---: | ---: |
| Lognormal with a shift | 3 | 156557.7 | 0.0 |
| Gamma with a shift | 3 | 156559.2 | 1.4 |
| Lognormal | 2 | 156576.0 | 18.2 |
| Gamma | 2 | 156639.9 | 82.2 |

Maximum likelihood fits to the 10,000 predicted stresses; a smaller AIC is better.

**95 % of the largest stresses lie between 4231 and 6656 kPa.** The mean is 5305 kPa, the standard deviation 618 kPa.

**Surrogate and simulator agree on the distribution.** On the 1,000 check points their means differ by 1.7 kPa and the quantiles in the table by at most 27 kPa. With one length scale for all inputs, the Gaussian process gives nearly the same distribution (95 % between 4238 and 6649 kPa).

**The highest stresses are predicted too low.** This holds for all 7 simulated stresses above 7000 kPa, by 32 to 303 kPa; 6 of these points lie outside the training range. The 95 % prediction intervals contain 94 % of the stresses outside the range and 99.6 % inside. There they are too wide: the noise term is at its lower limit, 19 kPa, although the simulator has no noise.

**A lognormal distribution with a shift fits the predicted stresses best.** A gamma distribution with a shift is close (ΔAIC = 1.4). Both are clearly better than the same distributions without a shift.

## What changed since the first report

**The design was too narrow.** A formula had one square root too many, so the lognormal inputs varied about 30 % less than they should. The stress distribution hardly changes with the right design (first report: mean 5312, standard deviation 610 kPa), but the model looked too accurate: its test MSE was 80 kPa², on the check points it is 731. The new model has 157 and 532. That it is really better on the check points is not shown (difference 200, interval −120 to 459).

**The AIC did not measure the fit.** It used only the mean of each distribution, so lognormal and gamma differed only by the penalty for one parameter. Now it uses the likelihood.

**Two models had poor settings.** The stress was not scaled for the support vector regression, and the Gaussian process had one length scale for all inputs. The comparison was planned with these settings and gives the same answer as page 1: the Gaussian process is better than the polynomial inside the training range (interval 115 to 233), over all check points it is not shown (−218 to 265).

**The simulator is new.** In the course, the lecturers ran their own Kratos model. The rebuilt one gives all 200 stresses of the course with an error of at most 0.5 kPa. This made the check points possible, beyond the budget of the course.

## Limits

All results rest on one design, one split and one set of check points; the bootstrap intervals cover only the choice of the check points. The improved settings were chosen on the training points, but tried only after the results of the planned models were known. The probability that the stress exceeds the strength of the membrane is still open: it needs more simulations with high stresses, where the surrogate is too low. One simulation takes only about 0.3 s, so a surrogate is not really needed here. That makes this a good test case: the models can be checked against 1,000 real simulations.
