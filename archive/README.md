# Archive

The original analysis of the course project (January 2026), as it was handed in. Nothing here is needed to use the
project; the regression tests compare the package with it.

| File | What it is |
|---|---|
| `Report_Computer_Experiment.pdf` | The project report by Rahul Vishwkarma; corrected results: [`report/01_surrogate_comparison/01_surrogate_comparison_report.pdf`](../report/01_surrogate_comparison/01_surrogate_comparison_report.pdf) |
| `Project_2_Presentation_Computer_Experiment.pdf` | The slides of the group |
| `README_original.md` | The first README of the repository |
| `Week_5_Surrogate_model_fitting.ipynb` | The notebook that was handed in: three models, Monte Carlo, distribution fits |
| `Source_code.ipynb`, `code_source.py` | Later versions of the same analysis |
| `lhs_optimizer.py` | Design of the experiment: genetic algorithm for an optimized Latin hypercube |
| `design.csv` | A design made with it, not the one that was simulated |
| `design_out.csv` | The 200 points of the report: the optimized design that the group handed in, with the maximal stresses that the lecturers simulated for it |
| `sample_points.csv` | The 10 000 Monte Carlo points of the report |
| `specs.csv` | Mean and SD of the inputs |
| `gpr.pkl` | The Gaussian process of the report |
| `results/`, `images/`, `correlation_heatmap.png` | Figures |
| `sunsail.py` | 3D view of the mesh (the mesh is now in `data/mesh/`) |
| `surrogate_models.html`, `notebook_to_medium/` | The notebook as a web page, and the script that made it |

The scripts look for the data files in their own folder.

## Two errors in the original analysis

1. **The design is too narrow.** `get_lognormal_params` in `lhs_optimizer.py` takes one square root too many, so the
   lognormal inputs vary about 30 % less than they should (membrane pre-stress: SD 563 instead of 800 kPa). The Monte Carlo
   points are right. 22 % of them lie outside the range of the training data in at least one input, where the models
   extrapolate.
2. **The AIC does not measure the fit.** `n * log(RSS / n) + 2 k` uses only the mean of each fitted distribution, and both
   means are the same. The reported difference of 2 between gamma and lognormal is only the penalty for the third
   parameter of the gamma distribution.

The structure is a sun sail (shade canopy) under a snow load. "Solar sail" in the title of the report and the slides is a
mistake.
