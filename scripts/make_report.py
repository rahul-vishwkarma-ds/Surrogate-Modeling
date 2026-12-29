r"""
make_report.py
==============
The short report on experiment 01. Page 1: question, setup, comparison of the models, findings.
Page 2: the stress distribution from the best model, and what changed since the first report.

    python scripts/make_report.py   # -> report/01_surrogate_comparison/01_surrogate_comparison_report.{pdf,tex,md}

Every number comes from the run folders, the simulated data and the models. The text is written here: read it
again when the numbers change. The plots are those of the notebooks (report/figures). The PDF needs pdflatex.
"""

import re
import shutil
import subprocess

import numpy as np
import pandas as pd

from sunsail_uq.config import PROJECT_ROOT, Paths
from sunsail_uq.datasets import DESIGN_INFO, OUTPUT, load_info, load_simulated, split
from sunsail_uq.evaluation import error_metrics, inside_range, mse_difference
from sunsail_uq.experiments import HypothesisPlan, Run
from sunsail_uq.surrogates import ModelConfig, fit_surrogate, predict

EXPERIMENT = "01_surrogate_comparison"
NAME = f"{EXPERIMENT}_report"
OUT_DIR = PROJECT_ROOT / "report" / EXPERIMENT
FIGURES = "../figures"   # from OUT_DIR
TITLE = "Sun Sail: Surrogate Models for the Membrane Stress"
AUTHOR = ("Rahul Vishwkarma · Course project with Anirudh Parameswaran and Harsh Yadav, TU Dortmund · 29 December 2026")
MODELS = {"r01_svr": "Support vector regression", "r02_polynomial": "Polynomial regression",
          "r03_gpr": "Gaussian process regression", "r04_svr_standardized": "SVR, standardised stress †"}
STATISTICS = {"mean": "Mean", "sd": "Standard deviation", "q0.025": "2.5 % quantile", "q0.25": "25 % quantile",
              "q0.5": "Median", "q0.75": "75 % quantile", "q0.975": "97.5 % quantile"}

PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern,microtype}
\usepackage[margin=1.4cm,top=1.1cm,bottom=1.0cm]{geometry}
\usepackage{xcolor}
\usepackage{amsmath,booktabs,graphicx,tabularx}
\definecolor{accent}{HTML}{1F3A7A}   % headings
\pagestyle{empty}
\setlength{\parindent}{0pt}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\renewcommand{\arraystretch}{1.1}
\newcommand{\head}[1]{\vspace{5pt}{\large\bfseries\color{accent} #1}\par\vspace{-3pt}{\color{accent}\rule{\linewidth}{0.6pt}}\par\vspace{2pt}}
"""


def collect():
    """All numbers of the report that are not already in the records of the runs."""
    paths, cfg = Paths.from_yaml(), ModelConfig.from_yaml()
    plan = HypothesisPlan.from_folder(paths.experiments_dir / EXPERIMENT)
    runs = {label: Run(plan.folder / label) for label in MODELS}
    training, test = split(load_simulated(paths.training_data), cfg.test_size, cfg.split_seed)
    check = load_simulated(paths.check_data)
    simulated, inside = check[OUTPUT].to_numpy(), inside_range(check, training)
    predicted = {label: predict(run.load_model(), check) for label, run in runs.items()}
    best = predicted["r03_gpr"]

    svr = runs["r01_svr"].load_model()[-1]
    # chosen by cross-validation from a wider grid in notebooks/02_results.ipynb
    wider = ModelConfig.from_yaml(surrogate="svr_standardized", svr_C=[10_000], svr_epsilon=[0.03],
                                  svr_gamma=[0.003])
    wider_svr = predict(fit_surrogate(training, wider, plan.seed)[0], check)
    first_training, first_test = split(pd.read_csv(PROJECT_ROOT / "archive/design_out.csv"),
                                       cfg.test_size, cfg.split_seed)
    first, _ = fit_surrogate(first_training, cfg, plan.seed)   # the GPR of the first report
    high = simulated > 7000
    too_low = (simulated - best)[high & (simulated > best)]
    return {
        "runs": runs, "cfg": cfg, "plan": plan, "sizes": (len(training), len(test), len(check)),
        "n_inside": inside.sum(), "design": load_info(paths.training_data, DESIGN_INFO),
        "polynomial": mse_difference(simulated, predicted["r02_polynomial"], best, seed=0),
        "polynomial_inside": mse_difference(simulated[inside], predicted["r02_polynomial"][inside],
                                            best[inside], seed=0),
        "stress_sd": training[OUTPUT].std(ddof=0),
        "at_limit": (np.sum(np.abs(svr.dual_coef_) >= svr.C * (1 - 1e-6)), len(svr.support_)),
        "standardized": mse_difference(simulated, predicted["r04_svr_standardized"], best, seed=0),
        "wider_mse": error_metrics(simulated, wider_svr)["mse"],
        "wider": mse_difference(simulated, wider_svr, best, seed=0),
        "high": (len(too_low), high.sum(), too_low.min(), too_low.max()),
        "first_test": error_metrics(first_test[OUTPUT], predict(first, first_test))["mse"],
        "first_check": error_metrics(simulated, predict(first, check))["mse"],
        "first": mse_difference(simulated, predict(first, check), best, seed=0),
    }


def interval(difference):
    return f"{difference['low']:.0f} to {difference['high']:.0f}".replace("-", "−")


def question(r):
    return (
        "How large does the stress in a garden sun sail get under a snow load, if load, pre-stress and material "
        "are uncertain? A finite element model gives the largest stress in the membrane for one set of six inputs. "
        f"The course allowed {sum(r['sizes'][:2])} runs of it. An optimised Latin hypercube spreads these few runs "
        f"evenly over the inputs, and surrogate models learn the stress from them. **Hypothesis:** on inputs drawn from "
        "their real distribution, a Gaussian process regression (GPR) predicts this stress more accurately "
        f"than a support vector regression (SVR) and a polynomial. The mean squared error (MSE) on {r['sizes'][2]:,} further "
        "simulations decides; this was fixed before the results were known. They are outside the budget: they became "
        "possible when the simulator was rebuilt after the course, and no model was trained or tuned on them.")


def setup(r):
    """(simulator and data, models) as lists of (name, text)"""
    n_training, n_test, n_check = r["sizes"]
    cfg, versions = r["cfg"], r["runs"]["r03_gpr"].info["versions"]
    svr, polynomial, gpr, standardized = (run.tuning["chosen"] for run in r["runs"].values())
    combinations = len(cfg.svr_C) * len(cfg.svr_epsilon) * len(cfg.svr_gamma)
    degrees = cfg.polynomial_degrees
    return [
        ("Simulator", f"static, geometrically nonlinear finite element model in Kratos {versions['KratosMultiphysics']}, "
                      "rebuilt from the course material"),
        ("Output", "largest first principal stress in the membrane"),
        ("Inputs", "snow load (Gumbel); pre-stress of membrane, edge and support cables, Young's modulus "
                   "(lognormal); Poisson's ratio (uniform)"),
        ("Design", f"{n_training + n_test} points (the budget), optimised Latin hypercube (seed "
                   f"{r['design']['seed']}): {n_training} training, {n_test} test"),
        ("Check points", f"{n_check:,} random points from the input distributions (seed {r['plan'].check_data.seed})"),
    ], [
        ("SVR", f"RBF kernel; best of {combinations} settings: C = {svr['C']:g}, ε = {svr['epsilon']:g}, "
                f"γ = {svr['gamma']:g}; C and ε in kPa"),
        ("SVR †", f"the same settings to choose from, but C and ε in standard deviations of the stress: "
                  f"C = {standardized['C']:g}, ε = {standardized['epsilon']:g}, γ = {standardized['gamma']:g}"),
        ("Polynomial", f"least squares; best of the degrees {degrees[0]} to {degrees[-1]}: {polynomial['degree']}"),
        ("Tuning", f"SVR and polynomial: {cfg.cv_folds}-fold cross-validation on the training points"),
        ("GPR", f"RBF kernel + noise term, maximum likelihood, {cfg.gpr_restarts} restarts; length scale "
                f"{gpr['length_scale']:.1f}"),
        ("Inputs", "standardised for all models"),
        ("Software", f"scikit-learn {versions['scikit-learn']}, Python {versions['python']}; seed {r['plan'].seed}"),
    ]


def comparison(r):
    """Header and rows of the main table; the best value of each column in bold."""
    n_training, n_test, n_check = r["sizes"]
    header = ["Model", f"Training ({n_training})", f"Test ({n_test})", f"All ({n_check:,})",
              f"Inside ({r['n_inside']})", f"Outside ({n_check - r['n_inside']})", "RMSE", "Max. error"]
    columns = [("training", "mse"), ("test", "mse"), ("check", "mse"), ("check_inside_training_range", "mse"),
               ("check_outside_training_range", "mse"), ("check", "rmse"), ("check", "max_error")]
    values = np.array([[run.metrics[part][key] for part, key in columns] for run in r["runs"].values()])
    digits = [0, 0, 0, 0, 0, 1, 0]
    rows = [[name, *(f"**{value:.{d}f}**" if value == lowest else f"{value:.{d}f}"
                     for value, lowest, d in zip(line, values.min(axis=0), digits, strict=True))]
            for name, line in zip(MODELS.values(), values, strict=True)]
    return header, rows


def findings(r):
    coverage = r["runs"]["r03_gpr"].metrics["interval_coverage"]
    svr, standardized = (r["runs"][label].metrics for label in ("r01_svr", "r04_svr_standardized"))
    at_limit, n_vectors = r["at_limit"]
    low, n_high, smallest, largest = r["high"]
    return [
        ("The Gaussian process has the smallest MSE, but the polynomial is about as good.",
         f"The difference of {r['polynomial']['difference']:.0f} kPa² has a 95 % bootstrap interval from "
         f"{interval(r['polynomial'])}, so the hypothesis is not shown against the polynomial. Inside the training "
         f"range the Gaussian process is better (difference {r['polynomial_inside']['difference']:.0f}, interval "
         f"{interval(r['polynomial_inside'])}); the {r['sizes'][2] - r['n_inside']} points outside "
         "do not decide it."),
        ("The support vector regression is far behind because the stress was not scaled, not because of the method.",
         f"C limits how strongly one training point can pull on the curve, in the unit of the output. The largest C of "
         f"the grid, 1000 kPa, is only {1000 / r['stress_sd']:.1f} standard deviations of the stress: {at_limit} of the "
         f"{n_vectors} support vectors are at this limit, and the model underfits (training MSE "
         f"{svr['training']['mse']:.0f}). With the same grid and a standardised stress, the MSE falls from "
         f"{svr['check']['mse']:.0f} to {standardized['check']['mse']:.0f} kPa². With a wider grid it is "
         f"{r['wider_mse']:.0f}, about as good as the other two. The Gaussian process is not shown to be better than "
         f"either (differences {r['standardized']['difference']:.0f}, interval {interval(r['standardized'])}, and "
         f"{r['wider']['difference']:.0f}, interval {interval(r['wider'])})."),
        ("The Gaussian process does not know where it extrapolates badly.",
         f"Its 95 % prediction intervals contain {100 * coverage['check_inside_training_range']:.1f} % of the "
         f"simulated stresses inside the training range, but only "
         f"{100 * coverage['check_outside_training_range']:.0f} % outside. It predicts {low} of the {n_high} "
         f"stresses above 7000 kPa too low, by {smallest:.0f} to {largest:.0f} kPa."),
    ]


def distribution(r):
    """Table of the stress distribution, table of the fits, findings."""
    metrics = r["runs"]["r03_gpr"].metrics
    drawn, checked, simulated = (metrics["stress_distribution"][key] for key in
                                 ("monte_carlo_predicted", "check_predicted", "check_simulated"))
    stresses = [[name, *(f"{part[key]:.0f}" for part in (drawn, checked, simulated))]
                for key, name in STATISTICS.items()]
    fits = [[name.replace("_shifted", " with a shift").capitalize(), str(fit["k"]), f"{fit['aic']:.1f}",
             f"{fit['delta_aic']:.1f}"] for name, fit in metrics["distribution_fits"].items()]
    second = metrics["distribution_fits"]["gamma_shifted"]["delta_aic"]
    quantiles = max(abs(checked[key] - simulated[key]) for key in STATISTICS if key.startswith("q"))
    return (["Stress [kPa]", "GPR, all", "GPR, check", "Kratos, check"], stresses), \
        (["Distribution", "Parameters", "AIC", "ΔAIC"], fits), [
        (f"95 % of the largest stresses lie between {drawn['q0.025']:.0f} and {drawn['q0.975']:.0f} kPa.",
         f"The mean is {drawn['mean']:.0f} kPa, the standard deviation {drawn['sd']:.0f} kPa."),
        ("Surrogate and simulator agree on the distribution.",
         f"On the {simulated['n']:,} check points their means differ by "
         f"{abs(checked['mean'] - simulated['mean']):.1f} kPa and the quantiles in the table by at most "
         f"{quantiles:.0f} kPa."),
        ("A lognormal distribution with a shift fits the predicted stresses best.",
         f"A gamma distribution with a shift is close (ΔAIC = {second:.1f}). Both are clearly better than the same "
         "distributions without a shift.")]


def changes(r):
    gpr, first = r["runs"]["r03_gpr"].metrics, r["first"]
    return [
        ("The design was too narrow.",
         "A formula had one square root too many, so the lognormal inputs varied about 30 % less than they should. "
         "The stress distribution hardly changes with the right design (first report: mean 5312, standard deviation "
         f"610 kPa), but the model looked too accurate: its test MSE was {r['first_test']:.0f} kPa², on the check "
         f"points it is {r['first_check']:.0f}. The new model has {gpr['test']['mse']:.0f} and "
         f"{gpr['check']['mse']:.0f}. That it is really better on the check points is not shown (difference "
         f"{first['difference']:.0f}, interval {interval(first)})."),
        ("The AIC did not measure the fit.",
         "It used only the mean of each distribution, so lognormal and gamma differed only by the penalty for one "
         "parameter. Now it uses the likelihood."),
        ("The support vector regression is not a weak method here.",
         "In the first report it was the worst model as well. It had the same unscaled stress and the same grid, and it "
         "also chose the largest C."),
        ("The simulator is new.",
         "In the course, the lecturers ran their own Kratos model. The rebuilt one gives all 200 stresses of the "
         "course with an error of at most 0.5 kPa. This made the check points possible, beyond the budget of the course."),
    ]


LIMITS = (
    "All results rest on one design, one split and one set of check points; the bootstrap intervals cover only the "
    "choice of the check points. The two SVR with a standardised stress were tried after the results were known. The probability that the stress exceeds the strength of the membrane is still open: "
    "it needs more simulations with high stresses, where the surrogate is too low. One simulation takes only about "
    "0.3 s, so a surrogate is not really needed here. That makes this a good test case: the models can be checked "
    "against 1,000 real simulations.")
NOTE = ("MSE and RMSE of the stress in kPa² and kPa; bold = best. Inside / outside: check points inside the range of the "
        "training data in all six inputs, or outside in at least one. † Added after the results of the other three were "
        "known.")
STRESS_NOTE = "All: 10,000 random inputs. Check: the 1,000 of them that were also simulated with Kratos."
FIT_NOTE = "Maximum likelihood fits to the 10,000 predicted stresses; a smaller AIC is better."
CAPTIONS = {"errors": "Errors on the check points: simulated minus predicted stress. The stresses are around 5300 kPa.",
            "stress_distribution": "Predicted and simulated largest stresses in the membrane.",
            "sail": "The sun sail: first principal stress at the mean inputs."}


# ---------------------------------------------------------------- LaTeX

def tex(text):
    """Plain text with **bold** -> LaTeX."""
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    for old, new in {" %": r"\,\%", "²": r"$^2$", "·": r"\textperiodcentered{}", "Δ": r"$\Delta$",
                     "ε": r"$\varepsilon$", "γ": r"$\gamma$", " = ": "~=~", "−": "$-$", "†": r"\textsuperscript{\dag}"}.items():
        text = text.replace(old, new)
    return text


def tex_lines(rows):
    return "\n".join(" & ".join(tex(cell) for cell in row) + r" \\" for row in rows)


def tex_header(cells):
    return " & ".join(rf"\textbf{{\color{{accent}}{tex(cell)}}}" for cell in cells) + r" \\"


def tex_setup(title, rows):
    return rf"""\begin{{minipage}}[t]{{0.485\linewidth}}
\begin{{tabularx}}{{\linewidth}}[t]{{@{{}}lL@{{}}}}
\multicolumn{{2}}{{@{{}}l}}{{\textbf{{\color{{accent}}{title}}}}} \\
\midrule
{tex_lines(rows)}
\bottomrule
\end{{tabularx}}
\end{{minipage}}"""


def tex_table(header, rows):
    return rf"""\begin{{tabular}}[t]{{@{{}}l{"r" * (len(header) - 1)}@{{}}}}
{tex_header(header)}
\midrule
{tex_lines(rows)}
\bottomrule
\end{{tabular}}"""


def tex_findings(pairs):
    return "\n\n\\vspace{2pt}\n".join(rf"\textbf{{\color{{accent}}{tex(title)}}} {tex(text)}" for title, text in pairs)


def tex_figure(name, width):
    return rf"\includegraphics[width={width}\linewidth]{{{FIGURES}/{name}.png}}\\[-1pt]{{\footnotesize {tex(CAPTIONS[name])}}}\par"


def latex(r):
    data, models = setup(r)
    header, rows = comparison(r)
    stresses, fits, distribution_findings = distribution(r)
    return rf"""% Source of {NAME}.pdf, made by scripts/make_report.py: change it there.
{PREAMBLE}
\begin{{document}}

{{\LARGE\bfseries\color{{accent}} {TITLE}}}\par\vspace{{2pt}}
{{\small {tex(AUTHOR)}}}

\head{{Question}}
\small
{tex(question(r))}

\head{{Setup}}
\footnotesize
{tex_setup("Simulator and data", data)}\hfill
{tex_setup("Models", models)}

\head{{Comparison of the models}}
\setlength{{\tabcolsep}}{{4.5pt}}
\begin{{tabular}}{{@{{}}lrrrrrrr@{{}}}}
 & \multicolumn{{2}}{{c}}{{\textbf{{\color{{accent}}MSE, design}}}} & \multicolumn{{3}}{{c}}{{\textbf{{\color{{accent}}MSE, check points}}}} & \multicolumn{{2}}{{c}}{{\textbf{{\color{{accent}}Check points}}}} \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-6}}\cmidrule(l){{7-8}}
{tex_header(header)}
\midrule
{tex_lines(rows)}
\bottomrule
\end{{tabular}}

\vspace{{2pt}}
{tex(NOTE)}

\head{{Findings}}
\small
{tex_findings(findings(r))}

\head{{Errors}}
\begingroup\centering
{tex_figure("errors", 0.98)}
\endgroup

\newpage
{{\LARGE\bfseries\color{{accent}} From the Best Model to the Stress Distribution}}\par\vspace{{2pt}}
{{\small Gaussian process regression \textperiodcentered{{}} 10,000 random inputs from their distributions}}

\head{{Stress distribution}}
\begin{{minipage}}[c]{{0.52\linewidth}}\centering
{tex_figure("stress_distribution", 1)}
\end{{minipage}}\hfill
\begin{{minipage}}[c]{{0.46\linewidth}}\centering
{tex_figure("sail", 1)}
\end{{minipage}}

\vspace{{8pt}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{minipage}}[t]{{0.55\linewidth}}
{tex_table(*stresses)}

\vspace{{3pt}}
{tex(STRESS_NOTE)}
\end{{minipage}}\hfill
\begin{{minipage}}[t]{{0.42\linewidth}}
{tex_table(*fits)}

\vspace{{3pt}}
{tex(FIT_NOTE)}
\end{{minipage}}

\head{{Findings}}
\small
{tex_findings(distribution_findings)}

\head{{What changed since the first report}}
{tex_findings(changes(r))}

\head{{Limits}}
{tex(LIMITS)}

\end{{document}}
"""


# ---------------------------------------------------------------- Markdown

def md_table(header, rows):
    lines = [header, ["---", *["---:"] * (len(header) - 1)], *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def md_figure(name):
    return f"![{CAPTIONS[name]}]({FIGURES}/{name}.png)"


def markdown(r):
    data, models = setup(r)
    header, rows = comparison(r)
    header[1:6] = [f"MSE {cell[0].lower()}{cell[1:]}" for cell in header[1:6]]
    stresses, fits, distribution_findings = distribution(r)

    def texts(pairs):
        return [f"**{title}** {text}" for title, text in pairs]

    return "\n\n".join([
        f"# {TITLE}", AUTHOR, f"PDF: [{NAME}.pdf]({NAME}.pdf). Made by `scripts/make_report.py`.",
        "## Question", question(r),
        "## Setup", md_table(["Simulator and data", ""], data).replace("---:", "---"),
        md_table(["Models", ""], models).replace("---:", "---"),
        "## Comparison of the models", md_table(header, rows), NOTE,
        "## Findings", *texts(findings(r)), md_figure("errors"), CAPTIONS["errors"],
        "## Stress distribution", md_figure("stress_distribution"), CAPTIONS["stress_distribution"],
        md_table(*stresses), STRESS_NOTE, md_table(*fits), FIT_NOTE, *texts(distribution_findings),
        "## What changed since the first report", *texts(changes(r)),
        "## Limits", LIMITS]) + "\n"


def main():
    results = collect()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{NAME}.tex").write_text(latex(results))
    (OUT_DIR / f"{NAME}.md").write_text(markdown(results))
    if shutil.which("pdflatex") is None:
        raise SystemExit("pdflatex not found: .tex and .md are written, but no PDF")
    done = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{NAME}.tex"],
                          cwd=OUT_DIR, capture_output=True, text=True, errors="replace")
    if done.returncode:
        raise SystemExit(done.stdout[-2000:])
    for ending in ("aux", "log"):
        (OUT_DIR / f"{NAME}.{ending}").unlink()
    for line in done.stdout.splitlines():
        if "Overfull" in line or "Warning" in line or "Output written" in line:
            print(line)


if __name__ == "__main__":
    main()
