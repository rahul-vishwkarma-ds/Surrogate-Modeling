# Restructure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the repository into a package with the structure of the cosmology project, showing the corrected sun sail
analysis, with the original in `archive/`.

**Architecture:** Package `sunsail_uq` (inputs -> design -> Kratos simulator -> data folder -> surrogate -> evaluation), thin
scripts around it, one experiment plan whose three runs are the three models. Data sets, models and records are in git.

**Tech Stack:** Python 3.12, numpy, pandas, scipy, scikit-learn, matplotlib, pyyaml, joblib, tqdm; optional Kratos
Multiphysics 10.4 (core, StructuralMechanics, ConstitutiveLaws); pytest, ruff, nbclient.

**Spec:** `docs/superpowers/specs/2026-12-28-restructure-design.md`

## Global Constraints

- Work only on branch `restructure`; do not push; `main` stays as it is.
- Follow `cosmo_abi` (`../Estimating-Cosmological-Parameters`): module docstring with usage, `YamlConfig` dataclasses,
  line length 110, ruff `E F W I B UP`.
- Units kPa and m. Input order: `f_mem, sigma_mem, E_mem, nu_mem, sigma_edg, sigma_sup`; output `sigma_mem_max`.
- "Sun sail", never "solar sail", except in titles of archived files.
- Everything except `simulate.py` works without Kratos.
- At most 5 worker processes; default test run under a minute.
- Every number in the README comes from a committed record.

## Review Focus

- Kratos is not installed: `simulate.py` and the simulator say how to install it; everything else works (Task 3).
- A simulation does not converge: an error with the point, no NaN saved (Task 3).
- A data folder exists with other settings than the plan: stop, do not reuse or overwrite it (Task 6).
- The columns of the input table have another order or are missing: an error, not silently wrong stresses (Tasks 3, 4).
- scikit-learn differs from the version a model was trained with: loading stops and names both versions (Task 6).

---

### Task 1: Archive, project files, config

**Files:** move the original files to `archive/` (spec, "Archive"); create `archive/README.md`, `pyproject.toml`, `.gitignore`,
`src/sunsail_uq/{__init__,config}.py`, `configs/paths.yaml`, `tests/conftest.py`, `tests/unit/test_config.py`.

**Interfaces, produces:** `PROJECT_ROOT`, `CONFIG_DIR`, `YamlConfig.from_yaml(path=None, **overrides)`, `.to_dict()`, `.to_yaml(path)`;
`Paths(mesh, sim_dir, experiments_dir)`; `parse_key_values(items) -> dict`; `split_sections(changes, sections, default) -> dict`.

- [ ] `git mv` the files, delete the two `.DS_Store` files and `Submission.zip`; commit alone, so that git shows pure renames
- [ ] Tests: YAML round trip, unknown and missing keys raise `ValueError`, `parse_key_values(["a=1"]) == {"a": 1}`, absolute paths
- [ ] Take over `config.py` from `cosmo_abi`; environment `.venv`; tests pass; commit

### Task 2: Inputs and design

**Files:** `src/sunsail_uq/{inputs,design}.py`, `configs/{inputs,design}.yaml`, `tests/unit/{test_inputs,test_design}.py`.

**Interfaces, produces:** `InputVariable(name, distribution, mean, sd)` with `.frozen` (scipy distribution), `.quantile(u)`, `.density(x)`;
`load_inputs(path=..., changes=None) -> dict[str, InputVariable]`; `to_physical(inputs, unit_points) -> DataFrame`;
`DesignConfig(population, mutation_probability, check_every, tolerance, max_generations)`; `force_criterion(points) -> float`;
`optimized_lhs(n_points, n_inputs, seed, cfg) -> (points, history)`; `random_points(n_points, n_inputs, seed) -> points`.

- [ ] Tests: for every input `frozen.mean() == mean` and `frozen.std() == sd` (rel 1e-9; Gumbel too); unknown distribution raises;
  the archived formula for sigma_mem gives SD 563 and ours 800; one point per stratum in every column; the history never
  increases; same seed, same design; other seed, other design
- [ ] Implement (same genetic steps as `archive/lhs_optimizer.py`, one `numpy` generator); tests pass; commit

### Task 3: Simulator

**Files:** `src/sunsail_uq/simulator.py`, `configs/simulator.yaml`, `data/mesh/{sunsail_mesh.npz,README.md}`,
`tests/unit/test_simulator_config.py`, `tests/regression/test_simulator.py`.

**Interfaces, produces:** `Mesh(nodes, membrane, edge, support, strut)`, `load_mesh(path=None) -> Mesh`; `SimulatorConfig`;
`SunSailSimulator(cfg=None, mesh=None).simulate(point) -> Solution(max_stress, stresses, displacements)`; `ConvergenceError`;
`simulate_many(points: DataFrame, workers, cfg) -> ndarray`.

- [ ] Tests: 616 + 68 + 4 + 2 = 690 elements; missing input raises `KeyError`; one iteration raises `ConvergenceError`; missing Kratos
  gives an `ImportError` that names `pip install -e ".[simulate]"`; 20 archived points within 0.5 kPa; all 200 (`slow`); the point
  with the highest load-to-prestress ratio of the archived Monte Carlo sample gives 7379.1 with wrinkling and 7198.5 without
  (within 1 kPa); 1 and 2 workers give the same numbers
- [ ] Implement from the spec; tests pass; commit

### Task 4: Data sets, surrogates

**Files:** `src/sunsail_uq/{datasets,surrogates}.py`, `configs/model.yaml`, `tests/unit/{test_datasets,test_surrogates}.py`,
`tests/regression/test_report.py`.

**Interfaces, produces:** `INPUTS`, `OUTPUT = "sigma_mem_max"`; `save_points(folder, points, info)`, `save_stresses(folder, stresses, info)`,
`load_points(folder)`, `load_simulated(folder)`, `load_info(folder) -> dict`; `split(data, test_size, seed) -> (training, test)`;
`ModelConfig`; `fit_surrogate(training, cfg, seed) -> (model, tuning)`; `predict(model, points, return_std=False)`.

- [ ] Tests: CSV round trip is exact; only simulated rows are returned; `predict` puts the columns in order and raises on a missing one;
  unknown surrogate raises; **report numbers from the archived data**: SVR 693.72/1080.81 (0.1), polynomial degree 2 with 110.25/137.58,
  GPR 67.64/80.28 (0.01), Monte Carlo mean 5312.27 and SD 610.02 (0.1)
- [ ] Implement; tests pass; commit

### Task 5: Evaluation, uncertainty, plots

**Files:** `src/sunsail_uq/{evaluation,uncertainty,plotting}.py`, `configs/evaluation.yaml`, `tests/unit/{test_evaluation,test_uncertainty}.py`.

**Interfaces, produces:** `error_metrics(true, predicted) -> dict` (`mse, rmse, r2, max_error, bias`); `inside_range(points, reference) -> bool array`;
`interval_coverage(true, mean, std, level) -> float`; `summarize(values, quantiles) -> dict`; `fit_distributions(values) -> DataFrame`
(index `lognormal, gamma, lognormal_shifted, gamma_shifted`; columns `parameters, k, log_likelihood, aic, delta_aic`); plots return the figure.

- [ ] Tests: metrics on hand-computed values; coverage 0.95 on normal data; `aic == 2k - 2 log L`; on gamma data the gamma beats the
  lognormal; on the archived GPR predictions the AICs 156249.2, 156339.1 and 156203.9 (within 1)
- [ ] Implement; tests pass; commit

### Task 6: Experiments and scripts

**Files:** `src/sunsail_uq/experiments.py`, `scripts/{make_design,simulate,train,evaluate,run_hypothesis}.py`,
`experiments/01_surrogate_comparison/hypothesis.yaml`, `tests/unit/{test_experiments,test_scripts}.py`.

**Interfaces, produces:** `DataPlan(folder, design, points, simulated, seed)` with `.check(info)`; `RunPlan(model)`; `HypothesisPlan(folder, statement,
training_data, check_data, seed, runs)`; `Run(folder)` with `info, metrics, tuning, load_model()`; records as in `cosmo_abi`.

- [ ] Tests: the project plan is valid and its runs differ only in the surrogate; finished steps are skipped; a data folder with another
  seed raises; another scikit-learn version raises and names both; the whole chain on a tiny design in a temporary folder
- [ ] Implement; tests pass; commit

### Task 7: Run it, notebooks, README

- [ ] `python scripts/run_hypothesis.py experiments/01_surrogate_comparison`; commit data, runs and records
- [ ] The same with `--out` into a temporary folder: identical metrics
- [ ] Notebooks 01 and 02, executed; figures for the README into `report/figures/`; look at every figure
- [ ] README in the order of the spec; check every number against the records; commit

### Task 8: Final checks

- [ ] Fresh environment from `requirements-lock.txt`: `pytest`, `pytest -m slow`, `ruff check`
- [ ] Review of the whole branch by a fresh reviewer; fix what it finds
- [ ] Remove `docs/superpowers/`; commit; `git status` clean, `main` unchanged
