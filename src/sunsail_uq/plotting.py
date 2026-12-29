"""
plotting.py
===========
All figures. Each function returns the figure.

    plot_sail(mesh, solution)                             # stress in the deformed membrane
    plot_inputs(inputs, {"design": points})               # samples and the densities they should have
    plot_errors({"GPR": (simulated, predicted, inside)})  # one panel per model
    plot_stress_distribution(predicted, simulated)
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

LABELS = {"f_mem": "Snow load f_mem [kPa]", "sigma_mem": "Pre-stress membrane σ_mem [kPa]",
          "E_mem": "Young's modulus E_mem [kPa]", "nu_mem": "Poisson's ratio ν_mem",
          "sigma_edg": "Pre-stress edge cables σ_edg [kPa]",
          "sigma_sup": "Pre-stress support cables σ_sup [kPa]"}
MODEL_NAMES = {"svr": "Support vector regression", "svr_standardized": "SVR, standardised stress",
               "polynomial": "Polynomial regression", "gpr": "Gaussian process regression",
               "gpr_ard": "GPR, one scale per input"}
BLUE, ORANGE, INK, GRAY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
STRESS_COLORS = LinearSegmentedColormap.from_list("stress", ["#cce3fd", "#257de0", "#0e3d7e"])
STYLE = {
    "font.size": 10, "text.color": INK, "legend.frameon": False, "figure.facecolor": "white",
    "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.labelcolor": GRAY,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": GRAY, "ytick.color": GRAY, "xtick.major.size": 0, "ytick.major.size": 0,
    "savefig.dpi": 160, "savefig.bbox": "tight",
}


@plt.rc_context(STYLE)
def plot_sail(mesh, solution, title=""):
    """First principal stress in every membrane element, on the deformed structure."""
    nodes = (mesh.nodes + solution.displacements) * [1, 1, -1]   # in the mesh, z points down
    stresses = solution.principal_stresses[:, 0]
    figure = plt.figure(figsize=(8, 4.5))
    axis = figure.add_axes((0, -0.3, 0.84, 1.55), projection="3d", computed_zorder=False)
    membrane = Poly3DCollection(nodes[mesh.membrane], cmap=STRESS_COLORS, edgecolors="white", linewidths=0.2)
    membrane.set_array(stresses)
    axis.add_collection3d(membrane)
    for bars, width in ((mesh.edge, 1.5), (mesh.support, 1), (mesh.strut, 3)):
        axis.add_collection3d(Line3DCollection(nodes[bars], colors=INK, linewidths=width))
    low, high = nodes.min(axis=0), nodes.max(axis=0)
    axis.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
    figure.suptitle(title, x=0.02, ha="left", fontsize=11)
    axis.set_box_aspect(high - low, zoom=1.2)
    axis.view_init(elev=22, azim=-60)
    axis.set_axis_off()
    bar = figure.colorbar(membrane, cax=figure.add_axes((0.86, 0.2, 0.02, 0.6)),
                          label="First principal stress [kPa]")
    bar.outline.set_visible(False)
    return figure


@plt.rc_context(STYLE)
def plot_inputs(inputs, samples):
    """One panel per input: histogram of each sample {label: table}, and the density it should have."""
    figure, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for axis, (name, variable) in zip(axes.flat, inputs.items(), strict=True):
        x = np.linspace(*variable.quantile([0.0005, 0.9995]), 400)
        for (label, points), color in zip(samples.items(), (BLUE, ORANGE), strict=False):
            axis.hist(points[name], bins=25, density=True, histtype="step", lw=1.8, color=color, label=label)
        axis.plot(x, variable.density(x), color=INK, lw=1.5, ls="--", label="density in configs/inputs.yaml")
        axis.set(title=f"{LABELS[name]}, {variable.distribution}", yticks=[])
        axis.xaxis.set_major_locator(MaxNLocator(5))
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=len(samples) + 1)
    return figure


@plt.rc_context(STYLE)
def plot_errors(results):
    """results: {title: (simulated, predicted, inside)}. The errors of every model on the same points and
    the same axes; inside: is the point in the range of the training data?"""
    figure, axes = plt.subplots(1, len(results), figsize=(min(4.6 * len(results), 14), 4), sharex=True,
                                sharey=True, squeeze=False, layout="constrained")
    for axis, (title, (simulated, predicted, inside)) in zip(axes[0], results.items(), strict=True):
        simulated, errors = np.asarray(simulated), np.asarray(simulated) - np.asarray(predicted)
        for part, color, label in ((inside, BLUE, "inside the training range"),
                                   (~inside, ORANGE, "outside in at least one input")):
            axis.scatter(simulated[part], errors[part], s=22, color=color, alpha=0.75, edgecolors="white",
                         linewidths=0.5, label=label)
        axis.axhline(0, color=GRAY, lw=1)
        axis.set(title=f"{title}\nMSE {np.mean(errors**2):,.0f} kPa²", xlabel="Simulated stress [kPa]")
    axes[0, 0].set_ylabel("Simulated − predicted [kPa]")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return figure


@plt.rc_context(STYLE)
def plot_stress_distribution(predicted, simulated=None, title=""):
    """Histogram of the predicted stresses, their central 95 % range, and the simulated stresses."""
    predicted = np.asarray(predicted)
    low, middle, high = np.quantile(predicted, [0.025, 0.5, 0.975])
    figure, axis = plt.subplots(figsize=(8, 4.2), layout="constrained")
    bins = np.linspace(predicted.min(), predicted.max(), 61)
    axis.hist(predicted, bins=bins, density=True, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.5,
              label=f"{len(predicted):,} predictions of the surrogate")
    if simulated is not None:
        axis.hist(simulated, bins=bins[::2], density=True, histtype="step", color=INK, lw=1.5,
                  label=f"{len(simulated):,} simulations with Kratos")
    top = axis.get_ylim()[1]
    axis.set_ylim(0, 1.12 * top)
    for value, text in ((low, "2.5 %"), (middle, "median"), (high, "97.5 %")):
        axis.plot([value, value], [0, 1.02 * top], color=GRAY, lw=1, ls="--")
        axis.text(value, 1.04 * top, f"{text}\n{value:,.0f}", ha="center", va="bottom", fontsize=9)
    axis.set(xlabel="Maximal stress in the membrane [kPa]", yticks=[])
    axis.grid(False)
    axis.set_title(title, pad=14)
    figure.legend(loc="outside lower center", ncols=2)
    return figure
