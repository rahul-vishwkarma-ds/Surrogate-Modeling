"""
design.py
=========
Design of the experiment: which points are simulated. All designs are in the unit cube; inputs.to_physical
turns them into input values.

    points, history = optimized_lhs(200, 6, seed=1)   # space-filling, for the training data (about 15 s)
    points = random_points(10_000, 6, seed=2)         # Monte Carlo

The optimized design starts from random Latin hypercubes (every column has one point in each of n equal
intervals) and improves them with the genetic algorithm of Liefvendahl & Stocki (2006),
https://doi.org/10.1016/j.jspi.2005.01.007. The criterion is the "force" between the points, seen as
equal electric charges: the sum of 1 / distance^2 over all pairs. Small means well spread out.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import qmc

from sunsail_uq.config import CONFIG_DIR, YamlConfig


@dataclass(frozen=True)
class DesignConfig(YamlConfig):
    """Settings of the genetic algorithm (configs/design.yaml)."""

    default_path: ClassVar[Path] = CONFIG_DIR / "design.yaml"

    population: int
    mutation_probability: float
    check_every: int
    tolerance: float
    max_generations: int

    def __post_init__(self):
        if self.population < 4 or self.population % 2:
            raise ValueError(f"population must be even and at least 4, got {self.population}")


def force_criterion(points):
    """Sum of 1 / distance^2 over all pairs of points; smaller is better."""
    return float(np.sum(1 / pdist(points, "sqeuclidean")))


def random_points(n_points, n_inputs, seed):
    """Independent uniform points."""
    return np.random.default_rng(seed).random((n_points, n_inputs))


def optimized_lhs(n_points, n_inputs, seed, cfg=None):
    """(points, history): the best Latin hypercube and the best criterion of every generation."""
    cfg = cfg or DesignConfig.from_yaml()
    rng = np.random.default_rng(seed)
    sampler = qmc.LatinHypercube(n_inputs, rng=rng)
    population = _sorted([sampler.random(n_points) for _ in range(cfg.population)])
    history = [force_criterion(population[0])]
    for generation in range(1, cfg.max_generations + 1):
        if _has_converged(history, generation, cfg):
            break
        population = _sorted(_next_generation(population, rng, cfg))
        history.append(force_criterion(population[0]))
    return population[0], history


def _sorted(population):
    return sorted(population, key=force_criterion)


def _has_converged(history, generation, cfg):
    """Is the gain of the last check_every generations tiny compared with the gain of the first ones?"""
    n = cfg.check_every
    if generation <= n or generation % n:
        return False
    return history[-1] - history[generation - n] > -cfg.tolerance * abs(history[n] - history[0])


def _next_generation(population, rng, cfg):
    """The best design, two children of it with every other survivor, and the last survivor again.
    Everything but the best design may mutate."""
    survivors = population[:cfg.population // 2]
    best = survivors[0]
    children = [child for other in survivors[1:] for child in _crossover(best, other, rng)]
    children.append(survivors[-1].copy())
    for child in children:
        _mutate(child, rng, cfg.mutation_probability)
    return [best, *children]


def _crossover(best, other, rng):
    """Each parent with one random column of the other. Whole columns, so both stay Latin hypercubes."""
    children = []
    for keep, give in ((best, other), (other, best)):
        child = keep.copy()
        column = rng.integers(child.shape[1])
        child[:, column] = give[:, column]
        children.append(child)
    return children


def _mutate(points, rng, probability):
    """In each column, with the given probability: swap two values."""
    for column in range(points.shape[1]):
        if rng.random() < probability:
            i, j = rng.choice(len(points), 2, replace=False)
            points[[i, j], column] = points[[j, i], column]
