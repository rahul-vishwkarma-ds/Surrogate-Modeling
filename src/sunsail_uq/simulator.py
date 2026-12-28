"""
simulator.py
============
Finite element model of the sun sail: six inputs -> maximal stress in the membrane, in kPa.
It rebuilds the computer model of the course (docs/course_model.md) with Kratos Multiphysics.

    from sunsail_uq.simulator import SunSailSimulator, simulate_many
    solution = SunSailSimulator().simulate({"f_mem": 0.4, "sigma_mem": 4000, "E_mem": 600_000,
                                            "nu_mem": 0.4, "sigma_edg": 353_678, "sigma_sup": 400_835})
    solution.max_stress                          # largest first principal Cauchy stress
    stresses = simulate_many(points, workers=4)  # a table of points, in parallel; about 0.3 s each

Kratos is an optional part of the installation: pip install -e ".[simulate]". load_mesh works without it.
"""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
from tqdm import tqdm

from sunsail_uq.config import CONFIG_DIR, Paths, YamlConfig
from sunsail_uq.inputs import INPUT_NAMES


class ConvergenceError(RuntimeError):
    """The solver did not find an equilibrium."""


@dataclass(frozen=True)
class SimulatorConfig(YamlConfig):
    """Everything that is the same in all simulations (configs/simulator.yaml)."""

    default_path: ClassVar[Path] = CONFIG_DIR / "simulator.yaml"

    membrane_thickness: float
    strut_young_modulus: float
    strut_area: float
    cable_young_modulus: float
    cable_diameter: float
    fixed_nodes: tuple[int, ...]
    wrinkling: bool
    tolerance: float
    max_iterations: int

    @property
    def cable_area(self):
        return np.pi * self.cable_diameter**2 / 4


@dataclass(frozen=True)
class Mesh:
    """Nodes (n, 3) in m, z pointing down, and the node numbers of every element, starting at 0."""

    nodes: np.ndarray
    membrane: np.ndarray   # (616, 3) triangles
    edge: np.ndarray       # (68, 2) cables along the edge
    support: np.ndarray    # (4, 2) cables that brace the struts
    strut: np.ndarray      # (2, 2)


def load_mesh(path=None):
    """The mesh of the course (data/mesh/README.md)."""
    with np.load(path or Paths.from_yaml().mesh) as file:   # the first column of every array is a number
        return Mesh(nodes=file["coordinates"][:, 1:], membrane=file["membrane"][:, 1:],
                    edge=file["edge"][:, 1:], support=file["support"][:, 1:], strut=file["truss"][:, 1:])


@dataclass(frozen=True)
class Solution:
    """Result of one simulation."""

    principal_stresses: np.ndarray   # (616, 2) Cauchy stress in every membrane element, larger one first, kPa
    displacements: np.ndarray        # (349, 3) in m

    @property
    def max_stress(self):
        return float(self.principal_stresses.max())


class SunSailSimulator:
    """The finite element model: static, geometrically nonlinear, one load step."""

    def __init__(self, cfg=None, mesh=None):
        self.cfg = cfg or SimulatorConfig.from_yaml()
        self.mesh = mesh or load_mesh()
        self._kratos, self._structural, self._laws = _import_kratos()

    def simulate(self, point):
        """point: a value for each input, e.g. a dict or a row of a table. Returns a Solution.
        Raises ConvergenceError if the solver finds no equilibrium."""
        point = {name: float(point[name]) for name in INPUT_NAMES}
        model = self._kratos.Model()   # owns the model part: must live until the results are read
        part = self._build(model, point)
        self._solve(part, point)
        return self._results(part)

    def _build(self, model, point):
        """Nodes, elements, supports and load."""
        KM = self._kratos
        part = model.CreateModelPart("sunsail", 2)
        part.ProcessInfo[KM.DOMAIN_SIZE] = 3
        for variable in (KM.DISPLACEMENT, KM.REACTION, KM.VOLUME_ACCELERATION, KM.POSITIVE_FACE_PRESSURE,
                         KM.NEGATIVE_FACE_PRESSURE, self._structural.SURFACE_LOAD):
            part.AddNodalSolutionStepVariable(variable)
        for number, xyz in enumerate(self.mesh.nodes, start=1):   # Kratos counts from 1
            part.CreateNewNode(number, *xyz.tolist())

        cfg = self.cfg
        membrane = self._membrane_properties(part, point)
        edge = self._bar_properties(part, 2, cfg.cable_young_modulus, cfg.cable_area, point["sigma_edg"])
        support = self._bar_properties(part, 3, cfg.cable_young_modulus, cfg.cable_area, point["sigma_sup"])
        strut = self._bar_properties(part, 4, cfg.strut_young_modulus, cfg.strut_area, 0.0)

        load = KM.Array3([0.0, 0.0, point["f_mem"]])   # downwards, per area of the undeformed membrane
        number = 0
        for nodes in self.mesh.membrane + 1:
            number += 1
            part.CreateNewElement("MembraneElement3D3N", number, nodes.tolist(), membrane)
            condition = part.CreateNewCondition("SurfaceLoadCondition3D3N", number, nodes.tolist(), membrane)
            condition.SetValue(self._structural.SURFACE_LOAD, load)
        mesh = self.mesh
        for bars, properties in ((mesh.edge, edge), (mesh.support, support), (mesh.strut, strut)):
            for nodes in bars + 1:
                number += 1
                part.CreateNewElement("TrussElement3D2N", number, nodes.tolist(), properties)

        for axis in "XYZ":
            displacement = getattr(KM, f"DISPLACEMENT_{axis}")
            KM.VariableUtils().AddDof(displacement, getattr(KM, f"REACTION_{axis}"), part)
            for node in cfg.fixed_nodes:
                part.GetNode(node + 1).Fix(displacement)
        return part

    def _membrane_properties(self, part, point):
        """Linear elastic material with isotropic pre-stress, wrapped by the wrinkling law."""
        KM, structural = self._kratos, self._structural

        def fill(properties):
            properties[KM.YOUNG_MODULUS] = point["E_mem"]
            properties[KM.POISSON_RATIO] = point["nu_mem"]
            properties[KM.THICKNESS] = self.cfg.membrane_thickness
            properties[KM.DENSITY] = 0.0
            properties[structural.PRESTRESS_VECTOR] = KM.Vector([point["sigma_mem"], point["sigma_mem"], 0.0])
            properties[KM.CONSTITUTIVE_LAW] = structural.LinearElasticPlaneStress2DLaw()
            return properties

        membrane = fill(part.CreateNewProperties(1))
        if self.cfg.wrinkling:
            membrane.AddSubProperties(fill(part.CreateNewProperties(11)))   # the law inside the wrinkling law
            membrane[KM.CONSTITUTIVE_LAW] = self._laws.WrinklingLinear2DLaw()
        return membrane

    def _bar_properties(self, part, number, young_modulus, area, prestress):
        KM, structural = self._kratos, self._structural
        bar = part.CreateNewProperties(number)
        bar[KM.YOUNG_MODULUS] = young_modulus
        bar[KM.DENSITY] = 0.0
        bar[structural.CROSS_AREA] = area
        bar[structural.TRUSS_PRESTRESS_PK2] = prestress
        bar[KM.CONSTITUTIVE_LAW] = structural.TrussConstitutiveLaw()
        return bar

    def _solve(self, part, point):
        KM, cfg = self._kratos, self.cfg
        strategy = KM.ResidualBasedNewtonRaphsonStrategy(
            part, KM.ResidualBasedIncrementalUpdateStaticScheme(),
            KM.ResidualCriteria(cfg.tolerance, cfg.tolerance),
            KM.ResidualBasedBlockBuilderAndSolver(KM.SkylineLUFactorizationSolver()),
            cfg.max_iterations, True, False, True)   # reactions, no reform of the DOF set, move the mesh
        strategy.SetEchoLevel(0)
        strategy.Check()
        strategy.Initialize()
        part.CloneTimeStep(1.0)
        strategy.Solve()
        if not strategy.IsConverged():
            raise ConvergenceError(f"no equilibrium after {cfg.max_iterations} iterations for {point}")

    def _results(self, part):
        KM, n_membrane = self._kratos, len(self.mesh.membrane)
        # the triangles have constant stress: one integration point each
        stresses = np.array([
            list(part.GetElement(number).CalculateOnIntegrationPoints(
                self._structural.PRINCIPAL_CAUCHY_STRESS_VECTOR, part.ProcessInfo)[0])[:2]
            for number in range(1, n_membrane + 1)])
        displacements = np.array([list(node.GetSolutionStepValue(KM.DISPLACEMENT)) for node in part.Nodes])
        if not (np.isfinite(stresses).all() and np.isfinite(displacements).all()):
            raise ConvergenceError("the solution is not finite")
        return Solution(principal_stresses=-np.sort(-stresses, axis=1), displacements=displacements)


def _import_kratos():
    """The three Kratos modules, with one thread and without the messages of the solver."""
    try:
        import KratosMultiphysics as KM
        import KratosMultiphysics.ConstitutiveLawsApplication as laws
        import KratosMultiphysics.StructuralMechanicsApplication as structural
    except ImportError as error:
        raise ImportError('the simulator needs Kratos Multiphysics: pip install -e ".[simulate]"') from error
    KM.ParallelUtilities.SetNumThreads(1)
    KM.Logger.GetDefaultOutput().SetSeverity(KM.Logger.Severity.WARNING)
    return KM, structural, laws


_simulator = None   # one simulator per worker process


def _init_worker(cfg):
    global _simulator
    _simulator = SunSailSimulator(cfg)


def _simulate_one(point):
    return _simulator.simulate(point).max_stress


def simulate_many(points, workers=4, cfg=None):
    """Maximal stress for every row of the table points, in this order. Stops at the first simulation
    that does not converge. The result does not depend on the number of workers."""
    _import_kratos()   # fail here, not in a worker
    rows = points.to_dict("records")
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_worker, initargs=(cfg,)) as pool:
        return np.array(list(tqdm(pool.map(_simulate_one, rows, chunksize=4), total=len(rows), unit="point")))
