"""What works without Kratos, and what happens if it is missing."""

import sys

import numpy as np
import pytest

from sunsail_uq.simulator import SimulatorConfig, SunSailSimulator, load_mesh


def test_mesh_is_the_one_of_the_course():
    mesh = load_mesh()
    assert mesh.nodes.shape == (349, 3)
    assert [len(x) for x in (mesh.membrane, mesh.edge, mesh.support, mesh.strut)] == [616, 68, 4, 2]   # 690


def test_fixed_nodes_are_the_nodes_on_the_ground():
    mesh, fixed = load_mesh(), SimulatorConfig.from_yaml().fixed_nodes
    np.testing.assert_allclose(mesh.nodes[list(fixed), 2], 3.0)   # z points down, the ground is at 3 m
    corners = {tuple(xyz) for xyz in mesh.nodes[[151, 290], :2].round(9).tolist()}
    assert corners == {(6.0, 0.0), (0.0, 6.0)}


def test_cable_area():
    assert SimulatorConfig.from_yaml().cable_area == pytest.approx(1.130973e-4)


def test_missing_kratos_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "KratosMultiphysics", None)   # makes the import fail
    with pytest.raises(ImportError, match=r'pip install -e "\.\[simulate\]"'):
        SunSailSimulator()
