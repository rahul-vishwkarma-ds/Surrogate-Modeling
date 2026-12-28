from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import pytest

from sunsail_uq.config import PROJECT_ROOT, Paths, YamlConfig, parse_key_values


@dataclass(frozen=True)
class Example(YamlConfig):
    default_path: ClassVar[Path] = Path("unused.yaml")

    number: int
    values: tuple[float, ...]


def test_yaml_round_trip(tmp_path):
    config = Example(number=3, values=(1.0, 2.5))
    config.to_yaml(tmp_path / "example.yaml")
    assert Example.from_yaml(tmp_path / "example.yaml") == config
    assert Example.from_yaml(tmp_path / "example.yaml", number=4).number == 4


def test_typos_and_missing_keys_are_errors(tmp_path):
    (tmp_path / "example.yaml").write_text("number: 3\n")
    with pytest.raises(ValueError, match="missing keys \\['values'\\]"):
        Example.from_yaml(tmp_path / "example.yaml")
    with pytest.raises(ValueError, match="unknown keys \\['nubmer'\\]"):
        Example.from_yaml(tmp_path / "example.yaml", values=[1], nubmer=4)


def test_paths_are_absolute():
    paths = Paths.from_yaml()
    assert paths.check_data == PROJECT_ROOT / "data/sim/monte_carlo_10k"


def test_key_values():
    assert parse_key_values(["a=1", "b=[1, 2]", "c=svr"]) == {"a": 1, "b": [1, 2], "c": "svr"}
    assert parse_key_values(None) == {}
    with pytest.raises(ValueError, match="KEY=VALUE"):
        parse_key_values(["a"])
