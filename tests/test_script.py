from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from nonfig import script
from nonfig.cli import script as script_cli


def _module_name(path: Path) -> str:
  return f"_nonfig_script_{path.stem}_{abs(hash(path.resolve()))}"


def _write_script(path: Path) -> None:
  path.write_text(
    """
from dataclasses import dataclass

from nonfig import DEFAULT, Ge, Hyper, configurable, script


@configurable
@dataclass(frozen=True)
class StaticConfig:
  value: int = 1
  other: int = 2
  label: str = "default"


@configurable
@dataclass(frozen=True)
class ModelConfig:
  width: Hyper[int, Ge[1]] = 4


def main(static: StaticConfig = DEFAULT, model: ModelConfig = DEFAULT):
  space = model.search_space()
  return {
    "static_type": type(static).__name__,
    "static_value": static.value,
    "static_other": static.other,
    "static_label": static.label,
    "model_type": type(model).__name__,
    "model_default": model.config.width,
    "model_choices": list(space["width"].choices),
    "model_space": sorted(space),
  }


script.run(main, searchables=["model"])
""",
    encoding="utf-8",
  )


def test_script_dump_separates_static_config_and_searchables(tmp_path: Path) -> None:
  path = tmp_path / "example_script.py"
  _write_script(path)

  spec = script.load(path)
  payload = script.dump_payload(spec)

  assert payload["config"]["static"]["value"] == 1
  assert payload["config"]["model"]["width"] == 4
  assert "width" in payload["search"]["model"]["parameters"]


def test_script_execute_makes_static_fields_and_keeps_searchables_as_configs(
  tmp_path: Path,
) -> None:
  path = tmp_path / "example_script.py"
  _write_script(path)

  result = script.execute(
    script.load(path),
    config_overrides={"static": {"value": 7}},
  )

  assert result == {
    "static_type": "StaticConfig",
    "static_value": 7,
    "static_other": 2,
    "static_label": "default",
    "model_type": "SearchableValue",
    "model_default": 4,
    "model_choices": [],
    "model_space": ["width"],
  }


def test_script_execute_uses_search_block_from_full_dump_config(tmp_path: Path) -> None:
  path = tmp_path / "example_script.py"
  config_path = tmp_path / "config.json"
  _write_script(path)

  spec = script.load(path)
  payload = script.dump_payload(spec)
  payload["config"]["static"]["value"] = 11
  payload["config"]["static"]["other"] = 17
  payload["search"]["model"]["parameters"]["width"] = {
    "range": {"start": 8, "stop": 14, "step": 5},
    "type": "int",
  }
  config_path.write_text(json.dumps(payload), encoding="utf-8")

  result = script.execute(
    spec,
    config_path=config_path,
    config_overrides={"static": {"value": 12}},
  )

  assert result["static_value"] == 12
  assert result["static_other"] == 17
  assert result["model_choices"] == [8, 13]


def test_script_execute_rejects_unknown_config_fields(tmp_path: Path) -> None:
  path = tmp_path / "example_script.py"
  _write_script(path)

  with pytest.raises(ValueError, match="Unknown config field 'missing'"):
    script.execute(
      script.load(path),
      config_overrides={"static": {"missing": 1}},
    )


def test_script_cli_dump(tmp_path: Path, capsys) -> None:
  path = tmp_path / "example_script.py"
  _write_script(path)

  script_cli.main(["dump", str(path)])

  payload = json.loads(capsys.readouterr().out)
  assert payload["version"] == 1
  assert "model" in payload["search"]


def test_script_cli_help_config_lists_nested_fields(
  tmp_path: Path,
  capsys: pytest.CaptureFixture[str],
) -> None:
  path = tmp_path / "example_script.py"
  _write_script(path)

  script_cli.main(["help-config", str(path)])

  output = capsys.readouterr().out
  assert "Configuration for main:" in output
  assert "static (nested config)" in output
  assert "static.value [int] = 1" in output
  assert "model.width [int] = 4" in output


def test_script_run_argv_help_config_writes_description(
  tmp_path: Path,
  capsys: pytest.CaptureFixture[str],
) -> None:
  path = tmp_path / "example_script.py"
  _write_script(path)

  script.run_argv(script.load(path), ["help"])

  output = capsys.readouterr().out
  assert "Configuration for main:" in output
  assert "static.label [str] = 'default'" in output


def test_describe_config_lists_repeated_nested_config_classes() -> None:
  from dataclasses import dataclass

  from nonfig import configurable

  @configurable
  @dataclass(frozen=True)
  class SharedConfig:
    value: int = 1

  first_default = SharedConfig.Config()
  second_default = SharedConfig.Config()

  def main(
    first=first_default,
    second=second_default,
  ) -> None:
    pass

  output = script.describe_config(script.run(main))

  assert "first.value [int] = 1" in output
  assert "second.value [int] = 1" in output


def test_script_cli_run_applies_nested_overrides_and_quoted_strings(
  tmp_path: Path,
) -> None:
  path = tmp_path / "example_script.py"
  _write_script(path)

  result = script_cli.main([
    "run",
    str(path),
    "static.value=9",
    "static.label='42'",
  ])

  assert result["static_value"] == 9
  assert result["static_label"] == "42"


def test_load_requires_script_run_and_cleans_sys_modules(tmp_path: Path) -> None:
  path = tmp_path / "no_registration.py"
  path.write_text("VALUE = 1\n", encoding="utf-8")

  with pytest.raises(RuntimeError, match="did not call nonfig.script.run"):
    script.load(path)

  assert _module_name(path) not in sys.modules


def test_load_cleans_sys_modules_when_script_execution_fails(tmp_path: Path) -> None:
  path = tmp_path / "broken_script.py"
  path.write_text("raise RuntimeError('boom')\n", encoding="utf-8")

  with pytest.raises(RuntimeError, match="boom"):
    script.load(path)

  assert _module_name(path) not in sys.modules


def test_parse_key_value_overrides_handles_nested_values_and_string_escape() -> None:
  assert script.parse_key_value_overrides([
    "outer.inner=42",
    "enabled=true",
    "missing=none",
    "ratio=1.5",
    "literal='42'",
  ]) == {
    "outer": {"inner": 42},
    "enabled": True,
    "missing": None,
    "ratio": 1.5,
    "literal": "42",
  }


def test_parse_key_value_overrides_rejects_invalid_syntax() -> None:
  with pytest.raises(ValueError, match="Expected key=value override"):
    script.parse_key_value_overrides(["not-an-override"])


@pytest.mark.parametrize("key", ["", ".x", "x.", "x..y"])
def test_parse_key_value_overrides_rejects_empty_path_segments(key: str) -> None:
  with pytest.raises(ValueError, match="Override key must be a dotted path"):
    script.parse_key_value_overrides([f"{key}=1"])


@pytest.mark.parametrize(
  "overrides",
  [
    ["outer=1", "outer.inner=2"],
    ["outer=none", "outer.inner=2"],
    ["outer.inner=2", "outer=1"],
  ],
)
def test_parse_key_value_overrides_rejects_conflicting_paths(
  overrides: list[str],
) -> None:
  with pytest.raises(ValueError, match="Cannot apply override"):
    script.parse_key_value_overrides(overrides)


def test_parse_run_args_rejects_missing_flag_values() -> None:
  with pytest.raises(ValueError, match="--config requires a path"):
    script._parse_run_args(["--config"])

  with pytest.raises(ValueError, match="--search-config requires a path"):
    script._parse_run_args(["--search-config"])


def test_search_param_from_json_branches() -> None:
  assert script.search_param_from_json({"value": 3}) is None

  scalar = script.search_param_from_json("fixed")
  assert scalar is not None
  assert scalar.choices == ("fixed",)

  categorical = script.search_param_from_json({"choices": [1, 2], "type": "int"})
  assert categorical is not None
  assert categorical.annotation is int
  assert categorical.choices == (1, 2)

  ranged = script.search_param_from_json({
    "range": {"start": 1, "stop": 5, "step": 2},
    "type": "int",
  })
  assert ranged is not None
  assert ranged.annotation is int
  assert ranged.choices == (1, 3)

  bounded = script.search_param_from_json({
    "bounds": {"low": 1, "high": 5, "step": 2},
    "type": "int",
  })
  assert bounded is not None
  assert bounded.annotation is int
  assert any(getattr(item, "ge", None) == 1 for item in bounded.metadata)
  assert any(getattr(item, "le", None) == 5 for item in bounded.metadata)
  assert any(getattr(item, "multiple_of", None) == 2 for item in bounded.suggested)
