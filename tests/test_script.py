from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
import json
from pathlib import Path
import sys
from typing import cast

from annotated_types import Ge as AnnotatedGe
import pytest

from nonfig import DEFAULT, Hyper, configurable, script
from nonfig.cli import script as script_cli


class CustomConstraint:
  pass


class ScriptSpeed(Enum):
  FAST = "fast"


class OpaqueScriptValue:
  pass


_SCRIPT_LABELS = {"a"}
_OPAQUE_SCRIPT_VALUE = OpaqueScriptValue()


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

  with pytest.raises(ValueError, match="Unknown config field 'static.missing'"):
    script.execute(
      script.load(path),
      config_overrides={"static": {"missing": 1}},
    )


def test_script_required_fields_can_be_supplied_by_overrides_and_config_file(
  tmp_path: Path,
) -> None:
  def main(count: int, label: str = "default") -> tuple[int, str]:
    return count, label

  spec = cast("script.ScriptSpec", script.run(main))
  assert script.execute(spec, config_overrides={"count": 3}) == (3, "default")

  config_path = tmp_path / "required.json"
  config_path.write_text(json.dumps({"config": {"count": 5}}), encoding="utf-8")
  assert script.execute(spec, config_path=config_path) == (5, "default")

  cli_script = tmp_path / "required_cli.py"
  cli_script.write_text(
    """
from nonfig import script

def main(count: int, label: str = "default"):
  return count, label

script.run(main)
""",
    encoding="utf-8",
  )
  assert script_cli.main(["run", str(cli_script), "count=7"]) == (7, "default")


def test_script_config_dump_roundtrips_enum_decimal_and_set(tmp_path: Path) -> None:
  def main(
    speed: ScriptSpeed = ScriptSpeed.FAST,
    ratio: Decimal = Decimal("1.5"),
    labels: set[str] = _SCRIPT_LABELS,
  ) -> tuple[ScriptSpeed, Decimal, set[str]]:
    return speed, ratio, labels

  spec = cast("script.ScriptSpec", script.run(main))
  config_path = tmp_path / "special-values.json"
  config_path.write_text(json.dumps(script.dump_payload(spec)), encoding="utf-8")

  payload = json.loads(config_path.read_text(encoding="utf-8"))
  assert payload["config"]["labels"] == {"$nonfig": "set", "items": ["a"]}

  result = script.execute(spec, config_path=config_path)
  assert result == (ScriptSpeed.FAST, Decimal("1.5"), {"a"})


def test_script_config_dump_reports_unsupported_value_path() -> None:
  def main(value: OpaqueScriptValue = _OPAQUE_SCRIPT_VALUE) -> OpaqueScriptValue:
    return value

  spec = cast("script.ScriptSpec", script.run(main))
  with pytest.raises(TypeError, match=r"config\.value"):
    script.dump_payload(spec)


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

  for literal in ("fixed", False, None):
    scalar = script.search_param_from_json(literal)
    assert scalar is not None
    assert scalar.choices == (literal,)

  categorical = script.search_param_from_json({
    "choices": [1, 2],
    "default": 2,
    "type": "int",
  })
  assert categorical is not None
  assert categorical.annotation is int
  assert categorical.default == 2
  assert categorical.choices == (1, 2)

  ranged = script.search_param_from_json({
    "default": 3,
    "range": {"start": 1, "stop": 5, "step": 2},
    "type": "int",
  })
  assert ranged is not None
  assert ranged.annotation is int
  assert ranged.default == 3
  assert ranged.choices == (1, 3)

  bounded = script.search_param_from_json({
    "default": 2,
    "bounds": {"low": 1, "high": 5, "step": 2},
    "type": "int",
  })
  assert bounded is not None
  assert bounded.annotation is int
  assert bounded.default == 2
  assert any(getattr(item, "ge", None) == 1 for item in bounded.metadata)
  assert any(getattr(item, "le", None) == 5 for item in bounded.metadata)
  assert any(getattr(item, "multiple_of", None) == 2 for item in bounded.suggested)


def test_bounds_replace_exact_log_scale_tags() -> None:
  parsed = script.search_param_from_json({
    "type": "float",
    "suggested": [{"kind": "log_scale", "base": 2}],
    "bounds": {"log": 10},
  })

  assert isinstance(parsed, script.SearchParam)
  assert parsed.suggested == (script.LogScale[10],)


def test_exact_values_preserve_containers_and_nested_special_values() -> None:
  class Choice(Enum):
    RED = "red"

  value = {
    "$nonfig": "user value",
    "items": [
      (Path("nested"), date(2024, 1, 2)),
      {"when": datetime(2024, 1, 2, 3, 4), "amount": Decimal("1.25")},
      Choice.RED,
    ],
  }
  payload = script.search_param_payload(
    script.SearchParam(annotation=object, default=value, choices=([1, 2], (3, 4)))
  )
  parsed = script.search_param_from_json(payload)
  assert isinstance(parsed, script.SearchParam)
  assert isinstance(parsed.default, dict)
  assert parsed.default == value
  assert isinstance(parsed.choices[0], list)
  assert parsed.choices[1] == (3, 4)


def test_exact_enum_from_loaded_local_script_roundtrips_after_module_removal(
  tmp_path: Path,
) -> None:
  path = tmp_path / "local_enum.py"
  path.write_text(
    """
from dataclasses import dataclass
from enum import Enum
from nonfig import DEFAULT, Hyper, configurable, script

class Choice(Enum):
  RED = "red"

@configurable
@dataclass
class Model:
  choice: Hyper[Choice] = Choice.RED

def main(model: Model.Config = DEFAULT):
  return model

script.run(main, searchables=["model"])
""",
    encoding="utf-8",
  )
  spec = script.load(path)
  assert _module_name(path) not in sys.modules
  entry = script.dump_payload(spec)["search"]["model"]["parameters"]["choice"]
  parsed = script.search_param_from_json(entry)
  assert isinstance(parsed, script.SearchParam)
  assert parsed.default.name == "RED"


def test_exact_enum_from_reloaded_script_uses_current_class(tmp_path: Path) -> None:
  path = tmp_path / "local_enum.py"
  path.write_text(
    """
from dataclasses import dataclass
from enum import Enum
from nonfig import DEFAULT, Hyper, configurable, script

class Choice(Enum):
  RED = "red"

@configurable
@dataclass
class Model:
  choice: Hyper[Choice] = Choice.RED

def main(model: Model.Config = DEFAULT):
  return model

script.run(main, searchables=["model"])
""",
    encoding="utf-8",
  )
  entry = script.dump_payload(script.load(path))["search"]["model"]["parameters"][
    "choice"
  ]
  current = script.load(path).config().model.choice
  parsed = script.search_param_from_json(entry)

  assert isinstance(parsed, script.SearchParam)
  assert parsed.default is current


def test_default_only_and_tags_entries_remain_overrides() -> None:
  default_only = script.search_param_from_json({"type": "int", "default": 7})
  tagged = script.search_param_from_json({
    "type": "int",
    "default": {"$nonfig": "tuple", "items": [1]},
    "tags": ["x"],
  })
  assert isinstance(default_only, script.SearchParam)
  assert default_only.default == 7
  assert isinstance(tagged, script.SearchParam)
  assert tagged.default == (1,)
  assert tagged.tags == ("x",)


@pytest.mark.parametrize(
  "bounds, message",
  [
    ({"low": True}, "bounds.low"),
    ({"high": float("inf")}, "bounds.high"),
    ({"step": 0}, "positive"),
    ({"low": 0, "low_inclusive": 1}, "low_inclusive"),
    ({"log": 0}, "bounds.log"),
    ({"log": float("nan")}, "bounds.log"),
  ],
)
def test_compact_bounds_reject_invalid_values(
  bounds: dict[str, object], message: str
) -> None:
  with pytest.raises(ValueError, match=message):
    script.search_param_from_json({"type": "float", "bounds": bounds})


@pytest.mark.parametrize("choices", ["not-a-list", {"not": "a-list"}])
def test_search_choices_must_be_lists(choices: object) -> None:
  for entry in (
    {"type": "int", "choices": choices},
    {"type": "int", "metadata": [], "choices": choices},
  ):
    with pytest.raises(ValueError, match="'choices' must be a list"):
      script.search_param_from_json(entry)


@pytest.mark.parametrize("value", ["not-an-object", {}, {"start": 1}])
def test_search_range_requires_complete_object(value: object) -> None:
  with pytest.raises(
    ValueError, match="'range' (must be an object|requires 'start' and 'stop')"
  ):
    script.search_param_from_json({"range": value})


def test_bounds_preserve_exact_default_and_accept_huge_integers() -> None:
  huge = 10**10_000
  parsed = script.search_param_from_json({
    "type": "int",
    "default": {"$nonfig": "tuple", "items": ["exact"]},
    "metadata": [{"kind": "ge", "value": 1}],
    "suggested": [{"kind": "multiple_of", "value": 2}],
    "bounds": {"low": -huge, "high": huge, "step": huge},
  })

  assert isinstance(parsed, script.SearchParam)
  assert parsed.default == ("exact",)
  assert next(item.ge for item in parsed.metadata if hasattr(item, "ge")) == -huge
  assert next(item.le for item in parsed.metadata if hasattr(item, "le")) == huge
  assert [item.multiple_of for item in parsed.suggested] == [huge]


def test_bounds_only_preserve_exact_tagged_default() -> None:
  parsed = script.search_param_from_json({
    "type": "object",
    "default": {"$nonfig": "tuple", "items": ["exact"]},
    "bounds": {"low": 0},
  })

  assert isinstance(parsed, script.SearchParam)
  assert parsed.default == ("exact",)


def test_compact_choices_and_bounds_roundtrip_together() -> None:
  param = script.SearchParam(
    annotation=int,
    default=1,
    metadata=(AnnotatedGe(0),),
    choices=(1, 2),
    tags=("keep",),
  )

  parsed = script.search_param_from_json(
    script.search_param_payload(param, compact=True)
  )
  assert isinstance(parsed, script.SearchParam)
  assert parsed.default == 1
  assert parsed.choices == (1, 2)
  assert parsed.tags == ("keep",)
  assert any(item.ge == 0 for item in parsed.metadata)


def test_large_integer_log_base_avoids_float_coercion() -> None:
  base = 10**1000
  parsed = script.search_param_from_json({"bounds": {"log": base}})

  assert isinstance(parsed, script.SearchParam)
  assert parsed.suggested == (script.LogScale[base],)


def test_exact_and_compact_built_in_tags_roundtrip() -> None:
  from dataclasses import dataclass

  from nonfig import (
    DEFAULT,
    Ge,
    Gt,
    Le,
    LogScale,
    Lt,
    MaxLen,
    MinLen,
    MultipleOf,
    Pattern,
    Powers,
    Suggested,
    configurable,
  )

  @configurable
  @dataclass
  class FullModel:
    period: Hyper[int, Ge[1], Le[100], MultipleOf[5]] = 10
    prob: Hyper[float, Gt[0.0], Lt[1.0], Suggested[LogScale]] = 0.5
    code: Hyper[str, MinLen[2], MaxLen[10], Pattern["^[A-Z]+$"]] = "ABC"  # noqa: F722
    p_val: Hyper[float, Suggested[Powers[10, -4, -1]]] = 1e-3
    s_val: Hyper[int, Suggested[10, 20]] = 10

  def main(model: FullModel.Config = DEFAULT) -> FullModel:
    return model

  spec = cast("script.ScriptSpec", script.run(main, searchables=["model"]))

  # Exact dump
  payload_exact = script.dump_payload(spec, compact=False)
  search_exact = payload_exact["search"]["model"]
  assert search_exact["encoding"] == "exact"

  p_exact = search_exact["parameters"]
  assert p_exact["period"]["metadata"] == [
    {"kind": "ge", "value": 1},
    {"kind": "le", "value": 100},
    {"kind": "multiple_of", "value": 5},
  ]
  assert "bounds" not in p_exact["period"]
  assert p_exact["prob"]["metadata"] == [
    {"kind": "gt", "value": 0.0},
    {"kind": "lt", "value": 1.0},
  ]
  assert p_exact["prob"]["suggested"] == [{"kind": "log_scale"}]
  assert p_exact["code"]["metadata"] == [
    {"kind": "min_length", "value": 2},
    {"kind": "max_length", "value": 10},
    {"kind": "pattern", "value": r"^[A-Z]+$"},
  ]
  assert p_exact["p_val"]["suggested"] == [
    {"base": 10, "kind": "powers", "start": -4, "step": 1, "stop": -1}
  ]
  assert p_exact["s_val"]["suggested"] == [
    {"kind": "value", "value": 10},
    {"kind": "value", "value": 20},
  ]

  # Exact roundtrip parsing
  for entry in p_exact.values():
    reconstructed = script.search_param_from_json(entry)
    assert isinstance(reconstructed, script.SearchParam)

  # Compact dump
  payload_compact = script.dump_payload(spec, compact=True)
  search_compact = payload_compact["search"]["model"]
  assert search_compact["encoding"] == "compact"
  p_compact = search_compact["parameters"]
  assert p_compact["period"]["bounds"] == {
    "high": 100,
    "high_inclusive": True,
    "low": 1,
    "low_inclusive": True,
    "step": 5,
  }
  assert p_compact["prob"]["bounds"] == {
    "high": 1.0,
    "high_inclusive": False,
    "log": True,
    "low": 0.0,
    "low_inclusive": False,
  }
  assert p_compact["p_val"]["choices"] == [0.0001, 0.001, 0.01, 0.1]
  assert p_compact["s_val"]["choices"] == [10, 20]


def test_mixed_gt_lt_logscale_powers_exact_roundtrip() -> None:
  from dataclasses import dataclass

  from nonfig import DEFAULT, Gt, LogScale, Lt, Powers, Suggested, configurable

  @configurable
  @dataclass
  class MixedModel:
    lr: Hyper[float, Gt[1e-5], Lt[1.0], Suggested[LogScale[10], Powers[2, -3, 0]]] = (
      1e-2
    )

  def main(model: MixedModel.Config = DEFAULT) -> MixedModel:
    return model

  spec = cast("script.ScriptSpec", script.run(main, searchables=["model"]))

  exact_payload = script.dump_payload(spec, compact=False)
  lr_params = exact_payload["search"]["model"]["parameters"]["lr"]
  assert lr_params["metadata"] == [
    {"kind": "gt", "value": 1e-5},
    {"kind": "lt", "value": 1.0},
  ]
  assert lr_params["suggested"] == [
    {"base": 10, "kind": "log_scale"},
    {"base": 2, "kind": "powers", "start": -3, "step": 1, "stop": 0},
  ]

  roundtrip = script.search_param_from_json(lr_params)
  assert isinstance(roundtrip, script.SearchParam)
  assert any(
    getattr(item, "gt", None) == pytest.approx(1e-5) for item in roundtrip.metadata
  )
  assert any(
    getattr(item, "lt", None) == pytest.approx(1.0) for item in roundtrip.metadata
  )


def test_malformed_and_unknown_tag_errors() -> None:
  with pytest.raises(ValueError, match="must be an object with a 'kind' field"):
    script._parse_tag_item("invalid_tag")

  with pytest.raises(ValueError, match="Unknown search tag kind"):
    script._parse_tag_item({"kind": "non_existent_kind"})

  with pytest.raises(ValueError, match="Missing 'value' for 'ge' tag"):
    script._parse_tag_item({"kind": "ge"})

  with pytest.raises(ValueError, match="Powers tag requires"):
    script._parse_tag_item({"kind": "powers", "base": 10})

  with pytest.raises(ValueError, match="tag array must be a list"):
    script.search_param_from_json({"metadata": "not-a-list"})

  with pytest.raises(ValueError, match="suggested"):
    script.search_param_from_json({
      "type": "int",
      "metadata": [{"kind": "value", "value": 1}],
    })

  for tag in (
    {"kind": "ge", "value": float("nan")},
    {"kind": "value", "value": float("nan")},
  ):
    with pytest.raises(ValueError, match="JSON-native"):
      script._parse_tag_item(tag)


@configurable
@dataclass
class CustomModelOpaque:
  x: Hyper[int, CustomConstraint()] = 10


def main_custom_opaque(model: CustomModelOpaque.Config = DEFAULT) -> CustomModelOpaque:
  return model


def test_custom_opaque_exact_raises_typeerror() -> None:
  spec = cast(
    "script.ScriptSpec", script.run(main_custom_opaque, searchables=["model"])
  )

  with pytest.raises(TypeError, match="compact=True"):
    script.dump_payload(spec, compact=False)

  compact_payload = script.dump_payload(spec, compact=True)
  assert compact_payload["search"]["model"]["encoding"] == "compact"


def test_exact_rejects_lookalike_and_non_json_metadata() -> None:
  class LooksLikeGe:
    ge = 7

  for item in (LooksLikeGe, LooksLikeGe()):
    with pytest.raises(TypeError, match="compact=True"):
      script.search_param_payload(script.SearchParam(annotation=int, metadata=(item,)))

  with pytest.raises(TypeError, match="compact=True"):
    script.search_param_payload(
      script.SearchParam(annotation=int, suggested=([object()],))
    )

  with pytest.raises(TypeError, match="compact=True"):
    script.search_param_payload(
      script.SearchParam(annotation=float, suggested=(float("nan"),))
    )


def test_exact_rejects_opaque_defaults_and_choices() -> None:
  with pytest.raises(TypeError, match="default.*compact=True"):
    script.search_param_payload(script.SearchParam(annotation=object, default=object()))

  with pytest.raises(TypeError, match="choice.*compact=True"):
    script.search_param_payload(
      script.SearchParam(annotation=object, choices=(object(),))
    )

  callable_default = script.SearchParam(annotation=object, default=lambda: None)
  with pytest.raises(TypeError, match="default.*compact=True"):
    script.search_param_payload(callable_default)
  compact = script.search_param_payload(callable_default, compact=True)
  assert "default" not in compact
  json.dumps(compact)


@pytest.mark.parametrize("default", [object(), Decimal("1.2")])
def test_compact_omits_opaque_defaults(default: object) -> None:
  payload = script.search_param_payload(
    script.SearchParam(annotation=object, default=default), compact=True
  )
  assert "default" not in payload


@pytest.mark.parametrize("default", [{object(): 1}, {"x": object()}, [object(), 1]])
def test_compact_omits_partially_opaque_defaults(default: object) -> None:
  payload = script.search_param_payload(
    script.SearchParam(annotation=object, default=default), compact=True
  )
  assert "default" not in payload


def test_compact_omits_cyclic_default() -> None:
  cyclic: list[object] = []
  cyclic.append(cyclic)
  payload = script.search_param_payload(
    script.SearchParam(annotation=object, default=cyclic), compact=True
  )
  assert "default" not in payload


def test_exact_rejects_constraint_subclasses_and_nonfinite_tag_values() -> None:
  from annotated_types import MultipleOf as AnnotatedMultipleOf

  class CustomGe(AnnotatedGe):
    extra = "opaque"

  nan_log_scale = object.__new__(script.LogScaleSpec)
  object.__setattr__(nan_log_scale, "base", float("nan"))

  for item in (
    CustomGe(1),
    AnnotatedGe(float("nan")),
    AnnotatedMultipleOf(float("inf")),
    nan_log_scale,
  ):
    with pytest.raises(TypeError, match="compact=True"):
      script.search_param_payload(
        script.SearchParam(annotation=float, metadata=(item,))
      )


def test_compact_omits_opaque_and_nonfinite_search_metadata() -> None:
  class LooksLikeGe:
    ge = 7

  payload = script.search_param_payload(
    script.SearchParam(
      annotation=float,
      metadata=(LooksLikeGe(), AnnotatedGe(float("nan"))),
      suggested=(float("nan"),),
    ),
    compact=True,
  )

  assert "bounds" not in payload
  assert "choices" not in payload


def test_compact_omits_nonfinite_defaults() -> None:
  for value in (float("nan"), float("inf"), float("-inf")):
    payload = script.search_param_payload(
      script.SearchParam(annotation=float, default=value), compact=True
    )
    assert "default" not in payload
    json.dumps(payload, allow_nan=False)


def test_exact_tags_take_precedence_over_legacy_off_and_value() -> None:
  for legacy in ({"mode": "off"}, {"value": 7}):
    parsed = script.search_param_from_json({
      **legacy,
      "type": "int",
      "metadata": [{"kind": "ge", "value": 1}],
    })

    assert isinstance(parsed, script.SearchParam)
    assert any(getattr(item, "ge", None) == 1 for item in parsed.metadata)


def test_compact_choices_preserve_bool_and_int_values() -> None:
  payload = script.search_param_payload(
    script.SearchParam(
      annotation=int | bool,
      suggested=(False, 0, True, 1),
    ),
    compact=True,
  )

  assert payload["choices"] == [False, 0, True, 1]


def test_cyclic_opaque_suggested_metadata_is_unsupported() -> None:
  cyclic: list[object] = []
  cyclic.append(cyclic)
  param = script.SearchParam(annotation=object, suggested=(cyclic,))

  with pytest.raises(TypeError, match="compact=True"):
    script.search_param_payload(param)

  assert "choices" not in script.search_param_payload(param, compact=True)


def test_compact_omits_unexpandable_powers() -> None:
  from nonfig import Powers

  payload = script.search_param_payload(
    script.SearchParam(
      annotation=float,
      suggested=(Powers[1e308, 2, 3],),
    ),
    compact=True,
  )

  assert "choices" not in payload


def test_compact_omits_excessive_powers_expansion() -> None:
  from nonfig import Powers

  payload = script.search_param_payload(
    script.SearchParam(
      annotation=float,
      suggested=(Powers[1, 0, 10_001],),
    ),
    compact=True,
  )

  assert "choices" not in payload


def test_compact_omits_expensive_single_power() -> None:
  from nonfig import Powers

  payload = script.search_param_payload(
    script.SearchParam(
      annotation=int,
      suggested=(Powers[2, 100_001, 100_001],),
    ),
    compact=True,
  )

  assert "choices" not in payload


def test_compact_uses_most_restrictive_mixed_bounds() -> None:
  from nonfig import Ge, Gt, Le, Lt

  payload = script.search_param_payload(
    script.SearchParam(
      annotation=float,
      metadata=(Ge[0.0], Gt[1.0], Le[10.0], Lt[9.0]),
    ),
    compact=True,
  )

  assert payload["bounds"] == {
    "high": 9.0,
    "high_inclusive": False,
    "low": 1.0,
    "low_inclusive": False,
  }


def test_untouched_dump_execute() -> None:
  from dataclasses import dataclass

  from nonfig import DEFAULT, configurable

  @configurable
  @dataclass
  class TestModel:
    lr: Hyper[float] = 0.01

  def main(model: TestModel.Config = DEFAULT) -> TestModel:
    return model

  _spec = cast("script.ScriptSpec", script.run(main, searchables=["model"]))

  untouched_override = {"mode": "search", "type": "float"}
  sv = script.SearchableValue(
    name="model",
    config=TestModel.Config(),
    overrides={"lr": untouched_override},
  )
  space = sv.search_space()
  assert "lr" in space


def test_cli_dump_compact_flag(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  path = tmp_path / "script_compact.py"
  path.write_text(
    """
from dataclasses import dataclass
from nonfig import DEFAULT, Hyper, Ge, configurable, script

@configurable
@dataclass
class Model:
  x: Hyper[int, Ge[1]] = 5

def main(model: Model.Config = DEFAULT):
  return model

script.run(main, searchables=["model"])
""",
    encoding="utf-8",
  )

  spec = script.load(path)
  script.run_argv(spec, ["dump", "--compact"])
  captured = capsys.readouterr().out
  data = json.loads(captured)
  assert data["search"]["model"]["encoding"] == "compact"


_FAILING_CONSTRUCTOR_SCRIPT = """
from dataclasses import dataclass

from nonfig import Hyper, configurable, script


@configurable
@dataclass
class Data:
  path: Hyper[str] = "missing.csv"

  def __post_init__(self) -> None:
    raise OSError(f"cannot open {self.path}")


def train(data: Data.Config) -> Data:
  return data


script.run(train, defaults={"data": Data.Config()})
"""


def test_main_reports_config_errors_without_traceback(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  path = tmp_path / "failing_script.py"
  path.write_text(_FAILING_CONSTRUCTOR_SCRIPT, encoding="utf-8")
  spec = script.load(path)

  with pytest.raises(SystemExit) as exit_info:
    script.main(spec, ["data.nope=1"])

  assert exit_info.value.code == 2
  assert "Unknown config field 'data.nope'" in capsys.readouterr().err


def test_main_propagates_errors_raised_by_configured_constructors(
  tmp_path: Path,
) -> None:
  path = tmp_path / "failing_script.py"
  path.write_text(_FAILING_CONSTRUCTOR_SCRIPT, encoding="utf-8")
  spec = script.load(path)

  # The user's constructor failing is a bug in the script, not a usage error:
  # it must keep its type and traceback instead of becoming "exit 2".
  with pytest.raises(OSError, match=r"cannot open other\.csv"):
    script.main(spec, ["data.path=other.csv"])


def test_cli_propagates_errors_raised_while_loading_the_script(tmp_path: Path) -> None:
  path = tmp_path / "broken_script.py"
  path.write_text("raise RuntimeError('boom')\n", encoding="utf-8")

  with pytest.raises(RuntimeError, match="boom"):
    script_cli.main(["dump", str(path)])


def test_cli_reports_nonfig_load_errors_as_usage_errors(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  path = tmp_path / "no_registration.py"
  path.write_text("VALUE = 1\n", encoding="utf-8")

  with pytest.raises(SystemExit) as exit_info:
    script_cli.main(["dump", str(path)])

  assert exit_info.value.code == 2
  assert "did not call nonfig.script.run" in capsys.readouterr().err
