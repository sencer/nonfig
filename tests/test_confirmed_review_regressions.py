"""Confirmed regressions from the repository review.

These tests intentionally live together until the fixes settle, then they can be
moved next to their respective feature tests.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess  # noqa: S404
import sys
from textwrap import dedent

from pydantic import ValidationError
import pytest

from nonfig import DEFAULT, Ge, Hyper, configurable, flatten_config, unflatten_config
from nonfig.extraction import _get_config_class_for_type
from nonfig.stubs import generate_stub_for_file


class _LateDecoratedChild:
  def __init__(self, value: int = 1) -> None:
    self.value = value


_LATE_CHILD_DEFAULT = _LateDecoratedChild()


def test_invalid_function_default_is_rejected_during_decoration() -> None:
  with pytest.raises(ValidationError):

    @configurable
    def invalid_default(value: Hyper[int, Ge[0]] = -1) -> int:
      return value


def test_invalid_class_default_is_rejected_during_decoration() -> None:
  with pytest.raises(ValidationError):

    @configurable
    class InvalidDefault:
      def __init__(self, value: Hyper[int, Ge[0]] = -1) -> None:
        self.value = value


def test_generated_stubs_typecheck_keyword_only_parameters_and_methods(
  tmp_path: Path,
) -> None:
  module = tmp_path / "fixture_module.py"
  module.write_text(
    dedent("""
      from nonfig import Hyper, configurable

      @configurable
      def train(data: list[int], *, epochs: Hyper[int] = 10) -> int:
        return len(data) * epochs

      @configurable
      class Model:
        def __init__(self, *, width: int = 4) -> None:
          self.width = width

      class Calculator:
        @configurable
        def multiply(
          self, value: int, factor: Hyper[int] = 2
        ) -> int:
          return value * factor

        @classmethod
        @configurable
        def scale(cls, value: int, factor: Hyper[int] = 2) -> int:
          return value * factor

        @staticmethod
        @configurable
        def offset(value: int, amount: Hyper[int] = 1) -> int:
          return value + amount
    """),
    encoding="utf-8",
  )
  assert generate_stub_for_file(module) is not None

  (tmp_path / "consumer.py").write_text(
    dedent("""
      from fixture_module import Calculator, Model, train

      train.Config(epochs=3)
      Model.Config(width=8)

      calculator = Calculator()
      calculator.multiply(2, factor=3)
      Calculator.multiply.Config(factor=4)
      configured = calculator.multiply.Config(factor=5).make()
      configured(calculator, 2)

      Calculator.scale(2, factor=3)
      configured_classmethod = Calculator.scale.Config(factor=4).make()
      configured_classmethod(Calculator, 2)

      Calculator.offset(2, amount=3)
      configured_staticmethod = Calculator.offset.Config(amount=4).make()
      configured_staticmethod(2)
    """),
    encoding="utf-8",
  )
  (tmp_path / "pyrightconfig.json").write_text(
    json.dumps({
      "include": ["fixture_module.pyi", "consumer.py"],
      "extraPaths": [str(Path(__file__).parents[1] / "src")],
      "typeCheckingMode": "strict",
    }),
    encoding="utf-8",
  )

  result = subprocess.run(
    [
      sys.executable,
      "-m",
      "basedpyright",
      "--project",
      str(tmp_path / "pyrightconfig.json"),
    ],
    cwd=tmp_path,
    check=False,
    capture_output=True,
    text=True,
  )
  assert result.returncode == 0, result.stdout + result.stderr


def test_late_decoration_invalidates_nested_config_lookup_cache() -> None:
  _get_config_class_for_type.cache_clear()

  @configurable
  class CachePrimer:
    def __init__(self, child: _LateDecoratedChild = _LATE_CHILD_DEFAULT) -> None:
      self.child = child

  configurable(_LateDecoratedChild)

  @configurable
  class Parent:
    def __init__(self, child: _LateDecoratedChild = DEFAULT) -> None:
      self.child = child

  assert Parent.Config().make().child.value == 1


def test_late_decoration_invalidates_optional_function_lookup_cache() -> None:
  class Child:
    def __init__(self, value: int = 1) -> None:
      self.value = value

  optional_child = Child | None
  _get_config_class_for_type.cache_clear()
  assert _get_config_class_for_type(optional_child) is None

  configurable(Child)

  def use_child(child=DEFAULT):
    return child

  use_child.__annotations__ = {"child": optional_child, "return": optional_child}
  configurable(use_child)

  assert use_child.Config().make()().value == 1


def test_configurable_rejects_positional_only_config_fields_early() -> None:
  with pytest.raises(ValueError, match="positional-only parameters"):

    @configurable
    def positional_function(value: Hyper[int] = 1, /) -> int:
      return value

  with pytest.raises(ValueError, match="positional-only parameters"):

    @configurable
    class PositionalClass:
      def __init__(self, value: int = 1, /) -> None:
        self.value = value


def test_flatten_round_trips_nested_empty_containers() -> None:
  value = {"empty_dict": {}, "empty_list": [], "nested": {"empty": {}}}
  assert unflatten_config(flatten_config(value)) == value


@pytest.mark.parametrize(
  "value, message",
  [
    ({"a__b": 1}, "separator"),
    ({"outer": {"0": "zero"}}, "numeric"),
  ],
)
def test_flatten_rejects_ambiguous_dictionary_keys(
  value: dict[str, object], message: str
) -> None:
  with pytest.raises(ValueError, match=message):
    flatten_config(value)
