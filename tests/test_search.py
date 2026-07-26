"""Tests for search-space and flattening helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar as CV, Literal  # noqa: N817

from pydantic import Field
import pytest

from nonfig import (
  DEFAULT,
  Ge,
  Gt,
  Hyper,
  Le,
  LogScale,
  LogScaleSpec,
  Lt,
  MultipleOf,
  Powers,
  Suggested,
  configurable,
  default_search_space,
  flatten_config,
  unflatten_config,
)


@configurable
class SearchOptimizer:
  def __init__(
    self,
    lr: Hyper[float, Ge[0.0], Le[1.0], Suggested[0.001, 0.01]] = 0.01,
  ) -> None:
    self.lr = lr


@configurable
class SearchTrainer:
  def __init__(
    self,
    optimizer: SearchOptimizer = DEFAULT,
    batch_size: Hyper[int, Ge[16], Le[256], Suggested[32, 64, 128]] = 64,
  ) -> None:
    self.optimizer = optimizer
    self.batch_size = batch_size


@configurable
class SearchRegistry:
  def __init__(
    self,
    optimizers: Mapping[str, SearchOptimizer] = DEFAULT,
  ) -> None:
    self.optimizers = optimizers


@configurable
class SearchModel:
  def __init__(self, width: Hyper[int, Ge[1], Le[10]] = 4) -> None:
    self.width = width


@configurable
class SearchSuggestedBoundsModel:
  def __init__(
    self,
    x: Hyper[int, Ge[0], Suggested[Lt[100], MultipleOf[5]]] = 10,
  ) -> None:
    self.x = x


@configurable
class SearchExponentialModel:
  def __init__(
    self,
    learning_rate: Hyper[
      float,
      Gt[0.0],
      Suggested[LogScale, LogScale[2], Powers[10, -5, -2]],
    ] = 1e-3,
  ) -> None:
    self.learning_rate = learning_rate


@configurable
class SearchCategoricalModel:
  def __init__(
    self,
    method: Hyper[Literal["standard", "fibonacci", "woodie"]] = "standard",
    mode: Literal["fast", "slow"] = "fast",
  ) -> None:
    self.method = method
    self.mode = mode


def test_hyper_marker_preserves_callable_json_schema_extra() -> None:
  def customize(schema: dict[str, object]) -> None:
    schema["custom"] = True

  @configurable
  class Model:
    def __init__(
      self,
      value: Hyper[int, Field(json_schema_extra=customize)] = 1,
    ) -> None:
      self.value = value

  assert Model.Config.model_json_schema()["properties"]["value"]["custom"] is True
  assert "value" in default_search_space(Model.Config())


def test_flatten_and_unflatten_nested_dict() -> None:
  data = {"a": {"b": 1, "c": {"d": 2}}, "name": "x"}

  flat = flatten_config(data)

  assert flat == {"a__b": 1, "a__c__d": 2, "name": "x"}
  assert unflatten_config(flat) == data


def test_flatten_and_unflatten_lists() -> None:
  data = {"items": [{"x": 1}, {"x": 2}]}

  flat = flatten_config(data)

  assert flat == {"items__0__x": 1, "items__1__x": 2}
  assert unflatten_config(flat) == data


def test_flatten_config_rejects_empty_separator() -> None:
  with pytest.raises(ValueError, match="separator must not be empty"):
    flatten_config({"a": 1}, sep="")


def test_unflatten_config_rejects_empty_separator() -> None:
  with pytest.raises(ValueError, match="separator must not be empty"):
    unflatten_config({"a": 1}, sep="")


@pytest.mark.parametrize(
  "flat",
  [
    {"a": 1, "a__b": 2},
    {"a__b": 2, "a": 1},
    {"items__0": 1, "items__0__x": 2},
    {"items__0__x": 2, "items__0": 1},
    {"items__0": None, "items__0__x": 2},
    {"a": [], "a__0": 1},
    {"a": {}, "a__b": 1},
  ],
)
def test_unflatten_config_rejects_conflicting_paths(
  flat: dict[str, object],
) -> None:
  with pytest.raises(ValueError, match="prefix already contains"):
    unflatten_config(flat)


def test_flatten_config_model() -> None:
  config = SearchTrainer.Config()

  assert flatten_config(config) == {"optimizer__lr": 0.01, "batch_size": 64}


def test_default_search_space_with_nested_config() -> None:
  space = default_search_space(SearchTrainer.Config())

  assert set(space) == {"optimizer__lr", "batch_size"}
  assert space["optimizer__lr"].default == pytest.approx(0.01)
  assert space["optimizer__lr"].metadata[0].ge == pytest.approx(0.0)
  assert space["optimizer__lr"].metadata[1].le == pytest.approx(1.0)
  assert space["optimizer__lr"].suggested == (0.001, 0.01)
  assert space["batch_size"].default == 64
  assert space["batch_size"].suggested == (32, 64, 128)


def test_default_search_space_walks_mapping_values() -> None:
  cfg = SearchRegistry.Config(
    optimizers={
      "primary": SearchOptimizer.Config(lr=0.02),
      "secondary": SearchOptimizer.Config(lr=0.03),
    }
  )

  space = default_search_space(cfg)

  assert set(space) == {"optimizers__primary__lr", "optimizers__secondary__lr"}
  assert space["optimizers__primary__lr"].default == pytest.approx(0.02)
  assert space["optimizers__secondary__lr"].metadata[1].le == pytest.approx(1.0)


def test_default_search_space_for_config_class() -> None:
  space = default_search_space(SearchModel.Config)

  assert space["width"].default == 4
  assert space["width"].metadata[0].ge == 1
  assert space["width"].metadata[1].le == 10


def test_suggested_accepts_unenforced_constraint_metadata() -> None:
  space = default_search_space(SearchSuggestedBoundsModel.Config)

  param = space["x"]
  assert param.default == 10
  assert param.metadata[0].ge == 0
  assert param.suggested[0].lt == 100
  assert param.suggested[1].multiple_of == 5

  SearchSuggestedBoundsModel.Config(x=1000)

  with pytest.raises(ValueError):
    SearchSuggestedBoundsModel.Config(x=-1)


def test_suggested_exponential_search_primitives() -> None:
  space = default_search_space(SearchExponentialModel.Config)

  param = space["learning_rate"]
  log_scale, log_scale_base_2, powers = param.suggested

  assert log_scale is LogScale
  assert isinstance(log_scale_base_2, LogScaleSpec)
  assert log_scale_base_2.base == 2
  assert powers == Powers[10, -5, -2]
  assert powers.values == pytest.approx((1e-5, 1e-4, 1e-3, 1e-2))


def test_default_search_space_infers_literal_choices() -> None:
  space = default_search_space(SearchCategoricalModel.Config)

  assert space["method"].default == "standard"
  assert space["method"].choices == ("standard", "fibonacci", "woodie")
  assert space["method"].suggested == ()
  assert space["mode"].default == "fast"
  assert space["mode"].choices == ("fast", "slow")


def test_classvar_alias_does_not_make_a_child_inherit_parent_config() -> None:
  @configurable
  @dataclass
  class Base:
    value: int = 1

  @configurable
  class Child(Base):
    marker: CV[int] = 1

  assert type(Child.Config().make()) is Child
