"""Tests for search-space and flattening helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar as CV, Literal  # noqa: N817

from pydantic import Field, model_validator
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
  SearchConstraint,
  SearchConstraintError,
  Suggested,
  align_to_step,
  configurable,
  default_search_space,
  flatten_config,
  flatten_search_overrides,
  hydrate_config,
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
class SearchSequence:
  def __init__(self, items: list[int] = []) -> None:  # noqa: B006
    self.items = items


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


def test_class_search_space_skips_factory_fields_without_running_them() -> None:
  calls = 0

  def make_inner():
    nonlocal calls
    calls += 1
    return SearchOptimizer.Config()

  @configurable
  @dataclass
  class Outer:
    inner: SearchOptimizer.Config = field(default_factory=make_inner)

  with pytest.raises(ValueError, match="pass a config instance instead"):
    default_search_space(Outer.Config)
  assert calls == 0
  assert set(default_search_space(Outer.Config())) == {"inner__lr"}
  assert calls == 1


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


def test_align_to_step_floats() -> None:
  assert align_to_step(0.1, 0.95, 0.2) == pytest.approx(0.9)
  assert align_to_step(0.1, 0.9, 0.2) == pytest.approx(0.9)
  assert align_to_step(0.0, 1.0, None) == 1.0


def test_align_to_step_ints() -> None:
  assert align_to_step(10, 25, 10) == 20
  assert isinstance(align_to_step(10, 25, 10), int)


def test_align_to_step_validation() -> None:
  with pytest.raises(ValueError, match="Step must be positive"):
    align_to_step(0.0, 1.0, 0.0)
  with pytest.raises(ValueError, match="Step must be positive"):
    align_to_step(0.0, 1.0, -0.5)
  with pytest.raises(ValueError, match="Empty search interval"):
    align_to_step(2.0, 1.0, 0.1)


def test_flatten_search_overrides_leaves_and_structure() -> None:
  overrides = {
    "optimizer": {
      "lr": [0.001, 0.01],  # Primitive sequence leaf (choices)
    },
    "batch_size": 32,
    "items": [{"name": "a"}, {"name": "b"}],  # Structural sequence
  }
  flat = flatten_search_overrides(overrides)
  assert flat == {
    "optimizer__lr": [0.001, 0.01],
    "batch_size": 32,
    "items__0__name": "a",
    "items__1__name": "b",
  }


def test_flatten_search_overrides_makeable_model() -> None:
  cfg = SearchOptimizer.Config(lr=0.05)
  flat = flatten_search_overrides(cfg)
  assert flat == {"lr": 0.05}


def test_search_constraint_construction_and_repr() -> None:
  c1 = SearchConstraint("fast", "<", "slow")
  assert repr(c1) == "SearchConstraint('fast', '<', right='slow')"

  c2 = SearchConstraint("val", "<=", value=50, message="val too high")
  assert repr(c2) == "SearchConstraint('val', '<=', value=50, message='val too high')"

  with pytest.raises(ValueError, match="requires exactly one of right or value"):
    SearchConstraint("fast", "<")

  with pytest.raises(ValueError, match="requires exactly one of right or value"):
    SearchConstraint("fast", "<", "slow", value=10)

  with pytest.raises(ValueError, match="left path must be non-empty"):
    SearchConstraint("", "<", "slow")

  with pytest.raises(ValueError, match="right path must be non-empty"):
    SearchConstraint("fast", "<", "")

  with pytest.raises(ValueError, match="Unsupported search constraint operator"):
    SearchConstraint("fast", "invalid", "slow")  # type: ignore[arg-type]


def test_search_constraint_validate_and_matches() -> None:
  c = SearchConstraint("fast", "<", "slow")
  data_pass = {"fast": 10, "slow": 20}
  data_fail = {"fast": 30, "slow": 20}

  c.validate(data_pass)
  assert c.matches(data_pass) is True
  assert c.matches(data_fail) is False

  with pytest.raises(SearchConstraintError, match="Search constraint violated"):
    c.validate(data_fail)

  custom_c = SearchConstraint("fast", "<", "slow", message="Custom error")
  with pytest.raises(SearchConstraintError, match="Custom error"):
    custom_c.validate(data_fail)

  c_val = SearchConstraint("fast", "<=", value=15)
  c_val.validate(data_pass)
  assert c_val.matches(data_fail) is False


def test_hydrate_config_instance_and_class() -> None:
  # From class
  hydrated1 = hydrate_config(
    SearchTrainer.Config,
    {"optimizer__lr": 0.02, "batch_size": 128},
  )
  assert hydrated1.optimizer.lr == pytest.approx(0.02)
  assert hydrated1.batch_size == 128
  trainer = hydrated1.make()
  assert isinstance(trainer, SearchTrainer)
  assert trainer.optimizer.lr == pytest.approx(0.02)
  assert trainer.batch_size == 128

  # From instance with nested dictionary update
  hydrated2 = hydrate_config(
    hydrated1,
    {"optimizer": {"lr": 0.03}},
  )
  assert hydrated2.optimizer.lr == pytest.approx(0.03)
  assert hydrated2.batch_size == 128


def test_hydrate_config_with_constraints() -> None:
  constraint = SearchConstraint("optimizer__lr", "<=", value=0.05)

  # Passing constraint
  hydrated = hydrate_config(
    SearchTrainer.Config,
    {"optimizer__lr": 0.04},
    constraints=[constraint],
  )
  assert hydrated.optimizer.lr == pytest.approx(0.04)

  # Violating constraint
  with pytest.raises(SearchConstraintError):
    hydrate_config(
      SearchTrainer.Config,
      {"optimizer__lr": 0.06},
      constraints=[constraint],
    )


def test_hydrate_config_validates_all_updates_transactionally() -> None:
  class CrossFieldConfig(SearchTrainer.Config):
    @model_validator(mode="after")
    def validate_lr_vs_batch(self):
      if self.optimizer.lr * self.batch_size >= 1:
        raise ValueError("learning rate is too large for batch size")
      return self

  # Updating batch_size first would violate the hook until the learning rate
  # update arrives; hydration validates only the completed transaction.
  hydrated = hydrate_config(
    CrossFieldConfig,
    {"batch_size": 256, "optimizer__lr": 0.001},
  )
  assert hydrated.batch_size == 256
  assert hydrated.optimizer.lr == pytest.approx(0.001)

  with pytest.raises(ValueError, match="learning rate is too large"):
    hydrate_config(CrossFieldConfig, {"batch_size": 256, "optimizer__lr": 0.01})


def test_hydrate_config_rejects_invalid_type() -> None:
  with pytest.raises(TypeError, match="Expected MakeableModel"):
    hydrate_config("not_a_config", {"a": 1})  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [-1, "oops"])
def test_hydrate_config_validates_field_values(value: object) -> None:
  with pytest.raises(ValueError):
    hydrate_config(SearchModel.Config, {"width": value})


def test_hydrate_config_rejects_non_fields_even_if_attributes_exist() -> None:
  with pytest.raises(ValueError, match="Unknown config field"):
    hydrate_config(SearchModel.Config, {"model_dump": 1})


def test_hydrate_config_bounds_sequence_expansion() -> None:
  with pytest.raises(ValueError, match="exceeds maximum"):
    unflatten_config({"items__10001": "x"})
  with pytest.raises(ValueError, match="exceeds maximum"):
    hydrate_config(SearchSequence.Config(), {"items__10001": 1})


def test_search_constraint_all_operators() -> None:
  assert SearchConstraint("a", ">", "b").matches({"a": 2, "b": 1}) is True
  assert SearchConstraint("a", ">=", "b").matches({"a": 2, "b": 2}) is True
  assert SearchConstraint("a", "==", "b").matches({"a": 2, "b": 2}) is True
  assert SearchConstraint("a", "!=", "b").matches({"a": 2, "b": 3}) is True
  assert SearchConstraint("a", ">", "b").matches({"a": 1, "b": 2}) is False


def test_search_path_traversal_errors_and_nested() -> None:
  # Missing path in constraint validate
  with pytest.raises(KeyError):
    SearchConstraint("nonexistent", "==", value=1).validate({"a": 1})

  # Attribute error in MakeableModel path
  with pytest.raises(AttributeError):
    SearchConstraint("nonexistent", "==", value=1).validate(SearchOptimizer.Config())

  # Sequence index in get
  data = {"items": [10, 20]}
  SearchConstraint("items__1", "==", value=20).validate(data)

  # Sequence index out of range
  with pytest.raises(IndexError):
    SearchConstraint("items__5", "==", value=20).validate(data)

  # Sequence non-integer index
  with pytest.raises(ValueError, match="non-integer path segment"):
    SearchConstraint("items__bad", "==", value=20).validate(data)

  # Non-container descend
  with pytest.raises(ValueError, match="Cannot descend into"):
    SearchConstraint("items__0__sub", "==", value=20).validate(data)


def test_hydrate_config_nested_containers_and_errors() -> None:
  cfg = SearchRegistry.Config(
    optimizers={
      "primary": SearchOptimizer.Config(lr=0.01),
    }
  )
  hydrated = hydrate_config(
    cfg,
    {
      "optimizers__primary__lr": 0.05,
      "optimizers__secondary": SearchOptimizer.Config(lr=0.02),
    },
  )
  assert hydrated.optimizers["primary"].lr == pytest.approx(0.05)
  assert hydrated.optimizers["secondary"].lr == pytest.approx(0.02)

  # Error on non-existent attribute
  with pytest.raises(ValueError, match="Unknown config field"):
    hydrate_config(SearchOptimizer.Config(), {"nonexistent": 1})


def test_hydrate_config_preserves_polymorphic_nested_subclass() -> None:
  @configurable
  class BaseOpt:
    def __init__(self, lr: Hyper[float, Ge[0.0]] = 0.01) -> None:
      self.lr = lr

  @configurable
  class AdamOpt(BaseOpt):
    def __init__(self, beta: Hyper[float, Ge[0.0], Le[1.0]] = 0.9, **kwargs) -> None:
      super().__init__(**kwargs)
      self.beta = beta

  @configurable
  class Runner:
    def __init__(self, opt: BaseOpt = DEFAULT, epochs: int = 10) -> None:
      self.opt = opt
      self.epochs = epochs

  cfg = Runner.Config(opt=AdamOpt.Config(lr=0.02, beta=0.95), epochs=5)

  # Updating an unrelated field preserves the subclass Config and its extra fields
  h1 = hydrate_config(cfg, {"epochs": 20})
  assert type(h1.opt) is AdamOpt.Config
  assert h1.opt.lr == pytest.approx(0.02)
  assert h1.opt.beta == pytest.approx(0.95)
  assert h1.epochs == 20
  assert isinstance(h1.make().opt, AdamOpt)

  # Updating fields on the polymorphic subclass Config validates against AdamOpt.Config
  h2 = hydrate_config(cfg, {"opt__lr": 0.001, "opt__beta": 0.99})
  assert type(h2.opt) is AdamOpt.Config
  assert h2.opt.lr == pytest.approx(0.001)
  assert h2.opt.beta == pytest.approx(0.99)
  assert isinstance(h2.make().opt, AdamOpt)

  with pytest.raises(ValueError):
    hydrate_config(cfg, {"opt__beta": 2.0})


def test_search_helpers_reject_invalid_inputs_and_empty_sep() -> None:
  with pytest.raises(TypeError, match="Expected MakeableModel"):
    default_search_space("not_a_config")  # type: ignore[arg-type]

  with pytest.raises(ValueError, match="separator must not be empty"):
    default_search_space(SearchModel.Config, sep="")

  with pytest.raises(ValueError, match="separator must not be empty"):
    flatten_search_overrides({"a": 1}, sep="")

  with pytest.raises(ValueError, match="separator must not be empty"):
    hydrate_config(SearchModel.Config, {"width": 5}, sep="")

  with pytest.raises(ValueError, match="separator must not be empty"):
    SearchConstraint("a", "==", value=1).validate({"a": 1}, sep="")


def test_search_primitives_reject_booleans_and_non_finite_values() -> None:
  with pytest.raises(TypeError, match="numeric"):
    _ = LogScale[True]
  with pytest.raises(ValueError, match="finite"):
    _ = LogScale[float("nan")]
  with pytest.raises(ValueError, match="finite"):
    _ = LogScale[float("inf")]

  with pytest.raises(TypeError, match="numeric"):
    _ = Powers[True, 1, 2]
  with pytest.raises(TypeError, match="integers"):
    _ = Powers[2, False, True]
  with pytest.raises(ValueError, match="finite"):
    _ = Powers[float("nan"), 1, 2]

  with pytest.raises(TypeError, match="numeric"):
    align_to_step(True, 2, 1)  # type: ignore[arg-type]
  with pytest.raises(ValueError, match="finite"):
    align_to_step(float("nan"), 1.0, 0.1)
  with pytest.raises(ValueError, match="finite"):
    align_to_step(0.0, 1.0, float("inf"))
