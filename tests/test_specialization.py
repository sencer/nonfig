from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pytest

from nonfig import DEFAULT, Hyper, configurable


@configurable
@dataclass
class ComponentA:
  x: int = 1


@configurable
@dataclass
class ComponentB:
  y: int = 2


@configurable
class Client:
  def __init__(self, module: ComponentA = DEFAULT, other: ComponentA = DEFAULT):
    self.module = module
    self.other = other


def test_class_bracket_specialization():
  """Verify Client[module: Sub] syntax for classes."""

  @configurable
  @dataclass
  class SubA(ComponentA):
    z: int = 3

  # Specialization returns a new class
  specialized = Client[{"module": SubA, "other": SubA}]
  assert specialized.__name__ == "Client_Spec"

  config = specialized.Config()
  # Check that it automatically used SubA's config for both
  assert type(config.module) is SubA.Config
  assert type(config.other) is SubA.Config

  instance = config.make()
  assert isinstance(instance.module, SubA)
  assert instance.module.z == 3


def test_recursive_dict_specialization():
  """Verify deep nesting like {"manager": {"strategies": ...}}."""

  @configurable
  @dataclass
  class Manager:
    comp: ComponentA = DEFAULT

  @configurable
  @dataclass
  class Adapter:
    manager: Manager = DEFAULT

  # Specialize Adapter by passing a dict for manager
  spec_adapter = Adapter[{"manager": {"comp": ComponentA[{"x": 100}]}}]

  config = spec_adapter.Config()
  instance = config.make()
  assert instance.manager.comp.x == 100


@configurable
def process(a: Hyper[int] = 1, b: ComponentA = DEFAULT):
  return f"a={a}, b.x={b.x}"


def test_function_specialization_via_type():
  """Verify process.Type[...] syntax for functions."""

  @configurable
  @dataclass
  class SpecializedA(ComponentA):
    pass

  spec_process = process.Type[{"b": SpecializedA}]
  assert spec_process.__name__ == "process_Spec"

  config = spec_process.Config(a=10)
  bound_fn = config.make()
  result = bound_fn()
  assert "a=10" in result
  assert isinstance(config.b, SpecializedA.Config)


def test_original_function_type_accepts_specialized_function_config():
  @configurable
  def caller(fn: process.Type = DEFAULT):
    return fn()

  specialized = process.Type[{"a": 5}]
  config = specialized.Config()

  assert caller.Config(fn=config).fn is config


def test_function_specialization_with_postponed_annotations():
  namespace: dict[str, object] = {}
  exec(  # noqa: S102
    """
from __future__ import annotations
from nonfig import Hyper, configurable

@configurable
def scaled(value: int, scale: Hyper[int] = 1) -> int:
  return value * scale
""",
    namespace,
  )
  scaled = namespace["scaled"]

  specialized = scaled.Type[{"scale": 3}]  # type: ignore[attr-defined]
  assert specialized.Config().make()(4) == 12


def test_mixed_value_and_type_overrides():
  """Verify we can mix HP values and Type overrides in one bracket call."""
  spec_client = Client[{"module": ComponentA[{"x": 42}], "other": ComponentA}]

  config = spec_client.Config()
  assert config.module.x == 42
  assert config.other.x == 1


def test_collection_specialization():
  """Verify specialized classes inside tuples/lists are handled."""

  @configurable
  @dataclass
  class MultiClient:
    items: tuple[ComponentA, ComponentA] = DEFAULT

  spec_a = ComponentA[{"x": 99}]
  spec_multi = MultiClient[{"items": (spec_a, ComponentA)}]

  config = spec_multi.Config()
  instance = config.make()
  assert instance.items[0].x == 99
  assert instance.items[1].x == 1
  assert isinstance(instance.items[0], ComponentA)


def test_mapping_specialization_with_configurable_values():
  """Verify dict overrides specialize mapping values, not the mapping itself."""

  @configurable
  @dataclass
  class Registry:
    components: Mapping[str, ComponentA] = DEFAULT

  spec_registry = Registry[
    {
      "components": {
        "fast": ComponentA[{"x": 10}],
        "plain": ComponentA,
        "nested": {"x": 20},
      }
    }
  ]

  config = spec_registry.Config()
  instance = config.make()

  assert config.components["fast"].x == 10
  assert config.components["plain"].x == 1
  assert config.components["nested"].x == 20
  assert instance.components["fast"].x == 10
  assert isinstance(instance.components["plain"], ComponentA)


def test_double_specialization_is_independent():
  """Verify that specializing a specialized class creates an independent copy."""

  @configurable
  @dataclass
  class Inner:
    x: int = 1

  @configurable
  @dataclass
  class Outer:
    inner: Inner = DEFAULT

  spec1 = Outer[{"inner": Inner[{"x": 10}]}]
  spec2 = spec1[{"inner": Inner[{"x": 20}]}]  # specializing a _Spec

  cfg1 = spec1.Config()
  cfg2 = spec2.Config()

  assert cfg1.inner.x == 10
  assert cfg2.inner.x == 20
  # Spec1 must not be mutated by creating Spec2
  assert spec1.Config().inner.x == 10


def test_slice_overrides_for_configurable_function() -> None:
  """Verify fn.Type['param': val] slice override syntax."""

  @configurable
  def moving_average(window: Hyper[int] = 5, multiplier: Hyper[float] = 1.0) -> float:
    return window * multiplier

  @configurable
  class Strategy:
    def __init__(
      self,
      long_ma: moving_average.Type["window":100, "multiplier":2.0] = DEFAULT,  # noqa: F821
    ):
      self.long_ma = long_ma

  cfg = Strategy.Config()
  assert cfg.long_ma.window == 100
  assert cfg.long_ma.multiplier == 2.0

  strat = cfg.make()
  assert strat.long_ma() == 200.0

  # A partial mapping is relative to the field's preset, like for classes.
  custom_cfg = Strategy.Config(long_ma={"window": 50})
  assert custom_cfg.long_ma.window == 50
  assert custom_cfg.long_ma.multiplier == 2.0
  assert custom_cfg.make().long_ma() == 100.0

  custom_cfg2 = Strategy.Config(long_ma={"window": 50, "multiplier": 3.0})
  assert custom_cfg2.make().long_ma() == 150.0


def test_slice_overrides_for_configurable_class() -> None:
  """Verify Class['param': val] slice specialization syntax."""

  @configurable
  class Optimizer:
    def __init__(self, lr: Hyper[float] = 0.01, beta: Hyper[float] = 0.9):
      self.lr = lr
      self.beta = beta

  fast_opt = Optimizer["lr":0.001, "beta":0.95]
  opt = fast_opt.Config().make()
  assert opt.lr == 0.001
  assert opt.beta == 0.95

  @configurable
  class Trainer:
    def __init__(self, optimizer: Optimizer["lr":1e-4] = DEFAULT):  # noqa: F821
      self.optimizer = optimizer

  trainer_cfg = Trainer.Config()
  assert trainer_cfg.optimizer.lr == 1e-4
  assert trainer_cfg.make().optimizer.lr == 1e-4


def test_overrides_deprecation_warning() -> None:
  """Verify that Overrides[T, ...] emits a DeprecationWarning."""
  from nonfig.typedefs import Overrides

  @configurable
  def dummy_fn(x: Hyper[int] = 1) -> int:
    return x

  with pytest.deprecated_call():
    _ = Overrides[dummy_fn.Type, "x":10]


@configurable
def scaled(
  x: int,
  k: Hyper[int] = 1,
  items: Hyper[list[int]] = [1],  # noqa: B006 - checks each call gets a fresh copy
) -> tuple[int, list[int]]:
  return x * k, items


def test_specialized_function_accepts_hyperparameters_by_position() -> None:
  preset = scaled.Type["k":5]

  assert preset(2)[0] == 10
  assert preset(2, 3)[0] == 6
  assert preset(2, k=3)[0] == 6


def test_specialized_function_treats_explicit_default_as_preset_default() -> None:
  preset = scaled.Type["k":5]

  assert preset(2, k=DEFAULT)[0] == 10
  assert preset(2, DEFAULT)[0] == 10


def test_specialized_function_gives_each_call_fresh_mutable_defaults() -> None:
  preset = scaled.Type["k":5]

  first = preset(1)[1]
  first.append(99)

  assert preset(1)[1] == [1]


def test_identical_presets_are_one_object_regardless_of_key_order() -> None:
  @configurable
  class Pair:
    def __init__(self, a: Hyper[int] = 0, b: Hyper[int] = 0) -> None:
      self.a, self.b = a, b

  assert Pair["a":1, "b":2] is Pair["b":2, "a":1]
  assert Pair["b":2]["a":1] is Pair["a":1, "b":2]
  assert Pair["a":1, "b":2].Config() == Pair["b":2, "a":1].Config()


def _collect_without_bounded_caches() -> None:
  """Clear nonfig's size-limited caches (they hold recent classes) and collect."""
  import gc

  from nonfig import extraction

  extraction._get_config_class_for_type.cache_clear()  # pyright: ignore[reportPrivateUsage]
  extraction.get_type_hints_safe.cache_clear()
  extraction._resolve_generic_bindings.cache_clear()  # pyright: ignore[reportPrivateUsage]
  gc.collect()
  gc.collect()


def test_presets_are_freed_with_their_class() -> None:
  import weakref

  def make_local() -> tuple[weakref.ref[Any], weakref.ref[Any]]:
    @configurable
    class Local:
      def __init__(self, a: Hyper[int] = 0) -> None:
        self.a = a

    preset = Local["a":1]
    assert preset is Local["a":1]
    return weakref.ref(Local), weakref.ref(preset)

  origin_ref, preset_ref = make_local()
  _collect_without_bounded_caches()

  assert origin_ref() is None
  assert preset_ref() is None


def test_function_presets_are_freed_with_their_function() -> None:
  import weakref

  def make_local() -> tuple[weakref.ref[Any], weakref.ref[Any]]:
    @configurable
    def local(x: int, k: Hyper[int] = 1) -> int:
      return x * k

    preset = local.Type["k":2]
    assert preset(3) == 6
    return weakref.ref(local), weakref.ref(preset)

  origin_ref, preset_ref = make_local()
  _collect_without_bounded_caches()

  assert origin_ref() is None
  assert preset_ref() is None


def test_preset_config_keeps_its_preset_identity_alive() -> None:
  @configurable
  class Kept:
    def __init__(self, a: Hyper[int] = 0) -> None:
      self.a = a

  config = Kept["a":3].Config()
  _collect_without_bounded_caches()

  # Nothing holds the preset handle itself, yet asking again finds the same one.
  assert isinstance(config, Kept["a":3].Config)
  assert config == Kept["a":3].Config()


def test_subclass_presets_do_not_share_the_base_cache() -> None:
  @configurable
  class Parent:
    def __init__(self, a: Hyper[int] = 0) -> None:
      self.a = a

  class Child(Parent):
    pass

  parent_preset = Parent["a":1]
  child_preset = Child["a":1]

  assert child_preset is not parent_preset
  assert type(child_preset.Config().make()) is Child
  assert Child["a":1] is child_preset


def test_copied_function_namespace_does_not_share_presets() -> None:
  import functools

  from nonfig.generation import specialize

  @configurable
  def base(x: int, k: Hyper[int] = 1) -> int:
    return x * k

  base_preset = base.Type["k":2]

  # functools.wraps copies __dict__, including base's preset cache entry.
  @functools.wraps(base)
  def wrapped(x: int, k: int = 1) -> int:
    return base(x, k=k)

  wrapped_preset = specialize(wrapped, {"k": 2})

  assert wrapped_preset is not base_preset
  assert specialize(wrapped, {"k": 2}) is wrapped_preset
  assert base.Type["k":2] is base_preset
