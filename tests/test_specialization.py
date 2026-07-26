from collections.abc import Mapping
from dataclasses import dataclass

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
  assert "SubAConfig" in str(type(config.module))
  assert "SubAConfig" in str(type(config.other))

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
