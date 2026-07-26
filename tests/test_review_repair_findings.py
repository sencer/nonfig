"""Focused regression tests for all 12 review-repair findings."""

from __future__ import annotations

import copy
import dataclasses
import pickle  # noqa: S403
from types import MappingProxyType
from typing import Annotated, Any

from pydantic import Field, ValidationError
import pytest

from nonfig import DEFAULT, BoundFunction, Hyper, MultipleOf, configurable
from nonfig.constraints import validate_constraint_conflicts
from nonfig.extraction import get_type_hints_safe
from nonfig.script import ScriptSpec, dump_payload, search_param_from_json


@configurable
def global_compute(x: int, rate: Hyper[float] = 0.1) -> float:
  return x * rate


# Finding 1: __nonfig_target__ metadata and subclass-aware nested Config validation
def test_target_and_subclass_validation() -> None:
  @configurable
  @dataclasses.dataclass
  class Base:
    val: int = 1

  @configurable
  @dataclasses.dataclass
  class Sub(Base):
    val: int = 2

  @configurable
  @dataclasses.dataclass
  class Container:
    component: Base = DEFAULT

  assert Base.Config.__nonfig_target__ is Base
  assert Sub.Config.__nonfig_target__ is Sub

  # Sub instance and Sub.Config should validate as Base in Container.Config
  c1 = Container.Config(component=Sub.Config(val=10))
  made = c1.make()
  assert isinstance(made.component, Sub)
  assert made.component.val == 10

  @configurable
  @dataclasses.dataclass
  class Unrelated:
    val: int = 99

  with pytest.raises(ValidationError):
    Container.Config(component=Unrelated.Config())


# Finding 2: validate_default dataclass factories without decoration calls
def test_dataclass_default_factory_no_decoration_call() -> None:
  calls: list[int] = []

  def factory() -> list[str]:
    calls.append(1)
    return ["default_item"]

  @configurable
  @dataclasses.dataclass
  class DataModel:
    items: list[str] = dataclasses.field(default_factory=factory)

  assert calls == []
  inst = DataModel.Config()
  assert calls == [1]
  made = inst.make()
  assert made.items == ["default_item"]


def test_dataclass_default_factory_invalid_coerced_once() -> None:
  exec_count = 0

  def coerce_factory() -> int:
    nonlocal exec_count
    exec_count += 1
    return 42

  @configurable
  @dataclasses.dataclass
  class CoercedModel:
    val: float = dataclasses.field(default_factory=coerce_factory)

  # Check factory called once during default config instantiation
  c = CoercedModel.Config()
  assert exec_count == 1
  assert c.val == pytest.approx(42.0)

  def invalid_factory() -> dict[str, int]:
    return {"invalid": 123}

  with pytest.raises(ValidationError):

    @configurable
    @dataclasses.dataclass
    class InvalidFactoryModel:
      val: int = dataclasses.field(default_factory=invalid_factory)

    InvalidFactoryModel.Config()


def test_dataclass_factory_validation_cannot_be_disabled_by_field_metadata() -> None:
  @configurable
  @dataclasses.dataclass
  class Target:
    value: Annotated[int, Field(validate_default=False)] = dataclasses.field(
      default_factory=lambda: None
    )

  with pytest.raises(ValidationError):
    Target.Config()


def test_required_dataclass_initvar_is_a_config_field() -> None:
  @configurable
  @dataclasses.dataclass
  class Target:
    value: int
    transient: dataclasses.InitVar[int]
    total: int = dataclasses.field(init=False)

    def __post_init__(self, transient: int) -> None:
      self.total = self.value + transient

  with pytest.raises(ValidationError):
    Target.Config(value=2)

  config = Target.Config(value=2, transient=3)
  assert config.make().total == 5


def test_string_default_is_not_evaluated_during_decoration() -> None:
  calls = 0

  def mark() -> str:
    nonlocal calls
    calls += 1
    return "evaluated"

  @configurable
  def target(value: Hyper[str] = "mark()") -> str:
    return value

  assert calls == 0
  assert target.Config().value == "mark()"


# Finding 3: per-annotation fallback type-hint resolution
def test_per_annotation_fallback_type_hint() -> None:
  class Dummy:
    pass

  Dummy.__annotations__ = {
    "valid_field": "int",
    "quoted_valid": "'int'",
    "invalid_field": "NonExistentType12345",
    "quoted_invalid": "'NonExistentType12345'",
  }
  hints = get_type_hints_safe(Dummy)
  assert hints["valid_field"] is int
  assert hints["quoted_valid"] is int
  assert hints["invalid_field"] == "NonExistentType12345"
  assert hints["quoted_invalid"] == "'NonExistentType12345'"


# Finding 4: per-make nestedness recomputation
def test_per_make_nestedness_recomputation() -> None:
  @configurable
  @dataclasses.dataclass
  class Child:
    name: str = "child"

  @configurable
  @dataclasses.dataclass
  class Parent:
    child: float | Child = 1.0

  cfg = Parent.Config(child=1.0)
  assert cfg.make().child == pytest.approx(1.0)

  # Mutate attribute dynamically and ensure make() recomputes nestedness
  object.__setattr__(cfg, "child", Child.Config(name="updated"))
  made = cfg.make()
  assert isinstance(made.child, Child)
  assert made.child.name == "updated"


# Finding 5: actionable stale dataclass inheritance detection before validation and make
def test_stale_dataclass_inheritance_detection() -> None:
  @dataclasses.dataclass
  class BaseDC:
    x: int = 1

  class ChildDC(BaseDC):
    y: str = "hello"  # Missing @dataclass on ChildDC

  with pytest.raises(TypeError, match="Stale dataclass inheritance detected"):
    configurable(ChildDC)


# Finding 6: deterministic duplicate MultipleOf/Pattern handling
def test_deterministic_duplicate_multipleof_pattern() -> None:
  assert (
    validate_constraint_conflicts({"multiple_of": [4, 6]}, param_name="test_param")[
      "multiple_of"
    ]
    == 12
  )
  assert (
    validate_constraint_conflicts({"multiple_of": [6, 4]}, param_name="test_param")[
      "multiple_of"
    ]
    == 12
  )
  with pytest.raises(ValueError, match="Conflicting constraints"):
    validate_constraint_conflicts({"multiple_of": [0, 4]}, param_name="test_param")

  # Identical duplicates resolve to single value
  resolved_multiple = validate_constraint_conflicts(
    {"multiple_of": [4, 4], "pattern": [r"^[a-z]+$", r"^[a-z]+$"]},
    param_name="test_param",
  )
  assert resolved_multiple["multiple_of"] == 4
  assert resolved_multiple["pattern"] == "^[a-z]+$"


# Finding 7: public MakeableModel reserved-name collision rejection
def test_reserved_name_collision_rejection() -> None:
  reserved_names = [
    "make",
    "model_copy",
    "model_json_schema",
    "model_extra",
    "model_dump",
    "model_config",
    "copy",
  ]
  for reserved_name in reserved_names:

    class Target:
      pass

    code = f"def __init__(self, {reserved_name}: int = 1): pass"
    loc = {}
    exec(code, globals(), loc)  # noqa: S102
    Target.__init__ = loc["__init__"]

    with pytest.raises(ValueError, match="reserved"):
      configurable(Target)


def test_speculative_reserved_names_are_valid_hyper_params() -> None:
  for name in ("with_overrides", "to_dict", "from_dict"):
    namespace: dict[str, object] = {}
    exec(  # noqa: S102
      f"def target({name}: Hyper[int] = 1) -> int: return {name}", globals(), namespace
    )
    target = configurable(namespace["target"])
    assert target.Config(**{name: 2}).make()() == 2


# Finding 8: read-only MappingProxyType BoundFunction.keywords retaining partial behavior/copy/pickle
def test_bound_function_keywords_read_only_copy_pickle() -> None:
  bound_fn = global_compute.Config(rate=0.5).make()

  assert isinstance(bound_fn.keywords, MappingProxyType)
  assert bound_fn.keywords["rate"] == pytest.approx(0.5)
  with pytest.raises(TypeError):
    bound_fn.keywords["rate"] = 0.9  # Read-only check
  with pytest.raises(AttributeError, match="immutable"):
    bound_fn._private = "blocked"
  with pytest.raises(AttributeError, match="immutable"):
    bound_fn.__setstate__((global_compute, (), {"rate": 0.9}, None))
  with pytest.raises(TypeError):
    vars(bound_fn)["rate"] = 0.9
  assert bound_fn.rate == pytest.approx(0.5)

  # Test partial execution behavior
  assert bound_fn(10) == pytest.approx(5.0)

  # Test copy behavior
  copied = copy.copy(bound_fn)
  assert isinstance(copied.keywords, MappingProxyType)
  assert copied(10) == pytest.approx(5.0)

  # Test deepcopy behavior
  deep_copied = copy.deepcopy(bound_fn)
  assert deep_copied(10) == pytest.approx(5.0)

  # Test pickle serialization
  pickled = pickle.dumps(bound_fn)
  unpickled = pickle.loads(pickled)  # noqa: S301
  assert unpickled(10) == pytest.approx(5.0)


def test_bound_function_deepcopy_preserves_recursive_aliases() -> None:
  def identity(data: list[Any]) -> list[Any]:
    return data

  data: list[Any] = []
  bound = BoundFunction(identity, data=data)
  data.append(bound)

  copied = copy.deepcopy(bound)

  assert copied.keywords["data"][0] is copied
  assert copied()[0] is copied


# Finding 9: active-path ContextVar runtime cycle detection across generated make calls
def test_contextvar_cycle_detection() -> None:
  @configurable
  @dataclasses.dataclass
  class Node:
    next_node: Any = None

  node_a = Node.Config()
  node_b = Node.Config(next_node=node_a)
  object.__setattr__(node_a, "next_node", node_b)

  with pytest.raises(RecursionError, match="Circular reference detected"):
    node_a.make()


# Finding 10: exact default and compact opt-in search JSON with stable tags, legacy parsing, CLI/API flags
def test_compact_search_json_and_legacy_parsing() -> None:
  @configurable
  @dataclasses.dataclass
  class HyperModel:
    lr: Hyper[float, MultipleOf[2]] = 4.0

  @configurable
  @dataclasses.dataclass
  class Pipeline:
    model: HyperModel.Config = DEFAULT

  spec = ScriptSpec(target=Pipeline, config_cls=Pipeline.Config, searchables=("model",))

  # Test default vs compact dump
  payload_default = dump_payload(spec, compact=False)
  payload_compact = dump_payload(spec, compact=True)

  assert payload_default["search"]["model"]["encoding"] == "exact"
  assert payload_compact["search"]["model"]["encoding"] == "compact"
  assert "mode" in payload_default["search"]["model"]["parameters"]["lr"]
  assert "mode" not in payload_compact["search"]["model"]["parameters"]["lr"]

  # Test legacy choices parsing
  legacy_entry = {"choices": [10, 20], "type": "int", "tags": ["legacy"]}
  parsed = search_param_from_json(legacy_entry)
  assert parsed is not None
  assert parsed.choices == (10, 20)


def test_same_name_different_class_rejected() -> None:
  def create_comp1() -> type:
    @configurable
    @dataclasses.dataclass
    class Component:
      val1: int = 1

    return Component

  def create_comp2() -> type:
    @configurable
    @dataclasses.dataclass
    class Component:
      val2: int = 2

    return Component

  Component1 = create_comp1()  # noqa: N806
  Component2 = create_comp2()  # noqa: N806

  @configurable
  @dataclasses.dataclass
  class Container:
    comp: Component1 = DEFAULT

  c1 = Container.Config(comp=Component1.Config(val1=10))
  assert c1.make().comp.val1 == 10

  with pytest.raises(ValidationError) as exc_info:
    Container.Config(comp=Component2.Config(val2=20))
  assert "not a valid subtype" not in str(exc_info.value)
