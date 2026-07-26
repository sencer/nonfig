from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import dataclasses
from typing import Any, ClassVar

import pytest

from nonfig import DEFAULT, Hyper, configurable
from nonfig.models import recursive_make


# Item 1: Target-Init Freshness Tests
def test_target_init_freshness_decorator_order() -> None:
  class Base:
    x: int = 1

  # Correct order: @configurable above @dataclass
  @configurable
  @dataclasses.dataclass
  class ChildGood(Base):
    y: str = "hello"

  cfg = ChildGood.Config()
  inst = cfg.make()
  assert inst.x == 1
  assert inst.y == "hello"

  # Incorrect order: @dataclass above @configurable
  class Base2:
    x: int = 1

  class ChildBadClass(Base2):
    y: str = "world"

  child_bad = configurable(ChildBadClass)
  child_bad = dataclasses.dataclass(child_bad)

  with pytest.raises(TypeError, match=r"@configurable\n@dataclass\nclass Child"):
    child_bad.Config()


def test_target_init_deliberate_post_generation_replacement() -> None:
  @configurable
  class TargetClass:
    def __init__(self, val: int = 10) -> None:
      self.val = val

  # Create an existing Config instance BEFORE replacing __init__
  cfg = TargetClass.Config(val=20)
  assert cfg.make().val == 20

  # Deliberately replace target __init__
  def new_init(self: Any, val: int = 30) -> None:
    self.val = val

  TargetClass.__init__ = new_init  # type: ignore[assignment]

  # Check before validation/construction
  with pytest.raises(TypeError, match="target __init__ has changed"):
    TargetClass.Config(val=50)

  # Check on previously-created Config instance make()
  with pytest.raises(TypeError, match="target __init__ has changed"):
    cfg.make()


def test_target_init_freshness_dataclass_slots_and_bases() -> None:
  # Dataclass with slots=True
  @configurable
  @dataclasses.dataclass(slots=True)
  class SlottedTarget:
    a: int = 5

  cfg_slot = SlottedTarget.Config(a=10)
  assert cfg_slot.make().a == 10

  # Dataclass inheriting from non-dataclass base
  class NonDCParent:
    p: int = 100

  @configurable
  @dataclasses.dataclass
  class DCChild(NonDCParent):
    c: int = 200

  cfg_dc = DCChild.Config(c=300)
  assert cfg_dc.make().c == 300


def test_method_only_dataclass_child_is_auto_configured() -> None:
  @configurable
  @dataclasses.dataclass
  class Base:
    value: int = 1

  class Child(Base):
    def doubled(self) -> int:
      return self.value * 2

  assert Child.Config(value=3).make().doubled() == 6


def test_classvar_only_dataclass_child_is_auto_configured() -> None:
  @configurable
  @dataclasses.dataclass
  class Base:
    x: int = 1

  class Child(Base):
    label: ClassVar[str] = "x"

  assert Child.Config.__nonfig_target__ is Child
  assert isinstance(Child.Config().make(), Child)
  assert configurable(Child) is Child


def test_explicit_dataclass_child_with_mixed_configurable_bases() -> None:
  @configurable
  @dataclasses.dataclass
  class DataclassBase:
    value: int = 1

  @configurable
  class Marker:
    pass

  @configurable
  @dataclasses.dataclass
  class Child(DataclassBase, Marker):
    extra: int = 2

  made = Child.Config(value=3, extra=4).make()
  assert isinstance(made, Child)
  assert (made.value, made.extra) == (3, 4)


def test_target_freshness_allows_dataclass_pseudo_fields() -> None:
  @configurable
  @dataclasses.dataclass
  class Target:
    value: int = 1
    label: ClassVar[str] = "shared"
    transient: dataclasses.InitVar[int] = 2

  assert Target.Config().make().value == 1


# Item 2: Polymorphic Validator Stored Target Normalization
def test_polymorphic_validator_stored_target_normalization() -> None:
  @configurable
  @dataclasses.dataclass
  class BaseComponent[T]:
    item: T = 0

  @configurable
  @dataclasses.dataclass
  class GenericSub(BaseComponent[int]):
    extra: str = "extra"

  @configurable
  @dataclasses.dataclass
  class System:
    comp: BaseComponent[int] = DEFAULT

  # Passing GenericSub.Config to System.Config (which expects BaseComponent[int])
  # GenericSub stored target is GenericSub (or BaseComponent[int]); get_origin normalizes both
  sys_cfg = System.Config(comp=GenericSub.Config(item=42, extra="custom"))
  made_sys = sys_cfg.make()
  assert made_sys.comp.item == 42
  assert isinstance(made_sys.comp, GenericSub)


# Item 3: Container IDs in recursive_make & ContextVar Path
def test_recursive_make_container_cycle_detection() -> None:
  # Cyclic list
  cyclic_list: list[Any] = []
  cyclic_list.append(cyclic_list)

  with pytest.raises(
    RecursionError, match="Circular reference detected in config: list"
  ):
    recursive_make(cyclic_list)

  # Cyclic dict
  cyclic_dict: dict[str, Any] = {}
  cyclic_dict["self"] = cyclic_dict

  with pytest.raises(
    RecursionError, match="Circular reference detected in config: dict"
  ):
    recursive_make(cyclic_dict)


def test_recursive_make_abstract_container_cycle_detection() -> None:
  from collections.abc import Mapping, Sequence

  class CyclicSequence(Sequence[Any]):
    def __getitem__(self, index: int) -> Any:
      if index == 0:
        return self
      raise IndexError

    def __len__(self) -> int:
      return 1

  class CyclicMapping(Mapping[str, Any]):
    def __getitem__(self, key: str) -> Any:
      if key == "self":
        return self
      raise KeyError(key)

    def __iter__(self):
      return iter(("self",))

    def __len__(self) -> int:
      return 1

  for value in (CyclicSequence(), CyclicMapping()):
    with pytest.raises(RecursionError, match="Circular reference detected"):
      recursive_make(value)


def test_recursive_make_dag_diamond_support() -> None:
  @configurable
  @dataclasses.dataclass
  class LeafNode:
    val: int = 1

  leaf_cfg = LeafNode.Config(val=99)

  # Diamond DAG: shared references across separate branches (not parent-child cycle)
  dag_structure = {
    "left": [leaf_cfg, leaf_cfg],
    "right": [leaf_cfg, {"nested": leaf_cfg}],
  }

  res = recursive_make(dag_structure)
  assert res["left"][0].val == 99
  assert res["left"][1].val == 99
  assert res["right"][1]["nested"].val == 99


def test_active_path_recovery_after_cycle() -> None:
  # Verify ContextVar path is properly reset after RecursionError
  cyclic_list: list[Any] = []
  cyclic_list.append(cyclic_list)

  with pytest.raises(RecursionError):
    recursive_make(cyclic_list)

  # Subsequent make call should work without leaking active path
  @configurable
  @dataclasses.dataclass
  class ValidNode:
    val: int = 5

  valid_cfg = ValidNode.Config(val=10)
  made = valid_cfg.make()
  assert made.val == 10


def test_active_path_concurrency_isolation() -> None:
  # Verify active path ContextVar is isolated per thread and task
  @configurable
  @dataclasses.dataclass
  class Node:
    x: int = 1

  cfg = Node.Config(x=42)

  def worker(_: int) -> int:
    return cfg.make().x

  with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(worker, range(10)))
  assert results == [42] * 10

  async def async_worker() -> int:
    await asyncio.sleep(0)
    return cfg.make().x

  async def run_async_test() -> list[int]:
    return await asyncio.gather(*(async_worker() for _ in range(10)))

  async_results = asyncio.run(run_async_test())
  assert async_results == [42] * 10


def test_reserved_model_name_valid_parameter() -> None:
  @configurable
  def load_llm(
    model_name: Hyper[str] = "bert-base-uncased", temperature: Hyper[float] = 0.7
  ) -> dict[str, Any]:
    return {"model_name": model_name, "temperature": temperature}

  cfg = load_llm.Config(model_name="gpt-4", temperature=0.0)
  assert cfg.model_name == "gpt-4"
  res = cfg.make()()
  assert res["model_name"] == "gpt-4"


def test_container_active_path_cyclic_config() -> None:
  @configurable
  @dataclasses.dataclass
  class Node:
    child: Any = None

  n1 = Node.Config()
  n2 = Node.Config()
  object.__setattr__(n1, "child", n2)
  object.__setattr__(n2, "child", n1)

  with pytest.raises(
    RecursionError, match="Circular reference detected in config: NodeConfig"
  ):
    n1.make()
