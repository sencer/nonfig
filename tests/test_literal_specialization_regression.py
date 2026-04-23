from dataclasses import dataclass
from typing import Any

from nonfig import DEFAULT, configurable


@configurable
class Leaf:
  def __init__(self, val: int = 0):
    self.val = val

  def action(self):
    return f"Leaf({self.val})"


@configurable
class Container:
  def __init__(self, items: list[Any] = DEFAULT):
    self.items = items


def test_list_literal_specialization_hydration():
  """Verify that [Leaf, Leaf] specialization triggers hydration."""
  spec_cls = Container[{"items": [Leaf, Leaf]}]
  cfg = spec_cls.Config(items=[{"val": 10}, {"val": 20}])
  instance = cfg.make()

  # Check that they are instances, not dicts
  assert isinstance(instance.items[0], Leaf)
  assert isinstance(instance.items[1], Leaf)
  assert instance.items[0].val == 10
  assert instance.items[1].val == 20
  assert instance.items[0].action() == "Leaf(10)"


def test_tuple_literal_specialization_hydration():
  """Verify that (Leaf, Leaf) specialization triggers hydration."""
  spec_cls = Container[{"items": (Leaf, Leaf)}]
  cfg = spec_cls.Config(items=[{"val": 30}, {"val": 40}])
  instance = cfg.make()

  assert isinstance(instance.items[0], Leaf)
  assert isinstance(instance.items[1], Leaf)
  assert instance.items[0].val == 30
  assert instance.items[1].val == 40


@configurable
@dataclass
class NestedContainer:
  child: Container = DEFAULT


def test_recursive_literal_specialization():
  """Verify that nested literal specializations work."""
  # Specialize a container to have specific leaves, then put it in another container
  spec_child = Container[{"items": [Leaf]}]
  spec_outer = NestedContainer[{"child": spec_child}]

  cfg = spec_outer.Config(child={"items": [{"val": 100}]})
  instance = cfg.make()

  assert isinstance(instance.child.items[0], Leaf)
  assert instance.child.items[0].val == 100
