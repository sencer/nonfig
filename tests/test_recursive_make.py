"""Test recursive make behavior and strict Config types."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from nonfig import DEFAULT, Hyper, MakeableModel, configurable
from nonfig.models import recursive_make


@configurable
class LeafItem:
  def __init__(self, value: int = 1):
    self.value = value


@configurable
class Node:
  def __init__(self, leaf: Hyper[LeafItem] = DEFAULT):
    self.leaf = leaf


@configurable
class Tree:
  def __init__(self, node: Hyper[Node] = DEFAULT):
    self.node = node


@configurable
def build_node(node: Hyper[Node] = DEFAULT) -> Node:
  return node


def test_recursive_make_defaults() -> None:
  """Test that make() recursively instantiates defaults."""
  config = Tree.Config()
  tree = config.make()

  assert isinstance(tree, Tree)
  assert isinstance(tree.node, Node)
  assert isinstance(tree.node.leaf, LeafItem)
  assert tree.node.leaf.value == 1


def test_recursive_make_visited_seeds_active_path() -> None:
  config = LeafItem.Config()

  with pytest.raises(RecursionError, match="Circular reference"):
    recursive_make(config, {id(config)})

  @configurable
  class Holder:
    def __init__(self, items: Hyper[list[LeafItem]]):
      self.items = items

  holder = Holder.Config(items=[LeafItem.Config()])

  with pytest.raises(RecursionError, match="Circular reference"):
    recursive_make(holder, {id(holder.items)})


def test_generated_class_make_uses_declared_private_cache() -> None:
  # The generated make_nested does not write _nc_meta (that field is only
  # used by the fallback MakeableModel.make() path).  After make(), it should
  # still be None, and the functional result must be correct.
  config = Tree.Config()
  private = config.__pydantic_private__

  assert private is not None
  assert private.get("_nc_meta") is None

  tree = config.make()

  assert isinstance(tree.node, Node)
  # _nc_meta is NOT written by the generated make path — stays None.
  assert private.get("_nc_meta") is None
  assert "_make_fields" not in private
  assert "_has_nested" not in private


def test_generated_function_make_uses_declared_private_cache() -> None:
  # Same as the class variant: the generated make_nested does not write
  # _nc_meta, so it remains None even after a successful make() call.
  config = build_node.Config()
  private = config.__pydantic_private__

  assert private is not None
  assert private.get("_nc_meta") is None

  bound = config.make()

  assert isinstance(bound.node, Node)
  # _nc_meta is NOT written by the generated make path — stays None.
  assert private.get("_nc_meta") is None
  assert "_make_fields" not in private
  assert "_has_nested" not in private


def test_recursive_make_overrides() -> None:
  """Test that make() recursively instantiates with overrides."""
  config = Tree.Config(node=Node.Config(leaf=LeafItem.Config(value=10)))
  tree = config.make()

  assert isinstance(tree, Tree)
  assert isinstance(tree.node, Node)
  assert isinstance(tree.node.leaf, LeafItem)
  assert tree.node.leaf.value == 10


@configurable
class Item:
  def __init__(self, value: int = 1):
    self.value = value


class MySeq(Sequence):
  def __init__(self, items):
    self.items = items

  def __getitem__(self, index):
    return self.items[index]

  def __len__(self):
    return len(self.items)


class MyMap(Mapping):
  def __init__(self, data):
    self._data = data

  def __getitem__(self, key):
    return self._data[key]

  def __iter__(self):
    return iter(self._data)

  def __len__(self):
    return len(self._data)


def test_recursive_make_generic_sequence() -> None:
  """Test recursive_make with generic Sequence types."""
  config = Item.Config(value=10)

  # Test deque (stdlib) - conceptually a Sequence but check registration
  # Note: deque registers as Sequence but we want to confirm it works
  dq = deque([config])
  made_dq = recursive_make(dq)
  assert isinstance(made_dq, deque)
  assert isinstance(made_dq[0], Item)
  assert made_dq[0].value == 10

  # Test custom Sequence
  seq = MySeq([config])
  made_seq = recursive_make(seq)
  assert isinstance(made_seq, MySeq)
  assert isinstance(made_seq[0], Item)
  assert made_seq[0].value == 10


def test_recursive_make_generic_mapping() -> None:
  """Test recursive_make with generic Mapping types."""
  config = Item.Config(value=20)

  # Test OrderedDict
  od = OrderedDict([("a", config)])
  made_od = recursive_make(od)
  # Our fallback logic currently returns dict for generic Mapping
  # Note: OrderedDict IS a dict subclass, so it hits 'v_type is dict' check? No, 'v_type is dict' is exact check.
  # Ah, v_type is type(value). type(OrderedDict()) is OrderedDict.
  # So it falls through to MappingABC check.
  assert isinstance(made_od, dict)
  assert isinstance(made_od["a"], Item)
  assert made_od["a"].value == 20

  # Test custom Mapping
  m = MyMap({"b": config})
  made_m = recursive_make(m)
  assert isinstance(made_m, dict)
  assert isinstance(made_m["b"], Item)
  assert made_m["b"].value == 20


def test_recursive_make_excludes_strings() -> None:
  """Ensure strings/bytes are not treated as Sequences."""
  s = "hello"
  assert recursive_make(s) is s

  b = b"bytes"
  assert recursive_make(b) is b


def test_manual_makeable_model_subclass() -> None:
  """Test that manually subclassing MakeableModel works without @configurable.

  This exercises the fallback path in calculate_make_fields when
  _maybe_nested_fields is not set by the decorator.
  """
  from typing import Any

  from pydantic import Field

  class ManualConfig(MakeableModel[dict[str, Any]]):
    """A manual MakeableModel subclass without @configurable decorator."""

    name: str = Field(default="test")
    value: int = Field(default=42)

    def _make_impl(self) -> dict[str, Any]:
      return {"name": self.name, "value": self.value}

  # Verify _maybe_nested_fields is NOT set (this is the fallback case)
  assert "_maybe_nested_fields" not in ManualConfig.__dict__

  config = ManualConfig(name="manual", value=100)
  result = config.make()

  assert result == {"name": "manual", "value": 100}
