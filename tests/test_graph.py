"""Tests for graph-aware initialization and shared object resolution."""

from __future__ import annotations

from collections import UserDict
from typing import Any

import pytest

from nonfig import CircularDependencyError, Hyper, configurable, make_graph


@configurable
class Database:
  def __init__(self, uri: str) -> None:
    self.uri = uri


@configurable
class App:
  def __init__(self, primary: Database, replica: Database) -> None:
    self.primary = primary
    self.replica = replica


@configurable
class Node:
  def __init__(self, name: str, next_node: Any = None) -> None:
    self.name = name
    self.next_node = next_node


class CountingMeta(type):
  calls = 0

  def __call__(cls, *args: Any, **kwargs: Any) -> Any:
    type(cls).calls += 1
    return super().__call__(*args, **kwargs)


@configurable
class NeedsConstructorArgument(metaclass=CountingMeta):
  def __new__(cls, n: int) -> NeedsConstructorArgument:
    instance = super().__new__(cls)
    instance.allocated_n = n
    return instance

  def __init__(self, n: int) -> None:
    self.n = n


@configurable
class DiamondLeaf:
  def __init__(self, val: int = 42) -> None:
    self.val = val


@configurable
class DiamondLeft:
  def __init__(self, leaf: DiamondLeaf) -> None:
    self.leaf = leaf


@configurable
class DiamondRight:
  def __init__(self, leaf: DiamondLeaf) -> None:
    self.leaf = leaf


@configurable
class DiamondRoot:
  def __init__(self, left: DiamondLeft, right: DiamondRight) -> None:
    self.left = left
    self.right = right


@configurable
def add_step(x: Hyper[int] = 1) -> int:
  return x + 10


@configurable
class Pipeline:
  def __init__(self, step1: Any, step2: Any) -> None:
    self.step1 = step1
    self.step2 = step2


def test_shared_object_identity_tree_vs_graph() -> None:
  shared_db_cfg = Database.Config(uri="postgres://localhost:5432")
  app_cfg = App.Config(primary=shared_db_cfg, replica=shared_db_cfg)

  # Standard .make() is a Tree: separate instances
  tree_app = app_cfg.make()
  assert tree_app.primary is not tree_app.replica
  assert tree_app.primary.uri == tree_app.replica.uri == "postgres://localhost:5432"

  # make_graph() is a Graph: shared runtime instance
  graph_app = make_graph(app_cfg)
  assert graph_app.primary is graph_app.replica
  assert graph_app.primary.uri == "postgres://localhost:5432"


def test_diamond_dag_sharing() -> None:
  leaf_cfg = DiamondLeaf.Config(val=99)
  left_cfg = DiamondLeft.Config(leaf=leaf_cfg)
  right_cfg = DiamondRight.Config(leaf=leaf_cfg)
  root_cfg = DiamondRoot.Config(left=left_cfg, right=right_cfg)

  # Standard tree make
  tree_root = root_cfg.make()
  assert tree_root.left.leaf is not tree_root.right.leaf
  assert tree_root.left.leaf.val == tree_root.right.leaf.val == 99

  # Graph make
  graph_root = make_graph(root_cfg)
  assert graph_root.left.leaf is graph_root.right.leaf
  assert graph_root.left.leaf.val == 99


def test_cyclic_config_reference_is_rejected_clearly() -> None:
  node_a_cfg = Node.Config(name="A")
  node_b_cfg = Node.Config(name="B", next_node=node_a_cfg)
  object.__setattr__(node_a_cfg, "next_node", node_b_cfg)

  # Standard make detects cycle and raises RecursionError
  with pytest.raises(RecursionError, match="Circular reference detected"):
    node_a_cfg.make()

  with pytest.raises(CircularDependencyError, match="ordinary constructors"):
    make_graph(node_a_cfg)


def test_self_referential_container_is_rejected_clearly() -> None:
  recursive: list[Any] = []
  recursive.append(recursive)

  with pytest.raises(CircularDependencyError, match="Break the container cycle"):
    make_graph(recursive)


def test_shared_function_config() -> None:
  fn_cfg = add_step.Config(x=5)
  pipe_cfg = Pipeline.Config(step1=fn_cfg, step2=fn_cfg)

  pipe = make_graph(pipe_cfg)
  assert pipe.step1 is pipe.step2
  assert pipe.step1() == 15
  assert pipe.step2() == 15


def test_unresolvable_function_cycle_raises_circular_dependency_error() -> None:
  @configurable
  def step_a(b: Hyper[Any] = None) -> Any:
    return b

  @configurable
  def step_b(a: Hyper[Any] = None) -> Any:
    return a

  a_cfg = step_a.Config()
  b_cfg = step_b.Config(a=a_cfg)
  object.__setattr__(a_cfg, "b", b_cfg)

  with pytest.raises(CircularDependencyError, match="ordinary constructors"):
    make_graph(a_cfg)


def test_make_graph_with_containers() -> None:
  db_cfg = Database.Config(uri="sqlite:///:memory:")

  # List
  res_list = make_graph([db_cfg, db_cfg])
  assert len(res_list) == 2
  assert res_list[0] is res_list[1]

  # Dict
  res_dict = make_graph({"a": db_cfg, "b": db_cfg})
  assert res_dict["a"] is res_dict["b"]

  # Tuple
  res_tuple = make_graph((db_cfg, db_cfg))
  assert res_tuple[0] is res_tuple[1]

  # Set
  res_set = make_graph({db_cfg})
  assert len(res_set) == 1


def test_make_graph_resolves_mapping_interface_implementations() -> None:
  db_cfg = Database.Config(uri="sqlite:///:memory:")
  source = UserDict({"db": db_cfg})

  result = make_graph(source)

  assert isinstance(result, UserDict)
  assert isinstance(result["db"], Database)
  assert result["db"].uri == "sqlite:///:memory:"


def test_make_graph_uses_normal_constructor_call_semantics() -> None:
  CountingMeta.calls = 0
  result = make_graph(NeedsConstructorArgument.Config(n=5))

  assert result.n == 5
  assert result.allocated_n == 5
  assert CountingMeta.calls == 1


def test_make_graph_from_class() -> None:
  node = make_graph(DiamondLeaf.Config)
  assert isinstance(node, DiamondLeaf)
  assert node.val == 42


def test_make_graph_non_config_passthrough() -> None:
  assert make_graph(123) == 123
  assert make_graph("abc") == "abc"
  assert make_graph(None) is None


def test_make_graph_rejects_unresolved_generic_default() -> None:
  from nonfig import DEFAULT

  @configurable
  class GenericHolder[T]:
    def __init__(self, value: T = DEFAULT) -> None:
      self.value = value

  cfg = GenericHolder.Config.model_construct(value=DEFAULT)
  with pytest.raises(TypeError, match="cannot resolve DEFAULT until generic"):
    make_graph(cfg)


def test_make_graph_keeps_untouched_values_like_make() -> None:
  @configurable
  class Holder:
    def __init__(
      self,
      steps: Hyper[range] = range(3),  # noqa: B008 - range is immutable
      names: Hyper[tuple[str, ...]] = ("a",),
    ) -> None:
      self.steps, self.names = steps, names

  config = Holder.Config()
  built = make_graph(config)

  assert type(built.steps) is type(config.make().steps) is range
  assert built.names is config.names


def test_make_graph_does_not_build_leaf_fields() -> None:
  from nonfig import Leaf

  @configurable
  class Keeper:
    def __init__(self, raw: Leaf[Any]) -> None:
      self.raw = raw

  inner = Database.Config(uri="db://x")
  config = Keeper.Config(raw=inner)

  assert make_graph(config).raw is config.make().raw is inner
