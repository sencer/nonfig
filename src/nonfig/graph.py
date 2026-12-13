"""Graph-aware initialization and shared object resolution."""

# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from collections import UserDict
from collections.abc import Mapping, Sequence
from typing import Any, cast, overload

from nonfig.models import (
  BoundFunction,
  DefaultSentinel,
  MakeableModel,
  check_target_freshness_fast,
)

__all__ = ["CircularDependencyError", "make_graph"]


class CircularDependencyError(RecursionError):
  """Raised when a config or container cycle is found in a graph."""


def _check_unresolved_defaults(node: MakeableModel[Any], target: type[Any]) -> None:
  unresolved = getattr(type(node), "__nonfig_unresolved_defaults__", None)
  if not unresolved:
    return
  remaining = {
    name: type_params
    for name, type_params in unresolved.items()
    if name not in node.__dict__ or isinstance(node.__dict__[name], DefaultSentinel)
  }
  if not remaining:
    return
  if len(remaining) == 1:
    details = ", ".join(next(iter(remaining.values())))
  else:
    details = ", ".join(
      f"{name} ({', '.join(type_params)})" for name, type_params in remaining.items()
    )
  raise TypeError(
    f"{target.__name__}.Config cannot resolve DEFAULT until generic "
    + f"parameters are bound: {details}"
  )


def _resolve_graph(
  node: Any,
  memo: dict[int, Any],
  resolving: set[int],
  resolving_containers: set[int],
) -> Any:
  """Resolve configs recursively, memoizing each config identity once."""
  if isinstance(node, MakeableModel):
    node_id = id(node)
    if node_id in memo:
      return memo[node_id]
    if node_id in resolving:
      target = getattr(type(node), "__nonfig_target__", type(node))
      raise CircularDependencyError(
        f"Circular config dependency involving {target!r} cannot be resolved "
        + "with ordinary constructors. Break the cycle or construct the objects "
        + "manually after make_graph()."
      )

    resolving.add(node_id)
    try:
      # Like make(), only fields whose type can hold a Config are resolved:
      # Leaf and plain values reach the target untouched.
      nested = getattr(type(node), "_maybe_nested_fields", None)
      resolved_kwargs = {
        name: _resolve_graph(val, memo, resolving, resolving_containers)
        if nested is None or name in nested
        else val
        for name, val in node.__dict__.items()
      }

      target = getattr(type(node), "__nonfig_target__", None)
      if isinstance(target, type):
        _check_unresolved_defaults(node, target)
        # Preserve make()'s stale-target guard while using ordinary call
        # semantics. In particular, __new__, metaclass __call__, and __init__
        # must all see the same configured arguments.
        check_target_freshness_fast(type(node))
        instance = target(**resolved_kwargs)
      elif callable(target):
        instance = BoundFunction(target, **resolved_kwargs)
      else:
        # Keep support for user-defined MakeableModel subclasses.
        instance = node.make()

      memo[node_id] = instance
      return instance
    finally:
      resolving.remove(node_id)

  if isinstance(node, Mapping):
    return _resolve_mapping(node, memo, resolving, resolving_containers)
  if isinstance(node, list | tuple | set | frozenset) or (
    isinstance(node, Sequence) and not isinstance(node, str | bytes | bytearray)
  ):
    return _resolve_container(
      node,
      resolving_containers,
      lambda: _resolve_collection(node, memo, resolving, resolving_containers),
    )
  return node


def _resolve_collection(
  node: Any,
  memo: dict[int, Any],
  resolving: set[int],
  resolving_containers: set[int],
) -> Any:
  """Resolve the items of a collection, rebuilding it only if one changed.

  An unchanged collection is returned as is, so values without Configs keep
  their exact type (``range``, custom sequences) as they do with make().
  """
  items = list(node)
  values = [
    _resolve_graph(item, memo, resolving, resolving_containers) for item in items
  ]
  if all(value is item for value, item in zip(values, items, strict=True)):
    return node
  if isinstance(node, list):
    return values
  if isinstance(node, tuple):
    return type(node)(*values) if hasattr(node, "_fields") else tuple(values)
  if isinstance(node, set):
    return set(values)
  if isinstance(node, frozenset):
    return frozenset(values)
  try:
    return cast("Any", type(node))(values)
  except (TypeError, ValueError):
    return values


def _resolve_container(
  node: Any,
  resolving_containers: set[int],
  build: Any,
) -> Any:
  node_id = id(node)
  if node_id in resolving_containers:
    raise CircularDependencyError(
      f"Circular container dependency involving {type(node).__name__} cannot "
      + "be resolved. Break the container cycle before calling make_graph()."
    )
  resolving_containers.add(node_id)
  try:
    return build()
  finally:
    resolving_containers.remove(node_id)


def _resolve_mapping(
  node: Mapping[Any, Any],
  memo: dict[int, Any],
  resolving: set[int],
  resolving_containers: set[int],
) -> Any:
  def build() -> Any:
    original = list(node.items())
    items = [
      (
        _resolve_graph(key, memo, resolving, resolving_containers),
        _resolve_graph(value, memo, resolving, resolving_containers),
      )
      for key, value in original
    ]
    if all(
      new_key is key and new_value is value
      for (new_key, new_value), (key, value) in zip(items, original, strict=True)
    ):
      return node
    if isinstance(node, dict):
      return dict(items)
    if isinstance(node, UserDict):
      return type(node)(items)
    try:
      return cast("Any", type(node))(items)
    except (TypeError, ValueError):
      return dict(items)

  return _resolve_container(node, resolving_containers, build)


@overload
def make_graph[T](config: MakeableModel[T] | type[MakeableModel[T]]) -> T: ...


@overload
def make_graph[T](config: T) -> T: ...


def make_graph(config: Any) -> Any:
  """Instantiate a config graph, preserving shared config identities.

  Each distinct ``MakeableModel`` is constructed once using normal target call
  semantics. Cyclic config dependencies and cyclic containers are rejected:
  safely wiring an incomplete instance requires an explicit protocol that
  arbitrary configured constructors do not provide.

  Args:
    config: A MakeableModel instance, MakeableModel class, or container
      containing MakeableModel instances.

  Returns:
    The instantiated object or container with shared config references.

  Raises:
    CircularDependencyError: If a config or container cycle is encountered.
  """
  if isinstance(config, type) and issubclass(config, MakeableModel):
    root: Any = config()
  else:
    root = config

  return _resolve_graph(root, {}, set(), set())
