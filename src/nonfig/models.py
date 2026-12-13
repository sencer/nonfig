"""Base model classes for nonfig."""

# pyright: reportUnknownVariableType=false

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
import dataclasses
from functools import partial
import inspect
import sys
from types import MappingProxyType, UnionType
from typing import (
  TYPE_CHECKING,
  Any,
  ClassVar,
  SupportsIndex,
  cast,
  get_args,
  get_origin,
  override,
)

from pydantic import (
  BaseModel,
  ConfigDict,
  PrivateAttr,
  ValidationError,
  model_validator,
)

__all__ = [
  "BoundFunction",
  "ConfigValidationError",
  "DefaultSentinel",
  "HyperMarker",
  "MakeableModel",
  "check_target_freshness",
  "check_target_freshness_fast",
  "is_makeable_model",
]

_active_make_path: ContextVar[tuple[int, ...]] = ContextVar(
  "_active_make_path", default=()
)


def check_target_freshness(config_cls: type[Any]) -> None:
  """Check if config_cls's target has stale dataclass fields or a changed __init__.

  Full check: validates both __init__ identity and (for dataclasses) that every
  annotation on the MRO is present in the dataclass field table. This is the
  authoritative check and is called at Config *construction* time via the
  Pydantic ``model_validator`` so that stale configs are caught eagerly.

  For the *make()* hot-path, use :func:`check_target_freshness_fast` which
  performs only the O(1) ``__init__`` identity comparison.
  """
  target = getattr(config_cls, "__nonfig_target__", None)
  if target is None or not isinstance(target, type):
    return

  stored_init = getattr(config_cls, "__nonfig_target_init__", None)
  if stored_init is not None:
    current_init = getattr(target, "__init__", None)
    if current_init is not stored_init:
      raise TypeError(
        f"Stale target __init__ detected for '{target.__name__}': target __init__ has changed since Config generation. "
        + "If using decorators, ensure @configurable is placed above @dataclass:\n"
        + "@configurable\n"
        + "@dataclass\n"
        + "class Child(Base): ..."
      )

  if dataclasses.is_dataclass(target):
    missing_dc_fields = _stale_dataclass_fields(target)
    if missing_dc_fields:
      missing_str = ", ".join(missing_dc_fields)
      raise TypeError(
        f"Stale dataclass inheritance detected in class '{target.__name__}': field(s) '{missing_str}' "
        + f"are defined on '{target.__name__}' or its bases but missing from dataclass fields. "
        + "If using decorators, ensure @configurable is placed above @dataclass:\n"
        + "@configurable\n"
        + "@dataclass\n"
        + "class Child(Base): ..."
      )


def _stale_dataclass_fields(cls: type[Any]) -> list[str]:
  """Names annotated as real fields but absent from a dataclass table."""
  fields = cls.__dataclass_fields__
  missing: set[str] = set()
  for owner in cls.mro():
    if owner is object or not dataclasses.is_dataclass(owner):
      continue
    for name, annotation in inspect.get_annotations(owner, eval_str=False).items():
      field = fields.get(name)
      # ClassVar is intentionally absent from fields(); InitVar is retained.
      if field is not None and (
        owner is not cls or "__dataclass_fields__" in cls.__dict__
      ):
        continue
      is_classvar = _is_classvar(annotation, owner)
      if is_classvar:
        resolved = owner.__dict__.get("__nonfig_resolved_classvars__", frozenset())
        setattr(owner, "__nonfig_resolved_classvars__", resolved | {name})  # noqa: B010
      if (
        not (
          is_classvar or name in owner.__dict__.get("__nonfig_resolved_classvars__", ())
        )
        and name not in {"Config", "Type"}
        and not name.startswith("_")
      ):
        missing.add(name)
  return sorted(missing)


def _is_classvar(annotation: Any, owner: type[Any] | None = None) -> bool:
  """Return whether an evaluated or postponed annotation is ``ClassVar``."""
  if isinstance(annotation, str):
    raw = annotation.strip("'\"").removeprefix("typing.")
    if raw == "ClassVar" or raw.startswith("ClassVar["):
      return True
    if owner is not None:
      module = sys.modules.get(owner.__module__)
      localns = dict(vars(owner))
      frame = inspect.currentframe()
      while frame is not None and frame.f_globals.get("__name__", "").startswith(
        "nonfig."
      ):
        frame = frame.f_back
      if frame is not None:
        localns = {**frame.f_locals, **localns}
      try:
        annotation = eval(  # noqa: S307 - resolves the class's own annotations.
          annotation,
          vars(module) if module is not None else {},
          localns,
        )
      except (NameError, SyntaxError, TypeError):
        return False
  return get_origin(annotation) is ClassVar


def check_target_freshness_fast(config_cls: type[Any]) -> None:
  """Fast O(1) freshness check: only validates ``__init__`` identity.

  Used by generated ``make()`` methods on every call.  The full
  :func:`check_target_freshness` (which also walks the MRO annotation set) is
  called at Config *construction* time via the Pydantic ``model_validator``.

  Rationale: for a ``@dataclass`` target, if ``__init__`` is the same object
  as the one captured at decoration time, the dataclass fields cannot have
  changed — ``@dataclass`` always replaces ``__init__`` whenever the field
  list changes.  The rare case of manually adding raw annotations to a class
  after decoration (without re-running ``@dataclass``) is caught at the next
  Config *construction* by the full check.
  """
  stored_init = getattr(config_cls, "__nonfig_target_init__", None)
  if stored_init is None:
    return
  target = getattr(config_cls, "__nonfig_target__", None)
  if target is None or not isinstance(target, type):
    return
  # Use getattr to follow MRO (same as the full check), so inherited __init__
  # is compared correctly against what was captured at decoration time.
  current_init = getattr(target, "__init__", None)
  if current_init is not stored_init:
    raise TypeError(
      f"Stale target __init__ detected for '{target.__name__}': target __init__ has changed since Config generation. "
      + "If using decorators, ensure @configurable is placed above @dataclass:\n"
      + "@configurable\n"
      + "@dataclass\n"
      + "class Child(Base): ..."
    )


class ConfigValidationError(Exception):
  """Validation error with readable path for config errors.

  Not raised by nonfig itself: generated Configs raise
  ``pydantic.ValidationError``. Kept for code that wraps errors explicitly.

  Wraps Pydantic's ValidationError and formats location tuples into
  human-readable dot-notation strings.

  Example:
    Instead of: "Input should be less than 1.0"
    Shows: "Validation failed for PipelineConfig:\n  optimizer.lr: Input should be less than 1.0"
  """

  def __init__(self, original: ValidationError, config_name: str) -> None:
    self.original = original
    self.config_name = config_name
    super().__init__(self._format_message())

  def _format_message(self) -> str:
    lines = [f"Validation failed for {self.config_name}:"]
    for err in self.original.errors():
      loc = ".".join(str(x) for x in err["loc"])
      msg = err["msg"]
      lines.append(f"  {loc}: {msg}")
    return "\n".join(lines)


class HyperMarker:
  """Sentinel class to mark parameters as hyperparameters."""

  __slots__ = ()


class DefaultSentinel:
  """Sentinel to indicate a field should use its type's default Config.

  When used as a default value (via ``DEFAULT``), nonfig auto-instantiates
  the parameter's Config class with *its* defaults at decoration time.
  For container types (``list``, ``dict``, ``set``, etc.), an empty
  container is used instead.
  """

  __slots__ = ()

  @override
  def __repr__(self) -> str:
    return "DEFAULT"


class LeafMarker:
  """Sentinel to mark a type as a leaf (not configurable) for stub generation."""

  __slots__ = ()

  @override
  def __repr__(self) -> str:
    return "Leaf"


class MakeableModel[R](BaseModel):
  """Base class for all generated Config models.

  Config instances are **frozen** (immutable) Pydantic models that support
  full serialization (``model_dump``, ``model_dump_json``), validation,
  hashing, and equality comparison. Frozen Configs prevent field reassignment
  but nested Python containers retain ordinary mutability; configs are
  hashable iff all field values are hashable. Call :meth:`make` to produce the
  configured target (a class instance or a bound function).
  """

  model_config = ConfigDict(
    arbitrary_types_allowed=True,
    validate_assignment=False,
    revalidate_instances="never",
    extra="forbid",
    frozen=True,
  )

  # Internal metadata for optimized make(): (make_fields, has_nested)
  # Pre-consolidated to reduce Pydantic's PrivateAttr initialization overhead
  _nc_meta: tuple[list[tuple[str, bool]], bool] | None = PrivateAttr(default=None)

  @model_validator(mode="before")
  @classmethod
  def _validate_target_freshness(cls, data: Any) -> Any:
    check_target_freshness(cls)
    return data

  def make(self) -> R:
    """Create an instance of the target from this config.

    Note: This is the generic fallback implementation. Config classes
    created via @configurable will have a specialized, high-performance
    make() method injected that bypasses this one.
    """
    check_target_freshness(type(self))
    path = _active_make_path.get()
    obj_id = id(self)
    if obj_id in path:
      type_name: str = self.__class__.__name__
      raise RecursionError(f"Circular reference detected in config: {type_name}")
    token = _active_make_path.set((*path, obj_id))
    try:
      # Optimized access to private metadata to bypass Pydantic overhead
      private = cast("dict[str, Any]", self.__pydantic_private__)
      assert private is not None

      # Initialize metadata if not already done (once per instance)
      if private["_nc_meta"] is None:
        config_cls = type(self)
        # If class is guaranteed to have no nested fields, we can bypass calculation
        if config_cls.__dict__.get("_is_always_leaf"):
          # Set a sentinel to avoid repeating this check
          private["_nc_meta"] = ([("_", False)], False)
          return self._make_impl()

        private["_nc_meta"] = calculate_make_fields(self)

      return self._make_impl()
    finally:
      _active_make_path.reset(token)

  @override
  def __str__(self) -> str:
    return self.__repr__()

  @override
  def __reduce_ex__(self, protocol: SupportsIndex) -> str | tuple[Any, ...]:
    # Configs of presets (``Target[{...}]``) have no importable class; their
    # class carries a reducer that pickles them as "re-specialize, restore".
    reducer = type(self).__dict__.get("__nonfig_reduce__")
    if reducer is not None:
      return cast("tuple[Any, ...]", reducer(self))
    return super().__reduce_ex__(protocol)

  def _make_impl(self) -> R:
    """Override this method to implement instance creation."""
    raise NotImplementedError("Subclasses must implement _make_impl()")


def is_leaf_metadata(item: Any) -> bool:
  """Whether a field metadata item is the ``Leaf`` marker."""
  return (
    item is LeafMarker
    or isinstance(item, LeafMarker)
    or (isinstance(item, type) and issubclass(item, LeafMarker))
  )


def calculate_class_make_fields(
  config_cls: type[MakeableModel[Any]],
) -> set[str]:
  """Identify fields that COULD be nested based on type hints.

  This is called once per Config class at decoration time.
  """
  maybe_nested: set[str] = set()
  for name, field in config_cls.model_fields.items():
    if name.startswith("_"):
      continue

    # Leaf values are used as given, even if they happen to be Configs.
    if any(is_leaf_metadata(item) for item in field.metadata):
      continue

    # Check if the type hint suggests it could be a Config object
    if could_be_nested_type(field.annotation):
      maybe_nested.add(name)

  return maybe_nested


def calculate_make_fields(
  model: MakeableModel[Any],
) -> tuple[list[tuple[str, bool]], bool]:
  """Calculate which fields need recursive make() based on actual values.

  Uses class-level 'maybe_nested' hint to avoid checking every field.
  """
  fields: list[tuple[str, bool]] = []
  has_nested = False
  data = model.__dict__
  config_cls = type(model)

  # Get hint from class if available, otherwise check all fields
  # Accessing via __dict__ to avoid descriptor overhead if any
  maybe_nested = config_cls.__dict__.get("_maybe_nested_fields")

  if maybe_nested is not None:
    # Optimized path: only check fields that COULD be nested
    for name in config_cls.model_fields:
      if name.startswith("_"):
        continue

      if name in maybe_nested:
        is_nested = is_nested_type(data.get(name))
        if is_nested:
          has_nested = True
        fields.append((name, is_nested))
      else:
        fields.append((name, False))
  else:
    # Fallback: check all fields
    for name in config_cls.model_fields:
      if name.startswith("_"):
        continue
      is_nested = is_nested_type(data.get(name))
      if is_nested:
        has_nested = True
      fields.append((name, is_nested))

  return fields, has_nested


def could_be_nested_type(annotation: Any) -> bool:
  """Check if a type annotation could potentially contain a Config object."""
  if annotation is None:
    return True  # Any

  origin = get_origin(annotation)
  if origin is not None:
    # Check args for Unions/Sequences/etc.
    return any(could_be_nested_type(arg) for arg in get_args(annotation))

  # Simple types
  return annotation not in (int, float, str, bool, type(None))


def is_nested_type(value: Any) -> bool:
  """Check if a value might contain nested Config objects."""
  # Handle instances
  if isinstance(value, MakeableModel | DefaultSentinel):
    return True

  # Handle classes (for default values that might be the class itself)
  if isinstance(value, type):
    if getattr(value, "__nonfig_specialized__", False):
      return False

    try:
      # Use cast to Any to avoid "type[Unknown]" issues in basedpyright
      v_type = cast("Any", value)
      if issubclass(v_type, MakeableModel):
        return True
      # Check if it has a Config attribute that is a MakeableModel
      config_cls = getattr(v_type, "Config", None)
      if isinstance(config_cls, type) and issubclass(config_cls, MakeableModel):
        return True
    except TypeError:
      pass

  # Handle sequences/mappings
  if isinstance(value, list | tuple | set | frozenset):
    return any(is_nested_type(item) for item in cast("Sequence[Any]", value))

  if isinstance(value, dict):
    return any(is_nested_type(v) for v in cast("dict[Any, Any]", value).values())

  # Check if it's a configurable function (has .Config)
  return bool(callable(value) and hasattr(cast("Any", value), "Config"))


def _needs_transform(item: Any) -> bool:
  """Check if an item needs transformation during recursive_make.

  Only returns True for items that ARE models or ARE containers that
  might contain models (i.e. we must recurse).
  """
  if isinstance(item, MakeableModel | DefaultSentinel | BoundFunction):
    return True

  # Handle configurable functions (not classes) as literals.
  # Classes, including dynamic specialized classes, stay as type values.
  if callable(item) and hasattr(item, "Config"):
    return not isinstance(item, type)

  return (
    isinstance(item, Mapping)
    or (isinstance(item, Sequence) and not isinstance(item, str | bytes))
    or isinstance(item, set | frozenset)
  )


def recursive_make(value: Any, visited: set[int] | None = None) -> Any:
  """Recursively make nested config objects.

  Traverses the value tree and calls ``make()`` on any
  :class:`MakeableModel` instances found. Handles ``list``, ``tuple``,
  ``dict``, ``set``, ``frozenset``, and abstract ``Sequence``/``Mapping``
  containers.

  Args:
    value: The value to recursively process.
    visited: Optional object IDs considered active at entry.

  Raises:
    RecursionError: If a circular reference is detected.
  """
  if visited:
    path = _active_make_path.get()
    new_ids = tuple(obj_id for obj_id in visited if obj_id not in path)
    if new_ids:
      token = _active_make_path.set((*path, *new_ids))
      try:
        return recursive_make(value)
      finally:
        _active_make_path.reset(token)

  # Fast path for common types
  if value is None or isinstance(value, int | float | str | bool):
    return value

  # Make MakeableModel instances with ContextVar active-path cycle detection
  if isinstance(value, MakeableModel):
    model_value = cast("MakeableModel[Any]", value)
    if visited is not None and id(model_value) in visited:
      type_name = type(model_value).__name__
      raise RecursionError(f"Circular reference detected in config: {type_name}")
    return model_value.make()

  # Handle literal configurable items (functions or objects with .Config) — return as-is
  if hasattr(value, "Config"):
    return value

  from collections.abc import Mapping as MappingABC, Sequence as SequenceABC

  v_type = type(value)

  val_id = id(value)
  path = _active_make_path.get()
  if val_id in path or (visited is not None and val_id in visited):
    v_type_name = v_type.__name__
    raise RecursionError(f"Circular reference detected in config: {v_type_name}")

  token = _active_make_path.set((*path, val_id))
  try:
    if v_type is list:
      if not any(_needs_transform(item) for item in cast("list[Any]", value)):
        return value
      return [recursive_make(item, visited) for item in cast("list[Any]", value)]

    if v_type is dict:
      if not any(_needs_transform(v) for v in cast("dict[Any, Any]", value).values()):
        return value
      return {
        k: recursive_make(v, visited) for k, v in cast("dict[Any, Any]", value).items()
      }

    if v_type is tuple:
      if not any(_needs_transform(item) for item in cast("tuple[Any, ...]", value)):
        return value
      return tuple(
        recursive_make(item, visited) for item in cast("tuple[Any, ...]", value)
      )

    if v_type is set:
      if not any(_needs_transform(item) for item in cast("set[Any]", value)):
        return value
      return {recursive_make(item, visited) for item in cast("set[Any]", value)}

    if v_type is frozenset:
      if not any(_needs_transform(item) for item in cast("frozenset[Any]", value)):
        return value
      return frozenset(
        recursive_make(item, visited) for item in cast("frozenset[Any]", value)
      )

    if isinstance(value, SequenceABC) and not isinstance(value, (str, bytes)):
      seq_val = cast("Sequence[Any]", value)
      if not any(_needs_transform(item) for item in seq_val):
        return cast("Any", value)
      items = [recursive_make(item, visited) for item in seq_val]
      try:
        constructor = cast("Callable[[Any], Any]", type(cast("Any", value)))
        return constructor(items)
      except (TypeError, ValueError):
        return items

    if isinstance(value, MappingABC):
      map_val = cast("Mapping[Any, Any]", value)
      if not any(_needs_transform(v) for v in map_val.values()):
        return cast("Any", value)
      map_result: Any = {k: recursive_make(v, visited) for k, v in map_val.items()}
      return map_result

    return value
  finally:
    _active_make_path.reset(token)


class BoundFunction[**P, R](partial):  # pyright: ignore[reportMissingTypeArgument]
  """A callable wrapper that exposes hyperparameters as read-only attributes.

  Inherits from :class:`functools.partial` for maximum performance.
  After ``config.make()`` on a function Config, the returned
  ``BoundFunction`` instance carries the configured hyperparameters as
  attributes (e.g. ``fn.lr``, ``fn.epochs``) and is immutable.
  """

  __slots__ = ()

  @property
  @override
  def __dict__(self) -> Mapping[str, Any]:  # pyright: ignore[reportIncompatibleVariableOverride]
    return MappingProxyType({})

  @property
  def __name__(self) -> str:
    return self.func.__name__

  @property
  @override
  def __doc__(self) -> str | None:  # pyright: ignore[reportIncompatibleVariableOverride]
    return self.func.__doc__

  @property
  def __wrapped__(self) -> Callable[P, R]:
    return cast("Callable[P, R]", self.func)

  @property
  @override
  def keywords(self) -> Mapping[str, Any]:  # pyright: ignore[reportIncompatibleMethodOverride]
    kw = super().keywords
    return MappingProxyType(kw if kw is not None else {})  # pyright: ignore[reportUnnecessaryComparison]

  def __copy__(self) -> BoundFunction[P, R]:
    kw = super().keywords or {}
    return BoundFunction(self.func, *self.args, **kw)

  def __deepcopy__(self, memo: dict[int, Any]) -> BoundFunction[P, R]:
    import copy

    result = BoundFunction(self.func)
    memo[id(self)] = result
    kw = super().keywords or {}
    partial.__setstate__(  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
      result,
      (
        copy.deepcopy(self.func, memo),
        copy.deepcopy(self.args, memo),
        copy.deepcopy(kw, memo),
        None,
      ),
    )
    return cast(
      "BoundFunction[P, R]",
      result,
    )

  @override
  def __reduce__(self) -> tuple[Any, ...]:
    kw = super().keywords or {}
    return (_reconstruct_bound_function, (self.func, self.args, dict(kw)))

  def __setstate__(self, state: Any) -> None:
    _ = state
    raise AttributeError(f"'{type(self).__name__}' is immutable")

  if TYPE_CHECKING:

    @override
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
      """Call the function with bound hyperparameters."""
      ...

  def __getattr__(self, name: str) -> Any:
    """Access bound hyperparameters as attributes."""
    if name.startswith("_"):
      raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")
    kw = self.keywords
    if name in kw:
      return kw[name]
    raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

  @override
  def __setattr__(self, name: str, value: Any) -> None:
    """Prevent modification of bound hyperparameters."""
    _ = name, value
    raise AttributeError(f"'{type(self).__name__}' is immutable")

  @override
  def __repr__(self) -> str:
    kw = super().keywords or {}
    params = ", ".join(f"{k}={v!r}" for k, v in kw.items())
    return f"{self.__name__}({params})"


def _reconstruct_bound_function(
  func: Any, args: tuple[Any, ...], keywords: dict[str, Any]
) -> BoundFunction[Any, Any]:
  return BoundFunction(func, *args, **keywords)


def is_makeable_model(type_ann: Any) -> bool:
  """Check if a type annotation represents a MakeableModel."""
  if type_ann is None:
    return False

  # Direct class check
  if isinstance(type_ann, type) and (
    issubclass(type_ann, MakeableModel)
    or hasattr(cast("Any", type_ann), "__nonfig_target__")
  ):
    return True

  # Check Union types (T | T.Config)
  origin = get_origin(type_ann)
  if origin is UnionType:
    args = get_args(type_ann)
    return any(is_makeable_model(arg) for arg in args)

  # Check if type_ann is a generated Config class (has nonfig target marker)
  t_ann = cast("Any", type_ann)
  if hasattr(t_ann, "__nonfig_target__"):
    return True

  # Polymorphic Config check: check if it has a 'Config' attribute
  config_cls = getattr(t_ann, "Config", None)
  return isinstance(config_cls, type) and issubclass(config_cls, MakeableModel)
