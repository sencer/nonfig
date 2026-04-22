"""Base model classes for nonfig."""

# pyright: reportUnknownVariableType=false

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from types import UnionType
from typing import TYPE_CHECKING, Any, cast, get_args, get_origin, override

from pydantic import BaseModel, ConfigDict, PrivateAttr, ValidationError

__all__ = [
  "BoundFunction",
  "ConfigValidationError",
  "DefaultSentinel",
  "HyperMarker",
  "MakeableModel",
  "is_makeable_model",
]


class ConfigValidationError(Exception):
  """Validation error with readable path for config errors.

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
  hashing, and equality comparison.  Call :meth:`make` to produce the
  configured target (a class instance or a bound function).
  """

  model_config = ConfigDict(
    arbitrary_types_allowed=True,
    validate_assignment=False,
    extra="forbid",
    frozen=True,
  )

  # Internal metadata for optimized make(): (make_fields, has_nested)
  # Pre-consolidated to reduce Pydantic's PrivateAttr initialization overhead
  _nc_meta: tuple[list[tuple[str, bool]], bool] | None = PrivateAttr(default=None)

  def make(self) -> R:
    """Create an instance of the target from this config.

    Note: This is the generic fallback implementation. Config classes
    created via @configurable will have a specialized, high-performance
    make() method injected that bypasses this one.
    """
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

  @override
  def __str__(self) -> str:
    return self.__repr__()

  def _make_impl(self) -> R:
    """Override this method to implement instance creation."""
    raise NotImplementedError("Subclasses must implement _make_impl()")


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
    # If it's a dynamic 'Specialized' class, we want to instantiate it
    if getattr(value, "__nonfig_specialized__", False) and hasattr(value, "Config"):
      return True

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

  # Handle configurable functions (not classes) as literals
  if callable(item) and hasattr(item, "Config"):
    # If it's a class, only handle if it's a dynamic 'Specialized' class
    if isinstance(item, type):
      return getattr(item, "__nonfig_specialized__", False)
    return True

  return isinstance(item, list | dict | tuple | set | frozenset)


def recursive_make(value: Any, visited: set[int] | None = None) -> Any:
  """
  Recursively make nested config objects.

  Traverses the value tree and calls ``make()`` on any
  :class:`MakeableModel` instances found.  Handles ``list``, ``tuple``,
  ``dict``, ``set``, ``frozenset``, and abstract ``Sequence``/``Mapping``
  containers.

  Args:
    value: The value to recursively process.
    visited: Set of object IDs already visited (for cycle detection).

  Raises:
    RecursionError: If a circular reference is detected.
  """
  # Fast path for common types
  if value is None or isinstance(value, int | float | str | bool):
    return value

  # Initialize visited set on first call
  if visited is None:
    visited = set()

  # Handle literal configurable items (functions or objects with .Config)
  # We avoid regular classes here because some tests use classes themselves as hyperparameters.
  if not isinstance(value, MakeableModel) and hasattr(value, "Config"):
    # We used to handle 'Specialized' dynamic classes here, but that created
    # an inconsistency where regular classes stayed as types but specialized ones
    # became instances. We now let them stay as types.
    return value

  # Make MakeableModel instances with cycle detection
  # We track "in_progress" objects in the current recursion path only.
  # Once make() returns, we remove from tracking (allowing shared refs in different branches)
  if isinstance(value, MakeableModel):
    obj_id = id(cast("Any", value))
    if obj_id in visited:
      type_name: str = cast("Any", value).__class__.__name__
      raise RecursionError(f"Circular reference detected in config: {type_name}")
    visited.add(obj_id)
    try:
      res_make: Any = cast("MakeableModel[Any]", value).make()
      return res_make
    finally:
      # Remove from in-progress tracking to allow shared references
      visited.discard(obj_id)

  # Import aliases for runtime checks to avoid "isinstance arg 2 must be a type"
  from collections.abc import Mapping as MappingABC, Sequence as SequenceABC

  # Recursively handle sequences (list, tuple, set, etc.)
  # Use unique names to avoid basedpyright redeclaration errors
  v_type = type(value)

  # Concrete types first for performance
  if v_type is list:
    # Optimization: skip copy if no elements need transformation
    if not any(_needs_transform(item) for item in cast("list[Any]", value)):
      return value  # Return original, no copy needed
    return [recursive_make(item, visited) for item in cast("list[Any]", value)]

  if v_type is dict:
    # Optimization: skip copy if no values need transformation
    if not any(_needs_transform(v) for v in cast("dict[Any, Any]", value).values()):
      return value  # Return original, no copy needed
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

  # Fallback for generic Sequence (excluding str/bytes)
  # Done after concrete checks for performance (isinstance on ABC is slow)
  if isinstance(value, SequenceABC) and not isinstance(value, (str, bytes)):
    seq_val = cast("Sequence[Any]", value)
    if not any(_needs_transform(item) for item in seq_val):
      return cast("Any", value)
    result: Any = [recursive_make(item, visited) for item in seq_val]
    return result

  # Fallback for generic Mapping
  if isinstance(value, MappingABC):
    map_val = cast("Mapping[Any, Any]", value)
    if not any(_needs_transform(v) for v in map_val.values()):
      return cast("Any", value)
    map_result: Any = {k: recursive_make(v, visited) for k, v in map_val.items()}
    return map_result

  return value


class BoundFunction[**P, R](partial):  # pyright: ignore[reportMissingTypeArgument]
  """
  A callable wrapper that exposes hyperparameters as read-only attributes.

  Inherits from :class:`functools.partial` for maximum performance.
  After ``config.make()`` on a function Config, the returned
  ``BoundFunction`` instance carries the configured hyperparameters as
  attributes (e.g. ``fn.lr``, ``fn.epochs``) and is immutable.
  """

  __slots__ = ()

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

  if TYPE_CHECKING:

    @override
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
      """Call the function with bound hyperparameters."""
      ...

  def __getattr__(self, name: str) -> Any:
    """Access bound hyperparameters as attributes."""
    if name.startswith("_"):
      raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")
    try:
      return self.keywords[name]
    except (KeyError, TypeError):  # TypeError if keywords is None
      raise AttributeError(
        f"'{type(self).__name__}' has no attribute '{name}'"
      ) from None

  @override
  def __setattr__(self, name: str, value: Any) -> None:
    """Prevent modification of bound hyperparameters."""
    raise AttributeError(f"'{type(self).__name__}' is immutable")

  @override
  def __repr__(self) -> str:
    # keywords can be None
    kw = self.keywords or {}
    params = ", ".join(f"{k}={v!r}" for k, v in kw.items())
    return f"{self.__name__}({params})"


def is_makeable_model(type_ann: Any) -> bool:
  """Check if a type annotation represents a MakeableModel."""
  if type_ann is None:
    return False

  # Direct class check
  if isinstance(type_ann, type) and issubclass(type_ann, MakeableModel):
    return True

  # Check Union types (T | T.Config)
  origin = get_origin(type_ann)
  if origin is UnionType:
    args = get_args(type_ann)
    return any(is_makeable_model(arg) for arg in args)

  # Check if type_ann is a generated Config class
  t_ann = cast("Any", type_ann)
  if hasattr(t_ann, "__name__") and t_ann.__name__.endswith("Config"):
    # This is a heuristic, but often reliable in nonfig.
    # Check if it has 'make' method (or is subclass of MakeableModel)
    return hasattr(t_ann, "make")

  # Polymorphic Config check: check if it has a 'Config' attribute
  # that is a MakeableModel, or if it is a subclass of one.
  # This enables Container(comp: BaseSomething) to accept SubComponentConfig
  # because SubComponentConfig is a Config model.
  config_cls = getattr(t_ann, "Config", None)
  return isinstance(config_cls, type) and issubclass(config_cls, MakeableModel)
