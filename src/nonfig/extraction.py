"""Parameter extraction from function signatures and class definitions.

Provides utilities for inspecting ``Hyper``-annotated parameters,
unwrapping constraints, handling ``DEFAULT`` sentinels, and
transforming type annotations for nested configuration support.
"""

# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
from contextvars import ContextVar, Token
import dataclasses
import functools
import inspect
import sys
from types import UnionType
from typing import (
  Annotated,
  Any,
  ForwardRef,
  TypeVar,
  Union,
  cast,
  get_args,
  get_origin,
  get_type_hints,
)
import warnings

from annotated_types import (
  BaseMetadata,
  Ge,
  Gt,
  Le,
  Lt,
  MaxLen,
  MinLen,
  MultipleOf,
)
from pydantic import Field
from pydantic.fields import FieldInfo

from nonfig.constraints import PatternConstraint, validate_constraint_conflicts
from nonfig.models import (
  DefaultSentinel,
  HyperMarker,
  LeafMarker,
  MakeableModel,
  _stale_dataclass_fields,  # pyright: ignore[reportPrivateUsage]
)

__all__ = [
  "extract_class_params",
  "extract_function_hyper_params",
  "get_public_fields",
  "is_mapping_origin",
  "is_sequence_origin",
  "is_set_origin",
  "transform_type_for_nesting",
]

# Track config creation stack for circular dependency detection
_config_creation_stack: ContextVar[list[str] | None] = ContextVar(
  "_config_creation_stack", default=None
)


class ConfigCreationContext:
  """Context manager for tracking config creation depth and detecting cycles."""

  __slots__ = ("config_name", "context_var", "param_name", "token")

  def __init__(
    self,
    config_name: str,
    context_var: ContextVar[list[str] | None],
    param_name: str,
  ) -> None:
    self.config_name = config_name
    self.context_var = context_var
    self.param_name = param_name
    self.token: Token[list[str] | None] | None = None

  def __enter__(self) -> None:
    stack = self.context_var.get() or []
    if self.config_name in stack:
      cycle_path = " -> ".join([*stack, self.config_name])
      raise ValueError(
        f"Circular dependency detected: {cycle_path}. Parameter '{self.param_name}' creates a cycle."
      )

    new_stack = [*stack, self.config_name]
    self.token = self.context_var.set(new_stack)

  def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
    if self.token:
      self.context_var.reset(self.token)


def has_hyper_marker(type_ann: Any) -> bool:
  """Check if a type annotation has the HyperMarker."""
  if get_origin(type_ann) is Annotated:
    args = get_args(type_ann)
    return any(isinstance(arg, type) and arg is HyperMarker for arg in args[1:])
  return False


def unwrap_hyper(
  type_ann: Any,
) -> tuple[Any, tuple[Any, ...], bool, dict[str, Any]]:
  """
  Unwrap a Hyper annotation to get the inner type and constraints.

  Returns:
    Tuple of (inner_type, constraints_tuple, is_leaf, overrides)
  """
  overrides: dict[str, Any] = {}

  if get_origin(type_ann) is Annotated:
    args = get_args(type_ann)
    inner_type = args[0]
    metadata = args[1:]

    # Check for LeafMarker and overrides at this level
    is_leaf = False
    for m in metadata:
      if (isinstance(m, type) and issubclass(m, LeafMarker)) or isinstance(
        m, LeafMarker
      ):
        is_leaf = True
      elif isinstance(m, slice):
        # Slice hack: "window": 100 -> overrides['window'] = 100
        # In Python, "a": 100 in Annotated becomes slice("a", 100, None)
        overrides[m.start] = m.stop
      elif isinstance(m, dict):
        # Direct dictionary injection: Overrides[T, {"window": 100}]
        overrides.update(m)

    # Filter out markers from constraints
    constraints = tuple(
      m
      for m in metadata
      if not (isinstance(m, type) and issubclass(m, (HyperMarker, LeafMarker)))
      and not isinstance(m, (HyperMarker, LeafMarker, slice, dict))
    )

    # Recursively unwrap if inner is also Annotated
    if get_origin(inner_type) is Annotated:
      inner_inner, inner_constraints, inner_leaf, inner_overrides = unwrap_hyper(
        inner_type
      )
      return cast(
        "tuple[Any, tuple[Any, ...], bool, dict[str, Any]]",
        (
          inner_inner,
          constraints + inner_constraints,
          is_leaf or inner_leaf,
          {**inner_overrides, **overrides},
        ),
      )

    return cast(
      "tuple[Any, tuple[Any, ...], bool, dict[str, Any]]",
      (inner_type, constraints, is_leaf, overrides),
    )
  return type_ann, (), False, {}


def extract_constraints(
  metadata: tuple[Any, ...],
) -> tuple[dict[str, list[Any]], tuple[Any, ...]]:
  """Extract Pydantic field constraints from annotation metadata.

  Returns:
    tuple of (raw_constraints, leftovers)
    raw_constraints: dict mapping pydantic constraint names to lists of values
    leftovers: metadata items that are NOT handled pydantic constraints
  """
  raw_constraints: dict[str, list[Any]] = {}
  leftovers: list[Any] = []

  for item in metadata:
    it_type = type(item)
    is_handled_pydantic_constraint = False

    # Fast path for common annotated_types (Ge, Le, etc.)
    if it_type is Ge:
      raw_constraints.setdefault("ge", []).append(item.ge)
      is_handled_pydantic_constraint = True
    elif it_type is Gt:
      raw_constraints.setdefault("gt", []).append(item.gt)
      is_handled_pydantic_constraint = True
    elif it_type is Le:
      raw_constraints.setdefault("le", []).append(item.le)
      is_handled_pydantic_constraint = True
    elif it_type is Lt:
      raw_constraints.setdefault("lt", []).append(item.lt)
      is_handled_pydantic_constraint = True
    elif it_type is MinLen:
      raw_constraints.setdefault("min_length", []).append(item.min_length)
      is_handled_pydantic_constraint = True
    elif it_type is MaxLen:
      raw_constraints.setdefault("max_length", []).append(item.max_length)
      is_handled_pydantic_constraint = True
    elif it_type is MultipleOf:
      raw_constraints.setdefault("multiple_of", []).append(item.multiple_of)
      is_handled_pydantic_constraint = True
    elif it_type is PatternConstraint:
      raw_constraints.setdefault("pattern", []).append(item.pattern)
      is_handled_pydantic_constraint = True
    elif isinstance(item, BaseMetadata):
      # Handle other annotated_types
      mapping = {
        "ge": "ge",
        "gt": "gt",
        "le": "le",
        "lt": "lt",
        "min_length": "min_length",
        "max_length": "max_length",
        "multiple_of": "multiple_of",
      }
      for attr, pydantic_name in mapping.items():
        if hasattr(item, attr):
          val = getattr(item, attr)
          if val is not None:
            raw_constraints.setdefault(pydantic_name, []).append(val)
            is_handled_pydantic_constraint = True

    # Only keep in leftovers if it's NOT a constraint we've extracted into raw_constraints.
    # This ensures that our resolved constraints (which are applied via FieldInfo)
    # take precedence and aren't overwritten by the original un-resolved ones
    # in the metadata list.
    if (
      not is_handled_pydantic_constraint
      and item is not HyperMarker
      and not (isinstance(item, type) and issubclass(item, HyperMarker))
      and not isinstance(item, HyperMarker)
    ):
      leftovers.append(item)

  return raw_constraints, tuple(leftovers)


def is_sequence_origin(origin: Any) -> bool:
  """Check if origin is a sequence-like type (but not str/bytes).

  Args:
    origin: Result of get_origin(type_ann). None for non-generic types,
            a class for generic containers, or a special form for Union etc.
  """
  # Guard: None for non-generics (int, str), not a type for Union/Annotated/Literal
  if not isinstance(origin, type):
    return False
  # Exclude str/bytes - they're sequences but shouldn't be treated as containers
  if origin in (str, bytes):
    return False
  return issubclass(origin, Sequence)


def is_set_origin(origin: Any) -> bool:
  """Check if origin is a set-like type.

  Args:
    origin: Result of get_origin(type_ann).
  """
  if not isinstance(origin, type):
    return False
  return issubclass(origin, (set, frozenset))


def is_mapping_origin(origin: Any) -> bool:
  """Check if origin is a mapping-like type.

  Args:
    origin: Result of get_origin(type_ann). None for non-generic types,
            a class for generic containers, or a special form for Union etc.
  """
  if not isinstance(origin, type):
    return False
  return issubclass(origin, Mapping)


def is_leaf_annotation(type_ann: Any) -> bool:
  """Check if a type annotation has the LeafMarker."""
  if get_origin(type_ann) is Annotated:
    args = get_args(type_ann)
    # Check current level
    for arg in args[1:]:
      # Check if it's the LeafMarker class itself, a subclass (like Leaf), or an instance
      if (
        arg is LeafMarker
        or (isinstance(arg, type) and issubclass(arg, LeafMarker))
        or isinstance(arg, LeafMarker)
      ):
        return True
    # Check recursively
    return is_leaf_annotation(args[0])
  return False


def transform_type_for_nesting(  # noqa: PLR0915
  type_ann: Any, is_leaf: bool = False
) -> Any:
  """
  Transform a type to allow nested configs.

  If the type is a configurable class, transforms T -> T | T.Config
  so the field can accept either an instance or a config.

  Args:
    type_ann: The type annotation to transform.
    is_leaf: If True, skip transformation (used when Leaf[T] is detected).
  """
  # If explicitly marked as Leaf, return as is
  if is_leaf or is_leaf_annotation(type_ann):
    return type_ann

  # Handle literal list/tuple specializations: [Leaf, Leaf] -> tuple[Leaf, Leaf]
  if isinstance(type_ann, list | tuple) and not get_origin(type_ann):
    transformed = tuple(transform_type_for_nesting(arg) for arg in type_ann)
    # Pydantic doesn't support list literals as types, so we use tuple[...]
    return tuple[transformed]

  # Handle generic types recursively
  origin = get_origin(type_ann)

  if is_sequence_origin(origin):
    args = get_args(type_ann)
    if len(args) >= 1:
      first_arg = args[0]
      # For tuple with multiple args like tuple[A, B, C], transform each
      if origin is tuple and len(args) > 1 and args[-1] is not ...:
        transformed = tuple(transform_type_for_nesting(arg) for arg in args)
        return cast("Any", tuple)[transformed]
      # For homogeneous sequences, transform the inner type but preserve container
      transformed_inner = transform_type_for_nesting(first_arg)
      if origin is list:
        return cast("Any", list)[transformed_inner]
      if origin is tuple:
        return cast("Any", tuple)[transformed_inner, ...]
      if isinstance(origin, type) and not inspect.isabstract(origin):
        return cast("Any", origin)[transformed_inner]
      # For abstract types (Sequence, MutableSequence), use list
      return list[transformed_inner]
    return type_ann

  if is_set_origin(origin):
    args = get_args(type_ann)
    if len(args) >= 1:
      transformed_inner = transform_type_for_nesting(args[0])
      if origin is frozenset:
        return frozenset[transformed_inner]
      # set, MutableSet, or abstract
      return set[transformed_inner]
    return type_ann

  if is_mapping_origin(origin):
    args = get_args(type_ann)
    if len(args) == 2:
      transformed_value = transform_type_for_nesting(args[1])
      if origin is dict:
        return dict[args[0], transformed_value]
      # For abstract types (Mapping, MutableMapping), use dict
      return dict[args[0], transformed_value]
    return type_ann

  if origin is Annotated:
    args = get_args(type_ann)
    # The Leaf check at the start handles Annotated[T, Leaf]
    inner = transform_type_for_nesting(args[0])
    return Annotated[inner, *args[1:]]

  # Handle Union types (both `X | Y` syntax and `Union[X, Y]`)
  # Import here to avoid circular imports at module level
  from types import UnionType
  from typing import Union

  if origin is Union or isinstance(type_ann, UnionType):
    args = get_args(type_ann)
    transformed_args = tuple(transform_type_for_nesting(arg) for arg in args)
    if transformed_args != args:
      # Reconstruct union with transformed types using | operator
      from functools import reduce

      return reduce(lambda a, b: a | b, transformed_args)
    return type_ann

  # Transform configurable classes to T | T.Config
  config_cls = _get_config_class(type_ann, resolve_forward_refs=True)
  if isinstance(config_cls, type) and (
    config_cls is not type_ann or _is_config_class(type_ann)
  ):
    from pydantic import ValidatorFunctionWrapHandler, WrapValidator

    from nonfig.models import MakeableModel

    target_type = getattr(config_cls, "__nonfig_target__", type_ann)
    is_function_target = callable(target_type) and not isinstance(target_type, type)

    def _polymorphic_config_validator(
      v: Any, handler: ValidatorFunctionWrapHandler, _: Any
    ) -> Any:
      if is_function_target and not isinstance(v, MakeableModel | Mapping):
        return _coerce_function_value(v, config_cls, target_type)
      if isinstance(v, MakeableModel):
        if isinstance(v, config_cls) or issubclass(type(v), config_cls):
          # An open generic Config (Base.Config) has unresolved field types.
          # Validate and coerce its fields against the requested concrete
          # bindings without constructing the target dataclass.
          if get_args(type_ann):
            return _coerce_open_generic_config(v, type_ann)
          return v
        target = getattr(type(v), "__nonfig_target__", None)
        if target is not None:
          # Use get_origin(x) or x: resolves generic aliases to their origin class
          # (e.g. list[int] -> list) and falls back to x itself for plain types.
          original_target = getattr(target, "__nonfig_origin__", target)
          original_target_type = getattr(target_type, "__nonfig_origin__", target_type)
          raw_target = get_origin(original_target) or original_target
          raw_target_type = get_origin(original_target_type) or original_target_type
          if raw_target is raw_target_type:
            return v
          if (
            isinstance(raw_target_type, type)
            and isinstance(raw_target, type)
            and issubclass(raw_target, raw_target_type)
            and _generic_bindings_match(raw_target, type_ann)
          ):
            return v
      if isinstance(v, Mapping):
        # Validate mappings against the Config directly: errors then point at
        # the nested field (``optimizer.lr``) instead of at union branches.
        parsed = config_cls.model_validate(v)
        if get_args(type_ann):
          return _coerce_open_generic_config(parsed, type_ann)
        return parsed
      parsed = handler(v)
      if isinstance(parsed, config_cls) and get_args(type_ann):
        return _coerce_open_generic_config(parsed, type_ann)
      return parsed

    _polymorphic_config_validator.__nonfig_nested__ = True  # pyright: ignore[reportFunctionMemberAccess]

    if is_function_target:
      # Bound functions are the "instances" of a configurable function. The
      # validator above decides which callables are acceptable.
      union_target: Any = Callable[..., Any]
    elif isinstance(target_type, type):
      union_target = target_type
    else:
      union_target = Any if isinstance(type_ann, str) else type_ann
    if union_target is config_cls or _is_config_class(type_ann):
      return Annotated[config_cls, WrapValidator(_polymorphic_config_validator)]
    return Annotated[
      config_cls | union_target, WrapValidator(_polymorphic_config_validator)
    ]

  return type_ann


def is_nested_config_validator(item: Any) -> bool:
  """Return whether ``item`` is the validator nonfig generates for nested fields."""
  func = getattr(item, "func", None)
  return bool(getattr(func, "__nonfig_nested__", False))


def _function_origin(func: Any) -> Any:
  """Return the undecorated, unspecialized function behind ``func``."""
  return getattr(func, "__nonfig_origin__", func)


def _coerce_function_value(
  value: Any, config_cls: type[MakeableModel[Any]], target: Any
) -> Any:
  """Validate a non-Config value for a field holding a configurable function.

  Accepts a function already bound by ``Config.make()`` and the configurable
  function itself (or one of its specializations), which becomes its default
  Config so that the field stays serializable.
  """
  from nonfig.models import BoundFunction

  origin = _function_origin(target)
  if isinstance(value, BoundFunction):
    if _function_origin(value.func) is origin:
      return value
  elif callable(value) and _function_origin(value) is origin:
    value_config: Any = getattr(value, "Config", None)
    return value_config() if _is_config_class(value_config) else config_cls()
  name = getattr(origin, "__qualname__", repr(origin))
  raise ValueError(
    f"Expected {name}, a Config or mapping for it, or a function bound by its "
    + f"Config.make(); got {type(value).__name__}"
  )


_OPEN_ADAPTERS_ATTR = "__nonfig_open_adapters__"


def _coerce_open_generic_config(value: MakeableModel[Any], type_ann: Any) -> Any:
  """Validate an open Config's fields using concrete generic bindings."""
  adapters = _open_generic_adapters(type(value), type_ann)
  updates = {
    name: adapter.validate_python(getattr(value, name)) for name, adapter in adapters
  }
  return value.model_copy(update=updates)


def _open_generic_adapters(
  config_cls: type[MakeableModel[Any]], type_ann: Any
) -> tuple[tuple[str, Any], ...]:
  """Per-field validators of an open Config bound as ``type_ann``.

  Building them costs ~20 microseconds per field and they depend only on the
  class and ``type_ann``, so they are stored on the Config class (freed with
  it, owner-checked like the generic bindings). Unhashable annotations are
  rebuilt on each call.
  """
  entry = config_cls.__dict__.get(_OPEN_ADAPTERS_ATTR)
  if entry is None or entry[0] is not config_cls:
    entry = (config_cls, {})
    with contextlib.suppress(AttributeError, TypeError):
      setattr(config_cls, _OPEN_ADAPTERS_ATTR, entry)
  cache = cast("dict[Any, tuple[tuple[str, Any], ...]]", entry[1])
  try:
    cached = cache.get(type_ann)
  except TypeError:
    return _build_open_generic_adapters(config_cls, type_ann)
  if cached is None:
    cached = cache[type_ann] = _build_open_generic_adapters(config_cls, type_ann)
  return cached


def _build_open_generic_adapters(
  config_cls: type[MakeableModel[Any]], type_ann: Any
) -> tuple[tuple[str, Any], ...]:
  from pydantic import ConfigDict, PydanticUserError, TypeAdapter

  origin = get_origin(type_ann)
  bindings = dict(zip(_class_type_params(origin), get_args(type_ann), strict=True))
  adapters: list[tuple[str, Any]] = []
  for name, field in config_cls.model_fields.items():
    annotation: Any = _substitute_typevars(field.annotation, bindings)
    if field.metadata:
      annotation = Annotated[annotation, *field.metadata]
    try:
      adapter = TypeAdapter(annotation, config=ConfigDict(arbitrary_types_allowed=True))
    except PydanticUserError as error:
      if error.code != "type-adapter-config-unused":
        raise
      adapter = TypeAdapter(annotation)
    adapters.append((name, adapter))
  return tuple(adapters)


def _get_config_class_for_type(
  cls: Any,
) -> (
  type[MakeableModel[Any]]
  | tuple[Any, ...]
  | list[Any]
  | set[Any]
  | frozenset[Any]
  | None
):
  # Handle Union types recursively (return the first member that has a Config)
  origin = get_origin(cls)

  if origin is Union or origin is UnionType or isinstance(cls, UnionType):
    for arg in get_args(cls):
      config_cls = _get_config_class(arg, resolve_forward_refs=True)
      if config_cls:
        return config_cls
    return None

  # Case 1: value is already a Config class (MakeableModel subclass)
  # Check if it's a type first to avoid issubclass(instance) errors
  if isinstance(cls, type) and issubclass(cls, MakeableModel):
    return cls

  # Case 3: value has a .Config attribute (configurable class or function)
  config_cls = getattr(cls, "Config", None)
  if isinstance(config_cls, type) and issubclass(config_cls, MakeableModel):
    return config_cls

  return None


def _is_config_class(val: Any) -> bool:
  if not isinstance(val, type):
    return False
  from nonfig.models import MakeableModel

  try:
    if issubclass(val, MakeableModel):
      return True
  except TypeError:
    pass
  return hasattr(val, "__nonfig_target__")


def _is_internal_frame(frame: Any) -> bool:
  mod_name = frame.f_globals.get("__name__", "")
  return mod_name == "nonfig" or mod_name.startswith("nonfig.")


def _get_config_class(
  value: Any,
  *,
  resolve_forward_refs: bool = False,
) -> (
  type[MakeableModel[Any]]
  | tuple[Any, ...]
  | list[Any]
  | set[Any]
  | frozenset[Any]
  | None
):
  """Get the Config class for a field type or default value, if available."""
  if value is None or (isinstance(value, type) and value in {int, float, str, bool}):
    return None

  # Only annotation paths may evaluate forward references. Defaults can be arbitrary
  # strings and must remain inert.
  if resolve_forward_refs and isinstance(value, str | ForwardRef):
    ref_name = value.__forward_arg__ if isinstance(value, ForwardRef) else value
    if not ref_name:
      return None
    try:
      frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage]
      while frame and _is_internal_frame(frame):
        frame = frame.f_back
      if frame:
        try:
          resolved = eval(ref_name, frame.f_globals, frame.f_locals)  # noqa: S307
        except Exception:
          resolved = None

        if isinstance(resolved, type):
          return _get_config_class(resolved)
    except (ValueError, AttributeError):
      pass
    return None

  # Handle Annotated
  origin = get_origin(value)
  if origin is Annotated or getattr(origin, "__name__", "") == "Annotated":
    return _get_config_class(
      get_args(value)[0], resolve_forward_refs=resolve_forward_refs
    )

  # Handle direct MakeableModel subclass or configurable class with .Config
  if isinstance(value, type):
    if _is_config_class(value):
      return value
    config_cls = getattr(value, "Config", None)
    if _is_config_class(config_cls):
      return config_cls

  # Handle instances of MakeableModel
  from nonfig.models import MakeableModel

  if isinstance(value, MakeableModel):
    return type(value)

  # Handle configurable functions / callables
  if callable(value) and hasattr(value, "Config"):
    config_cls = getattr(value, "Config", None)
    if _is_config_class(config_cls):
      return config_cls

  # Check for collections of configurable items (tuples, lists, etc.)
  if (
    isinstance(value, tuple | list | set | frozenset)
    and value
    and all(
      _get_config_class(v, resolve_forward_refs=resolve_forward_refs) is not None
      for v in value
    )
  ):
    return value

  # Only call _get_config_class_for_type for type-like objects
  from types import GenericAlias, UnionType

  if (
    isinstance(value, type | UnionType | GenericAlias) or get_origin(value) is not None
  ) and not isinstance(value, list | set):
    return _get_config_class_for_type(value)

  return None


def _instantiate_default_config(
  config_cls_or_val: Any,
  param_name: str,
  overrides: dict[str, Any] | None = None,
) -> Any:
  """Instantiate a default config, checking for circular dependencies.

  Args:
    config_cls_or_val: The Config class to instantiate, or a collection of configurable items.
    param_name: Name of the parameter (for error messages)
    overrides: Optional dictionary of overrides to apply to the default config

  Returns:
    An instance of the config class, or a collection of instantiated configs.

  Raises:
    ValueError: If circular dependency is detected
    TypeError: If config doesn't have a callable 'make' method or instantiation fails
  """
  from nonfig.models import MakeableModel

  # Handle collections of configurable items (tuple, list, etc.)
  if not isinstance(config_cls_or_val, type) or not issubclass(
    config_cls_or_val, MakeableModel
  ):
    if isinstance(config_cls_or_val, tuple | list | set | frozenset):
      # Recursive instantiation for each element
      items = [
        _instantiate_default_config(cls, f"{param_name}[{i}]")
        if (cls := _get_config_class(v)) is not None
        else v
        for i, v in enumerate(config_cls_or_val)
      ]
      return type(config_cls_or_val)(items)
    return config_cls_or_val

  config_cls = config_cls_or_val
  config_name = f"{config_cls.__module__}.{config_cls.__qualname__}"

  with ConfigCreationContext(config_name, _config_creation_stack, param_name):
    try:
      instance = config_cls(**(overrides or {}))
      # Verify the instance has a callable make method
      if not hasattr(instance, "make") or not callable(instance.make):
        raise TypeError(
          f"Nested config type '{config_cls.__name__}' for parameter '{param_name}' does not have a callable 'make' method"
        )
      return instance
    except (ValueError, TypeError):
      # Re-raise ValueError (circular dep) and TypeError (our own) as-is
      raise
    except Exception as e:
      raise TypeError(
        f"Failed to instantiate nested config type '{config_cls.__name__}' for parameter '{param_name}': {e}"
      ) from e


def _handle_default_sentinel(
  param_name: str,
  field_type: Any,
  transformed_type: Any,
  constraint_kwargs: dict[str, Any],
  is_leaf: bool,
  overrides: dict[str, Any] | None = None,
) -> tuple[Any, FieldInfo]:
  """Handle DEFAULT sentinel in create_field_info."""
  if is_leaf:
    type_name = getattr(field_type, "__name__", str(field_type))
    raise TypeError(
      f"Parameter '{param_name}' is marked as Leaf[{type_name}] and cannot use DEFAULT. "
      + "Leaf parameters require a concrete instance or a default value."
    )

  # DEFAULT sentinel - instantiate the type's Config if available
  config_cls = _get_config_class(field_type, resolve_forward_refs=True)
  actual_overrides = overrides

  # If overrides are present for this field, they take precedence
  if overrides and param_name in overrides:
    # Get the overridden type (might be a Config or a configurable class)
    overridden_type = overrides[param_name]
    config_cls = _get_config_class(overridden_type, resolve_forward_refs=True)
    # The overrides passed to _instantiate_default_config should be the nested ones
    _, _, _, actual_overrides = unwrap_hyper(overridden_type)

  if config_cls is not None:
    default_config = _instantiate_default_config(
      config_cls, param_name, overrides=actual_overrides
    )
    return (transformed_type, Field(default=default_config, **constraint_kwargs))

  # Handle container types with DEFAULT: use empty container
  origin = get_origin(field_type)

  if is_sequence_origin(origin):
    # Handle fixed-size tuples specially
    if origin is tuple:
      args = get_args(field_type)
      if args and args[-1] is not ...:
        # Fixed-size tuple. Try to instantiate each element if it's configurable.
        element_configs = []
        for i, arg in enumerate(args):
          arg_config_cls = _get_config_class(arg, resolve_forward_refs=True)
          if arg_config_cls is not None:
            element_configs.append((i, arg_config_cls))
          else:
            # If any element is not configurable, we can't automatically
            # instantiate the whole tuple with DEFAULT.
            break
        else:
          # All elements are configurable.
          def tuple_default_factory() -> tuple[Any, ...]:
            return tuple(
              _instantiate_default_config(config_cls, f"{param_name}[{i}]")
              if (config_cls := _get_config_class(arg, resolve_forward_refs=True))
              is not None
              else arg
              for i, arg in enumerate(args)
            )

          return (
            transformed_type,
            Field(default_factory=tuple_default_factory, **constraint_kwargs),
          )

    # If origin is a concrete class (like list, tuple, deque), use it as factory
    if isinstance(origin, type) and not inspect.isabstract(origin):
      return (transformed_type, Field(default_factory=origin, **constraint_kwargs))
    # Fallback for abstract types (Sequence, MutableSequence)
    return (transformed_type, Field(default_factory=list, **constraint_kwargs))

  if is_mapping_origin(origin):
    # If origin is a concrete class (like dict, OrderedDict), use it as factory
    if isinstance(origin, type) and not inspect.isabstract(origin):
      return (transformed_type, Field(default_factory=origin, **constraint_kwargs))
    # Fallback for abstract types (Mapping, MutableMapping)
    return (transformed_type, Field(default_factory=dict, **constraint_kwargs))

  if is_set_origin(origin):
    if origin is frozenset:
      return (transformed_type, Field(default_factory=frozenset, **constraint_kwargs))
    # set or abstract
    return (transformed_type, Field(default_factory=set, **constraint_kwargs))

  # DEFAULT used with non-Config type - this is an error
  if isinstance(field_type, str | ForwardRef):
    raise TypeError(
      f"Cannot resolve the annotation of parameter '{param_name}': "
      + f"{getattr(field_type, '__forward_arg__', field_type)!r}. Names used in "
      + "annotations must be defined when the class or function is decorated."
    )
  type_name = getattr(field_type, "__name__", str(field_type))
  raise TypeError(
    f"DEFAULT can only be used with nested Config types, but parameter '{param_name}' has type '{type_name}'. Use a concrete default value instead."
  )


def _merge_field_info(base: FieldInfo, override: FieldInfo | None) -> FieldInfo:
  """Merge user-provided Field metadata into nonfig's generated Field."""
  if override is None:
    return base
  return FieldInfo.merge_field_infos(base, override)  # pyright: ignore[reportDeprecated]


def create_field_info(  # noqa: PLR0913
  param_name: str,
  field_type: Any,
  default_value: Any,
  constraints: tuple[Any, ...],
  func_name: str | None = None,
  *,
  is_leaf: bool = False,
  is_hyper: bool = False,
  overrides: dict[str, Any] | None = None,
  default_factory: Callable[[], Any] | None = None,
) -> tuple[Any, FieldInfo]:
  """Create a Pydantic FieldInfo from extracted parameter information."""
  # Check for existing FieldInfo in constraints (e.g., Hyper[int, Field(description=...)])
  existing_field_info = next(
    (item for item in constraints if isinstance(item, FieldInfo)),
    None,
  )

  # Extract constraints from metadata
  raw_constraints, leftovers = extract_constraints(constraints)

  # Validate and resolve conflicts (e.g., Ge[5], Ge[10] -> Ge[10])
  constraint_kwargs = validate_constraint_conflicts(
    raw_constraints, param_name, func_name
  )
  is_hyper_field = (
    is_hyper
    or has_hyper_marker(field_type)
    or any(
      (isinstance(c, type) and issubclass(c, HyperMarker)) or isinstance(c, HyperMarker)
      for c in constraints
    )
  )

  # Transform type for nested configs
  transformed_type = transform_type_for_nesting(field_type, is_leaf=is_leaf)

  # If there's an existing FieldInfo, merge it with nonfig's generated field
  # instead of letting it replace defaults and resolved constraints.
  if existing_field_info is not None:
    # Remove existing FieldInfo from leftovers to avoid duplication
    leftovers = tuple(x for x in leftovers if x is not existing_field_info)

  if is_hyper_field:
    leftovers = (*leftovers, HyperMarker)
  if is_leaf:
    # Recorded on the field so that make() passes the value through as is.
    leftovers = (*leftovers, LeafMarker)

  # Re-apply non-constraint metadata (e.g. jaxtyping info)
  if leftovers:
    transformed_type = Annotated[transformed_type, *leftovers]

  # Handle default value
  if default_factory is not None:
    field_info = Field(
      default_factory=default_factory, validate_default=True, **constraint_kwargs
    )
    field_info = _merge_field_info(field_info, existing_field_info)
    return (
      transformed_type,
      _merge_field_info(field_info, Field(validate_default=True)),
    )

  if default_value is inspect.Parameter.empty:
    # Required field
    field_info = Field(..., **constraint_kwargs)
    return (transformed_type, _merge_field_info(field_info, existing_field_info))

  if isinstance(default_value, DefaultSentinel):
    result_type, field_info = _handle_default_sentinel(
      param_name,
      field_type,
      transformed_type,
      constraint_kwargs,
      is_leaf,
      overrides=overrides,
    )
    return (result_type, _merge_field_info(field_info, existing_field_info))

  # Handle configurable items or direct Config classes as defaults
  if isinstance(default_value, MakeableModel):
    field_info = Field(default=default_value, **constraint_kwargs)
    return (transformed_type, _merge_field_info(field_info, existing_field_info))

  # If is_leaf is True, we use the default_value as-is and skip magic config instantiation
  config_cls = None if is_leaf else _get_config_class(default_value)

  if config_cls is not None:
    default_config = _instantiate_default_config(config_cls, param_name)
    field_info = Field(default=default_config, **constraint_kwargs)
    return (transformed_type, _merge_field_info(field_info, existing_field_info))

  field_info = Field(default=default_value, **constraint_kwargs)
  return (transformed_type, _merge_field_info(field_info, existing_field_info))


def _resolve_annotation(
  annotation: Any,
  globalns: dict[str, Any],
  localns: dict[str, Any] | None = None,
) -> Any:
  holder = type("_NonfigAnnotation", (), {"__annotations__": {"value": annotation}})
  try:
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", DeprecationWarning)
      return get_type_hints(
        holder,
        globalns=globalns,
        localns=localns,
        include_extras=True,
      )["value"]
  except Exception:
    return annotation


def callable_description(obj: Any) -> Any:
  """The function or class whose name, module and docs describe ``obj``.

  A ``functools.partial`` is described by its function and a callable
  instance by its class; functions and classes describe themselves.
  """
  while isinstance(obj, functools.partial):
    obj = cast("functools.partial[Any]", obj).func
  if inspect.isroutine(obj) or isinstance(obj, type):
    return obj
  return type(obj)


def annotation_source(obj: Any) -> Any:
  """The function or class holding the annotations (and globals) of ``obj``.

  Looks through decorators (``__wrapped__``) and partials; for a callable
  instance it is its class's ``__call__``.
  """
  obj = inspect.unwrap(obj)
  while isinstance(obj, functools.partial):
    obj = inspect.unwrap(cast("functools.partial[Any]", obj).func)
  if inspect.isroutine(obj) or isinstance(obj, type):
    return obj
  call = getattr(type(obj), "__call__", None)  # noqa: B004 - the method itself
  return call if inspect.isfunction(call) else obj


def get_type_hints_safe(obj: Any) -> dict[str, Any]:
  """Get type hints with fallback for forward references.

  Not cached: it runs only while decorating, where a cache measured no gain
  but kept recent classes alive and rejected unhashable objects.
  """
  ns: dict[str, Any] = {}
  base_obj = obj
  try:
    # Unwrap decorators (like jaxtyping, beartype), partials and callable
    # instances to the function holding the annotations and their __globals__
    base_obj = annotation_source(obj)

    # Use base_obj's __globals__ if available
    globalns: dict[str, Any] | None = None
    if hasattr(base_obj, "__globals__"):
      globalns = base_obj.__globals__
    elif hasattr(base_obj, "__module__"):
      import sys

      module = sys.modules.get(base_obj.__module__)
      if module is not None:
        globalns = vars(module)

    # Add Hyper, Leaf, and Overrides to namespace if needed for string resolution.
    # We only add them if the name is not already present to avoid collisions
    # (e.g. if the user has a class named 'Leaf').
    ns = dict(globalns) if globalns is not None else {}
    if "Hyper" not in ns or "Leaf" not in ns or "Overrides" not in ns:
      from nonfig.typedefs import (
        Hyper as NCHyper,
        Leaf as NCLeaf,
        Overrides as NCOverrides,
      )

      if "Hyper" not in ns:
        ns["Hyper"] = NCHyper
      if "Leaf" not in ns and not (
        globalns and "Leaf" in globalns and isinstance(globalns["Leaf"], type)
      ):
        ns["Leaf"] = NCLeaf
      if "Overrides" not in ns:
        ns["Overrides"] = NCOverrides

    for type_param in getattr(base_obj, "__type_params__", ()):
      ns.setdefault(type_param.__name__, type_param)

    # Use base_obj for get_type_hints to get original annotations
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", DeprecationWarning)
      return get_type_hints(base_obj, globalns=ns, include_extras=True)
  except Exception:
    # Per-annotation fallback: attempt to resolve each annotation individually
    return {
      name: _resolve_annotation(annotation, ns)
      for name, annotation in getattr(base_obj, "__annotations__", {}).items()
    }


def _class_type_params(cls: type[Any]) -> tuple[Any, ...]:
  """Return type parameters declared directly by *cls*."""
  params = cls.__dict__.get("__type_params__", ())
  if params:
    return tuple(params)
  return tuple(cls.__dict__.get("__parameters__", ()))


def _substitute_typevars(annotation: Any, bindings: dict[Any, Any]) -> Any:
  """Recursively apply TypeVar bindings using public typing APIs."""
  try:
    if annotation in bindings:
      return bindings[annotation]
  except TypeError:
    pass

  origin = get_origin(annotation)
  if origin is None:
    return annotation

  original_args = get_args(annotation)
  if origin is Annotated:
    return Annotated[
      _substitute_typevars(original_args[0], bindings), *original_args[1:]
    ]

  if origin is Callable:
    if not original_args:
      return annotation
    if original_args[0] is ...:
      return Callable[..., _substitute_typevars(original_args[-1], bindings)]
    raw_params = (
      original_args[0]
      if len(original_args) == 2 and isinstance(original_args[0], list)
      else original_args[:-1]
    )
    params = [_substitute_typevars(arg, bindings) for arg in raw_params]
    result = _substitute_typevars(original_args[-1], bindings)
    return cast("Any", Callable)[params, result]

  args = tuple(_substitute_typevars(arg, bindings) for arg in original_args)
  if origin in (Union, UnionType):
    result = args[0]
    for arg in args[1:]:
      result |= arg
    return result

  try:
    return origin[args[0] if len(args) == 1 else args]
  except (AttributeError, TypeError) as error:
    raise TypeError(
      f"Cannot reconstruct generic annotation {annotation!r} "
      + f"after applying bindings {bindings!r}"
    ) from error


def _unresolved_typevars(annotation: Any) -> tuple[Any, ...]:
  found: list[Any] = []

  def visit(value: Any) -> None:
    if isinstance(value, TypeVar):
      if value not in found:
        found.append(value)
      return
    for arg in get_args(value):
      visit(arg)

  visit(annotation)
  return tuple(found)


_BINDINGS_ATTR = "__nonfig_generic_bindings__"


def _resolve_generic_bindings(cls: type[Any]) -> dict[Any, Any]:
  """Resolve TypeVars along every actual inheritance edge (read-only result).

  Validation calls this for every nested generic Config and resolving costs
  about 20 microseconds, so the result is stored on ``cls`` itself: it is freed with
  the class and never evicted. The entry records its owner, because a
  subclass sees its base's entry and a class rebuilt from another class's
  namespace copies it. Like any cache, it assumes ``__bases__`` is not
  reassigned after the class is defined.
  """
  entry = cls.__dict__.get(_BINDINGS_ATTR)
  if entry is not None and entry[0] is cls:
    return cast("dict[Any, Any]", entry[1])
  bindings = _compute_generic_bindings(cls)
  # A builtin or a metaclass may refuse the attribute: then recompute later.
  with contextlib.suppress(AttributeError, TypeError):
    setattr(cls, _BINDINGS_ATTR, (cls, bindings))
  return bindings


def _compute_generic_bindings(cls: type[Any]) -> dict[Any, Any]:
  bindings: dict[Any, Any] = {}

  def bind(param: Any, value: Any, origin: type[Any]) -> None:
    previous = bindings.get(param)
    if previous is not None and previous != value:
      name = getattr(origin, "__qualname__", origin.__name__)
      raise TypeError(
        f"Conflicting generic bindings for {name}.{param}: "
        + f"{previous!r} vs {value!r}"
      )
    bindings[param] = value

  def walk(current: type[Any], inherited: dict[Any, Any]) -> None:
    aliases = current.__dict__.get("__orig_bases__", ())
    for base in current.__bases__:
      alias = next(
        (
          candidate
          for candidate in aliases
          if (get_origin(candidate) or candidate) is (get_origin(base) or base)
        ),
        base,
      )
      local = dict(inherited)
      params = _class_type_params(base)
      args = get_args(alias)
      if not params:
        walk(base, local)
        continue
      if not args:
        walk(base, local)
        continue
      if args and len(args) != len(params):
        raise TypeError(
          f"Cannot bind generic base {base.__qualname__}: "
          + f"expected {len(params)} type arguments, got {len(args)}"
        )
      for param, arg in zip(params, args, strict=True):
        resolved = _substitute_typevars(_resolve_edge_argument(arg, current), inherited)
        bind(param, resolved, base)
        local[param] = resolved
      walk(base, local)

  walk(cls, {})
  return bindings


def _generic_bindings_match(target: type[Any], annotation: Any) -> bool:
  """Return whether *target* resolves the bindings requested by *annotation*."""
  origin = get_origin(annotation)
  args = get_args(annotation)
  if not isinstance(origin, type) or not args:
    return True
  return all(
    _resolve_generic_bindings(target).get(param) == arg
    for param, arg in zip(_class_type_params(origin), args, strict=True)
  )


def _typing_namespaces(owner: type[Any]) -> tuple[dict[str, Any], dict[str, Any]]:
  module = sys.modules.get(owner.__module__)
  globalns = dict(vars(module)) if module is not None else {}
  from nonfig.typedefs import (
    Hyper as NCHyper,
    Leaf as NCLeaf,
    Overrides as NCOverrides,
  )

  if "Hyper" not in globalns:
    globalns["Hyper"] = NCHyper
  if "Leaf" not in globalns:
    globalns["Leaf"] = NCLeaf
  if "Overrides" not in globalns:
    globalns["Overrides"] = NCOverrides

  localns = dict(vars(owner))
  localns.setdefault(owner.__name__, owner)
  for param in _class_type_params(owner):
    localns.setdefault(getattr(param, "__name__", str(param)), param)

  frame = inspect.currentframe()
  while frame and _is_internal_frame(frame):
    frame = frame.f_back
  if frame:
    for name, value in frame.f_locals.items():
      localns.setdefault(name, value)

  return globalns, localns


def _resolve_edge_argument(annotation: Any, owner: type[Any]) -> Any:
  """Resolve a generic base argument where its inheritance edge was declared."""
  globalns, localns = _typing_namespaces(owner)

  class EdgeAnnotation:
    __annotations__ = {"value": annotation}

  try:
    return get_type_hints(
      EdgeAnnotation,
      globalns=globalns,
      localns=localns,
      include_extras=True,
    )["value"]
  except Exception as error:
    raise TypeError(
      f"Cannot resolve generic base argument {annotation!r} declared by "
      + f"{owner.__qualname__}: {error}"
    ) from error


def _owner_type_hints(owner: type[Any], obj: Any) -> dict[str, Any]:
  globalns, localns = _typing_namespaces(owner)
  try:
    return get_type_hints(
      obj,
      globalns=globalns,
      localns=localns,
      include_extras=True,
    )
  except Exception:
    return {
      name: _resolve_annotation(annotation, globalns, localns)
      for name, annotation in getattr(obj, "__annotations__", {}).items()
    }


def _init_owner(cls: type[Any]) -> type[Any]:
  init = cls.__init__
  return next(
    (base for base in cls.mro() if base.__dict__.get("__init__") is init), cls
  )


def extract_class_params(
  cls: type[Any],
  unresolved_defaults: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, tuple[Any, FieldInfo]]:
  """
  Extract config parameters from a class or dataclass.

  For dataclasses: uses field definitions
  For regular classes: uses __init__ signature
  """
  if dataclasses.is_dataclass(cls):
    return _extract_dataclass_params(cls, cls.__name__, unresolved_defaults)
  return _extract_init_params(cls, cls.__name__, unresolved_defaults)


def _extract_dataclass_params(
  cls: type,
  class_name: str,
  unresolved_defaults: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, tuple[Any, FieldInfo]]:
  """Extract parameters from a dataclass."""
  if not (
    cls.__dict__.get("__nonfig_specialized__")
    or getattr(cls, "__nonfig_specialized__", False)
  ):
    missing_dc_fields = _stale_dataclass_fields(cls)

    if missing_dc_fields:
      missing_str = ", ".join(sorted(set(missing_dc_fields)))
      raise TypeError(
        f"Stale dataclass inheritance detected in class '{cls.__name__}': field(s) '{missing_str}' "
        + f"are defined on '{cls.__name__}' or its bases but missing from dataclass fields. "
        + f"Apply @dataclass to '{cls.__name__}' and parent classes."
      )

  params: dict[str, tuple[Any, FieldInfo]] = {}
  bindings = _resolve_generic_bindings(cls)
  hints: dict[str, Any] = {}

  for owner in reversed(cls.mro()):
    if owner is object or not inspect.get_annotations(owner, eval_str=False):
      continue
    hints.update(_owner_type_hints(owner, owner))

  real_fields = {field.name for field in dataclasses.fields(cls)}
  for field in cls.__dataclass_fields__.values():
    if not field.init:
      continue

    field_type = _substitute_typevars(hints.get(field.name, field.type), bindings)
    # dataclasses.fields() omits both pseudo-field kinds; keep InitVars, not ClassVars.
    if field.name not in real_fields and not isinstance(
      field_type, dataclasses.InitVar
    ):
      continue
    if isinstance(field_type, dataclasses.InitVar):
      field_type = field_type.type
    unresolved = _unresolved_typevars(field_type)
    if (
      unresolved
      and not _class_type_params(cls)
      and not cls.__dict__.get("__nonfig_specialized__")
    ):
      names = ", ".join(str(param) for param in unresolved)
      raise TypeError(
        f"Generic binding for {cls.__qualname__}.{field.name} remains unresolved: {names}"
      )
    inner_type, constraints, is_leaf, overrides = unwrap_hyper(field_type)

    # Determine default value
    if field.default is not dataclasses.MISSING:
      default = field.default
      default_factory = None
    elif field.default_factory is not dataclasses.MISSING:
      default = inspect.Parameter.empty
      default_factory = field.default_factory
    else:
      default = inspect.Parameter.empty
      default_factory = None

    if isinstance(default, DefaultSentinel) and unresolved:
      if unresolved_defaults is not None:
        unresolved_defaults[field.name] = tuple(str(param) for param in unresolved)
      default = inspect.Parameter.empty

    params[field.name] = create_field_info(
      field.name,
      inner_type,
      default,
      constraints,
      class_name,
      is_leaf=is_leaf,
      is_hyper=has_hyper_marker(field_type),
      overrides=overrides,
      default_factory=default_factory,
    )

  return params


def _extract_init_params(  # noqa: PLR0914
  cls: type,
  class_name: str,
  unresolved_defaults: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, tuple[Any, FieldInfo]]:
  """Extract parameters from a class's __init__ method."""
  params: dict[str, tuple[Any, FieldInfo]] = {}

  # Use getattr to get the correct (possibly inherited) __init__
  init_method = cls.__init__
  sig = inspect.signature(init_method)
  owner = _init_owner(cls)
  hints = _owner_type_hints(owner, init_method)
  bindings = _resolve_generic_bindings(cls)

  has_kwargs = False

  for name, param in sig.parameters.items():
    # Skip self
    if name == "self":
      continue

    # Skip *args
    if param.kind == param.VAR_POSITIONAL:
      continue

    # Check for **kwargs
    if param.kind == param.VAR_KEYWORD:
      has_kwargs = True
      continue

    field_type = _substitute_typevars(hints.get(name, param.annotation), bindings)
    if field_type is inspect.Parameter.empty:
      field_type = Any

    unresolved = _unresolved_typevars(field_type)
    if (
      unresolved
      and not _class_type_params(cls)
      and not cls.__dict__.get("__nonfig_specialized__")
    ):
      names = ", ".join(str(type_param) for type_param in unresolved)
      raise TypeError(
        f"Generic binding for {cls.__qualname__}.{name} remains unresolved: {names}"
      )

    inner_type, constraints, is_leaf, overrides = unwrap_hyper(field_type)
    default = param.default
    if isinstance(default, DefaultSentinel) and unresolved:
      if unresolved_defaults is not None:
        unresolved_defaults[name] = tuple(str(type_param) for type_param in unresolved)
      default = inspect.Parameter.empty

    params[name] = create_field_info(
      name,
      inner_type,
      default,
      constraints,
      class_name,
      is_leaf=is_leaf,
      is_hyper=has_hyper_marker(field_type),
      overrides=overrides,
    )

  # Smart Parameter Propagation: If **kwargs is present, inherit params from base Configs
  if has_kwargs:
    # Iterate MRO (skipping self)
    for base in cls.mro()[1:]:
      # Check if base has a valid Config
      config_cls = getattr(base, "Config", None)
      if (
        isinstance(config_cls, type)
        and issubclass(config_cls, MakeableModel)
        and hasattr(cast("Any", config_cls), "model_fields")
      ):
        # Merge fields from base config
        for field_name, field_info in config_cls.model_fields.items():
          # Skip if already defined in subclass (override takes precedence)
          if field_name in params:
            continue

          # Skip internal fields
          if field_name.startswith("_"):
            continue

          # Add inherited field
          # We use the annotation and FieldInfo directly from the base Config
          params[field_name] = (field_info.annotation, field_info)

  return params


def extract_function_hyper_params(
  func: Callable[..., Any],
  skip_first: bool = False,
  *,
  all_params: bool = False,
  exclude: set[str] | None = None,
) -> dict[str, tuple[Any, FieldInfo]]:
  """
  Extract Hyper-annotated parameters from a function.

  If all_params is True, all parameters are extracted regardless of Hyper annotation.
  Otherwise, only parameters annotated with Hyper[T] (or implicit hyper) are extracted.
  Regular parameters are ignored (they become call-time args).

  Args:
      func: The function to extract from
      skip_first: If True, skip the first parameter (for methods)
      all_params: If True, extract all parameters.
      exclude: Parameter names to leave as call-time arguments.
  """
  params: dict[str, tuple[Any, FieldInfo]] = {}
  func_name = getattr(func, "__name__", type(func).__name__)
  excluded = exclude or set()

  sig = inspect.signature(func)
  hints = get_type_hints_safe(func)

  param_list = list(sig.parameters.items())
  if skip_first and param_list:
    param_list = param_list[1:]

  for name, param in param_list:
    if name in excluded:
      continue

    # Skip *args and **kwargs
    if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
      continue

    field_type = hints.get(name, param.annotation)

    if field_type is inspect.Parameter.empty:
      if all_params:
        field_type = Any
      else:
        continue

    # Only extract Hyper-annotated parameters OR implicit hyper params
    is_hyper = all_params or has_hyper_marker(field_type)

    # Check for implicit hyper:
    # - annotation is itself a Config/configurable type
    # - default is DEFAULT, MakeableModel, or configurable item
    if not is_hyper and _get_config_class(field_type, resolve_forward_refs=True):
      is_hyper = True

    if not is_hyper and (
      isinstance(param.default, DefaultSentinel) or _get_config_class(param.default)
    ):
      is_hyper = True

    if not is_hyper:
      continue

    inner_type, constraints, is_leaf, overrides = unwrap_hyper(field_type)
    default = param.default

    params[name] = create_field_info(
      name,
      inner_type,
      default,
      constraints,
      func_name,
      is_leaf=is_leaf,
      is_hyper=is_hyper,
      overrides=overrides,
    )

  return params


def get_public_fields(model: MakeableModel[Any]) -> dict[str, Any]:
  """Extract non-private fields from a MakeableModel instance."""
  return {
    name: getattr(model, name)
    for name in type(model).model_fields
    if not name.startswith("_")
  }
