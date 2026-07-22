"""Parameter extraction from function signatures and class definitions.

Provides utilities for inspecting ``Hyper``-annotated parameters,
unwrapping constraints, handling ``DEFAULT`` sentinels, and
transforming type annotations for nested configuration support.
"""

# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar, Token
import dataclasses
import functools
import inspect
import sys
from types import UnionType
from typing import (
  Annotated,
  Any,
  TypeVar,
  Union,
  cast,
  get_args,
  get_origin,
  get_type_hints,
)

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
      and not isinstance(m, (LeafMarker, slice, dict))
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
    if not is_handled_pydantic_constraint:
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


def transform_type_for_nesting(type_ann: Any, is_leaf: bool = False) -> Any:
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
        return tuple[transformed]
      # For homogeneous sequences, transform the inner type but preserve container
      transformed_inner = transform_type_for_nesting(first_arg)
      if origin is list:
        return list[transformed_inner]
      if origin is tuple:
        return tuple[transformed_inner, ...]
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
  config_cls = _get_config_class(type_ann)
  if isinstance(config_cls, type) and config_cls is not type_ann:
    from pydantic import ValidatorFunctionWrapHandler, WrapValidator

    from nonfig.models import MakeableModel

    def _polymorphic_config_validator(
      v: Any, handler: ValidatorFunctionWrapHandler, _: Any
    ) -> Any:
      # Allow any MakeableModel instance (covariance)
      if isinstance(v, MakeableModel):
        return v
      return handler(v)

    # Use Annotated with WrapValidator to bypass strict type checking for subclasses
    return Annotated[
      type_ann | config_cls, WrapValidator(_polymorphic_config_validator)
    ]

  return type_ann


@functools.lru_cache(maxsize=128)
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
  """Cached helper for types."""
  # Handle Union types recursively (return the first member that has a Config)
  origin = get_origin(cls)
  from types import UnionType
  from typing import Union

  if origin is Union or isinstance(cls, UnionType):
    for arg in get_args(cls):
      config_cls = _get_config_class(arg)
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

  # Allow polymorphic assignment if the class itself is already a generated Config class
  if isinstance(cls, type) and issubclass(cls, MakeableModel):
    return cls

  return None


def _get_config_class(
  value: Any,
) -> (
  type[MakeableModel[Any]]
  | tuple[Any, ...]
  | list[Any]
  | set[Any]
  | frozenset[Any]
  | None
):
  """Get the Config class for a field type or default value, if available."""
  # Handle Annotated
  if get_origin(value) is Annotated:
    return _get_config_class(get_args(value)[0])

  # Optimization: early return for common primitive types
  if value is None:
    return None

  # Handle UnionType and other type-like objects
  from types import GenericAlias, UnionType

  if (
    isinstance(value, type | UnionType | GenericAlias) or get_origin(value) is not None
  ):
    if value in {int, float, str, bool}:
      return None
    return _get_config_class_for_type(value)

  # Instances of MakeableModel
  from nonfig.models import MakeableModel

  if isinstance(value, MakeableModel):
    return type(value)

  # Callables with a .Config attribute (e.g. @configurable functions)
  if not callable(value):
    # Check for collections of configurable items (tuples, lists, etc.)
    # We only handle them if they are non-empty and all elements are configurable
    if (
      isinstance(value, tuple | list | set | frozenset)
      and value
      and all(_get_config_class(v) is not None for v in value)
    ):
      return value  # Return the value itself to indicate it's configurable
    return None

  config_cls = getattr(value, "Config", None)
  if isinstance(config_cls, type) and issubclass(config_cls, MakeableModel):
    return config_cls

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
  config_cls = _get_config_class(field_type)
  actual_overrides = overrides

  # If overrides are present for this field, they take precedence
  if overrides and param_name in overrides:
    # Get the overridden type (might be a Config or a configurable class)
    overridden_type = overrides[param_name]
    config_cls = _get_config_class(overridden_type)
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
          arg_config_cls = _get_config_class(arg)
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
              if (config_cls := _get_config_class(arg)) is not None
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
  overrides: dict[str, Any] | None = None,
  default_factory: Callable[[], Any] | None = None,
) -> tuple[Any, FieldInfo]:
  """Create a Pydantic FieldInfo from extracted parameter information.

  Args:
    param_name: Name of the parameter.
    field_type: Type of the parameter.
    default_value: Default value from signature.
    constraints: Extracted constraints (Ge, Le, etc).
    func_name: Optional name of the function for error reporting.
    is_leaf: If True, force the field to be a leaf (skip transformation).
    overrides: Optional dictionary of overrides to apply to the default config.
    default_factory: Optional factory for dataclass fields with default_factory.
  """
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

  # Transform type for nested configs
  transformed_type = transform_type_for_nesting(field_type, is_leaf=is_leaf)

  # If there's an existing FieldInfo, merge it with nonfig's generated field
  # instead of letting it replace defaults and resolved constraints.
  if existing_field_info is not None:
    # Remove existing FieldInfo from leftovers to avoid duplication
    leftovers = tuple(x for x in leftovers if x is not existing_field_info)

  # Re-apply non-constraint metadata (e.g. jaxtyping info)
  if leftovers:
    transformed_type = Annotated[transformed_type, *leftovers]

  # Handle default value
  if default_factory is not None:
    field_info = Field(default_factory=default_factory, **constraint_kwargs)
    return (transformed_type, _merge_field_info(field_info, existing_field_info))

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


@functools.lru_cache(maxsize=256)
def get_type_hints_safe(obj: Any) -> dict[str, Any]:
  """Get type hints with fallback for forward references.

  Note: Cached for performance. The obj must be hashable (functions/classes are).
  """
  try:
    # Unwrap decorators (like jaxtyping, beartype) to get the original function
    # This ensures we get the correct __globals__ for resolving types
    base_obj = inspect.unwrap(obj)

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
      if "Leaf" not in ns:
        ns["Leaf"] = NCLeaf
      if "Overrides" not in ns:
        ns["Overrides"] = NCOverrides

    # Use base_obj for get_type_hints to get original annotations
    return get_type_hints(base_obj, globalns=ns, include_extras=True)
  except Exception:
    # Fallback to annotations without resolution
    return getattr(obj, "__annotations__", {})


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


@functools.lru_cache(maxsize=256)
def _resolve_generic_bindings(cls: type[Any]) -> dict[Any, Any]:
  """Resolve TypeVars along every actual inheritance edge."""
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
          if (get_origin(candidate) or candidate) is base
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


def _typing_namespaces(owner: type[Any]) -> tuple[dict[str, Any], dict[str, Any]]:
  module = sys.modules.get(owner.__module__)
  globalns = dict(vars(module)) if module is not None else {}
  from nonfig.typedefs import Hyper, Leaf, Overrides

  globalns.setdefault("Hyper", Hyper)
  globalns.setdefault("Leaf", Leaf)
  globalns.setdefault("Overrides", Overrides)
  localns = dict(vars(owner))
  localns.setdefault(owner.__name__, owner)
  localns.update({
    getattr(param, "__name__", str(param)): param for param in _class_type_params(owner)
  })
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
  except Exception as error:
    annotations = getattr(obj, "__annotations__", {})
    if _class_type_params(owner) and any(
      isinstance(value, str) for value in annotations.values()
    ):
      raise TypeError(
        f"Cannot resolve annotations for generic class {owner.__qualname__}: {error}"
      ) from error
    return annotations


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
  params: dict[str, tuple[Any, FieldInfo]] = {}
  bindings = _resolve_generic_bindings(cls)
  hints: dict[str, Any] = {}
  for owner in reversed(cls.mro()):
    if owner is object or not inspect.get_annotations(owner, eval_str=False):
      continue
    hints.update(_owner_type_hints(owner, owner))

  for field in dataclasses.fields(cls):
    # Skip non-init fields
    if not field.init:
      continue

    field_type = _substitute_typevars(hints.get(field.name, field.type), bindings)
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
    if not is_hyper and _get_config_class(field_type):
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
