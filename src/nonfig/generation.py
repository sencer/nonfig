"""The ``@configurable`` decorator and ``wrap_external`` helper.

This module contains the core decoration logic that generates
``MakeableModel`` Config classes for user-defined classes, dataclasses,
and functions.
"""

# pyright: reportAttributeAccessIssue=false, reportPrivateUsage=false, reportUnknownVariableType=false
# pyright: reportCallIssue=false, reportArgumentType=false, reportFunctionMemberAccess=false

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import dataclasses
import inspect
import threading
from typing import (
  TYPE_CHECKING,
  Annotated,
  Any,
  cast,
  overload,
)

from pydantic import ConfigDict, PydanticUserError, TypeAdapter, create_model
from pydantic_core import PydanticUndefined

from nonfig.extraction import (
  _get_config_class_for_type,
  extract_class_params,
  extract_function_hyper_params,
)
from nonfig.models import (
  BoundFunction,
  DefaultSentinel,
  MakeableModel,
  _active_make_path,
  _stale_dataclass_fields,
  calculate_class_make_fields,
  check_target_freshness_fast,
  recursive_make,
)

if TYPE_CHECKING:
  from pydantic.fields import FieldInfo

  from nonfig.typedefs import Configurable, ConfigurableFunc

__all__ = ["configurable", "wrap_external"]

# Lock for thread-safe decoration
_decoration_lock = threading.RLock()

# Names reserved by nonfig on the Config class
_NONFIG_RESERVED_NAMES = {
  "make",
  "_make_impl",
  "_is_always_leaf",
  "_maybe_nested_fields",
  "_nc_meta",
  "func",
  "args",
  "keywords",
  "__wrapped__",
  "copy",
}


# Reserved Pydantic/BaseModel field names: derived from MakeableModel's public attributes
# (excluding names already reserved by nonfig above). This automatically covers any
# attrs added by new Pydantic versions and explicitly protects model_copy,
# model_json_schema, model_extra, and model_dump. model_name is valid.
def _derive_pydantic_reserved() -> frozenset[str]:
  from nonfig.models import MakeableModel

  return frozenset(
    name
    for name in dir(MakeableModel)
    if not name.startswith("__") and name not in _NONFIG_RESERVED_NAMES
  )


_RESERVED_PYDANTIC_NAMES: frozenset[str] = _derive_pydantic_reserved()

_ALL_RESERVED_NAMES = _RESERVED_PYDANTIC_NAMES | _NONFIG_RESERVED_NAMES


def _reject_configured_positional_only(
  target: type[Any] | Callable[..., Any], field_names: set[str]
) -> None:
  positional_only = [
    name
    for name, param in inspect.signature(target).parameters.items()
    if param.kind == inspect.Parameter.POSITIONAL_ONLY and name in field_names
  ]
  if positional_only:
    names = ", ".join(positional_only)
    target_name = getattr(target, "__name__", type(target).__name__)
    raise ValueError(
      f"Cannot configure '{target_name}' because positional-only parameters "
      + f"cannot be Config fields: {names}. Use a wrapper that accepts them by keyword."
    )


def _validate_static_defaults(params: dict[str, tuple[Any, FieldInfo]]) -> None:
  """Validate and coerce declared defaults once, when the Config is created."""
  adapter_config = ConfigDict(arbitrary_types_allowed=True)
  for annotation, field_info in params.values():
    if field_info.default is PydanticUndefined:
      continue
    try:
      try:
        adapter = TypeAdapter(Annotated[annotation, field_info], config=adapter_config)
      except PydanticUserError as error:
        if error.code != "type-adapter-config-unused":
          raise
        adapter = TypeAdapter(Annotated[annotation, field_info])
      field_info.default = adapter.validate_python(field_info.default)
    except PydanticUserError as error:
      if error.code != "class-not-fully-defined":
        raise


def _has_current_config(cls: type[Any]) -> bool:
  config_attr = cls.__dict__.get("Config")
  return (
    isinstance(config_attr, type)
    and issubclass(config_attr, MakeableModel)
    and getattr(cast("Any", config_attr), "__nonfig_target_init__", None)
    is cls.__init__
  )


def _to_pascal_case(name: str) -> str:
  """Convert snake_case or other naming to PascalCase.

  Examples:
    my_func -> MyFunc
    _private -> _Private
    __dunder -> __Dunder
    CallableObj -> CallableObj
  """
  # Preserve leading underscores
  stripped = name.lstrip("_")
  leading_underscores = "_" * (len(name) - len(stripped))

  # PascalCase the rest, preserving existing uppercase (e.g., URL -> URL, myFunc -> MyFunc)
  pascal = "".join(w[:1].upper() + w[1:] for w in stripped.split("_") if w)

  return leading_underscores + pascal


def _get_type_params(cls: type[Any]) -> tuple[Any, ...] | None:
  """Get type parameters from a class (PEP 695 or Generic[T] style).

  Args:
    cls: The class to check for type parameters.

  Returns:
    Tuple of type parameters if class is generic, None otherwise.
  """
  from typing import Generic, get_args, get_origin

  # PEP 695 style: class Foo[T]
  type_params = cls.__dict__.get("__type_params__")
  if type_params:
    return type_params

  # Generic[T] style: class Foo(Generic[T])
  for base in cls.__dict__.get("__orig_bases__", ()):
    if get_origin(base) is Generic:
      args = get_args(base)
      if args:
        return args

  return None


# Note on Overlapping Overloads:
# type[T] is a subtype of Callable[..., T] because classes are callable.
# This causes pyright to warn about overlapping overloads. However, pyright
# correctly resolves which overload to use: type[T] matches classes,
# Callable[P, T] matches functions. The ignore comment is safe because:
# 1. The more specific overload (type[T]) is listed first
# 2. Runtime correctly dispatches via isinstance(target, type)
# 3. Pyright uses the correct overload for both classes and functions


# Overload for classes: captures __init__ signature via ParamSpec
@overload
def configurable[T, **P](target: type[T]) -> Configurable[T, P, T]: ...  # pyright: ignore[reportOverlappingOverload]


# Overload for functions: returns a Phantom Class type to enable .Type access
@overload
def configurable[T, **P](target: Callable[P, T]) -> type[ConfigurableFunc[P, T]]: ...


# Fallback overload for edge cases
@overload
def configurable(target: Callable[..., Any]) -> Callable[..., Any]: ...


def configurable[T](
  target: type[T] | Callable[..., Any],
  *,
  overrides: dict[str, Any] | None = None,
) -> type[T] | Callable[..., Any]:
  """
  Make a class or function configurable.

  For classes/dataclasses:
      - Creates a Config class as target.Config
      - Config.make() returns an instance of the class
      - The original class can still be instantiated directly

  For functions:
      - Separates Hyper-annotated args from regular args
      - Hyper args become Config fields
      - Regular args remain call-time arguments
      - Config.make() returns a callable with Hyper args bound

  Examples:
    ```python
    @configurable
    @dataclass
    class Model:
      learning_rate: Hyper[float, Ge[0], Le[1]] = 0.01
      num_layers: Hyper[int, Ge[1]] = 3

    config = Model.Config(learning_rate=0.001)
    model = config.make()

    @configurable
    def train(
      data: Dataset,  # Call-time arg
      epochs: Hyper[int, Ge[1]] = 10,  # Config arg
    ) -> Metrics:
      ...

    config = train.Config(epochs=20)
    trainer = config.make()  # Returns callable
    result = trainer(my_dataset)  # Calls train(my_dataset, epochs=20)
    ```
  """
  if isinstance(target, type):
    return _configurable_class(target, overrides=overrides)
  if callable(target):
    return _configurable_function(target, overrides=overrides)
  raise TypeError(
    f"@configurable requires a class or function, got {type(target).__name__}: {target!r}"
  )


@overload
def wrap_external[T](  # pyright: ignore[reportOverlappingOverload]
  target: type[T],
  *,
  overrides: dict[str, Any] | None = None,
  runtime_args: Iterable[str] | None = None,
) -> type[MakeableModel[T]]: ...


@overload
def wrap_external[T, **P](
  target: Callable[P, T],
  *,
  overrides: dict[str, Any] | None = None,
  runtime_args: Iterable[str] | None = None,
) -> type[MakeableModel[Callable[P, T]]]: ...


def wrap_external(
  target: type[Any] | Callable[..., Any],
  *,
  overrides: dict[str, Any] | None = None,
  runtime_args: Iterable[str] | None = None,
) -> type[MakeableModel[Any]]:
  """
  Wrap an external class or function to make it configurable without modification.

  Unlike ``@configurable`` (which only extracts ``Hyper``-annotated
  parameters), ``wrap_external`` extracts every supported parameter in the
  target's signature by default. For function targets, names listed in
  ``runtime_args`` are left as call-time arguments instead. This is intended
  for library code that you cannot (or don't want to) modify.

  Returns a Config class (``MakeableModel`` subclass) whose ``make()``
  instantiates the original target.

  Args:
    target: The class or function to wrap.
    overrides: Optional mapping of parameter names to replacement types.
               Use this to add ``Hyper`` constraints or substitute nested
               Config types that the automatic extraction cannot infer.
    runtime_args: Optional iterable of function parameter names to leave out
                  of the Config and pass when the made callable is invoked.
                  Only valid for function targets.

  Raises:
    ValueError: If the target contains positional-only parameters.
    TypeError: If *target* is not a class or callable.

  Example:
    ```python
    from sklearn.cluster import KMeans
    KMeansConfig = wrap_external(KMeans)

    @configurable
    @dataclass
    class ExperimentConfig:
      clusterer: KMeansConfig = DEFAULT

    config = ExperimentConfig(clusterer=KMeansConfig(n_clusters=8))
    experiment = config.make()
    ```
  """
  target_name = getattr(target, "__name__", type(target).__name__)
  runtime_arg_names = _normalize_runtime_args(runtime_args, target_name)
  if isinstance(target, type):
    if runtime_arg_names:
      raise ValueError(
        f"runtime_args is only supported for function targets; '{target_name}' is a class."
      )

    # Check for positional-only arguments which we cannot support as keyword-only fields
    sig = inspect.signature(target)
    if any(
      p.kind == inspect.Parameter.POSITIONAL_ONLY for p in sig.parameters.values()
    ):
      raise ValueError(
        f"Cannot wrap '{target_name}' because it contains positional-only parameters. "
        + "Please provide a wrapper function that accepts these parameters as regular arguments "
        + "and passes them positionally to the target."
      )

    unresolved_defaults: dict[str, tuple[str, ...]] = {}
    params = extract_class_params(target, unresolved_defaults)
    if overrides:
      _apply_wrap_overrides(target, params, overrides)
    return cast(
      "type[MakeableModel[Any]]",
      _create_class_config(target, params, unresolved_defaults=unresolved_defaults),
    )

  if callable(target):
    # Check for positional-only arguments which we cannot support as keyword-only fields
    sig = inspect.signature(target)
    _validate_runtime_args(target_name, sig, runtime_arg_names)

    positional_only_config_args = [
      name
      for name, p in sig.parameters.items()
      if p.kind == inspect.Parameter.POSITIONAL_ONLY and name not in runtime_arg_names
    ]
    if positional_only_config_args:
      raise ValueError(
        f"Cannot wrap '{target_name}' because it contains positional-only parameters. "
        + "Please provide a wrapper function that accepts these parameters as regular arguments "
        + "and passes them positionally to the target, or include them in runtime_args."
      )

    params = extract_function_hyper_params(
      target, all_params=True, exclude=runtime_arg_names
    )
    if overrides:
      runtime_overrides = runtime_arg_names & set(overrides)
      if runtime_overrides:
        names = ", ".join(sorted(runtime_overrides))
        raise ValueError(
          f"Cannot override runtime argument(s) for '{target_name}': {names}"
        )
      _apply_wrap_overrides(target, params, overrides)
    return cast("type[MakeableModel[Any]]", _create_function_config(target, params))

  raise TypeError(
    f"wrap_external requires a class or function, got {type(target).__name__}: {target!r}"
  )


def _normalize_runtime_args(
  runtime_args: Iterable[str] | None, target_name: str
) -> set[str]:
  """Normalize and validate the runtime_args option."""
  if runtime_args is None:
    return set()
  if isinstance(runtime_args, str | bytes):
    raise TypeError(
      f"runtime_args for '{target_name}' must be an iterable of parameter names, not a string."
    )

  names = set(cast("Iterable[Any]", runtime_args))
  invalid = [name for name in names if not isinstance(name, str)]
  if invalid:
    raise TypeError(
      f"runtime_args for '{target_name}' must contain only strings, got {invalid[0]!r}."
    )
  return names


def _validate_runtime_args(
  target_name: str, sig: inspect.Signature, runtime_args: set[str]
) -> None:
  """Validate that runtime_args names are real function parameters."""
  if not runtime_args:
    return

  valid_names = {
    name
    for name, param in sig.parameters.items()
    if param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
  }
  unknown = runtime_args - valid_names
  if unknown:
    names = ", ".join(sorted(unknown))
    raise ValueError(
      f"runtime_args for '{target_name}' contains unknown parameter(s): {names}"
    )


def _resolve_base_type(current_type: Any) -> Any:
  """Resolve the real base class from Annotated or Union types."""
  from types import UnionType
  from typing import Annotated, Union, get_args, get_origin

  base_type = current_type
  if get_origin(base_type) is Annotated:
    base_type = get_args(base_type)[0]

  if get_origin(base_type) in (Union, UnionType):
    for arg in get_args(base_type):
      from nonfig.models import MakeableModel

      if isinstance(arg, type) and not issubclass(arg, MakeableModel):
        return arg
  return base_type


def _is_type_like(v: Any) -> bool:
  """Check if a value looks like a type or specialization."""
  from types import UnionType
  from typing import get_origin

  from nonfig.extraction import has_hyper_marker

  if (
    isinstance(v, type | UnionType) or get_origin(v) is not None or has_hyper_marker(v)
  ):
    return True
  if hasattr(v, "Config"):
    # Could be a configurable class (type) or an @configurable function
    return True
  if isinstance(v, list | tuple) and v:
    # A non-empty list/tuple where ALL elements look like types
    return all(_is_type_like(item) for item in v)
  return False


def _mapping_value_type(type_ann: Any) -> Any | None:
  """Return the value type for a mapping annotation, if this is one."""
  from collections.abc import Mapping
  from typing import get_args, get_origin

  from nonfig.extraction import unwrap_hyper

  inner_type, _, _, _ = unwrap_hyper(type_ann)
  origin = get_origin(inner_type)
  if not isinstance(origin, type) or not issubclass(origin, Mapping):
    return None

  args = get_args(inner_type)
  if len(args) != 2:
    return Any
  return args[1]


def _coerce_mapping_override(
  name: str,
  override_val: Mapping[Any, Any],
  current_type: Any,
) -> dict[Any, Any] | None:
  """Coerce mapping specialization values into concrete defaults.

  Mapping fields use dictionaries as their value defaults, so a dict override for
  a mapping field should not be interpreted as recursive specialization of the
  mapping container itself. Values may still be configurable classes or nested
  specialization dictionaries for the mapping's value type.
  """
  value_type = _mapping_value_type(current_type)
  if value_type is None:
    return None

  from nonfig.extraction import _get_config_class, _instantiate_default_config

  coerced: dict[Any, Any] = {}
  for key, value in override_val.items():
    resolved_value = value
    if isinstance(value, dict):
      base_value_type = _resolve_base_type(value_type)
      if hasattr(base_value_type, "__class_getitem__"):
        resolved_value = base_value_type[value]

    config_cls = _get_config_class(resolved_value)
    if config_cls is not None and _is_type_like(resolved_value):
      resolved_value = _instantiate_default_config(config_cls, f"{name}[{key!r}]")

    coerced[key] = resolved_value

  return coerced


def _handle_type_override(
  name: str,
  resolved_type: Any,
  current_type: Any,
  default: Any,
  target_name: str,
) -> tuple[Any, FieldInfo]:
  """Process a type-level parameter override."""
  from nonfig.extraction import _get_config_class, create_field_info, unwrap_hyper
  from nonfig.models import DefaultSentinel

  inner_type, constraints, new_is_leaf, ext_overrides = unwrap_hyper(resolved_type)

  # Preserve original is_leaf/constraints/overrides if not provided by the new type
  _, orig_constraints, orig_is_leaf, orig_ext_overrides = unwrap_hyper(current_type)
  final_is_leaf = new_is_leaf or orig_is_leaf
  final_constraints = constraints or orig_constraints
  final_overrides = ext_overrides or orig_ext_overrides

  # If the new type is a single configurable class, we should use DEFAULT as the new default
  # so it gets auto-instantiated, UNLESS it's a Leaf.
  # We check both the new type and the original field for Leaf status.
  new_default = default
  if (
    not final_is_leaf
    and _is_type_like(inner_type)
    and _get_config_class(inner_type) is not None
  ):
    new_default = DefaultSentinel()
  elif final_is_leaf:
    # For Leaf fields, the specialized type itself is the new default value
    new_default = inner_type

  return create_field_info(
    name,
    inner_type,
    new_default,
    final_constraints,
    target_name,
    is_leaf=final_is_leaf,
    overrides=final_overrides,
  )


def _handle_param_override(
  name: str,
  override_val: Any,
  current_type: Any,
  default: Any,
  target_name: str,
) -> tuple[Any, FieldInfo]:
  """Process a single parameter override (type or value)."""

  from nonfig.extraction import create_field_info, unwrap_hyper

  resolved_type = override_val

  # Support recursive dict specialization: {"manager": {"strategies": ...}}
  if isinstance(override_val, dict):
    mapping_override = _coerce_mapping_override(
      name, cast("Mapping[Any, Any]", override_val), current_type
    )
    if mapping_override is not None:
      resolved_type = mapping_override
    else:
      base_type = _resolve_base_type(current_type)
      if hasattr(base_type, "__class_getitem__"):
        resolved_type = base_type[override_val]
      else:
        # If it doesn't support brackets, we can't specialize it
        raise TypeError(
          f"Cannot specialize parameter '{name}' with a dictionary because its type "
          + f"'{getattr(base_type, '__name__', str(base_type))}' is not configurable or does not support brackets."
        )

  # Pydantic uses PydanticUndefined for required fields
  if default is PydanticUndefined:
    default = inspect.Parameter.empty

  # Distinguish between type overrides and value overrides

  is_type_override = _is_type_like(resolved_type)

  if is_type_override:
    return _handle_type_override(
      name, resolved_type, current_type, default, target_name
    )

  # Value override: keep existing type, change default
  inner_type, constraints, is_leaf, ext_overrides = unwrap_hyper(current_type)
  return create_field_info(
    name,
    inner_type,
    resolved_type,  # The value from the dict becomes the new default
    constraints,
    target_name,
    is_leaf=is_leaf,
    overrides=ext_overrides,
  )


def _handle_kwargs_override(
  name: str,
  override_val: Any,
  target_name: str,
) -> tuple[Any, FieldInfo]:
  """Process a single **kwargs parameter override."""
  from nonfig.extraction import create_field_info, unwrap_hyper

  try:
    inner_type, constraints, is_leaf, ext_overrides = unwrap_hyper(override_val)
  except Exception as e:
    raise TypeError(
      f"Invalid type override for parameter '{name}': {override_val!r}. "
      + "Expected a type or Hyper[T] annotation."
    ) from e

  return create_field_info(
    name,
    inner_type,
    inspect.Parameter.empty,
    constraints,
    target_name,
    is_leaf=is_leaf,
    overrides=ext_overrides,
  )


def _apply_wrap_overrides(
  target: Any,
  params: dict[str, tuple[Any, FieldInfo]],
  overrides: dict[str, Any],
) -> None:
  """Apply parameter overrides to extracted parameters."""
  target_name = getattr(target, "__name__", type(target).__name__)
  sig = inspect.signature(target)
  has_kwargs = any(
    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
  )

  for name, override_val in overrides.items():
    if name in params:
      current_type, field_info = params[name]
      params[name] = _handle_param_override(
        name, override_val, current_type, field_info.default, target_name
      )
    elif has_kwargs:
      params[name] = _handle_kwargs_override(name, override_val, target_name)
    else:
      raise ValueError(
        f"Cannot override parameter '{name}' for '{target_name}' because it is not in the signature and the target does not accept **kwargs."
      )


def _configurable_class[T](
  cls: type[T], *, overrides: dict[str, Any] | None = None
) -> type[T]:
  """Apply configurable to a class or dataclass."""
  # Fast path: check if THIS class has its OWN Config (not inherited)
  if not overrides and _has_current_config(cls):
    return cls

  with _decoration_lock:
    # Double-check after acquiring lock - check cls.__dict__ to avoid inherited Config
    if not overrides and _has_current_config(cls):
      return cls

    # Extract parameters
    unresolved_defaults: dict[str, tuple[str, ...]] = {}
    params = extract_class_params(cls, unresolved_defaults)
    _reject_configured_positional_only(cls, set(params))

    # Apply overrides if present
    if overrides:
      _apply_wrap_overrides(cls, params, overrides)

    # Create the Config class (includes validation hook if present)
    config_cls = _create_class_config(
      cls,
      params,
      unresolved_defaults=unresolved_defaults,
    )
    config_cls.__nonfig_target_init__ = cls.__init__

    if not overrides:
      # Attach to the original class
      cls.Config = config_cls
      _get_config_class_for_type.cache_clear()

      # Add specialization support via brackets: Client[module: Sub]
      # Capture the original __class_getitem__ before we overwrite it.
      # This handles the case where the class defines its OWN __class_getitem__
      # (e.g. a custom one in the class body). super() can only see *inherited*
      # methods, so it would miss a method living in cls.__dict__ itself.
      original_cgi = cls.__dict__.get("__class_getitem__")

      def _specialize_class(cls_arg: type[Any], overrides_arg: Any) -> Any:
        if not isinstance(overrides_arg, dict):
          # Fallback for standard generics: Client[T]
          # 1. If the class had its own __class_getitem__ before we overwrote it, use it.
          if original_cgi is not None:
            if isinstance(original_cgi, classmethod):
              # Access the underlying function safely. We cast to Any to bypass
              # reportUnknownMemberType since __func__ on classmethod is often opaque to static checkers.
              fn = cast("Any", original_cgi).__func__
              return fn(cls_arg, overrides_arg)
            # It's already a direct callable
            return original_cgi(cls_arg, overrides_arg)
          # 2. Otherwise delegate to the inherited one via super() (e.g. Generic.__class_getitem__).
          s = cast("Any", super(cls, cls_arg))
          if hasattr(s, "__class_getitem__"):
            return s.__class_getitem__(overrides_arg)
          raise TypeError(
            f"Specialization requires a dictionary of overrides, got {type(overrides_arg).__name__}"
          )

        # Create a new subclass that inherits from the original
        # We don't need to define any new methods, just make it configurable with overrides
        class Specialized(cls_arg):
          __nonfig_specialized__ = True

        Specialized.__name__ = f"{cls_arg.__name__}_Spec"
        Specialized.__module__ = cls_arg.__module__

        # Apply configurable with overrides
        return configurable(Specialized, overrides=overrides_arg)

      # Use setattr because __class_getitem__ is special
      setattr(cls, "__class_getitem__", classmethod(_specialize_class))

      # Inject __init_subclass__ for recursive configurability
      # This ensures subclasses are also marked as configurable
      _inject_init_subclass(cls)
    else:
      # For specialized classes, we only return the class with Config attached to it
      # but we don't want to inject __init_subclass__ again or add brackets to it
      # (though they will have them via inheritance)
      cls.Config = config_cls
      _get_config_class_for_type.cache_clear()

    return cls


def _inject_init_subclass(cls: type[Any]) -> None:
  """Inject a custom __init_subclass__ to recursively configure subclasses."""
  # Check if __init_subclass__ is already defined on THIS class
  original = cls.__dict__.get("__init_subclass__")

  def auto_config_init_subclass(sub_cls: type[Any], **kwargs: Any) -> None:
    # 1. Call the original __init_subclass__ (maintain MRO chain)
    if original:
      # If original was a classmethod (which it effectively is), unwrap it
      if isinstance(original, classmethod):
        cast("Any", original).__func__(sub_cls, **kwargs)
      else:
        # Static method or raw function
        original(sub_cls, **kwargs)
    else:
      # Call super().__init_subclass__ explicitly
      # We use super(cls, sub_cls) to skip 'cls' and go to the next in MRO
      # using cast(Any, ...) to avoid "Type of super_cls is unknown"
      super_cls = cast("Any", super(cls, sub_cls))
      if hasattr(super_cls, "__init_subclass__"):
        super_cls.__init_subclass__(**kwargs)

    # A dataclass base makes an empty/method-only child look like a dataclass.
    # It is safe to configure it immediately; a child declaring fields still
    # needs @dataclass to build its own field table.
    if (
      dataclasses.is_dataclass(sub_cls)
      and "__dataclass_fields__" not in sub_cls.__dict__
      and _stale_dataclass_fields(sub_cls)
    ):
      return

    _configurable_class(sub_cls)

  # Attach as a classmethod
  # Explicitly use setattr because __init_subclass__ type is special and direct assignment fails type check
  setattr(cls, "__init_subclass__", classmethod(auto_config_init_subclass))


def _rebuild_model_namespace(config_cls: type[Any], target: Any) -> None:
  try:
    import sys

    import nonfig.constraints as nc_constraints
    import nonfig.search as nc_search
    from nonfig.typedefs import (
      Hyper as NCHyper,
      Leaf as NCLeaf,
      Overrides as NCOverrides,
    )

    ns: dict[str, Any] = {
      "Hyper": NCHyper,
      "Leaf": NCLeaf,
      "Overrides": NCOverrides,
    }
    for name in dir(nc_constraints):
      if not name.startswith("_"):
        ns[name] = getattr(nc_constraints, name)
    for name in dir(nc_search):
      if not name.startswith("_"):
        ns[name] = getattr(nc_search, name)
    target_mod = getattr(target, "__module__", None)
    if target_mod and target_mod in sys.modules:
      ns.update(vars(sys.modules[target_mod]))
    target_globals = getattr(target, "__globals__", None)
    if isinstance(target_globals, dict):
      ns.update(cast("dict[str, Any]", target_globals))

    config_cls.model_rebuild(_types_namespace=ns, raise_errors=False)
  except Exception:  # noqa: BLE001, S110
    pass


def _create_class_config[T](
  cls: type[T],
  params: dict[str, tuple[Any, FieldInfo]],
  *,
  unresolved_defaults: dict[str, tuple[str, ...]] | None = None,
) -> type[MakeableModel[T]]:
  """Create a Config class for a target class."""
  # Check for reserved names
  for name in params:
    if name in _ALL_RESERVED_NAMES:
      source = "Pydantic" if name in _RESERVED_PYDANTIC_NAMES else "nonfig"
      raise ValueError(
        f"Parameter '{name}' is reserved by {source} and cannot be used as a Config field. Please rename this parameter in your __init__ or dataclass."
      )
  _validate_static_defaults(params)

  # Check for __config_validate__ hook and create validator if present
  validators: dict[str, Any] = {}
  validate_hook = getattr(cls, "__config_validate__", None)
  if validate_hook is not None and callable(validate_hook):
    from pydantic import model_validator

    @model_validator(mode="after")
    def _config_validate(self: MakeableModel[T]) -> MakeableModel[T]:
      return cast("MakeableModel[T]", validate_hook(self))

    validators["_config_validate"] = _config_validate

  # Use MakeableModel directly so inherited Config fields are included only
  # through explicit **kwargs propagation during extraction.
  config_cls = cast(
    "type[MakeableModel[T]]",
    create_model(
      f"{cls.__name__}Config",
      __base__=MakeableModel,
      __validators__=validators,
      **params,
    ),
  )
  config_cls.__nonfig_target__ = cls
  config_cls.__nonfig_target_init__ = getattr(cls, "__init__", None)
  _rebuild_model_namespace(config_cls, cls)

  if unresolved_defaults:
    original_init = config_cls.__init__
    unresolved = dict(unresolved_defaults)

    def unresolved_error(fields: dict[str, tuple[str, ...]]) -> TypeError:
      if len(fields) == 1:
        type_params = next(iter(fields.values()))
        details = ", ".join(type_params)
      else:
        details = ", ".join(
          f"{name} ({', '.join(type_params)})" for name, type_params in fields.items()
        )
      return TypeError(
        f"{cls.__name__}.Config cannot resolve DEFAULT until generic "
        + f"parameters are bound: {details}"
      )

    def guarded_init(self: Any, **data: Any) -> None:
      missing = {
        name: type_params
        for name, type_params in unresolved.items()
        if name not in data or isinstance(data[name], DefaultSentinel)
      }
      if missing:
        raise unresolved_error(missing)
      original_init(self, **data)

    config_cls.__init__ = guarded_init
    config_cls.__nonfig_unresolved_defaults__ = unresolved

  # Propagate docstring
  if cls.__doc__:
    config_cls.__doc__ = f"Configuration for {cls.__name__}.\n\n{cls.__doc__}"

  # Propagate type parameters for generic classes (PEP 695 or Generic[T] style)
  type_params = _get_type_params(cls)
  if type_params:
    config_cls.__type_params__ = type_params

  # Pre-calculate which fields could be nested
  maybe_nested = calculate_class_make_fields(config_cls)
  is_leaf = not maybe_nested
  config_cls._maybe_nested_fields = maybe_nested
  config_cls._is_always_leaf = is_leaf

  # Add the make method directly
  make_method = _create_class_make_method(
    cls, config_cls, is_leaf=is_leaf, maybe_nested=maybe_nested
  )
  if unresolved_defaults:
    unresolved = dict(unresolved_defaults)

    def guarded_make(self: MakeableModel[T]) -> T:
      remaining = {
        name: type_params
        for name, type_params in unresolved.items()
        if name not in self.__dict__ or isinstance(self.__dict__[name], DefaultSentinel)
      }
      if remaining:
        raise unresolved_error(remaining)
      return make_method(self)

    config_cls.make = guarded_make
  else:
    config_cls.make = make_method

  return config_cls


def _create_class_make_method[T](
  cls: type[T],
  config_cls: type[MakeableModel[T]],
  is_leaf: bool = False,
  maybe_nested: set[str] | None = None,
) -> Callable[[MakeableModel[T]], T]:
  """Create the make() method for a class Config."""
  expected_init = cls.__init__

  if is_leaf:

    def make_leaf(self: MakeableModel[T]) -> T:
      config_type = type(self)
      if cls.__init__ is not expected_init or config_type is not config_cls:
        check_target_freshness_fast(config_type)
      path = _active_make_path.get()
      obj_id = id(self)
      if obj_id in path:
        type_name = type(self).__name__
        raise RecursionError(f"Circular reference detected in config: {type_name}")
      token = _active_make_path.set((*path, obj_id))
      try:
        return cls(**self.__dict__)
      finally:
        _active_make_path.reset(token)

    return make_leaf

  nested_names = tuple(maybe_nested or set())

  def make_nested(self: MakeableModel[T]) -> T:
    config_type = type(self)
    if cls.__init__ is not expected_init or config_type is not config_cls:
      check_target_freshness_fast(config_type)
    path = _active_make_path.get()
    obj_id = id(self)
    if obj_id in path:
      type_name = type(self).__name__
      raise RecursionError(f"Circular reference detected in config: {type_name}")
    token = _active_make_path.set((*path, obj_id))
    try:
      data = self.__dict__
      updates: dict[str, Any] = {}
      for name in nested_names:
        val = data[name]
        # Fast path: direct .make() call for the common nested-config case,
        # avoiding recursive_make's isinstance fast-path checks and call overhead.
        if isinstance(val, MakeableModel):
          made = val.make()
        elif val is None or not isinstance(val, int | float | str | bool):
          made = recursive_make(val)
        else:
          made = val
        if made is not val:
          updates[name] = made

      if not updates:
        return cls(**data)

      return cls(**(data | updates))
    finally:
      _active_make_path.reset(token)

  return make_nested


def _configurable_function(
  func: Callable[..., Any], *, overrides: dict[str, Any] | None = None
) -> Callable[..., Any]:
  """Apply configurable to a function."""
  if not overrides and hasattr(func, "Config"):
    return func

  with _decoration_lock:
    if not overrides and hasattr(func, "Config"):
      return func

    sig = inspect.signature(func)
    params_keys = list(sig.parameters.keys())
    skip_first = bool(params_keys and params_keys[0] in ("self", "cls"))

    hyper_params = extract_function_hyper_params(func, skip_first=skip_first)
    _reject_configured_positional_only(func, set(hyper_params))

    if overrides:
      _apply_wrap_overrides(func, hyper_params, overrides)

    config_cls = _create_function_config(func, hyper_params)
    type_proxy = _create_type_proxy(func, config_cls)

    func.Config = config_cls
    func.Type = type_proxy
    _get_config_class_for_type.cache_clear()

    if not overrides:
      for name, (_, field_info) in hyper_params.items():
        if (
          field_info.default is not None
          and field_info.default is not ...
          and field_info.default is not PydanticUndefined
        ):
          setattr(func, name, field_info.default)

    return func


def _create_function_config(
  func: Callable[..., Any],
  params: dict[str, tuple[Any, FieldInfo]],
) -> type[MakeableModel[Callable[..., Any]]]:
  """Create a Config class for a function."""
  func_name = getattr(func, "__name__", type(func).__name__)

  for name in params:
    if name in _ALL_RESERVED_NAMES:
      source = "Pydantic" if name in _RESERVED_PYDANTIC_NAMES else "nonfig"
      raise ValueError(
        f"Parameter '{name}' is reserved by {source} and cannot be used as a Config field. Please rename this parameter in function '{func_name}'."
      )
  _validate_static_defaults(params)

  return_type = Callable[..., Any]
  config_name = _to_pascal_case(func_name) + "Config"

  config_cls = cast(
    "type[MakeableModel[Callable[..., Any]]]",
    create_model(
      config_name,
      __base__=MakeableModel[return_type],
      **params,
    ),
  )
  config_cls.__nonfig_target__ = func
  config_cls.__nonfig_target_init__ = getattr(func, "__init__", None)
  _rebuild_model_namespace(config_cls, func)

  if func.__doc__:
    config_cls.__doc__ = f"Configuration for {func.__name__}.\n\n{func.__doc__}"

  maybe_nested = calculate_class_make_fields(config_cls)
  is_leaf = not maybe_nested
  config_cls._maybe_nested_fields = maybe_nested
  config_cls._is_always_leaf = is_leaf

  config_cls.make = _create_function_make_method(
    func, is_leaf=is_leaf, maybe_nested=maybe_nested
  )

  return config_cls


def _create_function_make_method(
  func: Callable[..., Any],
  is_leaf: bool = False,
  maybe_nested: set[str] | None = None,
) -> Callable[[MakeableModel[Any]], BoundFunction[Any, Any]]:
  """Create the make() method for a function Config."""
  if is_leaf:

    def make_leaf(self: MakeableModel[Any]) -> BoundFunction[Any, Any]:
      path = _active_make_path.get()
      obj_id = id(self)
      if obj_id in path:
        type_name = type(self).__name__
        raise RecursionError(f"Circular reference detected in config: {type_name}")
      token = _active_make_path.set((*path, obj_id))
      try:
        return BoundFunction(func, **self.__dict__)
      finally:
        _active_make_path.reset(token)

    return make_leaf

  nested_names = tuple(maybe_nested or set())

  def make_nested(self: MakeableModel[Any]) -> BoundFunction[Any, Any]:
    path = _active_make_path.get()
    obj_id = id(self)
    if obj_id in path:
      type_name = type(self).__name__
      raise RecursionError(f"Circular reference detected in config: {type_name}")
    token = _active_make_path.set((*path, obj_id))
    try:
      data = self.__dict__
      updates: dict[str, Any] = {}
      for name in nested_names:
        val = data[name]
        # Fast path: direct .make() call for the common nested-config case.
        if isinstance(val, MakeableModel):
          made = val.make()
        elif val is None or not isinstance(val, int | float | str | bool):
          made = recursive_make(val)
        else:
          made = val
        if made is not val:
          updates[name] = made

      if not updates:
        return BoundFunction(func, **data)

      return BoundFunction(func, **(data | updates))
    finally:
      _active_make_path.reset(token)

  return make_nested


def _create_type_proxy(
  func: Callable[..., Any],
  config_cls: type[MakeableModel[Any]],
) -> type:
  """Create a proxy type so that ``fn.Type`` can be used as a type hint.

  When a ``@configurable`` function is used as a nested dependency
  (e.g. ``preprocessor: preprocess.Type = DEFAULT``), the ``.Type``
  attribute provides a class whose ``.Config`` resolves to the
  function's Config class, enabling automatic nesting.
  """

  class _TypeProxy:
    Config = config_cls

    def __class_getitem__(cls, overrides_arg: Any) -> Any:
      if not isinstance(overrides_arg, dict):
        raise TypeError(
          f"Specialization requires a dictionary of overrides, got {type(overrides_arg).__name__}"
        )

      cached_defaults: dict[str, Any] | None = None

      # Create a new function that calls the original but with different Hyper defaults
      def specialized_wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal cached_defaults
        # If it has a Config, it means it was successfully decorated.
        # We want to use the specialized defaults from its Config.
        if cached_defaults is None and hasattr(specialized_wrapper, "Config"):
          config_inst = cast("Any", specialized_wrapper).Config()
          # Get the bound hyperparameters (make() result) to use as defaults
          # But we must avoid calling recursive_make on them here to prevent recursion
          # if any of them are also specialized functions.
          # For a function Config, the bound params are available in .__dict__
          # excluding Pydantic's internal fields.
          cached_defaults = {
            k: v for k, v in config_inst.__dict__.items() if not k.startswith("model_")
          }

        if cached_defaults is not None:
          # Merge defaults with provided kwargs
          # kwargs take precedence over specialized defaults
          final_kwargs = cached_defaults | kwargs
          return func(*args, **final_kwargs)

        # Fallback for during decoration or if Config failed
        return func(*args, **kwargs)

      # Propagate name and doc
      specialized_wrapper.__name__ = f"{func.__name__}_Spec"
      specialized_wrapper.__doc__ = func.__doc__
      specialized_wrapper.__module__ = func.__module__
      specialized_wrapper.__signature__ = inspect.signature(func)
      specialized_wrapper.__wrapped__ = func
      specialized_wrapper.__nonfig_specialized__ = True
      specialized_wrapper.__nonfig_origin__ = getattr(func, "__nonfig_origin__", func)

      # Apply configurable with overrides
      return configurable(specialized_wrapper, overrides=overrides_arg)

  _TypeProxy.__name__ = f"{func.__name__}Type"
  _TypeProxy.__qualname__ = f"{func.__qualname__}.Type"
  return _TypeProxy
