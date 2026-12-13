"""The ``@configurable`` decorator and ``wrap_external`` helper.

This module contains the core decoration logic that generates
``MakeableModel`` Config classes for user-defined classes, dataclasses,
and functions.
"""

# pyright: reportAttributeAccessIssue=false, reportPrivateUsage=false, reportUnknownVariableType=false
# pyright: reportCallIssue=false, reportArgumentType=false, reportFunctionMemberAccess=false

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import copy
import dataclasses
import functools
import inspect
import threading
from typing import (
  TYPE_CHECKING,
  Annotated,
  Any,
  cast,
  overload,
  override,
)

from pydantic import (
  ConfigDict,
  PydanticUserError,
  TypeAdapter,
  ValidationError,
  create_model,
)
from pydantic_core import PydanticUndefined

from nonfig.extraction import (
  annotation_source,
  callable_description,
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

  from nonfig.typedefs import ConfigurableFunc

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
    target_name = _callable_name(target)
    raise ValueError(
      f"Cannot configure '{target_name}' because positional-only parameters "
      + f"cannot be Config fields: {names}. Use a wrapper that accepts them by keyword."
    )


def _reject_reserved_names(params: Iterable[str], where: str) -> None:
  """Reject parameter names that clash with Config (Pydantic or nonfig) attributes."""
  for name in params:
    if name in _ALL_RESERVED_NAMES:
      source = "Pydantic" if name in _RESERVED_PYDANTIC_NAMES else "nonfig"
      raise ValueError(
        f"Parameter '{name}' is reserved by {source} and cannot be used as a "
        + f"Config field. Please rename this parameter in {where}."
      )


def _validate_static_defaults(
  params: dict[str, tuple[Any, FieldInfo]], target_name: str
) -> None:
  """Validate and coerce declared defaults once, when the Config is created.

  Raises:
    ValidationError: Titled ``<target> defaults`` and located at the field.
  """
  adapter_config = ConfigDict(arbitrary_types_allowed=True)
  for name, (annotation, field_info) in params.items():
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
    except ValidationError as error:
      raise ValidationError.from_exception_data(
        f"{target_name} defaults",
        [
          cast("Any", {**detail, "loc": (name, *detail["loc"])})
          for detail in error.errors(include_url=False)
        ],
      ) from None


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


# Overload for classes: the class itself. A decorator cannot add attributes to
# a class in Python's type system, so this keeps the class a class (usable in
# annotations, as a base, with isinstance) and leaves ``.Config`` to the stubs
# that nonfig-stubgen generates for importing modules.
@overload
def configurable[C: type[Any]](target: C) -> C: ...


# Overload for functions: returns a Phantom Class type to enable .Type access
@overload
def configurable[T, **P](target: Callable[P, T]) -> type[ConfigurableFunc[P, T]]: ...


# Fallback overload for edge cases
@overload
def configurable(target: Callable[..., Any]) -> Callable[..., Any]: ...


def configurable[T](
  target: type[T] | Callable[..., Any],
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
    return _configurable_class(target)
  if callable(target):
    return _configurable_function(target)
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
  target_name = _callable_name(target)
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
  from nonfig.extraction import (
    _get_config_class,
    create_field_info,
    is_nested_config_validator,
    unwrap_hyper,
  )
  from nonfig.models import DefaultSentinel

  inner_type, constraints, new_is_leaf, ext_overrides = unwrap_hyper(resolved_type)

  # Preserve original is_leaf/constraints/overrides if not provided by the new type.
  # The validator generated for the old nested type must not survive: the new
  # type gets its own.
  _, orig_constraints, orig_is_leaf, orig_ext_overrides = unwrap_hyper(current_type)
  orig_constraints = tuple(
    item for item in orig_constraints if not is_nested_config_validator(item)
  )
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
  field_info: FieldInfo,
  target_name: str,
) -> tuple[Any, FieldInfo]:
  """Process a single parameter override (type or value)."""
  from pydantic.fields import FieldInfo

  from nonfig.extraction import create_field_info, unwrap_hyper

  default = field_info.default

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

  # Value override: only the default changes. The field keeps its annotation
  # and everything recorded on its FieldInfo (constraints, Hyper marker,
  # description), so a specialized default is validated like the original.
  inner_type, constraints, is_leaf, ext_overrides = unwrap_hyper(current_type)
  _, new_info = create_field_info(
    name,
    inner_type,
    resolved_type,  # The value from the dict becomes the new default
    constraints,
    target_name,
    is_leaf=is_leaf,
    overrides=ext_overrides,
  )
  if new_info.default_factory is not None:
    replacement: dict[str, Any] = {
      "default": PydanticUndefined,
      "default_factory": new_info.default_factory,
    }
  else:
    replacement = {"default": new_info.default, "default_factory": None}
  merged = FieldInfo.merge_field_infos(field_info, **replacement)  # pyright: ignore[reportDeprecated]
  return current_type, merged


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
  target_name = _callable_name(target)
  sig = inspect.signature(target)
  has_kwargs = any(
    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
  )

  for name, override_val in overrides.items():
    if name in params:
      current_type, field_info = params[name]
      params[name] = _handle_param_override(
        name, override_val, current_type, field_info, target_name
      )
    elif has_kwargs:
      params[name] = _handle_kwargs_override(name, override_val, target_name)
    else:
      raise ValueError(
        f"Cannot override parameter '{name}' for '{target_name}' because it is not in the signature and the target does not accept **kwargs."
      )


def _configurable_class[T](
  cls: type[T],
  *,
  overrides: dict[str, Any] | None = None,
  target: type[Any] | None = None,
) -> type[T]:
  """Apply configurable to a class or dataclass.

  ``target`` is the class that ``Config.make()`` constructs. It differs from
  ``cls`` only for specializations, whose Configs build the original class.
  """
  # Fast path: check if THIS class has its OWN Config (not inherited)
  if not overrides and _has_current_config(cls):
    return cls

  with _decoration_lock:
    # Double-check after acquiring lock - check cls.__dict__ to avoid inherited Config
    if not overrides and _has_current_config(cls):
      return cls

    # Direct construction (``Cls()``) resolves DEFAULT like Config.make() does.
    original_init = _install_default_resolution(cls)
    try:
      _attach_class_config(cls, overrides, target)
    except BaseException:
      if original_init is not None:
        cls.__init__ = original_init
      raise
    return cls


def _attach_class_config(
  cls: type[Any], overrides: dict[str, Any] | None, target: type[Any] | None
) -> None:
  """Build ``cls.Config``; plain (non-preset) classes also get ``cls[...]``."""
  unresolved_defaults: dict[str, tuple[str, ...]] = {}
  params = extract_class_params(cls, unresolved_defaults)
  _reject_configured_positional_only(cls, set(params))
  if overrides:
    _apply_wrap_overrides(cls, params, overrides)

  # Create the Config class (includes validation hook if present)
  config_cls = _create_class_config(
    cls,
    params,
    unresolved_defaults=unresolved_defaults,
    target=target,
  )
  config_cls.__nonfig_target_init__ = cls.__init__
  if not overrides:
    # Make the Config importable as ``module.Class.Config`` so it pickles.
    config_cls.__module__ = cls.__module__
    config_cls.__qualname__ = f"{cls.__qualname__}.Config"
  cls.Config = config_cls

  # Presets inherit bracket support and subclass auto-configuration.
  if not overrides:
    _install_class_getitem(cls)
    _inject_init_subclass(cls)


def _install_class_getitem(cls: type[Any]) -> None:
  """Make ``cls["name": value]`` / ``cls[{...}]`` create presets.

  Any other subscription (``Box[int]``) is delegated to the class's own
  ``__class_getitem__`` or to its base (e.g. ``Generic``).
  """
  # super() can only see *inherited* methods, so capture one defined in the
  # class body before overwriting it.
  original_cgi = cls.__dict__.get("__class_getitem__")

  def _specialize_class(cls_arg: type[Any], overrides_arg: Any) -> Any:
    overrides = _normalize_overrides(overrides_arg)
    if overrides is not None:
      return specialize(cls_arg, overrides)
    if isinstance(original_cgi, classmethod):
      return cast("Any", original_cgi).__func__(cls_arg, overrides_arg)
    if original_cgi is not None:
      return original_cgi(cls_arg, overrides_arg)
    inherited = cast("Any", super(cls, cls_arg))
    if hasattr(inherited, "__class_getitem__"):
      return inherited.__class_getitem__(overrides_arg)
    arg_name = type(overrides_arg).__name__
    raise TypeError(
      "Specialization requires a dictionary or 'name': value slices, "
      + f"got {arg_name}"
    )

  # Use setattr because __class_getitem__ is special
  setattr(cls, "__class_getitem__", classmethod(_specialize_class))


_DEFAULT_MISSING = object()


def _made_default(
  config_cls: type[MakeableModel[Any]] | None, name: str, current: Any
) -> Any:
  """A freshly made default for DEFAULT parameter ``name``.

  Returns ``current`` (or a DEFAULT sentinel, if the argument was omitted) when
  the Config cannot supply one, e.g. for an unbound generic parameter.
  """
  field = None if config_cls is None else config_cls.model_fields.get(name)
  default = (
    PydanticUndefined if field is None else field.get_default(call_default_factory=True)
  )
  if default is PydanticUndefined:
    return DefaultSentinel() if current is _DEFAULT_MISSING else current
  return recursive_make(default)


def _wrapper_parameters(
  params: list[inspect.Parameter], prefix: str, namespace: dict[str, Any]
) -> tuple[list[str], list[str]]:
  """Source for a generated wrapper's parameter list and its call to the original.

  Defaults other than DEFAULT are stored in ``namespace``.
  """
  kind = inspect.Parameter
  last_positional_only = max(
    (i for i, p in enumerate(params) if p.kind is kind.POSITIONAL_ONLY), default=None
  )
  signature: list[str] = []
  call: list[str] = []
  keyword_marker = False
  for index, param in enumerate(params):
    name = param.name
    if param.kind is kind.VAR_POSITIONAL:
      signature.append(f"*{name}")
      call.append(f"*{name}")
      keyword_marker = True
      continue
    if param.kind is kind.VAR_KEYWORD:
      signature.append(f"**{name}")
      call.append(f"**{name}")
      continue
    if param.kind is kind.KEYWORD_ONLY:
      if not keyword_marker:
        signature.append("*")
        keyword_marker = True
      call.append(f"{name}={name}")
    else:
      call.append(name)
    if param.default is kind.empty:
      signature.append(name)
    elif isinstance(param.default, DefaultSentinel):
      signature.append(f"{name}={prefix}missing")
    else:
      namespace[f"{prefix}default{index}"] = param.default
      signature.append(f"{name}={prefix}default{index}")
    if index == last_positional_only:
      signature.append("/")

  return signature, call


def _default_resolving_wrapper(
  func: Callable[..., Any],
  config_for: Callable[[Any], type[MakeableModel[Any]] | None],
  *,
  pass_first: bool,
) -> Callable[..., Any] | None:
  """Wrap ``func`` so omitted or explicit DEFAULT arguments get made defaults.

  Returns None if ``func`` has no DEFAULT parameter. ``config_for`` receives
  the first argument (the instance, for ``__init__``) if ``pass_first``, else
  None, and returns the Config whose field defaults to use.

  The wrapper is generated with ``func``'s exact signature: CPython constructs
  a class whose ``__init__`` takes ``*args, **kwargs`` several times more
  slowly, and this wrapper runs on every direct call.
  """
  params = list(inspect.signature(func).parameters.values())
  default_names = [p.name for p in params if isinstance(p.default, DefaultSentinel)]
  if not default_names:
    return None

  # Names of the generated code's globals must not shadow a parameter.
  prefix = "_nonfig_"
  while any(p.name.startswith(prefix) for p in params):
    prefix = f"_{prefix}"
  namespace: dict[str, Any] = {
    f"{prefix}func": func,
    f"{prefix}missing": _DEFAULT_MISSING,
    f"{prefix}sentinel": DefaultSentinel,
    f"{prefix}made": _made_default,
    f"{prefix}config_for": config_for,
  }

  signature, call = _wrapper_parameters(params, prefix, namespace)
  kind = inspect.Parameter
  first = params[0]
  first_arg = (
    first.name
    if pass_first and first.kind in (kind.POSITIONAL_ONLY, kind.POSITIONAL_OR_KEYWORD)
    else "None"
  )
  body = [
    line
    for name in default_names
    for line in (
      f"  if {name} is {prefix}missing or type({name}) is {prefix}sentinel:",
      f"    {name} = {prefix}made({prefix}config_for({first_arg}), {name!r}, {name})",
    )
  ]
  source = "\n".join([
    f"def {prefix}wrapper({', '.join(signature)}):",
    *body,
    f"  return {prefix}func({', '.join(call)})",
  ])
  qualname = _callable_qualname(func)
  # The source is built only from parameter names, which are identifiers.
  exec(compile(source, f"<nonfig DEFAULT wrapper of {qualname}>", "exec"), namespace)  # noqa: S102
  wrapper = namespace[f"{prefix}wrapper"]
  functools.update_wrapper(wrapper, func)
  # A partial has none of these, which update_wrapper then skips.
  wrapper.__name__ = _callable_name(func)
  wrapper.__qualname__ = _callable_qualname(func)
  wrapper.__module__ = _callable_module(func) or wrapper.__module__
  wrapper.__doc__ = _callable_doc(func)
  wrapper.__nonfig_resolves_defaults__ = True
  return wrapper


def _install_default_resolution(cls: type[Any]) -> Callable[..., Any] | None:
  """Wrap ``cls``'s own ``__init__`` if it has DEFAULT parameters.

  Returns the original ``__init__`` when a wrapper was installed.
  """
  init = cls.__dict__.get("__init__")
  if not inspect.isfunction(init) or getattr(
    init, "__nonfig_resolves_defaults__", False
  ):
    return None

  def config_for(instance: Any) -> type[MakeableModel[Any]] | None:
    # Prefer the instance's own Config: subclasses and specializations may
    # declare different defaults for the inherited field.
    owners: tuple[Any, ...] = (type(instance), cls)
    for owner in owners:
      config_cls = getattr(owner, "Config", None)
      if isinstance(config_cls, type) and issubclass(config_cls, MakeableModel):
        return cast("type[MakeableModel[Any]]", config_cls)
    return None

  wrapper = _default_resolving_wrapper(init, config_for, pass_first=True)
  if wrapper is None:
    return None
  cls.__init__ = wrapper
  return init


def _wrap_default_resolution_function(func: Callable[..., Any]) -> Callable[..., Any]:
  """Return a wrapper of ``func`` that resolves DEFAULT arguments, if needed.

  Functions and partials are wrapped. A callable instance is kept as is so
  that its attributes and methods stay reachable: its ``Config.make()``
  still resolves DEFAULT, a direct call does not.
  """
  if not (inspect.isfunction(func) or isinstance(func, functools.partial)):
    return func

  def config_for(_: Any) -> type[MakeableModel[Any]] | None:
    return getattr(wrapper, "Config", None)

  wrapper = _default_resolving_wrapper(
    cast("Callable[..., Any]", func), config_for, pass_first=False
  )
  return func if wrapper is None else wrapper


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
    target_mod = _callable_module(target)
    if target_mod and target_mod in sys.modules:
      ns.update(vars(sys.modules[target_mod]))
    # Not target.__globals__: generated wrappers have their own namespace.
    target_globals = getattr(annotation_source(target), "__globals__", None)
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
  target: type[Any] | None = None,
) -> type[MakeableModel[T]]:
  """Create a Config class for ``cls`` whose ``make()`` constructs ``target``."""
  target = cls if target is None else target
  _reject_reserved_names(params, "your __init__ or dataclass")
  _validate_static_defaults(params, cls.__name__)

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
  config_cls.__nonfig_target__ = target
  config_cls.__nonfig_target_init__ = getattr(target, "__init__", None)
  _rebuild_model_namespace(config_cls, target)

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
    cast("type[T]", target), config_cls, is_leaf=is_leaf, maybe_nested=maybe_nested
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


def _bypassable_init(cls: type[Any]) -> Callable[..., None] | None:
  """The undecorated ``__init__`` if ``make()`` may call it directly.

  make() always passes every field, so the DEFAULT-resolving ``__init__``
  wrapper has nothing to do. For ordinary classes, ``object.__new__`` plus the
  wrapped ``__init__`` is exactly what ``cls(**data)`` would run.
  """
  init = cls.__init__
  if (
    getattr(init, "__nonfig_resolves_defaults__", False)
    and type(cls) is type
    and cls.__new__ is object.__new__
  ):
    return cast("Callable[..., None]", init.__wrapped__)
  return None


def _create_class_make_method[T](
  cls: type[T],
  config_cls: type[MakeableModel[T]],
  is_leaf: bool = False,
  maybe_nested: set[str] | None = None,
) -> Callable[[MakeableModel[T]], T]:
  """Create the make() method for a class Config."""
  expected_init = cls.__init__
  raw_init = _bypassable_init(cls)
  new = object.__new__

  if is_leaf:

    def make_leaf(self: MakeableModel[T]) -> T:
      config_type = type(self)
      if cls.__init__ is not expected_init or config_type is not config_cls:
        check_target_freshness_fast(config_type)
      path = _active_make_path.get()
      obj_id = id(self)
      if obj_id in path:
        raise RecursionError(
          f"Circular reference detected in config: {type(self).__name__}"
        )
      token = _active_make_path.set((*path, obj_id))
      try:
        if raw_init is None:
          return cls(**self.__dict__)
        obj = new(cls)
        raw_init(obj, **self.__dict__)
        return obj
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
      raise RecursionError(
        f"Circular reference detected in config: {type(self).__name__}"
      )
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

      kwargs = data | updates if updates else data
      if raw_init is None:
        return cls(**kwargs)
      obj = new(cls)
      raw_init(obj, **kwargs)
      return obj
    finally:
      _active_make_path.reset(token)

  return make_nested


def _configurable_function(
  func: Callable[..., Any],
  *,
  overrides: dict[str, Any] | None = None,
  target: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
  """Apply configurable to a function.

  ``target`` is the function that ``Config.make()`` binds. It differs from
  ``func`` only for specializations, whose Configs bind the original function.
  """
  if not overrides and hasattr(func, "Config"):
    return func

  with _decoration_lock:
    if not overrides and hasattr(func, "Config"):
      return func

    original = func
    if not overrides:
      # Direct calls resolve DEFAULT like Config.make() does.
      func = _wrap_default_resolution_function(func)

    sig = inspect.signature(func)
    params_keys = list(sig.parameters.keys())
    skip_first = bool(params_keys and params_keys[0] in ("self", "cls"))

    hyper_params = extract_function_hyper_params(func, skip_first=skip_first)
    _reject_configured_positional_only(func, set(hyper_params))

    if overrides:
      _apply_wrap_overrides(func, hyper_params, overrides)

    config_cls = _create_function_config(func, hyper_params, target=target)
    if not overrides:
      # Make the Config importable as ``module.func.Config`` so it pickles.
      config_cls.__module__ = _callable_module(func) or config_cls.__module__
      config_cls.__qualname__ = f"{_callable_qualname(func)}.Config"
      if not _importable_by_name(func):
        # The Config of a partial or callable instance cannot be pickled by
        # reference: say so instead of failing inside pickle.
        config_cls.__nonfig_reduce__ = _refuse_pickling_callable_config
    type_proxy = _create_type_proxy(func, config_cls)

    # ``configurable(f)`` without reassignment keeps working: the original
    # function carries the same attributes as the returned wrapper.
    configured = {func, original}
    for item in configured:
      item.Config = config_cls
      item.Type = type_proxy

    if not overrides:
      for name, (_, field_info) in hyper_params.items():
        if (
          field_info.default is not None
          and field_info.default is not ...
          and field_info.default is not PydanticUndefined
        ):
          for item in configured:
            setattr(item, name, field_info.default)

    return func


def _callable_name(func: Any) -> str:
  """The name of a function, class, partial (its function's) or callable
  instance (its class's)."""
  own = getattr(func, "__name__", None)
  return own if isinstance(own, str) else callable_description(func).__name__


def _callable_qualname(func: Any) -> str:
  own = getattr(func, "__qualname__", None)
  return own if isinstance(own, str) else callable_description(func).__qualname__


def _callable_module(func: Any) -> str | None:
  # A partial reports "functools"; its function knows where it was defined.
  return getattr(callable_description(func), "__module__", None)


def _callable_doc(func: Any) -> str | None:
  # A partial's __doc__ documents functools.partial itself.
  if isinstance(func, functools.partial):
    return callable_description(func).__doc__
  return func.__doc__


def _create_function_config(
  func: Callable[..., Any],
  params: dict[str, tuple[Any, FieldInfo]],
  *,
  target: Callable[..., Any] | None = None,
) -> type[MakeableModel[Callable[..., Any]]]:
  """Create a Config class for ``func`` whose ``make()`` binds ``target``."""
  target = func if target is None else target
  func_name = _callable_name(func)

  _reject_reserved_names(params, f"function '{func_name}'")
  _validate_static_defaults(params, func_name)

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
  config_cls.__nonfig_target__ = target
  config_cls.__nonfig_target_init__ = getattr(target, "__init__", None)
  _rebuild_model_namespace(config_cls, target)

  doc = _callable_doc(func)
  if doc:
    config_cls.__doc__ = f"Configuration for {func_name}.\n\n{doc}"

  maybe_nested = calculate_class_make_fields(config_cls)
  is_leaf = not maybe_nested
  config_cls._maybe_nested_fields = maybe_nested
  config_cls._is_always_leaf = is_leaf

  config_cls.make = _create_function_make_method(
    target, is_leaf=is_leaf, maybe_nested=maybe_nested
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
  function's Config class, enabling automatic nesting. Subscripting it
  (``fn.Type["param": value]`` or ``fn.Type[{"param": value}]``) returns a
  specialization, exactly like subscripting a configurable class.
  """

  class _TypeProxy:
    Config = config_cls

    def __class_getitem__(cls, overrides_arg: Any) -> Any:
      overrides = _normalize_overrides(overrides_arg)
      if overrides is None:
        arg_name = type(overrides_arg).__name__
        raise TypeError(
          "Specialization requires a dictionary or 'name': value slices, "
          + f"got {arg_name}"
        )
      return specialize(func, overrides)

  _TypeProxy.__name__ = f"{_callable_name(func)}Type"
  _TypeProxy.__qualname__ = f"{_callable_qualname(func)}.Type"
  return _TypeProxy


# ---------------------------------------------------------------------------
# Specialization
#
# ``Target[{"name": value}]`` (or ``Target["name": value]``) creates a preset:
# a handle whose Config has different defaults or component choices. A preset
# is not a new runtime type. Its Config builds the *original* target, it is
# accepted wherever the original is, and presets compose:
# ``Target[a][b] == Target[{**a, **b}]``. Identical presets are cached so that
# they compare, hash and pickle consistently.
#
# Each origin keeps its own presets (``__nonfig_presets__``), so they live
# exactly as long as the origin: a dropped local class is freed with its
# presets. Weak or size-limited global caches cannot do this without breaking
# identity, since a live preset Config must keep meeting the same preset.
# ---------------------------------------------------------------------------

_PRESETS_ATTR = "__nonfig_presets__"

# Only for origins that refuse new attributes: entries here live forever.
_FALLBACK_PRESETS: dict[tuple[Any, Any], Any] = {}


def _origin_presets(origin: Any, *, create: bool) -> dict[Any, Any] | None:
  """The preset cache owned by ``origin`` (None if absent and not created).

  Read from ``origin.__dict__`` with its owner checked: a subclass sees its
  base's entry through ``getattr``, and a class rebuilt from another class's
  namespace copies the entry, but neither may share that cache.
  """
  namespace: Mapping[str, Any] = getattr(origin, "__dict__", {})
  entry = namespace.get(_PRESETS_ATTR)
  if entry is not None and entry[0] is origin:
    return cast("dict[Any, Any]", entry[1])
  if not create:
    return None
  presets: dict[Any, Any] = {}
  try:
    setattr(origin, _PRESETS_ATTR, (origin, presets))
  except (AttributeError, TypeError):
    return None
  return presets


def _normalize_overrides(arg: Any) -> dict[str, Any] | None:
  """Turn subscription arguments into an overrides dict (None if not overrides)."""
  if isinstance(arg, dict):
    return dict(cast("dict[str, Any]", arg))
  slices: tuple[Any, ...] = arg if isinstance(arg, tuple) else (arg,)
  if not slices or not all(isinstance(item, slice) for item in slices):
    return None
  overrides: dict[str, Any] = {}
  for item in cast("tuple[slice, ...]", slices):
    if not isinstance(item.start, str) or item.step is not None:
      raise TypeError(
        "Specialization slices must look like 'name': value, got "
        + f"{item.start!r}:{item.stop!r}"
      )
    overrides[item.start] = item.stop
  return overrides


def _merge_overrides(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
  """Deep-merge nested override dictionaries; anything else is replaced."""
  merged = dict(base)
  for key, value in update.items():
    current = merged.get(key)
    if isinstance(current, dict) and isinstance(value, dict):
      merged[key] = _merge_overrides(
        cast("dict[str, Any]", current), cast("dict[str, Any]", value)
      )
    else:
      merged[key] = value
  return merged


def _freeze(value: Any) -> Any:
  """Return a hashable cache key for overrides; raises TypeError if impossible."""
  if isinstance(value, dict):
    items = cast("dict[Any, Any]", value).items()
    # Sorted, so that presets differing only in key order are the same object.
    frozen = sorted(((key, _freeze(item)) for key, item in items), key=_key_order)
    return ("dict", tuple(frozen))
  if isinstance(value, list | tuple):
    items = cast("list[Any] | tuple[Any, ...]", value)
    return (type(items), tuple(_freeze(item) for item in items))
  hash(value)
  # Keep 1, 1.0 and True apart: they are equal but are different defaults.
  return (type(value), value)


def _key_order(item: tuple[Any, Any]) -> tuple[str, str]:
  key = item[0]
  return (type(key).__qualname__, repr(key))


def specialization_of(handle: Any) -> tuple[Any, dict[str, Any]] | None:
  """Return ``(origin, overrides)`` if ``handle`` is a specialization."""
  namespace = getattr(handle, "__dict__", {})
  spec = namespace.get("__nonfig_spec__")
  return cast("tuple[Any, dict[str, Any]] | None", spec)


def specialize(handle: Any, overrides: dict[str, Any]) -> Any:
  """Return ``handle`` specialized with ``overrides`` (see module notes)."""
  base = specialization_of(handle)
  origin, merged = (
    (base[0], _merge_overrides(base[1], overrides)) if base else (handle, overrides)
  )
  try:
    frozen: Any = _freeze(merged)
  except TypeError:
    frozen = None  # Unhashable overrides: build an uncached preset.

  if frozen is not None:
    presets = _origin_presets(origin, create=False)
    hit = None if presets is None else presets.get(frozen)
    if hit is not None:
      return hit

  with _decoration_lock:
    store: dict[Any, Any] | None = None
    key: Any = None
    if frozen is not None:
      presets = _origin_presets(origin, create=True)
      store, key = (
        (presets, frozen)
        if presets is not None
        else (_FALLBACK_PRESETS, (origin, frozen))
      )
      hit = store.get(key)
      if hit is not None:
        return hit
    if isinstance(origin, type):
      result = _build_class_specialization(origin, merged)
    else:
      result = _build_function_specialization(origin, merged)
    if store is not None:
      store[key] = result
    return result


def _build_class_specialization(origin: type[Any], overrides: dict[str, Any]) -> Any:
  # The subclass is only a handle that carries the preset Config: the Config
  # constructs ``origin`` itself.
  namespace = {
    "__nonfig_specialized__": True,
    "__nonfig_origin__": origin,
    "__nonfig_spec__": (origin, overrides),
    "__module__": origin.__module__,
    "__qualname__": f"{origin.__qualname__}_Spec",
  }
  handle = cast(
    "type[Any]", type(origin)(f"{origin.__name__}_Spec", (origin,), namespace)
  )
  configured: Any = _configurable_class(handle, overrides=overrides, target=origin)
  _mark_preset_config(configured.Config, origin, overrides)
  return configured


def _build_function_specialization(
  origin: Callable[..., Any], overrides: dict[str, Any]
) -> Any:
  positional_kinds = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
  )
  position = {
    name: index
    for index, (name, param) in enumerate(inspect.signature(origin).parameters.items())
    if param.kind in positional_kinds
  }
  # The preset's default Config, validated on the first call (the Config is
  # attached after this function is defined).
  default_config: list[Any] = []

  def specialized(*args: Any, **kwargs: Any) -> Any:
    # Calling a preset directly behaves like calling its default Config:
    # each call gets fresh default objects, never ones shared with a prior call.
    if not default_config:
      default_config.append(cast("Any", specialized).Config())
    for name, value in default_config[0].__dict__.items():
      index = position.get(name)
      if index is not None and index < len(args):
        if type(args[index]) is DefaultSentinel:
          args = (*args[:index], _fresh_default(value), *args[index + 1 :])
        continue
      given = kwargs.get(name, _DEFAULT_MISSING)
      if given is _DEFAULT_MISSING or type(given) is DefaultSentinel:
        kwargs[name] = _fresh_default(value)
    return origin(*args, **kwargs)

  specialized.__name__ = f"{_callable_name(origin)}_Spec"
  specialized.__qualname__ = f"{_callable_qualname(origin)}_Spec"
  specialized.__doc__ = _callable_doc(origin)
  specialized.__module__ = _callable_module(origin) or specialized.__module__
  specialized.__signature__ = inspect.signature(origin)
  specialized.__wrapped__ = origin
  specialized.__nonfig_specialized__ = True
  specialized.__nonfig_origin__ = origin
  specialized.__nonfig_spec__ = (origin, overrides)
  configured = _configurable_function(specialized, overrides=overrides, target=origin)
  _mark_preset_config(configured.Config, origin, overrides)
  return configured


_IMMUTABLE_DEFAULT_TYPES = frozenset({
  int,
  float,
  complex,
  bool,
  str,
  bytes,
  type(None),
  range,
})


def _fresh_default(value: Any) -> Any:
  """A per-call copy of a validated default, with nested Configs made."""
  if type(value) in _IMMUTABLE_DEFAULT_TYPES:
    return value
  return recursive_make(copy.deepcopy(value))


def _mark_preset_config(
  config_cls: type[MakeableModel[Any]], origin: Any, overrides: dict[str, Any]
) -> None:
  config_cls.__module__ = getattr(origin, "__module__", config_cls.__module__)
  config_cls.__nonfig_spec__ = (origin, overrides)
  config_cls.__nonfig_reduce__ = reduce_specialized_config


class _SpecializationRef:
  """Pickles a specialization handle as the call that recreates it."""

  __slots__ = ("origin", "overrides")

  def __init__(self, origin: Any, overrides: dict[str, Any]) -> None:
    self.origin = origin
    self.overrides = overrides

  @override
  def __reduce__(self) -> tuple[Any, ...]:
    return (specialize, (self.origin, self.overrides))


def _picklable_overrides(value: Any) -> Any:
  """Replace specialization handles inside overrides with picklable references."""
  spec = specialization_of(value)
  if spec is not None:
    return _SpecializationRef(spec[0], _picklable_overrides(spec[1]))
  if isinstance(value, dict):
    return {
      key: _picklable_overrides(item)
      for key, item in cast("dict[Any, Any]", value).items()
    }
  if isinstance(value, list | tuple):
    items = [_picklable_overrides(item) for item in cast("list[Any]", value)]
    return items if isinstance(value, list) else tuple(items)
  return value


def _importable_by_name(target: Any) -> bool:
  """Whether pickle can find ``target`` by module and qualified name.

  Classes and functions can (when defined at module level); partials and
  callable instances cannot, even behind nonfig's DEFAULT wrapper.
  """
  return isinstance(target, type) or inspect.isfunction(inspect.unwrap(target))


def _refuse_pickling_callable_config(config: MakeableModel[Any]) -> tuple[Any, ...]:
  target: Any = getattr(type(config), "__nonfig_target__", None)
  spec = type(config).__dict__.get("__nonfig_spec__")
  if spec is not None:
    target = spec[0]
  inner = inspect.unwrap(target)
  described = (
    f"a functools.partial of {_callable_qualname(inner)!r}"
    if isinstance(inner, functools.partial)
    else f"a {type(inner).__qualname__} instance"
  )
  raise TypeError(
    f"Cannot pickle {type(config).__name__}: it configures {described}, which "
    + "pickle cannot import by name. Configure a module-level function or "
    + "class instead, e.g. a def that calls it."
  )


def reduce_specialized_config(config: MakeableModel[Any]) -> tuple[Any, ...] | None:
  """Pickle support for Configs of specializations (None for other Configs)."""
  spec = type(config).__dict__.get("__nonfig_spec__")
  if spec is None:
    return None
  origin, overrides = spec
  if not _importable_by_name(origin):
    _refuse_pickling_callable_config(config)
  return (
    _restore_specialized_config,
    (origin, _picklable_overrides(overrides), config.__getstate__()),
  )


def _restore_specialized_config(
  origin: Any, overrides: dict[str, Any], state: Any
) -> MakeableModel[Any]:
  config_cls = specialize(origin, overrides).Config
  config = config_cls.__new__(config_cls)
  config.__setstate__(state)
  return config
