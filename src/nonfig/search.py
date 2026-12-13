"""Search-space and flattened config helpers."""

# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
import math
from typing import Any, Literal, TypeVar, cast, get_args, get_origin, overload, override

from pydantic_core import PydanticUndefined

from nonfig.extraction import has_hyper_marker
from nonfig.models import HyperMarker, MakeableModel, is_leaf_metadata

__all__ = [
  "LogScale",
  "LogScaleSpec",
  "Powers",
  "PowersSpec",
  "SearchConstraint",
  "SearchConstraintError",
  "SearchParam",
  "Suggested",
  "SuggestedMetadata",
  "align_to_step",
  "default_search_space",
  "flatten_config",
  "flatten_search_overrides",
  "hydrate_config",
  "unflatten_config",
]


def _is_int(value: Any) -> bool:
  return isinstance(value, int) and not isinstance(value, bool)


def _check_finite_number(value: Any, name: str) -> None:
  if isinstance(value, bool) or not isinstance(value, int | float):
    raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
  if isinstance(value, float) and not math.isfinite(value):
    raise ValueError(f"{name} must be finite, got {value!r}")


@dataclass(frozen=True)
class LogScaleSpec:
  """Log-scale search metadata with an optional base."""

  base: int | float

  def __post_init__(self) -> None:
    _check_finite_number(self.base, "LogScale base")
    if self.base <= 0 or self.base == 1:
      raise ValueError("LogScale base must be positive, finite, and not equal to 1")


class LogScale:
  """Marker indicating search should sample this parameter on a log scale.

  Use bare ``LogScale`` for the default log-scale marker, or ``LogScale[2]``
  to specify a preferred base.
  """

  __slots__ = ()

  def __class_getitem__(cls, base: Any) -> LogScaleSpec:
    if isinstance(base, bool) or not isinstance(base, int | float):
      raise TypeError(f"LogScale base must be numeric, got {type(base).__name__}")
    return LogScaleSpec(base=base)


@dataclass(frozen=True)
class PowersSpec:
  """Discrete values generated as ``base ** n`` for an inclusive exponent range."""

  base: int | float
  start: int
  stop: int
  step: int = 1

  def __post_init__(self) -> None:
    _check_finite_number(self.base, "Powers base")
    if not all(_is_int(v) for v in (self.start, self.stop, self.step)):
      raise TypeError("Powers start, stop, and step must be integers")
    if self.step == 0:
      raise ValueError("Powers step must not be zero")
    if self.start < self.stop and self.step < 0:
      raise ValueError("Powers step must be positive for increasing ranges")
    if self.start > self.stop and self.step > 0:
      raise ValueError("Powers step must be negative for decreasing ranges")

  @property
  def values(self) -> tuple[int | float, ...]:
    """Expand the power series to concrete values."""
    end = self.stop + (1 if self.step > 0 else -1)
    return tuple(self.base**n for n in range(self.start, end, self.step))


class Powers:
  """Suggested search primitive for values of the form ``base ** n``.

  Usage:
    ```python
    lr: Hyper[float, Gt[0], Suggested[Powers[10, -5, -2]]] = 1e-3
    ```
  """

  __slots__ = ()

  def __class_getitem__(cls, args: Any) -> PowersSpec:
    if not isinstance(args, tuple):
      raise TypeError(
        "Powers requires Powers[base, start, stop] or Powers[base, start, stop, step]"
      )
    if len(args) not in (3, 4):
      raise TypeError("Powers requires 3 or 4 arguments: base, start, stop[, step]")
    base, start, stop, *rest = args
    step = rest[0] if rest else 1
    if isinstance(base, bool) or not isinstance(base, int | float):
      raise TypeError(f"Powers base must be numeric, got {type(base).__name__}")
    if not all(_is_int(v) for v in (start, stop, step)):
      raise TypeError("Powers start, stop, and step must be integers")
    return PowersSpec(base=base, start=start, stop=stop, step=step)


@dataclass(frozen=True)
class SuggestedMetadata:
  """Metadata for search-space consumers that is not enforced by Config validation."""

  metadata: tuple[Any, ...]


class Suggested:
  """Marker for search metadata that should not be enforced by Config validation.

  Usage:
    ```python
    units: Hyper[int, Ge[16], Le[256], Suggested[32, 64, 128]] = 64
    window: Hyper[int, Ge[0], Suggested[Lt[100], MultipleOf[5]]] = 20
    ```
  """

  __slots__ = ()

  def __class_getitem__(cls, metadata: Any) -> SuggestedMetadata:
    if not isinstance(metadata, tuple):
      metadata = (metadata,)
    return SuggestedMetadata(cast("tuple[Any, ...]", metadata))


@dataclass(frozen=True)
class SearchParam:
  """A flattened search-space entry for one Config field."""

  annotation: Any
  default: Any = PydanticUndefined
  metadata: tuple[Any, ...] = ()
  suggested: tuple[Any, ...] = ()
  choices: tuple[Any, ...] = ()
  tags: tuple[str, ...] = ()


def _as_mapping(value: Any) -> dict[str, Any]:
  if isinstance(value, MakeableModel):
    return {name: getattr(value, name) for name in type(value).model_fields}
  if isinstance(value, dict):
    return cast("dict[str, Any]", value)
  raise TypeError(
    f"Expected a MakeableModel or dict, got {type(value).__name__}: {value!r}"
  )


def flatten_config(
  value: MakeableModel[Any] | dict[str, Any], *, sep: str = "__"
) -> dict[str, Any]:
  """Flatten nested config data using a separator.

  Example:
    ``{"a": {"b": 1}}`` becomes ``{"a__b": 1}``.
  """
  if not sep:
    raise ValueError("Flatten separator must not be empty")

  result: dict[str, Any] = {}

  def walk(prefix: str, item: Any) -> None:
    if isinstance(item, MakeableModel | dict):
      mapping = _as_mapping(item)
      if not mapping and prefix:
        result[prefix] = {}
        return
      for key, val in mapping.items():
        key_str = str(key)
        if sep in key_str:
          raise ValueError(
            f"Dictionary key {key_str!r} contains the flatten separator {sep!r}"
          )
        if prefix and key_str.isdigit():
          raise ValueError(
            f"Nested numeric dictionary key {key_str!r} is ambiguous with a list index"
          )
        path = f"{prefix}{sep}{key_str}" if prefix else key_str
        walk(path, val)
      return

    if isinstance(item, list | tuple):
      sequence = cast("list[Any] | tuple[Any, ...]", item)
      if not sequence and prefix:
        result[prefix] = []
        return
      for index, val in enumerate(sequence):
        path = f"{prefix}{sep}{index}" if prefix else str(index)
        walk(path, val)
      return

    result[prefix] = item

  walk("", value)
  return result


def _new_container(next_part: str) -> list[Any] | dict[str, Any]:
  return [] if next_part.isdigit() else {}


def _raise_path_conflict(path: str, existing: Any) -> None:
  raise ValueError(
    f"Cannot expand flattened config key {path!r}: a prefix already contains "
    + f"a {type(existing).__name__} value"
  )


def _set_path(
  container: list[Any] | dict[str, Any],
  parts: list[str],
  value: Any,
  path: str,
  assigned_paths: set[tuple[str, ...]],
) -> None:
  current: list[Any] | dict[str, Any] = container

  for index, part in enumerate(parts):
    is_last = index == len(parts) - 1
    next_part = "" if is_last else parts[index + 1]
    current_path = tuple(parts[: index + 1])

    if isinstance(current, list):
      if not part.isdigit():
        raise ValueError(f"Cannot use non-integer path segment {part!r} inside a list")
      list_index = int(part)
      _check_list_index(list_index, path)
      while len(current) <= list_index:
        current.append(None)
      if is_last:
        if current[list_index] is not None or current_path in assigned_paths:
          _raise_path_conflict(path, current[list_index])
        current[list_index] = value
        assigned_paths.add(current_path)
      else:
        child = current[list_index]
        if current_path in assigned_paths:
          _raise_path_conflict(path, child)
        if child is None:
          child = _new_container(next_part)
          current[list_index] = child
        elif not isinstance(child, list | dict):
          _raise_path_conflict(path, child)
        current = cast("list[Any] | dict[str, Any]", child)
      continue

    if is_last:
      if part in current:
        _raise_path_conflict(path, current[part])
      current[part] = value
      assigned_paths.add(current_path)
    else:
      if current_path in assigned_paths:
        _raise_path_conflict(path, current[part])
      if part not in current:
        child = _new_container(next_part)
        current[part] = child
      else:
        child = current[part]
        if not isinstance(child, list | dict):
          _raise_path_conflict(path, child)
      current = cast("list[Any] | dict[str, Any]", child)


def unflatten_config(flat: dict[str, Any], *, sep: str = "__") -> dict[str, Any]:
  """Expand flattened config data into nested dictionaries/lists."""
  if not sep:
    raise ValueError("Flatten separator must not be empty")

  nested: dict[str, Any] = {}
  assigned_paths: set[tuple[str, ...]] = set()
  for key, value in flat.items():
    if not key:
      raise ValueError("Flattened config keys must not be empty")
    _set_path(nested, key.split(sep), value, key, assigned_paths)
  return nested


_MAX_PATH_INDEX = 10_000


def _check_list_index(index: int, path: str) -> None:
  if index > _MAX_PATH_INDEX:
    raise ValueError(f"List index in path {path!r} exceeds maximum {_MAX_PATH_INDEX}")


def _get_default(config_or_cls: Any, field_name: str, field_default: Any) -> Any:
  if isinstance(config_or_cls, MakeableModel):
    return getattr(config_or_cls, field_name)
  return field_default


def _literal_choices(annotation: Any) -> tuple[Any, ...]:
  if get_origin(annotation) is Literal:
    return get_args(annotation)
  return ()


def _search_param_from_field(field: Any, default: Any) -> SearchParam | None:
  values: dict[str, Any] = {"annotation": field.annotation}
  if default is not PydanticUndefined:
    values["default"] = default

  metadata: list[Any] = []
  suggested: list[Any] = []
  extra = getattr(field, "json_schema_extra", None)
  is_hyper = has_hyper_marker(field.annotation) or bool(
    isinstance(extra, dict) and cast("dict[str, Any]", extra).get("nonfig_hyper")
  )
  for meta in getattr(field, "metadata", ()):
    if (
      meta is HyperMarker
      or (isinstance(meta, type) and issubclass(meta, HyperMarker))
      or isinstance(meta, HyperMarker)
    ):
      is_hyper = True
    elif is_leaf_metadata(meta):
      continue
    elif isinstance(meta, SuggestedMetadata):
      suggested.extend(meta.metadata)
    else:
      metadata.append(meta)

  if metadata:
    values["metadata"] = tuple(metadata)
  if suggested:
    values["suggested"] = tuple(suggested)
  choices = _literal_choices(field.annotation)
  if choices:
    values["choices"] = choices

  meaningful = set(values) - {"annotation", "default"}
  if not meaningful and not is_hyper:
    return None
  return SearchParam(**values)


def default_search_space(
  config_or_cls: MakeableModel[Any] | type[MakeableModel[Any]],
  *,
  sep: str = "__",
) -> dict[str, SearchParam]:
  """Return searchable fields for a config, including nested containers.

  Class-based discovery raises when a field uses ``default_factory`` because
  discovering factory-created nested values would require executing user code.
  Pass a config instance to discover those values safely.
  """
  if not sep:
    raise ValueError("Flatten separator must not be empty")
  raw = cast("Any", config_or_cls)
  if not (
    isinstance(raw, MakeableModel)
    or (isinstance(raw, type) and issubclass(raw, MakeableModel))
  ):
    raise TypeError(
      f"Expected MakeableModel instance or class, got {type(config_or_cls).__name__}"
    )

  result: dict[str, SearchParam] = {}

  def walk_value(prefix: str, value: Any) -> None:
    if isinstance(value, MakeableModel):
      walk(prefix, value)
      return

    if isinstance(value, dict):
      for key, item in value.items():
        walk_value(f"{prefix}{sep}{key}", item)
      return

    if isinstance(value, list | tuple):
      for index, item in enumerate(cast("list[Any] | tuple[Any, ...]", value)):
        walk_value(f"{prefix}{sep}{index}", item)

  def walk(prefix: str, obj: MakeableModel[Any] | type[MakeableModel[Any]]) -> None:
    obj_cls = obj if isinstance(obj, type) else type(obj)
    for name, field in obj_cls.model_fields.items():
      path = f"{prefix}{sep}{name}" if prefix else name
      # Class discovery must be side-effect free: factories are not evaluated.
      # Without a value we cannot reliably recurse into factory-backed models.
      if isinstance(obj, type) and field.default_factory is not None:
        raise ValueError(
          f"Cannot discover {path!r} from {obj_cls.__name__}: the field uses default_factory; pass a config instance instead"
        )
      default = _get_default(obj, name, field.default)

      if isinstance(default, MakeableModel):
        walk(path, default)
        continue

      if isinstance(default, dict | list | tuple):
        walk_value(path, default)

      param = _search_param_from_field(field, default)
      if param is not None:
        result[path] = param

  walk("", config_or_cls)
  return result


class _MissingValue:
  @override
  def __repr__(self) -> str:
    return "MISSING"


_MISSING = _MissingValue()


class SearchConstraintError(ValueError):
  """Raised when a hydrated config or search space violates a cross-field constraint."""


@dataclass(frozen=True)
class SearchConstraint:
  """A declarative relation between two config paths or a path and a literal value.

  Example:
    >>> SearchConstraint("fast_period", "<", "slow_period")
    >>> SearchConstraint("fast_period", "<=", value=50)
  """

  left: str
  operator: Literal["<", "<=", ">", ">=", "==", "!="]
  right: str | None = None
  value: Any = _MISSING
  message: str | None = None

  def __post_init__(self) -> None:
    if not self.left:
      raise ValueError("SearchConstraint left path must be non-empty")
    if (self.right is not None) == (self.value is not _MISSING):
      raise ValueError("SearchConstraint requires exactly one of right or value")
    if self.right is not None and not self.right:
      raise ValueError("SearchConstraint right path must be non-empty")
    if self.operator not in ("<", "<=", ">", ">=", "==", "!="):
      raise ValueError(f"Unsupported search constraint operator {self.operator!r}")

  @override
  def __repr__(self) -> str:
    target = (
      f"right={self.right!r}" if self.right is not None else f"value={self.value!r}"
    )
    msg = f", message={self.message!r}" if self.message is not None else ""
    return f"SearchConstraint({self.left!r}, {self.operator!r}, {target}{msg})"

  def validate(self, config_or_flat: Any, *, sep: str = "__") -> None:
    """Validate this constraint against a config instance or flattened dictionary.

    Raises:
      SearchConstraintError: If the constraint evaluation fails.
    """
    left_value = _get_config_path(config_or_flat, self.left, sep=sep)
    right_value = (
      _get_config_path(config_or_flat, self.right, sep=sep)
      if self.right is not None
      else self.value
    )
    if _compare_values(left_value, self.operator, right_value):
      return

    detail = self.message
    if detail is None:
      rhs = self.right if self.right is not None else repr(right_value)
      detail = (
        f"Search constraint violated: {self.left} ({left_value!r}) "
        f"must be {self.operator} {rhs} ({right_value!r})"
      )
    raise SearchConstraintError(detail)

  def matches(self, config_or_flat: Any, *, sep: str = "__") -> bool:
    """Return True if the constraint is satisfied, False otherwise."""
    try:
      left_value = _get_config_path(config_or_flat, self.left, sep=sep)
      right_value = (
        _get_config_path(config_or_flat, self.right, sep=sep)
        if self.right is not None
        else self.value
      )
      return _compare_values(left_value, self.operator, right_value)
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
      return False


def _compare_values(left: Any, operator: str, right: Any) -> bool:
  if operator == "<":
    return left < right
  if operator == "<=":
    return left <= right
  if operator == ">":
    return left > right
  if operator == ">=":
    return left >= right
  if operator == "==":
    return left == right
  if operator == "!=":
    return left != right
  raise ValueError(f"Unsupported search constraint operator {operator!r}")


def _get_config_path(current: Any, path: str, *, sep: str = "__") -> Any:
  if not sep:
    raise ValueError("Flatten separator must not be empty")
  if not path:
    raise ValueError("Search constraint paths must be non-empty")
  if isinstance(current, Mapping) and path in current:
    return current[path]
  value = current
  for part in path.split(sep):
    if isinstance(value, MakeableModel):
      if not hasattr(value, part):
        raise AttributeError(f"{type(value).__name__!r} has no attribute {part!r}")
      value = getattr(value, part)
    elif isinstance(value, Mapping):
      if part not in value:
        raise KeyError(f"Key {part!r} not found in mapping while resolving {path!r}")
      value = value[part]
    elif isinstance(value, Sequence) and not isinstance(value, str | bytes):
      if not part.isdigit():
        raise ValueError(
          f"Cannot use non-integer path segment {part!r} inside a sequence"
        )
      index = int(part)
      if index >= len(value):
        raise IndexError(
          f"Index {index} out of range for sequence while resolving {path!r}"
        )
      value = value[index]
    else:
      raise ValueError(
        f"Cannot descend into {type(value).__name__} while resolving {path!r}"
      )
  return value


def _set_config_path(
  current: Any,
  parts: list[str],
  value: Any,
  dirty: set[int] | None = None,
) -> Any:
  if not parts:
    return value

  part = parts[0]
  rest = parts[1:]

  if isinstance(current, MakeableModel):
    if part not in type(current).model_fields:
      raise ValueError(f"Unknown config field {part!r} on {type(current).__name__}")
    child = getattr(current, part)
    if child is None and rest:
      child = [] if rest[0].isdigit() else {}
    updated_model = current.model_copy(
      update={part: _set_config_path(child, rest, value, dirty)}
    )
    if dirty is not None:
      dirty.add(id(updated_model))
    return updated_model

  if isinstance(current, Mapping):
    updated: dict[str, Any] = dict(cast("Mapping[str, Any]", current))
    child = updated.get(part)
    if child is None and rest:
      child = [] if rest[0].isdigit() else {}
    updated[part] = _set_config_path(child, rest, value, dirty)
    return updated

  if isinstance(current, Sequence) and not isinstance(current, str | bytes):
    if not part.isdigit():
      raise ValueError(f"Cannot use non-integer path segment {part!r} inside a list")
    index = int(part)
    _check_list_index(index, ".".join(parts))
    updated_seq: list[Any] = list(cast("Sequence[Any]", current))
    while len(updated_seq) <= index:
      updated_seq.append(None)
    child = updated_seq[index]
    if child is None and rest:
      child = [] if rest[0].isdigit() else {}
    updated_seq[index] = _set_config_path(child, rest, value, dirty)
    return tuple(updated_seq) if isinstance(current, tuple) else updated_seq

  if rest:
    raise ValueError(f"Cannot descend into {type(current).__name__} at {part!r}")
  return value


def _revalidate_model_tree(node: Any, dirty: set[int]) -> Any:
  """Revalidate every modified MakeableModel bottom-up, preserving concrete types."""
  if isinstance(node, MakeableModel):
    if id(node) not in dirty:
      return node
    model_cls = type(node)
    fields = {
      name: _revalidate_model_tree(getattr(node, name), dirty)
      for name in model_cls.model_fields
      if not name.startswith("_")
    }
    return model_cls.model_validate(fields)
  if isinstance(node, dict):
    return {
      key: _revalidate_model_tree(val, dirty)
      for key, val in cast("dict[Any, Any]", node).items()
    }
  if isinstance(node, list):
    return [_revalidate_model_tree(item, dirty) for item in cast("list[Any]", node)]
  if isinstance(node, tuple):
    return tuple(
      _revalidate_model_tree(item, dirty) for item in cast("tuple[Any, ...]", node)
    )
  return node


def _validate_model_path(current: Any, parts: list[str]) -> None:
  """Reject unknown model fields before applying an update to serialized data."""
  if not parts:
    return
  part, *rest = parts
  if isinstance(current, MakeableModel):
    if part not in type(current).model_fields:
      raise ValueError(f"Unknown config field {part!r} on {type(current).__name__}")
    _validate_model_path(getattr(current, part), rest)
  elif isinstance(current, Mapping):
    _validate_model_path(cast("Mapping[str, Any]", current).get(part), rest)
  elif current is None:
    return
  elif isinstance(current, Sequence) and not isinstance(current, str | bytes):
    if not part.isdigit():
      raise ValueError(f"Cannot use non-integer path segment {part!r} inside a list")
    index = int(part)
    _check_list_index(index, ".".join(parts))
    _validate_model_path(current[index] if index < len(current) else None, rest)
  elif rest:
    raise ValueError(f"Cannot descend into {type(current).__name__} at {part!r}")


def _is_structural_sequence(value: Any) -> bool:
  if not isinstance(value, Sequence) or isinstance(value, str | bytes):
    return False
  return any(isinstance(item, Mapping | MakeableModel) for item in value)


def _flatten_overrides(value: Any, *, sep: str, prefix: str = "") -> dict[str, Any]:
  if not prefix and isinstance(value, MakeableModel):
    return flatten_config(value, sep=sep)

  if isinstance(value, Mapping):
    mapping_result: dict[str, Any] = {}
    for key, item in value.items():
      path = f"{prefix}{sep}{key}" if prefix else str(key)
      mapping_result.update(_flatten_overrides(item, sep=sep, prefix=path))
    return mapping_result

  if _is_structural_sequence(value):
    seq_result: dict[str, Any] = {}
    for index, item in enumerate(cast("Sequence[Any]", value)):
      path = f"{prefix}{sep}{index}" if prefix else str(index)
      seq_result.update(_flatten_overrides(item, sep=sep, prefix=path))
    return seq_result

  if not prefix:
    raise ValueError("Search override leaves must have a non-empty path")
  return {prefix: value}


def flatten_search_overrides(
  overrides: Mapping[str, Any], *, sep: str = "__"
) -> dict[str, Any]:
  """Flatten nested experiment/search overrides using separator convention.

  Mappings and sequences of mapping/config objects are treated as structure.
  Primitive sequence values (lists, tuples, ranges) of scalars are preserved as
  leaves and treated as categorical search choices.
  """
  if not sep:
    raise ValueError("Flatten separator must not be empty")
  return _flatten_overrides(overrides, sep=sep)


@overload
def align_to_step(low: int, high: int, step: int | None) -> int: ...


@overload
def align_to_step(
  low: int | float, high: int | float, step: int | float | None
) -> float: ...


def align_to_step(
  low: int | float, high: int | float, step: int | float | None
) -> int | float:
  """Align the high bound so that (high - low) is an exact integer multiple of step.

  Aligns down using floor division to prevent out-of-bounds sampling while satisfying
  stepped search constraints (e.g., Optuna's float step requirement).
  """
  _check_finite_number(low, "low")
  _check_finite_number(high, "high")
  if step is None:
    return high
  _check_finite_number(step, "step")
  if step <= 0:
    raise ValueError(f"Step must be positive, got {step}")
  if low > high:
    raise ValueError(
      f"Empty search interval: low ({low}) cannot be greater than high ({high})"
    )

  low_decimal = Decimal(str(low))
  high_decimal = Decimal(str(high))
  step_decimal = Decimal(str(step))

  steps = ((high_decimal - low_decimal) / step_decimal).to_integral_value(
    rounding=ROUND_FLOOR
  )
  aligned = low_decimal + steps * step_decimal

  is_all_ints = (
    isinstance(low, int)
    and not isinstance(low, bool)
    and isinstance(high, int)
    and not isinstance(high, bool)
    and isinstance(step, int)
    and not isinstance(step, bool)
  )
  if is_all_ints:
    return int(aligned)

  if math.isclose(float(aligned), float(high), rel_tol=1e-12, abs_tol=1e-12):
    return float(high)
  return float(aligned)


T_Model = TypeVar("T_Model", bound=MakeableModel[Any])


def hydrate_config(
  config: T_Model | type[T_Model],
  updates: Mapping[str, Any],
  *,
  sep: str = "__",
  constraints: Iterable[SearchConstraint] = (),
) -> T_Model:
  """Apply flattened or nested parameter updates to a MakeableModel config instance.

  Args:
    config: A MakeableModel instance or class (instantiated with defaults).
    updates: A mapping of parameter paths to values (nested or flat).
    sep: The separator used in flattened keys (default: "__").
    constraints: Optional search constraints to validate after hydration.

  Returns:
    A new MakeableModel instance with updates applied.

  Raises:
    SearchConstraintError: If any constraint is violated.
  """
  if not sep:
    raise ValueError("Flatten separator must not be empty")

  raw_config = cast("Any", config)
  if isinstance(raw_config, type) and issubclass(raw_config, MakeableModel):
    hydrated = cast("T_Model", raw_config())
  elif isinstance(raw_config, MakeableModel):
    hydrated = cast("T_Model", raw_config)
  else:
    raise TypeError(
      f"Expected MakeableModel instance or class, got {type(config).__name__}"
    )

  flat_updates = flatten_search_overrides(updates, sep=sep)
  if flat_updates:
    dirty: set[int] = set()
    draft: Any = hydrated
    for path, value in flat_updates.items():
      if not path:
        raise ValueError("Search update paths must not be empty")
      parts = path.split(sep)
      _validate_model_path(draft, parts)
      draft = _set_config_path(draft, parts, value, dirty)

    dirty.add(id(draft))
    # Validate once bottom-up after the complete transaction so field, nested,
    # and model validators observe the final set of updates together while
    # preserving concrete nested MakeableModel subclasses.
    hydrated = cast("T_Model", _revalidate_model_tree(draft, dirty))

  for constraint in constraints:
    constraint.validate(hydrated, sep=sep)

  return hydrated
