"""AST scanner for finding @configurable decorated items."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
import warnings

from nonfig.constraints import validate_constraint_conflicts

__all__ = ["ConfigurableInfo", "HyperParam", "extract_primitive_aliases", "scan_module"]


def local_base_name(base: ast.expr) -> str | None:
  if isinstance(base, ast.Name):
    return base.id
  if isinstance(base, ast.Subscript) and isinstance(base.value, ast.Name):
    return base.value.id
  return None


@dataclass
class HyperParam:
  """Information about a Hyper-annotated parameter."""

  name: str
  type_annotation: str
  default_value: str | None = None
  is_leaf: bool = False


@dataclass
class ConfigurableInfo:
  """Information about a @configurable decorated item."""

  name: str
  is_class: bool
  params: list[HyperParam] = field(default_factory=list)
  # For functions: parameters that are NOT Hyper (call-time args)
  call_params: list[tuple[str, str, str | None]] = field(default_factory=list)
  return_type: str = "Any"
  docstring: str | None = None
  is_wrapped: bool = False
  owner: str | None = None
  receiver_type: str | None = None
  keyword_only: set[str] = field(default_factory=set)
  type_params: tuple[str, ...] = ()
  type_param_declarations: tuple[str, ...] = ()
  bases: tuple[str, ...] = ()


def _class_generic_info(
  node: ast.ClassDef,
  legacy_declarations: dict[str, str] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
  declarations = tuple(ast.unparse(param) for param in node.type_params)
  names = tuple(
    getattr(param, "name", declaration)
    for param, declaration in zip(node.type_params, declarations, strict=True)
  )
  bases = tuple(ast.unparse(base) for base in node.bases)
  if names:
    return names, declarations, bases

  for base in node.bases:
    if not isinstance(base, ast.Subscript):
      continue
    root = base.value
    if not (
      (isinstance(root, ast.Name) and root.id == "Generic")
      or (isinstance(root, ast.Attribute) and root.attr == "Generic")
    ):
      continue
    args = base.slice.elts if isinstance(base.slice, ast.Tuple) else [base.slice]
    legacy_names = tuple(ast.unparse(arg) for arg in args)
    declarations = tuple(
      (legacy_declarations or {}).get(name, name) for name in legacy_names
    )
    remaining_bases = tuple(
      ast.unparse(candidate) for candidate in node.bases if candidate is not base
    )
    return legacy_names, declarations, remaining_bases
  return (), (), bases


def _legacy_typevar_declarations(tree: ast.Module) -> dict[str, str]:
  declarations: dict[str, str] = {}
  for node in tree.body:
    if not (
      isinstance(node, ast.Assign)
      and len(node.targets) == 1
      and isinstance(node.targets[0], ast.Name)
      and isinstance(node.value, ast.Call)
    ):
      continue
    target = node.targets[0].id
    func = node.value.func
    if not (
      (isinstance(func, ast.Name) and func.id == "TypeVar")
      or (isinstance(func, ast.Attribute) and func.attr == "TypeVar")
    ):
      continue
    bound = next((kw.value for kw in node.value.keywords if kw.arg == "bound"), None)
    constraints = node.value.args[1:]
    if bound is not None:
      declarations[target] = f"{target}: {ast.unparse(bound)}"
    elif constraints:
      rendered = ", ".join(ast.unparse(value) for value in constraints)
      declarations[target] = f"{target}: ({rendered})"
    else:
      declarations[target] = target
  return declarations


def _is_configurable_decorator(node: ast.expr, aliases: set[str]) -> bool:
  """Check if a decorator is @configurable."""
  if isinstance(node, ast.Name):
    return node.id in aliases
  if isinstance(node, ast.Attribute):
    return node.attr in aliases
  return False


def _get_annotation_str(node: ast.expr | None) -> str:
  """Convert an AST annotation to a string."""
  if node is None:
    return "Any"
  if isinstance(node, ast.Constant) and isinstance(node.value, str):
    return node.value
  return ast.unparse(node)


def _is_hyper_annotation(node: ast.expr) -> bool:
  """Check if an annotation is Hyper[...] or contains it (e.g. Hyper[int] | None)."""
  if isinstance(node, ast.Subscript):
    # Check for Hyper[...]
    if isinstance(node.value, ast.Name) and node.value.id == "Hyper":
      return True
    if isinstance(node.value, ast.Attribute) and node.value.attr == "Hyper":
      return True

    # Check for Annotated[..., Hyper, ...]
    is_annotated = False
    if (isinstance(node.value, ast.Name) and node.value.id == "Annotated") or (
      isinstance(node.value, ast.Attribute) and node.value.attr == "Annotated"
    ):
      is_annotated = True

    if is_annotated and isinstance(node.slice, ast.Tuple):
      for elt in node.slice.elts[1:]:
        if isinstance(elt, ast.Name) and elt.id == "Hyper":
          return True
        if isinstance(elt, ast.Attribute) and elt.attr == "Hyper":
          return True

    # Recursively check slices for Union[Hyper[T], None] etc.
    if (
      isinstance(node.value, ast.Name)
      and node.value.id in ("Union", "Optional", "Annotated")
    ) or (
      isinstance(node.value, ast.Attribute)
      and node.value.attr in ("Union", "Optional", "Annotated")
    ):
      if isinstance(node.slice, ast.Tuple):
        return any(_is_hyper_annotation(elt) for elt in node.slice.elts)
      return _is_hyper_annotation(node.slice)

  # Check for A | B unions
  if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
    return _is_hyper_annotation(node.left) or _is_hyper_annotation(node.right)

  return False


def _is_leaf_marker(node: ast.expr) -> bool:
  """Check if an annotation part is the Leaf marker or Leaf[T] subscript."""
  if isinstance(node, ast.Name) and node.id == "Leaf":
    return True
  if isinstance(node, ast.Attribute) and node.attr == "Leaf":
    return True
  # Handle Leaf[T]
  if isinstance(node, ast.Subscript):
    if isinstance(node.value, ast.Name) and node.value.id == "Leaf":
      return True
    if isinstance(node.value, ast.Attribute) and node.value.attr == "Leaf":
      return True
  return False


def _unwrap_hyper(node: ast.expr) -> tuple[str, bool]:
  """Extract the inner type from Hyper[T, ...] -> (T, is_leaf).

  Also handles nested cases like Hyper[int] | None or Union[Hyper[int], str].
  """
  # Handle A | B unions
  if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
    left_type, left_leaf = _unwrap_hyper(node.left)
    right_type, right_leaf = _unwrap_hyper(node.right)
    return f"{left_type} | {right_type}", left_leaf or right_leaf

  if isinstance(node, ast.Subscript):
    slice_node = node.slice

    # Handle Annotated[T, ...]
    is_annotated = False
    if (isinstance(node.value, ast.Name) and node.value.id == "Annotated") or (
      isinstance(node.value, ast.Attribute) and node.value.attr == "Annotated"
    ):
      is_annotated = True

    # Handle Leaf[T]
    is_leaf_subscript = False
    if (isinstance(node.value, ast.Name) and node.value.id == "Leaf") or (
      isinstance(node.value, ast.Attribute) and node.value.attr == "Leaf"
    ):
      is_leaf_subscript = True

    # Handle Hyper[...]
    is_hyper = False
    if (isinstance(node.value, ast.Name) and node.value.id == "Hyper") or (
      isinstance(node.value, ast.Attribute) and node.value.attr == "Hyper"
    ):
      is_hyper = True

    if is_annotated:
      if isinstance(slice_node, ast.Tuple):
        inner_type_node = slice_node.elts[0]
        # Check markers in this Annotated
        is_leaf = any(_is_leaf_marker(elt) for elt in slice_node.elts[1:])
        # Recursively unwrap inner
        inner_type, inner_leaf = _unwrap_hyper(inner_type_node)
        return inner_type, is_leaf or inner_leaf
      # Single arg Annotated[T]
      return _unwrap_hyper(slice_node)

    if is_leaf_subscript:
      # Leaf[T] -> unwrap T and set leaf=True
      inner_type, _ = _unwrap_hyper(slice_node)
      return inner_type, True

    if is_hyper:
      if isinstance(slice_node, ast.Tuple):
        # Multiple args: Hyper[T, Ge[0], Le[100]]
        inner_type_node = slice_node.elts[0]
        is_leaf = any(_is_leaf_marker(elt) for elt in slice_node.elts[1:])
        inner_type, inner_leaf = _unwrap_hyper(inner_type_node)
        return inner_type, is_leaf or inner_leaf
      # Single arg: Hyper[T]
      return _unwrap_hyper(slice_node)

    # Handle Union[Hyper[T], str] etc.
    if (
      isinstance(node.value, ast.Name) and node.value.id in ("Union", "Optional")
    ) or (
      isinstance(node.value, ast.Attribute) and node.value.attr in ("Union", "Optional")
    ):
      if isinstance(slice_node, ast.Tuple):
        results = [_unwrap_hyper(elt) for elt in slice_node.elts]
        inner_types = [r[0] for r in results]
        is_leaf = any(r[1] for r in results)
        return f"{ast.unparse(node.value)}[{', '.join(inner_types)}]", is_leaf
      inner_type, is_leaf = _unwrap_hyper(slice_node)
      return f"{ast.unparse(node.value)}[{inner_type}]", is_leaf

  return _get_annotation_str(node), False


def _extract_default(node: ast.expr | None) -> str | None:
  """Extract default value as string."""
  if node is None:
    return None
  return ast.unparse(node)


def _is_default_sentinel(node: ast.expr | None) -> bool:
  """Check if a default value is the DEFAULT sentinel."""
  if node is None:
    return False
  if isinstance(node, ast.Name):
    return node.id == "DEFAULT"
  if isinstance(node, ast.Attribute):
    return node.attr == "DEFAULT"
  return False


def _is_configurable_callable_default(
  default: ast.expr | None, ann: ast.expr | None
) -> bool:
  """Check if a default is a configurable callable (fn: inner.Type = inner).

  This heuristically detects the pattern where:
  - The annotation contains '.Type' (e.g., inner.Type)
  - The default is a simple name (the function itself)
  """
  if default is None or ann is None:
    return False
  # Check if default is a simple name (like 'inner')
  if not isinstance(default, ast.Name):
    return False
  # Check if annotation contains .Type
  ann_str = ast.unparse(ann)
  return ".Type" in ann_str


def _is_config_annotation(ann: ast.expr | None, config_names: set[str]) -> bool:
  """Check if an annotation names a known configurable/config class."""
  if ann is None:
    return False
  if isinstance(ann, ast.Name):
    if ann.id in {"Any", "None", "bool", "bytes", "float", "int", "str"}:
      return False
    return ann.id in config_names
  if (
    isinstance(ann, ast.Attribute)
    and ann.attr in {"Config", "Type"}
    and isinstance(ann.value, ast.Name)
  ):
    return ann.value.id in config_names
  return False


def _extract_constraints_from_hyper(node: ast.expr, param_name: str) -> None:
  """Extract and validate constraints from a Hyper annotation.

  Args:
    node: The Hyper[T, ...] subscript node
    param_name: Name of the parameter (for error messages)

  Raises:
    ValueError: If constraints are contradictory
  """
  if not isinstance(node, ast.Subscript):
    return

  slice_node = node.slice
  if not isinstance(slice_node, ast.Tuple) or len(slice_node.elts) < 2:
    return  # No constraints, just Hyper[T]

  raw_constraints: dict[str, list[float | int]] = {}

  # Process each constraint (skip first element which is the type)
  for elt in slice_node.elts[1:]:
    if isinstance(elt, ast.Subscript) and isinstance(elt.value, ast.Name):
      constraint_name = elt.value.id.lower()
      # Map Ge -> ge, Le -> le, etc.
      constraint_key = {
        "ge": "ge",
        "gt": "gt",
        "le": "le",
        "lt": "lt",
        "minlen": "min_length",
        "maxlen": "max_length",
        "multipleof": "multiple_of",
      }.get(constraint_name)

      if constraint_key and isinstance(elt.slice, ast.Constant):
        value = elt.slice.value
        if isinstance(value, (int, float)):
          raw_constraints.setdefault(constraint_key, []).append(value)

  if raw_constraints:
    validate_constraint_conflicts(raw_constraints, param_name)


def _is_implicit_hyper_default(
  default: ast.expr | None, ann: ast.expr | None, config_names: set[str]
) -> bool:
  """Check if a default value implies a hyperparameter."""
  if default is None:
    return False

  # Case 1: DEFAULT sentinel
  if _is_default_sentinel(default):
    return True

  # Case 2: Configurable callable pattern (fn: inner.Type = inner)
  if _is_configurable_callable_default(default, ann):
    return True

  # Case 3: Reference to a known configuration in this module
  # default = MyConfig
  if isinstance(default, ast.Name) and default.id in config_names:
    return True

  # default = MyConfig.Config
  return (
    isinstance(default, ast.Attribute)
    and isinstance(default.value, ast.Name)
    and default.value.id in config_names
    and default.attr == "Config"
  )


def _scan_function(  # noqa: PLR0914
  node: ast.FunctionDef | ast.AsyncFunctionDef,
  configurable_aliases: set[str],
  config_names: set[str] | None = None,
  owner: str | None = None,
) -> ConfigurableInfo | None:
  """Scan a function for @configurable decorator."""
  has_configurable = any(
    _is_configurable_decorator(d, configurable_aliases) for d in node.decorator_list
  )
  if not has_configurable:
    return None

  params: list[HyperParam] = []
  call_params: list[tuple[str, str, str | None]] = []

  # Positional defaults align to the end of posonlyargs + args.
  positional_args = [*node.args.posonlyargs, *node.args.args]
  num_defaults = len(node.args.defaults)
  num_args = len(positional_args)
  defaults_offset = num_args - num_defaults
  args_to_check = [
    (
      arg,
      node.args.defaults[i - defaults_offset] if i >= defaults_offset else None,
      False,
    )
    for i, arg in enumerate(positional_args)
  ]
  args_to_check.extend(
    (arg, default, True)
    for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True)
  )

  receiver_type: str | None = None
  if args_to_check and args_to_check[0][0].arg in ("self", "cls"):
    receiver = args_to_check.pop(0)[0].arg
    if owner:
      receiver_type = owner if receiver == "self" else f"type[{owner}]"

  keyword_only: set[str] = set()
  for arg, default, is_keyword_only in args_to_check:
    ann = arg.annotation
    if is_keyword_only:
      keyword_only.add(arg.arg)

    is_hyper = False
    known_config_names = config_names or set()
    if (
      (ann and _is_hyper_annotation(ann))
      or _is_config_annotation(ann, known_config_names)
      or _is_implicit_hyper_default(default, ann, known_config_names)
    ):
      is_hyper = True

    if is_hyper:
      inner_type, is_leaf = (
        _unwrap_hyper(ann)
        if ann and _is_hyper_annotation(ann)
        else (_get_annotation_str(ann), False)
      )
      if ann and _is_hyper_annotation(ann):
        _extract_constraints_from_hyper(ann, arg.arg)

      params.append(
        HyperParam(
          name=arg.arg,
          type_annotation=inner_type,
          default_value=_extract_default(default),
          is_leaf=is_leaf,
        )
      )
    else:
      call_params.append((
        arg.arg,
        _get_annotation_str(ann),
        _extract_default(default),
      ))

  return_type = _get_annotation_str(node.returns)

  return ConfigurableInfo(
    name=node.name,
    is_class=False,
    params=params,
    call_params=call_params,
    return_type=return_type,
    docstring=ast.get_docstring(node),
    owner=owner,
    receiver_type=receiver_type,
    keyword_only=keyword_only,
  )


def _scan_class(
  node: ast.ClassDef,
  configurable_aliases: set[str],
  legacy_declarations: dict[str, str] | None = None,
) -> ConfigurableInfo | None:
  """Scan a class for @configurable decorator."""
  has_configurable = any(
    _is_configurable_decorator(d, configurable_aliases) for d in node.decorator_list
  )
  if not has_configurable:
    return None

  params: list[HyperParam] = []
  keyword_only: set[str] = set()

  # Check for dataclass fields in class body
  for item in node.body:
    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
      # Skip 'Config' field - we generate our own Config class
      if item.target.id == "Config":
        continue

      ann = item.annotation
      default = item.value

      # Skip fields marked with init=False in field() call
      if (
        isinstance(default, ast.Call)
        and isinstance(default.func, ast.Name)
        and default.func.id == "field"
        and any(
          kw.arg == "init"
          and isinstance(kw.value, ast.Constant)
          and kw.value.value is False
          for kw in default.keywords
        )
      ):
        continue

      if _is_hyper_annotation(ann):
        inner_type, is_leaf = _unwrap_hyper(ann)
        _extract_constraints_from_hyper(ann, item.target.id)
      else:
        inner_type, is_leaf = _get_annotation_str(ann), False

      params.append(
        HyperParam(
          name=item.target.id,
          type_annotation=inner_type,
          default_value=_extract_default(default),
          is_leaf=is_leaf,
        )
      )

  # Also check __init__ for regular classes
  for item in node.body:
    if isinstance(item, ast.FunctionDef) and item.name == "__init__":
      positional_args = [*item.args.posonlyargs, *item.args.args]
      num_defaults = len(item.args.defaults)
      num_args = len(positional_args)
      defaults_offset = num_args - num_defaults
      args_to_check = [
        (
          arg,
          item.args.defaults[i - defaults_offset] if i >= defaults_offset else None,
          False,
        )
        for i, arg in enumerate(positional_args)
      ]
      args_to_check.extend(
        (arg, default, True)
        for arg, default in zip(
          item.args.kwonlyargs, item.args.kw_defaults, strict=True
        )
      )
      if args_to_check and args_to_check[0][0].arg == "self":
        args_to_check.pop(0)

      for arg, default, is_keyword_only in args_to_check:
        # Skip if already found in class body
        if any(p.name == arg.arg for p in params):
          continue

        ann = arg.annotation
        if is_keyword_only:
          keyword_only.add(arg.arg)
        if ann and _is_hyper_annotation(ann):
          inner_type, is_leaf = _unwrap_hyper(ann)
          _extract_constraints_from_hyper(ann, arg.arg)
        else:
          inner_type, is_leaf = _get_annotation_str(ann), False

        params.append(
          HyperParam(
            name=arg.arg,
            type_annotation=inner_type,
            default_value=_extract_default(default),
            is_leaf=is_leaf,
          )
        )

  type_params, declarations, bases = _class_generic_info(node, legacy_declarations)
  return ConfigurableInfo(
    name=node.name,
    is_class=True,
    params=params,
    return_type=node.name,
    docstring=ast.get_docstring(node),
    keyword_only=keyword_only,
    type_params=type_params,
    type_param_declarations=declarations,
    bases=bases,
  )


def _extract_configurable_aliases(tree: ast.Module) -> tuple[set[str], set[str]]:
  """Identify names that refer to 'configurable' and 'wrap_external'."""
  configurable_aliases = {"configurable"}
  wrap_external_aliases = {"wrap_external"}

  for node in tree.body:
    if isinstance(node, ast.ImportFrom) and node.module in {
      "nonfig",
      "nonfig.generation",
    }:
      for name in node.names:
        if name.name == "configurable":
          configurable_aliases.add(name.asname or name.name)
        if name.name == "wrap_external":
          wrap_external_aliases.add(name.asname or name.name)

  return configurable_aliases, wrap_external_aliases


def extract_primitive_aliases(tree: ast.Module) -> set[str]:
  """Identify type aliases to primitive types or containers.

  Example:
    ```python
    Vector = list[float]  # 'Vector' is an alias
    UserID = int  # 'UserID' is an alias
    ```
  """
  aliases: set[str] = set()

  # Primitive types and container names we recognize
  # Note: generator.py has _PRIMITIVE_TYPES and _CONTAINER_PREFIXES
  # We duplicate a minimal set here for the scanner
  primitives = {
    "int",
    "float",
    "str",
    "bool",
    "None",
    "bytes",
    "complex",
    "Any",
    "list",
    "dict",
    "set",
    "tuple",
    "frozenset",
    "Sequence",
    "Mapping",
    "Iterable",
    "Collection",
    "Optional",
    "Union",
    "Callable",
  }

  for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
      target = node.targets[0]
      if isinstance(target, ast.Name):
        value = node.value

        is_alias = False

        # Check simple assignment: Alias = type
        if isinstance(value, ast.Name):
          if value.id in primitives:
            is_alias = True

        # Check string literal assignment: Alias = "type"
        elif isinstance(value, ast.Constant) and isinstance(value.value, str):
          # We can't easily validate if it's a valid type inside the string without parsing,
          # but if it matches a primitive name exactly, it's definitely an alias.
          if value.value in primitives:
            is_alias = True

        # Check subscript: Alias = list[...]
        elif (
          isinstance(value, ast.Subscript)
          and isinstance(value.value, ast.Name)
          and value.value.id in primitives
        ):
          is_alias = True

        # Check Annotated[T, Leaf]
        if (
          isinstance(value, ast.Subscript)
          and isinstance(value.value, ast.Name)
          and value.value.id == "Annotated"
        ):
          if isinstance(value.slice, ast.Tuple):
            # Annotated[T, Marker1, Marker2]
            markers = value.slice.elts[1:]
            if any(_is_leaf_marker(m) for m in markers):
              is_alias = True
          elif _is_leaf_marker(value.slice):
            # Annotated[T, Leaf]
            is_alias = True

        if is_alias:
          aliases.add(target.id)

  return aliases


def _collect_config_names(
  tree: ast.Module, configurable_aliases: set[str], wrap_aliases: set[str]
) -> set[str]:
  """Collect all names that refer to configurations in this module (including imports)."""
  config_names: set[str] = set()

  # Pass 1: Explicitly defined configurations and direct imports
  for node in tree.body:
    # 1. Decorated items
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
      if any(
        _is_configurable_decorator(d, configurable_aliases) for d in node.decorator_list
      ):
        config_names.add(node.name)
    # 2. wrap_external assignments
    elif isinstance(node, ast.Assign):
      for target_node in node.targets:
        # Handle both unpacking (A, B = C, D) and multiple assignment (A = B = C)
        if isinstance(target_node, (ast.Tuple, ast.List)):
          targets = target_node.elts
          if isinstance(node.value, (ast.Tuple, ast.List)) and len(
            node.value.elts
          ) == len(targets):
            values = node.value.elts
          else:
            values = [node.value] * len(targets)
        else:
          targets = [target_node]
          values = [node.value]

        for t, v in zip(targets, values, strict=False):
          if isinstance(t, ast.Name) and isinstance(v, ast.Call):
            func = v.func
            if (isinstance(func, ast.Name) and func.id in wrap_aliases) or (
              isinstance(func, ast.Attribute) and func.attr in wrap_aliases
            ):
              config_names.add(t.id)

    # 3. Imports from nonfig (likely configurations)
    elif isinstance(node, ast.ImportFrom) and node.module in {
      "nonfig",
      "nonfig.generation",
    }:
      for name in node.names:
        config_names.add(name.asname or name.name)

  # Pass 2: Infer configurations from usage patterns
  for node in ast.walk(tree):
    # Check function/method parameters
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
      num_defaults = len(node.args.defaults)
      num_args = len(node.args.args)
      defaults_offset = num_args - num_defaults

      for i, arg in enumerate(node.args.args):
        default_idx = i - defaults_offset
        default = node.args.defaults[default_idx] if default_idx >= 0 else None
        ann = arg.annotation

        if ann is None or default is None:
          continue

        # Pattern: x: T = DEFAULT
        if _is_default_sentinel(default):
          if isinstance(ann, ast.Name):
            config_names.add(ann.id)
          elif isinstance(ann, ast.Attribute) and isinstance(ann.value, ast.Name):
            # T.Type = DEFAULT or T.Config = DEFAULT
            config_names.add(ann.value.id)

        # Pattern: x: T.Type = T or x: T.Config = T
        if (
          isinstance(default, ast.Name)
          and isinstance(ann, ast.Attribute)
          and isinstance(ann.value, ast.Name)
          and ann.value.id == default.id
          and ann.attr in {"Type", "Config"}
        ):
          config_names.add(default.id)

    # Check class attributes (dataclasses)
    elif isinstance(node, ast.ClassDef):
      for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
          if item.value is None:
            continue

          if _is_default_sentinel(item.value):
            if isinstance(item.annotation, ast.Name):
              config_names.add(item.annotation.id)
            elif isinstance(item.annotation, ast.Attribute) and isinstance(
              item.annotation.value, ast.Name
            ):
              config_names.add(item.annotation.value.id)

  return config_names


def _extract_wrapped_configs(
  tree: ast.Module, wrap_aliases: set[str]
) -> list[ConfigurableInfo]:
  """Extract information from wrap_external assignments."""
  results: list[ConfigurableInfo] = []
  function_returns = {
    node.name: _get_annotation_str(node.returns)
    for node in tree.body
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
  }
  for node in tree.body:
    if isinstance(node, ast.Assign):
      targets: list[ast.AST] = []
      values: list[ast.AST] = []

      for target_node in node.targets:
        # Handle both unpacking (A, B = C, D) and multiple assignment (A = B = C)
        if isinstance(target_node, (ast.Tuple, ast.List)):
          if isinstance(node.value, (ast.Tuple, ast.List)) and len(
            node.value.elts
          ) == len(target_node.elts):
            targets.extend(target_node.elts)
            values.extend(node.value.elts)
        else:
          targets.append(target_node)
          values.append(node.value)

      for t, v in zip(targets, values, strict=False):
        if isinstance(t, ast.Name) and isinstance(v, ast.Call):
          func = v.func
          is_wrap = False
          if (isinstance(func, ast.Name) and func.id in wrap_aliases) or (
            isinstance(func, ast.Attribute) and func.attr in wrap_aliases
          ):
            is_wrap = True

          if is_wrap and v.args:
            target_arg = v.args[0]
            target_name = ast.unparse(target_arg)
            if isinstance(target_arg, ast.Name) and target_arg.id in function_returns:
              return_type = f"Callable[..., {function_returns[target_arg.id]}]"
            else:
              return_type = target_name

            results.append(
              ConfigurableInfo(
                name=t.id,
                is_class=True,
                params=[],
                return_type=return_type,
                is_wrapped=True,
              )
            )
  return results


def scan_module(path: Path) -> tuple[list[ConfigurableInfo], set[str]]:
  """
  Scan a Python module for @configurable items, wrap_external calls, and type aliases.

  Returns:
      Tuple of (list of ConfigurableInfo, set of alias names)
  """
  source = path.read_text(encoding="utf-8")
  tree = ast.parse(source)

  configurable_aliases, wrap_aliases = _extract_configurable_aliases(tree)
  type_aliases = extract_primitive_aliases(tree)
  legacy_declarations = _legacy_typevar_declarations(tree)

  # Pass 1: Collect all names that refer to configurations in this module
  config_names = _collect_config_names(tree, configurable_aliases, wrap_aliases)

  # Pass 2: Extract information for each configurable item (wrapped or decorated)
  results = _extract_wrapped_configs(tree, wrap_aliases)

  # Pass 3: find module items and direct class methods while preserving ownership.
  for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
      info = _scan_function(node, configurable_aliases, config_names)
      if info:
        results.append(info)
    elif isinstance(node, ast.ClassDef):
      info = _scan_class(node, configurable_aliases, legacy_declarations)
      if info:
        results.append(info)
      for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
          method_info = _scan_function(
            item, configurable_aliases, config_names, owner=node.name
          )
          if method_info:
            results.append(method_info)

  generic_names = {info.name for info in results if info.is_class and info.type_params}
  generic_lineage: set[str] = set()
  for node in tree.body:
    if not isinstance(node, ast.ClassDef):
      continue
    extends_local_generic = any(
      local_base_name(base) in generic_lineage for base in node.bases
    )
    if node.name in generic_names or extends_local_generic:
      generic_lineage.add(node.name)
    if node.name in generic_names:
      continue
    adds_init = any(
      isinstance(item, ast.FunctionDef) and item.name == "__init__"
      for item in node.body
    )
    if extends_local_generic and adds_init:
      warnings.warn(
        "Stub generation cannot model constructor-extending generic subclass "
        + f"'{node.name}'; its inherited Config only covers base fields.",
        stacklevel=2,
      )

  return results, type_aliases
