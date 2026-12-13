"""AST scanner for finding @configurable decorated items."""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import override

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
  kind: str = "positional_or_keyword"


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
  parameter_kinds: dict[str, str] = field(default_factory=dict)
  signature_order: list[str] = field(default_factory=list)
  is_async: bool = False
  type_params: tuple[str, ...] = ()
  type_param_declarations: tuple[str, ...] = ()
  bases: tuple[str, ...] = ()
  is_dataclass: bool = False
  # Imports the stub needs for fields inherited from another module.
  extra_imports: list[str] = field(default_factory=list)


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


class _StripSpecialization(ast.NodeTransformer):
  """Rewrite ``Target["name": value]`` and ``Target[{...}]`` as ``Target``.

  A specialization only changes defaults, so for type checkers it is the
  original target. The subscripted form is not a valid type expression.
  """

  @override
  def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
    self.generic_visit(node)
    items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
    is_slices = bool(items) and all(isinstance(item, ast.Slice) for item in items)
    if is_slices or isinstance(node.slice, ast.Dict):
      return node.value
    return node


def _get_annotation_str(node: ast.expr | None) -> str:
  """Convert an AST annotation to a string."""
  if node is None:
    return "Any"
  if isinstance(node, ast.Constant) and isinstance(node.value, str):
    try:
      parsed = ast.parse(node.value, mode="eval").body
    except SyntaxError:
      return node.value
    return ast.unparse(_StripSpecialization().visit(parsed))
  return ast.unparse(_StripSpecialization().visit(copy.deepcopy(node)))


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
  - The annotation contains '.Type' (e.g., inner.Type, indikator.rvol.Type)
  - The default is a simple name or attribute
  """
  if default is None or ann is None:
    return False
  ann_str = ast.unparse(ann)
  if ".Type" not in ann_str:
    return False
  return isinstance(default, (ast.Name, ast.Attribute))


def _is_config_annotation(ann: ast.expr | None, config_names: set[str]) -> bool:
  """Check if an annotation names a known configurable/config class."""
  if ann is None:
    return False
  if isinstance(ann, ast.Name):
    if ann.id in {"Any", "None", "bool", "bytes", "float", "int", "str"}:
      return False
    return ann.id in config_names
  if isinstance(ann, ast.Attribute):
    return ann.attr in {"Config", "Type"}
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


def _scan_function(  # noqa: PLR0914, PLR0915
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
  parameter_kinds: dict[str, str] = {}

  # Positional defaults align to the end of posonlyargs + args.
  positional_args = [*node.args.posonlyargs, *node.args.args]
  num_defaults = len(node.args.defaults)
  num_args = len(positional_args)
  defaults_offset = num_args - num_defaults
  args_to_check = [
    (
      arg,
      node.args.defaults[i - defaults_offset] if i >= defaults_offset else None,
      "positional_only" if i < len(node.args.posonlyargs) else "positional_or_keyword",
    )
    for i, arg in enumerate(positional_args)
  ]
  args_to_check.extend(
    (arg, default, "keyword_only")
    for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True)
  )

  signature_order = [arg.arg for arg in positional_args]
  if node.args.vararg is not None:
    signature_order.append(node.args.vararg.arg)
  signature_order.extend(arg.arg for arg in node.args.kwonlyargs)
  if node.args.kwarg is not None:
    signature_order.append(node.args.kwarg.arg)
  parameter_kinds.update((arg.arg, "positional_only") for arg in node.args.posonlyargs)
  parameter_kinds.update((arg.arg, "positional_or_keyword") for arg in node.args.args)
  if node.args.vararg is not None:
    parameter_kinds[node.args.vararg.arg] = "var_positional"
  parameter_kinds.update((arg.arg, "keyword_only") for arg in node.args.kwonlyargs)
  if node.args.kwarg is not None:
    parameter_kinds[node.args.kwarg.arg] = "var_keyword"

  receiver_type: str | None = None
  if args_to_check and args_to_check[0][0].arg in ("self", "cls"):
    receiver = args_to_check.pop(0)[0].arg
    signature_order.remove(receiver)
    parameter_kinds.pop(receiver, None)
    if owner:
      receiver_type = owner if receiver == "self" else f"type[{owner}]"

  keyword_only: set[str] = set()
  for arg, default, kind in args_to_check:
    ann = arg.annotation
    parameter_kinds[arg.arg] = kind
    if kind == "keyword_only":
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
          kind=kind,
        )
      )
    else:
      call_params.append((
        arg.arg,
        _get_annotation_str(ann),
        _extract_default(default),
      ))

  variadic_args: list[tuple[ast.arg, str]] = []
  if node.args.vararg is not None:
    variadic_args.append((node.args.vararg, "var_positional"))
  if node.args.kwarg is not None:
    variadic_args.append((node.args.kwarg, "var_keyword"))
  for arg, kind in variadic_args:
    parameter_kinds[arg.arg] = kind
    call_params.append((arg.arg, _get_annotation_str(arg.annotation), None))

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
    parameter_kinds=parameter_kinds,
    signature_order=signature_order,
    is_async=isinstance(node, ast.AsyncFunctionDef),
  )


def _scan_class(  # noqa: PLR0914, PLR0915
  node: ast.ClassDef,
  configurable_aliases: set[str],
  legacy_declarations: dict[str, str] | None = None,
  *,
  implicit: bool = False,
) -> ConfigurableInfo | None:
  """Scan a class that is decorated, or ``implicit``-ly configured as a subclass."""
  has_configurable = implicit or any(
    _is_configurable_decorator(d, configurable_aliases) for d in node.decorator_list
  )
  if not has_configurable:
    return None

  params: list[HyperParam] = []
  keyword_only: set[str] = set()
  parameter_kinds: dict[str, str] = {}
  signature_order: list[str] = []
  call_params: list[tuple[str, str, str | None]] = []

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
          "positional_only"
          if i < len(item.args.posonlyargs)
          else "positional_or_keyword",
        )
        for i, arg in enumerate(positional_args)
      ]
      args_to_check.extend(
        (arg, default, "keyword_only")
        for arg, default in zip(
          item.args.kwonlyargs, item.args.kw_defaults, strict=True
        )
      )
      if args_to_check and args_to_check[0][0].arg == "self":
        args_to_check.pop(0)
      signature_order = [arg.arg for arg in positional_args if arg.arg != "self"]
      if item.args.vararg is not None:
        signature_order.append(item.args.vararg.arg)
      signature_order.extend(arg.arg for arg in item.args.kwonlyargs)
      if item.args.kwarg is not None:
        signature_order.append(item.args.kwarg.arg)
      parameter_kinds.update(
        (arg.arg, "positional_only")
        for arg in item.args.posonlyargs
        if arg.arg != "self"
      )
      parameter_kinds.update(
        (arg.arg, "positional_or_keyword")
        for arg in item.args.args
        if arg.arg != "self"
      )
      if item.args.vararg is not None:
        parameter_kinds[item.args.vararg.arg] = "var_positional"
      parameter_kinds.update((arg.arg, "keyword_only") for arg in item.args.kwonlyargs)
      if item.args.kwarg is not None:
        parameter_kinds[item.args.kwarg.arg] = "var_keyword"

      for arg, default, kind in args_to_check:
        # Skip if already found in class body
        if any(p.name == arg.arg for p in params):
          parameter_kinds[arg.arg] = kind
          continue

        ann = arg.annotation
        parameter_kinds[arg.arg] = kind
        if kind == "keyword_only":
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
            kind=kind,
          )
        )

      for arg in (item.args.vararg, item.args.kwarg):
        if arg is not None:
          call_params.append((arg.arg, _get_annotation_str(arg.annotation), None))

  type_params, declarations, bases = _class_generic_info(node, legacy_declarations)
  return ConfigurableInfo(
    name=node.name,
    is_class=True,
    params=params,
    return_type=node.name,
    docstring=ast.get_docstring(node),
    keyword_only=keyword_only,
    call_params=call_params,
    parameter_kinds=parameter_kinds,
    signature_order=signature_order,
    type_params=type_params,
    type_param_declarations=declarations,
    bases=bases,
    is_dataclass=_is_dataclass(node),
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


_NONFIG_MODULES = frozenset({"nonfig", "nonfig.generation"})


def _find_module(module: str, level: int, path: Path) -> Path | None:
  """The source file of ``module`` as imported from ``path``, without importing.

  Relative imports resolve from the importing package. Absolute ones try the
  directory that contains the importing top-level package, then ``sys.path``
  (installed packages). Standard-library modules are not searched.
  """
  if level:
    roots = [path.parent]
    for _ in range(level - 1):
      roots[0] = roots[0].parent
  else:
    if module.split(".", maxsplit=1)[0] in sys.stdlib_module_names:
      return None
    root = path.parent
    while (root / "__init__.py").exists():
      root = root.parent
    roots = [root, *(Path(entry or ".") for entry in sys.path)]
  parts = module.split(".") if module else []
  for root in roots:
    base = root.joinpath(*parts)
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
      if candidate.is_file():
        return candidate
  return None


def _resolve_import(node: ast.ImportFrom, path: Path) -> Path | None:
  """The source file a ``from X import ...`` statement reads from."""
  if node.module is None:
    return None
  return _find_module(node.module, node.level, path)


def _preset_root(node: ast.expr) -> str | None:
  """``Opt`` for ``Opt``, ``Opt[...]``, ``Opt[...][...]`` or ``fn.Type[...]``."""
  while isinstance(node, ast.Subscript):
    node = node.value
  if isinstance(node, ast.Attribute) and node.attr == "Type":
    node = node.value
  return node.id if isinstance(node, ast.Name) else None


def _is_dataclass(node: ast.ClassDef) -> bool:
  for decorator in node.decorator_list:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    name = (
      target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
    )
    if name == "dataclass":
      return True
  return False


def _defines_init(node: ast.ClassDef) -> bool:
  return any(
    isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef) and item.name == "__init__"
    for item in node.body
  )


class _Resolver:
  """Answers "is this name configurable?" across modules, lazily.

  Each question follows only the imports and base classes it needs, so
  resolving one name from a large installed package parses a handful of files.
  Unparsable or unresolvable sources answer ``None`` (unknown).
  """

  def __init__(self) -> None:
    self._trees: dict[Path, ast.Module | None] = {}
    self._answers: dict[tuple[Path, str], bool | None] = {}

  def tree(self, path: Path) -> ast.Module | None:
    key = path.resolve()
    if key not in self._trees:
      try:
        self._trees[key] = ast.parse(path.read_text(encoding="utf-8"))
      except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        self._trees[key] = None
    return self._trees[key]

  def binding(self, path: Path, name: str) -> tuple[ast.stmt, Path | None, str] | None:
    """The statement binding ``name`` at module level.

    Returns the statement, the file an import reads from, and the name there.
    Looks inside top-level ``if``/``try`` blocks (``if TYPE_CHECKING:``) and
    falls back to star imports.
    """
    tree = self.tree(path)
    if tree is None:
      return None
    found: tuple[ast.stmt, Path | None, str] | None = None
    star_sources: list[tuple[ast.ImportFrom, Path]] = []
    for node in _module_statements(tree.body):
      if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
        if node.name == name:
          found = (node, None, name)
      elif isinstance(node, ast.Assign):
        if any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
          found = (node, None, name)
      elif isinstance(node, ast.ImportFrom) and node.module not in _NONFIG_MODULES:
        source = _resolve_import(node, path)
        for alias in node.names:
          if alias.name == "*":
            if source is not None:
              star_sources.append((node, source))
          elif (alias.asname or alias.name) == name:
            found = (node, source, alias.name)
    if found is None:
      for node, source in star_sources:
        if self.binding(source, name) is not None:
          return node, source, name
    return found

  def is_configurable(self, path: Path, name: str) -> bool | None:
    key = (path.resolve(), name)
    if key in self._answers:
      return self._answers[key]
    self._answers[key] = None  # in progress: an import or base-class cycle
    answer = self._decide(path, name)
    self._answers[key] = answer
    return answer

  def _decide(self, path: Path, name: str) -> bool | None:
    tree = self.tree(path)
    found = self.binding(path, name)
    if tree is None or found is None:
      return None
    node, source, original = found
    aliases, _ = _extract_configurable_aliases(tree)
    if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
      if any(_is_configurable_decorator(d, aliases) for d in node.decorator_list):
        return True
      if isinstance(node, ast.ClassDef):
        bases = [local_base_name(base) for base in node.bases]
        return any(
          self.is_configurable(path, base) for base in bases if base and base != name
        )
      return False
    if isinstance(node, ast.Assign):
      root = _preset_root(node.value)
      return bool(root and root != name and self.is_configurable(path, root))
    if isinstance(node, ast.ImportFrom):
      return None if source is None else self.is_configurable(source, original)
    return None

  def definition(self, path: Path, name: str) -> tuple[Path, str, ast.stmt] | None:
    """Where the object bound to ``name`` in ``path`` is defined (not imported)."""
    for _ in range(32):  # re-export chains are short; this bounds cycles
      found = self.binding(path, name)
      if found is None:
        return None
      node, source, original = found
      if not isinstance(node, ast.ImportFrom):
        return path, name, node
      if source is None:
        return None
      path, name = source, original
    return None

  def class_source(self, path: Path, name: str) -> tuple[Path, str] | None:
    """Where the class bound to ``name`` in ``path`` is defined."""
    found = self.definition(path, name)
    if found is None or not isinstance(found[2], ast.ClassDef):
      return None
    return found[0], found[1]

  def import_for(self, path: Path, name: str) -> str | None:
    """An absolute import that binds what ``name`` means in ``path``."""
    tree = self.tree(path)
    if tree is None:
      return None
    for node in _module_statements(tree.body):
      if isinstance(node, ast.Import):
        for alias in node.names:
          if (alias.asname or alias.name.split(".", 1)[0]) == name:
            return f"import {alias.name}" + (
              f" as {alias.asname}" if alias.asname else ""
            )
    definition = self.definition(path, name)
    if definition is not None:
      module, attr = _module_name(definition[0]), definition[1]
    else:
      found = self.binding(path, name)
      if found is None or not isinstance(found[0], ast.ImportFrom):
        return None
      if found[0].level or not found[0].module:
        return None
      module, attr = found[0].module, found[2]
    if module is None:
      return None
    return f"from {module} import {attr}" + (f" as {name}" if attr != name else "")


def _module_name(path: Path) -> str | None:
  """The dotted module name of a source file inside regular packages."""
  parts = [] if path.name == "__init__.py" else [path.stem]
  directory = path.parent
  while (directory / "__init__.py").exists():
    parts.insert(0, directory.name)
    directory = directory.parent
  return ".".join(parts) or None


def _referenced_names(*sources: str | None) -> set[str]:
  names: set[str] = set()
  for source in sources:
    if not source:
      continue
    try:
      tree = ast.parse(source, mode="eval")
    except SyntaxError:
      continue
    names.update(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))
  return names


def _module_statements(body: list[ast.stmt]) -> list[ast.stmt]:
  """Module-level statements, including those in top-level ``if``/``try``."""
  statements: list[ast.stmt] = []
  for node in body:
    statements.append(node)
    if isinstance(node, ast.If):
      statements.extend(_module_statements([*node.body, *node.orelse]))
    elif isinstance(node, ast.Try):
      handlers = [stmt for handler in node.handlers for stmt in handler.body]
      statements.extend(
        _module_statements([*node.body, *handlers, *node.orelse, *node.finalbody])
      )
  return statements


def _bound_names(tree: ast.Module) -> set[str]:
  names: set[str] = set()
  for node in _module_statements(tree.body):
    if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
      names.add(node.name)
    elif isinstance(node, ast.Assign):
      names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    elif isinstance(node, ast.ImportFrom) and node.module not in _NONFIG_MODULES:
      names.update(
        alias.asname or alias.name for alias in node.names if alias.name != "*"
      )
  return names


def _module_attribute_types(
  tree: ast.Module, path: Path
) -> dict[str, tuple[Path, str]]:
  """``alias.Name`` references whose ``alias`` is an imported module we can read."""
  modules: dict[str, Path] = {}
  for node in tree.body:
    if isinstance(node, ast.Import):
      for alias in node.names:
        if alias.asname or "." not in alias.name:
          source = _find_module(alias.name, 0, path)
          if source is not None:
            modules[alias.asname or alias.name] = source
  found: dict[str, tuple[Path, str]] = {}
  for node in ast.walk(tree):
    if (
      isinstance(node, ast.Attribute)
      and isinstance(node.value, ast.Name)
      and node.value.id in modules
    ):
      found[f"{node.value.id}.{node.attr}"] = (modules[node.value.id], node.attr)
  return found


def configurable_class_names(path: Path, tree: ast.Module | None = None) -> set[str]:
  """Configurable names a module can use, imported ones included.

  A class is configurable when decorated or when it subclasses a configurable
  class (subclasses are configured automatically); functions when decorated;
  and module-level aliases of either, presets included (``Fast = Opt["lr": 1]``,
  ``Double = scale.Type["factor": 2.0]``). Imports are followed into sibling
  files and installed packages; ``alias.Name`` references to imported modules
  are included as such.
  """
  resolver = _Resolver()
  if tree is None:
    tree = resolver.tree(path)
    if tree is None:
      return set()
  names = {name for name in _bound_names(tree) if resolver.is_configurable(path, name)}
  names.update(
    ref
    for ref, (source, attr) in _module_attribute_types(tree, path).items()
    if resolver.is_configurable(source, attr)
  )
  return names


def plain_type_names(path: Path, tree: ast.Module) -> set[str]:
  """Names a module can use as types that are known not to be configurable.

  Covers classes defined in the module, names imported from the standard
  library or from readable source files, ``alias.Name`` references into such
  modules, and (as ``"name."`` prefixes) standard-library modules imported
  whole. Callers subtract the configurable names.
  """
  resolver = _Resolver()
  names: set[str] = set()
  for node in _module_statements(tree.body):
    if isinstance(node, ast.ClassDef):
      names.add(node.name)
    elif isinstance(node, ast.ImportFrom) and node.module not in _NONFIG_MODULES:
      top = (node.module or "").split(".", 1)[0]
      stdlib = not node.level and top in sys.stdlib_module_names
      for alias in node.names:
        local = alias.asname or alias.name
        if alias.name != "*" and (
          stdlib or resolver.is_configurable(path, local) is False
        ):
          names.add(local)
    elif isinstance(node, ast.Import):
      for alias in node.names:
        if alias.name.split(".", 1)[0] in sys.stdlib_module_names:
          names.add(f"{alias.asname or alias.name}.")
  names.update(
    ref
    for ref, (source, attr) in _module_attribute_types(tree, path).items()
    if resolver.is_configurable(source, attr) is False
  )
  return names


_ScanCache = dict[Path, tuple[list["ConfigurableInfo"], set[str]]]


def _imported_module_names(tree: ast.Module) -> set[str]:
  """Names bound by plain ``import x`` / ``import x as y`` statements."""
  return {
    alias.asname or alias.name.split(".", 1)[0]
    for node in _module_statements(tree.body)
    if isinstance(node, ast.Import)
    for alias in node.names
  }


class _Inheritance:
  """Fills in fields that configurable classes inherit, as the runtime does.

  A class without its own ``__init__`` takes its parent's parameters; a
  dataclass extends a dataclass parent's fields. Parents may live in other
  modules, in which case the stub also imports the types those fields use. An
  implicitly configured class whose parent cannot be read, is a parameterized
  generic, or whose field types clash with this module's names is dropped,
  keeping its plain stub.
  """

  def __init__(
    self,
    tree: ast.Module,
    path: Path,
    results: list[ConfigurableInfo],
    cache: _ScanCache,
  ) -> None:
    self.tree, self.path, self.cache = tree, path, cache
    self.resolver = _Resolver()
    self.nodes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    self.local = {
      info.name: info
      for info in results
      if info.is_class and info.owner is None and not info.is_wrapped
    }
    self.bound_here = _bound_names(tree) | _imported_module_names(tree)
    self.done: set[str] = set()
    self.unresolved: set[str] = set()

  def apply(
    self, results: list[ConfigurableInfo], implicit: set[str]
  ) -> list[ConfigurableInfo]:
    for name in self.local:
      self.complete(name)
    dropped = self.unresolved & implicit
    return [i for i in results if i.owner is not None or i.name not in dropped]

  def parent(self, name: str) -> tuple[ConfigurableInfo, Path] | None:
    if name in self.local:
      self.complete(name)
      return None if name in self.unresolved else (self.local[name], self.path)
    origin = self.resolver.class_source(self.path, name)
    if origin is None or origin[0].resolve() == self.path.resolve():
      return None
    infos, _ = scan_module(origin[0], _cache=self.cache)
    for info in infos:
      if info.is_class and info.owner is None and info.name == origin[1]:
        return info, origin[0]
    return None

  def imports(self, parent: ConfigurableInfo, parent_path: Path) -> list[str] | None:
    """Imports for names the inherited fields use; None if a name clashes."""
    needed = set(parent.extra_imports)
    if parent_path.resolve() == self.path.resolve():
      return sorted(needed)
    names = set[str]().union(
      *(
        _referenced_names(param.type_annotation, param.default_value)
        for param in parent.params
      )
    )
    for name in sorted(names):
      wanted = self.resolver.import_for(parent_path, name)
      if wanted is None:
        continue  # a builtin, or a name the stub header provides
      if name not in self.bound_here:
        needed.add(wanted)
      elif self.resolver.import_for(self.path, name) != wanted:
        return None  # this module uses the name for something else
    return sorted(needed)

  def complete(self, name: str) -> None:
    if name in self.done:
      return
    self.done.add(name)
    info, node = self.local[name], self.nodes.get(name)
    if node is None or _defines_init(node):
      return
    is_dataclass = _is_dataclass(node)
    for base in node.bases:
      base_name = None if isinstance(base, ast.Subscript) else local_base_name(base)
      found = self.parent(base_name) if base_name else None
      if found is None:
        if isinstance(base, ast.Subscript):
          break  # generic parents keep their own (generic) stub
        continue
      parent, parent_path = found
      extra = self.imports(parent, parent_path)
      if extra is None or (is_dataclass and not parent.is_dataclass):
        break
      _inherit(info, parent, merge=is_dataclass)
      info.extra_imports = sorted({*info.extra_imports, *extra})
      return
    self.unresolved.add(name)


def _inherit(info: ConfigurableInfo, parent: ConfigurableInfo, *, merge: bool) -> None:
  """Give ``info`` its parent's fields; ``merge`` keeps its own dataclass fields."""
  if merge:
    own = {param.name: param for param in info.params}
    merged = [own.pop(param.name, copy.copy(param)) for param in parent.params]
    info.params = [*merged, *own.values()]
    info.signature_order = [param.name for param in info.params]
  else:
    info.params = [copy.copy(param) for param in parent.params]
    info.call_params = list(parent.call_params)
    info.signature_order = list(parent.signature_order)
  info.keyword_only |= parent.keyword_only
  info.parameter_kinds = {**parent.parameter_kinds, **info.parameter_kinds}


def scan_module(
  path: Path,
  *,
  _cache: dict[Path, tuple[list[ConfigurableInfo], set[str]]] | None = None,
) -> tuple[list[ConfigurableInfo], set[str]]:
  """
  Scan a Python module for @configurable items, wrap_external calls, and type aliases.

  Returns:
      Tuple of (list of ConfigurableInfo, set of alias names)
  """
  cache: _ScanCache = {} if _cache is None else _cache
  key = path.resolve()
  if key in cache:
    return cache[key]
  cache[key] = ([], set())  # in progress: an import cycle sees nothing
  source = path.read_text(encoding="utf-8")
  tree = ast.parse(source)

  configurable_aliases, wrap_aliases = _extract_configurable_aliases(tree)
  type_aliases = extract_primitive_aliases(tree)
  legacy_declarations = _legacy_typevar_declarations(tree)

  # Pass 1: Collect all names that refer to configurations in this module
  config_names = _collect_config_names(tree, configurable_aliases, wrap_aliases)

  # Pass 2: Extract information for each configurable item (wrapped or decorated)
  results = _extract_wrapped_configs(tree, wrap_aliases)

  # Subclasses of configurable classes are configured automatically.
  implicit = {
    node.name
    for node in tree.body
    if isinstance(node, ast.ClassDef) and node.decorator_list == []
  } & configurable_class_names(path, tree)

  # Pass 3: find module items and direct class methods while preserving ownership.
  for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
      info = _scan_function(node, configurable_aliases, config_names)
      if info:
        results.append(info)
    elif isinstance(node, ast.ClassDef):
      info = _scan_class(
        node,
        configurable_aliases,
        legacy_declarations,
        implicit=node.name in implicit,
      )
      if info:
        results.append(info)
      for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
          method_info = _scan_function(
            item, configurable_aliases, config_names, owner=node.name
          )
          if method_info:
            results.append(method_info)

  results = _Inheritance(tree, path, results, cache).apply(results, implicit)
  cache[key] = (results, type_aliases)
  return results, type_aliases
