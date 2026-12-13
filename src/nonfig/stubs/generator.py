"""Stub file generator for @configurable decorated items."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, cast, override

from nonfig.stubs.scanner import (
  ConfigurableInfo,
  HyperParam,
  configurable_class_names,
  local_base_name,
  plain_type_names,
  scan_module,
)

__all__ = ["generate_stub_for_file", "generate_stubs_for_directory"]


def _format_docstring(
  docstring: str | None,
  extra_sections: list[str] | None = None,
  indent: int = 4,
) -> str:
  """Format a docstring for inclusion in a stub file."""
  parts: list[str] = []

  if docstring:
    parts.append(docstring.expandtabs())

  if extra_sections:
    if parts:
      parts.append("")  # Blank line between description and sections
    parts.extend(extra_sections)

  if not parts:
    return ""

  full_doc = "\n".join(parts)
  lines = full_doc.splitlines()

  if not lines:
    return ""

  prefix = " " * indent

  # For single-line docstrings (only if no extra sections and short)
  if len(lines) == 1 and not extra_sections:
    return f'{prefix}"""{lines[0]}"""\n'

  # For multi-line docstrings
  formatted_lines = [f'{prefix}"""{lines[0]}']
  for line in lines[1:]:
    if not line.strip():
      formatted_lines.append("")
    else:
      formatted_lines.append(f"{prefix}{line}")

  # Ensure the closing quotes are on a new line and indented
  formatted_lines.append(f'{prefix}"""\n')

  return "\n".join(formatted_lines)


def _generate_params_doc_section(
  params: list[HyperParam],
  _indent: int = 4,
  aliases: set[str] | None = None,
  configurable_names: set[str] | None = None,
) -> str | None:
  """Generate documentation for parameters."""
  if aliases is None:
    aliases = set()
  lines: list[str] = []

  if params:
    lines.append("Configuration:")
    for param in params:
      config_type = _transform_to_config_type(
        param.type_annotation,
        aliases,
        is_leaf=param.is_leaf,
        configurable_names=configurable_names,
      )
      lines.append(f"    {param.name} ({_readable(config_type)})")

  return "\n".join(lines)


def _collect_used_names(stub_content: str) -> set[str]:
  """Collect all names referenced in stub content.

  Parses the stub and collects Name nodes and the root of Attribute chains.
  Also recursively scans string constants which might contain type references.
  """
  used_names: set[str] = set()
  try:
    tree = ast.parse(stub_content)
  except SyntaxError:
    return used_names

  def _scan_node(node: ast.AST) -> None:
    if isinstance(node, ast.Name):
      used_names.add(node.id)
    elif isinstance(node, ast.Attribute):
      # For A.B.C, we want to collect 'A'
      curr = node.value
      while isinstance(curr, ast.Attribute):
        curr = curr.value
      if isinstance(curr, ast.Name):
        used_names.add(curr.id)
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
      # Try to parse string content as a type expression
      try:
        # We wrap it in a dummy expression to handle things like "int | str"
        sub_tree = ast.parse(node.value, mode="eval")
        for sub_node in ast.walk(sub_tree):
          _scan_node(sub_node)
      except SyntaxError:
        pass

  for node in ast.walk(tree):
    _scan_node(node)

  return used_names


def _filter_import_names(
  node: ast.ImportFrom, used_names: set[str]
) -> ast.ImportFrom | None:
  """Filter 'from x import a, b, c' to only keep used names."""
  kept_aliases: list[ast.alias] = []
  for alias in node.names:
    # Check the name that would be used in code (asname or name)
    name_in_code = alias.asname if alias.asname else alias.name
    # Skip TYPE_CHECKING - stubs don't need conditional imports
    if name_in_code == "TYPE_CHECKING":
      continue
    if name_in_code in used_names:
      kept_aliases.append(alias)

  if not kept_aliases:
    return None

  return ast.ImportFrom(
    module=node.module,
    names=kept_aliases,
    level=node.level,
  )


def _should_keep_import_alias(
  alias: ast.alias, used_names: set[str], already_imported: set[str]
) -> bool:
  """Check if an import alias should be kept."""
  name = alias.asname if alias.asname else alias.name.split(".")[0]
  return name in used_names and name not in already_imported


def _filter_type_checking_block(
  import_stmt: str, used_names: set[str], already_imported: set[str]
) -> str | None:
  """Filter a TYPE_CHECKING block to only keep used imports."""
  try:
    tree = ast.parse(import_stmt)
    if_node = tree.body[0]
  except SyntaxError:
    return import_stmt

  if not isinstance(if_node, ast.If):
    return import_stmt

  allowed_names = used_names - already_imported
  new_body: list[ast.stmt] = []

  for stmt in if_node.body:
    if isinstance(stmt, ast.ImportFrom):
      filtered = _filter_import_names(stmt, allowed_names)
      if filtered:
        new_body.append(filtered)
    elif isinstance(stmt, ast.Import):
      if any(
        _should_keep_import_alias(a, used_names, already_imported) for a in stmt.names
      ):
        new_body.append(stmt)

  if not new_body:
    return None

  if_node.body = new_body
  return ast.unparse(if_node)


def _filter_imports(
  imports: list[str], used_names: set[str], already_imported: set[str]
) -> list[str]:
  """Filter imports to only those whose names are used."""
  filtered: list[str] = []

  for import_stmt in imports:
    if "__future__" in import_stmt:
      filtered.append(import_stmt)
      continue

    # Handle 'if TYPE_CHECKING:' blocks (but not 'from typing import TYPE_CHECKING')
    # Note: import_stmt is unparsed code, so it might span multiple lines
    if import_stmt.lstrip().startswith("if ") and "TYPE_CHECKING" in import_stmt:
      result = _filter_type_checking_block(import_stmt, used_names, already_imported)
      if result:
        filtered.append(result)
      continue

    try:
      tree = ast.parse(import_stmt)
      node = tree.body[0]
    except SyntaxError:
      filtered.append(import_stmt)
      continue

    if isinstance(node, ast.Import):
      if any(
        _should_keep_import_alias(a, used_names, already_imported) for a in node.names
      ):
        filtered.append(import_stmt)
    elif isinstance(node, ast.ImportFrom):
      filtered_node = _filter_import_names(node, used_names - already_imported)
      if filtered_node:
        filtered.append(ast.unparse(filtered_node))

  return filtered


def _format_default(default_value: str | None) -> str:
  """Format a default value for use in a stub.

  Preserves special values like DEFAULT, uses ... for others.
  """
  if default_value is None:
    return ""
  if default_value == "DEFAULT":
    return " = DEFAULT"
  return " = ..."


def _format_typed_signature(
  first_param: str, params: list[tuple[str, str, str]]
) -> str:
  """Format parameters while retaining Python's positional/keyword markers."""
  if not params:
    return first_param

  positional_only_indices = [
    index for index, (_, _, kind) in enumerate(params) if kind == "positional_only"
  ]
  last_positional_only = max(positional_only_indices, default=-1)
  has_var_positional = any(kind == "var_positional" for _, _, kind in params)
  rendered: list[str] = []
  marked_keyword_only = False
  for index, (_name, annotation, kind) in enumerate(params):
    if kind == "keyword_only" and not has_var_positional and not marked_keyword_only:
      rendered.append("*")
      marked_keyword_only = True
    if kind == "var_positional":
      value = f"*{annotation}"
    elif kind == "var_keyword":
      value = f"**{annotation}"
    else:
      value = annotation
    rendered.append(value)
    if index == last_positional_only:
      rendered.append("/")
  return f"{first_param}, {', '.join(rendered)}"


def _function_result_type(info: ConfigurableInfo) -> str:
  if info.is_async:
    return f"Coroutine[Any, Any, {info.return_type}]"
  return info.return_type


def _stub_stem(info: ConfigurableInfo) -> str:
  if info.owner is None:
    return info.name
  return f"{info.owner.replace('.', '_')}_{info.name}"


# Primitive types that should NOT be transformed to .Config
_PRIMITIVE_TYPES = frozenset({
  "int",
  "float",
  "str",
  "bool",
  "None",
  "bytes",
  "complex",
  "Any",
  "dict",
  "list",
  "set",
  "tuple",
  "type",
  "object",
  "frozenset",
  "slice",
  "range",
  "pd.Timedelta",
  "pd.Timestamp",
  "pd.Series",
  "pd.DataFrame",
  "np.ndarray",
  "datetime",
  "date",
  "time",
  "timedelta",
  "Path",
})

# Generic container prefixes that should NOT be transformed
_CONTAINER_PREFIXES = (
  "list[",
  "dict[",
  "set[",
  "tuple[",
  "frozenset[",
  "Sequence[",
  "Mapping[",
  "Iterable[",
  "Collection[",
  "Optional[",
  "Union[",
  "Callable[",
  "Annotated[",
  "Literal[",
  "Type[",
)


def _is_primitive_or_container(type_str: str) -> bool:
  """Check if a type is primitive or a generic container.

  Primitive types and containers don't have .Config - only configurable classes do.
  """
  # Direct primitive match
  if type_str in _PRIMITIVE_TYPES:
    return True

  # Special typing constructs (Union, Optional, etc.)
  if type_str in {
    "Union",
    "Optional",
    "Literal",
    "Annotated",
    "Callable",
    "Any",
    "Type",
  }:
    return True

  # Generic container (list[int], dict[str, float], etc.)
  type_lower = type_str.lower()
  return any(type_lower.startswith(prefix.lower()) for prefix in _CONTAINER_PREFIXES)


def _is_pascal_case(s: str) -> bool:
  """Check if a string is PascalCase (e.g. MyClass, not my_func or CONSTANT)."""
  # Handle nested names like A.B.C
  parts = s.split(".")
  last_part = parts[-1]
  # PascalCase: starts with uppercase, and is not ALL_UPPER (which usually means constant)
  return bool(last_part and last_part[0].isupper() and not last_part.isupper())


def _should_transform_to_config(
  type_str: str, aliases: set[str], configurable_names: set[str] | None = None
) -> bool:
  """Determine if a Hyper type should be transformed to .Config.

  Non-primitive types in Hyper[] must be configurable classes, so they
  should use .Config in the Config class's __init__ signature.
  """
  if type_str.endswith(".Config") or type_str.endswith(".ConfigDict"):
    return False
  if type_str in aliases:
    return False
  # Entries ending in "." are modules whose classes are known not configurable.
  if any(alias.endswith(".") and type_str.startswith(alias) for alias in aliases):
    return False
  if _is_primitive_or_container(type_str):
    return False
  if configurable_names and type_str in configurable_names:
    return True
  return _is_pascal_case(type_str)


def _is_likely_type_ref(s: str, configurable_names: set[str] | None = None) -> bool:
  """Check if a string literal is likely a type reference (forward ref)."""
  if _is_pascal_case(s) or "[" in s or "|" in s or s.endswith(".Type"):
    return True
  return bool(configurable_names and s in configurable_names)


def _nested_union(owner: ast.expr, made: ast.expr, *, stored: bool) -> ast.expr:
  """``Cfg | T.ConfigDict | made`` for input, ``Cfg | made`` once stored.

  For a class ``Cfg`` is ``MakeableModel[T]``: any Config that makes a ``T``,
  which includes subclass Configs (``Adam.Config`` for an ``Optimizer`` field).
  Functions have no subclasses, so theirs is ``fn.Config``.
  """
  config: ast.expr
  if ast.dump(owner) == ast.dump(made):
    config = ast.Subscript(
      value=ast.Name(id=_MAKEABLE, ctx=ast.Load()), slice=made, ctx=ast.Load()
    )
  else:
    config = ast.Attribute(value=owner, attr="Config", ctx=ast.Load())
  members: list[ast.expr] = [config]
  if not stored:
    members.append(ast.Attribute(value=owner, attr="ConfigDict", ctx=ast.Load()))
  members.append(made)
  union = members[0]
  for member in members[1:]:
    union = ast.BinOp(left=union, op=ast.BitOr(), right=member)
  return union


_MAKEABLE = "_NCMakeableModel"


class _ReadableConfigs(ast.NodeTransformer):
  """Render ``_NCMakeableModel[T]`` as ``T.Config`` for docstrings."""

  @override
  def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
    node = cast("ast.Subscript", self.generic_visit(node))
    if isinstance(node.value, ast.Name) and node.value.id == _MAKEABLE:
      return ast.Attribute(value=node.slice, attr="Config", ctx=ast.Load())
    return node


def _readable(type_str: str) -> str:
  try:
    tree = ast.parse(type_str, mode="eval")
  except SyntaxError:
    return type_str
  return ast.unparse(_ReadableConfigs().visit(tree))


def _transform_ast_node(
  node: ast.expr,
  aliases: set[str],
  configurable_names: set[str] | None = None,
  *,
  stored: bool = False,
) -> ast.expr:
  """Recursively transform an AST type node.

  ``stored`` describes the value a Config holds after validation (mappings
  have become Configs); otherwise the type describes accepted input.
  """
  # Handle A | B (Python 3.10+ unions)
  if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
    return ast.BinOp(
      left=_transform_ast_node(node.left, aliases, configurable_names, stored=stored),
      op=ast.BitOr(),
      right=_transform_ast_node(node.right, aliases, configurable_names, stored=stored),
    )

  # Handle containers: list[T], Union[T1, T2], etc.
  if isinstance(node, ast.Subscript):
    # Transform the slice (the part inside [])
    if isinstance(node.slice, ast.Tuple):
      new_elts = [
        _transform_ast_node(elt, aliases, configurable_names, stored=stored)
        for elt in node.slice.elts
      ]
      new_slice: ast.expr = ast.Tuple(elts=new_elts, ctx=ast.Load())
    else:
      new_slice = _transform_ast_node(
        node.slice, aliases, configurable_names, stored=stored
      )

    return ast.Subscript(
      value=node.value,
      slice=new_slice,
      ctx=ast.Load(),
    )

  # Handle Dict literals (common in Overrides)
  if isinstance(node, ast.Dict):
    return ast.Dict(
      keys=[
        _transform_ast_node(k, aliases, configurable_names, stored=stored)
        if k
        else None
        for k in node.keys
      ],
      values=[
        _transform_ast_node(v, aliases, configurable_names, stored=stored)
        for v in node.values
      ],
    )

  # Handle List literals
  if isinstance(node, ast.List):
    return ast.List(
      elts=[
        _transform_ast_node(e, aliases, configurable_names, stored=stored)
        for e in node.elts
      ],
      ctx=node.ctx,
    )

  # Handle Tuple literals
  if isinstance(node, ast.Tuple):
    return ast.Tuple(
      elts=[
        _transform_ast_node(e, aliases, configurable_names, stored=stored)
        for e in node.elts
      ],
      ctx=node.ctx,
    )

  # Leaf type (Name or Attribute)
  if isinstance(node, (ast.Name, ast.Attribute)):
    type_str = ast.unparse(node)

    # Check for .Type suffix before transforming to .Config
    if type_str.endswith(".Type"):
      base_str = type_str.removesuffix(".Type")
      import contextlib

      with contextlib.suppress(Exception):
        # Re-parse to get the base name without .Type
        # This handles cases like 'foo.bar.Type' -> 'foo.bar'
        new_node = ast.parse(base_str, mode="eval").body
        if isinstance(new_node, (ast.Name, ast.Attribute)):
          type_attr = ast.Attribute(value=new_node, attr="Type", ctx=ast.Load())
          return _nested_union(new_node, type_attr, stored=stored)

    if _should_transform_to_config(type_str, aliases, configurable_names):
      return _nested_union(node, node, stored=stored)

  # Handle forward references (string literals) inside containers
  if (
    isinstance(node, ast.Constant)
    and isinstance(node.value, str)
    and _is_likely_type_ref(node.value, configurable_names)
  ):
    try:
      sub_node = ast.parse(node.value, mode="eval").body
      transformed_sub = _transform_ast_node(
        sub_node, aliases, configurable_names, stored=stored
      )
      # Wrap back in a Constant with the unparsed (transformed) string
      return ast.Constant(value=ast.unparse(transformed_sub))
    except SyntaxError:
      pass

  return node


def _transform_to_config_type(
  type_str: str,
  aliases: set[str] | None = None,
  is_leaf: bool = False,
  configurable_names: set[str] | None = None,
  *,
  stored: bool = False,
) -> str:
  """Transform a type to its .Config variant.

  For Config class __init__ parameters, nested configurable types should
  be their .Config type since you pass configs, not instances.

  Examples:
    ```
    DataPreprocessor -> DataPreprocessor.Config | DataPreprocessor.ConfigDict
    Model -> Model.Config | Model.ConfigDict
    int -> int (unchanged, primitive)
    list[Model] -> list[Model.Config | Model.ConfigDict]
    str | Model -> str | Model.Config | Model.ConfigDict
    ```
  """
  if is_leaf:
    return type_str

  if aliases is None:
    aliases = set()

  # Use AST to parse and transform the type string safely
  try:
    # mode='eval' is for single expressions
    node = ast.parse(type_str, mode="eval").body
    transformed = _transform_ast_node(node, aliases, configurable_names, stored=stored)
    return ast.unparse(transformed)
  except Exception:  # noqa: BLE001
    # Fallback to simple logic if parsing fails
    config_dict = "" if stored else " | {0}.ConfigDict"
    if type_str.endswith(".Type"):
      base = type_str.removesuffix(".Type")
      return f"{base}.Config{config_dict.format(base)} | {base}.Type"
    if _should_transform_to_config(type_str, aliases, configurable_names):
      return f"{type_str}.Config{config_dict.format(type_str)} | {type_str}"
    return type_str


def _transform_ast_node_override(
  node: ast.expr, aliases: set[str], configurable_names: set[str] | None = None
) -> ast.expr:
  """Recursively transform an AST type node for OverridesDict."""
  # Handle A | B (Python 3.10+ unions)
  if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
    return ast.BinOp(
      left=_transform_ast_node_override(node.left, aliases, configurable_names),
      op=ast.BitOr(),
      right=_transform_ast_node_override(node.right, aliases, configurable_names),
    )

  # Handle containers: list[T], Union[T1, T2], etc.
  if isinstance(node, ast.Subscript):
    # Special case: Type[T] -> Type[T] (don't transform)
    if isinstance(node.value, ast.Name) and node.value.id in ("Type", "type"):
      return node

    # Transform the slice (the part inside [])
    if isinstance(node.slice, ast.Tuple):
      new_elts = [
        _transform_ast_node_override(elt, aliases, configurable_names)
        for elt in node.slice.elts
      ]
      new_slice: ast.expr = ast.Tuple(elts=new_elts, ctx=ast.Load())
    else:
      new_slice = _transform_ast_node_override(node.slice, aliases, configurable_names)

    return ast.Subscript(
      value=node.value,
      slice=new_slice,
      ctx=ast.Load(),
    )

  # Leaf type (Name or Attribute)
  if isinstance(node, (ast.Name, ast.Attribute)):
    type_str = ast.unparse(node)

    # Check for .Type suffix
    if type_str.endswith(".Type"):
      base_str = type_str.removesuffix(".Type")
      import contextlib

      with contextlib.suppress(Exception):
        new_node = ast.parse(base_str, mode="eval").body
        if isinstance(new_node, (ast.Name, ast.Attribute)):
          config_attr = ast.Attribute(value=new_node, attr="Config", ctx=ast.Load())
          dict_attr = ast.Attribute(value=new_node, attr="ConfigDict", ctx=ast.Load())
          type_attr = ast.Attribute(value=new_node, attr="Type", ctx=ast.Load())
          inner = ast.BinOp(left=new_node, op=ast.BitOr(), right=config_attr)
          inner2 = ast.BinOp(left=inner, op=ast.BitOr(), right=dict_attr)
          return ast.BinOp(left=inner2, op=ast.BitOr(), right=type_attr)

    if _should_transform_to_config(type_str, aliases, configurable_names):
      # Transform to type[T] | T.Config | T.ConfigDict
      type_attr = ast.Subscript(
        value=ast.Name(id="type", ctx=ast.Load()), slice=node, ctx=ast.Load()
      )
      config_attr = ast.Attribute(value=node, attr="Config", ctx=ast.Load())
      dict_attr = ast.Attribute(value=node, attr="ConfigDict", ctx=ast.Load())

      # (type[T] | T.Config) | T.ConfigDict
      inner_union = ast.BinOp(left=type_attr, op=ast.BitOr(), right=config_attr)
      return ast.BinOp(left=inner_union, op=ast.BitOr(), right=dict_attr)

  return node


def _transform_to_override_type(
  type_str: str,
  aliases: set[str] | None = None,
  is_leaf: bool = False,
  configurable_names: set[str] | None = None,
) -> str:
  """Transform a type to its override variant for OverridesDict.

  Override values differ from Config values: instead of passing a .Config
  instance, you can pass the class itself or a .Config/.ConfigDict.
  """
  if is_leaf:
    return type_str

  if aliases is None:
    aliases = set()

  try:
    node = ast.parse(type_str, mode="eval").body
    transformed = _transform_ast_node_override(node, aliases, configurable_names)
    return ast.unparse(transformed)
  except Exception:  # noqa: BLE001
    if type_str.endswith(".Type"):
      base = type_str.removesuffix(".Type")
      return f"{base} | {base}.Config | {base}.ConfigDict | {base}.Type"
    if _should_transform_to_config(type_str, aliases, configurable_names):
      return f"type[{type_str}] | {type_str}.Config | {type_str}.ConfigDict"
    return type_str


_OVERRIDE_IGNORE = "  # pyright: ignore[reportIncompatibleVariableOverride]"


def _overrides_parent(
  info: ConfigurableInfo, configurable_names: set[str] | None
) -> bool:
  """Whether the class's nested Config types replace a configurable parent's.

  A subclass's Config, ConfigDict and OverridesDict are not subtypes of its
  parent's: they describe a different class with different fields. Fields
  accept either, as ``MakeableModel[Base]`` is covariant, so only the
  attribute override itself needs to be marked.
  """
  names = configurable_names or set()
  return any(base.split("[", 1)[0] in names for base in info.bases)


def _generate_config_dict(
  info: ConfigurableInfo,
  indent: int = 4,
  name: str = "ConfigDict",
  aliases: set[str] | None = None,
  configurable_names: set[str] | None = None,
) -> str:
  """Generate the ConfigDict TypedDict."""
  if aliases is None:
    aliases = set()

  lines: list[str] = []
  prefix = " " * indent
  noqa = "  # noqa: N801" if name.startswith("_") else ""
  if info.is_class and _overrides_parent(info, configurable_names):
    noqa = _OVERRIDE_IGNORE
  lines.append(f"{prefix}class {name}(TypedDict, total=False):{noqa}")

  # Generate docstring for ConfigDict
  doc_section = _generate_params_doc_section(
    info.params, aliases=aliases, configurable_names=configurable_names
  )
  if doc_section:
    lines.append(
      _format_docstring(
        f"Configuration dictionary for {info.name}.",
        [doc_section],
        indent=indent + 4,
      )
    )

  if not info.params:
    lines.append(f"{prefix}    pass")
  else:
    for param in info.params:
      config_type = _transform_to_config_type(
        param.type_annotation,
        aliases,
        is_leaf=param.is_leaf,
        configurable_names=configurable_names,
      )
      lines.append(f"{prefix}    {param.name}: {config_type}")

  return "\n".join(lines)


def _generate_overrides_dict(
  info: ConfigurableInfo,
  aliases: set[str] | None = None,
  configurable_names: set[str] | None = None,
) -> str:
  """Generate an OverridesDict TypedDict for specialization via __class_getitem__.

  Specialization passes either a class itself (type[T]) or a config instance —
  so override values are typed as `type[T] | T.Config | T.ConfigDict`.
  Primitive fields stay unchanged.
  """
  if aliases is None:
    aliases = set()

  lines: list[str] = []
  marker = _OVERRIDE_IGNORE if _overrides_parent(info, configurable_names) else ""
  lines.append(f"    class OverridesDict(TypedDict, total=False):{marker}")
  lines.append(f'        """Specialization overrides for {info.name}[{{...}}]."""')

  if not info.params:
    lines.append("        pass")
  else:
    for param in info.params:
      override_type = _transform_to_override_type(
        param.type_annotation,
        aliases,
        is_leaf=param.is_leaf,
        configurable_names=configurable_names,
      )
      lines.append(f"        {param.name}: {override_type}")

  return "\n".join(lines)


def _generate_config_class(
  info: ConfigurableInfo, aliases: set[str], configurable_names: set[str]
) -> str:
  """Generate the Config class stub."""
  lines: list[str] = []

  # Determine make() return type
  if info.is_class:
    make_return = info.return_type
    if info.type_params:
      make_return += f"[{', '.join(info.type_params)}]"
  # For functions, make() returns a callable
  elif info.call_params:
    call_param_types = ", ".join(t for _, t, _ in info.call_params)
    make_return = f"Callable[[{call_param_types}], {info.return_type}]"
  else:
    make_return = f"Callable[[], {info.return_type}]"

  marker = (
    _OVERRIDE_IGNORE
    if info.is_class and _overrides_parent(info, configurable_names)
    else ""
  )
  lines.append(f"    class Config(_NCMakeableModel[{make_return}]):{marker}")

  # Generate docstring for Config class: params + original docstring
  doc_section = _generate_params_doc_section(
    info.params, aliases=aliases, configurable_names=configurable_names
  )

  # Prepare the description part: "Configuration class for X.\n\nOriginal docstring"
  description = f"Configuration class for {info.name}."
  if info.docstring:
    description += f"\n\n{info.docstring}"

  lines.append(
    _format_docstring(description, [doc_section] if doc_section else None, indent=8)
  )

  if not info.params:
    lines.append("        def __init__(self) -> None: ...")
    # make() method - marked as override since MakeableModel defines it
    lines.append("        @override")
    lines.append(f"        def make(self) -> {make_return}: ...")
  else:
    # Field declarations: what a validated Config holds.
    for param in info.params:
      config_type = _transform_to_config_type(
        param.type_annotation,
        aliases,
        is_leaf=param.is_leaf,
        configurable_names=configurable_names,
        stored=True,
      )
      lines.append(f"        {param.name}: {config_type}")

    # Build the two __init__ overloads:
    # Overload 1: strict — exactly as declared (required fields required, optional have defaults)
    # Overload 2: all-optional — same types, every param has a default of ...
    #   This lets post-specialization calls like Foo[{...}].Config(some_param=x) pass pyright,
    #   because pyright resolves Foo[{...}] back to type[Foo] and the strict overload would fail.
    #   ParamSpec cannot solve this: there is no "partial ParamSpec" in Python's type system.
    strict_params: list[str] = []
    optional_params: list[str] = []
    has_required_params = False
    for param in info.params:
      config_type = _transform_to_config_type(
        param.type_annotation,
        aliases,
        is_leaf=param.is_leaf,
        configurable_names=configurable_names,
      )
      default_str = _format_default(param.default_value)
      has_required_params |= not default_str
      strict_params.append(f"{param.name}: {config_type}{default_str}")
      optional_params.append(f"{param.name}: {config_type} = ...")

    strict_sig = ", ".join(strict_params)
    optional_sig = ", ".join(optional_params)

    if not has_required_params:
      lines.append(f"        def __init__(self, *, {strict_sig}) -> None: ...")
    else:
      lines.append("        @overload")
      lines.append(f"        def __init__(self, *, {strict_sig}) -> None: ...")
      lines.append("        @overload")
      lines.append(f"        def __init__(self, *, {optional_sig}) -> None: ...")
      lines.append("        def __init__(self, **_kwargs: Any) -> None: ...")

    # Add docstring to __init__ to prevent fallback to BaseModel.__init__ docstring
    if doc_section:
      lines.append(
        _format_docstring(
          f"Initialize configuration for {info.name}.", [doc_section], indent=8
        )
      )

    # make() method - marked as override since MakeableModel defines it
    lines.append("        @override")
    lines.append(f"        def make(self) -> {make_return}: ...")

  return "\n".join(lines)


def _generate_class_stub(  # noqa: PLR0914
  info: ConfigurableInfo, aliases: set[str], configurable_names: set[str]
) -> str:
  """Generate stub for a @configurable decorated class."""
  lines: list[str] = []

  type_params = (
    f"[{', '.join(info.type_param_declarations)}]" if info.type_params else ""
  )
  kept_bases = tuple(
    base
    for base in info.bases
    if not (base.startswith("Generic[") or base.startswith("typing.Generic["))
  )
  bases = f"({', '.join(kept_bases)})" if kept_bases else ""
  lines.append(f"class {info.name}{type_params}{bases}:")

  doc_section = _generate_params_doc_section(
    info.params, aliases=aliases, configurable_names=configurable_names
  )
  extra = [doc_section] if doc_section else None
  lines.append(_format_docstring(info.docstring, extra, indent=4))
  lines.append(
    _generate_config_dict(info, aliases=aliases, configurable_names=configurable_names)
  )
  lines.append(
    _generate_overrides_dict(
      info, aliases=aliases, configurable_names=configurable_names
    )
  )
  lines.append(_generate_config_class(info, aliases, configurable_names))

  # Instance attributes and __init__ describe the target class itself, which
  # receives made objects (an Optimizer, a bound function), not Configs.
  if info.params:
    for param in info.params:
      lines.append(f"    {param.name}: {param.type_annotation}")

  # __init__ signature
  if info.params:
    param_by_name = {param.name: param for param in info.params}
    call_by_name = {name: (ann, default) for name, ann, default in info.call_params}
    ordered_names = info.signature_order or [param.name for param in info.params]
    init_params: list[tuple[str, str, str]] = []
    for name in ordered_names:
      if name in param_by_name:
        param = param_by_name[name]
        rendered = (
          f"{name}: {param.type_annotation}{_format_default(param.default_value)}"
        )
        kind = info.parameter_kinds.get(name, param.kind)
      elif name in call_by_name:
        ann, default = call_by_name[name]
        rendered = f"{name}: {ann}{_format_default(default)}"
        kind = info.parameter_kinds.get(name, "positional_or_keyword")
      else:
        continue
      if name in info.keyword_only:
        kind = "keyword_only"
      init_params.append((name, rendered, kind))
    init_sig = _format_typed_signature("self", init_params)
    lines.append(f"    def __init__({init_sig}) -> None: ...")
  else:
    lines.append("    def __init__(self) -> None: ...")

  # Presets via brackets: MyClass["param": value] or MyClass[{"param": value}].
  # Type checkers do not check the subscript, so the argument is Any (a typed
  # one would make every configurable subclass an incompatible override); the
  # type[Self] return keeps the preset typed as the class itself.
  if not info.type_params:
    lines.append("    @classmethod")
    lines.append("    def __class_getitem__(cls, overrides: Any) -> type[Self]: ...")

  return "\n".join(lines)


def _generate_function_stub(
  info: ConfigurableInfo, aliases: set[str], configurable_names: set[str]
) -> str:
  """Generate stub for a @configurable decorated function."""
  lines: list[str] = []
  stem = _stub_stem(info)

  # ``fn.Type``: in annotations, the made (bound) function. As a value it is also
  # a preset handle like ``fn`` itself: ``fn.Type["k": v].Config()``,
  # ``fn.Type["k": v](x)`` and chained presets resolve through these members.
  lines.append(f"class _{stem}_Bound:  # noqa: N801")
  lines.append('    """Bound function with hyperparameters as attributes."""')
  # These name classes defined later (Config's base needs Bound, so no order
  # avoids it). Type checkers resolve forward references anywhere in a stub;
  # ruff only in annotations, hence the noqa.
  lines.append(f"    Type = _{stem}_Bound  # noqa: F821")
  lines.append(f"    Config = _{stem}_Config  # noqa: F821")
  lines.append(f"    ConfigDict = _{stem}_ConfigDict  # noqa: F821")
  if info.owner is None:
    new_sig = _format_typed_signature("cls", _function_call_params(info))
    lines.append(f"    def __new__({new_sig}) -> {_function_result_type(info)}: ...")
  lines.append("    @property")
  lines.append("    def keywords(self) -> Mapping[str, Any]: ...")

  for param in info.params:
    # A bound function holds made values (an Optimizer, not its Config).
    lines.append("    @property")
    lines.append(f"    def {param.name}(self) -> {param.type_annotation}: ...")

  call_params: list[tuple[str, str, str]] = []
  if info.receiver_type:
    call_params.append((
      "instance",
      f"instance: {info.receiver_type}",
      "positional_or_keyword",
    ))
  for name, type_ann, default in info.call_params:
    if default:
      call_params.append((
        name,
        f"{name}: {type_ann} = ...",
        info.parameter_kinds.get(name, "positional_or_keyword"),
      ))
    else:
      call_params.append((
        name,
        f"{name}: {type_ann}",
        info.parameter_kinds.get(name, "positional_or_keyword"),
      ))
  if info.signature_order:
    call_by_name = {name: item for item in call_params for name in (item[0],)}
    ordered_call_params = ([call_by_name["instance"]] if info.receiver_type else []) + [
      call_by_name[name] for name in info.signature_order if name in call_by_name
    ]
  else:
    ordered_call_params = call_params
  call_sig = _format_typed_signature("self", ordered_call_params)
  lines.append(f"    def __call__({call_sig}) -> {_function_result_type(info)}: ...")
  lines.append("    @classmethod")
  lines.append("    def __class_getitem__(cls, item: Any) -> type[Self]: ...")

  lines.append("")

  # Generate the ConfigDict
  config_dict_name = f"_{stem}_ConfigDict"
  lines.append(
    _generate_config_dict(
      info,
      indent=0,
      name=config_dict_name,
      aliases=aliases,
      configurable_names=configurable_names,
    )
  )

  lines.append("")

  # Generate Config class
  lines.append(f"class _{stem}_Config(_NCMakeableModel[_{stem}_Bound]):  # noqa: N801")

  doc_section = _generate_params_doc_section(
    info.params, aliases=aliases, configurable_names=configurable_names
  )
  description = f"Configuration class for {info.name}."
  if info.docstring:
    description += f"\n\n{info.docstring}"
  lines.append(
    _format_docstring(description, [doc_section] if doc_section else None, indent=4)
  )

  if not info.params:
    lines.append("    pass")
  else:
    for param in info.params:
      # Config fields: what a validated Config holds.
      config_type = _transform_to_config_type(
        param.type_annotation,
        aliases,
        is_leaf=param.is_leaf,
        configurable_names=configurable_names,
        stored=True,
      )
      lines.append(f"    {param.name}: {config_type}")

    # __init__
    init_params: list[str] = []
    for param in info.params:
      config_type = _transform_to_config_type(
        param.type_annotation,
        aliases,
        is_leaf=param.is_leaf,
        configurable_names=configurable_names,
      )
      default_str = _format_default(param.default_value)
      init_params.append(f"{param.name}: {config_type}{default_str}")

    init_sig = ", ".join(init_params)
    lines.append(f"    def __init__(self, *, {init_sig}) -> None: ...")

    if doc_section:
      lines.append(
        _format_docstring(
          f"Initialize configuration for {info.name}.", [doc_section], indent=4
        )
      )

    lines.append("    @override")
    lines.append(f"    def make(self) -> _{stem}_Bound: ...")

  lines.append("")
  wrapper_start = len(lines)

  # Generate the function wrapper as a CLASS matching the runtime behavior
  # of type[ConfigurableFunc] but with specific attributes.
  lines.append(f"class {info.name}:  # noqa: N801")
  lines.append(f"    Type = _{stem}_Bound")
  lines.append(f"    Config = _{stem}_Config")
  lines.append(f"    ConfigDict = {config_dict_name}")
  lines.append("    @classmethod")
  lines.append("    def __class_getitem__(cls, item: Any) -> Any: ...")

  # Expose default hyperparameters as CLASS attributes
  for param in info.params:
    if param.default_value is not None:
      config_type = _transform_to_config_type(
        param.type_annotation,
        aliases,
        is_leaf=param.is_leaf,
        configurable_names=configurable_names,
        stored=True,
      )
      lines.append(f"    {param.name}: ClassVar[{config_type}]")

  # __new__ to handle call behavior
  new_sig = _format_typed_signature("cls", _function_call_params(info))
  lines.append(f"    def __new__({new_sig}) -> {_function_result_type(info)}: ...")

  if info.owner is not None:
    lines = lines[:wrapper_start]
  return "\n".join(lines)


def _function_call_params(info: ConfigurableInfo) -> list[tuple[str, str, str]]:
  """Parameters of a direct call to a configurable function, in source order."""
  call_by_name = {
    name: (type_ann, default) for name, type_ann, default in info.call_params
  }
  hyper_by_name = {param.name: param for param in info.params}
  all_names = info.signature_order or [*call_by_name, *hyper_by_name]
  all_params: list[tuple[str, str, str]] = []
  for name in all_names:
    if name in call_by_name:
      type_ann, default = call_by_name[name]
      rendered = f"{name}: {type_ann}{_format_default(default)}"
      kind = info.parameter_kinds.get(name, "positional_or_keyword")
    elif name in hyper_by_name:
      param = hyper_by_name[name]
      rendered = (
        f"{name}: {param.type_annotation}{_format_default(param.default_value)}"
      )
      kind = info.parameter_kinds.get(name, param.kind)
    else:
      continue
    if name in info.keyword_only:
      kind = "keyword_only"
    all_params.append((name, rendered, kind))
  return all_params


def _generate_method_wrapper(
  info: ConfigurableInfo, aliases: set[str], configurable_names: set[str]
) -> str:
  """Generate the callable class nested under a method's owning class."""
  stem = _stub_stem(info)
  lines = [
    f"class {info.name}:",
    f"    Type = _{stem}_Bound",
    f"    Config = _{stem}_Config",
    f"    ConfigDict = _{stem}_ConfigDict",
    "    @classmethod",
    "    def __class_getitem__(cls, item: Any) -> Any: ...",
  ]
  for param in info.params:
    if param.default_value is not None:
      config_type = _transform_to_config_type(
        param.type_annotation,
        aliases,
        is_leaf=param.is_leaf,
        configurable_names=configurable_names,
        stored=True,
      )
      lines.append(f"    {param.name}: ClassVar[{config_type}]")

  all_params: list[tuple[str, str, str]] = []
  for name, type_ann, default in info.call_params:
    rendered = f"{name}: {type_ann}" + (" = ..." if default else "")
    all_params.append((
      name,
      rendered,
      info.parameter_kinds.get(name, "positional_or_keyword"),
    ))
  for param in info.params:
    rendered = (
      f"{param.name}: {param.type_annotation}{_format_default(param.default_value)}"
    )
    all_params.append((
      param.name,
      rendered,
      info.parameter_kinds.get(param.name, param.kind),
    ))

  if info.signature_order:
    all_by_name = {name: item for item in all_params for name in (item[0],)}
    all_params = [
      all_by_name[name] for name in info.signature_order if name in all_by_name
    ]
  signature = _format_typed_signature("cls", all_params)
  lines.append(f"    def __new__({signature}) -> {_function_result_type(info)}: ...")
  return "\n".join(lines)


def _extract_imports(tree: ast.Module) -> tuple[list[str], list[str]]:
  """Extract imports from AST tree."""
  future_imports: list[str] = []
  other_imports: list[str] = []

  for node in tree.body:
    if isinstance(node, ast.ImportFrom):
      if node.module == "__future__":
        future_imports.append(ast.unparse(node))
      else:
        other_imports.append(ast.unparse(node))
    elif isinstance(node, ast.Import):
      other_imports.append(ast.unparse(node))
    elif isinstance(node, ast.If):
      # Include TYPE_CHECKING blocks
      test_source = ast.unparse(node.test)
      if "TYPE_CHECKING" in test_source:
        other_imports.append(ast.unparse(node))

  return future_imports, other_imports


def _is_wrap_external_call(
  node: ast.expr, wrap_aliases: set[str] | None = None
) -> bool:
  """Check if an expression is a call to wrap_external or wrap."""
  aliases = wrap_aliases or {"wrap_external", "wrap"}
  if not isinstance(node, ast.Call):
    return False
  func = node.func
  return (isinstance(func, ast.Name) and func.id in aliases) or (
    isinstance(func, ast.Attribute) and func.attr in aliases
  )


def _is_allowed_decorator(node: ast.expr, allowed_names: set[str]) -> bool:
  """Check if a decorator is in the allowed list, handling calls like @dataclass()."""
  if isinstance(node, ast.Name):
    return node.id in allowed_names
  if isinstance(node, ast.Attribute):
    return node.attr in allowed_names
  if isinstance(node, ast.Call):
    return _is_allowed_decorator(node.func, allowed_names)
  return False


def _generate_non_configurable_class_stub(
  node: ast.ClassDef,
  method_infos: dict[str, ConfigurableInfo] | None = None,
  aliases: set[str] | None = None,
  configurable_names: set[str] | None = None,
) -> str:
  """Generate a stub for a non-configurable class."""
  method_infos = method_infos or {}
  aliases = aliases or set()
  configurable_names = configurable_names or set()
  # Common class decorators that affect typing/structure
  allowed_class_decorators = {
    "dataclass",
    "final",
    "runtime_checkable",
    "sealed",
  }
  filtered_class_decorators: list[ast.expr] = [
    d for d in node.decorator_list if _is_allowed_decorator(d, allowed_class_decorators)
  ]

  stub_body: list[ast.stmt] = []
  for item in node.body:
    if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
      if item.name in method_infos:
        method_stub = _generate_method_wrapper(
          method_infos[item.name], aliases, configurable_names
        )
        stub_body.append(ast.parse(method_stub).body[0])
        continue
      # Filter decorators to keep only standard ones in stubs
      allowed_decorators = {
        "property",
        "classmethod",
        "staticmethod",
        "abstractmethod",
        "override",
      }
      filtered_decorators: list[ast.expr] = [
        d for d in item.decorator_list if _is_allowed_decorator(d, allowed_decorators)
      ]

      # Replace method body with ... but keep docstring
      method_body: list[ast.stmt] = []
      if (
        item.body
        and isinstance(item.body[0], ast.Expr)
        and isinstance(item.body[0].value, ast.Constant)
      ):
        # Keep docstring
        method_body.append(item.body[0])
      method_body.append(ast.Expr(value=ast.Constant(value=...)))

      # We use cast(Any, ...) because basedpyright cannot statically verify that type(item)
      # is a constructor that accepts these specific arguments.
      stub_method = cast("Any", type(item))(
        name=item.name,
        args=item.args,
        body=method_body,
        decorator_list=filtered_decorators,
        returns=item.returns,
        type_comment=item.type_comment,
        type_params=getattr(item, "type_params", []),
        lineno=item.lineno,
        col_offset=item.col_offset,
      )
      stub_body.append(stub_method)
    elif isinstance(item, ast.AnnAssign):
      # Skip 'Config' annotations - they're for @configurable classes
      if isinstance(item.target, ast.Name) and item.target.id == "Config":
        continue
      stub_item = ast.AnnAssign(
        target=item.target,
        annotation=item.annotation,
        value=ast.Constant(value=...) if item.value else None,
        simple=item.simple,
        lineno=item.lineno,
        col_offset=item.col_offset,
      )
      stub_body.append(stub_item)
    elif isinstance(item, ast.Assign):
      stub_item = ast.Assign(
        targets=item.targets,
        value=ast.Constant(value=...),
        type_comment=item.type_comment,
        lineno=item.lineno,
        col_offset=item.col_offset,
      )
      stub_body.append(stub_item)
    elif isinstance(item, ast.Pass):
      stub_body.append(item)
    elif isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant):
      # Keep docstrings
      stub_body.append(item)

  if not stub_body:
    stub_body = [ast.Pass()]

  stub_class = ast.ClassDef(
    name=node.name,
    bases=node.bases,
    keywords=node.keywords,
    body=stub_body,
    decorator_list=filtered_class_decorators,
    type_params=getattr(node, "type_params", []),
    lineno=node.lineno,
    col_offset=node.col_offset,
  )
  return ast.unparse(stub_class)


def _extract_public_items(
  tree: ast.Module,
  configurable_names: set[str],
  infos: list[ConfigurableInfo],
  aliases: set[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
  """Extract all public (non-configurable) items from source.

  Returns:
      (class_stubs, function_stubs, constant_stubs)
  """
  if aliases is None:
    aliases = set()

  class_stubs: list[str] = []
  function_stubs: list[str] = []
  constant_stubs: list[str] = []
  methods_by_owner: dict[str, dict[str, ConfigurableInfo]] = {}
  for info in infos:
    if info.owner is not None:
      methods_by_owner.setdefault(info.owner, {})[info.name] = info

  for node in tree.body:
    # Skip private items
    if isinstance(node, ast.ClassDef):
      if node.name.startswith("_") or node.name in configurable_names:
        continue
      class_stubs.append(
        _generate_non_configurable_class_stub(
          node,
          methods_by_owner.get(node.name),
          aliases,
          configurable_names,
        )
      )

    elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
      # Skip private and configurable functions
      if node.name.startswith("_") or node.name in configurable_names:
        continue
      # Generate stub for non-configurable function
      stub_func = cast("Any", type(node))(
        name=node.name,
        args=node.args,
        body=[ast.Expr(value=ast.Constant(value=...))],
        decorator_list=[],
        returns=node.returns,
        type_comment=node.type_comment,
        type_params=getattr(node, "type_params", []),
        lineno=node.lineno,
        col_offset=node.col_offset,
      )
      function_stubs.append(ast.unparse(stub_func))

    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
      # Type-annotated constants/type aliases
      if not node.target.id.startswith("_"):
        # For stubs: just "name: type" without value, or "name: type = ..." if has default
        name = node.target.id
        type_str = ast.unparse(node.annotation)
        if node.value is not None:
          # Always use ... for annotated constants to avoid value dependencies
          constant_stubs.append(f"{name}: {type_str} = ...")
        else:
          constant_stubs.append(f"{name}: {type_str}")

    elif isinstance(node, ast.Assign):
      # Simple assignments (constants/type aliases)
      for target in node.targets:
        if not isinstance(target, ast.Name) or target.id.startswith("_"):
          continue

        # Skip wrap_external calls - they are handled in configurable_stubs
        if _is_wrap_external_call(node.value, aliases):
          continue

        # Check if we know this is a type alias
        is_alias = target.id in aliases
        value_str = ast.unparse(node.value)

        if is_alias:
          constant_stubs.append(f"{target.id} = {value_str}")
        elif "[" in value_str or (
          value_str and value_str[0].isupper() and not value_str.startswith(('"', "'"))
        ):
          # Fallback heuristic: exclude string literals starting with quote
          constant_stubs.append(f"{target.id} = {value_str}")
        else:
          constant_stubs.append(f"{target.id}: ...")
        break

    # Skip if __name__ == "__main__": blocks (they're ast.If nodes, handled implicitly by not matching)

  return class_stubs, function_stubs, constant_stubs


def _generate_configurable_stubs(
  infos: list[ConfigurableInfo], aliases: set[str], configurable_names: set[str]
) -> list[str]:

  stubs: list[str] = []
  for info in infos:
    if info.is_wrapped:
      # For wrapped items, the target IS the config class itself
      lines = [
        f"class {info.name}(_NCMakeableModel[{info.return_type}]):",
        "    def __init__(self, **kwargs: Any) -> None: ...",
        "    @override",
        f"    def make(self) -> {info.return_type}: ...",
      ]
      stubs.append("\n".join(lines))
    elif info.is_class:
      stubs.append(_generate_class_stub(info, aliases, configurable_names))
    else:
      stubs.append(_generate_function_stub(info, aliases, configurable_names))
  return stubs


def _assemble_stub_content(
  import_lines: list[str],
  public_constants: list[str],
  public_funcs: list[str],
  public_classes: list[str],
  configurable_stubs: list[str],
) -> str:
  """Assemble the final stub file content."""
  lines: list[str] = []
  lines.append('"""Auto-generated type stubs for @configurable decorators.')
  lines.append("")
  lines.append("Do not edit manually - regenerate with: nonfig-stubgen <path>")
  lines.append('"""')
  lines.append("")

  lines.extend(import_lines)

  if public_constants:
    lines.append("")
    lines.extend(public_constants)

  for func_stub in public_funcs:
    lines.append("")
    lines.append(func_stub)

  for class_stub in public_classes:
    lines.append("")
    lines.append(class_stub)

  for stub in configurable_stubs:
    lines.append("")
    lines.append(stub)

  return "\n".join(lines).rstrip() + "\n"


def _build_import_section(
  tree: ast.Module,
  all_stubs: str,
  used_names: set[str],
) -> list[str]:
  """Build the import section for the stub file."""
  lines: list[str] = []

  has_callable = "Callable" in all_stubs
  has_default = "DEFAULT" in all_stubs

  # Extract and filter source imports
  future_imports, other_imports = _extract_imports(tree)

  # Filter out top-level nonfig imports that we regenerate, but keep TYPE_CHECKING blocks
  # regardless of what they contain (they will be filtered by usage later)
  kept_other_imports: list[str] = []
  for imp in other_imports:
    if "from nonfig import" in imp:
      if imp.lstrip().startswith("if ") and "TYPE_CHECKING" in imp:
        kept_other_imports.append(imp)
    else:
      kept_other_imports.append(imp)
  other_imports = kept_other_imports

  # Track names already imported by generator stdlib sections
  std_imports: list[str] = []

  abc_names = [
    name
    for name, used in (
      ("Callable", has_callable),
      ("Mapping", "Mapping" in used_names),
      ("Coroutine", "Coroutine" in used_names),
    )
    if used
  ]
  if abc_names:
    std_imports.append(f"from collections.abc import {', '.join(abc_names)}")

  if "dataclass" in used_names:
    std_imports.append("from dataclasses import dataclass")

  typing_candidates = {
    "Annotated",
    "Any",
    "ClassVar",
    "Literal",
    "Protocol",
    "Self",
    "TypedDict",
    "Union",
    "final",
    "overload",
    "override",
    "runtime_checkable",
    "sealed",
  }

  used_typing: set[str] = {n for n in typing_candidates if n in used_names}
  if "@overload" in all_stubs:
    used_typing.add("overload")

  # Do not filter out typing names from user source unless they are generator-generated decorators
  already_imported: set[str] = {"Callable", "DEFAULT"}
  if "dataclass" in used_names:
    already_imported.add("dataclass")
  already_imported.update(used_typing)

  filtered_imports = _filter_imports(other_imports, used_names, already_imported)

  if any(
    "TYPE_CHECKING" in imp and imp.lstrip().startswith("if ")
    for imp in filtered_imports
  ):
    used_typing.add("TYPE_CHECKING")

  if used_typing:
    std_imports.append(f"from typing import {', '.join(sorted(used_typing))}")

  # Future imports first
  if future_imports:
    lines.extend(future_imports)
    lines.append("")

  if std_imports:
    lines.extend(std_imports)
    lines.append("")

  # nonfig imports
  nonfig_exports = {"DEFAULT", "Overrides", "Hyper", "Leaf"}
  used_nonfig = sorted(
    {n for n in nonfig_exports if n in used_names}
    | ({"DEFAULT"} if has_default else set())
  )
  nonfig_items = [*used_nonfig, "MakeableModel as _NCMakeableModel"]
  lines.append(f"from nonfig import {', '.join(nonfig_items)}")

  # Other filtered imports (user source imports)
  if filtered_imports:
    lines.append("")
    lines.extend(filtered_imports)

  return lines


def generate_stub_content(  # noqa: PLR0914
  infos: list[ConfigurableInfo],
  source_path: Path,
  aliases: set[str] | None = None,
) -> str:
  """Generate complete stub file content."""
  if aliases is None:
    aliases = set()

  source = source_path.read_text(encoding="utf-8")
  tree = ast.parse(source)

  decorated_names = {info.name for info in infos if info.owner is None}
  # Also count implicitly configured subclasses and configurable classes
  # imported from sibling modules: they matter as bases and field types.
  configurable_names = decorated_names | configurable_class_names(source_path, tree)
  wrapped_names = {info.name for info in infos if info.is_wrapped}
  # Known non-configurable names keep their type; unknown PascalCase names
  # (e.g. from installed packages) are still assumed to be configurable.
  plain_names = plain_type_names(source_path, tree) - configurable_names
  transform_aliases = aliases | wrapped_names | plain_names

  public_classes, public_funcs, public_constants = _extract_public_items(
    tree, decorated_names, infos, aliases
  )

  if not infos and not public_classes and not public_funcs and not public_constants:
    return ""

  configurable_stubs = _generate_configurable_stubs(
    infos, transform_aliases, configurable_names
  )

  dependent_classes: list[str] = []
  independent_classes: list[str] = []
  available_bases = set(decorated_names)
  for class_stub in public_classes:
    parsed = ast.parse(class_stub).body[0]
    depends_on_configurable = isinstance(parsed, ast.ClassDef) and any(
      local_base_name(base) in available_bases for base in parsed.bases
    )
    (dependent_classes if depends_on_configurable else independent_classes).append(
      class_stub
    )
    if depends_on_configurable and isinstance(parsed, ast.ClassDef):
      available_bases.add(parsed.name)
  public_classes = independent_classes
  configurable_stubs.extend(dependent_classes)

  # Combine all stubs to collect used names
  all_stubs = "\n\n".join(
    configurable_stubs + public_classes + public_funcs + public_constants
  )
  used_names = _collect_used_names(all_stubs)
  used_names.update({"MakeableModel"})

  import_lines = _build_import_section(tree, all_stubs, used_names)
  # Types used by fields inherited from classes in other modules.
  extra_imports = sorted({line for info in infos for line in info.extra_imports})
  if extra_imports:
    import_lines.extend(["", *extra_imports])

  return _assemble_stub_content(
    import_lines, public_constants, public_funcs, public_classes, configurable_stubs
  )


def generate_stub_for_file(path: Path) -> Path | None:
  """Generate a .pyi stub file for a Python source file.

  Only generates stubs for files that have @configurable decorated items.
  When a stub is generated, it includes ALL public items (not just configurables)
  to ensure the stub is complete for type checkers.

  Args:
      path: Path to the Python source file

  Returns:
      Path to generated stub file, or None if no configurables found
  """
  infos, aliases = scan_module(path)
  if not infos:
    return None

  content = generate_stub_content(infos, path, aliases)
  if not content:
    return None

  stub_path = path.with_suffix(".pyi")
  stub_path.write_text(content, encoding="utf-8")
  return stub_path


def generate_stubs_for_directory(directory: Path, recursive: bool = True) -> list[Path]:
  """Generate stub files for all Python files in a directory.

  Args:
      directory: Directory to scan
      recursive: Whether to scan subdirectories

  Returns:
      List of generated stub file paths
  """
  generated: list[Path] = []

  pattern = "**/*.py" if recursive else "*.py"
  for py_file in directory.glob(pattern):
    # Skip private modules but not dunder files like __init__.py
    if py_file.name.startswith("_") and not py_file.name.startswith("__"):
      continue
    stub_path = generate_stub_for_file(py_file)
    if stub_path:
      generated.append(stub_path)

  return generated
