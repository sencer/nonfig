"""Regression tests for stub generator bug fixes."""

from __future__ import annotations

from pathlib import Path
import tempfile
from textwrap import dedent

from nonfig.stubs.generator import _assemble_stub_content, generate_stub_content
from nonfig.stubs.scanner import scan_module


def test_stub_assembly_preserves_equals_inside_literals() -> None:
  content = _assemble_stub_content(
    [],
    [],
    [],
    [],
    ["value: Literal['a=b']='a=b'"],
  )

  assert "Literal['a=b']" in content


def test_stub_generator_preserves_special_types():
  """
  Regression test: Ensure Optional, Union, and Literal are not transformed into .Config.

  Previously, the generator was greedily transforming anything PascalCase,
  resulting in 'Optional.Config | Optional.ConfigDict'.
  """
  source = dedent("""
        from typing import Optional, Union, Literal
        from nonfig import configurable, Hyper

        @configurable
        def my_func(
            a: Hyper[Optional[int]] = None,
            b: Hyper[Union[int, str]] = 1,
            c: Hyper[Literal["x", "y"]] = "x"
        ):
            pass
    """)

  with tempfile.NamedTemporaryFile(
    suffix=".py", mode="w", delete=False, encoding="utf-8"
  ) as tmp:
    tmp.write(source)
    tmp_path = Path(tmp.name)

  try:
    infos, aliases = scan_module(tmp_path)
    content = generate_stub_content(infos, tmp_path, aliases)

    # These should remain as standard typing constructs
    assert "a: Optional[int]" in content
    assert "b: Union[int, str]" in content
    assert "c: Literal['x', 'y']" in content

    # Negative check: confirm no greedy .Config transformation
    assert "Optional.Config" not in content
    assert "Union.Config" not in content
    assert "Literal.Config" not in content

  finally:
    if tmp_path.exists():
      tmp_path.unlink()


def test_stub_generator_consistent_config_types():
  """
  Regression test: Ensure class attributes and function properties use .Config types.

  Previously, some parts of the stub used the original type instead of the
  transformed .Config | .ConfigDict union.
  """
  source = dedent("""
        from nonfig import configurable, DEFAULT

        @configurable
        class Leaf:
            x: int = 1

        @configurable
        class Root:
            # This should be transformed in attributes and __init__
            leaf: Leaf = DEFAULT

        @configurable
        def outer(leaf: Leaf = DEFAULT):
            pass
    """)

  with tempfile.NamedTemporaryFile(
    suffix=".py", mode="w", delete=False, encoding="utf-8"
  ) as tmp:
    tmp.write(source)
    tmp_path = Path(tmp.name)

  try:
    infos, aliases = scan_module(tmp_path)
    content = generate_stub_content(infos, tmp_path, aliases)

    # 1. Check Root class attribute
    assert "leaf: Leaf.Config | Leaf.ConfigDict" in content

    # 2. Check outer function property (in _outer_Bound)
    assert "def leaf(self) -> Leaf.Config | Leaf.ConfigDict:" in content

    # 3. Check outer function __new__ parameter
    assert "leaf: Leaf.Config | Leaf.ConfigDict = DEFAULT" in content

  finally:
    if tmp_path.exists():
      tmp_path.unlink()
