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

    # 1. Config constructors accept any Config that makes a Leaf (subclass
    #    Configs included), a mapping, or a made instance
    assert "leaf: _NCMakeableModel[Leaf] | Leaf.ConfigDict | Leaf = DEFAULT" in content

    # 2. A validated Config holds a Config or an instance (never a mapping)
    assert "leaf: _NCMakeableModel[Leaf] | Leaf\n" in content

    # 3. Docstrings keep the readable spelling
    assert "leaf (Leaf.Config | Leaf.ConfigDict | Leaf)" in content

    # 4. Bound functions hold made values
    assert "def leaf(self) -> Leaf:" in content

    # 4. Calling the function directly takes a made value
    assert "def __new__(cls, leaf: Leaf = DEFAULT)" in content

  finally:
    if tmp_path.exists():
      tmp_path.unlink()
