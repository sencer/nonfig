"""The README's Python examples run, in order, in one namespace.

A block preceded by ``<!-- readme-test: skip ... -->`` is illustrative only
(for example, it reads files that do not exist).
"""

from pathlib import Path
import re
import textwrap

import pytest

README = Path(__file__).resolve().parent.parent / "README.md"
_BLOCK = re.compile(
  r"(?P<skip><!-- readme-test: skip[^>]*-->\s*)?```python\n(?P<code>.*?)```", re.S
)


def _blocks() -> list[tuple[int, str, bool]]:
  text = README.read_text(encoding="utf-8")
  return [
    (text.count("\n", 0, match.start("code")) + 1, match["code"], bool(match["skip"]))
    for match in _BLOCK.finditer(text)
  ]


def test_readme_examples_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.chdir(tmp_path)
  namespace: dict[str, object] = {"__name__": "readme"}
  blocks = _blocks()
  assert blocks, "README has no Python examples"
  for line, code, skip in blocks:
    compiled = compile(textwrap.dedent(code), f"README.md:{line}", "exec")
    if not skip:
      exec(compiled, namespace)  # noqa: S102 - running our own documentation.
