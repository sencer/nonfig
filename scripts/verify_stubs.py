import difflib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main() -> None:
  """Generate and check stubs without touching the working tree."""
  if shutil.which("basedpyright") is None:
    print("Error: basedpyright must be installed.")
    sys.exit(1)
  root = Path(__file__).parent.parent
  examples = root / "examples"
  with tempfile.TemporaryDirectory() as temp:
    copied = Path(temp) / "examples"
    shutil.copytree(examples, copied)
    for stub in copied.rglob("*.pyi"):
      stub.unlink()
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    try:
      subprocess.run(
        [sys.executable, "-m", "nonfig.cli.generate_stubs", str(copied)],
        check=True,
        env=env,
      )
      subprocess.run(
        [sys.executable, "-m", "ruff", "format", *copied.rglob("*.pyi")], check=True
      )
    except subprocess.CalledProcessError:
      sys.exit(1)
    expected = {
      p.relative_to(examples): p.read_bytes() for p in examples.rglob("*.pyi")
    }
    actual = {p.relative_to(copied): p.read_bytes() for p in copied.rglob("*.pyi")}
    if actual != expected:
      changed = sorted(expected.keys() | actual.keys())
      differences = [path for path in changed if expected.get(path) != actual.get(path)]
      print(f"Error: {len(differences)} generated stub(s) differ from workspace:")
      for path in differences:
        print(f"\n--- {path} (workspace)\n+++ {path} (generated)")
        before = expected.get(path, b"").decode("utf-8").splitlines(keepends=True)
        after = actual.get(path, b"").decode("utf-8").splitlines(keepends=True)
        print(
          "".join(
            difflib.unified_diff(before, after, fromfile=str(path), tofile=str(path))
          )
        )
      sys.exit(1)
    result = subprocess.run(
      [
        "basedpyright",
        *(str(path) for path in copied.rglob("*.pyi")),
        "--level",
        "error",
      ],
      check=False,
      env=env,
    )
    sys.exit(result.returncode)


if __name__ == "__main__":
  main()
