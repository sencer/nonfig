"""What type checkers see in the module that defines configurable components.

``test_this_file_type_checks`` runs basedpyright (strict) on this file, so
every ``assert_type`` below is enforced, and every ``pyright: ignore`` marks an
error that must still occur (unnecessary ignores are errors).

In the defining module, ``@configurable`` leaves a class a plain class, and a
function gains typed ``.Config``, ``.Type`` and calls. A class's ``.Config`` is
dynamic: modules that import it see it fully typed through the stubs from
``nonfig-stubgen`` (see ``test_api_consistency``), but not this module.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess  # noqa: S404
import sys
from typing import assert_type

from nonfig import DEFAULT, Hyper, Leaf, MakeableModel, configurable
from nonfig.models import BoundFunction


@configurable
class Optimizer:
  def __init__(self, lr: float = 0.01) -> None:
    self.lr = lr


@configurable
class Adam(Optimizer):
  def __init__(self, lr: float = 0.001, eps: float = 1e-8) -> None:
    super().__init__(lr)
    self.eps = eps


@configurable
@dataclass
class Pipeline:
  optimizer: Optimizer = DEFAULT
  size: int = 1


@configurable
class Holder:
  def __init__(self, optimizer: Leaf[Optimizer], extra: Hyper[int] = 0) -> None:
    self.optimizer = optimizer
    self.extra = extra


@configurable
def process(data: list[int], *, window: Hyper[int] = 10) -> float:
  return sum(data[:window]) / window


@configurable
class UsesProcess:
  def __init__(self, fn: process.Type = DEFAULT) -> None:
    self.fn = fn


def describe(optimizer: Optimizer) -> float:
  return optimizer.lr


class TestClassesStayClasses:
  def test_construction(self) -> None:
    assert_type(Optimizer(lr=0.1), Optimizer)
    assert_type(Adam(eps=1.0), Adam)
    assert_type(Holder(Optimizer()).extra, int)

  def test_annotations_subclasses_and_isinstance(self) -> None:
    adam: Optimizer = Adam()
    assert isinstance(adam, Optimizer)
    assert describe(adam) == 0.001

  def test_dataclass_fields_and_default(self) -> None:
    pipeline = Pipeline()
    assert_type(pipeline.optimizer, Optimizer)
    assert_type(Pipeline(Adam(), size=2).size, int)
    assert isinstance(pipeline.optimizer, Optimizer)


class TestClassConfigNeedsStubs:
  def test_config_is_dynamic_in_the_defining_module(self) -> None:
    # Runtime: fine. Statically: unknown here, typed in importing modules.
    config = Optimizer.Config(lr=0.1)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]
    assert isinstance(config, MakeableModel)
    assert config.make().lr == 0.1  # pyright: ignore[reportUnknownMemberType]


class TestFunctions:
  def test_direct_call(self) -> None:
    assert_type(process([1, 2, 3], window=2), float)

  def test_config_make_and_call(self) -> None:
    bound = process.Config(window=2).make()
    assert isinstance(bound, BoundFunction)
    assert_type(bound([1, 2, 3]), float)
    assert bound([1, 2, 3]) == 1.5

  def test_type_annotation(self) -> None:
    assert callable(UsesProcess().fn)


def test_this_file_type_checks(tmp_path: Path) -> None:
  config = tmp_path / "pyrightconfig.json"
  config.write_text(
    json.dumps({
      "include": [__file__],
      "extraPaths": [str(Path(__file__).parents[1] / "src")],
      "typeCheckingMode": "strict",
      "reportUnnecessaryTypeIgnoreComment": "error",
      "reportPrivateUsage": False,
    })
  )
  result = subprocess.run(
    [str(Path(sys.executable).with_name("basedpyright")), "--project", str(config)],
    check=False,
    capture_output=True,
    text=True,
  )
  assert result.returncode == 0, result.stdout
