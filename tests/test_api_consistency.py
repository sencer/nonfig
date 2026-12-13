"""The public API behaves the same way across classes, functions and presets.

Covers presets (``Target["name": value]``), pickling, ``DEFAULT`` on direct
construction, nested validation errors, the script CLI, and generated stubs.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import pickle  # noqa: S403
import subprocess  # noqa: S404
import sys
from textwrap import dedent
from typing import Any

from pydantic import Field, ValidationError
import pytest

from nonfig import DEFAULT, Ge, Hyper, configurable, script, wrap_external
from nonfig.models import BoundFunction
from nonfig.stubs import generate_stubs_for_directory


# Module-level targets so that Configs and made objects can be pickled.
@configurable
class Optimizer:
  def __init__(
    self,
    lr: Hyper[float, Ge[0], Field(description="step size")] = 0.01,
    momentum: float = 0.9,
  ) -> None:
    self.lr = lr
    self.momentum = momentum


@configurable
class Adam(Optimizer):
  def __init__(self, eps: float = 1e-8, **kwargs: Any) -> None:
    super().__init__(**kwargs)
    self.eps = eps


@configurable
class Trainer:
  def __init__(self, optimizer: Optimizer["lr":1e-3] = DEFAULT, epochs: int = 1):  # noqa: F821
    self.optimizer = optimizer
    self.epochs = epochs


@configurable
def scale(x: float, *, factor: Hyper[float] = 1.0, offset: Hyper[float] = 0.0) -> float:
  return x * factor + offset


@configurable
def shift(x: float, *, by: Hyper[float] = 1.0) -> float:
  return x + by


@configurable
class Pipeline:
  def __init__(self, transform: scale.Type["factor":3.0] = DEFAULT) -> None:  # noqa: F821
    self.transform = transform


@configurable
@dataclass
class Holder:
  optimizer: Optimizer = DEFAULT
  items: list[int] = DEFAULT


@configurable
def build(x: int, *, optimizer: Optimizer = DEFAULT) -> tuple[int, Optimizer]:
  return x, optimizer


# --- Presets -----------------------------------------------------------------


class TestPresets:
  def test_value_override_keeps_constraints_and_metadata(self) -> None:
    preset = Optimizer[{"lr": 0.5}]
    field = preset.Config.model_fields["lr"]
    assert field.default == 0.5
    assert field.description == "step size"
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
      preset.Config(lr=-1)

  def test_invalid_preset_default_is_rejected_at_definition(self) -> None:
    with pytest.raises(ValidationError, match=r"(?s)defaults.*\blr\b"):
      _ = Optimizer["lr":-3]

  def test_wrap_external_value_override_keeps_constraints(self) -> None:
    class Vendor:
      def __init__(self, rate: float = 0.1) -> None:
        self.rate = rate

    constrained = wrap_external(Vendor, overrides={"rate": Hyper[float, Ge[0]]})
    with pytest.raises(ValidationError):
      constrained(rate=-1)

  def test_slice_and_dict_spell_the_same_cached_preset(self) -> None:
    assert Optimizer["lr":0.5] is Optimizer[{"lr": 0.5}]
    assert scale.Type["factor":2.0] is scale.Type[{"factor": 2.0}]

  def test_preset_field_defaults_and_partial_mappings(self) -> None:
    assert Trainer.Config().optimizer.lr == 1e-3
    partial = Trainer.Config(optimizer={"momentum": 0.5}).optimizer
    assert (partial.lr, partial.momentum) == (1e-3, 0.5)

  @pytest.mark.parametrize(
    ("value", "made_type", "lr"),
    [
      (Optimizer.Config(lr=0.2), Optimizer, 0.2),
      (Adam.Config(lr=0.3), Adam, 0.3),
      (Optimizer(lr=0.4), Optimizer, 0.4),
    ],
  )
  def test_preset_field_accepts_base_subclass_and_instances(
    self, value: Any, made_type: type, lr: float
  ) -> None:
    made = Trainer.Config(optimizer=value).make().optimizer
    assert type(made) is made_type
    assert made.lr == lr

  def test_preset_builds_the_original_type(self) -> None:
    assert type(Trainer.Config().make().optimizer) is Optimizer
    topology = Trainer["optimizer":Adam]
    made = topology.Config().make()
    assert type(made) is Trainer
    assert type(made.optimizer) is Adam

  def test_presets_compose(self) -> None:
    composed = Optimizer["lr":0.5]["momentum":0.1]
    assert composed is Optimizer[{"lr": 0.5, "momentum": 0.1}]
    config = composed.Config()
    assert (config.lr, config.momentum) == (0.5, 0.1)

    fn_composed = scale.Type["factor":2.0].Type["offset":1.0]
    assert fn_composed.Config().make()(3.0) == 7.0

  def test_function_preset_field(self) -> None:
    assert Pipeline.Config().make().transform(2.0) == 6.0
    # A partial mapping keeps the preset's other defaults.
    assert Pipeline.Config(transform={"offset": 1.0}).make().transform(2.0) == 7.0

  @pytest.mark.parametrize(
    ("value", "expected"),
    [
      (scale.Config(factor=5.0), 10.0),
      (scale, 2.0),  # the function itself: its default Config
      (scale.Config(factor=4.0).make(), 8.0),  # an already bound function
    ],
  )
  def test_function_field_accepts_configs_functions_and_bound(
    self, value: Any, expected: float
  ) -> None:
    config = Pipeline.Config(transform=value)
    assert config.make().transform(2.0) == expected

  def test_function_field_rejects_other_functions(self) -> None:
    with pytest.raises(ValidationError, match="scale"):
      Pipeline.Config(transform=shift)
    with pytest.raises(ValidationError):
      Pipeline.Config(transform=shift.Config().make())

  def test_function_preset_binds_the_original_function(self) -> None:
    bound = scale.Type["factor":2.0].Config().make()
    assert isinstance(bound, BoundFunction)
    assert bound.func is scale
    # Calling a preset directly uses its defaults.
    assert scale.Type["factor":2.0](3.0) == 6.0


# --- Pickling ----------------------------------------------------------------


class TestPickling:
  @pytest.mark.parametrize(
    "config",
    [
      Optimizer.Config(lr=0.2),
      scale.Config(factor=2.0),
      Trainer.Config(optimizer={"lr": 0.5}),
      Optimizer["lr":0.5]["momentum":0.1].Config(),
      Trainer["optimizer" : Adam["lr":0.2]].Config(),
      Pipeline.Config(),
    ],
  )
  def test_configs_round_trip(self, config: Any) -> None:
    restored = pickle.loads(pickle.dumps(config))  # noqa: S301
    assert type(restored) is type(config)
    assert restored == config

  def test_made_objects_round_trip(self) -> None:
    trainer = pickle.loads(pickle.dumps(Trainer.Config().make()))  # noqa: S301
    assert trainer.optimizer.lr == 1e-3
    pipeline = pickle.loads(pickle.dumps(Pipeline.Config().make()))  # noqa: S301
    assert pipeline.transform(1.0) == 3.0


# --- DEFAULT on direct construction -------------------------------------------


class TestDirectDefault:
  def test_class_dataclass_and_function(self) -> None:
    assert type(Trainer().optimizer) is Optimizer
    # Same default as Trainer.Config().make(): the field's preset.
    assert Trainer().optimizer.lr == 1e-3
    holder = Holder()
    assert type(holder.optimizer) is Optimizer
    assert holder.items == []
    assert type(build(1)[1]) is Optimizer

  def test_each_call_gets_fresh_objects(self) -> None:
    assert Holder().optimizer is not Holder().optimizer
    assert Holder().items is not Holder().items

  def test_explicit_values_and_explicit_default(self) -> None:
    mine = Optimizer(lr=0.3)
    assert Holder(mine).optimizer is mine
    assert Holder(optimizer=mine).optimizer is mine
    assert type(Holder(DEFAULT).optimizer) is Optimizer
    assert type(build(1, optimizer=DEFAULT)[1]) is Optimizer

  def test_positional_default_preserves_following_positional_args(self) -> None:
    @configurable
    class Pair:
      def __init__(
        self,
        first: Optimizer = DEFAULT,
        second: Optimizer = DEFAULT,
        label: str = "x",
      ) -> None:
        self.first = first
        self.second = second
        self.label = label

    pair = Pair(DEFAULT, DEFAULT, "custom")
    assert type(pair.first) is Optimizer
    assert type(pair.second) is Optimizer
    assert pair.first is not pair.second
    assert pair.label == "custom"

    mine = Optimizer(lr=0.5)
    pair2 = Pair(DEFAULT, mine, "other")
    assert type(pair2.first) is Optimizer
    assert pair2.second is mine
    assert pair2.label == "other"

  def test_subclass_forwarding_kwargs(self) -> None:
    class FastTrainer(Trainer):
      def __init__(self, extra: int = 0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.extra = extra

    assert type(FastTrainer().optimizer) is Optimizer
    assert FastTrainer.Config().make().optimizer.lr == 1e-3

  def test_configurable_without_reassignment_still_configures(self) -> None:
    def uses(*, optimizer: Optimizer = DEFAULT) -> Optimizer:
      return optimizer

    configurable(uses)
    assert type(uses.Config().make()()) is Optimizer  # pyright: ignore[reportFunctionMemberAccess]


# --- Validation errors ---------------------------------------------------------


def test_nested_mapping_errors_point_at_the_field() -> None:
  with pytest.raises(ValidationError) as info:
    Trainer.Config(optimizer={"lr": -1})
  errors = info.value.errors()
  assert [error["loc"] for error in errors] == [("optimizer", "lr")]


# --- Script CLI ----------------------------------------------------------------

_GUARDED_SCRIPT = """
from nonfig import DEFAULT, Ge, Hyper, configurable, script

@configurable
class Opt:
  def __init__(self, lr: Hyper[float, Ge[0]] = 0.01):
    self.lr = lr

def main(*, epochs: Hyper[int, Ge[1]] = 10, opt: Opt = DEFAULT):
  if epochs == 13:
    raise RuntimeError("bug in user code")
  print(f"epochs={epochs} lr={opt.lr}")
  return epochs

if __name__ == "__main__":
  script.run(main)
  print("finished")
"""


@pytest.fixture
def guarded_script(tmp_path: Path) -> Path:
  path = tmp_path / "train.py"
  path.write_text(dedent(_GUARDED_SCRIPT), encoding="utf-8")
  return path


class TestScript:
  def test_load_enters_main_guard_and_stops_at_run(
    self, guarded_script: Path, capsys: pytest.CaptureFixture[str]
  ) -> None:
    spec = script.load(guarded_script)
    assert spec.target.__name__ == "main"
    assert not capsys.readouterr().out  # nothing after script.run() ran
    assert script.execute(spec, config_overrides={"epochs": 3}) == 3

  def test_help(self, guarded_script: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = script.load(guarded_script)
    for argv in (["--help"], ["help"], ["run", "-h"], ["epochs=3", "--help"]):
      assert script.main(spec, argv) is None
      out = capsys.readouterr().out
      assert "usage:" in out
      assert "opt.lr [float] = 0.01" in out

  def test_help_and_describe_config_work_with_required_fields(
    self, capsys: pytest.CaptureFixture[str]
  ) -> None:
    def train(dataset: str, *, epochs: Hyper[int, Ge[1]] = 10) -> tuple[str, int]:
      return dataset, epochs

    spec = script.run(train)
    assert isinstance(spec, script.ScriptSpec)
    desc = script.describe_config(spec)
    assert "dataset [str] (required)" in desc
    assert "epochs [int] = 10" in desc

    assert script.main(spec, ["--help"]) is None
    out = capsys.readouterr().out
    assert "dataset [str] (required)" in out

  def test_config_flag_equals_syntax_and_toml_yaml(
    self, guarded_script: Path, tmp_path: Path
  ) -> None:
    spec = script.load(guarded_script)

    toml_file = tmp_path / "cfg.toml"
    toml_file.write_text("epochs = 4\n[opt]\nlr = 0.25\n", encoding="utf-8")
    assert script.main(spec, [f"--config={toml_file}"]) == 4

    yaml_file = tmp_path / "cfg.yaml"
    yaml_file.write_text("epochs: 6\nopt:\n  lr: 0.5\n", encoding="utf-8")
    assert script.main(spec, ["--config", str(yaml_file)]) == 6

    with pytest.raises(SystemExit) as info:
      script.main(spec, ["--config="])
    assert info.value.code == 2

  @pytest.mark.parametrize(
    ("argv", "message"),
    [
      (["epochs=0"], "epochs: Input should be greater than or equal to 1"),
      (["opt.lr=-1"], "opt.lr: Input should be greater than or equal to 0"),
      (["epoch=3"], "did you mean 'epochs'?"),
      (["opt.lrr=3"], "did you mean 'opt.lr'?"),
      (["bogus"], "Expected key=value override"),
      (["--config"], "--config requires a path"),
      (["--config", "missing.json"], "No such file"),
      (["dump", "--nope"], "dump accepts only --compact"),
    ],
  )
  def test_usage_errors_exit_2_without_traceback(
    self,
    guarded_script: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    message: str,
  ) -> None:
    spec = script.load(guarded_script)
    with pytest.raises(SystemExit) as info:
      script.main(spec, argv)
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert message in err

  def test_errors_from_user_code_propagate(self, guarded_script: Path) -> None:
    spec = script.load(guarded_script)
    with pytest.raises(RuntimeError, match="bug in user code"):
      script.main(spec, ["epochs=13"])

  def test_python_and_nonfig_entrypoints(self, guarded_script: Path) -> None:
    def run(*args: str) -> subprocess.CompletedProcess[str]:
      return subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, check=False
      )

    direct = run(str(guarded_script), "epochs=5", "opt.lr=0.5")
    assert direct.returncode == 0, direct.stderr
    assert direct.stdout.split() == ["epochs=5", "lr=0.5", "finished"]

    cli = ["-m", "nonfig.cli.script"]
    via_cli = run(*cli, "run", str(guarded_script), "epochs=7")
    assert via_cli.returncode == 0, via_cli.stderr
    assert via_cli.stdout.strip() == "epochs=7 lr=0.01"

    invalid = run(*cli, "run", str(guarded_script), "epochs=0")
    assert invalid.returncode == 2
    assert "Traceback" not in invalid.stderr

    missing = run(*cli, "run", str(guarded_script.with_name("nope.py")))
    assert missing.returncode == 2
    assert "Script not found" in missing.stderr


# --- Stubs ---------------------------------------------------------------------


_STUB_PACKAGE = {
  "pkg/__init__.py": "",
  "pkg/base.py": """
    from dataclasses import dataclass, field

    from nonfig import DEFAULT, Ge, Hyper, configurable


    @configurable
    class Optimizer:
      def __init__(self, lr: Hyper[float, Ge[0]] = 0.01, momentum: float = 0.9):
        self.lr = lr
        self.momentum = momentum


    @configurable
    class Adam(Optimizer):
      def __init__(self, eps: float = 1e-8, lr: float = 0.001):
        super().__init__(lr=lr)
        self.eps = eps


    @configurable
    def scale(x: float, *, factor: Hyper[float] = 1.0, offset: Hyper[float] = 0.0) -> float:
      return x * factor + offset


    @configurable
    @dataclass
    class Data:
      tags: list[str] = field(default_factory=list)
      optimizer: Optimizer = DEFAULT
  """,
  "pkg/presets.py": """
    from nonfig import DEFAULT, configurable

    from pkg.base import Adam, Optimizer, scale

    FastOptimizer = Optimizer["lr": 1e-3]
    Doubler = scale.Type["factor": 2.0]


    @configurable
    class Trainer:
      def __init__(
        self,
        optimizer: Optimizer["lr": 1e-3] = DEFAULT,
        fast: FastOptimizer = DEFAULT,
        transform: scale.Type["factor": 3.0] = DEFAULT,
        double: Doubler = DEFAULT,
      ):
        self.optimizer, self.fast = optimizer, fast
        self.transform, self.double = transform, double


    AdamTrainer = Trainer["optimizer": Adam]
  """,
  "pkg/edge.py": """
    from enum import Enum
    from pathlib import Path

    from nonfig import DEFAULT, configurable

    from .base import Optimizer as Opt
    from .presets import FastOptimizer


    class Mode(Enum):
      FAST = "fast"


    class Plain:
      pass


    @configurable
    class Settings:
      def __init__(self, path: Path = Path("out"), mode: Mode = Mode.FAST, plain: Plain | None = None):
        self.path, self.mode, self.plain = path, mode, plain


    class Sgd(Opt):  # configured automatically
      def __init__(self, nesterov: bool = False):
        super().__init__()
        self.nesterov = nesterov


    @configurable
    class Nesterov(Sgd):
      def __init__(self, dampening: float = 0.0):
        super().__init__(nesterov=True)
        self.dampening = dampening


    @configurable
    class Job:
      def __init__(self, optimizer: FastOptimizer = DEFAULT):
        self.optimizer = optimizer
  """,
  "pkg/inherit.py": """
    from dataclasses import dataclass

    from nonfig import configurable

    from .base import Adam, Data


    class FastAdam(Adam):  # no __init__: inherits Adam's fields
      pass


    @configurable
    @dataclass
    class MoreData(Data):  # dataclass: Data's fields, then its own
      extra: int = 3
  """,
  "pkg/external.py": """
    import extlib as el
    from extlib import ExtOptimizer, StarOpt, Tokenizer
    from nonfig import DEFAULT, configurable


    class ExtSub(ExtOptimizer):  # subclass of an installed configurable class
      pass


    @configurable
    class UsesExternal:
      def __init__(
        self,
        opt: ExtOptimizer = DEFAULT,
        star: StarOpt = DEFAULT,
        tok: Tokenizer | None = None,
        tok2: el.Tokenizer | None = None,
      ):
        self.opt, self.star, self.tok, self.tok2 = opt, star, tok, tok2
  """,
  # An installed package: re-exports, a star import, a plain class.
  "site/extlib/__init__.py": """
    from extlib.models import ExtOptimizer
    from extlib.text import *
  """,
  "site/extlib/models.py": """
    from nonfig import configurable


    @configurable
    class ExtOptimizer:
      def __init__(self, lr: float = 0.1):
        self.lr = lr
  """,
  "site/extlib/text.py": """
    from nonfig import configurable

    __all__ = ["StarOpt", "Tokenizer"]


    class Tokenizer:
      pass


    @configurable
    class StarOpt:
      def __init__(self, lr: float = 0.3):
        self.lr = lr
  """,
  "consumer.py": """
    from typing import reveal_type

    from pkg.base import Adam, Data, Optimizer, scale
    from extlib import Tokenizer
    from pkg.edge import Job, Mode, Nesterov, Settings, Sgd
    from pkg.external import ExtSub, UsesExternal
    from pkg.inherit import FastAdam, MoreData
    from pkg.presets import AdamTrainer, Doubler, FastOptimizer, Trainer

    reveal_type(Optimizer["lr": 0.1].Config().make())  # -> Optimizer
    reveal_type(FastOptimizer.Config().make())  # -> Optimizer
    reveal_type(scale.Type["factor": 2.0].Config().make()(1.0))  # -> float
    reveal_type(Doubler(3.0))  # -> float
    reveal_type(scale.Type["factor": 2.0].Type["offset": 1.0](3.0))  # -> float
    reveal_type(AdamTrainer.Config().make())  # -> Trainer
    trainer = Trainer.Config(
      optimizer=Adam.Config(), fast={"lr": 0.5}, transform=scale.Config(), double=Optimizer.Config()  # E
    ).make()
    reveal_type(trainer.optimizer)  # -> Optimizer
    reveal_type(trainer.double)  # -> _scale_Bound
    reveal_type(Trainer().fast)  # -> Optimizer
    reveal_type(Data.Config(optimizer=Nesterov.Config()).make().optimizer)  # -> Optimizer
    reveal_type(Sgd.Config(nesterov=True).make())  # -> Sgd
    reveal_type(Nesterov.Config().make())  # -> Nesterov
    reveal_type(Job.Config(optimizer={"lr": 0.1}).make().optimizer)  # -> Optimizer
    reveal_type(Settings.Config(mode=Mode.FAST).make().path)  # -> Path
    reveal_type(FastAdam.Config(eps=1.0, lr=0.1).make())  # -> FastAdam
    reveal_type(MoreData.Config(tags=["a"], extra=4).make().extra)  # -> int
    used = UsesExternal.Config(opt={"lr": 0.5}, star={"lr": 0.1}, tok=Tokenizer()).make()
    reveal_type(used.opt)  # -> ExtOptimizer
    reveal_type(used.star)  # -> StarOpt
    reveal_type(ExtSub.Config(lr=0.2).make())  # -> ExtSub
    UsesExternal.Config(tok2="nope")  # E
    MoreData.Config(extra="x")  # E
    Settings.Config(mode="slow")  # E
    Trainer.Config(optimizer={"lrr": 0.5})  # E
    Optimizer.Config(lr="fast")  # E
  """,
}


def test_generated_stubs_type_check_end_to_end(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Stubs for presets, subclasses, functions and imports check cleanly.

  Revealed types must match the ``# -> T`` comments, and errors must occur
  exactly on the lines marked ``# E``, with none inside the generated stubs.
  """
  for name, text in _STUB_PACKAGE.items():
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dedent(text).lstrip(), encoding="utf-8")
  monkeypatch.syspath_prepend(str(tmp_path / "site"))  # "installed" packages
  # The installed package ships its own stubs, as a published library would.
  assert generate_stubs_for_directory(tmp_path / "site" / "extlib")
  generated = generate_stubs_for_directory(tmp_path / "pkg")
  assert {path.name for path in generated} == {
    "base.pyi",
    "presets.pyi",
    "edge.pyi",
    "inherit.pyi",
    "external.pyi",
  }

  (tmp_path / "pyrightconfig.json").write_text(
    json.dumps({
      # The package's own modules are checked against their source, where the
      # decorator's typing applies; importers (and this test) see the stubs.
      "include": ["consumer.py", *(f"pkg/{path.name}" for path in generated)],
      "extraPaths": [str(Path(__file__).parents[1] / "src"), "site"],
      "typeCheckingMode": "standard",
    })
  )
  result = subprocess.run(
    [str(Path(sys.executable).with_name("basedpyright")), "--outputjson"],
    cwd=tmp_path,
    check=False,
    capture_output=True,
    text=True,
  )
  diagnostics = json.loads(result.stdout)["generalDiagnostics"]
  consumer = (tmp_path / "consumer.py").read_text(encoding="utf-8").splitlines()

  errors = [d for d in diagnostics if d["severity"] == "error"]
  assert [d for d in errors if d["file"].endswith(".pyi")] == []
  error_lines = {d["range"]["start"]["line"] for d in errors}
  marked = {n for n, line in enumerate(consumer) if line.rstrip().endswith("# E")}
  assert error_lines == marked, [d["message"] for d in errors]

  revealed = {
    d["range"]["start"]["line"]: d["message"].rsplit(" is ", 1)[1].strip('"')
    for d in diagnostics
    if d["message"].startswith("Type of")
  }
  expected = {
    n: line.split("# -> ", 1)[1] for n, line in enumerate(consumer) if "# -> " in line
  }
  assert revealed == expected
