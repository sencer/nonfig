"""Regression tests for field-preserving named generic inheritance."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import subprocess  # noqa: S404
import sys
from typing import Generic, TypeVar

from pydantic import ValidationError
import pytest

from nonfig import DEFAULT, Ge, Hyper, Suggested, configurable, default_search_space
from nonfig.stubs import generate_stub_for_file

# Under GitHub Actions basedpyright also prints a `::error::` annotation per
# diagnostic, which doubles the rule-name counts asserted below.
_PYRIGHT_ENV = {k: v for k, v in os.environ.items() if k != "GITHUB_ACTIONS"}


def test_pep695_concrete_subclass_gets_concrete_config() -> None:
  @configurable
  class Box[T]:
    def __init__(self, value: T) -> None:
      self.value = value

  class IntBox(Box[int]):
    pass

  assert IntBox.Config.model_fields["value"].annotation is int
  with pytest.raises(ValidationError):
    IntBox.Config(value="wrong")
  value = IntBox.Config(value=1).make()
  assert type(value) is IntBox
  assert value.value == 1


def test_generic_owner_namespace_resolves_nested_annotation() -> None:
  @configurable
  class Box[T]:
    class Item:
      pass

    def __init__(self, item: Item, value: T) -> None:
      self.item = item
      self.value = value

  class IntBox(Box[int]):
    pass

  fields = IntBox.Config.model_fields
  assert fields["item"].annotation is Box.Item
  assert fields["value"].annotation is int
  item = Box.Item()
  made = IntBox.Config(item=item, value=1).make()
  assert type(made) is IntBox
  assert made.item is item


def test_generic_unresolved_return_does_not_block_resolvable_parameter() -> None:
  @configurable
  class Box[T]:
    def __init__(self, value: Hyper[int] = 1) -> "NeverDefined":  # noqa: F821, UP037
      self.value = value

  assert Box.Config(value=2).make().value == 2


def test_generic_function_fallback_resolves_own_type_parameter() -> None:
  @configurable
  def identity[T](value: Hyper[T]) -> "NeverDefined":  # noqa: F821, UP037
    return value

  assert "value" in identity.Config.model_fields


def test_native_and_legacy_subscriptions_coexist() -> None:
  @configurable
  class Box[T]:
    def __init__(self, value: T) -> None:
      self.value = value

  assert "Box[int]" in repr(Box[int])
  assert "Box[list[int]]" in repr(Box[list[int]])
  assert "Box[dict[str, int]]" in repr(Box[dict[str, int]])
  specialized = Box[{"value": int}]
  assert specialized.Config(value=1).make().value == 1

  @configurable
  class Custom[T]:
    def __init__(self, value: T) -> None:
      self.value = value

    @classmethod
    def __class_getitem__(cls, item):
      return (cls, item)

  assert Custom[int] == (Custom, int)
  assert Custom[{"value": int}].Config(value=1).make().value == 1


def test_legacy_generic_and_recursive_annotations() -> None:
  T = TypeVar("T")

  @configurable
  class LegacyBox(Generic[T]):
    def __init__(
      self,
      values: list[T],
      mapping: dict[str, T],
      pair: tuple[T, T],
      optional: T | None,
    ) -> None:
      self.values = values

  class Concrete(LegacyBox[int]):
    pass

  fields = Concrete.Config.model_fields
  assert fields["values"].annotation == list[int]
  assert fields["mapping"].annotation == dict[str, int]
  assert fields["pair"].annotation == tuple[int, int]
  assert fields["optional"].annotation == int | None
  with pytest.raises(ValidationError):
    Concrete.Config(values=["bad"], mapping={}, pair=(1, 2), optional=None)


def test_callable_typing_union_and_tuple_ellipsis_are_substituted() -> None:
  @configurable
  class Shapes[T]:
    def __init__(
      self,
      callback: Callable[[T], T],
      union: T | None,
      repeated: tuple[T, ...],
    ) -> None:
      self.callback = callback

  class IntShapes(Shapes[int]):
    pass

  fields = IntShapes.Config.model_fields
  assert fields["union"].annotation == int | None
  assert fields["repeated"].annotation == tuple[int, ...]
  assert "int" in str(fields["callback"].annotation)


def test_multiple_transitive_and_sibling_bindings_are_isolated() -> None:
  @configurable
  class Pair[K, V]:
    def __init__(self, key: K, value: V) -> None:
      self.key = key
      self.value = value

  class Middle[T](Pair[str, T]):
    pass

  class IntPair(Middle[int]):
    pass

  class FloatPair(Middle[float]):
    pass

  assert IntPair.Config is not FloatPair.Config
  assert IntPair.Config.model_fields["key"].annotation is str
  assert IntPair.Config.model_fields["value"].annotation is int
  assert FloatPair.Config.model_fields["value"].annotation is float
  assert not IntPair.Config.__dict__.get("__type_params__")


def test_hyper_metadata_survives_substitution() -> None:
  @configurable
  class Tuned[T]:
    def __init__(self, value: Hyper[T, Ge[0], Suggested[1, 2]] = 1) -> None:
      self.value = value

  class TunedInt(Tuned[int]):
    pass

  assert TunedInt.Config.model_fields["value"].annotation is int
  with pytest.raises(ValidationError):
    TunedInt.Config(value=-1)
  spec = default_search_space(TunedInt.Config)["value"]
  assert spec.suggested == (1, 2)


def test_generic_dataclass_child_is_concrete() -> None:
  @configurable
  @dataclass
  class Data[T]:
    value: T

  @configurable
  class IntData(Data[int]):
    pass

  assert IntData.Config.model_fields["value"].annotation is int
  with pytest.raises(ValidationError):
    IntData.Config(value="bad")
  assert type(IntData.Config(value=1).make()) is IntData


def test_conflicting_diamond_binding_is_rejected() -> None:
  @configurable
  class Base[T]:
    def __init__(self, value: T) -> None:
      self.value = value

  class Left(Base[int]):
    pass

  class Right(Base[str]):
    pass

  with pytest.raises(TypeError, match=r"Base.*int.*str|Base.*str.*int"):

    class Conflict(Left, Right):
      pass


def test_open_generic_default_requires_binding_or_explicit_value() -> None:
  @configurable
  class Holder[T]:
    def __init__(self, value: T = DEFAULT) -> None:
      self.value = value

  with pytest.raises(
    TypeError,
    match=r"Holder\.Config cannot resolve DEFAULT until generic parameters are bound: T",
  ):
    Holder.Config()

  explicit = Holder.Config(value=3).make()
  assert explicit.value == 3

  with pytest.raises(TypeError, match="generic parameters are bound: T"):
    Holder.Config(value=DEFAULT)

  for bypassed in (
    Holder.Config.model_validate({"value": DEFAULT}),
    Holder.Config.model_construct(value=DEFAULT),
    Holder.Config.model_construct(),
  ):
    with pytest.raises(TypeError, match="generic parameters are bound: T"):
      bypassed.make()


def test_open_generic_default_lists_every_unresolved_field() -> None:
  @configurable
  class PairHolder[K, V]:
    def __init__(self, key: K = DEFAULT, value: V = DEFAULT) -> None:
      self.key = key
      self.value = value

  with pytest.raises(TypeError) as error:
    PairHolder.Config()
  message = str(error.value)
  assert "key" in message and "K" in message
  assert "value" in message and "V" in message


def test_bound_configurable_default_hydrates_but_primitive_binding_fails() -> None:
  @configurable
  class Component:
    def __init__(self, count: int = 1) -> None:
      self.count = count

  @configurable
  class Holder[T]:
    def __init__(self, value: T = DEFAULT) -> None:
      self.value = value

  class ComponentHolder(Holder[Component]):
    pass

  config = ComponentHolder.Config()
  assert isinstance(config.value, Component.Config)
  made = config.make()
  assert type(made) is ComponentHolder
  assert type(made.value) is Component

  with pytest.raises(TypeError, match="DEFAULT can only be used"):

    class IntHolder(Holder[int]):
      pass


def test_typevar_bound_does_not_select_a_default() -> None:
  @configurable
  class Component:
    pass

  @configurable
  class BoundedHolder[T: Component]:
    def __init__(self, value: T = DEFAULT) -> None:
      self.value = value

  with pytest.raises(TypeError, match="generic parameters are bound: T"):
    BoundedHolder.Config()


def test_cross_module_forward_reference_binding(tmp_path, monkeypatch) -> None:
  (tmp_path / "generic_base.py").write_text(
    """from __future__ import annotations
from nonfig import DEFAULT, configurable

@configurable
class Component:
  def __init__(self, count: int = 1): self.count = count

@configurable
class Holder[T]:
  def __init__(self, value: 'T' = DEFAULT): self.value = value
"""
  )
  (tmp_path / "generic_child.py").write_text(
    """from generic_base import Component, Holder

class ComponentHolder(Holder[Component]):
  pass
"""
  )
  monkeypatch.syspath_prepend(str(tmp_path))
  try:
    child = importlib.import_module("generic_child")
    assert child.ComponentHolder.Config.model_fields["value"].annotation in (
      child.Component,
      child.Component | child.Component.Config,
    )
    assert type(child.ComponentHolder.Config().make().value) is child.Component
  finally:
    sys.modules.pop("generic_child", None)
    sys.modules.pop("generic_base", None)


def test_quoted_concrete_generic_argument_hydrates_default(
  tmp_path, monkeypatch
) -> None:
  (tmp_path / "quoted_generic.py").write_text(
    """from nonfig import DEFAULT, configurable

@configurable
class Component:
  pass

@configurable
class Holder[T]:
  def __init__(self, value: T = DEFAULT): self.value = value

class ComponentHolder(Holder["Component"]):
  pass
"""
  )
  monkeypatch.syspath_prepend(str(tmp_path))
  try:
    module = importlib.import_module("quoted_generic")
    config = module.ComponentHolder.Config()
    assert isinstance(config.value, module.Component.Config)
    assert type(config.make().value) is module.Component
    with pytest.raises(ValidationError):
      module.ComponentHolder.Config(value=object())
  finally:
    sys.modules.pop("quoted_generic", None)


def test_module_level_named_child_pickles_across_processes(tmp_path) -> None:
  module = tmp_path / "pickle_generic.py"
  module.write_text(
    """from nonfig import configurable

@configurable
class Box[T]:
  def __init__(self, value: T): self.value = value

class IntBox(Box[int]):
  pass
"""
  )
  payload = tmp_path / "value.pkl"
  producer = f"""import pickle
from pathlib import Path
from pickle_generic import IntBox
Path(r'{payload}').write_bytes(pickle.dumps(IntBox.Config(value=3).make()))
"""
  consumer = f"""import pickle
from pathlib import Path
from pickle_generic import IntBox
value = pickle.loads(Path(r'{payload}').read_bytes())
assert type(value) is IntBox and value.value == 3
"""
  env = os.environ | {"PYTHONPATH": f"{tmp_path}:{Path.cwd() / 'src'}"}
  subprocess.run([sys.executable, "-c", producer], check=True, env=env)
  subprocess.run([sys.executable, "-c", consumer], check=True, env=env)


def test_generated_generic_stubs_bind_named_children(tmp_path) -> None:
  source = tmp_path / "models.py"
  source.write_text(
    """from dataclasses import dataclass
from typing import Generic, TypeVar
from nonfig import configurable

@configurable
class Box[T]:
  def __init__(self, *, value: T): self.value = value

class IntBox(Box[int]):
  pass

class Middle[T](Box[T]):
  pass

class IntMiddle(Middle[int]):
  pass

class Deeper(IntMiddle):
  pass

T = TypeVar('T')
@configurable
class LegacyBox(Generic[T]):
  def __init__(self, value: T): self.value = value

class StringBox(LegacyBox[str]):
  pass

@configurable
@dataclass
class Data[T]:
  value: T

class IntData(Data[int]):
  pass
"""
  )
  stub = generate_stub_for_file(source)
  assert stub is not None
  content = stub.read_text()
  assert "class Box[T]:" in content
  assert "class Config(_NCMakeableModel[Box[T]])" in content
  assert "class IntBox(Box[int]):" in content
  assert (
    "def __class_getitem__"
    not in content.split("class Box[T]:", 1)[1].split("class IntBox", 1)[0]
  )

  (tmp_path / "imported_child.py").write_text(
    """from models import Box

class ImportedIntBox(Box[int]):
  pass
"""
  )

  good = tmp_path / "good.py"
  good.write_text(
    """from imported_child import ImportedIntBox
from models import Deeper, IntBox, IntData, IntMiddle, StringBox

int_config = IntBox.Config(value=1)
assert isinstance(int_config.make(), IntBox)
IntData.Config(value=1)
StringBox.Config(value='ok')
ImportedIntBox.Config(value=1)
IntMiddle.Config(value=1)
Deeper.Config(value=1)
"""
  )
  bad = tmp_path / "bad.py"
  bad.write_text(
    """from imported_child import ImportedIntBox
from models import Deeper, IntBox, IntData, IntMiddle, StringBox

IntBox.Config(value='wrong')
IntData.Config(value='wrong')
StringBox.Config(value=1)
ImportedIntBox.Config(value='wrong')
IntMiddle.Config(value='wrong')
Deeper.Config(value='wrong')
"""
  )
  pyright_config = tmp_path / "pyrightconfig.json"
  pyright_config.write_text(
    json.dumps({
      "include": ["models.pyi", "imported_child.py", "good.py", "bad.py"],
      "extraPaths": [str(Path(__file__).parents[1] / "src")],
      "typeCheckingMode": "strict",
      "reportUnusedCallResult": False,
    })
  )
  basedpyright = Path(sys.executable).with_name("basedpyright")
  good_result = subprocess.run(
    [str(basedpyright), "--project", str(pyright_config), str(good), str(stub)],
    check=False,
    capture_output=True,
    text=True,
    cwd=tmp_path,
    env=_PYRIGHT_ENV,
  )
  assert good_result.returncode == 0, good_result.stdout + good_result.stderr
  bad_result = subprocess.run(
    [str(basedpyright), "--project", str(pyright_config), str(bad), str(stub)],
    check=False,
    capture_output=True,
    text=True,
    cwd=tmp_path,
    env=_PYRIGHT_ENV,
  )
  assert bad_result.returncode != 0
  assert bad_result.stdout.count("reportArgumentType") == 6


def test_generic_stub_preserves_pep695_and_legacy_bounds(tmp_path) -> None:
  source = tmp_path / "bounds.py"
  source.write_text(
    """import typing as t
from typing import Generic, TypeVar
from nonfig import configurable

@configurable
class Component:
  pass

@configurable
class PepHolder[T: Component]:
  def __init__(self, value: T): self.value = value

T = TypeVar('T', bound=Component)
@configurable
class LegacyHolder(Generic[T]):
  def __init__(self, value: T): self.value = value

U = t.TypeVar('U')
class Mixin:
  pass

@configurable
class AliasedLegacy(Mixin, t.Generic[U]):
  def __init__(self, value: U): self.value = value
"""
  )
  stub = generate_stub_for_file(source)
  assert stub is not None
  content = stub.read_text()
  assert "class PepHolder[T: Component]:" in content
  assert "class LegacyHolder[T: Component]:" in content
  assert "class AliasedLegacy[U](Mixin):" in content
  assert "t.Generic[U]" not in content

  bad = tmp_path / "bad_bounds.py"
  bad.write_text(
    """from bounds import LegacyHolder, PepHolder

PepHolder[int]
LegacyHolder[int]
"""
  )
  config = tmp_path / "pyrightconfig.json"
  config.write_text(
    json.dumps({
      "include": ["bounds.pyi", "bad_bounds.py"],
      "extraPaths": [str(Path(__file__).parents[1] / "src")],
      "typeCheckingMode": "strict",
      "reportUnusedExpression": False,
    })
  )
  result = subprocess.run(
    [
      str(Path(sys.executable).with_name("basedpyright")),
      "--project",
      str(config),
    ],
    cwd=tmp_path,
    check=False,
    capture_output=True,
    text=True,
    env=_PYRIGHT_ENV,
  )
  assert result.returncode != 0
  assert result.stdout.count("reportInvalidTypeArguments") == 2


def test_stubgen_models_constructor_extending_generic_child(tmp_path) -> None:
  source = tmp_path / "extended.py"
  source.write_text(
    """from nonfig import configurable

@configurable
class Box[T]:
  def __init__(self, value: T): self.value = value

class Middle(Box[int]):
  pass

class Extended(Middle):
  def __init__(self, value: int, extra: bool):
    super().__init__(value)
    self.extra = extra
"""
  )
  stub = generate_stub_for_file(source)
  assert stub is not None
  content = stub.read_text()
  assert "class Middle(Box[int]):" in content
  # Extended is configured automatically and has its own fields.
  assert "class Extended(Middle):" in content
  assert content.count("class Config(") == 2
  assert "def make(self) -> Extended: ..." in content
  assert "def __init__(self, *, value: int = ..., extra: bool = ...)" in content


def test_generic_bindings_stay_cached_for_any_number_of_classes() -> None:
  import types

  from nonfig.extraction import (
    _resolve_generic_bindings,  # pyright: ignore[reportPrivateUsage]
  )

  @configurable
  class Box[T]:
    def __init__(self, item: T) -> None:
      self.item = item

  # More classes than the old 256-entry LRU held: none may be evicted.
  children = [types.new_class(f"IntBox{i}", (Box[int],)) for i in range(300)]
  first = [_resolve_generic_bindings(child) for child in children]

  assert all(
    _resolve_generic_bindings(child) is bindings
    for child, bindings in zip(children, first, strict=True)
  )
  assert all(bindings[Box.__type_params__[0]] is int for bindings in first)


def test_generic_bindings_are_not_shared_with_subclasses() -> None:
  from nonfig.extraction import (
    _resolve_generic_bindings,  # pyright: ignore[reportPrivateUsage]
  )

  @configurable
  class Pair[A, B]:
    def __init__(self, a: A, b: B) -> None:
      self.a, self.b = a, b

  class IntFirst[B](Pair[int, B]):
    pass

  class IntStr(IntFirst[str]):
    pass

  a, b = Pair.__type_params__
  # IntFirst leaves B open (bound to its own parameter); IntStr closes it.
  first = _resolve_generic_bindings(IntFirst)
  assert first[a] is int
  assert first[b] is IntFirst.__type_params__[0]
  assert _resolve_generic_bindings(IntStr)[b] is str
  assert _resolve_generic_bindings(IntFirst) is first
  assert IntStr.Config(a=1, b="x").make().b == "x"
  with pytest.raises(ValidationError):
    IntStr.Config(a=1, b=[1])


def test_generic_bindings_of_a_copied_namespace_are_recomputed() -> None:
  import types

  from nonfig.extraction import (
    _resolve_generic_bindings,  # pyright: ignore[reportPrivateUsage]
  )

  class Base[T]:
    pass

  class IntBase(Base[int]):
    pass

  (t,) = Base.__type_params__
  assert _resolve_generic_bindings(IntBase)[t] is int

  # The copy carries IntBase's cached entry, but its own base binds str.
  copied = dict(vars(IntBase))
  clone = types.new_class(
    "StrBase",
    (Base[str],),
    exec_body=lambda ns: ns.update({
      key: value
      for key, value in copied.items()
      if key not in {"__dict__", "__weakref__", "__orig_bases__"}
    }),
  )

  assert _resolve_generic_bindings(clone)[t] is str


def test_generic_bindings_are_freed_with_their_class() -> None:
  import gc
  import weakref

  from nonfig.extraction import (
    _resolve_generic_bindings,  # pyright: ignore[reportPrivateUsage]
  )

  class Base[T]:
    pass

  def make_child() -> weakref.ref[type]:
    class Child(Base[int]):
      pass

    _resolve_generic_bindings(Child)
    return weakref.ref(Child)

  child = make_child()
  gc.collect()

  assert child() is None


def test_open_generic_config_is_checked_against_each_binding() -> None:
  @configurable
  class Box[T]:
    def __init__(self, item: T) -> None:
      self.item = item

  @configurable
  class Holders:
    def __init__(self, ints: Box[int], strs: Box[str]) -> None:
      self.ints, self.strs = ints, strs

  open_config = Box.Config(item="7")

  # Validators are reused per binding, never across bindings.
  for _ in range(2):
    built = Holders.Config(ints=open_config, strs=open_config).make()
    assert built.ints.item == 7
    assert built.strs.item == "7"
    with pytest.raises(ValidationError):
      Holders.Config(ints=Box.Config(item="x"), strs=open_config)
