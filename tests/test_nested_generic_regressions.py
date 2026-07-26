from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from pydantic import ValidationError
import pytest

from nonfig import DEFAULT, configurable


def test_function_local_classvar_alias_auto_configures_child() -> None:
  CV = ClassVar  # noqa: N806

  @configurable
  @dataclass
  class Base:
    value: int = 1

  class Child(Base):
    label: CV[str] = "x"

  assert Child.Config.__nonfig_target__ is Child
  assert type(Child.Config().make()) is Child


def test_nested_polymorphic_configs_preserve_generic_bindings() -> None:
  post_init_calls: list[int] = []

  @configurable
  @dataclass
  class Base[T]:
    item: T | None = None

    def __post_init__(self) -> None:
      post_init_calls.append(1)

  @configurable
  @dataclass
  class IntSub(Base[int]):
    pass

  @configurable
  @dataclass
  class StrSub(Base[str]):
    pass

  @configurable
  @dataclass
  class Outer:
    value: Base[int] = DEFAULT

  assert isinstance(Outer.Config(value=Base.Config(item=1)).value, Base.Config)
  coerced = Outer.Config(value=Base.Config(item="1"))
  assert coerced.value.item == 1
  assert post_init_calls == []
  assert coerced.make().value.item == 1
  assert post_init_calls == [1]
  with pytest.raises(ValidationError):
    Outer.Config(value=Base.Config(item="x"))
  raw = Outer.Config(value={"item": "1"})
  assert raw.value.item == 1
  assert post_init_calls == [1]
  with pytest.raises(ValidationError):
    Outer.Config(value={"item": "x"})
  assert isinstance(Outer.Config(value=IntSub.Config(item=1)).value, IntSub.Config)
  with pytest.raises(ValidationError):
    Outer.Config(value=StrSub.Config(item="x"))


def test_open_generic_config_accepts_arbitrary_bound_types() -> None:
  class Token:
    pass

  @configurable
  @dataclass
  class Base[T]:
    item: T | None = None

  @configurable
  @dataclass
  class Outer:
    value: Base[Token] = DEFAULT

  token = Token()
  assert Outer.Config(value=Base.Config(item=token)).value.item is token
