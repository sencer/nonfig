from dataclasses import dataclass

from nonfig import DEFAULT, configurable


def test_config_composition_inheritance() -> None:
  @configurable
  class BaseSomething:
    def __init__(self, val: int = 1) -> None:
      self.val = val

  class Something(BaseSomething):
    def __init__(self, **kwargs) -> None:
      super().__init__(**kwargs)

  @configurable
  @dataclass
  class Model:
    something: Something = DEFAULT

  config = Model.Config(something=Something.Config(val=10))
  obj = config.make()
  assert isinstance(obj.something, Something)
  assert obj.something.val == 10
