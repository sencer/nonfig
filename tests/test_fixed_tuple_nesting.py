from dataclasses import dataclass

from nonfig import DEFAULT, configurable


@configurable
@dataclass
class ComponentA:
  x: int = 1


@configurable
@dataclass
class ComponentB:
  y: int = 2


@configurable
def process_tuple(c: tuple[ComponentA, ComponentB] = DEFAULT):
  return f"A.x={c[0].x}, B.y={c[1].y}"


def test_fixed_size_tuple_default_instantiation():
  """Verify that tuple[A, B] = DEFAULT instantiates both A and B configs."""
  config = process_tuple.Config()
  # Check that it automatically created instances for both
  assert isinstance(config.c, tuple)
  assert len(config.c) == 2
  assert config.c[0].x == 1
  assert config.c[1].y == 2

  # Check that make() works correctly
  bound_fn = config.make()
  result = bound_fn()
  assert result == "A.x=1, B.y=2"


def test_fixed_size_tuple_override():
  """Verify that we can override elements in the tuple."""
  config = process_tuple.Config(c=(ComponentA(x=10), ComponentB(y=20)))
  assert config.c[0].x == 10
  assert config.c[1].y == 20

  bound_fn = config.make()
  result = bound_fn()
  assert result == "A.x=10, B.y=20"


def test_mixed_tuple_fallback():
  """Verify that if one element is not configurable, it falls back to empty tuple (or whatever Pydantic does)."""

  @configurable
  def mixed_process(c: tuple[int, ComponentA] = DEFAULT):
    return c

  config = mixed_process.Config()
  # Since int is not configurable, it should fall back to empty tuple
  assert config.c == ()
