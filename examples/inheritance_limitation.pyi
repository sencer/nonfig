"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from typing import Self, TypedDict, override

from nonfig import MakeableModel as _NCMakeableModel

def main() -> None: ...

class Base:
  def __init__(self, val: int = 1) -> None: ...

class ImplicitSubclass(Base):
  """Configuration:
  extra (int)
  """

  class ConfigDict(TypedDict, total=False):
    """Configuration dictionary for ImplicitSubclass.

    Configuration:
        extra (int)
    """

    extra: int

  class OverridesDict(TypedDict, total=False):
    """Specialization overrides for ImplicitSubclass[{...}]."""

    extra: int

  class Config(_NCMakeableModel[ImplicitSubclass]):
    """Configuration class for ImplicitSubclass.

    Configuration:
        extra (int)
    """

    extra: int
    def __init__(self, *, extra: int = ...) -> None: ...
    """Initialize configuration for ImplicitSubclass.

        Configuration:
            extra (int)
        """

    @override
    def make(self) -> ImplicitSubclass: ...

  extra: int
  def __init__(self, extra: int = ...) -> None: ...
  @classmethod
  def __class_getitem__(cls, overrides: OverridesDict) -> type[Self]: ...

class ExplicitSubclass(Base):
  """Configuration:
  val (int)
  extra (int)
  """

  class ConfigDict(TypedDict, total=False):
    """Configuration dictionary for ExplicitSubclass.

    Configuration:
        val (int)
        extra (int)
    """

    val: int
    extra: int

  class OverridesDict(TypedDict, total=False):
    """Specialization overrides for ExplicitSubclass[{...}]."""

    val: int
    extra: int

  class Config(_NCMakeableModel[ExplicitSubclass]):
    """Configuration class for ExplicitSubclass.

    Configuration:
        val (int)
        extra (int)
    """

    val: int
    extra: int
    def __init__(self, *, val: int = ..., extra: int = ...) -> None: ...
    """Initialize configuration for ExplicitSubclass.

        Configuration:
            val (int)
            extra (int)
        """

    @override
    def make(self) -> ExplicitSubclass: ...

  val: int
  extra: int
  def __init__(self, val: int = ..., extra: int = ...) -> None: ...
  @classmethod
  def __class_getitem__(cls, overrides: OverridesDict) -> type[Self]: ...
