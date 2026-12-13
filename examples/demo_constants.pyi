"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Self, TypedDict, override

from nonfig import MakeableModel as _NCMakeableModel

WINDOW_SIZE: ...
THRESHOLD: ...
MODE: ...
UNUSED_CONSTANT: ...

class _process_Bound:  # noqa: N801
  """Bound function with hyperparameters as attributes."""

  Type = _process_Bound  # noqa: F821
  Config = _process_Config  # noqa: F821
  ConfigDict = _process_ConfigDict  # noqa: F821
  def __new__(cls, data: list[float], window: int = ...) -> list[float]: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def window(self) -> int: ...
  def __call__(self, data: list[float]) -> list[float]: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _process_ConfigDict(TypedDict, total=False):  # noqa: N801
  """Configuration dictionary for process.

  Configuration:
      window (int)
  """

  window: int

class _process_Config(_NCMakeableModel[_process_Bound]):  # noqa: N801
  """Configuration class for process.

  Process data using module constants as defaults.

  Configuration:
      window (int)
  """

  window: int
  def __init__(self, *, window: int = ...) -> None: ...
  """Initialize configuration for process.

    Configuration:
        window (int)
    """

  @override
  def make(self) -> _process_Bound: ...

class process:  # noqa: N801
  Type = _process_Bound
  Config = _process_Config
  ConfigDict = _process_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  window: ClassVar[int]
  def __new__(cls, data: list[float], window: int = ...) -> list[float]: ...
