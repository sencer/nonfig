"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Self, TypedDict, override

from nonfig import MakeableModel as _NCMakeableModel

ResultDict = dict[str, list[DataPoint]]
MAX_WINDOW: int = ...

@dataclass
class DataPoint:
  x: float
  y: float

class _analyze_Bound:  # noqa: N801
  """Bound function with hyperparameters as attributes."""

  Type = _analyze_Bound  # noqa: F821
  Config = _analyze_Config  # noqa: F821
  ConfigDict = _analyze_ConfigDict  # noqa: F821
  def __new__(cls, data: list[DataPoint], window: int = ...) -> ResultDict: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def window(self) -> int: ...
  def __call__(self, data: list[DataPoint]) -> ResultDict: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _analyze_ConfigDict(TypedDict, total=False):  # noqa: N801
  """Configuration dictionary for analyze.

  Configuration:
      window (int)
  """

  window: int

class _analyze_Config(_NCMakeableModel[_analyze_Bound]):  # noqa: N801
  """Configuration class for analyze.

  Analyze data points.

  Uses:
  - DataPoint (local class) in parameter and return type
  - ResultDict (local type alias) in return type
  - MAX_WINDOW (module constant) as default

  Configuration:
      window (int)
  """

  window: int
  def __init__(self, *, window: int = ...) -> None: ...
  """Initialize configuration for analyze.

    Configuration:
        window (int)
    """

  @override
  def make(self) -> _analyze_Bound: ...

class analyze:  # noqa: N801
  Type = _analyze_Bound
  Config = _analyze_Config
  ConfigDict = _analyze_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  window: ClassVar[int]
  def __new__(cls, data: list[DataPoint], window: int = ...) -> ResultDict: ...
