"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Self, TypedDict, override

from nonfig import MakeableModel as _NCMakeableModel

def helper_function(data: list[int], multiplier: float = 2.0) -> list[float]: ...

class _process_Bound:  # noqa: N801
  """Bound function with hyperparameters as attributes."""

  Type = _process_Bound  # noqa: F821
  Config = _process_Config  # noqa: F821
  ConfigDict = _process_ConfigDict  # noqa: F821
  def __new__(cls, data: list[int], multiplier: float = ...) -> list[float]: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def multiplier(self) -> float: ...
  def __call__(self, data: list[int]) -> list[float]: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _process_ConfigDict(TypedDict, total=False):  # noqa: N801
  """Configuration dictionary for process.

  Configuration:
      multiplier (float)
  """

  multiplier: float

class _process_Config(_NCMakeableModel[_process_Bound]):  # noqa: N801
  """Configuration class for process.

  Configurable function that uses the helper.

  This will have Config class generated, but helper_function
  should also be in the stub.

  Configuration:
      multiplier (float)
  """

  multiplier: float
  def __init__(self, *, multiplier: float = ...) -> None: ...
  """Initialize configuration for process.

    Configuration:
        multiplier (float)
    """

  @override
  def make(self) -> _process_Bound: ...

class process:  # noqa: N801
  Type = _process_Bound
  Config = _process_Config
  ConfigDict = _process_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  multiplier: ClassVar[float]
  def __new__(cls, data: list[int], multiplier: float = ...) -> list[float]: ...
