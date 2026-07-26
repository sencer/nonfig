"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Protocol, Self, TypedDict, override

from nonfig import MakeableModel as _NCMakeableModel

def example_direct_instantiation() -> None: ...
def example_via_config() -> None: ...
def example_with_overrides() -> None: ...
def example_serialization() -> None: ...

class _normalize_Bound(Protocol):  # noqa: N801
  """Bound function with hyperparameters as attributes."""
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def scale(self) -> float: ...
  @property
  def offset(self) -> float: ...
  def __call__(self, x: float) -> float: ...

class _normalize_ConfigDict(TypedDict, total=False):  # noqa: N801
  """Configuration dictionary for normalize.

  Configuration:
      scale (float)
      offset (float)
  """

  scale: float
  offset: float

class _normalize_Config(_NCMakeableModel[_normalize_Bound]):  # noqa: N801
  """Configuration class for normalize.

  Normalize a value with configurable scale and offset.

  Configuration:
      scale (float)
      offset (float)
  """

  scale: float
  offset: float
  def __init__(self, *, scale: float = ..., offset: float = ...) -> None: ...
  """Initialize configuration for normalize.

    Configuration:
        scale (float)
        offset (float)
    """

  @override
  def make(self) -> _normalize_Bound: ...

class normalize:  # noqa: N801
  Type = _normalize_Bound
  Config = _normalize_Config
  ConfigDict = _normalize_ConfigDict
  scale: ClassVar[float]
  offset: ClassVar[float]
  def __new__(cls, x: float, scale: float = ..., offset: float = ...) -> float: ...

class _clip_Bound(Protocol):  # noqa: N801
  """Bound function with hyperparameters as attributes."""
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def min_val(self) -> float: ...
  @property
  def max_val(self) -> float: ...
  def __call__(self, x: float) -> float: ...

class _clip_ConfigDict(TypedDict, total=False):  # noqa: N801
  """Configuration dictionary for clip.

  Configuration:
      min_val (float)
      max_val (float)
  """

  min_val: float
  max_val: float

class _clip_Config(_NCMakeableModel[_clip_Bound]):  # noqa: N801
  """Configuration class for clip.

  Clip a value to a configurable range.

  Configuration:
      min_val (float)
      max_val (float)
  """

  min_val: float
  max_val: float
  def __init__(self, *, min_val: float = ..., max_val: float = ...) -> None: ...
  """Initialize configuration for clip.

    Configuration:
        min_val (float)
        max_val (float)
    """

  @override
  def make(self) -> _clip_Bound: ...

class clip:  # noqa: N801
  Type = _clip_Bound
  Config = _clip_Config
  ConfigDict = _clip_ConfigDict
  min_val: ClassVar[float]
  max_val: ClassVar[float]
  def __new__(cls, x: float, min_val: float = ..., max_val: float = ...) -> float: ...

class Processor:
  """Processes values using configurable functions.

  Uses the unified pattern: `fn: inner.Type = inner` which works for
  both direct instantiation and via Config.make().

  Configuration:
      normalize_fn (normalize.Config | normalize.ConfigDict)
      clip_fn (clip.Config | clip.ConfigDict)
  """

  class ConfigDict(TypedDict, total=False):
    """Configuration dictionary for Processor.

    Configuration:
        normalize_fn (normalize.Config | normalize.ConfigDict)
        clip_fn (clip.Config | clip.ConfigDict)
    """

    normalize_fn: normalize.Config | normalize.ConfigDict
    clip_fn: clip.Config | clip.ConfigDict

  class OverridesDict(TypedDict, total=False):
    """Specialization overrides for Processor[{...}]."""

    normalize_fn: type[normalize] | normalize.Config | normalize.ConfigDict
    clip_fn: type[clip] | clip.Config | clip.ConfigDict

  class Config(_NCMakeableModel[Processor]):
    """Configuration class for Processor.

    Processes values using configurable functions.

    Uses the unified pattern: `fn: inner.Type = inner` which works for
    both direct instantiation and via Config.make().

    Configuration:
        normalize_fn (normalize.Config | normalize.ConfigDict)
        clip_fn (clip.Config | clip.ConfigDict)
    """

    normalize_fn: normalize.Config | normalize.ConfigDict
    clip_fn: clip.Config | clip.ConfigDict
    def __init__(
      self,
      *,
      normalize_fn: normalize.Config | normalize.ConfigDict = ...,
      clip_fn: clip.Config | clip.ConfigDict = ...,
    ) -> None: ...
    """Initialize configuration for Processor.

        Configuration:
            normalize_fn (normalize.Config | normalize.ConfigDict)
            clip_fn (clip.Config | clip.ConfigDict)
        """

    @override
    def make(self) -> Processor: ...

  normalize_fn: normalize.Config | normalize.ConfigDict
  clip_fn: clip.Config | clip.ConfigDict
  def __init__(
    self,
    normalize_fn: normalize.Config | normalize.ConfigDict = ...,
    clip_fn: clip.Config | clip.ConfigDict = ...,
  ) -> None: ...
  @classmethod
  def __class_getitem__(cls, overrides: OverridesDict) -> type[Self]: ...

class _process_pipeline_Bound(Protocol):  # noqa: N801
  """Bound function with hyperparameters as attributes."""
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def normalize_fn(self) -> normalize.Config | normalize.ConfigDict: ...
  @property
  def clip_fn(self) -> clip.Config | clip.ConfigDict: ...
  def __call__(self, data: list[float]) -> list[float]: ...

class _process_pipeline_ConfigDict(TypedDict, total=False):  # noqa: N801
  """Configuration dictionary for process_pipeline.

  Configuration:
      normalize_fn (normalize.Config | normalize.ConfigDict)
      clip_fn (clip.Config | clip.ConfigDict)
  """

  normalize_fn: normalize.Config | normalize.ConfigDict
  clip_fn: clip.Config | clip.ConfigDict

class _process_pipeline_Config(_NCMakeableModel[_process_pipeline_Bound]):  # noqa: N801
  """Configuration class for process_pipeline.

  Process a list of values through normalize then clip.

  The nested functions are configurable via Config, or you can pass
  them directly when calling.

  Configuration:
      normalize_fn (normalize.Config | normalize.ConfigDict)
      clip_fn (clip.Config | clip.ConfigDict)
  """

  normalize_fn: normalize.Config | normalize.ConfigDict
  clip_fn: clip.Config | clip.ConfigDict
  def __init__(
    self,
    *,
    normalize_fn: normalize.Config | normalize.ConfigDict = ...,
    clip_fn: clip.Config | clip.ConfigDict = ...,
  ) -> None: ...
  """Initialize configuration for process_pipeline.

    Configuration:
        normalize_fn (normalize.Config | normalize.ConfigDict)
        clip_fn (clip.Config | clip.ConfigDict)
    """

  @override
  def make(self) -> _process_pipeline_Bound: ...

class process_pipeline:  # noqa: N801
  Type = _process_pipeline_Bound
  Config = _process_pipeline_Config
  ConfigDict = _process_pipeline_ConfigDict
  normalize_fn: ClassVar[normalize.Config | normalize.ConfigDict]
  clip_fn: ClassVar[clip.Config | clip.ConfigDict]
  def __new__(
    cls,
    data: list[float],
    normalize_fn: normalize.Config | normalize.ConfigDict = ...,
    clip_fn: clip.Config | clip.ConfigDict = ...,
  ) -> list[float]: ...
