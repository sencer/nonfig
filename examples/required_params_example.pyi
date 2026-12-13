"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Self, TypedDict, overload, override

from nonfig import DEFAULT, MakeableModel as _NCMakeableModel

class _train_model_Bound:  # noqa: N801
  """Bound function with hyperparameters as attributes."""

  Type = _train_model_Bound  # noqa: F821
  Config = _train_model_Config  # noqa: F821
  ConfigDict = _train_model_ConfigDict  # noqa: F821
  def __new__(cls, learning_rate: float, epochs: int = ...) -> dict[str, float]: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def learning_rate(self) -> float: ...
  @property
  def epochs(self) -> int: ...
  def __call__(self) -> dict[str, float]: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _train_model_ConfigDict(TypedDict, total=False):  # noqa: N801
  """Configuration dictionary for train_model.

  Configuration:
      learning_rate (float)
      epochs (int)
  """

  learning_rate: float
  epochs: int

class _train_model_Config(_NCMakeableModel[_train_model_Bound]):  # noqa: N801
  """Configuration class for train_model.

  Train a model with the given hyperparameters.

  Configuration:
      learning_rate (float)
      epochs (int)
  """

  learning_rate: float
  epochs: int
  def __init__(self, *, learning_rate: float, epochs: int = ...) -> None: ...
  """Initialize configuration for train_model.

    Configuration:
        learning_rate (float)
        epochs (int)
    """

  @override
  def make(self) -> _train_model_Bound: ...

class train_model:  # noqa: N801
  Type = _train_model_Bound
  Config = _train_model_Config
  ConfigDict = _train_model_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  epochs: ClassVar[int]
  def __new__(cls, learning_rate: float, epochs: int = ...) -> dict[str, float]: ...

class OptionalOptimizer:
  """Optimizer where all params have defaults - works with DEFAULT.

  Configuration:
      learning_rate (float)
      momentum (float)
  """

  class ConfigDict(TypedDict, total=False):
    """Configuration dictionary for OptionalOptimizer.

    Configuration:
        learning_rate (float)
        momentum (float)
    """

    learning_rate: float
    momentum: float

  class OverridesDict(TypedDict, total=False):
    """Specialization overrides for OptionalOptimizer[{...}]."""

    learning_rate: float
    momentum: float

  class Config(_NCMakeableModel[OptionalOptimizer]):
    """Configuration class for OptionalOptimizer.

    Optimizer where all params have defaults - works with DEFAULT.

    Configuration:
        learning_rate (float)
        momentum (float)
    """

    learning_rate: float
    momentum: float
    def __init__(
      self, *, learning_rate: float = ..., momentum: float = ...
    ) -> None: ...
    """Initialize configuration for OptionalOptimizer.

        Configuration:
            learning_rate (float)
            momentum (float)
        """

    @override
    def make(self) -> OptionalOptimizer: ...

  learning_rate: float
  momentum: float
  def __init__(self, learning_rate: float = ..., momentum: float = ...) -> None: ...
  @classmethod
  def __class_getitem__(cls, overrides: Any) -> type[Self]: ...

class Model:
  """Model using nested config with DEFAULT.

  Configuration:
      optimizer (OptionalOptimizer.Config | OptionalOptimizer.ConfigDict | OptionalOptimizer)
      hidden_size (int)
  """

  class ConfigDict(TypedDict, total=False):
    """Configuration dictionary for Model.

    Configuration:
        optimizer (OptionalOptimizer.Config | OptionalOptimizer.ConfigDict | OptionalOptimizer)
        hidden_size (int)
    """

    optimizer: (
      _NCMakeableModel[OptionalOptimizer]
      | OptionalOptimizer.ConfigDict
      | OptionalOptimizer
    )
    hidden_size: int

  class OverridesDict(TypedDict, total=False):
    """Specialization overrides for Model[{...}]."""

    optimizer: (
      type[OptionalOptimizer] | OptionalOptimizer.Config | OptionalOptimizer.ConfigDict
    )
    hidden_size: int

  class Config(_NCMakeableModel[Model]):
    """Configuration class for Model.

    Model using nested config with DEFAULT.

    Configuration:
        optimizer (OptionalOptimizer.Config | OptionalOptimizer.ConfigDict | OptionalOptimizer)
        hidden_size (int)
    """

    optimizer: _NCMakeableModel[OptionalOptimizer] | OptionalOptimizer
    hidden_size: int
    def __init__(
      self,
      *,
      optimizer: _NCMakeableModel[OptionalOptimizer]
      | OptionalOptimizer.ConfigDict
      | OptionalOptimizer = DEFAULT,
      hidden_size: int = ...,
    ) -> None: ...
    """Initialize configuration for Model.

        Configuration:
            optimizer (OptionalOptimizer.Config | OptionalOptimizer.ConfigDict | OptionalOptimizer)
            hidden_size (int)
        """

    @override
    def make(self) -> Model: ...

  optimizer: OptionalOptimizer
  hidden_size: int
  def __init__(
    self, optimizer: OptionalOptimizer = DEFAULT, hidden_size: int = ...
  ) -> None: ...
  @classmethod
  def __class_getitem__(cls, overrides: Any) -> type[Self]: ...

class RequiredOptimizer:
  """Optimizer with required learning rate.

  Configuration:
      learning_rate (float)
      momentum (float)
  """

  class ConfigDict(TypedDict, total=False):
    """Configuration dictionary for RequiredOptimizer.

    Configuration:
        learning_rate (float)
        momentum (float)
    """

    learning_rate: float
    momentum: float

  class OverridesDict(TypedDict, total=False):
    """Specialization overrides for RequiredOptimizer[{...}]."""

    learning_rate: float
    momentum: float

  class Config(_NCMakeableModel[RequiredOptimizer]):
    """Configuration class for RequiredOptimizer.

    Optimizer with required learning rate.

    Configuration:
        learning_rate (float)
        momentum (float)
    """

    learning_rate: float
    momentum: float
    @overload
    def __init__(self, *, learning_rate: float, momentum: float = ...) -> None: ...
    @overload
    def __init__(
      self, *, learning_rate: float = ..., momentum: float = ...
    ) -> None: ...
    def __init__(self, **_kwargs: Any) -> None: ...
    """Initialize configuration for RequiredOptimizer.

        Configuration:
            learning_rate (float)
            momentum (float)
        """

    @override
    def make(self) -> RequiredOptimizer: ...

  learning_rate: float
  momentum: float
  def __init__(self, learning_rate: float, momentum: float = ...) -> None: ...
  @classmethod
  def __class_getitem__(cls, overrides: Any) -> type[Self]: ...

class Pipeline:
  """Pipeline that requires an optimizer config (no default).

  Configuration:
      optimizer (RequiredOptimizer.Config | RequiredOptimizer.ConfigDict | RequiredOptimizer)
      learning_rate_scale (float)
  """

  class ConfigDict(TypedDict, total=False):
    """Configuration dictionary for Pipeline.

    Configuration:
        optimizer (RequiredOptimizer.Config | RequiredOptimizer.ConfigDict | RequiredOptimizer)
        learning_rate_scale (float)
    """

    optimizer: (
      _NCMakeableModel[RequiredOptimizer]
      | RequiredOptimizer.ConfigDict
      | RequiredOptimizer
    )
    learning_rate_scale: float

  class OverridesDict(TypedDict, total=False):
    """Specialization overrides for Pipeline[{...}]."""

    optimizer: (
      type[RequiredOptimizer] | RequiredOptimizer.Config | RequiredOptimizer.ConfigDict
    )
    learning_rate_scale: float

  class Config(_NCMakeableModel[Pipeline]):
    """Configuration class for Pipeline.

    Pipeline that requires an optimizer config (no default).

    Configuration:
        optimizer (RequiredOptimizer.Config | RequiredOptimizer.ConfigDict | RequiredOptimizer)
        learning_rate_scale (float)
    """

    optimizer: _NCMakeableModel[RequiredOptimizer] | RequiredOptimizer
    learning_rate_scale: float
    @overload
    def __init__(
      self,
      *,
      optimizer: _NCMakeableModel[RequiredOptimizer]
      | RequiredOptimizer.ConfigDict
      | RequiredOptimizer,
      learning_rate_scale: float = ...,
    ) -> None: ...
    @overload
    def __init__(
      self,
      *,
      optimizer: _NCMakeableModel[RequiredOptimizer]
      | RequiredOptimizer.ConfigDict
      | RequiredOptimizer = ...,
      learning_rate_scale: float = ...,
    ) -> None: ...
    def __init__(self, **_kwargs: Any) -> None: ...
    """Initialize configuration for Pipeline.

        Configuration:
            optimizer (RequiredOptimizer.Config | RequiredOptimizer.ConfigDict | RequiredOptimizer)
            learning_rate_scale (float)
        """

    @override
    def make(self) -> Pipeline: ...

  optimizer: RequiredOptimizer
  learning_rate_scale: float
  def __init__(
    self, optimizer: RequiredOptimizer, learning_rate_scale: float = ...
  ) -> None: ...
  @classmethod
  def __class_getitem__(cls, overrides: Any) -> type[Self]: ...
