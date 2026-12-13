"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Self, TypedDict, override

from nonfig import DEFAULT, MakeableModel as _NCMakeableModel

def example_basic_usage() -> None: ...
def example_custom_config() -> None: ...
def example_config_serialization() -> None: ...
def example_hyperparameter_search() -> None: ...

class DataPreprocessor:
  """Preprocesses input data with normalization and augmentation.

  Configuration:
      normalize (bool)
      augment (bool)
      train_test_split (float)
  """

  class ConfigDict(TypedDict, total=False):
    """Configuration dictionary for DataPreprocessor.

    Configuration:
        normalize (bool)
        augment (bool)
        train_test_split (float)
    """

    normalize: bool
    augment: bool
    train_test_split: float

  class OverridesDict(TypedDict, total=False):
    """Specialization overrides for DataPreprocessor[{...}]."""

    normalize: bool
    augment: bool
    train_test_split: float

  class Config(_NCMakeableModel[DataPreprocessor]):
    """Configuration class for DataPreprocessor.

    Preprocesses input data with normalization and augmentation.

    Configuration:
        normalize (bool)
        augment (bool)
        train_test_split (float)
    """

    normalize: bool
    augment: bool
    train_test_split: float
    def __init__(
      self, *, normalize: bool = ..., augment: bool = ..., train_test_split: float = ...
    ) -> None: ...
    """Initialize configuration for DataPreprocessor.

        Configuration:
            normalize (bool)
            augment (bool)
            train_test_split (float)
        """

    @override
    def make(self) -> DataPreprocessor: ...

  normalize: bool
  augment: bool
  train_test_split: float
  def __init__(
    self, normalize: bool = ..., augment: bool = ..., train_test_split: float = ...
  ) -> None: ...
  @classmethod
  def __class_getitem__(cls, overrides: Any) -> type[Self]: ...

class Optimizer:
  """Gradient descent optimizer with momentum.

  Configuration:
      learning_rate (float)
      momentum (float)
      weight_decay (float)
  """

  class ConfigDict(TypedDict, total=False):
    """Configuration dictionary for Optimizer.

    Configuration:
        learning_rate (float)
        momentum (float)
        weight_decay (float)
    """

    learning_rate: float
    momentum: float
    weight_decay: float

  class OverridesDict(TypedDict, total=False):
    """Specialization overrides for Optimizer[{...}]."""

    learning_rate: float
    momentum: float
    weight_decay: float

  class Config(_NCMakeableModel[Optimizer]):
    """Configuration class for Optimizer.

    Gradient descent optimizer with momentum.

    Configuration:
        learning_rate (float)
        momentum (float)
        weight_decay (float)
    """

    learning_rate: float
    momentum: float
    weight_decay: float
    def __init__(
      self,
      *,
      learning_rate: float = ...,
      momentum: float = ...,
      weight_decay: float = ...,
    ) -> None: ...
    """Initialize configuration for Optimizer.

        Configuration:
            learning_rate (float)
            momentum (float)
            weight_decay (float)
        """

    @override
    def make(self) -> Optimizer: ...

  learning_rate: float
  momentum: float
  weight_decay: float
  def __init__(
    self, learning_rate: float = ..., momentum: float = ..., weight_decay: float = ...
  ) -> None: ...
  @classmethod
  def __class_getitem__(cls, overrides: Any) -> type[Self]: ...

class Model:
  """Simple neural network model.

  Configuration:
      hidden_size (int)
      num_layers (int)
      dropout (float)
      optimizer_config (Optimizer.Config | Optimizer.ConfigDict | Optimizer)
  """

  class ConfigDict(TypedDict, total=False):
    """Configuration dictionary for Model.

    Configuration:
        hidden_size (int)
        num_layers (int)
        dropout (float)
        optimizer_config (Optimizer.Config | Optimizer.ConfigDict | Optimizer)
    """

    hidden_size: int
    num_layers: int
    dropout: float
    optimizer_config: _NCMakeableModel[Optimizer] | Optimizer.ConfigDict | Optimizer

  class OverridesDict(TypedDict, total=False):
    """Specialization overrides for Model[{...}]."""

    hidden_size: int
    num_layers: int
    dropout: float
    optimizer_config: type[Optimizer] | Optimizer.Config | Optimizer.ConfigDict

  class Config(_NCMakeableModel[Model]):
    """Configuration class for Model.

    Simple neural network model.

    Configuration:
        hidden_size (int)
        num_layers (int)
        dropout (float)
        optimizer_config (Optimizer.Config | Optimizer.ConfigDict | Optimizer)
    """

    hidden_size: int
    num_layers: int
    dropout: float
    optimizer_config: _NCMakeableModel[Optimizer] | Optimizer
    def __init__(
      self,
      *,
      hidden_size: int = ...,
      num_layers: int = ...,
      dropout: float = ...,
      optimizer_config: _NCMakeableModel[Optimizer]
      | Optimizer.ConfigDict
      | Optimizer = DEFAULT,
    ) -> None: ...
    """Initialize configuration for Model.

        Configuration:
            hidden_size (int)
            num_layers (int)
            dropout (float)
            optimizer_config (Optimizer.Config | Optimizer.ConfigDict | Optimizer)
        """

    @override
    def make(self) -> Model: ...

  hidden_size: int
  num_layers: int
  dropout: float
  optimizer_config: Optimizer
  def __init__(
    self,
    hidden_size: int = ...,
    num_layers: int = ...,
    dropout: float = ...,
    optimizer_config: Optimizer = DEFAULT,
  ) -> None: ...
  @classmethod
  def __class_getitem__(cls, overrides: Any) -> type[Self]: ...

class _train_model_Bound:  # noqa: N801
  """Bound function with hyperparameters as attributes."""

  Type = _train_model_Bound  # noqa: F821
  Config = _train_model_Config  # noqa: F821
  ConfigDict = _train_model_ConfigDict  # noqa: F821
  def __new__(
    cls,
    data: list[float],
    epochs: int = ...,
    batch_size: int = ...,
    preprocessor: DataPreprocessor = DEFAULT,
    model: Model = DEFAULT,
  ) -> dict[str, object]: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def epochs(self) -> int: ...
  @property
  def batch_size(self) -> int: ...
  @property
  def preprocessor(self) -> DataPreprocessor: ...
  @property
  def model(self) -> Model: ...
  def __call__(self, data: list[float]) -> dict[str, object]: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _train_model_ConfigDict(TypedDict, total=False):  # noqa: N801
  """Configuration dictionary for train_model.

  Configuration:
      epochs (int)
      batch_size (int)
      preprocessor (DataPreprocessor.Config | DataPreprocessor.ConfigDict | DataPreprocessor)
      model (Model.Config | Model.ConfigDict | Model)
  """

  epochs: int
  batch_size: int
  preprocessor: (
    _NCMakeableModel[DataPreprocessor] | DataPreprocessor.ConfigDict | DataPreprocessor
  )
  model: _NCMakeableModel[Model] | Model.ConfigDict | Model

class _train_model_Config(_NCMakeableModel[_train_model_Bound]):  # noqa: N801
  """Configuration class for train_model.

  Complete training pipeline.

  Args:
    data: Raw training data
    epochs: Number of training epochs
    batch_size: Batch size for training
    preprocessor: Data preprocessing (nested configs are auto-instantiated)
    model: Model architecture and optimizer

  Returns:
    Training results with final loss and metrics

  Configuration:
      epochs (int)
      batch_size (int)
      preprocessor (DataPreprocessor.Config | DataPreprocessor.ConfigDict | DataPreprocessor)
      model (Model.Config | Model.ConfigDict | Model)
  """

  epochs: int
  batch_size: int
  preprocessor: _NCMakeableModel[DataPreprocessor] | DataPreprocessor
  model: _NCMakeableModel[Model] | Model
  def __init__(
    self,
    *,
    epochs: int = ...,
    batch_size: int = ...,
    preprocessor: _NCMakeableModel[DataPreprocessor]
    | DataPreprocessor.ConfigDict
    | DataPreprocessor = DEFAULT,
    model: _NCMakeableModel[Model] | Model.ConfigDict | Model = DEFAULT,
  ) -> None: ...
  """Initialize configuration for train_model.

    Configuration:
        epochs (int)
        batch_size (int)
        preprocessor (DataPreprocessor.Config | DataPreprocessor.ConfigDict | DataPreprocessor)
        model (Model.Config | Model.ConfigDict | Model)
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
  batch_size: ClassVar[int]
  preprocessor: ClassVar[_NCMakeableModel[DataPreprocessor] | DataPreprocessor]
  model: ClassVar[_NCMakeableModel[Model] | Model]
  def __new__(
    cls,
    data: list[float],
    epochs: int = ...,
    batch_size: int = ...,
    preprocessor: DataPreprocessor = DEFAULT,
    model: Model = DEFAULT,
  ) -> dict[str, object]: ...
