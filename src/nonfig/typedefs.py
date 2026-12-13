"""Core type definitions: ``Hyper``, ``Leaf``, ``DEFAULT``, and static-analysis protocols."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Never, Protocol

if TYPE_CHECKING:
  from nonfig.models import DefaultSentinel, HyperMarker, LeafMarker

__all__ = [
  "DEFAULT",
  "ConfigurableFunc",
  "Hyper",
  "Leaf",
  "Overrides",
]


if TYPE_CHECKING:
  # At type-checking time, DEFAULT should be assignable to any type
  # Using Never makes it a bottom type that's assignable to anything
  DEFAULT: Never
  # Leaf[T] is just T with metadata
  type Leaf[T] = Annotated[T, LeafMarker]
else:
  from nonfig.models import DefaultSentinel, LeafMarker

  DEFAULT = DefaultSentinel()

  class Leaf(LeafMarker):
    """
    Marker to prevent a type from being transformed into a nested config.

    Usage:
      ```python
      x: Hyper[Leaf[MyConfig]]  # Use MyConfig instance directly, don't allow MyConfig.Config
      ```
    """

    __slots__ = ()

    def __class_getitem__(cls, t: Any) -> Any:
      return Annotated[t, cls]


if TYPE_CHECKING:
  # At type-checking time, Overrides[T, Args] is an alias to Annotated[T, Args]
  # This allows the beautiful Overrides[Type, "key": value] syntax.
  from typing import Annotated as Overrides
else:

  class Overrides:
    """
    Utility for overriding nested configurations in type hints (Deprecated).

    .. deprecated:: 0.2.0
       Use direct slice override syntax instead: ``fn.Type['key': val]`` or
       ``Class['key': val]``.

    Usage:
      ```python
      long: MA.Type["window": 100] = DEFAULT
      ```
    """

    __slots__ = ()

    def __class_getitem__(cls, args: Any) -> Any:
      from typing import Annotated
      import warnings

      warnings.warn(
        (
          "Overrides[T, ...] is deprecated and will be removed in a future version. "
          + "Use shorthand syntax directly instead (e.g. fn.Type['key': val] or Class['key': val])."
        ),
        DeprecationWarning,
        stacklevel=2,
      )

      if not isinstance(args, tuple):
        return args
      inner_type = args[0]
      metadata = args[1:]
      return Annotated[inner_type, *metadata]


if TYPE_CHECKING:
  # At type-checking time, Hyper[T] is just T with metadata
  # This makes it fully transparent to type checkers
  type Hyper[T, *Args] = Annotated[T, HyperMarker, *Args]
else:
  from nonfig.models import HyperMarker

  class Hyper:
    """
    Type annotation for hyperparameters.

    Usage:
      ```python
      x: Hyper[int]  # Simple hyperparameter
      x: Hyper[int, Ge[0], Le[100]]  # With constraints
      ```

    For classes/dataclasses: marks a field as a hyperparameter
    For functions: separates config args from call args
    """

    __slots__ = ()

    def __class_getitem__(cls, args: Any) -> Any:
      if not isinstance(args, tuple):
        # Single type: Hyper[int]
        return Annotated[args, HyperMarker]
      # Type with constraints: Hyper[int, Ge[0], Le[100]]
      inner_type = args[0]
      constraints = args[1:]
      return Annotated[inner_type, HyperMarker, *constraints]


if TYPE_CHECKING:
  from nonfig.models import BoundFunction, MakeableModel

  class ConfigurableFunctionType(Protocol):
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...
    @classmethod
    def __class_getitem__(cls, item: Any) -> Any: ...

  class ConfigurableFunc[**P, R]:
    """
    Phantom class enabling ``fn.Type`` and ``fn.Config`` in type annotations.

    Never instantiated at runtime.  It exists so that type checkers treat
    a ``@configurable`` function as a class-like namespace, allowing
    ``fn.Type`` (for nested dependency hints) and ``fn.Config(...)``
    (for configuration construction) to resolve correctly.
    """

    # The .Type attribute for typing arguments: def app(m: mul.Type): ...
    class Type(ConfigurableFunctionType):
      pass

    # ``fn.Config(...)`` takes the hyperparameters only, a subset of P that
    # cannot be spelled as a type, so its arguments are left unchecked here;
    # generated stubs type them exactly.
    @classmethod
    def Config(cls, **kwargs: Any) -> MakeableModel[BoundFunction[P, R]]: ...

    # __new__ allows the "class" to be called like a function returning R
    # This matches the runtime behavior where fn(args) -> R
    def __new__(cls, *args: P.args, **kwargs: P.kwargs) -> R: ...

else:
  # Runtime placeholder - only used for type checking
  ConfigurableFunc = None
