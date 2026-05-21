"""nonfig - Automatic Pydantic config generation from function signatures.

Key exports: ``configurable``, ``wrap_external``, ``Hyper``, ``Leaf``,
``DEFAULT``, constraint markers (``Ge``, ``Le``, …), config loaders
(``load_json``, ``load_yaml``, ``load_toml``), and ``run_cli``.
"""

__version__ = "0.1.2"

from nonfig import script
from nonfig.cli.runner import run_cli
from nonfig.constraints import Ge, Gt, Le, Lt, MaxLen, MinLen, MultipleOf, Pattern
from nonfig.generation import configurable, wrap_external
from nonfig.loaders import load_json, load_toml, load_yaml
from nonfig.models import (
  BoundFunction,
  ConfigValidationError,
  MakeableModel,
)
from nonfig.search import (
  LogScale,
  LogScaleSpec,
  Powers,
  PowersSpec,
  SearchParam,
  Suggested,
  SuggestedMetadata,
  default_search_space,
  flatten_config,
  unflatten_config,
)
from nonfig.typedefs import DEFAULT, Hyper, Leaf, Overrides

# Note: Configurable is a type-only Protocol for static analysis.
# Import it from nonfig.typedefs in TYPE_CHECKING blocks:
#   if TYPE_CHECKING:
#       from nonfig.typedefs import Configurable

__all__ = [
  "DEFAULT",
  "BoundFunction",
  "ConfigValidationError",
  "Ge",
  "Gt",
  "Hyper",
  "Le",
  "Leaf",
  "LogScale",
  "LogScaleSpec",
  "Lt",
  "MakeableModel",
  "MaxLen",
  "MinLen",
  "MultipleOf",
  "Overrides",
  "Pattern",
  "Powers",
  "PowersSpec",
  "SearchParam",
  "Suggested",
  "SuggestedMetadata",
  "__version__",
  "configurable",
  "default_search_space",
  "flatten_config",
  "load_json",
  "load_toml",
  "load_yaml",
  "run_cli",
  "script",
  "unflatten_config",
  "wrap_external",
]
