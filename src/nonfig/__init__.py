"""nonfig - Automatic Pydantic config generation from function signatures.

Key exports: ``configurable``, ``wrap_external``, ``Hyper``, ``Leaf``,
``DEFAULT``, constraint markers (``Ge``, ``Le``, …), config loaders
(``load_json``, ``load_yaml``, ``load_toml``), and script tooling.
"""

__version__ = "0.2.0"

from nonfig import script
from nonfig.constraints import Ge, Gt, Le, Lt, MaxLen, MinLen, MultipleOf, Pattern
from nonfig.generation import configurable, wrap_external
from nonfig.graph import CircularDependencyError, make_graph
from nonfig.loaders import load_config, load_json, load_toml, load_yaml
from nonfig.models import BoundFunction, ConfigValidationError, MakeableModel
from nonfig.search import (
  LogScale,
  LogScaleSpec,
  Powers,
  PowersSpec,
  SearchConstraint,
  SearchConstraintError,
  SearchParam,
  Suggested,
  SuggestedMetadata,
  align_to_step,
  default_search_space,
  flatten_config,
  flatten_search_overrides,
  hydrate_config,
  unflatten_config,
)
from nonfig.typedefs import DEFAULT, Hyper, Leaf, Overrides

__all__ = [
  "DEFAULT",
  "BoundFunction",
  "CircularDependencyError",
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
  "SearchConstraint",
  "SearchConstraintError",
  "SearchParam",
  "Suggested",
  "SuggestedMetadata",
  "__version__",
  "align_to_step",
  "configurable",
  "default_search_space",
  "flatten_config",
  "flatten_search_overrides",
  "hydrate_config",
  "load_config",
  "load_json",
  "load_toml",
  "load_yaml",
  "make_graph",
  "script",
  "unflatten_config",
  "wrap_external",
]
