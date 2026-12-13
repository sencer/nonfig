# nonfig

![CI](https://github.com/sencer/nonfig/actions/workflows/ci.yml/badge.svg)
[![codecov](https://codecov.io/gh/sencer/nonfig/branch/master/graph/badge.svg)](https://app.codecov.io/github/sencer/nonfig)

**Automatic Pydantic config generation from class and function signatures.**

`nonfig` turns classes and selected function parameters into configurable,
serializable, validated Pydantic models. It is designed for code-first experiment
configuration: define normal Python components, mark tunable function parameters
with `Hyper[T]`, compose nested configs with `DEFAULT`, and generate stubs when
IDEs need help with dynamic classes.

## Quick Example

```python
from nonfig import DEFAULT, Ge, Hyper, configurable


@configurable
class Optimizer:
  def __init__(self, lr: Hyper[float, Ge[0]] = 0.01, momentum: float = 0.9):
    self.lr = lr
    self.momentum = momentum


@configurable
class Model:
  def __init__(
    self,
    hidden_size: int = 128,
    optimizer: Optimizer = DEFAULT,
  ):
    self.hidden_size = hidden_size
    self.optimizer = optimizer


config = Model.Config(hidden_size=256, optimizer={"lr": 0.001})
model = config.make()

assert isinstance(model.optimizer, Optimizer)
```

## Installation

```bash
pip install nonfig
# Optional YAML support:
pip install nonfig[yaml]
```

## Core Concepts

### Classes & Dataclasses

The `@configurable` decorator generates a `.Config` class that captures parameters:

```python
from nonfig import configurable


@configurable
class Optimizer:
  def __init__(self, lr: float = 0.01, momentum: float = 0.9):
    self.lr = lr
    self.momentum = momentum


# Direct instantiation still works
opt = Optimizer(lr=0.001)

# Or use Config for validation + serialization
config = Optimizer.Config(lr=0.001)
opt = config.make()  # Returns Optimizer instance
```

For dataclasses, always place `@configurable` above `@dataclass` (`@configurable` outermost). Children that declare dataclass fields need `@dataclass` plus outer `@configurable`; empty, method-only, and `ClassVar`-only children remain automatically configurable:

```python
from dataclasses import dataclass
from nonfig import configurable


@configurable
@dataclass
class Model:
  hidden_size: int = 128
  dropout: float = 0.1
```

Every call to `.make()` produces a fresh target instance. Internal caching applies to generated schemas and class-level candidate-field metadata, never caching created target instances.

Direct construction resolves `DEFAULT` the same way: for a class with `optimizer: Optimizer = DEFAULT`, `Model()` builds a fresh `Optimizer` exactly as `Model.Config().make()` does. Generated Configs pickle (including presets and nested Configs), so they can be sent to worker processes.

### Tree versus Graph Instantiation (`make_graph`)

By default, `config.make()` uses a strict **Tree Model**: every nested Config produces a fresh, independent Python object, and cyclic references raise `RecursionError`.

When you need multiple Config fields that reference the same Config object to share one runtime instance (e.g. database pools, cache clients, or neural network tied weights), use `nonfig.make_graph(config)`:

```python
from nonfig import configurable, make_graph


@configurable
class Database:
  def __init__(self, uri: str) -> None:
    self.uri = uri


@configurable
class App:
  def __init__(self, primary: Database, replica: Database) -> None:
    self.primary = primary
    self.replica = replica


shared_db = Database.Config(uri="postgres://localhost:5432")
app_cfg = App.Config(primary=shared_db, replica=shared_db)

# Tree model (.make()): separate instances
app_tree = app_cfg.make()
assert app_tree.primary is not app_tree.replica

# Graph model (make_graph()): shared runtime instance
app_graph = make_graph(app_cfg)
assert app_graph.primary is app_graph.replica
```

`make_graph` constructs each distinct Config identity once using ordinary target call semantics, so `__new__`, metaclass `__call__`, and `__init__` receive the configured arguments normally. It supports acyclic graphs and raises `CircularDependencyError` for cycles in Config references or containers. Break a cycle or construct and wire those runtime objects manually. Serialization remains Config serialization: `model_dump()` and `model_dump_json()` serialize Config data, while `make_graph()` only constructs runtime objects after configuration is loaded.

### Functions with Hyper

For functions, use `Hyper[T]` to mark configurable parameters:

```python
from nonfig import Ge, Gt, Hyper, configurable


@configurable
def train(
  data: list[float],  # Runtime argument (not a hyperparameter)
  *,
  epochs: Hyper[int, Ge[1]] = 100,
  lr: Hyper[float, Gt[0.0]] = 0.001,
) -> dict:
  return {"trained": True}


# Create a configured function
trainer = train.Config(epochs=50, lr=0.01).make()
result = trainer(data=[1.0, 2.0, 3.0])
```

`configurable` also accepts a `functools.partial` (arguments it supplies leave
the Config; keyword arguments become defaults) and a callable object, which is
returned as is. Their Configs cannot be pickled, and a callable object resolves
`DEFAULT` only through `Config.make()`, not when called directly.

### Constraints & Validation

The `Hyper[T]` annotation attaches validation constraints:

```python
from nonfig import Ge, Gt, Hyper, Le, MinLen, Pattern, configurable


@configurable
class Network:
  def __init__(
    self,
    learning_rate: Hyper[float, Gt[0.0]],  # Required, > 0
    dropout: Hyper[float, Ge[0.0], Le[1.0]] = 0.5,  # 0 <= x <= 1
    name: Hyper[str, MinLen[3], Pattern[r"^[a-z]+$"]] = "net",
  ): ...
```

Defaults follow the same contract as supplied values. They are validated once when
`@configurable` runs, which makes a bad library default fail at the definition rather
than much later in `.make()`. Annotate optional defaults honestly—for example,
`Hyper[list[int] | None] = None` rather than `Hyper[list[int]] = None`.

**Available constraints:** `Ge` (>=), `Gt` (>), `Le` (<=), `Lt` (<), `MinLen`, `MaxLen`, `MultipleOf`, `Pattern`.

### Suggested Search Metadata

`Suggested[...]` marks search-space metadata without making it part of Config
validation. Use it when runtime validation should stay broad, but search tooling
needs practical ranges, steps, seeds, or sampling hints.

```python
from typing import Literal

from nonfig import (
  Ge,
  Gt,
  Hyper,
  LogScale,
  Lt,
  MultipleOf,
  Powers,
  Suggested,
  configurable,
)


@configurable
class Model:
  def __init__(
    self,
    x: Hyper[int, Ge[0], Suggested[Lt[100], MultipleOf[5]]] = 10,
    learning_rate: Hyper[float, Gt[0], Suggested[LogScale, Powers[10, -5, -2]]] = 1e-3,
    method: Hyper[Literal["standard", "fibonacci", "woodie"]] = "standard",
  ):
    self.x = x
    self.learning_rate = learning_rate
    self.method = method
```

In this example:
- `Ge[0]` and `Gt[0]` are enforced by `Model.Config`.
- `Lt[100]`, `MultipleOf[5]`, `LogScale`, and `Powers[...]` are only metadata for
  consumers such as grid search, Optuna adapters, or config UIs.
- `Literal[...]` fields are reported as categorical `choices` automatically.

That last rule applies to every Config field, not only fields wrapped in `Hyper`.
A plain `Literal["fast", "slow"]` is still a useful finite search domain. A bare
`Hyper[int]`, on the other hand, gives search tooling no range or choices and is not
included until constraints or suggested metadata provide a domain.

```python
from nonfig import default_search_space

space = default_search_space(Model.Config)
param = space["learning_rate"]

assert param.metadata[0].gt == 0
assert param.suggested[0] is LogScale
assert param.suggested[1].values == (1e-5, 1e-4, 1e-3, 1e-2)
assert space["method"].choices == ("standard", "fibonacci", "woodie")
```

When called with a Config class, `default_search_space` does not run a field's
`default_factory`; it raises `ValueError` and asks for a Config instance instead.
Constructing the instance runs each factory normally, and discovery follows the
values on that instance:

```python
space = default_search_space(Model.Config())
```

Use `LogScale[2]` to carry a preferred base. Bare `LogScale` means log-scale
sampling with no specific base preference.

### Flattened Configs

`flatten_config` and `unflatten_config` convert nested config dictionaries or
Config models to and from flat keys. The default separator is `__`.

```python
from nonfig import flatten_config, unflatten_config

flat = flatten_config({"optimizer": {"lr": 0.001}})
assert flat == {"optimizer__lr": 0.001}

nested = unflatten_config({"optimizer__lr": 0.001})
assert nested == {"optimizer": {"lr": 0.001}}
```

Nested empty dictionaries and lists round-trip normally. The flattened notation is
deliberately simple, so dictionary keys may not contain the chosen separator and a
nested dictionary key may not be numeric; those spellings would be ambiguous with a
nested path or list index and raise `ValueError`.

### Relational Search Constraints & Trial Hydration

Search spaces frequently involve cross-field relations (e.g. `fast_period < slow_period`). Use `SearchConstraint` to declare relations between config paths or between a path and a literal value:

```python
from nonfig import SearchConstraint, align_to_step, flatten_search_overrides, hydrate_config

constraint = SearchConstraint("fast_period", "<", "slow_period")

# Validate a trial suggestions dict or hydrated config:
constraint.validate({"fast_period": 10, "slow_period": 20})
assert constraint.matches({"fast_period": 10, "slow_period": 20}) is True

# Hydrate a config from flat trial updates with automatic constraint checks:
hydrated = hydrate_config(
  Indicator.Config,
  {"fast_period": 12, "slow_period": 26},
  constraints=[constraint],
)
indicator = hydrated.make()
```

- `flatten_search_overrides(overrides)` flattens nested dictionary structures while keeping primitive sequence leaves (such as categorical choice lists `[10, 20]`) intact.
- `align_to_step(low, high, step)` computes an aligned upper bound using `Decimal` floor division, satisfying stepped float constraints required by Optuna and grid searchers.

### Inheritance & Propagation

`nonfig` supports automatic inheritance. If you inherit from a `@configurable` class, the subclass is automatically made configurable. Children that declare dataclass fields need `@dataclass` with outer `@configurable`; empty, method-only, and `ClassVar`-only children remain automatic.

Furthermore, `nonfig` uses **Smart Parameter Propagation**:
1.  For **dataclasses**, inheritance of configurable fields works natively based on standard Python rules; only children declaring fields need `@dataclass` with outer `@configurable`.
2.  For **standard classes**, if your subclass accepts `**kwargs` in `__init__`, `nonfig` automatically walks the MRO (Method Resolution Order) and pulls in all configurable parameters from all base classes into the Subclass's Config.
3.  This works seamlessly across deep inheritance hierarchies.
4.  If you explicitly define a parameter in the Subclass, it overrides the Base parameter.

```python
@configurable
class Base:
  def __init__(self, x: int = 1):
    self.x = x


# Sub accepts **kwargs, so it inherits 'x' from Base
class Sub(Base):
  def __init__(self, y: int = 2, **kwargs):
    super().__init__(**kwargs)
    self.y = y


# Config has both x and y!
config = Sub.Config(x=10, y=20)
obj = config.make()
assert obj.x == 10
assert obj.y == 20
```

### Polymorphic Configurations

When a `@configurable` container expects a base component, `nonfig` allows you to pass the `.Config` of any subclass. This enables standard object-oriented polymorphism to work naturally with configuration objects.

```python
@configurable
class BaseComponent:
  def __init__(self, val: int = 1):
    self.val = val


class SubComponent(BaseComponent):
  def __init__(self, sub_val: int = 2, **kwargs):
    super().__init__(**kwargs)
    self.sub_val = sub_val


@configurable
class System:
  # Accepts BaseComponent or its subclasses
  def __init__(self, comp: BaseComponent = DEFAULT):
    self.comp = comp


# You can naturally pass a SubComponent.Config where a BaseComponent is expected!
config = System.Config(comp=SubComponent.Config(val=10, sub_val=20))
obj = config.make()
assert isinstance(obj.comp, SubComponent)
assert obj.comp.val == 10
```

### Presets (`Component["name": value]`)

Subscripting a configurable class or a function's `.Type` with `"name": value`
pairs (or an equivalent dict) creates a *preset*: the same component with
different defaults or component choices. Use it in an annotation to give a
nested component context-specific defaults, or name it to reuse a whole
configuration:

```python
@configurable
class Optimizer:
  def __init__(self, lr: float = 0.01, momentum: float = 0.9):
    self.lr = lr
    self.momentum = momentum


@configurable
class Trainer:
  def __init__(self, optimizer: Optimizer["lr": 1e-3] = DEFAULT):
    self.optimizer = optimizer


assert Trainer.Config().optimizer.lr == 1e-3
# A partial mapping keeps the preset's other defaults.
assert Trainer.Config(optimizer={"momentum": 0.5}).optimizer.lr == 1e-3
# The base Config, a subclass Config, or an instance are all accepted.
trainer = Trainer.Config(optimizer=Optimizer.Config(lr=0.1)).make()
assert type(trainer.optimizer) is Optimizer
```

Presets follow a few rules that keep them predictable:

- `Optimizer["lr": 1e-3]` and `Optimizer[{"lr": 1e-3}]` are the same preset,
  and `fn.Type["scale": 2.0]` works the same way for functions.
- A preset is not a new runtime type: its Config builds the original class (or
  binds the original function).
- Presets compose: `Optimizer["lr": 1e-3]["momentum": 0.5]` keeps both
  overrides. Identical presets are the same object.
- Overridden defaults are validated against the field's constraints.
- Linters read annotations as type expressions, so ruff flags `"lr"` (F821) and,
  under `from __future__ import annotations`, UP037 unquotes it. Name presets
  outside annotations (`FastOptimizer = Optimizer["lr": 1e-3]`) to avoid both.

### Cross-Field Validation

Define a `__config_validate__` hook for validation across multiple fields:

```python
@configurable
class Optimizer:
  def __init__(self, name: str = "Adam", momentum: float | None = None):
    self.name = name
    self.momentum = momentum

  @staticmethod
  def __config_validate__(config: "Optimizer.Config") -> "Optimizer.Config":
    if config.name == "SGD" and config.momentum is None:
      raise ValueError("SGD requires momentum to be set")
    return config


# This raises ValueError
Optimizer.Config(name="SGD", momentum=None)
```

### Leaf Markers

By default, any `@configurable` class used as a type hint is transformed into `T | T.Config`. If you want to force a parameter to accept only the raw instance (disabling nested configuration for that field), use `Leaf[T]`:

```python
from nonfig import configurable, Leaf


@configurable
class Processor:
  def __init__(self, model: Leaf[MyModel]):
    # 'model' must be a MyModel instance, not MyModel.Config
    self.model = model
```

### Generic Classes

Named, field-preserving subclasses resolve normal Python generic arguments into
their own Config:

```python
from nonfig import DEFAULT, configurable


@configurable
class Box[T]:
  def __init__(self, value: T):
    self.value = value


class IntBox(Box[int]):
  pass


config = IntBox.Config(value=3)
box = config.make()
assert type(box) is IntBox
assert box.value == 3
assert IntBox.Config.model_fields["value"].annotation is int
```

The binding also flows through field-preserving inheritance chains, dataclasses,
legacy `Generic[T]`, and nested annotations such as `list[T]`. Generated stubs
let the type checker reject `IntBox.Config(value="wrong")`; runtime validation
rejects it too.

`DEFAULT` on an open TypeVar waits for a concrete child:

```python
from nonfig import DEFAULT, configurable


@configurable
class Component:
  pass


@configurable
class Holder[T]:
  def __init__(self, value: T = DEFAULT):
    self.value = value


class ComponentHolder(Holder[Component]):
  pass


assert isinstance(ComponentHolder.Config().make().value, Component)
```

`Holder.Config(value=some_value)` is allowed, while `Holder.Config()` raises a
clear unresolved-TypeVar error. A TypeVar bound constrains acceptable concrete
types but does not choose its own default.

A child may also replace `__init__`: its Config then has the new signature's
fields, at runtime and in the generated stubs. Put ordinary values in Configs or
use the existing dictionary bracket specialization. Generic arguments (`Box[int]`) are
types, and legacy brackets (`Client[{...}]`) remain supported.

On a generic class, generated stubs prioritize native subscription such as
`Box[int]` and omit the incompatible dictionary-override `__class_getitem__`
signature. Dictionary brackets on that same class remain available at runtime.

Legacy `Generic[T]` declarations work the same way. Generated stubs express
them using equivalent PEP 695 syntax so nested Config types inherit the concrete
binding correctly.

### Enums

`nonfig` supports `Enum` and `StrEnum` natively through Pydantic's validation. This is
useful for parameters with a fixed set of options.

```python
from enum import StrEnum
from nonfig import configurable, Hyper


class Precision(StrEnum):
  FLOAT32 = "float32"
  FLOAT16 = "float16"


@configurable
def train(*, precision: Hyper[Precision] = Precision.FLOAT32): ...


# CLI overrides work with enum values
# python train.py precision=float16
```

## External Components

You can make external classes or functions configurable without modifying their source
code using `wrap_external`. This is particularly useful for library code (e.g., JAX,
Scikit-learn).

```python
from sklearn.cluster import KMeans
from nonfig import DEFAULT, Ge, Hyper, configurable, wrap_external

# Wrap the external class to get a Config class
KMeansConfig = wrap_external(
  KMeans,
  overrides={"n_clusters": Hyper[int, Ge[1]]},
)


@configurable
class Experiment:
  def __init__(self, clusterer: KMeansConfig = DEFAULT):
    self.clusterer = clusterer


# Instantiate with overrides
config = Experiment.Config(clusterer=KMeansConfig(n_clusters=8, random_state=0))
experiment = config.make()  # experiment.clusterer is a real KMeans instance
experiment.clusterer.fit(data)
```

### Overriding External Parameters

You can provide type overrides when wrapping external components to add `Hyper`
constraints or specify nested configurations:

```python
KMeansConfig = wrap_external(
  KMeans,
  overrides={"n_clusters": Hyper[int, Ge[1]]},
)
```

### Selective vs. Greedy Configuration

There is a key difference in how parameters are extracted between the two methods:

- **`@configurable` (Selective):** Only extracts parameters explicitly annotated with `Hyper[...]`, `DEFAULT`, a `Config` class as a default value, or an annotation that is itself a Config type. Regular parameters are treated as runtime arguments that must be passed to `.make()`.
- **`wrap_external` (Greedy):** Automatically extracts every supported parameter in the target's signature into the configuration by default. For external functions, `runtime_args` can leave selected parameters for call time.

For external functions, use `runtime_args` to leave selected parameters for call
time while greedily configuring the rest:

```python
import numpy as np

GridConfig = wrap_external(np.linspace, runtime_args=["start", "stop"])

grid = GridConfig(num=11).make()
values = grid(0, 1)
```

## Function Type Proxies

When using a `@configurable` function as a type hint for a nested configuration, use
`.Type` to ensure proper validation and IDE support.

```python
@configurable
def preprocess(data: list) -> list: ...


@configurable
class Pipeline:
  def __init__(self, preprocessor: preprocess.Type = DEFAULT):
    self.preprocessor = preprocessor


# The Config for Pipeline will now correctly handle 'preprocessor'
# as either the function itself or its Config.
```

## Integration with JAX, Flax & jaxtyping

`nonfig` is designed to work seamlessly with the JAX ecosystem. It preserves `jaxtyping` annotations and supports Flax `nn.Module` configurations.

### `jaxtyping` & `beartype`

You can combine `@configurable` with runtime type checkers. `nonfig` correctly unwraps these decorators to extract hyperparameters and preserves dimension metadata in the generated Config.

```python
from jaxtyping import Float, Array, jaxtyped
from beartype import beartype
from nonfig import configurable, Hyper


@configurable
@jaxtyped(typechecker=beartype)
def scale_tensor(
  tensor: Float[Array, "batch dim"], scale: Hyper[float] = 1.0
) -> Float[Array, "batch dim"]:
  return tensor * scale


# Dimension metadata "batch dim" is preserved in scale_tensor.Config
# Runtime checks correctly catch invalid shapes passed to the configured function
```

**Important: Decorator Order**
Always place `@configurable` as the **outermost** decorator for functions. This ensures that the configuration logic wraps the fully-decorated function (including type checks).

```python
# Correct: configurable is outer
@configurable
@jaxtyped(typechecker=beartype)
def func(value: int) -> int: ...


# Incorrect: jaxtyped is outer (bypasses type checking in .make())
@jaxtyped(typechecker=beartype)
@configurable
def func(value: int) -> int: ...
```

### Flax Modules

`nonfig` works with Flax modules, allowing you to easily configure layers and models:

```python
import flax.linen as nn


@configurable
class MyLayer(nn.Module):
  features: Hyper[int]
  dtype: Hyper[Any] = jnp.float32

  @nn.compact
  def __call__(self, x):
    # features is available as self.features
    kernel = self.param(
      "kernel", nn.initializers.lecun_normal(), (x.shape[-1], self.features)
    )
    return jnp.dot(x, kernel)


# Configure the module
config = MyLayer.Config(features=128)
layer = config.make()  # Returns a valid MyLayer instance
```

## CLI & Tooling

### Script CLI

Register a script entrypoint with `script.run(...)`. Running the file handles
its own command line (`python train.py --help` lists every field and default),
and the `nonfig` command can inspect config fields, dump editable JSON, or run
with dot-notation overrides. Invalid values and misspelled keys print a short
error and exit with status 2:

```python
from nonfig import configurable, Hyper, script


@configurable
def train(*, epochs: Hyper[int] = 10, lr: Hyper[float] = 0.01) -> dict:
  return {"epochs": epochs, "lr": lr}


if __name__ == "__main__":
  script.run(train)
```

```bash
python train.py epochs=100 lr=0.001
python train.py --help
nonfig help-config train.py
nonfig dump train.py > config.json
nonfig run train.py --config config.json epochs=100
```

### Config Loaders

Load configs from JSON, TOML, or YAML files:

```python
from nonfig import load_json, load_toml, load_yaml

# Load and instantiate
data = load_toml("config.toml")
config = Model.Config(**data)
model = config.make()
```

### Stub Generation

For perfect IDE support (autocomplete and type checking), you can generate `.pyi` stub files for your configurable components:

```bash
nonfig-stubgen src/
```

This tool scans your source code for `@configurable` decorators and generates matching type stubs.

Keyword-only parameters and configurable instance, class, and static methods keep
their owning signatures in the generated stub. Regenerate after changing public
signatures, then run your type checker against code that imports the generated `.pyi`.

What a type checker sees depends on where you look from. In the module that
defines a component, `@configurable` leaves the class a plain class, so
annotations, subclassing, `isinstance`, and direct construction all type-check,
but `Component.Config` is dynamic there (Python's type system cannot let a
decorator add an attribute to a class). Modules that import the component see
`.Config`, nested fields, presets, and `make()` fully typed through the stubs.
Configurable functions are typed in both places.

Stub generation follows imports into sibling modules and installed packages
(reading their source, never importing them), so subclasses of imported
components, fields they inherit, and imported field types are described
exactly. A library that publishes configurable components should ship its
generated stubs.

Stub generation is best-effort across a directory. Files with syntax or constraint
errors are reported and skipped while valid files are still generated; the command's
success status therefore is not a replacement for a Python syntax check in CI.

## Serialization

Configs are Pydantic models with full serialization support:

```python
config = Model.Config(hidden_size=256)

# To dict/JSON
config.model_dump()
config.model_dump_json()

# From dict/JSON
Model.Config.model_validate_json(json_string)
```

## Performance & Best Practices

### Performance

| Pattern | Typical Latency* | Notes |
| :--- | :--- | :--- |
| **Raw Instantiation** | ~0.15us | Baseline Python class |
| **Direct Call** | ~0.09us | Zero overhead on decorated function |
| **`Config.make()`** | ~0.17us | Fresh function-target construction |
| **`Config.make()`** | ~0.29us | Fresh class-target construction |
| **Reused `make()`** | ~0.17us | Hot path: repeatedly calling make() |
| **Full lifecycle** | ~1.85us | `Config(...).make()` |

*Measured on Python 3.12.11, Linux x86_64, AMD EPYC 7B12, 94GB RAM.*

### High-Performance Usage

Since `Config.make()` adds a small overhead (~1us) per call, it is best practice to:

1.  **Configure High-Level Components:** Apply `@configurable` to top-level classes (e.g., `Optimizer`, `Model`, `Pipeline`) rather than low-level utility functions called in tight loops (e.g., `activation_fn`).
2.  **Make Once, Run Many:** Instantiate your configuration *outside* your main loop.

```python
# Best practice: make once at the top level
fn = train.Config(epochs=100).make()

# Then call the optimized bound function repeatedly
for batch in data:
  fn(batch)
```

### Use Keyword-Only Parameters

Place hyperparameters after `*` to make them keyword-only to avoid argument conflicts:

```python
# Recommended
@configurable
def train(data, *, epochs: Hyper[int] = 10, lr: Hyper[float] = 0.01): ...
```

Positional-only parameters cannot become Config fields because `.make()` materializes
configuration by name. `@configurable` rejects that case immediately. When wrapping a
positional-only API, add a small function that accepts the configurable values by
keyword and forwards them positionally.

## Advanced Topics

- **Mutability & Hashability**: Config models created by `nonfig` are frozen (`frozen=True`). Frozen Configs prevent field reassignment but nested Python containers retain ordinary mutability; configs are hashable iff all field values are hashable, enabling use in set collections or as dictionary keys. Target instances materialized via `.make()` retain their natural target mutability and hashability behavior. `BoundFunction` hyperparameter attributes are read-only.
- **Runtime RecursionError**: Cycle detection in `MakeableModel.make()` and `recursive_make()` uses active `ContextVar` path tracking to catch circular references across nested Config objects and container types (`list`, `dict`, `tuple`, `set`, `frozenset`, `Sequence`, `Mapping`), raising a clear `RecursionError`.
- **Exact vs. Lossy Compact Search JSON**: When dumping hyperparameter search payloads via `dump_payload(spec, compact=...)`, `search_space_payload`, or `nonfig dump --compact`:
  - **Default exact encoding** (`compact=False`): Round-trips supported built-in tagged constraints/search hints and preserves default/choices; unsupported custom/opaque metadata raises `TypeError` directing compact.
  - **Lossy compact encoding** (`compact=True`): Omits unsupported opaque defaults plus pattern, length, and opaque metadata while preserving representable choices and numeric bounds/inclusivity/step/log.
- **BoundFunction keywords**: `.keywords` property returns an immutable `Mapping[str, Any]` mapping (runtime `MappingProxyType`).
- **Fresh Instantiation**: `make()` returns a new target object instance every time while schema definitions are cached.
- **Reserved names**: Descriptive errors when clashing with Pydantic or nonfig internals.
- **Thread safety**: Concurrent config creation is fully supported.

## Design Decisions

### Immutable Hyperparameters

When using `Config.make()` on a function, the returned callable (a `BoundFunction`) has its hyperparameters "baked in". By design, you cannot override them by passing keyword arguments during the call. This ensures that the configured function behaves predictably according to its configuration. Passing an override at call-time will raise a `TypeError` (multiple values for keyword argument).

```python
# Create function with baked-in params
fn = train.Config(epochs=50).make()

# This fails:
fn(data, epochs=100)

# Instead, create a new config:
fn = train.Config(epochs=100).make()
fn(data)
```

## API Reference

### Decorators & Types

| Export | Description |
|:-------|:------------|
| `configurable` | Decorator to make classes/functions configurable |
| `Hyper[T, ...]` | Mark a parameter as a hyperparameter with constraints |
| `Leaf[T]` | Mark a parameter as a leaf (no nested config transformation) |
| `DEFAULT` | Sentinel for nested configs with default values |
| `MakeableModel` | Base class for generated Config classes |
| `BoundFunction` | Wrapper for functions with bound hyperparameters |

### Constraints

| Export | Description |
|:-------|:------------|
| `Ge[n]` | Greater than or equal |
| `Gt[n]` | Greater than |
| `Le[n]` | Less than or equal |
| `Lt[n]` | Less than |
| `MinLen[n]` | Minimum length |
| `MaxLen[n]` | Maximum length |
| `MultipleOf[n]` | Must be multiple of |
| `Pattern[r"..."]` | Regex pattern match |

### Utilities

| Export | Description |
|:-------|:------------|
| `script.run(target, ...)` | Register a script entrypoint for the `nonfig` CLI |
| `wrap_external(target)` | Wrap external class/function for configuration |
| `load_json(path)` | Load dict from JSON file |
| `load_toml(path)` | Load dict from TOML file |
| `load_yaml(path)` | Load dict from YAML file (requires `pyyaml`) |
| `nonfig-stubgen <path>` | CLI tool to generate .pyi stubs for IDE support |

## Comparison

| Feature | nonfig | gin-config | hydra | tyro |
| :--- | :--- | :--- | :--- | :--- |
| **Philosophy** | Config from code | Dependency injection | YAML-first | CLI from types |
| **Error Detection** | Decoration + Runtime | Runtime only | Runtime | CLI parse time |
| **Type Checking** | Full (.pyi stubs) | None | Partial | Full |
| **Boilerplate** | Minimal | Minimal | Moderate | Minimal |
| **Serialization** | Pydantic native | Custom | YAML | YAML/JSON |

## Contributing

Contributions welcome! Please open an issue or pull request.

## License

MIT License

---

**nonfig** - Configuration should be effortless.
