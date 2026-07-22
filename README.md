# nonfig

![CI](https://github.com/sencer/nonfig/actions/workflows/ci.yml/badge.svg)
[![codecov](https://codecov.io/gh/sencer/nonfig/branch/master/graph/badge.svg)](https://app.codecov.io/github/sencer/nonfig)

**Automatic Pydantic config generation from class and function signatures.**

`nonfig` turns Python classes and selected function parameters into
configurable, serializable, validated Pydantic models. It keeps configuration
code-first: compose components with `DEFAULT`, mark tunable values with
`Hyper[T]`, inspect search spaces, run scripts from editable JSON, and generate
stubs for IDEs.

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
    optimizer: Optimizer = DEFAULT,  # Automatically transforms to Optimizer.Config
  ):
    self.hidden_size = hidden_size
    self.optimizer = optimizer


# Instantiate via Config
config = Model.Config(hidden_size=256, optimizer={"lr": 0.001})
model = config.make()  # Returns a Model instance with a real Optimizer
```

## Installation

```bash
pip install nonfig
# Optional YAML support:
pip install nonfig[yaml]
```

## Core Concepts

### Configuring Classes (Greedy)

When you apply `@configurable` to a class, `nonfig` captures **all** parameters
from your `__init__` method (or dataclass fields) and generates a `.Config`
class.

```python
@configurable
class Model:
  def __init__(self, layers: int = 3, dropout: float = 0.1):
    self.layers = layers
    self.dropout = dropout


# Direct instantiation still works as usual
m = Model(layers=5)

# Config provides validation and serialization
config = Model.Config(layers=10)
m = config.make()  # Returns Model instance
```

### Configuring Functions (Selective)

For functions, `@configurable` is **selective**. It only extracts parameters
marked with `Hyper[T]`, `DEFAULT`, a Config object, or an annotation that is
itself a Config type. Other parameters are treated as "runtime arguments" that
must be passed when calling the configured function.

```python
from nonfig import Gt, Hyper, configurable


@configurable
def train(
  dataset,  # Runtime argument (not in Config)
  *,
  epochs: Hyper[int, Gt[0]] = 10,  # Hyperparameter
  lr: Hyper[float] = 0.01,  # Hyperparameter
):
  print(f"Training for {epochs} epochs with lr={lr}")


# Create a configured version of the function
trainer = train.Config(epochs=20).make()

# Call it with runtime arguments
trainer(my_dataset)  # Uses epochs=20, lr=0.01
```

### Nested Configuration & `DEFAULT`

The power of `nonfig` lies in its ability to compose configurations. Any
`@configurable` class used as a type hint is automatically transformed into a
nested configuration. Use `DEFAULT` to automatically instantiate the nested
config with its own defaults.

```python
@configurable
class Trainer:
  def __init__(self, optimizer: Optimizer = DEFAULT):
    self.optimizer = optimizer


# 'optimizer' can be passed as a dict, an Optimizer.Config, or an Optimizer instance
config = Trainer.Config(optimizer={"lr": 0.0001})
trainer = config.make()
assert isinstance(trainer.optimizer, Optimizer)
```

### Deep Specialization (Bracket Syntax)

You can specialize any `@configurable` class or function at runtime using
bracket syntax. This creates a new specialized component with updated
hyperparameters, allowing for easy "currying" of configurations and deep
overrides.

```python
# Create a specialized Client that uses a specific SubA as its default module
# This returns a new @configurable class!
SpecializedClient = Client[{"module": SubA, "other": {"x": 42}}]

# Instantiate the specialized configuration
config = SpecializedClient.Config()
instance = config.make()
```

Bracket syntax supports **recursive specialization** via nested dictionaries and
works with functions through the `.Type` proxy:

```python
# Deep specialization of a nested hierarchy
SpecAdapter = Adapter[{"manager": {"comp": ComponentA[{"x": 100}]}}]

# Specialize a function's hyperparameters
SpecProcess = process.Type[{"lr": 0.001}]
```

### Validation & Constraints

Use `Hyper[T, ...]` to attach Pydantic-style constraints to your parameters.
These are enforced whenever a `.Config` is created.

Declared defaults are checked when `@configurable` runs, so an invalid default
fails early instead of reaching `.make()`. If `None` is a real value, say so in
the type: `Hyper[list[int] | None] = None`.

```python
from nonfig import Ge, Gt, Hyper, Le, MinLen, Pattern, configurable


@configurable
class Network:
  def __init__(
    self,
    lr: Hyper[float, Gt[0]] = 0.01,
    dropout: Hyper[float, Ge[0], Le[1]] = 0.5,
    name: Hyper[str, MinLen[3], Pattern[r"^[A-Z]"]] = "Net",
  ): ...
```

**Available constraints:** `Ge` (>=), `Gt` (>), `Le` (\<=), `Lt` (\<), `MinLen`,
`MaxLen`, `MultipleOf`, `Pattern`.

### Suggested Search Metadata

Use `Suggested[...]` inside `Hyper[...]` for search-space hints that should
**not** be enforced during Config validation. This lets you keep production
validation broad while still giving optimizers or UI tools useful defaults.

```python
from typing import Literal

from nonfig import Ge, Gt, Hyper, LogScale, Lt, MultipleOf, Powers, Suggested


@configurable
class Model:
  def __init__(
    self,
    # Hard validation: x must be >= 0.
    # Search hint: try values below 100 in steps of 5.
    x: Hyper[int, Ge[0], Suggested[Lt[100], MultipleOf[5]]] = 10,
    # Hard validation: lr must be positive.
    # Search hints: sample logarithmically and consider powers of 10.
    lr: Hyper[float, Gt[0], Suggested[LogScale, Powers[10, -5, -2]]] = 1e-3,
    # Literal domains are inferred automatically as categorical choices.
    method: Hyper[Literal["standard", "fibonacci", "woodie"]] = "standard",
  ):
    self.x = x
    self.lr = lr
    self.method = method
```

`default_search_space(Model.Config)` returns flattened `SearchParam` records
with:

- `metadata`: enforced `Hyper[...]` metadata such as `Ge[0]`.
- `suggested`: non-enforced metadata wrapped by `Suggested[...]`.
- `choices`: finite categorical values inferred from `Literal[...]`.

Any `Literal[...]` Config field is categorical, even without `Hyper`.
Conversely, a bare `Hyper[int]` has no range or choices to search, so it is
omitted until you add constraints, `Suggested[...]`, or a `Literal[...]` domain.

`Powers[10, -5, -2].values` expands to `(1e-5, 1e-4, 1e-3, 1e-2)`. Use
`LogScale[2]` when a specific logarithm base is useful; bare `LogScale` is the
default log-scale marker.

### Flattened Configs

`flatten_config` and `unflatten_config` convert nested config data to and from
separator-based keys. The default separator is `__`.

```python
from nonfig import flatten_config, unflatten_config

flat = flatten_config({"optimizer": {"lr": 0.001}})
assert flat == {"optimizer__lr": 0.001}

nested = unflatten_config({"optimizer__lr": 0.001})
assert nested == {"optimizer": {"lr": 0.001}}
```

Empty nested dictionaries and lists are preserved. Dictionary keys must not
contain the separator, and nested numeric keys are rejected because they are
indistinguishable from list indexes in the flat form.

______________________________________________________________________

## Features

### Inheritance & Smart Propagation

`nonfig` supports automatic inheritance.

- For **dataclasses**, inheritance works natively out of the box.
- For **standard classes**, if a subclass includes `**kwargs` in its `__init__`,
  it automatically inherits all configurable parameters from all its parent
  classes by seamlessly walking the MRO.

```python
@configurable
class Base:
  def __init__(self, x: int = 1):
    self.x = x


class Sub(Base):
  def __init__(self, y: int = 2, **kwargs):
    super().__init__(**kwargs)
    self.y = y


# Sub.Config now has both 'x' and 'y'
config = Sub.Config(x=10, y=20)
```

### Polymorphic Configurations

When a `@configurable` container expects a base component, `nonfig` allows you
to pass the `.Config` of any subclass. This enables standard object-oriented
polymorphism to work naturally with configuration objects.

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


# Naturally pass a SubComponent.Config where a BaseComponent is expected!
config = System.Config(comp=SubComponent.Config(val=10, sub_val=20))
```

### External Components (`wrap_external`)

Make third-party classes (e.g., from JAX or Scikit-learn) configurable without
modifying their code. `wrap_external` is greedy by default, capturing every
supported parameter in the signature.

```python
from sklearn.cluster import KMeans
from nonfig import DEFAULT, Ge, Hyper, configurable, wrap_external

KMeansConfig = wrap_external(KMeans, overrides={"n_clusters": Hyper[int, Ge[1]]})


@configurable
class Experiment:
  def __init__(self, clusterer: KMeansConfig = DEFAULT):
    self.clusterer = clusterer


experiment = Experiment.Config(
  clusterer=KMeansConfig(n_clusters=8, random_state=0)
).make()
experiment.clusterer.fit(data)
```

### Function Type Proxies (`.Type`)

When a `@configurable` function is used as a nested dependency, use `.Type` for
the type hint to enable proper configuration nesting and IDE support.

```python
@configurable
def preprocessor(data): ...


@configurable
class Pipeline:
  """A pipeline with a nested configurable preprocessor."""

  def __init__(self, prep: preprocessor.Type = DEFAULT):
    self.prep = prep
```

### Overriding Nested Defaults

You can override default parameters of nested configurations directly within the
type annotation using the `Overrides` utility. This is particularly useful for
setting different defaults for the same configurable component used in different
contexts.

**Validation:** Since `nonfig` uses `extra="forbid"`, all overrides (including
those in constant dictionaries) are strictly validated against the target's
signature. Misspelled keys will raise a `ValidationError` at decoration time.

```python
from nonfig import Overrides


@configurable
class Strategy:
  def __init__(
    self,
    # Sets default window to 100 specifically for the long MA
    long_ma: Overrides[moving_average.Type, "window":100] = DEFAULT,
    # Sets default window to 3 specifically for the short MA
    short_ma: Overrides[moving_average.Type, "window":3] = DEFAULT,
  ):
    self.long_ma = long_ma
    self.short_ma = short_ma
```

You can also provide a full dictionary of overrides directly:

```python
D = {"window": 100}


@configurable
class Strategy:
  # Injects the entire dictionary D as overrides for the moving average component
  long_ma: Overrides[moving_average.Type, D] = DEFAULT
```

`Overrides` also supports multiple arguments, merging dictionaries, slice
syntax, and even nested dictionaries to reach deeper into the configuration
tree:

```python
@configurable
class ComplexStrategy:
  def __init__(
    self,
    # Merges dictionary, slice syntax, and nested dictionary
    ma: Overrides[
      nested_ma.Type, {"other": 10}, "window":50, "sub_component" : {"param": 1.0}
    ] = DEFAULT,
  ):
    self.ma = ma
```

### Leaf Markers

Use `Leaf[T]` to disable "Config magic" for a specific parameter. This forces
the field to accept **only** raw instances of the class, preventing `nonfig`
from transforming it into a nested configuration.

```python
from nonfig import Leaf


@configurable
class Processor:
  def __init__(self, model: Leaf[MyModel]):
    # 'model' must be a MyModel instance.
    # Passing a dict or MyModel.Config will raise a ValidationError.
    self.model = model
```

**Leaf vs. DEFAULT:**

- **`DEFAULT`** is for **Composition**: It says "This is a sub-component; please
  auto-configure it using its own defaults."
- **`Leaf[T]`** is for **Inversion of Control**: It says "This is an external
  dependency that I (the user) will provide as a pre-instantiated object."

You should **not** use `Leaf[T] = DEFAULT`. They represent opposite intents:
`Leaf` blocks the configuration transformation that `DEFAULT` specifically
requests. This is now enforced at runtime with a `TypeError`.

### JAX, Flax & jaxtyping

`nonfig` is designed for machine learning research:

- **`jaxtyping`**: Preserves dimension metadata and works with `@jaxtyped`.
- **Flax**: Supports `nn.Module` classes natively.
- **Order**: Always place `@configurable` as the **outermost** decorator.

______________________________________________________________________

## Tooling & CLI

### Script CLI

Register a script entrypoint with `script.run(...)`, then use the `nonfig`
command to dump editable config/search metadata, inspect fields, or run with
dot-notation overrides.

```python
from nonfig import Hyper, configurable, script


@configurable
def train(*, epochs: Hyper[int] = 10, lr: Hyper[float] = 0.01) -> dict:
  return {"epochs": epochs, "lr": lr}


if __name__ == "__main__":
  script.run(train)
```

```bash
nonfig help-config train.py
nonfig dump train.py > config.json
nonfig run train.py epochs=100 lr=0.001
```

### IDE Support (`nonfig-stubgen`)

Because `nonfig` generates classes dynamically, IDEs might need help with
autocompletion. Generate `.pyi` stubs for your entire project:

```bash
nonfig-stubgen src/
```

The generated stubs preserve keyword-only parameters and configurable methods.
Run the command again whenever public signatures change. Generation is
best-effort: a file with invalid Python is reported and skipped while other
files continue, so read the error output in CI rather than treating the exit
code as a syntax check.

Config fields cannot be positional-only. `@configurable` reports those
signatures immediately; use a small keyword-accepting wrapper when adapting such
an API.

### Config Loaders

Support for JSON, TOML, and YAML (requires `pyyaml`):

```python
from nonfig import load_yaml

config_data = load_yaml("config.yaml")
config = Model.Config(**config_data)
```

---

## Performance

`nonfig` is optimized for high-performance ML loops. `Config.make()` uses a
cached factory that is 70-80% faster than a standard Pydantic `model_validate`.

| Pattern | Latency | Note |
| :--- | :--- | :--- |
| Raw `Class()` | ~0.15us | Baseline |
| `Config.make()` (Class) | ~0.29us | Reused config instance |
| `Config(...).make()` | ~1.85us | Full lifecycle |

**Best Practice:** Call `.make()` once outside your training loop.

---

## Comparison

| Feature | nonfig | gin-config | hydra | tyro |
| :--- | :--- | :--- | :--- | :--- |
| **Philosophy** | Code-first | DI | YAML-first | CLI-first |
| **Validation** | Pydantic | None | Runtime | Parse-time |
| **Nesting** | Automatic | Manual | Manual | Automatic |
| **IDE Support** | Stubs (.pyi) | None | Partial | Full |

---

## License

MIT License
