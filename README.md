# nonfig

![CI](https://github.com/sencer/nonfig/actions/workflows/ci.yml/badge.svg)
[![codecov](https://codecov.io/gh/sencer/nonfig/branch/master/graph/badge.svg)](https://app.codecov.io/github/sencer/nonfig)

**Turn ordinary Python signatures into validated, composable configuration.**

`nonfig` generates Pydantic models from the classes and functions you already
write. There is no second hierarchy of config classes to maintain, no YAML
schema drifting away from the code, and no loss of type information when a
configuration becomes an object.

```python
from nonfig import DEFAULT, Ge, Hyper, configurable


@configurable
class Optimizer:
  def __init__(self, lr: Hyper[float, Ge[0]] = 0.01):
    self.lr = lr


@configurable
class Model:
  def __init__(self, width: int = 128, optimizer: Optimizer = DEFAULT):
    self.width = width
    self.optimizer = optimizer


config = Model.Config(width=256, optimizer={"lr": 0.001})

assert config.model_dump() == {
  "width": 256,
  "optimizer": {"lr": 0.001},
}

model = config.make()
assert isinstance(model, Model)
assert isinstance(model.optimizer, Optimizer)
```

That small example already gives you:

- Pydantic validation and serialization;
- recursive construction of real Python objects;
- generated IDE and type-checker support;
- a machine-readable hyperparameter search space;
- JSON, TOML, YAML, and command-line workflows.

## Install

`nonfig` requires Python 3.12 or newer.

```bash
pip install nonfig
```

YAML support is optional:

```bash
pip install 'nonfig[yaml]'
```

## The three ideas

Most `nonfig` programs use only three concepts:

1. `@configurable` creates a nested `.Config` model.
1. `DEFAULT` asks a nested component to build its default Config.
1. `Hyper[T, ...]` marks a value as searchable and attaches constraints.

The original class remains an ordinary class. You can instantiate it directly or
go through its generated Config when you need validation, serialization,
composition, or tooling. Direct construction resolves `DEFAULT` too, so
`Model()` builds its nested components just like `Model.Config().make()`.

```python
@configurable
class Encoder:
  def __init__(self, dimensions: int = 64, normalize: bool = True):
    self.dimensions = dimensions
    self.normalize = normalize


direct = Encoder(dimensions=128)
configured = Encoder.Config(dimensions=128).make()

assert vars(direct) == vars(configured)
```

Dataclasses work too. Always place `@configurable` above `@dataclass`
(`@configurable` outermost). Children that declare dataclass fields need
`@dataclass` plus outer `@configurable`; empty, method-only, and `ClassVar`-only
children remain automatically configurable:

```python
from dataclasses import dataclass


@configurable
@dataclass
class Dataset:
  name: str = "train"
  batch_size: int = 32


dataset = Dataset.Config(batch_size=64).make()
```

Every call to `config.make()` produces a fresh target instance. Internal caching
accelerates schema resolution and class-level candidate-field lookup, but target
instances themselves are never cached. To share runtime instances across
multiple fields, use `nonfig.make_graph(config)` (see [Tree versus Graph
Instantiation](#tree-versus-graph-instantiation)).

## Compose real object graphs

Annotating one configurable class with another turns the nested field into a
nested Config. `DEFAULT` constructs that Config from the component's own
defaults.

```python
@configurable
class DataLoader:
  def __init__(self, batch_size: int = 32, shuffle: bool = True):
    self.batch_size = batch_size
    self.shuffle = shuffle


@configurable
class Trainer:
  def __init__(
    self,
    epochs: int = 10,
    loader: DataLoader = DEFAULT,
    optimizer: Optimizer["lr": 1e-3] = DEFAULT,
  ):
    self.epochs = epochs
    self.loader = loader
    self.optimizer = optimizer


config = Trainer.Config(
  epochs=50,
  loader={"batch_size": 128},
  optimizer=Optimizer.Config(lr=3e-4),  # An explicit nested Config also works.
)

trainer = config.make()
assert trainer.loader.batch_size == 128
assert trainer.optimizer.lr == 3e-4
```

A nested field accepts a dictionary, the component's Config (or a subclass's
Config), or an already constructed component. This makes Configs pleasant at file
boundaries without forcing the rest of your application to know about
configuration machinery.

`Optimizer["lr": 1e-3]` is a *preset*: the same component with different
defaults in this one place. It is spelled the same way for classes and
functions (`normalize.Type["scale": 2.0]`), and `Optimizer[{"lr": 1e-3}]` means
the same thing. A partial dictionary keeps the preset's other defaults, and the
object you get back is a plain `Optimizer`:

```python
default_config = Trainer.Config()
assert default_config.optimizer.lr == 1e-3

custom_config = Trainer.Config(optimizer={"lr": 0.1})
assert custom_config.optimizer.lr == 0.1

assert type(default_config.make().optimizer) is Optimizer
```

Linters read the inside of an annotation as type expressions: ruff reports
`"lr"` as an undefined name (F821), and with `from __future__ import annotations`
its UP037 autofix removes the quotes. Name a preset outside the annotation to
avoid both. The generated stubs resolve the name to the original type:

```python
FastOptimizer = Optimizer["lr": 1e-3]


@configurable
class FastTrainer:
  def __init__(self, optimizer: FastOptimizer = DEFAULT):
    self.optimizer = optimizer


assert FastTrainer.Config().optimizer.lr == 1e-3
```

### Tree versus Graph Instantiation

`nonfig` supports two instantiation models depending on your needs:

- **`config.make()` (Tree Model, Default)**: Every occurrence of a nested Config
  creates a fresh target instance. Independent instances avoid unintended shared
  state, and cycles raise `RecursionError`.
- **`nonfig.make_graph(config)` (Graph Model, Opt-in)**: Multiple references to
  the same Config identity (`cfg1 is cfg2`) are constructed once, so every
  reference points to the same runtime object (`app.primary is app.replica`).

`make_graph` uses ordinary target constructor calls, so `__new__`, metaclass
`__call__`, and `__init__` receive the configured arguments normally. It
supports acyclic graphs and rejects cycles in Config references or containers
with `CircularDependencyError`; break the cycle or construct and wire those
runtime objects manually. Serialization remains Config serialization:
`model_dump()` and `model_dump_json()` serialize Config data, while
`make_graph()` only constructs runtime objects after configuration is loaded.

```python
from nonfig import make_graph


@configurable
class Database:
  def __init__(self, uri: str = "sqlite://"):
    self.uri = uri


@configurable
class App:
  def __init__(self, primary: Database = DEFAULT, replica: Database = DEFAULT):
    self.primary = primary
    self.replica = replica


shared_db = Database.Config(uri="postgres://localhost:5432")
app_cfg = App.Config(primary=shared_db, replica=shared_db)

# Tree: separate instances
tree_app = app_cfg.make()
assert tree_app.primary is not tree_app.replica

# Graph: shared instance
graph_app = make_graph(app_cfg)
assert graph_app.primary is graph_app.replica
```

Configs are ordinary Pydantic models:

```python
json_text = config.model_dump_json(indent=2)
same_config = Trainer.Config.model_validate_json(json_text)

assert same_config.model_dump() == config.model_dump()
```

## Validate once, search intentionally

`Hyper` uses normal Python types plus reusable Pydantic-style constraints.
Invalid defaults fail when the class is decorated; invalid inputs fail when a
Config is created.

```python
from typing import Literal

from nonfig import Gt, Le, LogScale, Powers, Suggested


@configurable
class Training:
  def __init__(
    self,
    epochs: Hyper[int, Gt[0], Le[10_000]] = 100,
    lr: Hyper[
      float,
      Gt[0],
      Suggested[LogScale, Powers[10, -5, -2]],
    ] = 1e-3,
    schedule: Hyper[Literal["constant", "cosine"]] = "cosine",
  ):
    self.epochs = epochs
    self.lr = lr
    self.schedule = schedule
```

Hard constraints are validated. `Suggested[...]` metadata guides an optimizer or
UI without narrowing what production configuration may accept.

```python
from nonfig import default_search_space


space = default_search_space(Training.Config)

assert set(space) == {"epochs", "lr", "schedule"}
assert space["schedule"].choices == ("constant", "cosine")
assert space["lr"].suggested == (
  LogScale,
  Powers[10, -5, -2],
)
```

Available constraints include `Ge`, `Gt`, `Le`, `Lt`, `MinLen`, `MaxLen`,
`MultipleOf`, and `Pattern`. Literal fields automatically become categorical
search choices.

When called with a Config class, `default_search_space` does not execute a
field's `default_factory`; it raises `ValueError` and asks for a Config instance
instead. Constructing the instance runs the factory once, after which search
space discovery follows the resulting value:

```python
space = default_search_space(Training.Config())
```

### Relational Constraints and Trial Hydration

Search spaces frequently involve cross-field relations (e.g. `fast_period <
slow_period`). Use `SearchConstraint` to declare relations between paths or
between a path and a literal value:

```python
from nonfig import SearchConstraint, align_to_step, hydrate_config


@configurable
class Indicator:
  def __init__(
    self,
    fast_period: Hyper[int, Ge[1]] = 12,
    slow_period: Hyper[int, Ge[1]] = 26,
  ):
    self.fast_period = fast_period
    self.slow_period = slow_period


constraint = SearchConstraint("fast_period", "<", "slow_period")

# Validate trial dictionary or config:
constraint.validate({"fast_period": 10, "slow_period": 20})

# Hydrate a config from flat trial updates with automatic constraint checks:
hydrated = hydrate_config(
  Indicator.Config,
  {"fast_period": 12, "slow_period": 26},
  constraints=[constraint],
)
indicator = hydrated.make()
```

For stepped float intervals (e.g. Optuna suggestions requiring `(high - low)` to
be an exact multiple of `step`), `align_to_step(low, high, step)` computes the
aligned upper bound via Decimal floor division.

## Configure functions without capturing runtime data

Classes are greedy: every constructor field belongs to their Config. Functions
are selective: only parameters marked with `Hyper`, `DEFAULT`, a Config, or a
configurable type become configuration. Everything else remains a call-time
argument.

```python
@configurable
def evaluate(
  samples: list[float],
  *,
  threshold: Hyper[float, Ge[0], Le[1]] = 0.5,
) -> list[bool]:
  return [sample >= threshold for sample in samples]


strict_evaluator = evaluate.Config(threshold=0.8).make()

assert strict_evaluator([0.2, 0.8, 0.9]) == [False, True, True]
```

Configurable functions can themselves be nested dependencies. Use `.Type` in the
annotation:

```python
@configurable
def normalize(value: float, *, scale: Hyper[float] = 1.0) -> float:
  return value * scale


@configurable
class Pipeline:
  def __init__(self, transform: normalize.Type = DEFAULT):
    self.transform = transform


pipeline = Pipeline.Config(transform={"scale": 2.0}).make()
assert pipeline.transform(3.0) == 6.0
```

`configurable` also accepts a `functools.partial` or an object with `__call__`.
Arguments a partial already supplies leave the Config, and keyword arguments it
supplies become defaults. A callable object is returned as is, so its attributes
stay available:

```python
from functools import partial


def score(samples: list[float], *, threshold: Hyper[float] = 0.5) -> float:
  return sum(sample >= threshold for sample in samples) / len(samples)


strict_score = configurable(partial(score, threshold=0.8))
assert strict_score.Config().threshold == 0.8


class Cutoff:
  def __init__(self, label: str) -> None:
    self.label = label

  def __call__(self, value: float, *, cutoff: Hyper[float] = 0.5) -> bool:
    return value >= cutoff


high = configurable(Cutoff("high"))
assert high.label == "high"
assert high.Config(cutoff=0.9).make()(0.95)
```

Two limits apply. Their Configs cannot be pickled, since pickle cannot import a
partial or an instance by name. A callable object resolves `DEFAULT` in
`Config.make()` but not when called directly, because wrapping it would hide its
attributes.

## Reusable specialization: types versus topology

There are two complementary ways to build reusable configurations. The rule is
simple:

- specialize **generic types through inheritance**;
- specialize **component topology with dictionaries**.

### Fix a generic type with a named child

When a class is genuinely generic, create a field-preserving child. The child
gets its own Config with concrete runtime validation and concrete generated
stubs.

```python
from pydantic import ValidationError


@configurable
class Box[T]:
  def __init__(self, value: T | None = None):
    self.value = value


class IntBox(Box[int]):
  pass


box = IntBox.Config(value=3).make()
assert type(box) is IntBox

try:
  IntBox.Config(value="three")
except ValidationError:
  pass
else:
  raise AssertionError("IntBox accepted a string")
```

This works through multiple inheritance levels, with dataclasses, with legacy
`Generic[T]`, and inside annotations such as `list[T]`, unions, tuples, and
callables.

An open generic may use `DEFAULT`, but the default is not selected until a named
child binds its type:

```python
@configurable
class Component:
  def __init__(self, size: int = 1):
    self.size = size


@configurable
class Holder[T]:
  def __init__(self, value: T = DEFAULT):
    self.value = value


class ComponentHolder(Holder[Component]):
  pass


holder = ComponentHolder.Config().make()
assert isinstance(holder.value, Component)
```

A child may also replace `__init__`: its Config then has the new signature's
fields, at runtime and in the generated stubs.

### Describe a component graph with a dictionary

Topology specialization chooses which configurable components occupy which roles
while leaving the components' own parameters configurable.

```python
@configurable
class BaseOptimizer:
  def __init__(self, lr: float = 0.01):
    self.lr = lr


@configurable
class Adam(BaseOptimizer):
  def __init__(self, beta: float = 0.9, **kwargs):
    super().__init__(**kwargs)
    self.beta = beta


@configurable
class Experiment:
  def __init__(self, optimizer: BaseOptimizer = DEFAULT, steps: int = 100):
    self.optimizer = optimizer
    self.steps = steps


AdamExperiment = Experiment[{"optimizer": Adam}]

config = AdamExperiment.Config(optimizer={"lr": 3e-4, "beta": 0.95})
experiment = config.make()

assert isinstance(experiment.optimizer, Adam)
assert experiment.optimizer.lr == 3e-4
```

Overrides may be nested, and presets compose (`Experiment[a][b]` is
`Experiment[a | b]`), so a compact declaration can name an entire reusable
application topology. A preset is not a new runtime type: its Config builds an
`Experiment`, and identical presets are the same object.

```python
FastAdamExperiment = Experiment[
  {
    "optimizer": Adam[{"lr": 1e-3}],
    "steps": 20,
  }
]

experiment = FastAdamExperiment.Config().make()
```

### Combine them at a named boundary

If a topology contains a specialized generic, put the named child in the
dictionary:

```python
@configurable
class BoxPipeline:
  def __init__(self, box: object | None = None):
    self.box = box


IntPipeline = BoxPipeline[{"box": IntBox}]

pipeline = IntPipeline.Config(box={"value": 7}).make()
assert isinstance(pipeline.box, IntBox)
```

Do not put `Box[int]` directly in the topology dictionary. `Box[int]` is a
generic alias, not a class with its own materialized Config. The named child is
the point where nonfig resolves `T` and creates concrete validation.

## Inheritance and polymorphism stay Pythonic

Subclasses of configurable classes are configured automatically. A standard
class that accepts `**kwargs` collects fields from its parent constructor:

```python
@configurable
class Service:
  def __init__(self, timeout: float = 5.0):
    self.timeout = timeout


class RetryingService(Service):
  def __init__(self, retries: int = 3, **kwargs):
    super().__init__(**kwargs)
    self.retries = retries


service = RetryingService.Config(timeout=1.0, retries=5).make()
```

Containers annotated with a configurable base class also accept subclass
Configs:

```python
@configurable
class Application:
  def __init__(self, service: Service = DEFAULT):
    self.service = service


app = Application.Config(service=RetryingService.Config(timeout=2.0, retries=4)).make()

assert isinstance(app.service, RetryingService)
```

Use `Leaf[T]` when a value must already be constructed and should not receive
any Config behavior:

```python
from nonfig import Leaf


class DatabaseConnection:
  pass


@configurable
class UsesConnection:
  def __init__(self, connection: Leaf[DatabaseConnection]):
    self.connection = connection
```

`Leaf` and `DEFAULT` express opposite intentions and cannot be combined.

## Adapt code you do not own

`wrap_external` builds a Config for an undecorated class or callable. This is
useful for libraries whose source you cannot change.

```python
from nonfig import wrap_external


class VendorClient:
  def __init__(self, endpoint: str, timeout: float = 5.0):
    self.endpoint = endpoint
    self.timeout = timeout


VendorClientConfig = wrap_external(VendorClient)

client = VendorClientConfig(
  endpoint="https://example.test",
  timeout=1.0,
).make()

assert isinstance(client, VendorClient)
```

Pass `overrides={...}` to refine external annotations with `Hyper`, constraints,
or nested configurable types.

## Turn a Python file into a configuration CLI

`script.run(...)` exposes a configurable entry point without asking you to write
argument-parser plumbing.

```python
# train.py
from nonfig import Ge, Hyper, configurable, script


@configurable
def main(
  *,
  epochs: Hyper[int, Ge[1]] = 10,
  lr: Hyper[float, Ge[0]] = 0.01,
) -> None:
  print(f"epochs={epochs} lr={lr}")


if __name__ == "__main__":
  script.run(main)
```

Inspect, edit, and run it from the shell:

```bash
python train.py epochs=100 lr=0.001   # the script handles its own command line
python train.py --help                # usage plus every config field and default

nonfig help-config train.py
nonfig dump train.py > config.json
nonfig run train.py --config config.json epochs=100
```

Dot notation reaches nested fields (`optimizer.lr=0.001`). Invalid values and
misspelled keys are reported without a traceback (`error: Unknown config field
'epoch'; did you mean 'epochs'?`) and exit with status 2. Search metadata is
available to tooling without importing a second schema language.

## Keep IDEs and type checkers in the loop

Dynamic Config classes are convenient at runtime. Generated `.pyi` files make
them visible to Basedpyright, Pyright, and IDEs:

```bash
nonfig-stubgen src/
basedpyright
```

The stubs include Config constructors, nested types, keyword-only fields,
function proxies, `make()` return types, and generic inheritance bindings.
Regenerate them whenever public signatures change.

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

For a generic class, stubs reserve `Class[T]` for normal Python type
specialization. Dictionary topology remains available and statically described
for non-generic classes.

## Load, flatten, and move configuration

Load JSON, TOML, or YAML into the same generated model:

<!-- readme-test: skip (reads files) -->
```python
from nonfig import load_config, load_json, load_toml, load_yaml


any_config = Trainer.Config(**load_config("trainer.yaml"))
json_config = Trainer.Config(**load_json("trainer.json"))
toml_config = Trainer.Config(**load_toml("trainer.toml"))
yaml_config = Trainer.Config(**load_yaml("trainer.yaml"))
```

Flatten nested data for sweep tools, environment variables, or key-value stores,
then reconstruct it losslessly:

```python
from nonfig import flatten_config, unflatten_config


nested = {"optimizer": {"lr": 0.001}, "epochs": 100}
flat = flatten_config(nested)

assert flat == {"optimizer__lr": 0.001, "epochs": 100}
assert unflatten_config(flat) == nested
```

## More useful features

- `__config_validate__` performs cross-field validation.
- `Pattern`, length constraints, numeric bounds, and literal choices use
  Pydantic validation.
- JAX, Flax, jaxtyping, enums, mappings, sequences, and fixed tuples are
  supported.
- Bound functions expose an immutable `Mapping[str, Any]` (runtime `MappingProxyType`) via `.keywords`.
- Frozen Configs prevent field reassignment but nested Python containers retain ordinary mutability; configs are hashable iff all field values are hashable.
- Circular dependencies in nested configs raise a clear `RecursionError`.
- `dump_payload`, `search_space_payload`, and `nonfig dump --compact` support `compact=True`. Default exact encoding round-trips supported built-in tagged constraints/search hints and preserves default/choices (raising `TypeError` on unsupported custom/opaque metadata directing compact), while lossy compact encoding omits unsupported opaque defaults plus pattern/length/opaque metadata and preserves representable choices and numeric bounds/inclusivity/step/log.
- Configs forbid unknown fields, catching misspelled overrides early.
- Configs pickle, including presets and nested Configs, so they can be sent to
  worker processes as-is.
- `Config.make()` produces a fresh target instance on every invocation while generated schemas and class-level candidate-field metadata are cached internally.

Cross-field validation stays next to the class whose invariants it protects:

```python
@configurable
class Range:
  def __init__(self, low: float = 0.0, high: float = 1.0):
    self.low = low
    self.high = high

  @staticmethod
  def __config_validate__(config: "Range.Config") -> "Range.Config":
    if config.low >= config.high:
      raise ValueError("low must be less than high")
    return config
```

## Which tool should I use?

| Goal                                        | Use                                            |
| ------------------------------------------- | ---------------------------------------------- |
| Validate and serialize a class              | `@configurable` and `.Config`                  |
| Construct a nested default                  | `field: Component = DEFAULT`                   |
| Override nested defaults in type hints      | `Component["key": val]` or `fn.Type["key": val]` |
| Mark a searchable value                     | `Hyper[T, ...]`                                |
| Cross-field search constraints              | `SearchConstraint(left, op, right)`            |
| Hydrate config from trial updates           | `hydrate_config(config, updates)`              |
| Instantiate fresh tree (default)            | `config.make()`                                |
| Share object identities in an acyclic graph  | `make_graph(config)`                           |
| Fix a reusable generic type                 | `class Child(Base[Type]): pass`                |
| Declare a concrete component graph          | `Root[{"field": Component}]`                   |
| Combine generic and topology specialization | Put the named child in the dictionary          |
| Configure an external API                   | `wrap_external(...)`                           |
| Keep an object outside Config machinery     | `Leaf[T]`                                      |
| Configure a function dependency             | `function.Type`                                |
| Expose a script as a CLI                    | `script.run(...)`                              |

## Performance

Configuration belongs outside the hot loop. Build once and reuse the result.

| Operation              | Typical latency | Meaning                          |
| ---------------------- | --------------: | -------------------------------- |
| Raw constructor        |        ~0.15 µs | No validation                    |
| Reused `Config.make()` |        ~0.29 µs | Validated Config already exists  |
| `Config(...).make()`   |        ~1.85 µs | Full validation and construction |

The exact numbers vary by machine and object graph. The important property is
that repeated `make()` calls instantiate fresh target objects without rebuilding
schemas or recomputing class-level candidate-field metadata.

## Why nonfig?

|                     | nonfig           | YAML-first frameworks       | Hand-written config models |
| ------------------- | ---------------- | --------------------------- | -------------------------- |
| Source of truth     | Python signature | Separate files and schemas  | Duplicated Python classes  |
| Validation          | Pydantic         | Framework-dependent         | Whatever you implement     |
| Nested objects      | Automatic        | Manual targets or factories | Manual conversion          |
| Search metadata     | Beside the type  | Separate sweep schema       | Custom                     |
| Static tooling      | Generated stubs  | Usually partial             | Good, with duplication     |
| Direct construction | Always available | Framework-dependent         | Usually available          |

`nonfig` is intentionally code-first. If configuration is the public language of
your entire application and must be authored without Python context, a
YAML-first framework may be a better fit. If your configuration describes Python
objects and experiments, keeping the schema with those objects is hard to beat.

## Development

```bash
uv sync --all-extras
uv run pytest
uv run basedpyright
uv run ruff check .
```

The full guide and API reference live in [`docs/`](docs/index.md).

## License

MIT
