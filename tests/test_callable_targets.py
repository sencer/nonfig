"""@configurable on functools.partial objects and callable instances."""

# Postponed annotations: hints must be read from the partial's function and
# the instance's __call__, not from the partial or instance themselves.
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import pickle  # noqa: S403 - only pickles objects created here
from typing import Any

import pytest

from nonfig import DEFAULT, Hyper, configurable, wrap_external


@configurable
@dataclass
class Opt:
  lr: Hyper[float] = 0.1


def train(
  data: str, lr: Hyper[float] = 0.1, epochs: Hyper[int] = 10, opt: Opt = DEFAULT
) -> tuple[Any, ...]:
  """Train a model."""
  return data, lr, epochs, opt


class Scorer:
  """Score predictions."""

  def __init__(self, metric: str) -> None:
    self.metric = metric

  def __call__(
    self, preds: list[float], threshold: Hyper[float] = 0.5, opt: Opt = DEFAULT
  ) -> tuple[Any, ...]:
    return self.metric, sum(p > threshold for p in preds) / len(preds), opt


train_imagenet = configurable(partial(train, data="imagenet"))
train_cifar_fast = configurable(partial(train, "cifar", lr=0.01))
f1 = configurable(Scorer("f1"))


def test_partial_config_has_the_unbound_hyperparameters() -> None:
  assert set(train_imagenet.Config.model_fields) == {"lr", "epochs", "opt"}
  assert train_imagenet.Config(epochs=3).make()() == ("imagenet", 0.1, 3, Opt())


def test_partial_keyword_arguments_become_config_defaults() -> None:
  config = train_cifar_fast.Config()

  assert config.lr == 0.01
  assert config.make()()[:3] == ("cifar", 0.01, 10)


def test_partial_direct_call_resolves_default() -> None:
  assert train_imagenet(epochs=2) == ("imagenet", 0.1, 2, Opt())


def test_partial_is_named_after_its_function() -> None:
  assert train_imagenet.__name__ == "train"
  assert train_imagenet.Config.__qualname__ == "train.Config"
  assert train_imagenet.Config.__doc__ is not None
  assert train_imagenet.Config.__doc__.startswith("Configuration for train.")
  assert "Train a model." in train_imagenet.Config.__doc__


def test_partial_presets() -> None:
  preset = train_imagenet.Type["epochs":99]

  assert preset.Config().make()() == ("imagenet", 0.1, 99, Opt())
  assert preset(lr=0.2) == ("imagenet", 0.2, 99, Opt())


def test_callable_instance_stays_the_same_object() -> None:
  assert isinstance(f1, Scorer)
  assert f1.metric == "f1"


def test_callable_instance_config_builds_and_binds_it() -> None:
  config = f1.Config(threshold=0.2)

  assert set(type(config).model_fields) == {"threshold", "opt"}
  assert type(config).__qualname__ == "Scorer.Config"
  assert config.make()([0.1, 0.9]) == ("f1", 0.5, Opt())


def test_callable_instance_presets() -> None:
  preset = f1.Type["threshold":0.05]

  assert preset.Config().make()([0.1, 0.9]) == ("f1", 1.0, Opt())


def test_partial_of_a_callable_instance() -> None:
  strict = configurable(partial(Scorer("acc"), threshold=0.95))

  assert strict.Config().threshold == 0.95
  assert strict.Config().make()([0.9, 0.99]) == ("acc", 0.5, Opt())


@pytest.mark.parametrize(
  ("config", "described"),
  [
    (train_imagenet.Config(), "a functools.partial of 'train'"),
    (train_imagenet.Type["epochs":1].Config(), "a functools.partial of 'train'"),
    (f1.Config(), "a Scorer instance"),
    (f1.Type["threshold":0.1].Config(), "a Scorer instance"),
  ],
)
def test_configs_of_unimportable_callables_refuse_pickling_clearly(
  config: Any, described: str
) -> None:
  with pytest.raises(TypeError, match=f"configures {described}, which pickle"):
    pickle.dumps(config)


def test_wrap_external_accepts_partials_and_callable_instances() -> None:
  wrapped_partial = wrap_external(partial(train, data="x"))
  wrapped_instance = wrap_external(Scorer("acc"), runtime_args=["preds"])

  assert wrapped_partial(epochs=1).make()() == ("x", 0.1, 1, Opt())
  assert wrapped_instance().make()([1.0]) == ("acc", 1.0, Opt())
