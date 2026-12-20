import ConfigSpace as CS
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("openml")
pytest.importorskip("sklearn")

from hpobench.abstract_benchmark import AbstractBenchmark  # noqa: E402
from hpobench.dependencies.ml.ml_benchmark_template import MLBenchmark  # noqa: E402


class RecordingModel:
    """Remembers the rows on which it was fitted."""

    def fit(self, X, y):
        self.rows = set(X[:, 0])


class SmallBenchmark(MLBenchmark):
    """An MLBenchmark on numbered rows: 0-99 for training, 100-149 for validation, 150-199 for testing."""

    def __init__(self):
        AbstractBenchmark.__init__(self, rng=1)
        self.train_X, self.valid_X, self.test_X = np.split(np.arange(200.0).reshape(-1, 1), [100, 150])
        self.train_y, self.valid_y, self.test_y = (pd.Series(np.zeros(len(X)))
                                                   for X in (self.train_X, self.valid_X, self.test_X))
        self.train_idx = np.arange(100)
        self.n_classes = 2
        self.lower_bound_train_size = None
        self.scorers = {"acc": lambda model, X, y: 0.5}
        self.model = RecordingModel()

    def init_model(self, config, fidelity=None, rng=None):
        return self.model

    @staticmethod
    def get_configuration_space(seed=None):
        space = CS.ConfigurationSpace(seed=seed)
        space.add_hyperparameter(CS.UniformFloatHyperparameter("x", 0.0, 1.0))
        return space

    @staticmethod
    def get_fidelity_space(seed=None):
        space = CS.ConfigurationSpace(seed=seed)
        space.add_hyperparameter(CS.UniformFloatHyperparameter("subsample", 0.1, 1.0, default_value=1.0))
        return space


def test_objective_function_does_not_train_on_validation_rows():
    benchmark = SmallBenchmark()
    benchmark.objective_function({"x": 0.5}, {"subsample": 1.0})
    assert benchmark.model.rows <= set(benchmark.train_X[:, 0])


def test_objective_function_test_trains_on_training_and_validation_rows():
    benchmark = SmallBenchmark()
    benchmark.objective_function_test({"x": 0.5}, {"subsample": 1.0})
    assert benchmark.model.rows & set(benchmark.valid_X[:, 0])
    assert not benchmark.model.rows & set(benchmark.test_X[:, 0])
