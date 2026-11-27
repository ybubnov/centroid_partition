# SPDX-License-Identifier: BSD-3-Clause
# SPDX-FileCopyrightText: 2026 Yakau Bubnou
# SPDX-FileType: SOURCE

import random

import numpy as np
import pytest

from centroid_partition import EMeans

PARAMETER_NAMES = [
    "alpha0",
    "batch_size",
    "n_clusters",
    "n_epochs",
    "random_state",
    "revival_delta",
    "revival_period",
    "revival_threshold",
]


class Subclass(EMeans):
    """An estimator with a parameter of its own, which names all of its parameters."""

    def __init__(self, n_clusters, *, extra=(1, 2), n_epochs=100, random_state=None):
        super().__init__(n_clusters, n_epochs=n_epochs, random_state=random_state)
        self.extra = extra


def test_get_params():
    model = EMeans(3, random_state=5, alpha0=0.3)

    params = model.get_params()
    assert list(params) == PARAMETER_NAMES
    assert params["n_clusters"] == 3
    assert params["random_state"] == 5
    assert params["alpha0"] == 0.3
    assert params["n_epochs"] == 100
    assert params["revival_delta"] == 2**-7
    assert model.get_params(deep=False) == params


def test_get_params_returns_a_copy():
    model = EMeans(3)
    model.get_params()["n_clusters"] = 99
    assert model.n_clusters == 3


def test_set_params():
    model = EMeans(3)

    assert model.set_params(n_epochs=7, random_state=2) is model
    assert model.n_epochs == 7
    assert model.random_state == 2
    assert model.set_params() is model


def test_set_params_rejects_an_unknown_parameter():
    model = EMeans(3, n_epochs=7)
    message = (
        "Invalid parameter 'bogus' for estimator EMeans(n_clusters=3, n_epochs=7). "
        f"Valid parameters are: {PARAMETER_NAMES!r}."
    )
    with pytest.raises(ValueError) as error:
        model.set_params(bogus=1)
    assert str(error.value) == message


def test_set_params_is_used_by_the_next_fit():
    X = np.random.default_rng(0).standard_normal((300, 4))

    model = EMeans(2, random_state=1, n_epochs=3).fit(X)
    model.set_params(n_clusters=5)
    assert model.fit(X).cluster_centers_.shape == (5, 4)


def test_unknown_arguments_are_rejected_by_the_constructor():
    with pytest.raises(TypeError):
        EMeans(3, bogus=1)
    with pytest.raises(TypeError):
        EMeans(3, 100)


def test_repr_shows_the_required_parameter_only():
    assert repr(EMeans(3)) == "EMeans(n_clusters=3)"


def test_repr_hides_the_defaults():
    assert repr(EMeans(3, n_epochs=100, revival_delta=2**-7)) == "EMeans(n_clusters=3)"


def test_repr_sorts_the_parameters():
    model = EMeans(3, random_state=1, alpha0=0.3)
    assert repr(model) == "EMeans(alpha0=0.3, n_clusters=3, random_state=1)"


def test_str_is_repr():
    model = EMeans(3, random_state=1)
    assert str(model) == repr(model)


def test_repr_wraps_long_lines():
    model = EMeans(
        3,
        n_epochs=7,
        random_state=5,
        revival_threshold=0.2,
        revival_delta=0.01,
        revival_period=3,
        alpha0=0.3,
        batch_size=64,
    )
    assert repr(model) == (
        "EMeans(alpha0=0.3, batch_size=64, n_clusters=3, n_epochs=7, random_state=5,\n"
        "       revival_delta=0.01, revival_period=3, revival_threshold=0.2)"
    )


def test_subclass_parameters():
    model = Subclass(2, extra=[1])

    assert sorted(model.get_params()) == ["extra", "n_clusters", "n_epochs", "random_state"]
    assert repr(model) == "Subclass(extra=[1], n_clusters=2)"


def reference_class():
    """A scikit-learn estimator with the constructor of EMeans, as the reference of its behavior."""
    base = pytest.importorskip("sklearn.base")

    class EMeans(base.BaseEstimator):
        def __init__(
            self,
            n_clusters,
            *,
            n_epochs=100,
            random_state=None,
            revival_threshold=0.1,
            revival_delta=2**-7,
            revival_period=5,
            alpha0=None,
            batch_size=None,
        ):
            self.n_clusters = n_clusters
            self.n_epochs = n_epochs
            self.random_state = random_state
            self.revival_threshold = revival_threshold
            self.revival_delta = revival_delta
            self.revival_period = revival_period
            self.alpha0 = alpha0
            self.batch_size = batch_size

    return EMeans


def test_params_and_repr_match_scikit_learn():
    reference = reference_class()
    space = {
        "n_epochs": [1, 7, 100, 12345],
        "random_state": [None, 0, 5, 123456789],
        "revival_threshold": [0.1, 0.25, 1e-05, 0.123456789],
        "revival_delta": [2**-7, 0.01, 1e-07],
        "revival_period": [0, 3, 5, 10],
        "alpha0": [None, 0.3, 0.5],
        "batch_size": [None, 64, 4096],
    }

    rng = random.Random(1)
    for _ in range(300):
        params = {k: rng.choice(v) for k, v in space.items() if rng.random() < 0.6}
        n_clusters = rng.choice([1, 3, 12, 1000])

        model = EMeans(n_clusters, **params)
        expected = reference(n_clusters, **params)
        assert model.get_params() == expected.get_params()
        assert repr(model) == repr(expected)


def test_clone():
    clone = pytest.importorskip("sklearn.base").clone
    model = EMeans(
        3,
        n_epochs=7,
        random_state=5,
        revival_threshold=0.2,
        revival_delta=0.01,
        revival_period=3,
        alpha0=0.3,
        batch_size=64,
    )

    copy = clone(model)
    assert isinstance(copy, EMeans) and copy is not model
    assert copy.get_params() == model.get_params()
    assert clone(EMeans(2)).get_params() == EMeans(2).get_params()


def test_clone_is_not_fitted():
    base = pytest.importorskip("sklearn.base")
    exceptions = pytest.importorskip("sklearn.exceptions")
    validation = pytest.importorskip("sklearn.utils.validation")

    X = np.random.default_rng(0).standard_normal((500, 4))
    model = EMeans(3, random_state=1, n_epochs=3).fit(X)
    copy = base.clone(model)

    assert not hasattr(copy, "cluster_centers_") and not hasattr(copy, "labels_")
    assert validation.check_is_fitted(model) is None
    with pytest.raises(exceptions.NotFittedError):
        validation.check_is_fitted(copy)
    assert np.array_equal(copy.fit(X).cluster_centers_, model.cluster_centers_)


def test_clone_keeps_the_parameters_of_a_subclass():
    clone = pytest.importorskip("sklearn.base").clone
    model = Subclass(2, extra=[1, [2]], random_state=1)

    copy = clone(model)
    assert type(copy) is Subclass
    assert copy.extra == [1, [2]] and copy.random_state == 1
    # The parameters are copied deeply, so changing the copy does not change the original.
    assert copy.extra is not model.extra and copy.extra[1] is not model.extra[1]


def test_tags():
    pytest.importorskip("sklearn.utils")

    tags = EMeans(2).__sklearn_tags__()
    assert tags.estimator_type == "clusterer"
    assert tags.input_tags.two_d_array
