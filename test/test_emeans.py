# SPDX-License-Identifier: BSD-3-Clause
# SPDX-FileCopyrightText: 2026 Yakau Bubnou
# SPDX-FileType: SOURCE

import threading
import time
import tracemalloc

import numpy as np
import pytest

from centroid_partition import EMeans, _cc


def blobs(n, k, dim, dtype, seed=0, spread=0.05):
    """Samples from k well-separated Gaussian blobs, and the centers of the blobs."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-5, 5, size=(k, dim))
    labels = rng.integers(0, k, size=n)
    X = centers[labels] + rng.normal(0, spread, size=(n, dim))
    return X.astype(dtype), centers


def inertia(X, centers):
    """The sum of the squared distances from the samples to their nearest centers."""
    X = X.astype(np.float64)
    centers = centers.astype(np.float64)
    return ((X[:, None, :] - centers[None]) ** 2).sum(-1).min(1).sum()


@pytest.fixture(params=[(np.float32, np.int32), (np.float64, np.int64)], ids=["float32", "float64"])
def dtypes(request):
    """The type of the samples, and the type of the labels, which is signed and as wide."""
    return request.param


@pytest.fixture
def X():
    return blobs(5000, 4, 5, np.float64)[0]


@pytest.fixture
def noise():
    """The samples without clusters, so that the partition depends on the training settings."""
    return np.random.default_rng(0).standard_normal((5000, 5))


@pytest.fixture
def fitted(X):
    return EMeans(4, random_state=7, n_epochs=5).fit(X)


def test_fit_result_types(dtypes):
    dtype, label_dtype = dtypes
    X, _ = blobs(20_000, 6, 8, dtype)
    model = EMeans(6, random_state=3, n_epochs=20).fit(X)

    assert model.cluster_centers_.dtype == dtype
    assert model.cluster_centers_.shape == (6, 8)
    assert model.labels_.dtype == label_dtype
    assert model.labels_.shape == (20_000,)
    assert 0 <= model.labels_.min() and model.labels_.max() < 6
    assert model.n_features_in_ == 8


def test_labels_are_the_nearest_centroids(dtypes):
    dtype, _ = dtypes
    X, _ = blobs(20_000, 6, 8, dtype)
    model = EMeans(6, random_state=3, n_epochs=20).fit(X)

    distances = ((X[:, None, :].astype(np.float64) - model.cluster_centers_[None]) ** 2).sum(-1)
    # The distances are computed in a wider type, so only the ties can differ.
    assert (distances.argmin(1) == model.labels_).mean() >= 0.9999


def test_predict_matches_labels(dtypes):
    dtype, _ = dtypes
    X, _ = blobs(20_000, 6, 8, dtype)
    model = EMeans(6, random_state=3, n_epochs=20).fit(X)

    assert (model.predict(X) == model.labels_).all()
    assert (model.fit_predict(X) == model.labels_).all()


def test_training_does_not_worsen_the_inertia(dtypes):
    dtype, _ = dtypes
    X, _ = blobs(20_000, 6, 8, dtype)
    initial = EMeans(6, random_state=3, n_epochs=0).fit(X).cluster_centers_
    trained = EMeans(6, random_state=3, n_epochs=20).fit(X).cluster_centers_

    assert inertia(X, trained) <= inertia(X, initial)


def test_seeds_find_the_blobs(dtypes):
    # The centroids are initialized with random points, so a seed can put two of them into one blob,
    # and then no training moves one of them to another blob. It is the case for k-means as well,
    # so a third of the seeds is required to find the blobs.
    dtype, _ = dtypes
    X, centers = blobs(3000, 3, 2, dtype)
    optimum = inertia(X, centers)

    found = 0
    for seed in range(12):
        trained = EMeans(3, random_state=seed, n_epochs=20).fit(X).cluster_centers_
        found += inertia(X, trained) < 1.5 * optimum
    assert found >= 4


def test_random_state(X):
    a = EMeans(4, random_state=7, n_epochs=5).fit(X)
    b = EMeans(4, random_state=7, n_epochs=5).fit(X)
    assert np.array_equal(a.cluster_centers_, b.cluster_centers_)


def test_random_state_sets_the_initial_centroids(X):
    # The trained centroids of well-separated blobs do not tell the seeds apart: the final centroids
    # are the means of the assigned points, so the initializations, which reach the same partition,
    # give the same centroids. The initial centroids are the random samples, which always differ.
    a = EMeans(4, random_state=7, n_epochs=0).fit(X)
    b = EMeans(4, random_state=8, n_epochs=0).fit(X)
    assert not np.allclose(a.cluster_centers_, b.cluster_centers_)


def test_random_state_is_optional(X):
    assert EMeans(4, n_epochs=2).fit(X).cluster_centers_.shape == (4, 5)


def test_integer_samples_are_converted_to_float64():
    X = np.random.default_rng(1).integers(0, 50, size=(300, 4))
    model = EMeans(3, random_state=1, n_epochs=3).fit(X)
    assert model.cluster_centers_.dtype == np.float64


def test_float16_samples_are_converted_to_float64(X):
    model = EMeans(4, random_state=7, n_epochs=2).fit(X.astype(np.float16))
    assert model.cluster_centers_.dtype == np.float64


def test_list_of_lists(X):
    model = EMeans(2, random_state=1, n_epochs=3).fit(X[:50].tolist())
    assert model.cluster_centers_.shape == (2, 5)


def fortran_order(X):
    return np.asfortranarray(X)


def strided(X):
    return np.repeat(X, 2, axis=1)[:, ::2]


def read_only(X):
    X = X.copy()
    X.setflags(write=False)
    return X


@pytest.mark.parametrize("layout", [fortran_order, strided, read_only])
def test_layout_does_not_change_the_result(X, fitted, layout):
    samples = layout(X)
    assert samples.shape == X.shape and np.array_equal(samples, X)

    model = EMeans(4, random_state=7, n_epochs=5).fit(samples)
    assert np.array_equal(model.cluster_centers_, fitted.cluster_centers_)


def test_extension_does_not_convert_the_arrays(X):
    # The conversions are explicit in the Python layer, so nothing is copied silently below it.
    args = (3, 1, 1, 0.1, 0.01, 5)
    with pytest.raises(TypeError):
        _cc.fit(X.astype(np.int64), *args)
    with pytest.raises(TypeError):
        _cc.fit(np.asfortranarray(X), *args)


def test_extension_does_not_mix_the_types(X):
    centers = EMeans(4, random_state=7, n_epochs=2).fit(X.astype(np.float32)).cluster_centers_
    with pytest.raises(TypeError):
        _cc.predict(X, centers)


def test_predict_casts_the_samples_to_the_type_of_the_centers(X):
    model = EMeans(4, random_state=7, n_epochs=2).fit(X.astype(np.float32))
    assert model.predict(X).dtype == np.int32


def test_fit_does_not_copy_the_samples():
    X = np.random.default_rng(0).standard_normal((400_000, 16)).astype(np.float32)

    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        _cc.fit(X, 8, 1, 1, 0.1, 0.01, 5)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # The peak is checked, since a copy of the samples, which is freed before the call returns,
    # does not change the memory in use after the call. The samples take 25 MB, and the results of
    # the call take a few kilobytes.
    assert peak - baseline < 200_000


def test_batch_size_and_alpha0_change_the_training(noise):
    # The settings are tried on the samples without clusters. The well-separated blobs reach the
    # same partition with any settings, and the means of its points do not depend on them.
    default = EMeans(4, random_state=7, n_epochs=5).fit(noise)
    batch = EMeans(4, random_state=7, n_epochs=5, batch_size=64).fit(noise)
    alpha = EMeans(4, random_state=7, n_epochs=5, alpha0=0.5).fit(noise)

    assert not np.allclose(batch.cluster_centers_, default.cluster_centers_)
    assert not np.allclose(alpha.cluster_centers_, default.cluster_centers_)


def test_batch_size_is_cut_to_the_number_of_samples(X):
    model = EMeans(4, random_state=7, n_epochs=2, batch_size=10**9).fit(X)
    assert model.cluster_centers_.shape == (4, 5)


def test_revival_can_be_disabled(X):
    model = EMeans(4, random_state=7, n_epochs=3, revival_period=0).fit(X)
    assert model.cluster_centers_.shape == (4, 5)


def test_no_epochs_keep_the_initial_points(X):
    model = EMeans(4, random_state=7, n_epochs=0).fit(X)
    # Every initial centroid is one of the samples, up to the rounding of the division of the sums
    # of the moving average by its counts.
    for center in model.cluster_centers_:
        assert np.isclose(X, center, rtol=1e-6).all(axis=1).any()


@pytest.mark.parametrize(
    "params, shape, error, message",
    [
        ({"n_clusters": 0}, (10, 2), ValueError, "n_clusters"),
        ({"n_clusters": 10}, (5, 2), ValueError, "not be less than n_clusters"),
        ({"n_clusters": 2, "batch_size": 0}, (10, 2), ValueError, "batch_size"),
        ({"n_clusters": 2, "alpha0": 2.0}, (10, 2), ValueError, "alpha0"),
        ({"n_clusters": 2, "revival_delta": 1.0}, (10, 2), ValueError, "revival_delta"),
        ({"n_clusters": 2, "revival_threshold": -1}, (10, 2), ValueError, "revival_threshold"),
        ({"n_clusters": 2}, (10,), ValueError, "2D array"),
        ({"n_clusters": 2}, (10, 0), ValueError, "at least one feature"),
        ({"n_clusters": 2, "random_state": -1}, (10, 2), (TypeError, OverflowError), None),
    ],
)
def test_fit_rejects_invalid_arguments(params, shape, error, message):
    with pytest.raises(error, match=message):
        EMeans(**params).fit(np.zeros(shape))


def test_predict_requires_a_fitted_model(X):
    with pytest.raises(RuntimeError, match="not fitted"):
        EMeans(2).predict(X)


def test_predict_checks_the_number_of_features(fitted, X):
    with pytest.raises(ValueError, match="features"):
        fitted.predict(X[:, :3])


def test_is_fitted(fitted):
    assert not EMeans(2).__sklearn_is_fitted__()
    assert fitted.__sklearn_is_fitted__()


def test_predict_without_samples(fitted):
    assert fitted.predict(np.zeros((0, 5))).shape == (0,)


def test_fit_releases_the_gil():
    X = np.random.default_rng(0).standard_normal((300_000, 32)).astype(np.float32)
    ticks = 0
    stop = threading.Event()

    def ticker():
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            time.sleep(0.001)

    thread = threading.Thread(target=ticker)
    thread.start()
    try:
        EMeans(16, random_state=1, n_epochs=3).fit(X)
    finally:
        stop.set()
        thread.join()

    # A thread, which is blocked by the GIL for the whole call, makes almost no ticks.
    assert ticks > 5
