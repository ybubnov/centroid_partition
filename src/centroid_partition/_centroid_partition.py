# SPDX-License-Identifier: BSD-3-Clause
# SPDX-FileCopyrightText: 2026 Yakau Bubnou
# SPDX-FileType: SOURCE

import copy
import inspect
import secrets
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from . import _cc

if TYPE_CHECKING:
    from sklearn.utils import Tags

__all__ = ["EMeans"]


def _as_array(X: ArrayLike, dtype: DTypeLike | None = None) -> NDArray[np.floating]:
    """Convert the samples to a C-contiguous two-dimensional array of floating-point numbers.

    The array is returned as is, when it already has the right layout and type, and it is copied
    otherwise. The arrays of the types other than float32 and float64 are converted to float64.
    """
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"Expected a 2D array of shape (n_samples, n_features), got {X.ndim}D")

    if dtype is None:
        dtype = X.dtype if X.dtype in (np.float32, np.float64) else np.float64
    return np.ascontiguousarray(X, dtype=dtype)


class EMeans:
    """E-Means clustering.

    Parameters
    ----------

    n_clusters : int
        The number of clusters to form as well as the number of centroids to generate.

    n_epochs : int, default=100
        The number of passes over the samples. The schedule of the step size is defined by it,
        so that the training is not stopped earlier.

    random_state : int, default=None
        Determines random number generation for centroid initialization.
        Use an int to make the randomness deterministic.

    revival_threshold : float, default=0.1
        A cluster is dead, when its count is below this fraction of the mean count of the clusters.
        The dead clusters are revived by splitting the live ones, zero disables the revival.

    revival_delta : float, default=2**-7
        The relative perturbation of the centroid of a donor, when a dead cluster is revived.

    revival_period : int, default=5
        The number of the batches between the revivals of the dead clusters, zero disables it.

    alpha0 : float, default=None
        The peak step size of the cosine schedule, in the range (0, 1). It is chosen by the scaling
        laws of the paper, if it is not set.

    batch_size : int, default=None
        The number of the samples in a batch. It is chosen by the scaling laws of the paper, if it
        is not set, and it is cut to the number of the samples.

    Attributes
    ----------

    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Coordinates of cluster centers.

    labels_ : ndarray of shape (n_samples,)
        Labels of each point.

    n_features_in_ : int
        Number of features seen during fit.
    """

    cluster_centers_: NDArray[np.floating]
    labels_: NDArray[np.signedinteger]
    n_features_in_: int

    def __init__(
        self,
        n_clusters: int,
        *,
        n_epochs: int = 100,
        random_state: int | None = None,
        revival_threshold: float = 0.1,
        revival_delta: float = 2**-7,
        revival_period: int = 5,
        alpha0: float | None = None,
        batch_size: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.n_epochs = n_epochs
        self.random_state = random_state
        self.revival_threshold = revival_threshold
        self.revival_delta = revival_delta
        self.revival_period = revival_period
        self.alpha0 = alpha0
        self.batch_size = batch_size

    @classmethod
    def _get_param_names(cls) -> list[str]:
        """The sorted names of the parameters, which are the arguments of the constructor."""
        # The variadic arguments are not parameters, so every parameter must be named explicitly.
        parameters = inspect.signature(cls.__init__).parameters.values()
        return sorted(
            p.name
            for p in parameters
            if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        )

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Get parameters for this estimator.

        Parameters
        ----------
        deep : bool, default=True
            It is accepted for compatibility with the other estimators, and it has no effect,
            since the parameters of the estimator are not estimators themselves.

        Returns
        -------
        params : dict
            Parameter names mapped to their values.
        """
        return {name: getattr(self, name) for name in self._get_param_names()}

    def set_params(self, **params: Any) -> Self:
        """Set the parameters of this estimator.

        Parameters
        ----------
        **params : dict
            Estimator parameters.

        Returns
        -------
        self : Self
            Estimator instance.
        """
        valid_params = set(self._get_param_names())
        for name, value in params.items():
            if name not in valid_params:
                raise ValueError(
                    f"Invalid parameter {name!r} for estimator {self}. "
                    f"Valid parameters are: {sorted(valid_params)!r}."
                )
            setattr(self, name, value)
        return self

    def __repr__(self) -> str:
        """The name of the class with the parameters, which differ from their defaults.

        The parameters are sorted by their names and wrapped to 80 columns, for example:

            EMeans(alpha0=0.3, batch_size=64, n_clusters=3, n_epochs=7, random_state=5,
                   revival_delta=0.01, revival_period=3, revival_threshold=0.2)
        """
        defaults = inspect.signature(type(self).__init__).parameters
        items = [
            f"{param}={value!r}"
            for param, value in self.get_params(deep=False).items()
            if repr(value) != repr(defaults[param].default)
        ]

        name = type(self).__name__
        indent = " " * (len(name) + 1)

        # The items are packed into the lines of at most 80 columns, and the continuation
        # lines are aligned with the first parameter. The last item is followed by the
        # closing parenthesis, and the others by a comma.
        lines = []
        line = f"{name}("
        for i, item in enumerate(items):
            item += ")" if i == len(items) - 1 else ","
            if i == 0:
                line += item
            elif len(line) + 1 + len(item) > 80:
                lines.append(line)
                line = indent + item
            else:
                line += " " + item

        if not items:
            line += ")"
        lines.append(line)
        return "\n".join(lines)

    def __sklearn_clone__(self) -> Self:
        """Construct a new unfitted estimator with the same parameters.

        It is used by `sklearn.base.clone`. The parameters are the arguments of the constructor,
        each of which is stored in the attribute of the same name, and the fitted attributes
        (`cluster_centers_`, `labels_`, ...) are not copied.
        """
        params = {name: copy.deepcopy(value) for name, value in self.get_params().items()}
        return type(self)(**params)

    def __sklearn_tags__(self) -> "Tags":
        from sklearn.utils import InputTags, Tags, TargetTags

        return Tags(
            estimator_type="clusterer",
            non_deterministic=False,
            requires_fit=True,
            target_tags=TargetTags(required=False),
            input_tags=InputTags(two_d_array=True),
        )

    def fit(self, X: ArrayLike, y: None = None) -> Self:
        """Compute e-means clustering.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training instances to cluster. It must be noted that the data will be converted to
            C ordering, which will cause a memory copy if the given data is not C-contiguous.
            The float32 and float64 arrays are used as they are, and the data of any other type
            is converted to float64. The sparse matrices are not supported.

        y : Ignored
            Not used, present here for API consistency by convention.

        Returns
        -------
        self : Self
            Fitted estimator.
        """
        X = _as_array(X)

        seed = self.random_state
        if seed is None:
            seed = secrets.randbits(32)

        self.cluster_centers_, self.labels_ = _cc.fit(
            X,
            self.n_clusters,
            n_epochs=self.n_epochs,
            seed=seed,
            revival_threshold=self.revival_threshold,
            revival_delta=self.revival_delta,
            revival_period=self.revival_period,
            batch_size=self.batch_size,
            alpha0=self.alpha0,
        )
        self.n_features_in_ = X.shape[1]
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "cluster_centers_") and hasattr(self, "labels_")

    def fit_predict(self, X: ArrayLike, y: None = None) -> NDArray[np.signedinteger]:
        """Compute cluster centers and predict cluster index for each sample.

        Convenience method; equivalent to calling fit(X) followed by
        predict(X).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training instances to cluster.

        y : Ignored
            Not used, present here for API consistency by convention.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Index of the cluster each sample belongs to.
        """
        return self.fit(X).labels_

    def predict(self, X: ArrayLike) -> NDArray[np.signedinteger]:
        """Predict the closest cluster each sample in X belongs to.

        In the vector quantization literature, `cluster_centers_` is called the code book and
        each value returned by `predict` is the index of the closest code in the code book.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data to predict. It is converted to the type of the cluster centers.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Index of the cluster each sample belongs to.
        """
        if not self.__sklearn_is_fitted__():
            raise RuntimeError("This EMeans instance is not fitted yet, call fit first")

        X = _as_array(X, dtype=self.cluster_centers_.dtype)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but EMeans is expecting "
                f"{self.n_features_in_} features as input"
            )
        return _cc.predict(X, self.cluster_centers_)
