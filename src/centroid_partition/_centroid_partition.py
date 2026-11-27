# SPDX-License-Identifier: BSD-3-Clause
# SPDX-FileCopyrightText: 2026 Yakau Bubnou
# SPDX-FileType: SOURCE

from typing import Self


class EMeans:
    """E-Means clustering.

    Parameters
    ----------

    n_clusters : int
        The number of clusters to form as well as the number of centroids to generate.

    random_state : int
        Determines random number generation for centroid initialization.
        Use an int to make the randomness deterministic.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Coordinates of cluster centers.

    labels_ : ndarray of shape (n_samples,)
        Labels of each point.
    """

    def __init__(
        self,
        n_clusters: int,
        *,
        n_epochs: int = 100,
        random_state: int | None = None,
        revival_threshold: float = 0.1,
        revival_delta: float = 1e-7,
        revival_period: int = 5,
        alpha0: float | None = None,
        batch_size: float | None = None,
    ) -> None: ...

    def __sklearn_clone__(self):
        raise NotImplementedError("__sklearn_clone__ is not implemented")

    def __sklearn_tags__(self):
        from sklearn.utils import InputTags, Tags, TargetTags

        return Tags(
            estimator_type="clusterer",
            non_deterministic=False,
            requires_fit=True,
            target_tags=TargetTags(required=False),
            input_tags=InputTags(two_d_array=True),
        )

    def fit(self, X, y=None) -> Self:
        """Compute e-means clustering.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            Training instances to cluster. It must be noted that the data will be converted to
            C ordering, which will cause a memory copy if the given data is not C-contiguous.
            If a sparse matrix is passed, a copy will be made if it's not in CSR format.

        y : Ignored
            Not used, present here for API consistency by convention.

        Returns
        -------
        self : Self
            Fitted estimator.
        """
        return self

    def __sklearn_is_fitted__(self) -> bool:
        raise NotImplementedError("__sklearn_is_fitted__ is not implemented")

    def fit_predict(self, X, y=None):
        """Compute cluster centers and predict cluster index for each sample.

        Convenience method; equivalent to calling fit(X) followed by
        predict(X).

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            New data to transform.

        y : Ignored
            Not used, present here for API consistency by convention.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Index of the cluster each sample belongs to.
        """
        return self.fit(X).labels_

    def predict(self, X):
        """Predict the closest cluster each sample in X belongs to.

        In the vector quantization literature, `cluster_centers_` is called the code book and
        each value returned by `predict` is the index of the closest code in the code book.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            New data to predict.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Index of the cluster each sample belongs to.
        """
