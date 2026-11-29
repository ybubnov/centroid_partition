E-Means Python clustering guide
===============================

In this guide we cluster the images of handwritten digits with the
:class:`~centroid_partition.EMeans` estimator, and compare the settings of the algorithm in terms
of the runtime and of the quality of the clusters. The guide follows the scikit-learn example
`A demo of K-Means clustering on the handwritten digits data
<https://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_digits.html>`__, which compares
the strategies of the initialization of k-means.

The true digits are known here, so besides the runtime and the inertia we apply the metrics, which
compare the clusters to them (see the `clustering evaluation
<https://scikit-learn.org/stable/modules/clustering.html#clustering-evaluation>`__ chapter of the
scikit-learn user guide for the definitions and the discussion of the metrics):

=========== ========================================================
Shorthand   Full name
=========== ========================================================
homo        homogeneity score
compl       completeness score
v-meas      V measure
ARI         adjusted Rand index
AMI         adjusted mutual information
silhouette  silhouette coefficient
=========== ========================================================

The estimator follows the conventions of the scikit-learn estimators, so it works in a pipeline and
with the tools of the library. The guide needs scikit-learn for the data and the metrics, and
matplotlib for the plot:

.. code:: console

   $ pip install centroid-partition scikit-learn matplotlib

.. note::

   The digits dataset is small, so this guide demonstrates the usage and the quality metrics, and
   not the speed of the algorithm. The numbers below were obtained on one machine, and the clusters
   found by E-Means depend on the random numbers of the platform, so yours will differ.

Load the dataset
----------------

We start by loading the ``digits`` dataset, which contains the handwritten digits from 0 to 9. In
the context of clustering we would like to group the images such that the digits on the images in a
group are the same:

.. code:: python

   import numpy as np

   from sklearn.datasets import load_digits

   data, labels = load_digits(return_X_y=True)
   (n_samples, n_features), n_digits = data.shape, np.unique(labels).size

   print(f"# digits: {n_digits}; # samples: {n_samples}; # features {n_features}")

.. code:: text

   # digits: 10; # samples: 1797; # features 64

Define the evaluation benchmark
-------------------------------

The benchmark runs a clustering, which is passed to it, and:

* creates a pipeline, which scales the data with a
  :class:`~sklearn.preprocessing.StandardScaler`, and fits the clustering to the scaled data;
* measures the time of fitting the pipeline;
* computes the inertia, the sum of the squared distances of the samples to their centroids. The
  :class:`~centroid_partition.EMeans` estimator does not compute it, so the benchmark takes the
  labels and the centroids of the estimator, and computes it from the scaled data for any
  clustering;
* measures the quality of the clusters with the metrics above.

.. code:: python

   from time import time

   from sklearn import metrics
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler

   row = "{:<20}{:>8}{:>9}{:>7}{:>7}{:>8}{:>7}{:>7}{:>12}"


   def bench(estimator, name, data, labels):
       """Fit the estimator on the scaled data, and print the time and the quality of the clusters.

       Parameters
       ----------
       estimator : KMeans or EMeans instance
           The clustering to evaluate.
       name : str
           The name of the clustering, which is shown in the table of results.
       data : ndarray of shape (n_samples, n_features)
           The data to cluster.
       labels : ndarray of shape (n_samples,)
           The true labels, which the metrics with the supervision use.
       """
       t0 = time()
       pipeline = make_pipeline(StandardScaler(), estimator).fit(data)
       fit_time = time() - t0

       # E-Means does not compute the inertia, the sum of the squared distances of the samples
       # to their centroids, so it is computed from the scaled data for both of the clusterings.
       scaled = pipeline[:-1].transform(data)
       model = pipeline[-1]
       inertia = ((scaled - model.cluster_centers_[model.labels_]) ** 2).sum()

       clustering_metrics = [
           metrics.homogeneity_score,
           metrics.completeness_score,
           metrics.v_measure_score,
           metrics.adjusted_rand_score,
           metrics.adjusted_mutual_info_score,
       ]
       scores = [metric(labels, model.labels_) for metric in clustering_metrics]

       # The silhouette score requires the scaled data, and it is computed on a sample of it.
       silhouette = metrics.silhouette_score(
           scaled, model.labels_, metric="euclidean", sample_size=300, random_state=0
       )

       values = [f"{fit_time:.3f}s", f"{inertia:.0f}"] + [f"{s:.3f}" for s in scores + [silhouette]]
       print(row.format(name, *values))

Run the benchmark
-----------------

We compare the following clusterings:

* the :class:`~sklearn.cluster.KMeans` with the ``k-means++`` initialization as a reference. The
  initialization is stochastic, and we run it 4 times;
* E-Means with the default settings. It initializes the centroids with random samples, so the
  result depends on the ``random_state``, and we run it with 4 different seeds;
* E-Means with fewer epochs. The ``n_epochs`` parameter is the number of passes over the data, and
  the schedule of the step size of the algorithm adapts to it.

.. code:: python

   from sklearn.cluster import KMeans

   from centroid_partition import EMeans

   header = ("method", "time", "inertia", "homo", "compl", "v-meas", "ARI", "AMI", "silhouette")
   print(row.format(*header))
   print(86 * "_")

   kmeans = KMeans(init="k-means++", n_clusters=n_digits, n_init=4, random_state=0)
   bench(kmeans, "k-means++", data, labels)

   for seed in range(4):
       e_means = EMeans(n_clusters=n_digits, random_state=seed)
       bench(e_means, f"E-Means, seed {seed}", data, labels)

   for n_epochs in (5, 20):
       e_means = EMeans(n_clusters=n_digits, n_epochs=n_epochs, random_state=0)
       bench(e_means, f"E-Means, {n_epochs} epochs", data, labels)

   print(86 * "_")

.. code:: text

   method                  time  inertia   homo  compl  v-meas    ARI    AMI  silhouette
   ______________________________________________________________________________________
   k-means++             0.030s    69545  0.598  0.645   0.621  0.469  0.617       0.134
   E-Means, seed 0       0.031s    69793  0.652  0.696   0.673  0.536  0.670       0.131
   E-Means, seed 1       0.042s    70644  0.669  0.701   0.685  0.550  0.682       0.128
   E-Means, seed 2       0.066s    72938  0.629  0.669   0.649  0.486  0.645       0.101
   E-Means, seed 3       0.066s    69727  0.671  0.718   0.693  0.555  0.690       0.140
   E-Means, 5 epochs     0.006s    71625  0.592  0.649   0.619  0.441  0.615       0.099
   E-Means, 20 epochs    0.014s    69797  0.643  0.689   0.665  0.523  0.662       0.129
   ______________________________________________________________________________________

In this run the inertia of E-Means is within 2% of the one of k-means with the ``k-means++``
initialization for three of the four seeds, and the supervised metrics are on par with it or
higher. The result depends on the seed, as it does for any random initialization: the seed 2 finds
a clustering with a noticeably higher inertia than the other seeds. In practice, fit the estimator
with several seeds, and keep the clustering with the lowest inertia. Fewer epochs make the fitting
faster at the cost of the quality: with 20 epochs the quality is close to the one of the default
100 epochs, and with 5 epochs it is lower.

Visualize the results on PCA-reduced data
-----------------------------------------

The :class:`~sklearn.decomposition.PCA` projects the data from the original 64-dimensional space
into a space with fewer dimensions. We project the data into the 2-dimensional space, fit the
clustering there, and plot the data and the clusters. The cells of the clusters are drawn by the
:class:`~sklearn.inspection.DecisionBoundaryDisplay`, which calls the ``predict`` method of the
estimator for the points of a grid:

.. code:: python

   import matplotlib.pyplot as plt

   from sklearn.decomposition import PCA
   from sklearn.inspection import DecisionBoundaryDisplay

   reduced_data = PCA(n_components=2).fit_transform(data)
   e_means = EMeans(n_clusters=n_digits, random_state=0).fit(reduced_data)

   plt.figure()

   DecisionBoundaryDisplay.from_estimator(
       e_means,
       reduced_data,
       ax=plt.gca(),
       response_method="predict",
       alpha=0.8,
       plot_method="pcolormesh",
       grid_resolution=1000,
   )

   plt.plot(reduced_data[:, 0], reduced_data[:, 1], "k.", markersize=2)
   # Plot the centroids as a white X
   centroids = e_means.cluster_centers_
   plt.scatter(
       centroids[:, 0],
       centroids[:, 1],
       marker="x",
       s=169,
       linewidths=3,
       color="w",
       zorder=10,
   )
   plt.title(
       "E-Means clustering on the digits dataset (PCA-reduced data)\n"
       "Centroids are marked with white cross"
   )
   plt.xticks(())
   plt.yticks(())
   plt.show()

.. image:: /assets/e_means_digits.png
   :alt: E-Means clustering on the digits dataset (PCA-reduced data)
   :align: center
   :width: 80%
