E-Means C++ clustering guide
============================

The library provides centroid-based clustering: it splits a set of points into ``k`` groups
and represents every group by its centroid. The clustering is trained with the E-Means
algorithm [Bessa2026]_, a variant of k-means, which updates the centroids on mini-batches of the
points with an exponential moving average. The library exposes two classes:

* :cpp:class:`~centroid_partition::centroid_partition` trains the centroids on the points and
  assigns every point to its nearest centroid. The batch size and the step size of the training
  are derived from the size of the problem by the scaling laws of the paper, see
  :cpp:struct:`~centroid_partition::default_scaling_policy`, the clusters that stop receiving points
  are revived, and the final centroids are the means of the points assigned to them.
* :cpp:class:`~centroid_partition::centroid_nearest_search` finds the nearest centroid of any
  points, for example of the points that were not used in the training. The search is accelerated
  with SIMD instructions and runs in parallel.

Both classes work with the elements of the ``float`` and ``double`` types. The points and the
centroids are the rows of the row-major arrays, and the algorithms accept a range of pointers: the
``n`` points of the dimensionality ``dim`` take ``n * dim`` consecutive elements, where the point
``i`` occupies the elements from ``i * dim`` to ``(i + 1) * dim``.

.. [Bessa2026] S. Bessa, P.-E. Mazaré, G. Szilvasy, H. Touvron, D. Picard, M. Douze and H. Jégou,
   `e-means: outperforming k-means (in one-tenth the epochs) <https://arxiv.org/abs/2611.09501>`__,
   arXiv:2611.09501, 2026.

Quick start
-----------

The snippets below are the consecutive parts of one program. It uses the following headers and the
alias ``cp`` of the library namespace:

.. code:: c++

   #include <cstddef>
   #include <iostream>
   #include <random>
   #include <vector>

   #include <centroid_partition/centroid_partition.h>

   namespace cp = centroid_partition;

Creating points
^^^^^^^^^^^^^^^

The points are stored in a single contiguous array. Here ``n`` points of the dimensionality ``dim``
are drawn from the normal distribution; in your program they are the vectors you want to cluster,
and the number of points ``n`` must not be less than the number of clusters ``k``:

.. code:: c++

   const std::size_t n = 10'000; // the number of points
   const std::size_t dim = 16;   // the dimensionality of a point
   const std::size_t k = 8;      // the number of clusters

   std::mt19937 rng(1);
   std::normal_distribution<float> normal;

   std::vector<float> points(n * dim);
   for (auto& value : points) {
       value = normal(rng);
   }

Fitting the centroids
^^^^^^^^^^^^^^^^^^^^^

Construct the clustering with the number of clusters and the dimensionality of the points, and call
it with the range of the points. The call trains the centroids, and writes them into the output
array of ``k * dim`` elements together with the index of the nearest centroid of every training
point. The type of the indices is the ``index_type`` member of the clustering:

.. code:: c++

   cp::centroid_partition<float> clustering(k, dim);

   std::vector<float> centroids(k * dim);
   std::vector<decltype(clustering)::index_type> indices(n);
   clustering(points.data(), points.data() + points.size(), indices.data(), centroids.data());

The ``indices`` array gives the partition of the training points: the centroid of the point ``i``
is the row ``indices[i]`` of the ``centroids`` array. The call operator has also the overloads that
return only the centroids or only the indices, see
:cpp:class:`~centroid_partition::centroid_partition`.

Searching the nearest centroid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The centroids can be used afterwards to find the nearest centroid of other points. The search copies
the centroids, so the array is not needed after the construction, and the search can be called from
several threads at once:

.. code:: c++

   cp::centroid_nearest_search<float> search(k, dim, centroids.data());

   const std::size_t queries = 4;
   std::vector<float> query_points(queries * dim);
   for (auto& value : query_points) {
       value = normal(rng);
   }

   std::vector<decltype(search)::index_type> nearest(queries);
   search(query_points.data(), query_points.data() + query_points.size(), nearest.data());

   for (std::size_t i = 0; i < queries; ++i) {
       std::cout << "point " << i << " belongs to the cluster " << nearest[i] << '\n';
   }

Tuning the training
^^^^^^^^^^^^^^^^^^^

The parameters of the training are set with
:cpp:struct:`~centroid_partition::centroid_partition_options`, and the scaling laws, which derive the
batch size and the step size, with :cpp:struct:`~centroid_partition::default_scaling_policy`:

.. code:: c++

   cp::centroid_partition_options<float> options;
   options.n_epochs = 50;
   options.seed = 42;

   cp::default_scaling_policy<float> policy;
   policy.batch_c = 0.02;

   cp::centroid_partition<float> tuned(k, dim, options, policy);
