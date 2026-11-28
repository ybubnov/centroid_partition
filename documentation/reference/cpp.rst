C++ reference
=============

The header provides the E-Means clustering and the search of the nearest centroids.

.. seealso::

   :doc:`E-Means C++ clustering guide </guides/cpp>`
      A comprehensive guide of training E-Means clusterer and searching nearest centroids.

   Centroid Partition's :doc:`Python reference </reference/python>`.
      Documentation of :py:mod:`centroid_partition` Python module.

.. code:: c++

   #include <centroid_partition/centroid_partition.h>

   using namespace centroid_partition;

Clustering
----------

.. doxygenclass:: centroid_partition::centroid_partition
   :members:

.. doxygenstruct:: centroid_partition::centroid_partition_options
   :members:

.. doxygenstruct:: centroid_partition::default_scaling_policy
   :members:

Nearest centroid search
-----------------------

.. doxygenclass:: centroid_partition::centroid_nearest_search
   :members:
