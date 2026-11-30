Python reference
================

The package provides the E-means clustering and the search of the nearest centroids for
arrays that support `Buffer Protocol <https://docs.python.org/3/c-api/buffer.html>`__.

.. code-block:: python

   >>> import numpy as np
   >>> from centroid_partition import EMeans
   >>> X = np.array([[1, 2], [1, 4], [1, 0],
   ...               [10, 2], [10, 4], [10, 0]], dtype=np.float32)
   >>> emeans = EMeans(n_clusters=2, random_state=3).fit(X)
   >>> emeans.labels_
   array([0, 0, 0, 1, 1, 1], dtype=int32)
   >>> emeans.predict([[0, 0], [12, 3]])
   array([0, 1], dtype=int32)
   >>> emeans.cluster_centers_
   array([[ 1.,  2.],
          [10.,  2.]], dtype=float32)

.. seealso::

   :doc:`E-Means Python clustering guide </guides/python>`
      A demo of E-Means clustering on the handwritten digits data.

   Centroid Partition's :doc:`C++ reference </reference/cpp>`.
      Documentation of ``centroid_partition`` C++ library.


.. currentmodule:: centroid_partition


EMeans
------

.. autoclass:: EMeans
   :members: fit, fit_predict, predict, get_params, set_params
