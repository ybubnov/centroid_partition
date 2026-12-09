:html_theme.sidebar_secondary.remove: true

SIMD-accelerated E-means clustering
===================================

Centroid Partition is a SIMD-accelerated library for centroid-based clustering with C++ and Python
interfaces. It implements the `E-Means <https://arxiv.org/abs/2611.09501>`_ algorithm, which trains
the centroids of k-means on mini-batches of the points with an exponential moving average, and
finds the nearest centroid of any points.

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Open source

      Distributed under the BSD 3-clause license, Centroid Partition is developed and maintained
      `publicly on GitHub <https://github.com/ybubnov/centroid_partition>`_.

   .. grid-item-card:: SIMD-accelerated

      The distances are computed by the SIMD kernels written with
      `Google Highway <https://github.com/google/highway>`_, which chooses the instruction set of
      the processor at run time.

   .. grid-item-card:: Fast convergence

      E-Means reaches the loss of the Lloyd k-means after 25 epochs in 1.4 to 2.6 epochs on a wide
      array of embedding datasets, as the `paper <https://arxiv.org/abs/2611.09501>`_ reports.

   .. grid-item-card:: No tuning

      The batch size and the step size of the training are derived from the size of the problem by
      the scaling laws of the paper, so there is no hyperparameter sweep.

   .. grid-item-card:: C++ and Python

      Use the library from C++ with the :doc:`C++ guide <guides/cpp>`, or from Python with the
      scikit-learn-style estimator described in the :doc:`Python guide <guides/python>`.

   .. grid-item-card:: Lightweight

      The library depends only on Highway and oneTBB, and the Python package only on NumPy.

The C++ library can be installed into your project with `vcpkg <https://vcpkg.io>`_ (release in
progress):

.. code:: console

   $ vcpkg install centroid-partition

The Python package can be installed from PyPI:

.. code:: console

   $ pip install centroid-partition

You can get more details how to use the library from C++ and Python in the
:doc:`user guide <guides/index>`.


User Guide
^^^^^^^^^^

Information about installation and usage of the Centroid Partition library.


.. toctree::
   :maxdepth: 2

   User Guide <guides/index>


Benchmarks
^^^^^^^^^^

The speed and the quality of the clustering compared with the faiss library.


.. toctree::
   :maxdepth: 2

   Benchmarks <benchmarks/index>


Development notes and contribution guide
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Information about the development principles of this library and how you can contribute.

.. toctree::
   :maxdepth: 2

   Development <development/index>


Centroid Partition reference
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The programming interface exposed by the Centroid Partition library.


.. toctree::
   :maxdepth: 2

   Reference <reference/index>


.. toctree::
   :hidden:

   Sponsor <https://github.com/sponsors/ybubnov>
