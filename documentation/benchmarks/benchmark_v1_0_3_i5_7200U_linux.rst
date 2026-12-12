E-Means benchmark, v1.0.3, Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz, Linux
==========================================================================

:Date: 2026-12-11
:Processor: Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz (4 logical CPUs)
:Operating system: Linux
:faiss: 1.16.1
:centroid_partition: 1.0.3
:Seeds: 3

Mean ± standard deviation over the seeds. The time is of the training only,
the error is the mean squared distance of the held-out vectors to the nearest centroid.
An epoch of Lloyd is one of its iterations.

.. list-table::
   :header-rows: 1

   * - Dataset
     - Points
     - Dimension
     - Clusters
     - Method
     - Epochs
     - Time, s
     - Test MSE
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - centroid_partition E-Means
     - 3
     - 136.1 ± 1.3
     - 54388 ± 21
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss E-Means
     - 3
     - 158.7 ± 0.3
     - 54281 ± 42
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - centroid_partition E-Means
     - 5
     - 206.4 ± 0.3
     - 54284 ± 57
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss E-Means
     - 5
     - 264.6 ± 0.5
     - 54233 ± 6.1
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss Lloyd
     - 25
     - 930.6 ± 8.9
     - 54442 ± 21
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - centroid_partition E-Means
     - 3
     - 97.5 ± 1.4
     - 0.38355 ± 0.00043
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss E-Means
     - 3
     - 130.3 ± 0.1
     - 0.38231 ± 0.00045
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - centroid_partition E-Means
     - 5
     - 147.4 ± 0.3
     - 0.38271 ± 0.00015
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss E-Means
     - 5
     - 216.8 ± 0.2
     - 0.38171 ± 0.00025
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss Lloyd
     - 25
     - 779.7 ± 13.5
     - 0.38494 ± 0.00034
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - centroid_partition E-Means
     - 3
     - 101.1 ± 0.8
     - 7656.5 ± 3.1
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss E-Means
     - 3
     - 133.0 ± 0.5
     - 7591.5 ± 7.5
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - centroid_partition E-Means
     - 5
     - 152.2 ± 0.0
     - 7612.8 ± 7.1
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss E-Means
     - 5
     - 230.6 ± 15.6
     - 7572.4 ± 3.3
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss Lloyd
     - 25
     - 789.2 ± 19.0
     - 7682.6 ± 4.7
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - centroid_partition E-Means
     - 3
     - 325.6 ± 1.3
     - 1.1305e+05 ± 16
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss E-Means
     - 3
     - 262.1 ± 0.1
     - 1.1279e+05 ± 18
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - centroid_partition E-Means
     - 5
     - 489.4 ± 0.2
     - 1.1291e+05 ± 20
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss E-Means
     - 5
     - 436.2 ± 0.5
     - 1.1268e+05 ± 14
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss Lloyd
     - 25
     - 1624.9 ± 9.2
     - 1.1352e+05 ± 24
