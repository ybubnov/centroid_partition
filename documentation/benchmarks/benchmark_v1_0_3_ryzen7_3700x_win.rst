E-Means benchmark, v1.0.3, AMD Ryzen 7 3700X, Windows
=====================================================

:Date: 2026-12-11
:Processor: AMD64 Family 23 Model 113 Stepping 0, AuthenticAMD (16 logical CPUs)
:Operating system: Windows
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
     - 24.8 ± 0.3
     - 54388 ± 21
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss E-Means
     - 3
     - 113.3 ± 0.4
     - 54283 ± 32
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - centroid_partition E-Means
     - 5
     - 37.5 ± 0.1
     - 54284 ± 57
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss E-Means
     - 5
     - 188.2 ± 0.3
     - 54260 ± 38
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss Lloyd
     - 25
     - 949.2 ± 1.4
     - 54439 ± 24
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - centroid_partition E-Means
     - 3
     - 18.2 ± 0.0
     - 0.3833 ± 0.0003
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss E-Means
     - 3
     - 90.4 ± 0.2
     - 0.38212 ± 0.00067
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - centroid_partition E-Means
     - 5
     - 27.3 ± 0.0
     - 0.38258 ± 0.00026
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss E-Means
     - 5
     - 151.7 ± 0.7
     - 0.38169 ± 0.00014
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss Lloyd
     - 25
     - 908.7 ± 1.8
     - 0.38491 ± 0.00028
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - centroid_partition E-Means
     - 3
     - 19.2 ± 0.0
     - 7656.5 ± 3.1
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss E-Means
     - 3
     - 94.0 ± 0.5
     - 7591.6 ± 7.5
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - centroid_partition E-Means
     - 5
     - 28.6 ± 0.0
     - 7612.8 ± 7.1
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss E-Means
     - 5
     - 155.8 ± 0.3
     - 7570.6 ± 4.5
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss Lloyd
     - 25
     - 913.4 ± 0.9
     - 7682.5 ± 4.5
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - centroid_partition E-Means
     - 3
     - 52.0 ± 0.0
     - 1.1305e+05 ± 16
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss E-Means
     - 3
     - 198.9 ± 0.2
     - 1.1278e+05 ± 25
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - centroid_partition E-Means
     - 5
     - 78.5 ± 0.0
     - 1.1291e+05 ± 20
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss E-Means
     - 5
     - 331.0 ± 0.2
     - 1.1269e+05 ± 24
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss Lloyd
     - 25
     - 1127.8 ± 0.7
     - 1.1352e+05 ± 2
