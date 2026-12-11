E-Means benchmark, v1.0.1, Apple M1 Pro, macOS
==============================================

:Date: 2026-12-10
:Processor: Apple M1 Pro (10 logical CPUs)
:Operating system: macOS
:faiss: 1.16.0
:centroid_partition: 1.0.1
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
     - 37.2 ± 0.1
     - 54386 ± 31
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss E-Means
     - 3
     - 125.8 ± 2.9
     - 54354 ± 53
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - centroid_partition E-Means
     - 5
     - 59.8 ± 0.7
     - 54325 ± 1.2e+02
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss E-Means
     - 5
     - 183.8 ± 16.4
     - 54299 ± 23
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss Lloyd
     - 25
     - 1004.7 ± 42.2
     - 54442 ± 20
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - centroid_partition E-Means
     - 3
     - 33.3 ± 0.2
     - 0.38326 ± 0.00025
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss E-Means
     - 3
     - 121.3 ± 1.2
     - 0.38348 ± 0.00015
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - centroid_partition E-Means
     - 5
     - 53.6 ± 0.2
     - 0.38227 ± 0.00026
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss E-Means
     - 5
     - 209.7 ± 5.9
     - 0.38264 ± 0.00041
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss Lloyd
     - 25
     - 1014.5 ± 13.8
     - 0.38496 ± 0.00028
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - centroid_partition E-Means
     - 3
     - 34.6 ± 0.2
     - 7657.4 ± 1.8
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss E-Means
     - 3
     - 123.5 ± 1.6
     - 7650.2 ± 3.4
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - centroid_partition E-Means
     - 5
     - 55.2 ± 0.2
     - 7617.9 ± 10
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss E-Means
     - 5
     - 193.4 ± 9.0
     - 7620.8 ± 5.2
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss Lloyd
     - 25
     - 958.3 ± 29.8
     - 7682.4 ± 4.5
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - centroid_partition E-Means
     - 3
     - 53.5 ± 0.1
     - 1.1309e+05 ± 35
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss E-Means
     - 3
     - 117.6 ± 2.9
     - 1.1307e+05 ± 22
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - centroid_partition E-Means
     - 5
     - 85.8 ± 0.6
     - 1.1295e+05 ± 30
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss E-Means
     - 5
     - 200.5 ± 6.4
     - 1.1292e+05 ± 33
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss Lloyd
     - 25
     - 969.5 ± 56.9
     - 1.1353e+05 ± 24
