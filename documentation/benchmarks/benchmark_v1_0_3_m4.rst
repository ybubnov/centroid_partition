E-Means benchmark, v1.0.3, Apple M4, macOS
==========================================

:Date: 2026-12-11
:Processor: Apple M4 (10 logical CPUs)
:Operating system: macOS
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
     - 15.3 ± 0.2
     - 54386 ± 31
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss E-Means
     - 3
     - 16.5 ± 0.3
     - 54270 ± 28
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - centroid_partition E-Means
     - 5
     - 25.8 ± 0.1
     - 54325 ± 1.2e+02
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss E-Means
     - 5
     - 30.6 ± 1.9
     - 54221 ± 20
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss Lloyd
     - 25
     - 176.2 ± 2.6
     - 54442 ± 20
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - centroid_partition E-Means
     - 3
     - 16.3 ± 0.2
     - 0.38326 ± 0.00025
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss E-Means
     - 3
     - 18.7 ± 1.3
     - 0.38209 ± 0.00043
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - centroid_partition E-Means
     - 5
     - 28.5 ± 0.5
     - 0.38227 ± 0.00026
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss E-Means
     - 5
     - 33.2 ± 0.1
     - 0.38164 ± 0.0004
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss Lloyd
     - 25
     - 170.1 ± 2.0
     - 0.38496 ± 0.00028
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - centroid_partition E-Means
     - 3
     - 18.4 ± 1.4
     - 7657.4 ± 1.8
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss E-Means
     - 3
     - 20.8 ± 0.2
     - 7592.8 ± 7.6
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - centroid_partition E-Means
     - 5
     - 28.4 ± 0.2
     - 7617.9 ± 10
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss E-Means
     - 5
     - 34.9 ± 0.4
     - 7570.4 ± 4.5
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss Lloyd
     - 25
     - 174.0 ± 1.2
     - 7682.4 ± 4.5
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - centroid_partition E-Means
     - 3
     - 32.4 ± 1.8
     - 1.1309e+05 ± 35
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss E-Means
     - 3
     - 42.0 ± 0.4
     - 1.1278e+05 ± 28
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - centroid_partition E-Means
     - 5
     - 54.6 ± 0.2
     - 1.1295e+05 ± 30
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss E-Means
     - 5
     - 69.1 ± 0.1
     - 1.127e+05 ± 38
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss Lloyd
     - 25
     - 252.0 ± 2.4
     - 1.1353e+05 ± 24
