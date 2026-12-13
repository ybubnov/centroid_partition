E-Means benchmark, v1.0.4, Apple M1 Pro, macOS
==============================================

:Date: 2026-12-12
:Processor: Apple M1 Pro (10 logical CPUs)
:Operating system: macOS
:faiss: 1.16.1
:centroid_partition: 1.0.4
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
     - 13.3 ± 0.1
     - 54386 ± 31
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss E-Means
     - 3
     - 17.3 ± 0.2
     - 54270 ± 28
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - centroid_partition E-Means
     - 5
     - 20.9 ± 0.6
     - 54325 ± 1.2e+02
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss E-Means
     - 5
     - 28.2 ± 0.1
     - 54221 ± 20
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss Lloyd
     - 25
     - 592.0 ± 18.1
     - 54442 ± 20
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - centroid_partition E-Means
     - 3
     - 11.3 ± 0.1
     - 0.38326 ± 0.00025
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss E-Means
     - 3
     - 13.9 ± 0.0
     - 0.38209 ± 0.00043
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - centroid_partition E-Means
     - 5
     - 16.9 ± 0.1
     - 0.38227 ± 0.00026
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss E-Means
     - 5
     - 23.5 ± 0.1
     - 0.38164 ± 0.0004
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss Lloyd
     - 25
     - 582.2 ± 9.4
     - 0.38496 ± 0.00028
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - centroid_partition E-Means
     - 3
     - 11.7 ± 0.0
     - 7657.4 ± 1.8
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss E-Means
     - 3
     - 16.4 ± 0.4
     - 7592.8 ± 7.6
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - centroid_partition E-Means
     - 5
     - 17.7 ± 0.0
     - 7617.9 ± 10
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss E-Means
     - 5
     - 27.2 ± 0.1
     - 7570.4 ± 4.5
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss Lloyd
     - 25
     - 574.6 ± 16.6
     - 7682.4 ± 4.5
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - centroid_partition E-Means
     - 3
     - 23.3 ± 0.2
     - 1.1309e+05 ± 35
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss E-Means
     - 3
     - 41.2 ± 0.2
     - 1.1278e+05 ± 28
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - centroid_partition E-Means
     - 5
     - 35.0 ± 0.1
     - 1.1295e+05 ± 30
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss E-Means
     - 5
     - 68.2 ± 0.2
     - 1.127e+05 ± 38
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss Lloyd
     - 25
     - 569.8 ± 16.6
     - 1.1353e+05 ± 24
