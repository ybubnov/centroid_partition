E-Means benchmark, v1.0.3, Apple M1 Pro, macOS
==============================================

:Date: 2026-12-11
:Processor: Apple M1 Pro (10 logical CPUs)
:Operating system: macOS
:faiss: 1.16.0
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
     - 13.3 ± 0.1
     - 54386 ± 31
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss E-Means
     - 3
     - 123.9 ± 2.6
     - 54354 ± 53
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
     - 204.4 ± 17.9
     - 54299 ± 23
   * - sift
     - 1,000,000
     - 128
     - 16,384
     - faiss Lloyd
     - 25
     - 1080.2 ± 38.1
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
     - 123.0 ± 4.8
     - 0.38348 ± 0.00015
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
     - 217.7 ± 11.3
     - 0.38264 ± 0.00041
   * - deep
     - 1,000,000
     - 96
     - 16,384
     - faiss Lloyd
     - 25
     - 986.9 ± 87.6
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
     - 140.6 ± 2.7
     - 7650.2 ± 3.4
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
     - 191.7 ± 4.7
     - 7620.8 ± 5.2
   * - spacev
     - 1,000,000
     - 100
     - 16,384
     - faiss Lloyd
     - 25
     - 979.0 ± 121.6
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
     - 106.9 ± 4.5
     - 1.1307e+05 ± 22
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
     - 175.0 ± 11.6
     - 1.1292e+05 ± 33
   * - ssnpp
     - 1,000,000
     - 256
     - 16,384
     - faiss Lloyd
     - 25
     - 825.4 ± 11.3
     - 1.1353e+05 ± 24
