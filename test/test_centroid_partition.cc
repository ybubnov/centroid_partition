// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <centroid_partition/centroid_partition.h>
#include <centroid_partition/testing.h>


using namespace centroid_partition;


TEMPLATE_TEST_CASE(
    "centroid_nearest_search find the nearest centroid", "[centroid_partition]", float, double
)
{
    using IndexType = detail::integer_type_t<TestType>;

    const auto k = GENERATE(as<std::size_t>{}, 1, 3, 5, 16, 33);
    const auto dim = GENERATE(as<std::size_t>{}, 1, 3, 16);
    // The number of points can be zero, and it is not a multiple of the block size.
    const auto n = GENERATE(as<std::size_t>{}, 0, 1, 3, 4, 5, 9, 70, 100);
    auto rng = make_random_number_generator();

    const auto c = make_simd_matrix<TestType>(k, dim, 1, 10, rng);
    const auto points = make_simd_matrix<TestType>(n, dim, 1, 10, rng);

    centroid_nearest_search<TestType> nearest_search(k, dim, c.data());

    detail::simd_vector<IndexType> out(n);
    nearest_search(points.data(), points.data() + n * dim, out.data());

    for (std::size_t i = 0; i < n; ++i) {
        const auto distance = [&](std::size_t j) {
            TestType total = 0;
            for (std::size_t t = 0; t < dim; ++t) {
                const auto diff = points[i, t] - c[j, t];
                total += diff * diff;
            }
            return total;
        };

        auto lowest = distance(0);
        for (std::size_t j = 1; j < k; ++j) {
            lowest = std::min(lowest, distance(j));
        }

        REQUIRE(out[i] < k);
        REQUIRE(distance(out[i]) == Catch::Approx(lowest));
    }
}


TEMPLATE_TEST_CASE(
    "centroid_partition_search counts and sums the assigned points",
    "[centroid_partition]",
    float,
    double
)
{
    using IndexType = detail::integer_type_t<TestType>;

    const auto k = GENERATE(as<std::size_t>{}, 1, 3, 8);
    const auto dim = GENERATE(as<std::size_t>{}, 1, 3, 16);
    const auto n = GENERATE(as<std::size_t>{}, 1, 7, 100);
    const auto workers = GENERATE(as<std::size_t>{}, 1, 3, 8);
    auto rng = make_random_number_generator();

    const auto c = make_simd_matrix<TestType>(k, dim, 1, 10, rng);
    const auto points = make_simd_matrix<TestType>(n, dim, 1, 10, rng);

    detail::centroid_partition_search<TestType> partition_search(k, dim, workers);
    partition_search.set_centroids(c);

    // The statistics are those of the last call, so repeating it must not add them twice.
    partition_search(points);
    const auto [batch_counts, batch_sums] = partition_search(points);

    // The reference is accumulated from the indices of the same assignment.
    centroid_nearest_search<TestType> nearest_search(k, dim, c.data());
    detail::simd_vector<IndexType> idx(n);
    nearest_search(points.data(), points.data() + n * dim, idx.data());

    detail::simd_vector<TestType> counts(k);
    detail::simd_matrix<TestType> sums(k, dim);
    counts = 0;
    sums = 0;

    for (std::size_t i = 0; i < n; ++i) {
        const auto j = idx[i];
        counts[j] += 1;
        for (std::size_t t = 0; t < dim; ++t) {
            sums[j, t] += points[i, t];
        }
    }

    for (std::size_t j = 0; j < k; ++j) {
        REQUIRE(batch_counts[j] == counts[j]);
        for (std::size_t t = 0; t < dim; ++t) {
            REQUIRE(batch_sums[j, t] == Catch::Approx(sums[j, t]));
        }
    }
}


TEMPLATE_TEST_CASE(
    "centroid_partition trains on all the points", "[centroid_partition]", float, double
)
{
    using IndexType = detail::integer_type_t<TestType>;

    const auto seed = GENERATE(as<std::size_t>{}, 1, 2, 3, 4, 5);
    const std::size_t dim = 8;
    const std::size_t k = 2;
    const std::size_t head = 2048;
    const std::size_t tail = 952;
    const std::size_t n = head + tail;
    auto rng = make_random_number_generator();

    // The first points make a cluster around zero, and the last points make another cluster, which
    // is far away. The batch is a power of two, which is less than the number of the points, so
    // the last points are in none of the batches, unless the points are shuffled before batching.
    const auto first = make_simd_matrix<TestType>(head, dim, -1, 1, rng);
    const auto last = make_simd_matrix<TestType>(tail, dim, 99, 101, rng);

    detail::simd_matrix<TestType> points(n, dim);
    points.narrow(0, head) = first;
    points.narrow(head, tail) = last;

    centroid_partition_options<TestType> options;
    options.seed = seed;

    ::centroid_partition::centroid_partition<TestType> clustering(k, dim, options);

    detail::simd_matrix<TestType> centroids(k, dim);
    clustering(points.data(), points.data() + n * dim, centroids.data());

    detail::simd_vector<IndexType> indices(n);
    centroid_nearest_search<TestType> search(k, dim, centroids.data());
    search(points.data(), points.data() + n * dim, indices.data());

    TestType mean_squared_distance = 0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t t = 0; t < dim; ++t) {
            const auto diff = points[i, t] - centroids[indices[i], t];
            mean_squared_distance += diff * diff;
        }
    }
    mean_squared_distance /= static_cast<TestType>(n);

    // Within a cluster the squared distance is about dim / 3, and a cluster without a centroid
    // is about 10^4 * dim away from the other one.
    REQUIRE(mean_squared_distance < static_cast<TestType>(dim));
}


TEMPLATE_TEST_CASE(
    "centroid_partition writes the initial centroids without epochs",
    "[centroid_partition]",
    float,
    double
)
{
    const std::size_t n = 100;
    const std::size_t dim = 5;
    const std::size_t k = 4;

    // The points are positive, so the default tolerance of the comparison is enough.
    const auto points = make_simd_matrix<TestType>(n, dim, 1, 2);

    centroid_partition_options<TestType> options;
    options.n_epochs = 0;

    ::centroid_partition::centroid_partition<TestType> clustering(k, dim, options);

    detail::simd_matrix<TestType> centroids(k, dim);
    clustering(points.data(), points.data() + n * dim, centroids.data());

    // The centroids are initialized with the points, and nothing updates them.
    for (std::size_t j = 0; j < k; ++j) {
        bool found = false;
        for (std::size_t i = 0; i < n && !found; ++i) {
            found = true;
            for (std::size_t t = 0; t < dim; ++t) {
                found = found && centroids[j, t] == Catch::Approx(points[i, t]);
            }
        }
        REQUIRE(found);
    }
}
