// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <centroid_partition/centroid_partition.h>
#include <centroid_partition/testing.h>


namespace centroid_partition {

/// Gives the tests access to the private members of centroid_partition.
struct centroid_partition_accessor {
    template <typename Clustering>
    static auto&
    sums(Clustering& clustering)
    {
        return clustering._M_sums;
    }

    template <typename Clustering>
    static auto&
    counts(Clustering& clustering)
    {
        return clustering._M_counts;
    }

    /// Sets the counts of the clusters, and the sums, which are the centroids times the counts.
    template <typename Clustering, typename T>
    static void
    set_clusters(
        Clustering& clustering,
        const detail::simd_vector<T>& counts,
        const detail::simd_matrix<T>& centroids
    )
    {
        for (std::size_t j = 0; j < counts.size(); ++j) {
            clustering._M_counts[j] = counts[j];
            for (std::size_t t = 0; t < centroids.size1(); ++t) {
                clustering._M_sums[j, t] = centroids[j, t] * counts[j];
            }
        }
    }

    template <typename Clustering, typename... Args>
    static void
    revive_dead_clusters(Clustering& clustering, Args&&... args)
    {
        clustering.revive_dead_clusters(std::forward<Args>(args)...);
    }
};

} // namespace centroid_partition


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


TEMPLATE_TEST_CASE(
    "centroid_partition revives a dead cluster by splitting a donor",
    "[centroid_partition]",
    float,
    double
)
{
    const auto k = GENERATE(as<std::size_t>{}, 3, 8, 33);
    const auto dim = GENERATE(as<std::size_t>{}, 1, 3, 16);
    const auto dead = GENERATE(as<std::size_t>{}, 0, 1, 2);
    const auto delta = GENERATE(as<TestType>{}, 0.001, 0.05);
    auto rng = make_random_number_generator();

    auto centroids = make_simd_matrix<TestType>(k, dim, 1, 10, rng);
    auto counts = make_simd_vector<TestType>(k, 10, 20, rng);

    counts[dead] = static_cast<TestType>(0.5);

    centroid_partition_options<TestType> options;
    options.revival_delta = delta;

    ::centroid_partition::centroid_partition<TestType> clustering(k, dim, options);
    centroid_partition_accessor::set_clusters(clustering, counts, centroids);
    centroid_partition_accessor::revive_dead_clusters(clustering, rng);

    const auto& new_counts = centroid_partition_accessor::counts(clustering);
    const auto& new_sums = centroid_partition_accessor::sums(clustering);

    // The donor is the only live cluster, which has changed.
    std::size_t donor = k;
    for (std::size_t j = 0; j < k; ++j) {
        if (j != dead && new_counts[j] != counts[j]) {
            REQUIRE(donor == k);
            donor = j;
        }
    }
    REQUIRE(donor < k);

    // Both children get the half of the count of the donor.
    REQUIRE(new_counts[donor] == counts[donor] / 2);
    REQUIRE(new_counts[dead] == counts[donor] / 2);

    // The centroids of the children are the centroid of the donor, perturbed in the opposite ways.
    for (std::size_t t = 0; t < dim; ++t) {
        const auto sign = static_cast<TestType>(t % 2 == 0 ? 1 : -1);
        const auto expected_dead = centroids[donor, t] * (1 + sign * delta);
        const auto expected_donor = centroids[donor, t] * (1 - sign * delta);

        REQUIRE(new_sums[dead, t] / new_counts[dead] == Catch::Approx(expected_dead));
        REQUIRE(new_sums[donor, t] / new_counts[donor] == Catch::Approx(expected_donor));
    }

    // The other clusters are left as they were.
    for (std::size_t j = 0; j < k; ++j) {
        if (j == dead || j == donor) {
            continue;
        }
        REQUIRE(new_counts[j] == counts[j]);
        for (std::size_t t = 0; t < dim; ++t) {
            REQUIRE(new_sums[j, t] == centroids[j, t] * counts[j]);
        }
    }
}


TEMPLATE_TEST_CASE(
    "centroid_partition does not revive the live clusters", "[centroid_partition]", float, double
)
{
    const std::size_t dim = 4;
    const auto k = GENERATE(as<std::size_t>{}, 1, 3, 33);
    auto rng = make_random_number_generator();

    const auto centroids = make_simd_matrix<TestType>(k, dim, 1, 10, rng);
    const auto counts = make_simd_vector<TestType>(k, 10, 20, rng);

    ::centroid_partition::centroid_partition<TestType> clustering(k, dim);
    centroid_partition_accessor::set_clusters(clustering, counts, centroids);
    centroid_partition_accessor::revive_dead_clusters(clustering, rng);

    const auto& new_counts = centroid_partition_accessor::counts(clustering);
    const auto& new_sums = centroid_partition_accessor::sums(clustering);

    for (std::size_t j = 0; j < k; ++j) {
        REQUIRE(new_counts[j] == counts[j]);
        for (std::size_t t = 0; t < dim; ++t) {
            REQUIRE(new_sums[j, t] == centroids[j, t] * counts[j]);
        }
    }
}


TEMPLATE_TEST_CASE(
    "centroid_partition revives as many clusters as there are donors",
    "[centroid_partition]",
    float,
    double
)
{
    const auto k = GENERATE(as<std::size_t>{}, 2, 3, 10, 33, 100);
    const auto live_percent = GENERATE(as<std::size_t>{}, 1, 10, 50, 90, 99);
    const std::size_t dim = 3;
    auto rng = make_random_number_generator();

    // The share of the live clusters is rounded, and there is at least one live and one dead.
    const auto live = std::clamp<std::size_t>(k * live_percent / 100, 1, k - 1);

    // The counts of a live cluster, and of a donor and of the cluster revived by it after a split.
    const TestType live_count = 100;
    const TestType half_count = live_count / 2;

    // The first clusters are live and the others are empty.
    const auto centroids = make_simd_matrix<TestType>(k, dim, 1, 10, rng);
    detail::simd_vector<TestType> counts(k);

    counts = 0;
    std::fill(counts.data(), counts.data() + live, live_count);

    ::centroid_partition::centroid_partition<TestType> clustering(k, dim);
    centroid_partition_accessor::set_clusters(clustering, counts, centroids);
    centroid_partition_accessor::revive_dead_clusters(clustering, rng);

    // A donor is used once, so the number of the revivals is limited by the live clusters.
    const auto revived = std::min(k - live, live);

    const auto& new_counts = centroid_partition_accessor::counts(clustering);

    // The live clusters had the live count, and the dead ones had zero. The count of a donor is
    // halved, and a revived cluster gets the same half, so a cluster is in one of the states:
    //
    //   - live, the live count: it was not used as a donor, and it is untouched;
    //   - live, the half count: it was split, so it is a donor;
    //   - dead, the half count: it was revived by a donor;
    //   - dead, zero: it was not revived, since there were no donors left.
    //
    // Any other count, such as a quarter of a donor that is halved twice, is a failure.
    std::size_t split_donors = 0;
    std::size_t revived_clusters = 0;
    std::size_t empty_clusters = 0;
    for (std::size_t j = 0; j < k; ++j) {
        if (j < live) {
            REQUIRE((new_counts[j] == live_count || new_counts[j] == half_count));
            split_donors += new_counts[j] == half_count;
        } else {
            REQUIRE((new_counts[j] == 0 || new_counts[j] == half_count));
            revived_clusters += new_counts[j] == half_count;
            empty_clusters += new_counts[j] == 0;
        }
    }

    // Every donor is split once, and every revived cluster has a donor of its own.
    REQUIRE(revived_clusters == revived);
    REQUIRE(split_donors == revived);
    REQUIRE(empty_clusters == k - live - revived);
}


TEST_CASE(
    "centroid_partition draws the donors proportionally to the counts", "[centroid_partition]"
)
{
    const std::size_t k = 3;
    const std::size_t dim = 2;
    const std::size_t draws = 2000;
    auto rng = make_random_number_generator();

    const auto centroids = make_simd_matrix<float>(k, dim, 1, 10, rng);
    detail::simd_vector<float> counts(3);
    counts[0] = 90;
    counts[1] = 10;
    counts[2] = 0;

    ::centroid_partition::centroid_partition<float> clustering(k, dim);

    std::size_t num_divides = 0;
    for (std::size_t i = 0; i < draws; ++i) {
        centroid_partition_accessor::set_clusters(clustering, counts, centroids);

        centroid_partition_accessor::revive_dead_clusters(clustering, rng);

        // The donor has the half of its count, and the empty cluster has the same count.
        const auto& new_counts = centroid_partition_accessor::counts(clustering);
        num_divides += new_counts[0] == 45;
    }

    // The heavy cluster is the donor in 90% of the draws, the deviation of the share is 0.7%.
    const auto share = static_cast<double>(num_divides) / static_cast<double>(draws);
    REQUIRE(share > 0.85);
    REQUIRE(share < 0.95);
}
