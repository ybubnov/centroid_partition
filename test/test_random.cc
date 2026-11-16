// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#include <cstddef>
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <centroid_partition/centroid_partition.h>


using namespace centroid_partition;


TEST_CASE("random_choose picks distinct ascending integers", "[random_choose]")
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    const auto k = GENERATE_COPY(as<std::size_t>{}, 0, 1, n / 2, n);
    const auto seed = static_cast<std::uint64_t>(GENERATE(1, 42));

    detail::random_choose chosen(n, k, seed);
    detail::random_choose same(n, k, seed);
    REQUIRE(chosen.size() == k);

    std::size_t previous = 0;
    for (std::size_t j = 0; j < k; ++j) {
        const auto x = chosen();
        REQUIRE(x < n);
        if (j > 0) {
            REQUIRE(x > previous);
        }
        previous = x;

        // The same seed gives the same choice.
        REQUIRE(same() == x);
    }
}


TEST_CASE("random_shuffle is a permutation", "[random_shuffle]")
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 2, 3, 16, 107, 1000));
    const auto seed = static_cast<std::uint64_t>(GENERATE(1, 42));

    detail::random_shuffle shuffle(n, seed);
    detail::random_shuffle same(n, seed);
    detail::random_shuffle other(n, seed + 1);
    REQUIRE(shuffle.size() == n);

    // Every element of [0, n) shows up exactly once.
    std::vector<bool> seen(n, false);
    bool differs = false;
    for (std::size_t i = 0; i < n; ++i) {
        const auto x = shuffle();
        REQUIRE(x < n);
        REQUIRE_FALSE(seen[x]);
        seen[x] = true;

        // The same seed gives the same shuffle, a different seed gives a different one.
        REQUIRE(same() == x);
        differs = differs || other() != x;
    }
    if (n >= 16) {
        REQUIRE(differs);
    }
}
