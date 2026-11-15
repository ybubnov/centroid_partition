// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#include <cstddef>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <centroid_partition/centroid_partition.h>


using namespace centroid_partition;


TEMPLATE_TEST_CASE("simd_vector subtracts element-wise", "[simd_vector]", float, double)
{
    const std::size_t n = 107;
    detail::simd_vector<TestType> a(n), b(n);

    for (std::size_t i = 0; i < n; ++i) {
        a[i] = static_cast<TestType>(i * 3);
        b[i] = static_cast<TestType>(i);
    }

    auto c = a - b;

    REQUIRE(c.size() == n);
    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(c[i] == a[i] - b[i]);
    }
}
