// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#include <catch2/catch_test_macros.hpp>

#include <centroid_partition/centroid_partition.h>


using namespace centroid_partition;


TEST_CASE("AddArrays adds two float arrays element-wise", "[add_arrays]")
{
    const size_t n = 10;
    float a[n], b[n], c[n];

    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i);
        b[i] = static_cast<float>(i * 2);
    }

    AddArrays(a, b, c, n);

    for (size_t i = 0; i < n; ++i) {
        REQUIRE(c[i] == a[i] + b[i]);
    }
}
