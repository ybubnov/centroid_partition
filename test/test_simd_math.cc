// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#include <cstddef>
#include <vector>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <centroid_partition/centroid_partition.h>


using namespace centroid_partition;


TEMPLATE_TEST_CASE("simd_vector subtract", "[simd_vector]", float, double)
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


TEMPLATE_TEST_CASE("simd_vector multiply", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    detail::simd_vector<TestType> a(n), b(n);

    for (std::size_t i = 0; i < n; ++i) {
        a[i] = static_cast<TestType>(i + 1);
        b[i] = static_cast<TestType>(i) - static_cast<TestType>(3);
    }

    auto c = a * b;

    REQUIRE(c.size() == n);
    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(c[i] == a[i] * b[i]);
    }
}


TEMPLATE_TEST_CASE("simd_vector in-place add", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    detail::simd_vector<TestType> a(n), b(n);

    for (std::size_t i = 0; i < n; ++i) {
        a[i] = static_cast<TestType>(i + 1);
        b[i] = static_cast<TestType>(i * 3) - static_cast<TestType>(5);
    }

    auto& result = (a += b);

    REQUIRE(&result == &a);
    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(a[i] == static_cast<TestType>(i + 1) + b[i]);
        // The right-hand side stays untouched.
        REQUIRE(b[i] == static_cast<TestType>(i * 3) - static_cast<TestType>(5));
    }
}


TEMPLATE_TEST_CASE("simd_vector in-place scalar multiply", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    const auto factor = static_cast<TestType>(-2.5);

    detail::simd_vector<TestType> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = static_cast<TestType>(i + 1);
    }

    v *= factor;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(v[i] == static_cast<TestType>(i + 1) * factor);
    }
}


TEMPLATE_TEST_CASE("simd_vector fill", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    detail::simd_vector<TestType> v(n);

    for (std::size_t i = 0; i < n; ++i) {
        v[i] = static_cast<TestType>(i + 1);
    }

    const auto value = static_cast<TestType>(7.5);
    v = value;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(v[i] == value);
    }
}


TEMPLATE_TEST_CASE("simd_vector copy", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    detail::simd_vector<TestType> src(n), dst(n);

    for (std::size_t i = 0; i < n; ++i) {
        src[i] = static_cast<TestType>(i + 1);
    }

    dst = static_cast<TestType>(-1);
    dst = src;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(dst[i] == src[i]);
    }

    src[0] = static_cast<TestType>(100);
    REQUIRE(dst[0] == static_cast<TestType>(1));
}


TEMPLATE_TEST_CASE("simd_vector copy writes through a view", "[simd_vector]", float, double)
{
    const std::size_t n = 37;
    std::vector<TestType> buffer(n, TestType(0));
    detail::simd_vector<TestType> view(buffer.data(), n);
    detail::simd_vector<TestType> a(n), b(n);

    for (std::size_t i = 0; i < n; ++i) {
        a[i] = static_cast<TestType>(i * 3);
        b[i] = static_cast<TestType>(i);
    }

    // Assigning a temporary must fill the view's buffer instead of rebinding the view.
    view = a - b;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(buffer[i] == static_cast<TestType>(i * 2));
    }
}


TEMPLATE_TEST_CASE("simd_vector in-place square", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    const auto shift = static_cast<TestType>(n / 2);

    detail::simd_vector<TestType> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = static_cast<TestType>(i) - shift;
    }

    v.square_();

    for (std::size_t i = 0; i < n; ++i) {
        const auto x = static_cast<TestType>(i) - shift;
        REQUIRE(v[i] == x * x);
    }
}
