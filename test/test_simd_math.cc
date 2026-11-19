// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#include <cstddef>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_adapters.hpp>
#include <catch2/generators/catch_generators_random.hpp>

#include <centroid_partition/centroid_partition.h>
#include <centroid_partition/testing.h>


using namespace centroid_partition;


TEMPLATE_TEST_CASE("simd_vector fill", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    auto rng = make_random_number_generator();

    auto v = make_simd_vector<TestType>(n, -100, 100, rng);
    auto value = GENERATE_COPY(take(1, random<TestType>(-10, 10)));

    v = value;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(v[i] == value);
    }
}


TEMPLATE_TEST_CASE("simd_vector copy", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    auto rng = make_random_number_generator();

    const auto src = make_simd_vector<TestType>(n, -100, 100, rng);

    detail::simd_vector<TestType> dst(n);
    dst = static_cast<TestType>(-1);
    dst = src;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(dst[i] == src[i]);
    }
}


TEMPLATE_TEST_CASE("simd_vector copy write-through", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    auto rng = make_random_number_generator();

    std::vector<TestType> buffer(n, TestType(0));
    detail::simd_vector<TestType> view(buffer.data(), n);

    auto a = make_simd_vector<TestType>(n, -100, 100, rng);
    auto b = make_simd_vector<TestType>(n, -100, 100, rng);

    // Assigning a temporary must fill the view's buffer instead of rebinding the view.
    view = a - b;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(buffer[i] == a[i] - b[i]);
    }
}


TEMPLATE_TEST_CASE("simd_vector subtract", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    auto rng = make_random_number_generator();

    auto a = make_simd_vector<TestType>(n, -100, 100, rng);
    auto b = make_simd_vector<TestType>(n, -100, 100, rng);

    auto c = a - b;

    REQUIRE(c.size() == n);
    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(c[i] == a[i] - b[i]);
    }
}


TEMPLATE_TEST_CASE("simd_vector multiply", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    auto rng = make_random_number_generator();

    auto a = make_simd_vector<TestType>(n, -100, 100, rng);
    auto b = make_simd_vector<TestType>(n, -100, 100, rng);

    auto c = a * b;

    REQUIRE(c.size() == n);
    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(c[i] == a[i] * b[i]);
    }
}


TEMPLATE_TEST_CASE("simd_vector in-place add", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    auto rng = make_random_number_generator();

    auto a = make_simd_vector<TestType>(n, -100, 100, rng);
    auto b = make_simd_vector<TestType>(n, -100, 100, rng);
    const auto a_before = copy_simd_vector(a);
    const auto b_before = copy_simd_vector(b);

    a += b;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(a[i] == a_before[i] + b_before[i]);
        REQUIRE(b[i] == b_before[i]);
    }
}


TEMPLATE_TEST_CASE("simd_vector in-place scalar multiply", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    const auto factor = static_cast<TestType>(-2.5);
    auto rng = make_random_number_generator();

    auto v = make_simd_vector<TestType>(n, -100, 100, rng);
    const auto v_before = copy_simd_vector(v);

    v *= factor;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(v[i] == v_before[i] * factor);
    }
}


TEMPLATE_TEST_CASE("simd_matrix dot product", "[simd_matrix]", float, double)
{
    const auto rows = static_cast<std::size_t>(GENERATE(1, 3, 16));
    const auto cols = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    auto rng = make_random_number_generator();

    // The data is positive, so the terms cannot cancel and the default tolerance is enough.
    auto a = make_simd_matrix<TestType>(rows, cols, 1, 10, rng);
    auto b = make_simd_matrix<TestType>(rows, cols, 1, 10, rng);

    detail::simd_vector<TestType> dots(rows);
    detail::simd_matrix<TestType>::dot(a, b, dots);

    for (std::size_t i = 0; i < rows; ++i) {
        TestType expected = 0;
        for (std::size_t j = 0; j < cols; ++j) {
            expected += a[i, j] * b[i, j];
        }

        REQUIRE(dots[i] == Catch::Approx(expected));
    }
}


TEMPLATE_TEST_CASE("simd_matrix in-place division by a vector", "[simd_matrix]", float, double)
{
    const auto rows = static_cast<std::size_t>(GENERATE(1, 3, 16));
    const auto cols = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    auto rng = make_random_number_generator();

    auto m = make_simd_matrix<TestType>(rows, cols, -100, 100, rng);
    // The divisors stay away from zero.
    const auto d = make_simd_vector<TestType>(rows, 1, 100, rng);
    const auto m_before = copy_simd_matrix(m);

    m /= d;

    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            REQUIRE(m[i, j] == m_before[i, j] / d[i]);
        }
    }
}


TEMPLATE_TEST_CASE("simd_matrix in-place scaled-add", "[simd_matrix]", float, double)
{
    const auto rows = static_cast<std::size_t>(GENERATE(1, 3, 16));
    const auto cols = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    const auto alpha = GENERATE(take(1, random<TestType>(1, 10)));
    auto rng = make_random_number_generator();

    // The data is positive, so the terms cannot cancel and the default tolerance is enough.
    auto m = make_simd_matrix<TestType>(rows, cols, 1, 10, rng);
    const auto b = make_simd_matrix<TestType>(rows, cols, 1, 10, rng);
    const auto m_before = copy_simd_matrix(m);

    // The matrix gets m += alpha * b.
    m.add_(b, alpha);

    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            const auto expected = m_before[i, j] + alpha * b[i, j];

            REQUIRE(m[i, j] == Catch::Approx(expected));
        }
    }
}


TEMPLATE_TEST_CASE("simd_vector in-place square", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    auto rng = make_random_number_generator();

    auto v = make_simd_vector<TestType>(n, -100, 100, rng);
    const auto v_before = copy_simd_vector(v);

    v.square_();

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(v[i] == v_before[i] * v_before[i]);
    }
}


TEST_CASE("simd_matrix narrow", "[simd_matrix]")
{
    detail::simd_matrix<float> matrix(10, 16);
    auto minor = matrix.narrow(8, 20);

    REQUIRE(minor.size0() == 2);
    REQUIRE(minor.size1() == 16);
}
