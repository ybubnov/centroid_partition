// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_adapters.hpp>
#include <catch2/generators/catch_generators_random.hpp>

#include <centroid_partition/centroid_partition.h>


using namespace centroid_partition;


namespace {


template <typename T>
detail::simd_vector<T>
make_simd_vector(const std::vector<T>& values)
{
    detail::simd_vector<T> vec(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        vec[i] = values[i];
    }
    return vec;
}


} // namespace


TEMPLATE_TEST_CASE("simd_vector fill", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    const auto vs = GENERATE_COPY(take(1, chunk(n, random<TestType>(-100, 100))));

    auto v = make_simd_vector(vs);
    auto value = GENERATE_COPY(take(1, random<TestType>(-10, 10)));

    v = value;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(v[i] == value);
    }
}


TEMPLATE_TEST_CASE("simd_vector copy", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    const auto vs = GENERATE_COPY(take(1, chunk(n, random<TestType>(-100, 100))));

    detail::simd_vector<TestType> dst(n);
    dst = static_cast<TestType>(-1);
    dst = make_simd_vector(vs);

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(dst[i] == vs[i]);
    }
}


TEMPLATE_TEST_CASE("simd_vector copy write-through", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));

    std::vector<TestType> buffer(n, TestType(0));
    detail::simd_vector<TestType> view(buffer.data(), n);

    const auto xs = GENERATE_COPY(take(1, chunk(n, random<TestType>(-100, 100))));
    const auto ys = GENERATE_COPY(take(1, chunk(n, random<TestType>(-100, 100))));

    auto a = make_simd_vector(xs);
    auto b = make_simd_vector(ys);

    // Assigning a temporary must fill the view's buffer instead of rebinding the view.
    view = a - b;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(buffer[i] == xs[i] - ys[i]);
    }
}


TEMPLATE_TEST_CASE("simd_vector subtract", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    const auto xs = GENERATE_COPY(take(1, chunk(n, random<TestType>(-100, 100))));
    const auto ys = GENERATE_COPY(take(1, chunk(n, random<TestType>(-100, 100))));

    auto a = make_simd_vector(xs);
    auto b = make_simd_vector(ys);

    auto c = a - b;

    REQUIRE(c.size() == n);
    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(c[i] == xs[i] - ys[i]);
    }
}


TEMPLATE_TEST_CASE("simd_vector multiply", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    const auto xs = GENERATE_COPY(take(1, chunk(n, random<TestType>(-100, 100))));
    const auto ys = GENERATE_COPY(take(1, chunk(n, random<TestType>(-100, 100))));

    auto a = make_simd_vector(xs);
    auto b = make_simd_vector(ys);

    auto c = a * b;

    REQUIRE(c.size() == n);
    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(c[i] == xs[i] * ys[i]);
    }
}


TEMPLATE_TEST_CASE("simd_vector in-place add", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    const auto xs = GENERATE_COPY(take(1, chunk(n, random<TestType>(-100, 100))));
    const auto ys = GENERATE_COPY(take(1, chunk(n, random<TestType>(-100, 100))));

    auto a = make_simd_vector(xs);
    auto b = make_simd_vector(ys);

    a += b;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(a[i] == xs[i] + ys[i]);
        REQUIRE(b[i] == ys[i]);
    }
}


TEMPLATE_TEST_CASE("simd_vector in-place scalar multiply", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    const auto xs = GENERATE_COPY(take(1, chunk(n, random<TestType>(-100, 100))));
    const auto factor = static_cast<TestType>(-2.5);

    auto v = make_simd_vector(xs);

    v *= factor;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(v[i] == xs[i] * factor);
    }
}


TEMPLATE_TEST_CASE("simd_div divides element-wise", "[simd_div]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    const auto xs = GENERATE_COPY(take(1, chunk(n, random<TestType>(-100, 100))));
    // The divisors stay away from zero.
    const auto ys = GENERATE_COPY(take(1, chunk(n, random<TestType>(1, 100))));

    std::vector<TestType> out(n);
    detail::simd_div(xs.data(), ys.data(), out.data(), n);

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(out[i] == xs[i] / ys[i]);
    }

    // The output may be the first input.
    auto in_place = xs;
    detail::simd_div(in_place.data(), ys.data(), in_place.data(), n);

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(in_place[i] == xs[i] / ys[i]);
    }
}


TEMPLATE_TEST_CASE("simd_matrix row-wise dot product", "[simd_matrix]", float, double)
{
    const auto rows = static_cast<std::size_t>(GENERATE(1, 3, 16));
    const auto cols = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    const auto xs = GENERATE_COPY(take(1, chunk(rows * cols, random<TestType>(-10, 10))));
    const auto ys = GENERATE_COPY(take(1, chunk(rows * cols, random<TestType>(-10, 10))));
    const double epsilon = std::is_same_v<TestType, float> ? 1e-4 : 1e-10;

    detail::simd_matrix<TestType> a(rows, cols), b(rows, cols);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            a[i, j] = xs[i * cols + j];
            b[i, j] = ys[i * cols + j];
        }
    }

    auto dots = a.dot(b);

    REQUIRE(dots.size() == rows);
    for (std::size_t i = 0; i < rows; ++i) {
        // The terms can cancel, so the tolerance is relative to the sum of their magnitudes.
        TestType expected = 0;
        TestType scale = 0;
        TestType expected_norm = 0;
        for (std::size_t j = 0; j < cols; ++j) {
            const auto x = xs[i * cols + j];
            const auto y = ys[i * cols + j];
            expected += x * y;
            scale += std::abs(x * y);
            expected_norm += x * x;
        }

        REQUIRE(dots[i] == Catch::Approx(expected).epsilon(0).margin(epsilon * scale));
    }
}


TEMPLATE_TEST_CASE("simd_vector in-place square", "[simd_vector]", float, double)
{
    const auto n = static_cast<std::size_t>(GENERATE(1, 3, 16, 107));
    const auto xs = GENERATE_COPY(take(1, chunk(n, random<TestType>(-100, 100))));

    auto v = make_simd_vector(xs);

    v.square_();

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(v[i] == xs[i] * xs[i]);
    }
}


TEST_CASE("simd_matrix narrow", "[simd_matrix]")
{
    detail::simd_matrix<float> matrix(10, 16);
    auto minor = matrix.narrow(8, 20);

    REQUIRE(minor.size0() == 2);
    REQUIRE(minor.size1() == 16);
}
