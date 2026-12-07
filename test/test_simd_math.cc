// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#include <algorithm>
#include <cstddef>
#include <mutex>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_adapters.hpp>
#include <catch2/generators/catch_generators_random.hpp>

#include <centroid_partition/simd_math.h>
#include <centroid_partition/testing.h>


using namespace centroid_partition;


TEMPLATE_TEST_CASE("simd_vector fill", "[simd_vector]", float, double)
{
    const auto n = GENERATE(as<std::size_t>{}, 1, 3, 16, 107);

    auto v = make_simd_vector<TestType>(n, -100, 100);
    auto value = GENERATE_COPY(take(1, random<TestType>(-10, 10)));

    v = value;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(v[i] == value);
    }
}


TEMPLATE_TEST_CASE("simd_vector copy", "[simd_vector]", float, double)
{
    const auto n = GENERATE(as<std::size_t>{}, 1, 3, 16, 107);

    const auto src = make_simd_vector<TestType>(n, -100, 100);

    detail::simd_vector<TestType> dst(n);
    dst = static_cast<TestType>(-1);
    dst = src;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(dst[i] == src[i]);
    }
}


TEMPLATE_TEST_CASE("simd_vector copy write-through", "[simd_vector]", float, double)
{
    const auto n = GENERATE(as<std::size_t>{}, 1, 3, 16, 107);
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
    const auto n = GENERATE(as<std::size_t>{}, 1, 3, 16, 107);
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
    const auto n = GENERATE(as<std::size_t>{}, 1, 3, 16, 107);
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
    const auto n = GENERATE(as<std::size_t>{}, 1, 3, 16, 107);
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
    const auto n = GENERATE(as<std::size_t>{}, 1, 3, 16, 107);
    const auto factor = static_cast<TestType>(-2.5);

    auto v = make_simd_vector<TestType>(n, -100, 100);
    const auto v_before = copy_simd_vector(v);

    v *= factor;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(v[i] == v_before[i] * factor);
    }
}


TEMPLATE_TEST_CASE("simd_vector in-place scalar divide", "[simd_vector]", float, double)
{
    const auto n = GENERATE(as<std::size_t>{}, 1, 3, 16, 107);
    const auto d = GENERATE(take(1, random<TestType>(1, 10)));

    auto v = make_simd_vector<TestType>(n, -100, 100);
    const auto v_before = copy_simd_vector(v);

    v /= d;

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(v[i] == v_before[i] / d);
    }
}


TEMPLATE_TEST_CASE("simd_matrix dot product", "[simd_matrix]", float, double)
{
    const auto rows = GENERATE(as<std::size_t>{}, 1, 3, 16);
    const auto cols = GENERATE(as<std::size_t>{}, 1, 3, 16, 107);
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
    const auto rows = GENERATE(as<std::size_t>{}, 1, 3, 16);
    const auto cols = GENERATE(as<std::size_t>{}, 1, 3, 16, 107);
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
    const auto rows = GENERATE(as<std::size_t>{}, 1, 3, 16);
    const auto cols = GENERATE(as<std::size_t>{}, 1, 3, 16, 107);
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
    const auto n = GENERATE(as<std::size_t>{}, 1, 3, 16, 107);

    auto v = make_simd_vector<TestType>(n, -100, 100);
    const auto v_before = copy_simd_vector(v);

    v.square_();

    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(v[i] == v_before[i] * v_before[i]);
    }
}


TEST_CASE("simd_vector narrow", "[simd_vector]")
{
    detail::simd_vector<float> vector(10);
    for (std::size_t i = 0; i < 10; ++i) {
        vector[i] = static_cast<float>(i);
    }

    // The length is cut to the elements, which are left.
    auto tail = vector.narrow(8, 20);
    REQUIRE(tail.size() == 2);
    REQUIRE(tail.data() == vector.data() + 8);

    // The view writes through, and the constant view reads the same elements.
    auto middle = vector.narrow(5, 3);
    REQUIRE(middle.size() == 3);
    middle = vector.narrow(0, 3);
    REQUIRE(vector[4] == 4.0f);
    REQUIRE(vector[5] == 0.0f);
    REQUIRE(vector[6] == 1.0f);
    REQUIRE(vector[7] == 2.0f);
    REQUIRE(vector[8] == 8.0f);

    const auto& constant = vector;
    const auto view = constant.narrow(6, 3);
    REQUIRE(view.size() == 3);
    REQUIRE(view[0] == vector[6]);
}


TEST_CASE("simd_matrix narrow", "[simd_matrix]")
{
    detail::simd_matrix<float> matrix(10, 16);
    auto minor = matrix.narrow(8, 20);

    REQUIRE(minor.size0() == 2);
    REQUIRE(minor.size1() == 16);
}


TEST_CASE("simd_matrix for_each_block visits every row once", "[simd_matrix]")
{
    const auto rows = GENERATE(as<std::size_t>{}, 1, 5, 32, 107);
    const auto block = GENERATE(as<std::size_t>{}, 1, 4, 32, 200);
    const auto cols = GENERATE(as<std::size_t>{}, 1, 3, 16);

    const auto m = make_simd_matrix<float>(rows, cols, -10, 10);

    // What the function has been called with for a block, the elements are not looked at.
    struct block_record {
        std::size_t start;
        const float* data;
        std::size_t size0;
        std::size_t size1;
    };

    // The blocks are executed in parallel, so the mutex guards both the visits of the rows and the
    // records of the blocks. Nothing is asserted in the function itself.
    std::vector<int> visits(rows, 0);
    std::vector<block_record> blocks;
    std::mutex mutex;

    m.for_each_block(block, [&](std::size_t start, const detail::simd_matrix<float>& view) {
        const std::scoped_lock lock(mutex);

        for (std::size_t r = 0; r < view.size0(); ++r) {
            // A block, which is too long, is reported by its size, and it is not an overflow.
            if (start + r < rows) {
                visits[start + r] += 1;
            }
        }

        blocks.push_back({start, view.data(), view.size0(), view.size1()});
    });

    for (const auto visit : visits) {
        REQUIRE(visit == 1);
    }

    // The matrix is split into the blocks of the same size, and the last one has the rest.
    REQUIRE(blocks.size() == (rows + block - 1) / block);

    for (const auto& record : blocks) {
        REQUIRE(record.start % block == 0);
        REQUIRE(record.start < rows);

        // The view of a block starts at the offset of its first row in the matrix.
        REQUIRE(record.data == m.data() + record.start * cols);
        REQUIRE(record.size0 == std::min(block, rows - record.start));
        REQUIRE(record.size1 == cols);
    }
}


TEMPLATE_TEST_CASE("simd_matrix copy assignment", "[simd_matrix]", float, double)
{
    const auto rows = GENERATE(as<std::size_t>{}, 1, 3, 16);
    const auto cols = GENERATE(as<std::size_t>{}, 1, 3, 16, 107);

    auto src = make_simd_matrix<TestType>(rows, cols, -10, 10);
    detail::simd_matrix<TestType> dst(rows, cols);

    dst = TestType(-1);
    dst = src;

    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            REQUIRE(dst[i, j] == src[i, j]);
        }
    }

    // The values are copied, the storage is not shared.
    const auto first = src[0, 0];
    src[0, 0] = TestType(100);
    REQUIRE(dst[0, 0] == first);

    // Assigning to a view writes through to the buffer of the view.
    std::vector<TestType> buffer(rows * cols, TestType(0));
    detail::simd_matrix<TestType> view(buffer.data(), rows, cols);
    view = src;

    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            REQUIRE(buffer[i * cols + j] == src[i, j]);
        }
    }
}
