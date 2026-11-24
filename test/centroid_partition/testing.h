// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#pragma once

#include <cstddef>
#include <random>

#include <catch2/catch_get_random_seed.hpp>

#include <centroid_partition/simd_math.h>


/// The random engine type used in tests.
using rng_type = std::mt19937_64;


/// Creates a random engine seeded with the seed of the Catch2 run, so that the data of a test is
/// reproduced by passing the same --rng-seed, no matter which other tests have run.
inline rng_type
make_random_number_generator()
{
    return rng_type(Catch::getSeed());
}


/// Creates a vector of random elements, uniformly distributed in [a, b).
///
/// The element type must be specified explicitly:
///
/// ```c++
/// auto v = make_simd_vector<float>(n, -1, 1, rng);
/// ```
///
/// \param n The number of elements.
/// \param a The lower bound of the elements.
/// \param b The upper bound of the elements.
/// \param rng The random number generator.
template <typename T>
centroid_partition::detail::simd_vector<T>
make_simd_vector(std::size_t n, T a, T b, rng_type& rng)
{
    std::uniform_real_distribution<T> dist(a, b);

    centroid_partition::detail::simd_vector<T> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = dist(rng);
    }
    return v;
}


/// Creates a vector of random elements, uniformly distributed in [a, b), with the random engine
/// of its own, which is created by \ref make_random_number_generator.
///
/// It is for the tests, which create a single vector. Every call starts the engine from the same
/// seed, so the vectors of two calls with the same size and bounds are equal, and the tests, which
/// need several different vectors, take a shared engine instead.
///
/// \param n The number of elements.
/// \param a The lower bound of the elements.
/// \param b The upper bound of the elements.
template <typename T>
centroid_partition::detail::simd_vector<T>
make_simd_vector(std::size_t n, T a, T b)
{
    auto rng = make_random_number_generator();
    return make_simd_vector<T>(n, a, b, rng);
}


/// Creates a matrix of random elements, uniformly distributed in [a, b).
///
/// \param rows The number of rows.
/// \param cols The number of columns.
/// \param a The lower bound of the elements.
/// \param b The upper bound of the elements.
/// \param rng The random number generator.
template <typename T>
centroid_partition::detail::simd_matrix<T>
make_simd_matrix(std::size_t rows, std::size_t cols, T a, T b, rng_type& rng)
{
    std::uniform_real_distribution<T> dist(a, b);

    centroid_partition::detail::simd_matrix<T> m(rows, cols);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            m[i, j] = dist(rng);
        }
    }
    return m;
}


/// Creates a matrix of random elements, uniformly distributed in [a, b), with the random engine
/// of its own, which is created by \ref make_random_number_generator.
///
/// It is for the tests, which create a single matrix. Every call starts the engine from the same
/// seed, so the matrices of two calls with the same shape and bounds are equal, and the tests,
/// which need several different matrices, take a shared engine instead.
///
/// \param rows The number of rows.
/// \param cols The number of columns.
/// \param a The lower bound of the elements.
/// \param b The upper bound of the elements.
template <typename T>
centroid_partition::detail::simd_matrix<T>
make_simd_matrix(std::size_t rows, std::size_t cols, T a, T b)
{
    auto rng = make_random_number_generator();
    return make_simd_matrix<T>(rows, cols, a, b, rng);
}


template <typename T>
centroid_partition::detail::simd_vector<T>
copy_simd_vector(const centroid_partition::detail::simd_vector<T>& v)
{
    centroid_partition::detail::simd_vector<T> copy(v.size());
    copy = v;
    return copy;
}


template <typename T>
centroid_partition::detail::simd_matrix<T>
copy_simd_matrix(const centroid_partition::detail::simd_matrix<T>& m)
{
    centroid_partition::detail::simd_matrix<T> copy(m.size0(), m.size1());
    copy = m;
    return copy;
}
