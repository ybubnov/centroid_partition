// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include <centroid_partition/simd_math.h>


namespace centroid_partition {
namespace detail {


/// The unsigned integer type of the same size as the floating-point type T. It is the type of the
/// index of a cluster, since the lanes of the index vectors of simd_search_nearest have the same
/// width as the lanes of the data.
///
/// The types of 4 and 8 bytes are supported, and the trait is incomplete for any other size.
template <typename T> struct integer_type;

template <typename T> requires std::floating_point<T> && (sizeof(T) == 4)
struct integer_type<T> {
    using type = std::uint32_t;
};

template <typename T> requires std::floating_point<T> && (sizeof(T) == 8)
struct integer_type<T> {
    using type = std::uint64_t;
};

template <typename T> using integer_type_t = typename integer_type<T>::type;


/// Assigns every point to the nearest centroid.
///
/// The score of a point x for the centroid c_j is ||c_j||^2 - 2 * x . c_j, and the lowest score
/// ranks first, which is the squared distance without the term ||x||^2 common to the centroids.
///
/// \param points The points, in the rows of the matrix of n x dim elements.
/// \param centers The centroids, in the rows of the matrix of k x dim elements.
/// \param bias The squared norms of the centroids, k elements.
/// \param out The indices of the nearest centroids, n elements, one for every point.
template <typename T>
void
simd_search_nearest(
    const simd_matrix<T>& points,
    const simd_matrix<T>& centers,
    const simd_vector<T>& bias,
    simd_vector<integer_type_t<T>>& out
);


} // namespace detail
} // namespace centroid_partition
