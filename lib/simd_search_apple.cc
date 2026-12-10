// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "simd_search_apple.cc"
#define ACCELERATE_NEW_LAPACK

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

// clang-format off
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#include <hwy/foreach_target.h>
#include <hwy/highway.h>
#include <hwy/contrib/thread_pool/topology.h>
// clang-format on

#include <centroid_partition/simd_search.h>
#include <hwy_reduce-inl.h>


HWY_BEFORE_NAMESPACE();
namespace centroid_partition {
namespace HWY_NAMESPACE {


namespace hn = hwy::HWY_NAMESPACE;


// The product of the row-major matrices C = alpha * A * B^T + beta * C, where A is of m x k
// elements, B is of n x k elements, and C is of m x n elements. The matrices are contiguous,
// so the rows of A and B are k elements apart, and the rows of C are n elements apart.
//
// The overloads route the call to the BLAS routine of the type of the elements, and convert the
// sizes to the integers of the interface.
inline void
gemm(
    float alpha,
    const detail::simd_matrix<float>& a,
    const detail::simd_matrix<float>& b,
    float beta,
    detail::simd_matrix<float>& c
)
{
    const int m = int(a.size0()), n = int(b.size0()), k = int(a.size1());
    // clang-format off
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, alpha, a.data(), k, b.data(), k, beta, c.data(), n);
    // clang-format on
}


inline void
gemm(
    double alpha,
    const detail::simd_matrix<double>& a,
    const detail::simd_matrix<double>& b,
    double beta,
    detail::simd_matrix<double>& c
)
{
    const int m = int(a.size0()), n = int(b.size0()), k = int(a.size1());
    // clang-format off
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, alpha, a.data(), k, b.data(), k, beta, c.data(), n);
    // clang-format on
}

// The size of the matrix of scores of a thread in bytes: a quarter of the L2
// cache of a core (the share of a core, when the cache is shared), so that the
// matrix stays in the cache, and there is room left for the points and the
// centroids of the matrix multiplication. The size is zero, when the size of
// the cache is unknown.
inline std::size_t
level2_cache_size()
{
    static const std::size_t bytes = [] {
        const hwy::Cache* caches = hwy::DataCaches();
        return caches != nullptr ? (std::size_t(caches[2].size_kib) * 1024) >> 2 : 0uz;
    }();
    return bytes;
}

// The nearest centroid of every point by the matrix multiplication. The scores of the points and
// a block of centroids are the matrix
//
//     S = bias - 2 * X * C^T,
//
// which is initialized with the bias, so that the multiplication adds the rest to it, and the best
// scores of the points are merged from it: the lowest score of a row is the nearest centroid of
// the block, and it replaces the best one only if it is lower, so that the first of the centroids
// with equal scores is kept.
//
// The points are one block of the caller, and the blocks of centroids are as long as the matrix
// of scores fits in a quarter of the L2 cache (see level2_cache_size), so that it stays in the
// cache.
//
// The centroids are the rows of a row-major matrix of k rows.
template <typename T>
void
SearchNearest(
    const detail::simd_matrix<T>& points,
    const detail::simd_matrix<T>& centroids,
    const detail::simd_vector<T>& bias,
    detail::simd_vector<detail::integer_type_t<T>>& out
)
{
    using index_t = detail::integer_type_t<T>;

    assert(points.size1() == centroids.size1());
    assert(bias.size() == centroids.size0());
    assert(out.size() == points.size0());

    const std::size_t m = points.size0();
    const std::size_t k = centroids.size0();
    if (m == 0 || k == 0) {
        return;
    }

    // The most centroids, whose matrix of scores fits in the tile. The tile has
    // room for m + 1 scores at least, which is a single centroid (when the size
    // of the cache is unknown).
    const std::size_t min_blocks = m + 1;
    const std::size_t num_blocks = std::max(min_blocks, level2_cache_size() / sizeof(T));
    const std::size_t centroids_per_block = num_blocks / m;

    // The buffers are large, so every thread has its own, which it allocates
    // once. They only grow.
    thread_local std::vector<T> scores;
    thread_local std::vector<T> best_score;
    if (scores.size() < m * centroids_per_block) {
        scores.resize(m * centroids_per_block);
    }

    // The best scores of the points and the indices of the centroids, which have
    // them: the indices are the output.
    best_score.assign(m, std::numeric_limits<T>::infinity());
    std::fill_n(out.data(), m, index_t(0));

    const hn::ScalableTag<T> d;

    for (std::size_t start = 0; start < k; start += centroids_per_block) {
        const auto centroids_block = centroids.narrow(start, centroids_per_block);
        const std::size_t length = centroids_block.size0();

        detail::simd_matrix<T> product(scores.data(), m, length);
        for (std::size_t i = 0; i < m; ++i) {
            product[i] = bias.narrow(start, length);
        }

        // The matrix of the centroids is multiplied transposed: its rows are the
        // columns of the product.
        gemm(T(-2), points, centroids_block, T(1), product);

        for (std::size_t i = 0; i < m; ++i) {
            T score;
            const std::size_t j = ReduceArgMin(d, product[i].data(), length, score);

            if (score < best_score[i]) {
                best_score[i] = score;
                out[i] = index_t(start + j);
            }
        }
    }
}

} // namespace HWY_NAMESPACE
} // namespace centroid_partition
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace centroid_partition {
namespace detail {

template <typename T>
void
simd_search_nearest(
    const simd_matrix<T>& points,
    const simd_matrix<T>& centroids,
    const simd_vector<T>& bias,
    simd_vector<integer_type_t<T>>& out
)
{
#if !defined(__APPLE__)
    // The caller searches the blocks of points in parallel, so a multiplication has one thread.
    static const bool single_threaded = (openblas_set_num_threads(1), true);
    static_cast<void>(single_threaded);
#endif
    HWY_EXPORT_T(dispatch_search_nearest, SearchNearest<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_search_nearest)(points, centroids, bias, out);
}

// clang-format off
template void
simd_search_nearest<float>(
    const simd_matrix<float>&,
    const simd_matrix<float>&,
    const simd_vector<float>&,
    simd_vector<std::uint32_t>&
);
template void
simd_search_nearest<double>(
    const simd_matrix<double>&,
    const simd_matrix<double>&,
    const simd_vector<double>&,
    simd_vector<std::uint64_t>&
);
// clang-format on


} // namespace detail
} // namespace centroid_partition

#endif // HWY_ONCE
