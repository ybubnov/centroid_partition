// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#if defined(__APPLE__)

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "simd_search_apple.cc"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

// clang-format off
#include <hwy/foreach_target.h>
#include <hwy/highway.h>
// clang-format on

#include <centroid_partition/simd_search.h>
#include <hwy_reduce-inl.h>


HWY_BEFORE_NAMESPACE();
namespace centroid_partition {
namespace HWY_NAMESPACE {


namespace hn = hwy::HWY_NAMESPACE;


// Merges the scores of a block of centroids into the best scores of the points. The scores are
// the rows of the row-major matrix of \p m x \p length elements, and the centroid of a column j
// has the index first + j. The best score and the index of a point are replaced only by a lower
// score, so that the first of the centroids with equal scores is kept.
template <typename T>
void
MergeRowsArgMin(
    const T* HWY_RESTRICT scores,
    std::size_t m,
    std::size_t length,
    std::size_t first,
    T* HWY_RESTRICT best_score,
    detail::integer_type_t<T>* HWY_RESTRICT best_index
)
{
    using index_t = detail::integer_type_t<T>;

    const hn::ScalableTag<T> d;
    const hn::RebindToSigned<decltype(d)> di;
    using TI = hn::TFromD<decltype(di)>;

    const std::size_t lanes = hn::Lanes(d);
    const auto step = hn::Set(di, TI(lanes));
    const auto infinity = hn::Set(d, std::numeric_limits<T>::infinity());

    for (std::size_t i = 0; i < m; ++i) {
        const T* row = scores + i * length;

        auto lowest = infinity;
        auto lowest_index = hn::Zero(di);
        auto ids = hn::Iota(di, TI(first));

        std::size_t j = 0;
        for (; j + lanes <= length; j += lanes) {
            MergeArgMin(hn::LoadU(d, row + j), ids, lowest, lowest_index);
            ids = hn::Add(ids, step);
        }

        T score = hn::GetLane(hn::MinOfLanes(d, lowest));
        auto index = index_t(ReduceArgMin(lowest, lowest_index));

        // The scores after the last full vector.
        for (; j < length; ++j) {
            if (row[j] < score) {
                score = row[j];
                index = index_t(first + j);
            }
        }

        if (score < best_score[i]) {
            best_score[i] = score;
            best_index[i] = index;
        }
    }
}


} // namespace HWY_NAMESPACE
} // namespace centroid_partition
HWY_AFTER_NAMESPACE();


#if HWY_ONCE

// The interface of the framework, which is not deprecated.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <hwy/contrib/thread_pool/topology.h>


namespace centroid_partition {
namespace detail {


namespace {

// The product of the row-major matrices C = alpha * A * B^T + beta * C, where A is of m x k
// elements, B is of n x k elements, and C is of m x n elements. The matrices are contiguous, so the
// rows of A and B are k elements apart, and the rows of C are n elements apart. The overloads route
// the call to the BLAS routine of the type of the elements, and convert the sizes to the integers
// of the interface.
// clang-format off
inline void
gemm(float alpha, const simd_matrix<float>& a, const simd_matrix<float>& b, float beta, simd_matrix<float>& c)
{
    const int m = int(a.size0()), n = int(b.size0()), k = int(a.size1());
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, alpha, a.data(), k, b.data(), k, beta, c.data(), n);
}


inline void
gemm(double alpha, const simd_matrix<double>& a, const simd_matrix<double>& b, double beta, simd_matrix<double>& c)
{
    const int m = int(a.size0()), n = int(b.size0()), k = int(a.size1());
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, alpha, a.data(), k, b.data(), k, beta, c.data(), n);
}
// clang-format on


// The size of the matrix of scores of a thread in bytes: a quarter of the L2 cache of a core (the
// share of a core, when the cache is shared), so that the matrix stays in the cache, and there is
// room left for the points and the centroids of the matrix multiplication. The size is zero, when
// the size of the cache is unknown.
inline std::size_t
level2_cache_size()
{
    static const std::size_t bytes = [] {
        const hwy::Cache* caches = hwy::DataCaches();
        return caches != nullptr ? (std::size_t(caches[2].size_kib) * 1024) >> 2 : 0uz;
    }();
    return bytes;
}

} // namespace


// The nearest centroid of every point by the matrix multiplication. The scores of the points and a
// block of centroids are the matrix
//
//     S = bias - 2 * X * C^T,
//
// which is initialized with the bias, so that the multiplication adds the rest to it, and
// the best scores of the points are merged from it.
//
// The points are one block of the caller, and the blocks of centroids are as long as the matrix of
// scores fits in a quarter of the L2 cache (see level2_cache_size), so that it stays in the cache.
//
// The centroids are the rows of a row-major matrix of k rows.
template <typename T>
void
simd_search_nearest(
    const simd_matrix<T>& points,
    const simd_matrix<T>& centroids,
    const simd_vector<T>& bias,
    simd_vector<integer_type_t<T>>& out
)
{
    using index_t = integer_type_t<T>;

    assert(points.size1() == centroids.size1());
    assert(bias.size() == centroids.size0());
    assert(out.size() == points.size0());

    const std::size_t m = points.size0();
    const std::size_t dim = points.size1();
    const std::size_t k = centroids.size0();
    if (m == 0 || k == 0) {
        return;
    }

    // The most centroids, whose matrix of scores fits in the tile. The tile has room for m + 1
    // scores at least, which is a single centroid (when the size of the cache is unknown).
    const std::size_t min_blocks = m + 1;
    const std::size_t num_blocks = std::max(min_blocks, level2_cache_size() / sizeof(T));
    const std::size_t centroids_per_block = num_blocks / m;

    // The buffers are large, so every thread has its own, which it allocates once. They only grow.
    thread_local std::vector<T> scores;
    thread_local std::vector<T> best_score;
    if (scores.size() < m * centroids_per_block) {
        scores.resize(m * centroids_per_block);
    }

    // The best scores of the points and the indices of the centroids, which have them: the
    // indices are the output.
    best_score.assign(m, std::numeric_limits<T>::infinity());
    std::fill_n(out.data(), m, index_t(0));

    HWY_EXPORT_T(dispatch_merge_rows_argmin, MergeRowsArgMin<T>);

    for (std::size_t start = 0; start < k; start += centroids_per_block) {
        const auto centroids_block = centroids.narrow(start, centroids_per_block);
        const std::size_t length = centroids_block.size0();

        simd_matrix<T> product(scores.data(), m, length);
        for (std::size_t i = 0; i < m; ++i) {
            product[i] = bias.narrow(start, length);
        }

        // The matrix of the centroids is multiplied transposed: its rows are the columns of
        // the product.
        gemm(T(-2), points, centroids_block, T(1), product);

        HWY_DYNAMIC_DISPATCH_T(dispatch_merge_rows_argmin)(
            product.data(), m, length, start, best_score.data(), out.data()
        );
    }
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

#endif // defined(__APPLE__)
