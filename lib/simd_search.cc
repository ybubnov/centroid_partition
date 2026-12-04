// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#if !defined(__APPLE__)

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "simd_search.cc"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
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


// The parameters of the search for an instruction set, which is a target of Highway (the targets
// are the integers HWY_AVX2, HWY_AVX3, HWY_NEON, and so on, and HWY_TARGET is the one the code is
// compiled for). The template is the default for the targets with 16 vector registers (AVX2 and
// older), and the specializations below are for the targets with 32 of them.
//
// A tile is four points by vectors_per_tile vectors of centroids: the tile of 4 x 4 vectors needs
// 16 sums, 4 vectors of centroids, and a broadcast point, so it needs 32 vector registers. With 16
// of them it would spill the registers, and the tile is 4 x 2. A panel holds lanes *
// vectors_per_panel centroids, and it is a whole number of tiles.
template <std::int64_t Target> struct search_traits {
    static constexpr std::size_t vectors_per_tile = 2;
    static constexpr std::size_t vectors_per_panel = 4;
};

// The parameters of the targets with 32 vector registers.
struct search_traits_32_registers {
    static constexpr std::size_t vectors_per_tile = 4;
    static constexpr std::size_t vectors_per_panel = 4;
};

// The targets of x86 with AVX-512 (the better a target, the lower its value).
template <std::int64_t Target> requires((HWY_ARCH_X86 != 0) && Target <= HWY_AVX3)
struct search_traits<Target> : search_traits_32_registers {};

template <std::int64_t Target> requires(HWY_ARCH_ARM_A64 != 0)
struct search_traits<Target> : search_traits_32_registers {};

template <std::int64_t Target> requires(HWY_ARCH_RVV != 0)
struct search_traits<Target> : search_traits_32_registers {};

// The parameters for the instruction set, which the code is compiled for.
using traits = search_traits<HWY_TARGET>;

static_assert(traits::vectors_per_panel % traits::vectors_per_tile == 0);


template <bool Enabled, class D, typename T>
HWY_INLINE hn::Vec<D>
LoadIf(D d, const T* p)
{
    if constexpr (Enabled) {
        return hn::LoadU(d, p);
    } else {
        return hn::Zero(d);
    }
}


template <bool Enabled, class V>
HWY_INLINE V
MulAddIf(V x, V c, V sum)
{
    if constexpr (Enabled) {
        return hn::MulAdd(x, c, sum);
    } else {
        return sum;
    }
}


// The tile of the search is four points by Cols vectors of the centroids. The sums of the tile are
// in the registers, so they cannot be in an array (the vectors of SVE are sizeless), and the
// macros spell out the variables: the sum of the point r and the vector c is `sum_r_c`. The
// vectors, which Cols excludes, are never loaded, and their sums are dropped by the compiler.
#define CP_ROWS(F) F(0) F(1) F(2) F(3)
#define CP_COLUMNS(F) F(0) F(1) F(2) F(3)
#define CP_ROW_COLUMNS(F, r) F(r, 0) F(r, 1) F(r, 2) F(r, 3)

#define CP_ZERO(r, c) auto sum_##r##_##c = hn::Zero(d);
#define CP_ZERO_ROW(r) CP_ROW_COLUMNS(CP_ZERO, r)

#define CP_LOAD(c) const auto centers_##c = LoadIf<(c < Cols)>(d, row + (c) * lanes);
#define CP_BROADCAST(r) const auto point_##r = hn::Set(d, x[r][t]);
#define CP_MULADD(r, c)                                                                            \
    sum_##r##_##c = MulAddIf<(c < Cols)>(point_##r, centers_##c, sum_##r##_##c);
#define CP_MULADD_ROW(r)                                                                           \
    CP_BROADCAST(r)                                                                                \
    CP_ROW_COLUMNS(CP_MULADD, r)

// The score of a vector of centroids is the bias plus -2 times the dot product, and it is
// compared with the best scores of the point, which are kept in the lanes of a vector.
#define CP_KEEP(r, c)                                                                              \
    if constexpr ((c) < Cols) {                                                                    \
        const auto score = hn::MulAdd(minus_two, sum_##r##_##c, hn::LoadU(d, bias + (c) * lanes)); \
        const auto ids = hn::Iota(di, static_cast<TI>(first + (c) * lanes));                       \
        MergeArgMin(score, ids, best_##r, index_##r);                                               \
    }
#define CP_KEEP_ROW(r)                                                                             \
    {                                                                                              \
        auto best_##r = hn::LoadU(d, best + (r) * lanes);                                          \
        auto index_##r = hn::LoadU(di, index + (r) * lanes);                                       \
        CP_ROW_COLUMNS(CP_KEEP, r)                                                                 \
        hn::StoreU(best_##r, d, best + (r) * lanes);                                               \
        hn::StoreU(index_##r, di, index + (r) * lanes);                                            \
    }


// Updates the best scores of four points with the scores of Cols vectors of the centroids of a
// panel.
//
// \param x The four points.
// \param panel The coordinates of the first of the centroids, a row per coordinate of \p stride
//        elements, as in a panel.
// \param bias The squared norms of the centroids.
// \param first The index of the first of the centroids.
// \param best The best scores of the points, a vector per point, which the tile updates.
// \param index The indices of the centroids with the best scores.
template <std::size_t Cols, typename T, typename TI>
HWY_INLINE void
SearchTile(
    const T* const* x,
    const T* HWY_RESTRICT panel,
    std::size_t stride,
    const T* HWY_RESTRICT bias,
    std::size_t first,
    std::size_t dim,
    T* HWY_RESTRICT best,
    TI* HWY_RESTRICT index
)
{
    const hn::ScalableTag<T> d;
    const hn::RebindToSigned<decltype(d)> di;
    static_assert(std::is_same_v<TI, hn::TFromD<decltype(di)>>);

    const std::size_t lanes = hn::Lanes(d);
    const auto minus_two = hn::Set(d, T(-2));

    CP_ROWS(CP_ZERO_ROW)

    for (std::size_t t = 0; t < dim; ++t) {
        const T* row = panel + t * stride;
        CP_COLUMNS(CP_LOAD)
        CP_ROWS(CP_MULADD_ROW)
    }

    CP_ROWS(CP_KEEP_ROW)
}

#undef CP_ROWS
#undef CP_COLUMNS
#undef CP_ROW_COLUMNS
#undef CP_ZERO
#undef CP_ZERO_ROW
#undef CP_LOAD
#undef CP_BROADCAST
#undef CP_MULADD
#undef CP_MULADD_ROW
#undef CP_KEEP
#undef CP_KEEP_ROW


// The buffers of a thread, which are allocated once and reused by the next calls of the search.
template <typename T, typename TI> struct SearchBuffers {
    std::vector<T> panel;
    std::vector<T> panel_bias;
    std::vector<T> best;
    std::vector<TI> index;
};


// The tags are written as Simd<T, N, 0> and not as FixedTag<T, N>, so that the overload of another
// size is dropped by the deduction of T (FixedTag would static_assert for the double of 4 lanes).
//
// Transposes the block of 4 centroids by 4 coordinates in the registers: the vectors of 128 bits
// are loaded from the rows[0..3] at the coordinate t, one from every centroid, and the transposed
// vectors are stored to 4 consecutive rows of the panel, the first of which is out.
template <typename T>
HWY_INLINE void
TransposeBlock(
    hn::Simd<T, 4, 0> d, const T* const* rows, std::size_t t, T* HWY_RESTRICT out, std::size_t width
)
{
    // The rows are a = {a0 a1 a2 a3}, b, c and e, and the columns are the result.
    const auto a = hn::LoadU(d, rows[0] + t);
    const auto b = hn::LoadU(d, rows[1] + t);
    const auto c = hn::LoadU(d, rows[2] + t);
    const auto e = hn::LoadU(d, rows[3] + t);

    const auto ab_lower = hn::InterleaveLower(d, a, b); // a0 b0 a1 b1
    const auto ab_upper = hn::InterleaveUpper(d, a, b); // a2 b2 a3 b3
    const auto ce_lower = hn::InterleaveLower(d, c, e); // c0 e0 c1 e1
    const auto ce_upper = hn::InterleaveUpper(d, c, e); // c2 e2 c3 e3

    hn::StoreU(hn::ConcatLowerLower(d, ce_lower, ab_lower), d, out); // a0 b0 c0 e0
    hn::StoreU(hn::ConcatUpperUpper(d, ce_lower, ab_lower), d, out + width);
    hn::StoreU(hn::ConcatLowerLower(d, ce_upper, ab_upper), d, out + 2 * width);
    hn::StoreU(hn::ConcatUpperUpper(d, ce_upper, ab_upper), d, out + 3 * width);
}

// The block of 2 centroids by 2 coordinates (for the vectors of 128 bits of double).
template <typename T>
HWY_INLINE void
TransposeBlock(
    hn::Simd<T, 2, 0> d, const T* const* rows, std::size_t t, T* HWY_RESTRICT out, std::size_t width
)
{
    const auto a = hn::LoadU(d, rows[0] + t);
    const auto b = hn::LoadU(d, rows[1] + t);

    hn::StoreU(hn::InterleaveLower(d, a, b), d, out);         // a0 b0
    hn::StoreU(hn::InterleaveUpper(d, a, b), d, out + width); // a1 b1
}


// Packs the centroids into a panel of \p width columns, so that the coordinate t of the centroid j
// is at panel[t * width + j], and the coordinates of a panel are contiguous (it is the transposed
// matrix of the centroids).
//
// For example, in case of 8 centroids, with dim = 5
//
//              t=0    t=1    t=2    t=3    t=4
//  c0:        c0[0]  c0[1]  c0[2]  c0[3]  c0[4]
//  c1:        c1[0]  c1[1]  c1[2]  c1[3]  c1[4]
//  c2:        c2[0]  ...    ...    ...    ...
//  c3:        c3[0]  ...    ...    ...    ...
//  c4:        c4[0]  ...    ...    ...    ...
//  c5:        ...    ...    ...    ...    ...
//  c6:        ...    ...    ...    ...    ...
//  c7:        c7[0]  c7[1]  c7[2]  c7[3]  c7[4]
//
//  The method turns it into the following representation:
//
//               c0     c1     c2     c3  |  c4     c5     c6     c7
//  t=0:       c0[0]  c1[0]  c2[0]  c3[0] | c4[0]  c5[0]  c6[0]  c7[0]
//  t=1:       c0[1]  c1[1]  c2[1]  c3[1] | c4[1]  c5[1]  c6[1]  c7[1]
//  t=2:       c0[2]  c1[2]  c2[2]  c3[2] | c4[2]  ...    ...    ...
//  t=3:       ...    ...    ...    ...     ...    ...    ...    ...
//  t=4:       c0[4]  c1[4]  c2[4]  c3[4] | c4[4]  c5[4]  c6[4]  c7[4]
//              \_____ pass j=0 ________/    \_____ pass j=4 ________/
//
// The columns after the last centroid are zero, and their bias is infinite, so that they never
// rank first.
//
// Count is different from width only when the length of centroids is not width-aligned.
template <typename T>
void
PackPanel(
    const T* HWY_RESTRICT centroids,
    const T* HWY_RESTRICT bias,
    std::size_t count,
    std::size_t width,
    std::size_t dim,
    T* HWY_RESTRICT panel,
    T* HWY_RESTRICT panel_bias
)
{
    constexpr std::size_t N = 16 / sizeof(T);
    const hn::FixedTag<T, N> d;

    std::size_t j = 0;
    for (; j + N <= count; j += N) {
        const T* r[N];
        for (std::size_t i = 0; i < N; ++i) {
            r[i] = centroids + (j + i) * dim;
        }
        std::size_t t = 0;
        for (; t + N <= dim; t += N) {
            TransposeBlock(d, r, t, panel + t * width + j, width);
        }
        // The coordinates after the last full block.
        for (; t < dim; ++t) {
            for (std::size_t i = 0; i < N; ++i) {
                panel[t * width + j + i] = r[i][t];
            }
        }
    }

    // The centroids after the last full block.
    for (; j < count; ++j) {
        const T* row = centroids + j * dim;
        for (std::size_t t = 0; t < dim; ++t) {
            panel[t * width + j] = row[t];
        }
    }
    std::copy_n(bias, count, panel_bias);

    if (count < width) {
        for (std::size_t t = 0; t < dim; ++t) {
            std::fill(panel + t * width + count, panel + (t + 1) * width, T(0));
        }
        std::fill(panel_bias + count, panel_bias + width, std::numeric_limits<T>::infinity());
    }
}


// The nearest centroid of every point, which is the one with the lowest score
//
//     score_j(x) = ||c_j||^2 - 2 * x . c_j,
//
// since ||x||^2 is the same for every centroid. The scores of consecutive centroids are computed
// in the lanes of a vector, so the centroids are packed in the panels, where the coordinates of
// the centroids of a panel are contiguous. The centroids are the rows of a row-major matrix, and a
// panel is packed from them right before it is used (the panel is lanes * traits::vectors_per_panel
// centroids wide).
//
// The points are one block of the caller (see simd_search_nearest), and a panel is packed once for
// them: it stays in the cache for all the points, while the tiles of four points by a few vectors
// of the centroids reuse every loaded vector of the centroids for four points, and every point for
// a few vectors. The best scores of the points are kept between the panels.
template <typename T>
void
SearchNearest(
    const T* HWY_RESTRICT points,
    std::size_t n,
    const T* HWY_RESTRICT centroids,
    const T* HWY_RESTRICT bias,
    std::size_t k,
    std::size_t dim,
    detail::integer_type_t<T>* HWY_RESTRICT out
)
{
    using index_t = detail::integer_type_t<T>;

    if (n == 0 || k == 0) {
        return;
    }

    const hn::ScalableTag<T> d;
    const hn::RebindToSigned<decltype(d)> di;
    using TI = hn::TFromD<decltype(di)>;

    const std::size_t lanes = hn::Lanes(d);
    const std::size_t width = traits::vectors_per_panel * lanes;

    // The tiles are four points high, and the points after the last one are the repeats of it (see
    // below), so the buffers have the rows for them.
    const std::size_t rows = (n + 3) / 4 * 4;

    // The best score of a point is a vector, and its lane holds the best score of the centroids
    // lane, lane + lanes, lane + 2 * lanes, and so on. The buffers only grow.
    thread_local SearchBuffers<T, TI> buffers;
    if (buffers.panel.size() < dim * width) {
        buffers.panel.resize(dim * width);
    }
    if (buffers.panel_bias.size() < width) {
        buffers.panel_bias.resize(width);
    }
    if (buffers.best.size() < rows * lanes) {
        buffers.best.resize(rows * lanes);
        buffers.index.resize(rows * lanes);
    }
    T* HWY_RESTRICT panel = buffers.panel.data();
    T* HWY_RESTRICT panel_bias = buffers.panel_bias.data();
    T* HWY_RESTRICT best = buffers.best.data();
    TI* HWY_RESTRICT index = buffers.index.data();

    const auto infinity = hn::Set(d, std::numeric_limits<T>::infinity());
    for (std::size_t r = 0; r < rows; ++r) {
        hn::StoreU(infinity, d, best + r * lanes);
        hn::StoreU(hn::Zero(di), di, index + r * lanes);
    }

    for (std::size_t j = 0; j < k; j += width) {
        const std::size_t count = std::min(width, k - j);
        PackPanel(centroids + j * dim, bias + j, count, width, dim, panel, panel_bias);

        for (std::size_t c = 0; c < traits::vectors_per_panel; c += traits::vectors_per_tile) {
            const std::size_t offset = c * lanes;

            // The vectors after the last centroid have nothing to search in.
            if (offset >= count) {
                break;
            }

            for (std::size_t r = 0; r < n; r += 4) {
                // The points after the last one are the repeats of it, and their results are not
                // read: the buffers have the space for them.
                const T* x[4];
                for (std::size_t i = 0; i < 4; ++i) {
                    x[i] = points + std::min(r + i, n - 1) * dim;
                }

                SearchTile<traits::vectors_per_tile>(
                    x, panel + offset, width, panel_bias + offset, j + offset, dim,
                    best + r * lanes, index + r * lanes
                );
            }
        }
    }

    for (std::size_t r = 0; r < n; ++r) {
        out[r] = static_cast<index_t>(
            ReduceArgMin(hn::LoadU(d, best + r * lanes), hn::LoadU(di, index + r * lanes))
        );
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
    const simd_matrix<T>& centers,
    const simd_vector<T>& bias,
    simd_vector<integer_type_t<T>>& out
)
{
    assert(points.size1() == centers.size1());
    assert(bias.size() == centers.size0());
    assert(out.size() == points.size0());

    HWY_EXPORT_T(dispatch_search_nearest, SearchNearest<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_search_nearest)(
        points.data(), points.size0(), centers.data(), bias.data(), centers.size0(),
        centers.size1(), out.data()
    );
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

#endif // !defined(__APPLE__)
