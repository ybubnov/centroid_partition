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
#include <hwy/contrib/thread_pool/topology.h>
// clang-format on

#include <centroid_partition/simd_search.h>
#include <hwy_reduce-inl.h>


HWY_BEFORE_NAMESPACE();
namespace centroid_partition {
namespace HWY_NAMESPACE {


namespace hn = hwy::HWY_NAMESPACE;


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


// The tuples are not available for RVV with GCC older than 14, and with Clang older than 17
// (HWY_HAVE_TUPLE).
static_assert(HWY_HAVE_TUPLE);

// Loads the first Elements vectors of a panel row; the remaining slots are zero.
template <std::size_t Elements, class D, typename T>
HWY_INLINE hn::Vec4<D>
LoadIf4(D d, const T* HWY_RESTRICT data)
{
    const std::size_t lanes = hn::Lanes(d);

    return hn::Create4(
        d,
        LoadIf<(0 < Elements)>(d, data + 0 * lanes),
        LoadIf<(1 < Elements)>(d, data + 1 * lanes),
        LoadIf<(2 < Elements)>(d, data + 2 * lanes),
        LoadIf<(3 < Elements)>(d, data + 3 * lanes)
    );
}

// c[i] += a * b[i] for the first Cols columns of one row of the tile.
template <std::size_t Elements, class D, class V = hn::VFromD<D>>
HWY_INLINE hn::Vec4<D>
MulAddIf4(D d, V a, hn::Vec4<D> b, hn::Vec4<D> c)
{
    return hn::Create4(
        d,
        MulAddIf<(0 < Elements)>(a, hn::Get4<0>(b), hn::Get4<0>(c)),
        MulAddIf<(1 < Elements)>(a, hn::Get4<1>(b), hn::Get4<1>(c)),
        MulAddIf<(2 < Elements)>(a, hn::Get4<2>(b), hn::Get4<2>(c)),
        MulAddIf<(3 < Elements)>(a, hn::Get4<3>(b), hn::Get4<3>(c))
    );
}

// Stores the first Elements vectors of a tuple; the remaining slots are not stored.
template <std::size_t Elements, class D, typename T>
HWY_INLINE void
StoreIf4(D d, hn::Vec4<D> v, T* HWY_RESTRICT data)
{
    const std::size_t lanes = hn::Lanes(d);

    if constexpr (0 < Elements)
        hn::StoreU(hn::Get4<0>(v), d, data + 0 * lanes);
    if constexpr (1 < Elements)
        hn::StoreU(hn::Get4<1>(v), d, data + 1 * lanes);
    if constexpr (2 < Elements)
        hn::StoreU(hn::Get4<2>(v), d, data + 2 * lanes);
    if constexpr (3 < Elements)
        hn::StoreU(hn::Get4<3>(v), d, data + 3 * lanes);
}

// Adds the dot products of four points with the first Elements vectors of the centroids of a panel
// to the sums, over \p count coordinates. The sums of the point r are the tuple sumR, a vector of
// the dot products of Lanes consecutive centroids per column.
//
// \param x The four points, at the first of the coordinates.
// \param panel The coordinates of the first of the centroids, a row per coordinate of \p stride
//        elements, as in a panel, at the first of the coordinates.
// \param count The number of the coordinates.
template <std::size_t Elements, class D, typename T>
HWY_INLINE void
Accumulate4x4(
    D d,
    const T* const* x,
    const T* HWY_RESTRICT panel,
    std::size_t stride,
    std::size_t count,
    hn::Vec4<D>& sum0,
    hn::Vec4<D>& sum1,
    hn::Vec4<D>& sum2,
    hn::Vec4<D>& sum3
)
{
    static_assert(Elements >= 1 && Elements <= 4);

    for (std::size_t t = 0; t < count; ++t) {
        const auto centers = LoadIf4<Elements>(d, panel + t * stride);
        sum0 = MulAddIf4<Elements>(d, hn::Set(d, x[0][t]), centers, sum0);
        sum1 = MulAddIf4<Elements>(d, hn::Set(d, x[1][t]), centers, sum1);
        sum2 = MulAddIf4<Elements>(d, hn::Set(d, x[2][t]), centers, sum2);
        sum3 = MulAddIf4<Elements>(d, hn::Set(d, x[3][t]), centers, sum3);
    }
}


// The scores of the centroids, which are the biases minus two times the dot products of the sums.
template <std::size_t Elements, class D, typename T>
HWY_INLINE void
Score4x4(
    D d,
    const T* HWY_RESTRICT bias,
    hn::Vec4<D>& sum0,
    hn::Vec4<D>& sum1,
    hn::Vec4<D>& sum2,
    hn::Vec4<D>& sum3
)
{
    const auto biases = LoadIf4<Elements>(d, bias);
    const auto minus_two = hn::Set(d, T(-2));

    sum0 = MulAddIf4<Elements>(d, minus_two, sum0, biases);
    sum1 = MulAddIf4<Elements>(d, minus_two, sum1, biases);
    sum2 = MulAddIf4<Elements>(d, minus_two, sum2, biases);
    sum3 = MulAddIf4<Elements>(d, minus_two, sum3, biases);
}


// The buffers of a thread, which are allocated once and reused by the next calls of the search.
template <typename T, typename TI> class SearchBuffers {
private:
    std::vector<T> _M_panel;
    std::vector<T> _M_panel_bias;
    std::vector<T> _M_partial;
    std::vector<T> _M_best;
    std::vector<TI> _M_index;

    // The buffers only grow: the first \p size elements of the buffer are returned.
    template <typename V>
    static auto*
    resize(V& buffer, std::size_t size)
    {
        if (buffer.size() < size) {
            buffer.resize(size);
        }
        return buffer.data();
    }

public:
    T*
    get_panel(std::size_t size)
    {
        return resize(_M_panel, size);
    }

    T*
    get_panel_bias(std::size_t size)
    {
        return resize(_M_panel_bias, size);
    }

    T*
    get_partial(std::size_t size)
    {
        return resize(_M_partial, size);
    }

    T*
    get_best(std::size_t size)
    {
        return resize(_M_best, size);
    }

    TI*
    get_index(std::size_t size)
    {
        return resize(_M_index, size);
    }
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


// Copies \p count numbers into a buffer of \p width numbers, and sets the numbers after the last
// copied one to \p fill. It is the bias of a panel, which the tiles read one vector at a time: the
// bias of the columns after the last centroid is infinite, so that they never rank first.
template <typename T>
void
CopyPadded(
    const T* HWY_RESTRICT src, std::size_t count, std::size_t width, T fill, T* HWY_RESTRICT dst
)
{
    std::copy_n(src, count, dst);
    std::fill(dst + count, dst + width, fill);
}


// Copies the centroids transposed into a panel of \p width columns, so that the coordinate t of the
// centroid j is at panel[t * width + j], and the coordinates of a panel are contiguous (it is the
// transposed matrix of the centroids).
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
// The columns after the last centroid are set to \p fill (zero, and their bias is infinite, see
// CopyPadded), so that they never rank first.
//
// Count is different from width only when the length of centroids is not width-aligned.
template <typename T>
void
CopyPaddedTransposed(
    const T* HWY_RESTRICT src,
    std::size_t count,
    std::size_t width,
    std::size_t dim,
    T fill,
    T* HWY_RESTRICT dst
)
{
    constexpr std::size_t N = 16 / sizeof(T);
    const hn::FixedTag<T, N> d;

    std::size_t j = 0;
    for (; j + N <= count; j += N) {
        const T* r[N];
        for (std::size_t i = 0; i < N; ++i) {
            r[i] = src + (j + i) * dim;
        }
        std::size_t t = 0;
        for (; t + N <= dim; t += N) {
            TransposeBlock(d, r, t, dst + t * width + j, width);
        }
        // The coordinates after the last full block.
        for (; t < dim; ++t) {
            for (std::size_t i = 0; i < N; ++i) {
                dst[t * width + j + i] = r[i][t];
            }
        }
    }

    // The centroids after the last full block.
    for (; j < count; ++j) {
        const T* row = src + j * dim;
        for (std::size_t t = 0; t < dim; ++t) {
            dst[t * width + j] = row[t];
        }
    }
    if (count < width) {
        for (std::size_t t = 0; t < dim; ++t) {
            std::fill(dst + t * width + count, dst + (t + 1) * width, fill);
        }
    }
}


// The size of the L1 data cache of a core in bytes, which is zero, when the size is unknown.
inline std::size_t
level1_cache_size()
{
    static const std::size_t bytes = [] {
        const hwy::Cache* caches = hwy::DataCaches();
        return caches != nullptr ? std::size_t(caches[1].size_kib) * 1024 : 0uz;
    }();
    return bytes;
}


// The parameters of the search for an instruction set.
//
// A tile of 4 x 4 vectors needs 16 sums, 4 vectors of centroids, and a broadcast point, so it
// needs 32 vector registers, and with 16 of them it is 4 x 2. Highway counts 32 registers on every
// target except x86 before AVX-512, which is not exact for the 32-bit Arm (16 registers).
struct search_blocking_shape {
    static constexpr std::size_t simdvectors_per_tile =
        (HWY_REGISTERS >= 32 && !HWY_ARCH_ARM_V7) ? 4 : 2;

    // A panel is packed for the whole block of points, and it has to stay in the L1 cache while
    // the tiles go over it. With 4 vectors of 8 lanes it is 32 KiB for 256 coordinates, which is
    // the whole L1 cache of many x86 cores, so a panel is only as wide as a tile.
    static constexpr std::size_t simdvectors_per_panel = simdvectors_per_tile;

    // A panel is a whole number of tiles, since the loop over a panel steps by a tile.
    static_assert(simdvectors_per_panel % simdvectors_per_tile == 0);
};


// The nearest centroid of every point, which is the one with the lowest score
//
//     score_j(x) = ||c_j||^2 - 2 * x . c_j,
//
// since ||x||^2 is the same for every centroid. The scores of consecutive centroids are computed
// in the lanes of a vector, so the centroids are packed in the panels, where the coordinates of
// the centroids of a panel are contiguous. The centroids are the rows of a row-major matrix, and a
// panel is packed from them right before it is used (the panel is
// lanes * search_blocking_shape::simdvectors_per_panel centroids wide).
//
// The points are one block of the caller (see simd_search_nearest), and a panel is packed once for
// them: it stays in the cache for all the points, while the tiles of four points by a few vectors
// of the centroids reuse every loaded vector of the centroids for four points, and every point for
// a few vectors. The best scores of the points are kept between the panels.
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

    const std::size_t n = points.size0();
    const std::size_t dim = points.size1();
    const std::size_t k = centroids.size0();
    if (n == 0 || k == 0) {
        return;
    }

    const hn::ScalableTag<T> d;
    const hn::RebindToSigned<decltype(d)> di;
    using TI = hn::TFromD<decltype(di)>;

    const std::size_t lanes = hn::Lanes(d);
    const std::size_t width = search_blocking_shape::simdvectors_per_panel * lanes;

    // The tiles are four points high, and the points after the last one are the repeats of it (see
    // below), so the buffers have the rows for them.
    const std::size_t rows = (n + 3) / 4 * 4;

    // The best score of a point is a vector, and its lane holds the best score of the centroids
    // lane, lane + lanes, lane + 2 * lanes, and so on. The buffers only grow.
    thread_local SearchBuffers<T, TI> buffers;

    // The sums of a tile are kept between the slices of coordinates.
    constexpr std::size_t Elements = search_blocking_shape::simdvectors_per_tile;

    T* HWY_RESTRICT panel = buffers.get_panel(dim * width);
    T* HWY_RESTRICT panel_bias = buffers.get_panel_bias(width);
    T* HWY_RESTRICT partial = buffers.get_partial(rows * Elements * lanes);
    T* HWY_RESTRICT best = buffers.get_best(rows * lanes);
    TI* HWY_RESTRICT index = buffers.get_index(rows * lanes);

    const T infinity = std::numeric_limits<T>::infinity();
    const auto infinity_vec = hn::Set(d, infinity);
    for (std::size_t r = 0; r < rows; ++r) {
        hn::StoreU(infinity_vec, d, best + r * lanes);
        hn::StoreU(hn::Zero(di), di, index + r * lanes);
    }

    // The tiles go over a slice of coordinates of a panel at a time, which is as many coordinates
    // as fit in a half of the L1 cache, so that there is room left for the points of the tiles and
    // the sums (it is one coordinate, when the size of the cache is unknown).
    const std::size_t slice =
        std::max<std::size_t>(1, (level1_cache_size() >> 1) / (width * sizeof(T)));

    for (std::size_t j = 0; j < k; j += width) {
        const std::size_t count = std::min(width, k - j);
        CopyPaddedTransposed(centroids.data() + j * dim, count, width, dim, T(0), panel);
        CopyPadded(bias.data() + j, count, width, infinity, panel_bias);

        for (std::size_t c = 0; c < search_blocking_shape::simdvectors_per_panel; c += Elements) {
            const std::size_t offset = c * lanes;
            // The vectors after the last centroid have nothing to search in.
            if (offset >= count) {
                break;
            }

            // The indices of the centroids of the columns of the tile depend on the column only.
            const auto ids = Iota4(di, static_cast<TI>(j + offset));
            const auto C = panel + offset;      // A tile of centroids.
            const auto B = panel_bias + offset; // A tile of biases.
            std::fill_n(partial, rows * Elements * lanes, T(0));

            for (std::size_t first = 0; first < dim; first += slice) {
                const std::size_t length = std::min(slice, dim - first);
                const bool last = first + length == dim;

                for (std::size_t r = 0; r < n; r += 4) {
                    // The points after the last one are the repeats of it, and their results are
                    // not read: the buffers have the space for them.
                    const T* x[4];
                    for (std::size_t i = 0; i < 4; ++i) {
                        x[i] = points.data() + std::min(r + i, n - 1) * dim + first;
                    }

                    T* sums = partial + r * Elements * lanes;
                    auto sums0 = LoadIf4<Elements>(d, sums + 0 * Elements * lanes);
                    auto sums1 = LoadIf4<Elements>(d, sums + 1 * Elements * lanes);
                    auto sums2 = LoadIf4<Elements>(d, sums + 2 * Elements * lanes);
                    auto sums3 = LoadIf4<Elements>(d, sums + 3 * Elements * lanes);

                    auto c = C + first * width;
                    Accumulate4x4<Elements>(d, x, c, width, length, sums0, sums1, sums2, sums3);

                    if (!last) {
                        StoreIf4<Elements>(d, sums0, sums + 0 * Elements * lanes);
                        StoreIf4<Elements>(d, sums1, sums + 1 * Elements * lanes);
                        StoreIf4<Elements>(d, sums2, sums + 2 * Elements * lanes);
                        StoreIf4<Elements>(d, sums3, sums + 3 * Elements * lanes);
                        continue;
                    }

                    auto keys = best + r * lanes;
                    auto vals = index + r * lanes;
                    Score4x4<Elements>(d, B, sums0, sums1, sums2, sums3);
                    MinByKey4x4<Elements>(d, di, sums0, sums1, sums2, sums3, ids, keys, vals);
                }
            }
        }
    }

    for (std::size_t r = 0; r < n; ++r) {
        auto scores = hn::LoadU(d, best + r * lanes);
        auto indices = hn::LoadU(di, index + r * lanes);
        out[r] = index_t(ReduceArgMin(scores, indices));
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

#endif // !defined(__APPLE__)
