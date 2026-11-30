// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "simd_math.cc"

#include <cmath>
#include <cstddef>
#include <limits>

// clang-format off
#include <hwy/foreach_target.h>
#include <hwy/highway.h>
#include <hwy/contrib/algo/copy-inl.h>
#include <hwy/contrib/dot/dot-inl.h>
// clang-format on

#include <centroid_partition/simd_math.h>


HWY_BEFORE_NAMESPACE();
namespace centroid_partition {
namespace HWY_NAMESPACE {


namespace hn = hwy::HWY_NAMESPACE;


template <typename T>
void
Sub(const T* HWY_RESTRICT a, const T* HWY_RESTRICT b, T* HWY_RESTRICT out, std::size_t n)
{
    const hn::ScalableTag<T> d;
    const std::size_t lanes = hn::Lanes(d);

    std::size_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        auto va = hn::LoadU(d, a + i);
        auto vb = hn::LoadU(d, b + i);
        hn::StoreU(hn::Sub(va, vb), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = a[i] - b[i];
    }
}


template <typename T>
void
Add(const T* a, const T* b, T* out, std::size_t n)
{
    const hn::ScalableTag<T> d;
    const std::size_t lanes = hn::Lanes(d);

    std::size_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        auto va = hn::LoadU(d, a + i);
        auto vb = hn::LoadU(d, b + i);
        hn::StoreU(hn::Add(va, vb), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}


template <typename T>
T
Dot(const T* a, const T* b, std::size_t n)
{
    const hn::ScalableTag<T> d;
    return hn::Dot::Compute<0>(d, a, b, n);
}


template <typename T>
void
Div(const T* a, T value, T* out, std::size_t n)
{
    const hn::ScalableTag<T> d;
    const std::size_t lanes = hn::Lanes(d);
    const auto divisor = hn::Set(d, value);

    std::size_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::Div(hn::LoadU(d, a + i), divisor), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = a[i] / value;
    }
}


template <typename T>
void
Mul(const T* a, const T* b, T* out, std::size_t n)
{
    const hn::ScalableTag<T> d;
    const std::size_t lanes = hn::Lanes(d);

    std::size_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        auto va = hn::LoadU(d, a + i);
        auto vb = hn::LoadU(d, b + i);
        hn::StoreU(hn::Mul(va, vb), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = a[i] * b[i];
    }
}


template <typename T>
void
MulS(T* HWY_RESTRICT a, std::size_t n, T value)
{
    const hn::ScalableTag<T> d;
    const std::size_t lanes = hn::Lanes(d);
    const auto factor = hn::Set(d, value);

    std::size_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::Mul(hn::LoadU(d, a + i), factor), d, a + i);
    }
    for (; i < n; ++i) {
        a[i] *= value;
    }
}


template <typename T>
void
Store(T* HWY_RESTRICT a, std::size_t n, const T& value)
{
    const hn::ScalableTag<T> d;
    hn::Fill(d, value, n, a);
}


template <typename T>
void
Copy(T* HWY_RESTRICT dst, const T* HWY_RESTRICT src, std::size_t n)
{
    const hn::ScalableTag<T> d;
    hn::Copy(d, src, n, dst);
}


template <typename T>
void
Square(T* HWY_RESTRICT a, std::size_t n)
{
    const hn::ScalableTag<T> d;
    const std::size_t lanes = hn::Lanes(d);

    std::size_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto x = hn::LoadU(d, a + i);
        hn::StoreU(hn::Mul(x, x), d, a + i);
    }
    for (; i < n; ++i) {
        a[i] *= a[i];
    }
}


template <typename T>
void
Fma(T* HWY_RESTRICT y, const T* HWY_RESTRICT x, std::size_t n, T a)
{
    const hn::ScalableTag<T> d;
    const std::size_t lanes = hn::Lanes(d);
    const auto factor = hn::Set(d, a);

    std::size_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::MulAdd(factor, hn::LoadU(d, x + i), hn::LoadU(d, y + i)), d, y + i);
    }
    for (; i < n; ++i) {
        y[i] = std::fma(a, x[i], y[i]);
    }
}


template <typename T>
std::size_t
NumLanes()
{
    return hn::Lanes(hn::ScalableTag<T>());
}


// The index of the centroid, which holds the lowest score in the lanes of the vector. A lane
// holds the best score of the centroids lane, lane + lanes, lane + 2 * lanes, and so on.
template <class V, class VI>
HWY_INLINE auto
LowestScore(V best, VI index)
{
    const hn::DFromV<V> d;
    const auto lowest = hn::MinOfLanes(d, best);
    const std::size_t lane = hn::FindKnownFirstTrue(d, hn::Eq(best, lowest));
    return hn::ExtractLane(index, lane);
}


// Keeps the lower of the current best scores and the scores of a block of centroids, and the
// indices of the centroids, which have the kept scores, lane by lane. A score replaces the best one
// only if it is strictly lower, so that the first of the centroids with equal scores is kept.
template <class V, class VI>
HWY_INLINE void
KeepLowest(V scores, VI ids, V& best, VI& index)
{
    const auto lower = hn::Lt(scores, best);
    best = hn::IfThenElse(lower, scores, best);
    index = hn::IfThenElse(hn::RebindMask(hn::DFromV<VI>(), lower), ids, index);
}


// The nearest centroid of every point, which is the one with the lowest score
//
//     score_j(x) = ||c_j||^2 - 2 * x . c_j,
//
// since ||x||^2 is the same for every centroid. The scores of consecutive centroids are
// computed in the lanes of a vector, with the bias ||c_j||^2 as the initial value, and the
// coordinates of the centroids are read from the transposed matrix. Four points share every
// loaded vector of the centroids, and they have the independent chains of multiply-adds.
template <typename T>
void
SearchNearest(
    const T* HWY_RESTRICT points,
    std::size_t n,
    const T* HWY_RESTRICT centroids,
    const T* HWY_RESTRICT bias,
    std::size_t k_padded,
    std::size_t dim,
    detail::integer_type_t<T>* HWY_RESTRICT out
)
{
    using Index = detail::integer_type_t<T>;

    const hn::ScalableTag<T> d;
    const hn::RebindToSigned<decltype(d)> di;
    using TI = hn::TFromD<decltype(di)>;

    const std::size_t lanes = hn::Lanes(d);
    HWY_DASSERT(k_padded % lanes == 0);

    const auto infinity = hn::Set(d, std::numeric_limits<T>::infinity());
    constexpr T minus_two = -2;

    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const T* x0 = points + (i + 0) * dim;
        const T* x1 = points + (i + 1) * dim;
        const T* x2 = points + (i + 2) * dim;
        const T* x3 = points + (i + 3) * dim;

        auto best0 = infinity, best1 = infinity, best2 = infinity, best3 = infinity;
        auto index0 = hn::Zero(di);
        auto index1 = hn::Zero(di);
        auto index2 = hn::Zero(di);
        auto index3 = hn::Zero(di);

        for (std::size_t j = 0; j < k_padded; j += lanes) {
            const auto b = hn::LoadU(d, bias + j);
            auto s0 = b, s1 = b, s2 = b, s3 = b;

            for (std::size_t t = 0; t < dim; ++t) {
                const auto c = hn::LoadU(d, centroids + t * k_padded + j);

                // score_j(x) = (-2 * x) * c_j + ||c_j||^2
                s0 = hn::MulAdd(hn::Set(d, minus_two * x0[t]), c, s0);
                s1 = hn::MulAdd(hn::Set(d, minus_two * x1[t]), c, s1);
                s2 = hn::MulAdd(hn::Set(d, minus_two * x2[t]), c, s2);
                s3 = hn::MulAdd(hn::Set(d, minus_two * x3[t]), c, s3);
            }

            const auto ids = hn::Iota(di, static_cast<TI>(j));

            KeepLowest(s0, ids, best0, index0);
            KeepLowest(s1, ids, best1, index1);
            KeepLowest(s2, ids, best2, index2);
            KeepLowest(s3, ids, best3, index3);
        }

        out[i + 0] = static_cast<Index>(LowestScore(best0, index0));
        out[i + 1] = static_cast<Index>(LowestScore(best1, index1));
        out[i + 2] = static_cast<Index>(LowestScore(best2, index2));
        out[i + 3] = static_cast<Index>(LowestScore(best3, index3));
    }

    // The rest of the points, one by one.
    for (; i < n; ++i) {
        const T* x = points + i * dim;

        auto best = infinity;
        auto index = hn::Zero(di);

        for (std::size_t j = 0; j < k_padded; j += lanes) {
            auto s = hn::LoadU(d, bias + j);

            for (std::size_t t = 0; t < dim; ++t) {
                const auto c = hn::LoadU(d, centroids + t * k_padded + j);
                s = hn::MulAdd(hn::Set(d, minus_two * x[t]), c, s);
            }

            KeepLowest(s, hn::Iota(di, static_cast<TI>(j)), best, index);
        }

        out[i] = static_cast<Index>(LowestScore(best, index));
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
simd_sub(const T* a, const T* b, T* out, std::size_t n)
{
    HWY_EXPORT_T(dispatch_sub, Sub<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_sub)(a, b, out, n);
}


template void
simd_sub<float>(const float*, const float*, float*, std::size_t);
template void
simd_sub<double>(const double*, const double*, double*, std::size_t);


template <typename T>
void
simd_add(const T* a, const T* b, T* out, std::size_t n)
{
    HWY_EXPORT_T(dispatch_add, Add<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_add)(a, b, out, n);
}


template void
simd_add<float>(const float*, const float*, float*, std::size_t);
template void
simd_add<double>(const double*, const double*, double*, std::size_t);


template <typename T>
void
simd_mul(const T* a, const T* b, T* out, std::size_t n)
{
    HWY_EXPORT_T(dispatch_mul, Mul<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_mul)(a, b, out, n);
}


// The scalar is taken by value, so that it cannot alias an element of the array being scaled.
template <typename T>
void
simd_mul(T* a, std::size_t n, T value)
{
    HWY_EXPORT_T(dispatch_scale, MulS<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_scale)(a, n, value);
}


template void
simd_mul<float>(const float*, const float*, float*, std::size_t);
template void
simd_mul<double>(const double*, const double*, double*, std::size_t);
template void
simd_mul<float>(float*, std::size_t, float);
template void
simd_mul<double>(double*, std::size_t, double);


// The scalar is taken by value, so that it cannot alias an element of the vector.
template <typename T>
void
simd_div(const T* a, T value, T* out, std::size_t n)
{
    HWY_EXPORT_T(dispatch_div, Div<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_div)(a, value, out, n);
}


template void
simd_div<float>(const float*, float, float*, std::size_t);
template void
simd_div<double>(const double*, double, double*, std::size_t);


template <typename T>
void
simd_store(T* a, std::size_t n, const T& value)
{
    HWY_EXPORT_T(dispatch_store, Store<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_store)(a, n, value);
}


template <typename T>
void
simd_store(T* dst, const T* src, std::size_t n)
{
    HWY_EXPORT_T(dispatch_copy, Copy<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_copy)(dst, src, n);
}


// The decltype shorthand is ambiguous for overloaded names, so keep complete signatures.
template void
simd_store<float>(float*, std::size_t, const float&);
template void
simd_store<double>(double*, std::size_t, const double&);
template void
simd_store<float>(float*, const float*, std::size_t);
template void
simd_store<double>(double*, const double*, std::size_t);


template <typename T>
void
simd_square(T* a, std::size_t n)
{
    HWY_EXPORT_T(dispatch_square, Square<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_square)(a, n);
}


template void
simd_square<float>(float*, std::size_t);
template void
simd_square<double>(double*, std::size_t);


template <typename T>
T
simd_dot(const T* a, const T* b, std::size_t n)
{
    HWY_EXPORT_T(dispatch_dot, Dot<T>);
    return HWY_DYNAMIC_DISPATCH_T(dispatch_dot)(a, b, n);
}


template float
simd_dot<float>(const float*, const float*, std::size_t);
template double
simd_dot<double>(const double*, const double*, std::size_t);


// The scale is taken by value, so that it cannot alias an element of the vectors.
template <typename T>
void
simd_fma(T* y, const T* x, std::size_t n, T a)
{
    HWY_EXPORT_T(dispatch_fma, Fma<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_fma)(y, x, n, a);
}


template void
simd_fma<float>(float*, const float*, std::size_t, float);
template void
simd_fma<double>(double*, const double*, std::size_t, double);


template <typename T>
std::size_t
simd_lanes()
{
    HWY_EXPORT_T(dispatch_lanes, NumLanes<T>);
    return HWY_DYNAMIC_DISPATCH_T(dispatch_lanes)();
}


template std::size_t
simd_lanes<float>();
template std::size_t
simd_lanes<double>();


template <typename T>
void
simd_search_nearest(
    const T* points,
    std::size_t n,
    const T* centroids,
    const T* bias,
    std::size_t k_padded,
    std::size_t dim,
    integer_type_t<T>* out
)
{
    HWY_EXPORT_T(dispatch_search_nearest, SearchNearest<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_search_nearest)(points, n, centroids, bias, k_padded, dim, out);
}


// clang-format off
template void
simd_search_nearest<float>(const float*, std::size_t, const float*, const float*, std::size_t, std::size_t, std::uint32_t*);
template void
simd_search_nearest<double>(const double*, std::size_t, const double*, const double*, std::size_t, std::size_t, std::uint64_t*);
// clang-format on


} // namespace detail
} // namespace centroid_partition


#endif // HWY_ONCE
