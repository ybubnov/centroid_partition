// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "simd_math.cc"

#include <cstddef>

// clang-format off
#include <hwy/foreach_target.h>
#include <hwy/highway.h>
#include <hwy/contrib/algo/copy-inl.h>
#include <hwy/contrib/dot/dot-inl.h>
// clang-format on

#include <centroid_partition/centroid_partition.h>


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


// The output may be one of the inputs (in-place add), so the pointers are not restrict.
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


// The inputs may be the same array (the squared norm), which is fine, since they are only read.
template <typename T>
T
Dot(const T* a, const T* b, std::size_t n)
{
    const hn::ScalableTag<T> d;
    return hn::Dot::Compute<0>(d, a, b, n);
}


// The output may be one of the inputs (in-place divide), so the pointers are not restrict.
template <typename T>
void
Div(const T* a, const T* b, T* out, std::size_t n)
{
    const hn::ScalableTag<T> d;
    const std::size_t lanes = hn::Lanes(d);

    std::size_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        auto va = hn::LoadU(d, a + i);
        auto vb = hn::LoadU(d, b + i);
        hn::StoreU(hn::Div(va, vb), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = a[i] / b[i];
    }
}


template <typename T>
void
Mul(const T* HWY_RESTRICT a, const T* HWY_RESTRICT b, T* HWY_RESTRICT out, std::size_t n)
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


template decltype(simd_sub<float>) simd_sub<float>;
template decltype(simd_sub<double>) simd_sub<double>;


template <typename T>
void
simd_add(const T* a, const T* b, T* out, std::size_t n)
{
    HWY_EXPORT_T(dispatch_add, Add<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_add)(a, b, out, n);
}


template decltype(simd_add<float>) simd_add<float>;
template decltype(simd_add<double>) simd_add<double>;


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


template <typename T>
void
simd_div(const T* a, const T* b, T* out, std::size_t n)
{
    HWY_EXPORT_T(dispatch_div, Div<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_div)(a, b, out, n);
}


template decltype(simd_div<float>) simd_div<float>;
template decltype(simd_div<double>) simd_div<double>;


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


template decltype(simd_square<float>) simd_square<float>;
template decltype(simd_square<double>) simd_square<double>;


template <typename T>
T
simd_dot(const T* a, const T* b, std::size_t n)
{
    HWY_EXPORT_T(dispatch_dot, Dot<T>);
    return HWY_DYNAMIC_DISPATCH_T(dispatch_dot)(a, b, n);
}


template decltype(simd_dot<float>) simd_dot<float>;
template decltype(simd_dot<double>) simd_dot<double>;


} // namespace detail
} // namespace centroid_partition


#endif // HWY_ONCE
