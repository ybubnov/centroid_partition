// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "simd_math.cc"

#include <cstddef>

// clang-format off
#include <hwy/foreach_target.h>
#include <hwy/highway.h>
// clang-format on

#include <centroid_partition/simd_math.h>
#include <hwy_math-inl.h>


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


} // namespace detail
} // namespace centroid_partition


#endif // HWY_ONCE
