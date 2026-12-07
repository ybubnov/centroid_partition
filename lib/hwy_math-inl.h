// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

// The Highway kernels of the vector arithmetic, which are dispatched by simd_math.cc. The header is
// included once per target by the sources, which are compiled for every target (the guard is
// toggled for every target, see the documentation of Highway).

#if defined(CENTROID_PARTITION_HWY_MATH_INL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CENTROID_PARTITION_HWY_MATH_INL_H_
#undef CENTROID_PARTITION_HWY_MATH_INL_H_
#else
#define CENTROID_PARTITION_HWY_MATH_INL_H_
#endif

#include <cmath>
#include <cstddef>

#include <hwy/contrib/algo/copy-inl.h>
#include <hwy/contrib/dot/dot-inl.h>
#include <hwy/highway.h>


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


} // namespace HWY_NAMESPACE
} // namespace centroid_partition
HWY_AFTER_NAMESPACE();

#endif // CENTROID_PARTITION_HWY_MATH_INL_H_
