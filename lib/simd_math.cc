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

#include <centroid_partition/centroid_partition.h>


HWY_BEFORE_NAMESPACE();
namespace centroid_partition {
namespace HWY_NAMESPACE {


namespace hn = hwy::HWY_NAMESPACE;


template <typename T>
void
kernel_sub(const T* HWY_RESTRICT a, const T* HWY_RESTRICT b, T* HWY_RESTRICT out, std::size_t n)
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
    HWY_EXPORT_T(dispatch_sub, kernel_sub<T>);
    HWY_DYNAMIC_DISPATCH_T(dispatch_sub)(a, b, out, n);
}


template void
simd_sub<float>(const float*, const float*, float*, std::size_t);
template void
simd_sub<double>(const double*, const double*, double*, std::size_t);


} // namespace detail
} // namespace centroid_partition


#endif // HWY_ONCE
