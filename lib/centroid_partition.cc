// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#include <hwy/highway.h>


namespace hn = hwy::HWY_NAMESPACE;


namespace centroid_partition {


void
AddArrays(const float* HWY_RESTRICT a, const float* HWY_RESTRICT b, float* HWY_RESTRICT c, size_t n)
{
    const hn::ScalableTag<float> d;
    const size_t lanes = hn::Lanes(d);

    size_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        auto va = hn::LoadU(d, a + i);
        auto vb = hn::LoadU(d, b + i);
        hn::StoreU(hn::Add(va, vb), d, c + i);
    }
    for (; i < n; ++i) {
        c[i] = a[i] + b[i];
    }
}


} // namespace centroid_partition
