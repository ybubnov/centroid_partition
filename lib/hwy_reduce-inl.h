// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

// The Highway helpers, which reduce the scores of the centroids to the lowest one (the arg-min) and
// the index of the centroid, which has it. The header is included once per target by the sources,
// which are compiled for every target (the guard is toggled for every target, see the
// documentation of Highway).

#if defined(CENTROID_PARTITION_HWY_REDUCE_INL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CENTROID_PARTITION_HWY_REDUCE_INL_H_
#undef CENTROID_PARTITION_HWY_REDUCE_INL_H_
#else
#define CENTROID_PARTITION_HWY_REDUCE_INL_H_
#endif

#include <cstddef>
#include <limits>

#include <hwy/highway.h>


HWY_BEFORE_NAMESPACE();
namespace centroid_partition {
namespace HWY_NAMESPACE {


namespace hn = hwy::HWY_NAMESPACE;


// Reduces the lanes of the vector of the keys and of the vector of the values to the value of the
// lowest key. If several lanes have the lowest key, the lowest of their values is returned, so
// that it is the first position, when the values are the positions of the keys in an array.
template <class V, class VI>
HWY_INLINE auto
ReduceArgMin(V keys, VI values)
{
    const hn::DFromV<V> d;
    const hn::DFromV<VI> di;
    using TI = hn::TFromD<decltype(di)>;

    const auto lowest = hn::MinOfLanes(d, keys);
    const auto is_lowest = hn::RebindMask(di, hn::Eq(keys, lowest));
    return hn::ReduceMin(
        di,
        hn::IfThenElse(is_lowest, values, hn::Set(di, hwy::HighestValue<TI>()))
    );
}


// Lane by lane, chooses the pair (key, value), whose key is lower: the pair b replaces the pair a
// only if its key is strictly lower, so that the pair a is kept for equal keys (as std::min(a, b)
// returns a). The values can be of any type with the same number of lanes as the keys, and the
// output can be the same variables as the pair a or the pair b.
template <class V, class VV>
HWY_INLINE void
MinByKey(V key_a, VV value_a, V key_b, VV value_b, V& key, VV& value)
{
    const auto b_lower = hn::Lt(key_b, key_a);
    key = hn::IfThenElse(b_lower, key_b, key_a);
    value = hn::IfThenElse(hn::RebindMask(hn::DFromV<VV>(), b_lower), value_b, value_a);
}


// Returns the position of the first lowest element of in[0, count), and sets min to the element.
// For an empty array it returns zero, and min is infinity. The elements must not be NaN.
template <class D, typename T = hn::TFromD<D>>
HWY_INLINE std::size_t
ReduceArgMin(D d, const T* HWY_RESTRICT in, std::size_t count, T& min)
{
    const hn::RebindToSigned<D> di;
    using TI = hn::TFromD<decltype(di)>;

    const std::size_t lanes = hn::Lanes(d);
    const auto step = hn::Set(di, static_cast<TI>(lanes));

    // A lane holds the lowest element of the lane, lane + lanes, lane + 2 * lanes, and so on.
    auto lowest = hn::Set(d, std::numeric_limits<T>::infinity());
    auto lowest_position = hn::Zero(di);
    auto positions = hn::Iota(di, TI(0));

    std::size_t i = 0;
    for (; i + lanes <= count; i += lanes) {
        MinByKey(lowest, lowest_position, hn::LoadU(d, in + i), positions, lowest, lowest_position);
        positions = hn::Add(positions, step);
    }

    min = hn::ReduceMin(d, lowest);
    auto position = static_cast<std::size_t>(ReduceArgMin(lowest, lowest_position));

    // The elements after the last full vector.
    for (; i < count; ++i) {
        if (in[i] < min) {
            min = in[i];
            position = i;
        }
    }
    return position;
}


} // namespace HWY_NAMESPACE
} // namespace centroid_partition
HWY_AFTER_NAMESPACE();

#endif // CENTROID_PARTITION_HWY_REDUCE_INL_H_
