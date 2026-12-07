// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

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


// The four vectors of Iota that follow each other: the indices first, first + 1, ... of the lanes
// of the four vectors in a row.
template <class DI>
HWY_INLINE hn::Vec4<DI>
Iota4(DI di, hn::TFromD<DI> first)
{
    const auto lanes = static_cast<hn::TFromD<DI>>(hn::Lanes(di));

    return hn::Create4(
        di,
        hn::Iota(di, first),
        hn::Iota(di, first + lanes),
        hn::Iota(di, first + 2 * lanes),
        hn::Iota(di, first + 3 * lanes)
    );
}


// The same as MinByKey for the first N elements of the tuples of the keys and of the values: the
// pair (key, value) is the first candidate, so it is kept for equal keys, and then the elements
// 0, 1, ... N - 1 follow, each of which replaces the pair only if its key is strictly lower.
template <std::size_t N, class D, class DI, class V = hn::VFromD<D>, class VI = hn::VFromD<DI>>
HWY_INLINE void
MinByKey4(D, DI, hn::Vec4<D> keys, hn::Vec4<DI> values, V& key, VI& value)
{
    static_assert(N >= 1 && N <= 4);

    MinByKey(key, value, hn::Get4<0>(keys), hn::Get4<0>(values), key, value);
    if constexpr (N > 1) {
        MinByKey(key, value, hn::Get4<1>(keys), hn::Get4<1>(values), key, value);
    }
    if constexpr (N > 2) {
        MinByKey(key, value, hn::Get4<2>(keys), hn::Get4<2>(values), key, value);
    }
    if constexpr (N > 3) {
        MinByKey(key, value, hn::Get4<3>(keys), hn::Get4<3>(values), key, value);
    }
}


// The same as above, with the accumulator in memory: key_inout and value_inout are vectors of Lanes
// elements, which are loaded, merged with the elements of the tuples, and stored back.
template <std::size_t N, class D, class DI, typename T, typename TI>
HWY_INLINE void
MinByKey4(
    D d,
    DI di,
    hn::Vec4<D> keys,
    hn::Vec4<DI> values,
    T* HWY_RESTRICT key_inout,
    TI* HWY_RESTRICT value_inout
)
{
    auto key = hn::LoadU(d, key_inout);
    auto value = hn::LoadU(di, value_inout);

    MinByKey4<N>(d, di, keys, values, key, value);

    hn::StoreU(key, d, key_inout);
    hn::StoreU(value, di, value_inout);
}


// MinByKey4 for four rows: the tuples keys0 ... keys3 are merged, each with the same tuple of
// values, into the four accumulators in memory: the row r is the vectors of Lanes elements at
// key_inout + r * Lanes and value_inout + r * Lanes.
template <std::size_t N, class D, class DI, typename T, typename TI>
HWY_INLINE void
MinByKey4x4(
    D d,
    DI di,
    hn::Vec4<D> keys0,
    hn::Vec4<D> keys1,
    hn::Vec4<D> keys2,
    hn::Vec4<D> keys3,
    hn::Vec4<DI> values,
    T* HWY_RESTRICT key_inout,
    TI* HWY_RESTRICT value_inout
)
{
    const std::size_t lanes = hn::Lanes(d);

    MinByKey4<N>(d, di, keys0, values, key_inout + 0 * lanes, value_inout + 0 * lanes);
    MinByKey4<N>(d, di, keys1, values, key_inout + 1 * lanes, value_inout + 1 * lanes);
    MinByKey4<N>(d, di, keys2, values, key_inout + 2 * lanes, value_inout + 2 * lanes);
    MinByKey4<N>(d, di, keys3, values, key_inout + 3 * lanes, value_inout + 3 * lanes);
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
