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

#include <hwy/highway.h>


HWY_BEFORE_NAMESPACE();
namespace centroid_partition {
namespace HWY_NAMESPACE {


namespace hn = hwy::HWY_NAMESPACE;


template <class V, class VI>
HWY_INLINE auto
ReduceArgMin(V best, VI index)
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
MergeArgMin(V scores, VI ids, V& best, VI& index)
{
    const auto lower = hn::Lt(scores, best);
    best = hn::IfThenElse(lower, scores, best);
    index = hn::IfThenElse(hn::RebindMask(hn::DFromV<VI>(), lower), ids, index);
}


} // namespace HWY_NAMESPACE
} // namespace centroid_partition
HWY_AFTER_NAMESPACE();

#endif // CENTROID_PARTITION_HWY_REDUCE_INL_H_
