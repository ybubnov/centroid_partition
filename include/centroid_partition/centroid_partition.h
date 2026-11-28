// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <limits>
#include <numbers>
#include <random>
#include <thread>
#include <vector>

#include <centroid_partition/random.h>
#include <centroid_partition/simd_math.h>


namespace centroid_partition {


/// Scaling policy of the E-means, which derive the hyperparameters of the algorithm from the
/// size of the problem. The default coefficients were fitted on the DEEP dataset, and are not
/// optimal for very low-dimensional and tiny datasets, so they can be overridden to fit another
/// dataset:
///
/// ```c++
/// centroid_partition::default_scaling_policy<float> policy;
/// policy.batch_c = 0.02;
///
/// centroid_partition::centroid_partition<float> clustering(k, dim, policy);
/// ```
///
/// \tparam T data type of the elements (float, double, etc.).
template <std::floating_point T> struct default_scaling_policy {
    /// The coefficient of the batch law, "knee at 0.2%", which gives the batch size B from the
    /// number of the clusters k, the number of the points n and the number of the epochs:
    /// B = batch_c * k^batch_k * n^batch_n * epochs^batch_t.
    T batch_c = 0.035;

    /// The exponent of the number of the clusters in the batch law, see \ref batch_c.
    T batch_k = 0.13;

    /// The exponent of the number of the points in the batch law, see \ref batch_c.
    T batch_n = 0.88;

    /// The exponent of the number of the epochs in the batch law, see \ref batch_c.
    T batch_t = 0.81;

    /// The number of the points, above which a dataset is large, and the batch size is divided by
    /// \ref large_dataset_divisor.
    std::size_t large_dataset = 2'000'000;

    /// The divisor of the batch size of a large dataset, see \ref large_dataset.
    T large_dataset_divisor = 8;

    /// The coefficient of the step law, which gives the peak step size a0 from the number of the
    /// clusters k, the batch size B, the number of the points n and the number of the epochs:
    /// a0 = step_c * k^step_k * B^step_b * n^step_n * epochs^step_t. The peak step size is capped
    /// just below one.
    T step_c = 0.824;

    /// The exponent of the number of the clusters in the step law, see \ref step_c.
    T step_k = -0.46;

    /// The exponent of the batch size in the step law, see \ref step_c.
    T step_b = 0.90;

    /// The exponent of the number of the points in the step law, see \ref step_c.
    T step_n = -0.45;

    /// The exponent of the number of the epochs in the step law, see \ref step_c.
    T step_t = -0.11;

    /// The fraction of the peak step size, which is left at the end of the cosine decay schedule.
    T step_epsilon = 0.1;

    /// Batch size rounded to the nearest power of two and capped at the dataset size.
    ///
    /// \param k the number of clusters.
    /// \param n the number of points in the dataset.
    /// \param epochs the number of epochs.
    std::size_t
    batch_size(std::size_t k, std::size_t n, std::size_t epochs) const
    {
        // clang-format off
        T batch = batch_c
            * std::pow(static_cast<T>(k), batch_k)
            * std::pow(static_cast<T>(n), batch_n)
            * std::pow(static_cast<T>(epochs), batch_t);
        // clang-format on
        if (n > large_dataset) {
            batch /= large_dataset_divisor;
        }

        const auto b = std::max(1uz, static_cast<std::size_t>(std::round(batch)));
        const auto lower = std::bit_floor(b);
        const auto upper = lower << 1;

        return std::min((b - lower < upper - b) ? lower : upper, n);
    }

    /// Peak step size of the cosine decay schedule of the scaling policy.
    ///
    /// \param k the number of clusters.
    /// \param batch the batch size B, as returned by \ref batch_size.
    /// \param n the number of points in the dataset.
    /// \param epochs the number of epochs.
    ///
    /// \return the peak step size, in the range (0, 1-eps].
    T
    alpha0(std::size_t k, std::size_t batch, std::size_t n, std::size_t epochs) const
    {
        // clang-format off
        const T alpha = step_c
            * std::pow(static_cast<T>(k), step_k)
            * std::pow(static_cast<T>(batch), step_b)
            * std::pow(static_cast<T>(n), step_n)
            * std::pow(static_cast<T>(epochs), step_t);
        // clang-format on

        return std::min(alpha, 1 - std::numeric_limits<T>::epsilon());
    }

    /// Total number of updates of the schedule, M = epochs * ceil(n / B): one update per batch,
    /// with ceil(n / B) batches in every epoch.
    ///
    /// \param batch the batch size, as returned by \ref batch_size.
    /// \param n the number of points in the dataset.
    /// \param epochs the number of epochs.
    ///
    /// \return the number of updates.
    std::size_t
    updates(std::size_t batch, std::size_t n, std::size_t epochs) const
    {
        return epochs * ((n + batch - 1) / batch);
    }

    /// Step size of the t-th step update: the cosine decay of the peak step size from alpha0
    /// at the first update to step_epsilon * alpha0 at the last one.
    ///
    ///     alpha(t) = alpha0 * (e + (1 - e) * 0.5 * (1 + cos(pi * t / M))), e = step_epsilon
    ///
    /// The decay factor of the exponential moving average is gamma(t) = 1 - alpha(t).
    ///
    /// \param alpha0 the peak step size, as returned by \ref alpha0.
    /// \param t the zero-based index of the update, in the range [0, M).
    /// \param updates the total number of updates M, as returned by \ref updates.
    ///
    /// \return the step size of the update.
    T
    alpha(T alpha0, std::size_t t, std::size_t updates) const
    {
        const T phase = std::numbers::pi_v<T> * static_cast<T>(t) / static_cast<T>(updates);
        const T cosine = (1 + std::cos(phase)) / 2;

        return alpha0 * (step_epsilon + (1 - step_epsilon) * cosine);
    }
};


namespace detail {


/// The smallest multiple of \p multiple that is not less than \p n.
constexpr std::size_t
round_up(std::size_t n, std::size_t multiple) noexcept
{
    return (n + multiple - 1) / multiple * multiple;
}


/// The function, which ranks the centroids for a point, and which is evaluated by the
/// `simd_search_nearest` kernel.
///
/// The score of a point x for the centroid c_j is ||c_j||^2 - 2 * x . c_j, and the lower score
/// ranks higher. It is the squared Euclidean distance without the term ||x||^2, which is the same
/// for every centroid, so the centroids are ranked in the same order as by the distance, while the
/// score itself is cheaper to compute.
///
/// The matrix of the centroids is transposed, so that one SIMD vector holds a coordinate of
/// consecutive centroids, and the bias of a centroid is its squared norm. The number of the
/// centroids is padded up to the number of lanes of a vector, and the padded centroids have an
/// infinite bias, so that they never rank first.
///
/// \tparam T Data type of the elements (float, double, etc.).
template <typename T> class centroid_ranking_function {
private:
    std::size_t _M_k;
    std::size_t _M_dim;
    std::size_t _M_k_padded;
    simd_matrix<T> _M_centroids;
    simd_vector<T> _M_bias;

public:
    /// The \ref centroid_ranking_function constructor. The centroids are zero until they are set.
    ///
    /// \param k The number of centroids.
    /// \param dim The dimensionality of a centroid.
    centroid_ranking_function(std::size_t k, std::size_t dim)
    : _M_k(k),
      _M_dim(dim),
      _M_k_padded(round_up(k, simd_lanes<T>())),
      _M_centroids(dim, _M_k_padded),
      _M_bias(_M_k_padded)
    {
        assert(k > 0 && dim > 0);

        _M_bias = std::numeric_limits<T>::infinity();
    }

    /// The number of centroids.
    std::size_t
    k() const noexcept
    {
        return _M_k;
    }

    /// The dimensionality of a centroid.
    std::size_t
    dim() const noexcept
    {
        return _M_dim;
    }

    /// Updates the parameters of the function from the centroids: writes the transposed centroids,
    /// and computes their squared norms for the bias.
    ///
    /// \param centroids The matrix of k x dim elements with the centroids in the rows.
    void
    set(const simd_matrix<T>& centroids)
    {
        assert(centroids.size0() == _M_k && centroids.size1() == _M_dim);

        for (std::size_t t = 0; t < _M_dim; ++t) {
            for (std::size_t j = 0; j < _M_k; ++j) {
                _M_centroids[t, j] = centroids[j, t];
            }
        }

        simd_matrix<T>::dot(centroids, centroids, _M_bias);
    }

    /// Updates the parameters of the function from the centroids of a row-major array.
    ///
    /// \param centroids The k x dim elements with the centroids in the rows.
    void
    set(const T* centroids)
    {
        // The matrix is a view, which is only read, so the constness of the data is dropped.
        set(simd_matrix<T>(const_cast<T*>(centroids), _M_k, _M_dim));
    }

    /// Finds the nearest centroid of every point.
    ///
    /// \param points The matrix with the points in the rows.
    /// \param indices The indices of the nearest centroids, one for every point.
    void
    operator()(const simd_matrix<T>& points, simd_vector<integer_type_t<T>>& indices) const
    {
        assert(points.size1() == _M_dim);
        assert(indices.size() == points.size0());

        simd_search_nearest(
            points.data(), points.size0(), _M_centroids.data(), _M_bias.data(), _M_k_padded, _M_dim,
            indices.data()
        );
    }
};


/// Assigns the points to the nearest centroids and accumulates the number of the points and the
/// sum of the points of every cluster, which is the step of the training on a batch of points.
///
/// The points are split into one contiguous block per worker, and every worker has its own counts
/// and sums, so that no synchronization is needed. The size of a block is rounded up to a multiple
/// of the block size of the kernel, so that a worker calls the kernel with full blocks of points,
/// except for the last call of the last worker. When there are only a few points, fewer workers
/// than available are used. The counts of the workers are the rows of a matrix, and the sums of
/// the workers are the consecutive blocks of rows of another matrix. They are added in the fixed
/// order afterwards, so that the result depends only on the number of workers and the points.
///
/// The result is returned as the views of the counts and the sums of the first worker, so that it
/// stays valid until the next call.
///
/// \tparam T Data type of the elements (float, double, etc.).
/// \tparam BlockSize The number of points, which are assigned to the centroids by a single call of
///         the kernel.
template <typename T, std::size_t BlockSize = 32> class centroid_partition_search {
private:
    centroid_ranking_function<T> _M_ranking;
    std::size_t _M_workers;
    simd_matrix<T> _M_partial_counts;
    simd_matrix<T> _M_partial_sums;

public:
    /// The number of the points and the sum of the points of every cluster.
    ///
    /// These are the views of the buffers of the object, which stay valid until
    /// the next call.
    struct result {
        simd_vector<T> counts;
        simd_matrix<T> sums;
    };

    /// The \ref centroid_partition_search constructor.
    ///
    /// \param k The number of clusters.
    /// \param dim The dimensionality of a point.
    /// \param workers The number of workers, the number of hardware threads by default.
    centroid_partition_search(
        std::size_t k,
        std::size_t dim,
        std::size_t workers = std::max<std::size_t>(1, std::thread::hardware_concurrency())
    )
    : _M_ranking(k, dim),
      _M_workers(workers),
      _M_partial_counts(workers, k),
      _M_partial_sums(workers * k, dim)
    {
        assert(workers > 0);
    }

    /// Sets the centroids, to which the points are assigned by the following calls.
    ///
    /// \param centroids The matrix of k x dim elements with the centroids in the rows.
    void
    set_centroids(const simd_matrix<T>& centroids)
    {
        _M_ranking.set(centroids);
    }

    /// Assigns the points to the nearest centroids, and computes the number of the points and the
    /// sum of the points of every cluster.
    ///
    /// \param points The matrix with the points in the rows.
    ///
    /// \return the counts and the sums, which stay valid until the next call.
    result
    operator()(const simd_matrix<T>& points)
    {
        assert(points.size1() == _M_ranking.dim());

        const std::size_t k = _M_ranking.k();

        // A block of points is the whole range of a worker, so the index of the block is the index
        // of the worker. The block is a multiple of the kernel block, and it is never empty.
        const std::size_t n = points.size0();
        const std::size_t share = std::max<std::size_t>(1, (n + _M_workers - 1) / _M_workers);
        const std::size_t block_size = round_up(share, BlockSize);

        // The workers, which do not get a block, are cleared as well, as the result is empty then.
        _M_partial_counts = T(0);
        _M_partial_sums = T(0);

        points.for_each_block(block_size, [&](std::size_t i, const simd_matrix<T>& block) {
            dispatch_search_nearest(i / block_size, block);
        });

        // In order to keep a number of memory low, accumulate the counts and the sums
        // into partial sums and counts dedicate for the worker 0.
        auto counts = _M_partial_counts[0];
        auto sums = _M_partial_sums.narrow(0, k);

        const std::size_t blocks = (n + block_size - 1) / block_size;
        for (std::size_t w = 1; w < blocks; ++w) {
            counts += _M_partial_counts[w];
            sums += _M_partial_sums.narrow(k * w, k);
        }

        return {counts, sums};
    }

private:
    /// Searches the nearest centroids for the range of points of a single worker, by the blocks of
    /// points, and adds the counts and the sums to those of the worker, which must be cleared.
    /// Workers write only to their own counts and sums, so the calls for different workers do not
    /// interfere.
    ///
    /// \param w The index of the worker.
    /// \param points The matrix with the points of the worker in the rows.
    void
    dispatch_search_nearest(std::size_t w, const simd_matrix<T>& points)
    {
        const std::size_t k = _M_ranking.k();

        // The counts and the sums of the worker.
        auto counts = _M_partial_counts[w];
        auto sums = _M_partial_sums.narrow(k * w, k);

        std::array<integer_type_t<T>, BlockSize> idx;
        const std::size_t n = points.size0();

        for (std::size_t start = 0; start < n; start += BlockSize) {
            const std::size_t length = std::min(BlockSize, n - start);
            const auto points_subset = points.narrow(start, length);

            simd_vector<integer_type_t<T>> block_indices(idx.data(), length);
            _M_ranking(points_subset, block_indices);

            // Every point is added to the sum of its cluster, a row of the matrix of sums.
            for (std::size_t i = 0; i < length; ++i) {
                counts[idx[i]] += T(1);
                sums[idx[i]] += points_subset[i];
            }
        }
    }
};


} // namespace detail


/// Searches the nearest centroid of every point.
///
/// The centroids are given to the constructor, and they do not change afterwards, so the call
/// operator is constant, and it can be called from several threads at once. The points are split
/// into the blocks, which are searched in parallel.
///
/// The points and the centroids are the rows of the row-major arrays, so that the range of the
/// points [first, last) consists of n * dim elements, and the centroids are k * dim elements:
///
/// ```c++
/// centroid_nearest_search search(k, dim, centroids);
/// search(points, points + n * dim, indices);
/// ```
///
/// \tparam T Data type of the elements (float or double).
/// \tparam BlockSize The number of points, which are assigned to the centroids by a single call of
///         the kernel, and which make a block of the parallel search.
template <std::floating_point T, std::size_t BlockSize = 32> class centroid_nearest_search {
private:
    detail::centroid_ranking_function<T> _M_ranking;

public:
    /// The type of the elements of the points and of the centroids.
    using value_type = T;

    /// The type of the index of a centroid, the unsigned integer as wide as the elements.
    using index_type = detail::integer_type_t<T>;

    /// The \ref centroid_nearest_search constructor.
    ///
    /// \param k The number of centroids.
    /// \param dim The dimensionality of a centroid.
    /// \param centroids The k x dim elements with the centroids in the rows. They are copied, and
    ///        the array is not needed after the call.
    centroid_nearest_search(std::size_t k, std::size_t dim, const T* centroids)
    : _M_ranking(k, dim)
    {
        _M_ranking.set(centroids);
    }

    /// Finds the index of the nearest centroid of every point.
    ///
    /// \param first The first element of the n x dim elements with the points in the rows.
    /// \param last The element after the last one, so that last - first is a multiple of dim.
    /// \param indices The n indices of the nearest centroids, one for every point.
    void
    operator()(const T* first, const T* last, index_type* indices) const
    {
        const std::size_t dim = _M_ranking.dim();
        const auto length = static_cast<std::size_t>(std::distance(first, last));
        assert(length % dim == 0);

        // The matrix is a view, which is only read, so the constness of the data is dropped.
        const detail::simd_matrix<T> points(const_cast<T*>(first), length / dim, dim);

        points.for_each_block(
            BlockSize,
            [&](std::size_t start, const detail::simd_matrix<T>& block) {
            detail::simd_vector<index_type> block_indices(indices + start, block.size0());
            _M_ranking(block, block_indices);
        }
        );
    }
};


/// The parameters of the training of
/// \ref centroid_partition::centroid_partition "centroid_partition".
///
/// \tparam T data type of the elements (float, double, etc.).
template <typename T> struct centroid_partition_options {
    /// The seed of the training: it sets the points, which the centroids are initialized with,
    /// the shuffle of the points in every epoch, and the draw of the donors of the revival.
    std::size_t seed = 1;

    /// The number of the epochs, an epoch is a pass over all the points in the random order.
    /// With no epochs there is no training, and the centroids are the points, which they were
    /// initialized with.
    std::size_t n_epochs = 100;

    /// A cluster is dead, if its count is below this fraction of the mean count of the clusters.
    /// The dead clusters are revived by splitting the clusters, which are alive, zero revives
    /// nothing.
    T revival_threshold = T(0.1);

    /// The relative perturbation of the centroid of a donor, when a dead cluster is revived: the
    /// centroids of the donor and of the dead cluster are the centroid of the donor multiplied by
    /// 1 + delta and 1 - delta, with the signs alternating along the dimensions.
    ///
    /// The delta must be small, so that the split stays local to the donor, and it is the machine
    /// epsilon of bfloat16 by default.
    T revival_delta = T(0x1p-7);

    /// The number of the batches between the revivals of the dead clusters, the batches
    /// are counted from the beginning of the training. Zero disables the revival.
    std::size_t revival_period = 5;
};


/// K-means clustering algorithm with exponential-moving-average centroid update algorithm.
///
/// The points and the centroids are the rows of the row-major arrays, so that the range of n points
/// [first, last) consists of n * dim elements, and the centroids are k * dim elements. The call
/// operator trains the centroids on the points, and either returns the centroids, or the indices
/// of the nearest centroids of the points, or both:
///
/// ```c++
/// using CentroidPartition = centroid_partition::centroid_partition<float>;
/// CentroidPartition clustering(5, 128);
///
/// std::vector<CentroidPartition::value_type> centroids(5 * 128);
/// std::vector<CentroidPartition::index_type> indices(n);
///
/// clustering(points, points + n * 128, centroids.data());
/// clustering(points, points + n * 128, indices.data());
/// clustering(points, points + n * 128, indices.data(), centroids.data());
/// ```
///
/// The centroids can be used afterwards to find the nearest centroids of other points, see
/// \ref centroid_nearest_search.
///
/// \tparam T data type of the elements (float, double, etc.).
/// \tparam ScalingPolicy the policy, which derives the hyperparameters from the size of the
///         problem.
template <std::floating_point T, typename ScalingPolicy = default_scaling_policy<T>>
class centroid_partition {
    // The tests reach the private members of the class through the accessor.
    friend struct centroid_partition_accessor;

private:
    centroid_partition_options<T> _M_options;
    detail::simd_matrix<T> _M_sums;
    detail::simd_vector<T> _M_counts;
    std::size_t _M_k;
    std::size_t _M_dim;

    // The factors of the sums of the children of a donor, see \ref revive_dead_clusters.
    detail::simd_vector<T> _M_perturb_left;
    detail::simd_vector<T> _M_perturb_right;

    ScalingPolicy _M_policy;

public:
    /// The type of the elements of the points and of the centroids.
    using value_type = T;

    /// The type of the index of a cluster, the unsigned integer as wide as the elements.
    using index_type = detail::integer_type_t<value_type>;

    /// The \ref centroid_partition::centroid_partition "centroid_partition" constructor with the
    /// default options and scaling policy.
    ///
    /// \param k The number of clusters to form.
    /// \param dim The dimensionality of a centroid.
    centroid_partition(std::size_t k, std::size_t dim)
    : centroid_partition(k, dim, centroid_partition_options<T>{}, ScalingPolicy{})
    {}

    /// The \ref centroid_partition::centroid_partition "centroid_partition" constructor with the
    /// default scaling policy.
    ///
    /// \param k The number of clusters to form.
    /// \param dim The dimensionality of a centroid.
    /// \param options The training parameters of the algorithm.
    centroid_partition(std::size_t k, std::size_t dim, const centroid_partition_options<T>& options)
    : centroid_partition(k, dim, options, ScalingPolicy{})
    {}

    /// The \ref centroid_partition::centroid_partition "centroid_partition" constructor with the
    /// default options.
    ///
    /// \param k The number of clusters to form.
    /// \param dim The dimensionality of a centroid.
    /// \param policy The scaling policy, which derives the batch size and the step of the moving
    ///        average from the size of the problem.
    centroid_partition(std::size_t k, std::size_t dim, const ScalingPolicy& policy)
    : centroid_partition(k, dim, centroid_partition_options<T>{}, policy)
    {}

    /// The \ref centroid_partition::centroid_partition "centroid_partition" constructor with the
    /// custom options and scaling policy.
    ///
    /// \param k The number of clusters to form.
    /// \param dim The dimensionality of a centroid.
    /// \param options The training parameters of the algorithm.
    /// \param policy The scaling policy, which derives the batch size and the step of the moving
    ///        average from the size of the problem.
    centroid_partition(
        std::size_t k,
        std::size_t dim,
        const centroid_partition_options<T>& options,
        const ScalingPolicy& policy
    )
    : _M_options(options),
      _M_sums(k, dim),
      _M_counts(k),
      _M_k(k),
      _M_dim(dim),
      _M_perturb_left(dim),
      _M_perturb_right(dim),
      _M_policy(policy)
    {
        // The perturbation alternates along the dimensions, and the factors are halved, since a
        // child has the half of the sum of the donor.
        const T delta = _M_options.revival_delta;
        for (std::size_t d = 0; d < dim; ++d) {
            const T sign = (d % 2 == 0) ? T(1) : T(-1);
            _M_perturb_left[d] = (1 + sign * delta) / 2;
            _M_perturb_right[d] = (1 - sign * delta) / 2;
        }
    }

    /// The options of the training, which the clustering was constructed with.
    const centroid_partition_options<T>&
    options() const noexcept
    {
        return _M_options;
    }

    /// Trains the centroids on the points, and finds the nearest centroid of every point.
    ///
    /// \param first The first point of the n x dim points, where n is not less than the
    ///        number of clusters.
    /// \param last The point after the last one, so that last - first is a multiple of dim.
    /// \param indices The n indices of the nearest centroids, one for every point.
    void
    operator()(const value_type* first, const value_type* last, index_type* indices)
    {
        detail::simd_matrix<T> centroids(_M_k, _M_dim);

        (*this)(first, last, centroids.data());

        centroid_nearest_search<T> nearest_search(_M_k, _M_dim, centroids.data());
        nearest_search(first, last, indices);
    }

    /// Trains the centroids on the points, and finds the nearest centroid of every point.
    ///
    /// \param first The first point of the n x dim points, where n is not less than the
    ///        number of clusters.
    /// \param last The point after the last one, so that last - first is a multiple of dim.
    /// \param indices The n indices of the nearest centroids, one for every point.
    /// \param centroids The k x dim centroids, to which the indices refer.
    void
    operator()(
        const value_type* first, const value_type* last, index_type* indices, value_type* centroids
    )
    {
        (*this)(first, last, centroids);

        centroid_nearest_search<T> nearest_search(_M_k, _M_dim, centroids);
        nearest_search(first, last, indices);
    }

    /// Trains the centroids on the points.
    ///
    /// The centroids are initialized with randomly chosen points. The points are split into the
    /// batches defined by the scaling policy. The batches of a fresh shuffle of the points update
    /// the exponential moving average of the centroids.
    ///
    /// The clusters, which stop receiving the points, are revived every few batches. The centroids
    /// are finally replaced by the means of the points, which were assigned to them in the last
    /// epoch, and the centroids of the clusters without such points are left as they are.
    ///
    /// \param first The first point of the n x dim points, where n is not less than the
    ///        number of clusters.
    /// \param last The point after the last one, so that last - first is a multiple of dim.
    /// \param centroids The k x dim centroids, to which the indices refer.
    void
    operator()(const value_type* first, const value_type* last, value_type* centroids)
    {
        // The range consists of the elements of the points, which are the rows of the matrix.
        const auto size = static_cast<std::size_t>(std::distance(first, last)) / _M_dim;

        // The matrix is a view, which is only read, so the constness of the data is dropped.
        detail::simd_matrix<T> inputs(const_cast<value_type*>(first), size, _M_dim);

        const auto B = batch_size(size);
        const auto a0 = alpha0(B, size);
        const auto M = updates(B, size);

        const auto count_init = static_cast<T>(std::pow(10, -10));
        _M_counts = count_init;
        _M_sums = count_init;

        // Random initialization of the centroids from the input data.
        detail::random_choose centroid_selection(size, _M_k, _M_options.seed);
        for (auto k = 0uz; k < _M_k; ++k) {
            _M_sums[k] *= inputs[centroid_selection()];
        }

        detail::simd_matrix<T> moving_centroids(centroids, _M_k, _M_dim);
        detail::simd_matrix<T> batch(B, _M_dim);
        detail::centroid_partition_search<T> partition_search(_M_k, _M_dim);
        std::mt19937_64 revival_rng(_M_options.seed);

        // The number and the sum of the points of every cluster in the last epoch, from which the
        // final centroids are computed.
        detail::simd_vector<T> last_counts(_M_k);
        detail::simd_matrix<T> last_sums(_M_k, _M_dim);

        // One update per batch, with ceil(size / B) batches in every epoch.
        for (auto epoch = 0uz, t = 0uz; epoch < _M_options.n_epochs; ++epoch) {
            const bool last_epoch = epoch + 1 == _M_options.n_epochs;

            // A fresh shuffle of the points in every epoch, and the batches are its consecutive
            // pieces, which are gathered into the contiguous matrix.
            detail::random_shuffle shuffle(size, _M_options.seed + epoch);

            for (auto start = 0uz; start < size; start += B, ++t) {
                // The view is cut to the rows of the buffer, so the last batch of an epoch is
                // shorter, when B does not divide the number of points.
                auto points = batch.narrow(0, size - start);
                for (auto row = 0uz; row < points.size0(); ++row) {
                    points[row] = inputs[shuffle()];
                }

                moving_centroids = _M_sums;
                moving_centroids /= _M_counts;

                // The number of the points and the sum of the points of every cluster.
                partition_search.set_centroids(moving_centroids);
                const auto [counts, sums] = partition_search(points);

                // The counts and the sums are the views of the buffers of the search, so they are
                // added before the next call.
                if (last_epoch) {
                    last_counts += counts;
                    last_sums += sums;
                }

                const T gamma = 1 - alpha(a0, t, M);
                exponential_moving_average_update(counts, sums, gamma);

                // The batches are counted from one, so there is no revival after the first batch.
                if (_M_options.revival_period > 0 && (t + 1) % _M_options.revival_period == 0) {
                    revive_dead_clusters(revival_rng);
                }
            }
        }

        // The loop writes the centroids before every batch, so write them after the last update.
        moving_centroids = _M_sums;
        moving_centroids /= _M_counts;

        // The centroid of a cluster is the mean of the points, which were assigned to it in the
        // last epoch. The cluster without such points keeps its centroid of the moving average.
        for (auto j = 0uz; j < _M_k; ++j) {
            if (last_counts[j] > 0) {
                moving_centroids[j] = last_sums[j];
                moving_centroids[j] /= last_counts[j];
            }
        }
    }

private:
    /// Batch size scaling law, rounded to the nearest power of two and capped at the dataset size.
    ///
    /// \param size the number of points in the dataset.
    std::size_t
    batch_size(std::size_t size) const
    {
        return _M_policy.batch_size(_M_k, size, _M_options.n_epochs);
    }

    /// Peak step size of the cosine decay schedule of the scaling law.
    ///
    /// \param batch the batch size B, as returned by `ScalingPolicy::batch_size` method.
    /// \param size the number of points in the dataset.
    ///
    /// \return the peak step size, below one.
    T
    alpha0(std::size_t batch, std::size_t size) const
    {
        return _M_policy.alpha0(_M_k, batch, size, _M_options.n_epochs);
    }

    /// Total number of updates of the schedule.
    ///
    /// \param batch the batch size B, as returned by `ScalingPolicy::batch_size` method.
    /// \param size the number of points in the dataset.
    std::size_t
    updates(std::size_t batch, std::size_t size) const
    {
        return _M_policy.updates(batch, size, _M_options.n_epochs);
    }

    /// Step size of the t-th update of the cosine decay schedule.
    ///
    /// \param peak the peak step size, as returned by `ScalingPolicy::alpha0`.
    /// \param t the zero-based index of the update.
    /// \param total the total number of updates, as returned by `ScalingPolicy::updates`.
    T
    alpha(T peak, std::size_t t, std::size_t total) const
    {
        return _M_policy.alpha(peak, t, total);
    }

    /// Blends the statistics of a batch into the accumulated counts and sums of the clusters with
    /// the exponential moving average,
    ///
    /// \f[ N_j = \gamma N_j + (1 - \gamma) n_j \f]
    /// \f[ S_j = \gamma S_j + (1 - \gamma) s_j \f]
    ///
    /// \param counts the number n_j of the points of every cluster in the batch.
    /// \param sums the sum s_j of the points of every cluster in the batch, in the rows.
    /// \param gamma the decay factor of the average.
    void
    exponential_moving_average_update(
        const detail::simd_vector<T>& counts, const detail::simd_matrix<T>& sums, T gamma
    )
    {
        const T beta = 1 - gamma;

        _M_counts *= gamma;
        _M_counts.add_(counts, beta);

        _M_sums *= gamma;
        _M_sums.add_(sums, beta);
    }

    /// Rebuilds the dead clusters by splitting the donor clusters.
    ///
    /// A cluster is dead, if its count is below the revival threshold of the options times the mean
    /// count. A donor is drawn for every dead cluster without replacement, with the probability
    /// proportional to its count, and only the live clusters can be donors. The centroid c of the
    /// donor is perturbed in two opposite ways,
    ///
    /// \f[ c_{dead} = c \odot [1 + \delta, 1 - \delta, \dots], \quad
    ///      c_{donor} = c \odot [1 - \delta, 1 + \delta, \dots] \f]
    ///
    /// where \f$ \delta \f$ is the revival delta of the options. Both children get the half of the
    /// count of the donor, and their sums are written back as the centroid times the count. Every
    /// donor is used once, so there are no more revivals than the live clusters.
    ///
    /// \param rng The random number generator, which draws the donors.
    void
    revive_dead_clusters(std::mt19937_64& rng)
    {
        T total = 0;
        for (std::size_t j = 0; j < _M_k; ++j) {
            total += _M_counts[j];
        }

        const T limit = _M_options.revival_threshold * total / static_cast<T>(_M_k);

        // Only the live clusters can be donors, so the weights of the dead ones are zero.
        std::vector<std::size_t> dead;
        std::vector<T> weights(_M_k, T(0));
        for (auto j = 0uz; j < _M_k; ++j) {
            if (_M_counts[j] < limit) {
                dead.push_back(j);
            } else {
                weights[j] = _M_counts[j];
            }
        }

        // Every donor is used once, so there are as many revivals as the donors.
        const auto revived = std::min(dead.size(), _M_k - dead.size());

        for (auto i = 0uz; i < revived; ++i) {
            std::discrete_distribution<std::size_t> donor_select(weights.begin(), weights.end());
            const auto donor = donor_select(rng);
            weights[donor] = 0;

            const auto j = dead[i];

            // The sum of a child is its centroid times its count, c * N / 2, and since c = S / N,
            // it is the half of the sum of the donor, perturbed in the opposite ways.
            const T half = _M_counts[donor] / 2;
            _M_sums[j] = _M_sums[donor];
            _M_sums[j] *= _M_perturb_left;
            _M_sums[donor] *= _M_perturb_right;

            _M_counts[j] = half;
            _M_counts[donor] = half;
        }
    }
};


} // namespace centroid_partition
