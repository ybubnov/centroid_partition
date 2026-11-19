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
#include <cstdint>
#include <execution>
#include <limits>
#include <memory>
#include <numbers>
#include <random>
#include <ranges>
#include <thread>
#include <type_traits>
#include <vector>


namespace centroid_partition {


namespace detail {


template <typename T>
void
simd_sub(const T* a, const T* b, T* out, std::size_t n);


template <typename T>
void
simd_add(const T* a, const T* b, T* out, std::size_t n);


template <typename T>
void
simd_mul(const T* a, const T* b, T* out, std::size_t n);


template <typename T>
void
simd_mul(T* a, std::size_t n, T value);


/// Divides the vector by a scalar, out[i] = a[i] / value. The output can be the vector itself.
template <typename T>
void
simd_div(const T* a, T value, T* out, std::size_t n);


template <typename T>
void
simd_store(T* a, std::size_t n, const T& value);


template <typename T>
void
simd_store(T* dst, const T* src, std::size_t n);


template <typename T>
void
simd_square(T* a, std::size_t n);


template <typename T>
T
simd_dot(const T* a, const T* b, std::size_t n);


/// Adds the scaled vector to another one, y += a * x element-wise. The vectors must not overlap.
template <typename T>
void
simd_fma(T* y, const T* x, std::size_t n, T a);


/// The number of elements of a SIMD vector on the target selected at run time.
template <typename T>
std::size_t
simd_lanes();


/// The type of the index of a cluster. It is as wide as the elements, since the lanes of the
/// index vectors of simd_search_nearest have the same width as the lanes of the data.
template <typename T>
using index_t = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;


/// Assigns every point to the nearest centroid.
///
/// \param points The n points, in the rows of the row-major matrix of n x dim elements.
/// \param n The number of points.
/// \param centers Rhe transposed centroids, the row-major matrix of dim x k_padded elements.
/// \param bias The squared norms of the centroids, k_padded elements, infinite for the padding.
/// \param k_padded The number of centroids padded up to a multiple of simd_lanes.
/// \param dim The dimensionality of the points and of the centroids.
/// \param out The n indices of the nearest centroids.
template <typename T>
void
simd_search_nearest(
    const T* points,
    std::size_t n,
    const T* centers,
    const T* bias,
    std::size_t k_padded,
    std::size_t dim,
    index_t<T>* out
);


/// The smallest multiple of \p multiple that is not less than \p n.
constexpr std::size_t
round_up(std::size_t n, std::size_t multiple) noexcept
{
    return (n + multiple - 1) / multiple * multiple;
}


/// Random choice of k distinct integers out of [0, n), generated one at a time.
///
/// Every call of the operator produces the next chosen integer using selection sampling (Knuth,
/// Algorithm S): the integers come in ascending order, every k-subset is equally likely, and no
/// memory proportional to n is needed.
class random_choose {
private:
    std::size_t _M_n;
    std::size_t _M_k;
    std::size_t _M_next = 0;
    std::size_t _M_chosen = 0;
    std::mt19937_64 _M_rng;

public:
    /// The \ref random_choose constructor.
    ///
    /// \param n the number of integers to choose from.
    /// \param k the number of integers to choose, must not exceed \p n.
    /// \param seed the seed of the random choice.
    random_choose(std::size_t n, std::size_t k, std::uint64_t seed)
    : _M_n(n),
      _M_k(k),
      _M_rng(seed)
    {
        assert(k <= n);
    }

    /// The number of integers to choose.
    std::size_t
    size() const noexcept
    {
        return _M_k;
    }

    /// The next chosen integer, in the range [0, n). It must be called at most size() times.
    std::size_t
    operator()()
    {
        assert(_M_chosen < _M_k);

        for (;; ++_M_next) {
            std::uniform_int_distribution<std::size_t> dist(0, _M_n - _M_next - 1);
            if (dist(_M_rng) < _M_k - _M_chosen) {
                ++_M_chosen;
                return _M_next++;
            }
        }
    }
};


/// Random shuffle of the integers [0, n), generated one at a time without materializing an
/// array of n elements.
///
/// Every call of the operator produces the next element of a pseudorandom permutation, which is
/// a balanced Feistel network over the smallest power-of-four domain that covers n, with cycle
/// walking to map it back onto [0, n).
class random_shuffle {
private:
    static constexpr std::size_t rounds = 4;

    std::uint64_t _M_n;
    unsigned _M_half_bits;
    std::uint64_t _M_mask;
    std::array<std::uint64_t, rounds> _M_keys;
    std::uint64_t _M_next = 0;

    // The finalizer of splitmix64.
    static constexpr std::uint64_t
    mix(std::uint64_t x) noexcept
    {
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }

    std::uint64_t
    feistel(std::uint64_t x) const noexcept
    {
        auto left = x >> _M_half_bits;
        auto right = x & _M_mask;

        for (const auto key : _M_keys) {
            const auto next = left ^ (mix(right ^ key) & _M_mask);
            left = right;
            right = next;
        }

        return (left << _M_half_bits) | right;
    }

public:
    /// The \ref random_shuffle constructor.
    ///
    /// \param n the number of elements to shuffle.
    /// \param seed the seed of the permutation, a different seed gives a different shuffle.
    random_shuffle(std::size_t n, std::uint64_t seed)
    : _M_n(n),
      _M_half_bits(std::max(1u, (static_cast<unsigned>(std::bit_width(n - (n > 0))) + 1) / 2)),
      _M_mask((std::uint64_t{1} << _M_half_bits) - 1),
      _M_keys()
    {
        for (std::size_t k = 0; k < rounds; ++k) {
            _M_keys[k] = mix(seed + (k + 1) * 0x9e3779b97f4a7c15ull);
        }
    }

    /// The number of elements of the permutation.
    std::size_t
    size() const noexcept
    {
        return _M_n;
    }

    /// The next element of the shuffled sequence of the integers [0, n). It must be called at
    /// most size() times.
    std::size_t
    operator()() noexcept
    {
        assert(_M_next < _M_n);

        auto x = _M_next++;
        do {
            x = feistel(x);
        } while (x >= _M_n);

        return static_cast<std::size_t>(x);
    }
};


template <typename T> struct simd_vector {
    using value_type = T;

    std::shared_ptr<T> _M_owner;
    T* _M_data;
    std::size_t _M_size;

    simd_vector(std::size_t size)
    : _M_owner(new T[size](), std::default_delete<T[]>()),
      _M_data(_M_owner.get()),
      _M_size(size)
    {}

    simd_vector(T* data, std::size_t size)
    : _M_data(data),
      _M_size(size)
    {}

    // Copy construction shares the storage, while copy assignment copies the values.
    simd_vector(const simd_vector&) = default;

    std::size_t
    size() const noexcept
    {
        return _M_size;
    }

    inline T*
    data() noexcept
    {
        return _M_data;
    }

    inline const T*
    data() const noexcept
    {
        return _M_data;
    }

    inline T&
    operator[](std::size_t i)
    {
        return *(data() + i);
    }

    inline const T&
    operator[](std::size_t i) const
    {
        return *(data() + i);
    }

    simd_vector
    operator-(const simd_vector& v) const
    {
        simd_vector result(_M_size);
        simd_sub(data(), v.data(), result.data(), _M_size);
        return result;
    }

    simd_vector
    operator*(const simd_vector& v) const
    {
        simd_vector result(_M_size);
        simd_mul(data(), v.data(), result.data(), _M_size);
        return result;
    }

    simd_vector&
    operator*=(const T& value)
    {
        simd_mul(data(), _M_size, value);
        return *this;
    }

    simd_vector&
    operator*=(const simd_vector& v)
    {
        simd_mul(data(), v.data(), data(), _M_size);
        return *this;
    }

    simd_vector&
    operator+=(const simd_vector& v)
    {
        simd_add(data(), v.data(), data(), _M_size);
        return *this;
    }

    simd_vector&
    operator=(const T& value)
    {
        simd_store(data(), _M_size, value);
        return *this;
    }

    simd_vector&
    // cppcheck-suppress operatorEqVarError
    operator=(const simd_vector & v)
    {
        simd_store(data(), v.data(), _M_size);
        return *this;
    }

    simd_vector&
    square_()
    {
        simd_square(data(), size());
        return *this;
    }

    /// Adds \ref v, scaled by \ref alpha, to a vector in-place.
    ///
    /// \param v The vector to add.
    /// \param alpha The scale of the vector.
    simd_vector&
    add_(const simd_vector& v, const T& alpha)
    {
        simd_fma(data(), v.data(), size(), alpha);
        return *this;
    }

    /// Dot product with another vector.
    T
    dot(const simd_vector& v) const
    {
        return simd_dot(data(), v.data(), _M_size);
    }
};


template <typename T> struct simd_matrix {
    using value_type = T;

    std::shared_ptr<T> _M_owner;
    T* _M_data;
    std::size_t _M_size0;
    std::size_t _M_size1;

    simd_matrix(std::size_t size0, std::size_t size1)
    : _M_owner(new T[size0 * size1], std::default_delete<T[]>()),
      _M_data(_M_owner.get()),
      _M_size0(size0),
      _M_size1(size1)
    {}

    simd_matrix(T* data, std::size_t size0, std::size_t size1)
    : _M_data(data),
      _M_size0(size0),
      _M_size1(size1)
    {}

    T*
    data() noexcept
    {
        return _M_data;
    }

    const T*
    data() const noexcept
    {
        return _M_data;
    }

    inline T&
    operator[](std::size_t i, std::size_t j)
    {
        return *(data() + _M_size1 * i + j);
    }

    inline const T&
    operator[](std::size_t i, std::size_t j) const
    {
        return *(data() + _M_size1 * i + j);
    }

    simd_vector<T>
    operator[](std::size_t i)
    {
        return simd_vector<T>(data() + _M_size1 * i, _M_size1);
    }

    const simd_vector<T>
    operator[](std::size_t i) const
    {
        return at(i);
    }

    const simd_vector<T>
    at(std::size_t i) const
    {
        // The view is constant, so that the elements are not modified through it.
        return simd_vector<T>(const_cast<T*>(data()) + _M_size1 * i, _M_size1);
    }

    // Copy construction shares the storage, while copy assignment copies the values.
    simd_matrix(const simd_matrix&) = default;

    simd_matrix&
    // cppcheck-suppress operatorEqVarError
    operator=(const simd_matrix & m)
    {
        simd_store(data(), m.data(), _M_size0 * _M_size1);
        return *this;
    }

    simd_matrix&
    operator=(const T& value)
    {
        simd_store(data(), _M_size0 * _M_size1, value);
        return *this;
    }

    simd_matrix&
    operator*=(const T& value)
    {
        simd_mul(data(), _M_size0 * _M_size1, value);
        return *this;
    }

    simd_matrix&
    operator+=(const simd_matrix& m)
    {
        assert(_M_size0 == m._M_size0 && _M_size1 == m._M_size1);

        simd_add(data(), m.data(), data(), _M_size0 * _M_size1);
        return *this;
    }

    /// Adds \ref m, scaled by \ref alpha, to a matrix in-place.
    ///
    /// \param m The matrix to add.
    /// \param alpha The scale of the matrix.
    simd_matrix&
    add_(const simd_matrix& m, const T& alpha)
    {
        simd_fma(data(), m.data(), _M_size0 * _M_size1, alpha);
        return *this;
    }

    /// Divides every row of the matrix by the corresponding element of the vector, in place.
    ///
    /// \param d the divisors, one for every row.
    simd_matrix&
    operator/=(const simd_vector<T>& d)
    {
        assert(d.size() == _M_size0);

        // Every row has its own divisor, so the matrix is divided row by row.
        for (std::size_t i = 0; i < _M_size0; ++i) {
            T* row = data() + _M_size1 * i;
            simd_div(row, d[i], row, _M_size1);
        }
        return *this;
    }

    simd_matrix&
    square_()
    {
        simd_square(data(), _M_size0 * _M_size1);
        return *this;
    }

    /// Row-wise dot product of two matrices of the same shape, written into a vector.
    ///
    /// \param a The first matrix.
    /// \param b The second matrix.
    /// \param result The vector, which gets the dot product of every pair of rows.
    static void
    dot(const simd_matrix& a, const simd_matrix& b, simd_vector<T>& result)
    {
        a.for_each([&](std::size_t i, const auto& vec) { result[i] = vec.dot(b[i]); });
    }

    /// The view of the rows [start, start + length) of the matrix, the length is cut to the number
    /// of the remaining rows. The view shares the elements with the matrix, and writes through.
    simd_matrix<T>
    narrow(std::size_t start, std::size_t length)
    {
        assert(start < _M_size0);

        auto size0 = start + length < _M_size0 ? length : _M_size0 - start;
        return simd_matrix<T>(data() + _M_size1 * start, size0, _M_size1);
    }

    /// The constant view of the rows [start, start + length) of the matrix, the length is cut to
    /// the number of the remaining rows.
    const simd_matrix<T>
    narrow(std::size_t start, std::size_t length) const
    {
        return const_cast<simd_matrix*>(this)->narrow(start, length);
    }

    inline std::size_t
    size0() const noexcept
    {
        return _M_size0;
    }

    inline std::size_t
    size1() const noexcept
    {
        return _M_size1;
    }

    /// Calls the function in parallel for the blocks of consecutive rows of the matrix. The
    /// function is called with the index of the first row of a block and with the matrix view
    /// of the rows of the block. The last block can be shorter than the other ones.
    ///
    /// \param block_size The number of rows in a block.
    /// \param func The function, which is called for every block.
    template <typename BlockFunc>
    void
    for_each_block(std::size_t block_size, BlockFunc func) const
    {
        assert(block_size > 0);

        const std::size_t blocks = (_M_size0 + block_size - 1) / block_size;
        const auto indices = std::views::iota(0ul, blocks);

        std::for_each(std::execution::par, indices.begin(), indices.end(), [&](std::size_t b) {
            const std::size_t start = b * block_size;
            func(start, narrow(start, block_size));
        });
    }

private:
    template <typename UnaryFunc>
    void
    for_each(UnaryFunc func) const
    {
        const auto indices = std::views::iota(0ul, _M_size0);
        std::for_each(std::execution::par, indices.begin(), indices.end(), [&](std::size_t i) {
            const auto row = at(i);
            func(i, row);
        });
    }
};


/// Assigns the points to the nearest centroids and accumulates the number of the points and the
/// sum of the points of every cluster.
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
/// The scoring parameters of the simd_search_nearest kernel are updated from the centroids at the
/// beginning of every call. These are the transposed matrix of the centroids, so that one SIMD
/// vector holds a coordinate of consecutive centroids, and the bias of every centroid, which is its
/// squared norm. The number of the centroids is padded up to the number of lanes of a vector, and
/// the padded centroids have an infinite bias, so that none of the points is ever assigned to them.
///
/// \tparam T Data type of the elements (float, double, etc.).
/// \tparam BlockSize The number of points, which are assigned to the centroids by a single call of
///         the kernel.
template <typename T, std::size_t BlockSize = 32> class centroid_nearest_search {
private:
    std::size_t _M_k;
    std::size_t _M_dim;
    std::size_t _M_k_padded;
    std::size_t _M_workers;
    simd_matrix<T> _M_centers;
    simd_vector<T> _M_bias;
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

    /// The \ref centroid_nearest_search constructor.
    ///
    /// \param k The number of clusters.
    /// \param dim The dimensionality of a point.
    /// \param workers The number of workers, the number of hardware threads by default.
    centroid_nearest_search(
        std::size_t k,
        std::size_t dim,
        std::size_t workers = std::max(1u, std::thread::hardware_concurrency())
    )
    : _M_k(k),
      _M_dim(dim),
      _M_k_padded(round_up(k, simd_lanes<T>())),
      _M_workers(workers),
      _M_centers(dim, _M_k_padded),
      _M_bias(_M_k_padded),
      _M_partial_counts(workers, k),
      _M_partial_sums(workers * k, dim)
    {
        assert(workers > 0);

        _M_centers = T(0);
        _M_bias = std::numeric_limits<T>::infinity();
    }

    /// Assigns the points to the nearest of the centroids, in parallel, by the blocks of points.
    ///
    /// \param points the matrix with the points in the rows.
    /// \param centroids the matrix of k x dim elements with the centroids in the rows.
    /// \param out the indices of the nearest centroids, one for every point.
    void
    assign(const simd_matrix<T>& points, const simd_matrix<T>& centroids, index_t<T>* out)
    {
        assert(points.size1() == _M_dim);

        update_scoring_params(centroids);
        points.for_each_block(BlockSize, [&](std::size_t start, const simd_matrix<T>& rows) {
            simd_search_nearest(
                rows.data(), rows.size0(), _M_centers.data(), _M_bias.data(), _M_k_padded, _M_dim,
                out + start
            );
        });
    }

    /// Assigns the points to the nearest of the centroids, and computes the number of the points
    /// and the sum of the points of every cluster.
    ///
    /// \param points The matrix with the points in the rows.
    /// \param centroids The matrix of k x dim elements with the centroids in the rows.
    ///
    /// \return the counts and the sums, which stay valid until the next call.
    result
    operator()(const simd_matrix<T>& points, const simd_matrix<T>& centroids)
    {
        assert(points.size1() == _M_dim);

        update_scoring_params(centroids);

        // A block of points is the whole range of a worker, so the index of the block is the index
        // of the worker. The block is a multiple of the kernel block, and it is never empty.
        const std::size_t n = points.size0();
        const std::size_t share = std::max(1ul, (n + _M_workers - 1) / _M_workers);
        const std::size_t block_size = round_up(share, BlockSize);

        // The workers, which do not get a block, are cleared as well, as the result is empty then.
        _M_partial_counts = T(0);
        _M_partial_sums = T(0);

        points.for_each_block(block_size, [&](std::size_t i, const simd_matrix<T>& block) {
            dispatch_nearest_search(i / block_size, block);
        });

        // In order to keep a number of memory low, accumulate the counts and the sums
        // into partial sums and counts dedicate for the worker 0.
        auto counts = _M_partial_counts[0];
        auto sums = _M_partial_sums.narrow(0, _M_k);

        const std::size_t blocks = (n + block_size - 1) / block_size;
        for (std::size_t w = 1; w < blocks; ++w) {
            counts += _M_partial_counts[w];
            sums += _M_partial_sums.narrow(_M_k * w, _M_k);
        }

        return {counts, sums};
    }

private:
    /// Updates the scoring parameters of the kernel from the centroids: writes the transposed
    /// centroids, and computes their squared norms for the bias.
    ///
    /// \param c the matrix of k x dim elements with the centroids in the rows.
    void
    update_scoring_params(const simd_matrix<T>& c)
    {
        assert(c.size0() == _M_k && c.size1() == _M_dim);

        for (std::size_t t = 0; t < _M_dim; ++t) {
            for (std::size_t j = 0; j < _M_k; ++j) {
                _M_centers[t, j] = c[j, t];
            }
        }

        simd_matrix<T>::dot(c, c, _M_bias);
    }

    /// Searches the nearest centroids for the range of points of a single worker, by the blocks of
    /// points, and adds the counts and the sums to those of the worker, which must be cleared.
    /// Workers write only to their own counts and sums, so the calls for different workers do not
    /// interfere.
    ///
    /// \param w the index of the worker.
    /// \param points the matrix with the points of the worker in the rows.
    void
    dispatch_nearest_search(std::size_t w, const simd_matrix<T>& points)
    {
        // The counts and the sums of the worker.
        auto counts = _M_partial_counts[w];
        auto sums = _M_partial_sums.narrow(_M_k * w, _M_k);

        std::array<index_t<T>, BlockSize> idx;
        const std::size_t n = points.size0();

        for (std::size_t start = 0; start < n; start += BlockSize) {
            const std::size_t length = std::min(BlockSize, n - start);
            const auto points_subset = points.narrow(start, length);

            simd_search_nearest(
                points_subset.data(), length, _M_centers.data(), _M_bias.data(), _M_k_padded,
                _M_dim, idx.data()
            );

            // Every point is added to the sum of its cluster, a row of the matrix of sums.
            for (std::size_t i = 0; i < length; ++i) {
                counts[idx[i]] += T(1);
                sums[idx[i]] += points_subset[i];
            }
        }
    }
};


} // namespace detail


/// Scaling policy of the E-means, which derive the hyperparameters of the algorithm from the
/// size of the problem. The coefficients were fitted on the DEEP dataset, and are not optimal
/// for very low-dimensional and tiny datasets.
///
/// \tparam T data type of the elements (float, double, etc.).
template <std::floating_point T> struct default_scaling_policy {
    // Batch law, "knee at 0.2%": B = c * k^(a_k) * n^(a_n) * T^(a_T).
    static constexpr T batch_c = 0.035;
    static constexpr T batch_k = 0.13;
    static constexpr T batch_n = 0.88;
    static constexpr T batch_t = 0.81;

    // For larger datasets, batch size is divided by 8.
    static constexpr std::size_t large_dataset = 2'000'000;
    static constexpr T large_dataset_divisor = 8;

    // Step law: a0 = c * k^(a_k) * B^(a_B) * n^(a_n) * T^(a_T).
    static constexpr T step_c = 0.824;
    static constexpr T step_k = -0.46;
    static constexpr T step_b = 0.90;
    static constexpr T step_n = -0.45;
    static constexpr T step_t = -0.11;

    // Fraction of the peak step size left at the end of the cosine decay schedule.
    static constexpr T step_epsilon = 0.1;

    // The peak step size is kept below one, so that the decay factor 1 - alpha stays positive.
    // Otherwise, the count and the sum of a cluster without points would turn to zero, and its
    // centroid to 0 / 0.
    static constexpr T step_max = T(1) - T(1e-6);

    /// Batch size rounded to the nearest power of two and capped at the dataset size.
    ///
    /// \param k the number of clusters.
    /// \param n the number of points in the dataset.
    /// \param epochs the number of epochs.
    static std::size_t
    batch_size(std::size_t k, std::size_t n, std::size_t epochs)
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

        const auto b = std::max(1ul, static_cast<std::size_t>(std::round(batch)));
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
    /// \return the peak step size, in the range (0, step_max].
    static T
    alpha0(std::size_t k, std::size_t batch, std::size_t n, std::size_t epochs)
    {
        // clang-format off
        const T alpha = step_c
            * std::pow(static_cast<T>(k), step_k)
            * std::pow(static_cast<T>(batch), step_b)
            * std::pow(static_cast<T>(n), step_n)
            * std::pow(static_cast<T>(epochs), step_t);
        // clang-format on

        return std::min(alpha, step_max);
    }

    /// Total number of updates of the schedule, M = epochs * floor(n / B): one update per batch,
    /// with floor(n / B) batches in every epoch.
    ///
    /// \param batch the batch size, as returned by \ref batch_size.
    /// \param n the number of points in the dataset.
    /// \param epochs the number of epochs.
    ///
    /// \return the number of updates.
    static std::size_t
    updates(std::size_t batch, std::size_t n, std::size_t epochs)
    {
        return epochs * (n / batch);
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
    static T
    alpha(T alpha0, std::size_t t, std::size_t updates)
    {
        const T phase = std::numbers::pi_v<T> * static_cast<T>(t) / static_cast<T>(updates);
        const T cosine = (1 + std::cos(phase)) / 2;

        return alpha0 * (step_epsilon + (1 - step_epsilon) * cosine);
    }
};


template <typename T> struct centroid_partition_options {
    std::size_t seed = 1;
    std::size_t n_epochs = 100;
    T revival_threshold = 0.1f;
};


/// K-means clustering algorithm with exponential-moving-average centroid update algorithm.
///
/// \tparam T data type of the elements (float, double, etc.).
template <std::floating_point T, typename ScalingPolicy = default_scaling_policy<T>>
class centroid_partition {
private:
    centroid_partition_options<T> _M_options;
    detail::simd_matrix<T> _M_sums;
    detail::simd_vector<T> _M_counts;
    std::size_t _M_k;
    std::size_t _M_dim;

public:
    using value_type = T;

    /// The \ref centroid_partition constructor.
    ///
    /// \param k the number of clusters to form (number of centroids to generate).
    /// \param dim dimensionality of a centroid.
    /// \param params training parameters of the algorithm.
    centroid_partition(
        std::size_t k, std::size_t dim, const centroid_partition_options<T>& options = {}
    )
    : _M_options(options),
      _M_sums(k, dim),
      _M_counts(k),
      _M_k(k),
      _M_dim(dim)
    {}

    const centroid_partition_options<T>&
    options() const noexcept
    {
        return _M_options;
    }

    centroid_partition&
    operator()(const value_type* data, std::size_t size)
    {
        // The matrix is a view, which is only read, so the constness of the data is dropped.
        detail::simd_matrix<T> inputs(const_cast<value_type*>(data), size, _M_dim);

        const auto B = batch_size(size);
        const auto a0 = alpha0(B, size);
        const auto M = updates(B, size);

        const auto count_init = static_cast<T>(std::pow(10, -10));
        _M_counts = count_init;
        _M_sums = count_init;

        // Random initialization of the centroids from the input data.
        detail::random_choose centers(size, _M_k, _M_options.seed);

        for (auto row = 0ul; row < centers.size(); ++row) {
            _M_sums[row] *= inputs[centers()];
        }

        // The workspace, which is reused by all the batches.
        detail::simd_matrix<T> centroids(_M_k, _M_dim);
        detail::centroid_nearest_search<T> nearest_search(_M_k, _M_dim);

        // One update per batch, with size / B batches in every epoch.
        for (auto epoch = 0ul, t = 0ul; epoch < _M_options.n_epochs; ++epoch) {
            // A fresh shuffle of the batches in every epoch.
            detail::random_shuffle shuffle(size / B, _M_options.seed + epoch);

            for (auto i = 0ul; i < size / B; ++i, ++t) {
                const auto batch = inputs.narrow(shuffle() * B, B);

                centroids = _M_sums;
                centroids /= _M_counts;

                // The number of the points and the sum of the points of every cluster.
                const auto [counts, sums] = nearest_search(batch, centroids);

                const T gamma = 1 - alpha(a0, t, M);
                exponential_moving_average_update(counts, sums, gamma);
            }
        }

        return *this;
    }

private:
    /// Batch size scaling law, rounded to the nearest power of two and capped at the dataset size.
    ///
    /// \param size the number of points in the dataset.
    std::size_t
    batch_size(std::size_t size) const
    {
        return ScalingPolicy::batch_size(_M_k, size, _M_options.n_epochs);
    }

    /// Peak step size of the cosine decay schedule of the scaling law.
    ///
    /// \param batch the batch size B, as returned by \ref batch_size.
    /// \param size the number of points in the dataset.
    ///
    /// \return the peak step size, below one.
    T
    alpha0(std::size_t batch, std::size_t size) const
    {
        return ScalingPolicy::alpha0(_M_k, batch, size, _M_options.n_epochs);
    }

    /// Total number of updates of the schedule.
    ///
    /// \param batch the batch size B, as returned by \ref batch_size.
    /// \param size the number of points in the dataset.
    std::size_t
    updates(std::size_t batch, std::size_t size) const
    {
        return ScalingPolicy::updates(batch, size, _M_options.n_epochs);
    }

    /// Step size of the t-th update of the cosine decay schedule.
    ///
    /// \param peak the peak step size, as returned by \ref alpha0.
    /// \param t the zero-based index of the update.
    /// \param total the total number of updates, as returned by \ref updates.
    T
    alpha(T peak, std::size_t t, std::size_t total) const
    {
        return ScalingPolicy::alpha(peak, t, total);
    }

    /// Blends the statistics of a batch into the accumulated counts and sums of the clusters with
    /// the exponential moving average,
    ///
    /// \f[ N_j = \gamma N_j + (1 - \gamma) n_j \f]
    /// \f[ S_j = \gamma S_j + (1 - \gamma) s_j \f]
    ///
    /// \param gamma the decay factor of the average.
    /// \param batch_counts the number n_j of the points of every cluster in the batch.
    /// \param batch_sums the sum s_j of the points of every cluster in the batch, in the rows.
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
};


} // namespace centroid_partition
