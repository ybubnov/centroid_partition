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
#include <memory>
#include <numbers>
#include <random>
#include <ranges>
#include <type_traits>


namespace centroid_partition {


namespace detail {


template <typename T>
void
noop_delete(T*)
{}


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


template <typename T>
void
simd_div(const T* a, const T* b, T* out, std::size_t n);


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

    std::shared_ptr<T> _M_data;
    std::size_t _M_size;

    simd_vector(std::size_t size)
    : _M_data(new T[size](), std::default_delete<T[]>()),
      _M_size(size)
    {}

    simd_vector(T* data, std::size_t size)
    : _M_data(data, noop_delete<T>),
      _M_size(size)
    {}

    // Copy construction shares the storage, while copy assignment copies the values.
    simd_vector(const simd_vector&) = default;

    std::size_t
    size() const noexcept
    {
        return _M_size;
    }

    inline T&
    operator[](std::size_t i)
    {
        return *(_M_data.get() + i);
    }

    simd_vector
    operator-(const simd_vector& v) const
    {
        simd_vector result(_M_size);
        simd_sub(_M_data.get(), v._M_data.get(), result._M_data.get(), _M_size);
        return result;
    }

    simd_vector
    operator*(const simd_vector& v) const
    {
        simd_vector result(_M_size);
        simd_mul(_M_data.get(), v._M_data.get(), result._M_data.get(), _M_size);
        return result;
    }

    simd_vector&
    operator*=(const T& value)
    {
        simd_mul(_M_data.get(), _M_size, value);
        return *this;
    }

    simd_vector&
    operator*=(const simd_vector& v)
    {
        simd_mul(_M_data.get(), v._M_data.get(), _M_data.get(), _M_size);
        return *this;
    }

    simd_vector&
    operator+=(const simd_vector& v)
    {
        simd_add(_M_data.get(), v._M_data.get(), _M_data.get(), _M_size);
        return *this;
    }

    simd_vector&
    operator=(const T& value)
    {
        simd_store(_M_data.get(), _M_size, value);
        return *this;
    }

    simd_vector&
    operator=(const simd_vector& v)
    {
        simd_store(_M_data.get(), v._M_data.get(), _M_size);
        return *this;
    }

    simd_vector&
    square_()
    {
        simd_square(_M_data.get(), _M_size);
        return *this;
    }

    /// Dot product with another vector.
    T
    dot(const simd_vector& v) const
    {
        return simd_dot(_M_data.get(), v._M_data.get(), _M_size);
    }
};


template <typename T> struct simd_matrix {
    using value_type = T;

    std::shared_ptr<T> _M_data;
    std::size_t _M_size0;
    std::size_t _M_size1;

    simd_matrix(std::size_t size0, std::size_t size1)
    : _M_data(new T[size0 * size1], std::default_delete<T[]>()),
      _M_size0(size0),
      _M_size1(size1)
    {}

    simd_matrix(T* data, std::size_t size0, std::size_t size1)
    : _M_data(data, noop_delete<T>),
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
        return *(_M_data.get() + _M_size1 * i + j);
    }

    simd_vector<T>
    operator[](std::size_t i)
    {
        return simd_vector<T>(_M_data.get() + _M_size1 * i, _M_size1);
    }

    const simd_vector<T>
    operator[](std::size_t i) const
    {
        return simd_vector<T>(_M_data.get() + _M_size1 * i, _M_size1);
    }

    simd_matrix&
    operator=(const T& value)
    {
        for_each([&](auto i, auto& vec) { vec = value; });
        return *this;
    }

    simd_matrix&
    operator*=(const T& value)
    {
        for_each([&](auto i, auto& vec) { vec *= value; });
        return *this;
    }

    simd_matrix&
    operator+=(const simd_matrix& m)
    {
        for_each([&](auto i, auto& vec) { vec += m[i]; });
        return *this;
    }

    simd_matrix
    operator/(const simd_matrix& m)
    {
        simd_matrix result(_M_size0, _M_size1);
        for_each([&](auto i, auto& vec) {
            simd_div(vec.data(), m[i].data(), result[i].data(), _M_size1);
        });
        return result;
    }

    simd_matrix&
    square_()
    {
        for_each([&](auto i, auto& vec) { vec.square_(); });
        return *this;
    }

    /// Row-wise dot product with another matrix of the same shape. The result is undefined,
    /// when the number of rows or columns are different in two matrices.
    ///
    /// \param m The matrix to multiply with.
    ///
    /// \return A vector with the dot product of every pair of rows, of the size of the number of
    ///         rows. The squared norm of the rows is the dot product of the matrix with itself.
    simd_vector<T>
    dot(const simd_matrix& m)
    {
        simd_vector<T> result(_M_size0);
        for_each([&](std::size_t i, const auto& row) { result[i] = row.dot(m[i]); });
        return result;
    }

    auto
    narrow(std::size_t start, std::size_t length) const
    {
        assert(start < _M_size0);

        auto size0 = start + length < _M_size0 ? length : _M_size0 - start;
        return simd_matrix<T>(_M_data.get() + _M_size1 * start, size0, _M_size1);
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

private:
    template <typename UnaryFunc>
    void
    for_each(UnaryFunc func)
    {
        const auto indices = std::views::iota(0ul, _M_size0);
        std::for_each_n(std::execution::par_unseq, indices.begin(), _M_size0, [&](std::size_t i) {
            func(i, simd_vector<T>(_M_data.get() + _M_size1 * i, _M_size1));
        });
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
    /// \return the peak step size, in the range (0, 1].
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

        return std::min(alpha, T(1));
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
    detail::simd_matrix<T> _M_counts;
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
      _M_counts(k, dim),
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
        detail::simd_matrix<T> inputs(data, size, _M_dim);

        const auto B = batch_size(size);
        const auto a0 = alpha0(B, size);
        const auto M = updates(B, size);

        const auto count_init = static_cast<T>(std::pow(10, -10));
        _M_counts = count_init;
        _M_sums = count_init;

        // Random initialization of the centroids from the input data.
        detail::random_choose centers(size, _M_k, _M_options.seed);
        detail::random_shuffle shuffle(size, _M_options.seed);

        for (auto row = 0ul; row < centers.size(); ++row) {
            _M_sums[row] *= inputs[centers()];
        }

        // One update per batch, with size / B batches in every epoch.
        for (auto epoch = 0ul, t = 0ul; epoch < _M_options.n_epochs; ++epoch) {
            for (auto i = 0ul; i < size / B; ++i, ++t) {
                const auto gamma = 1 - alpha(a0, t, M);
                const auto batch = inputs.narrow(shuffle() * B, B);

                const auto c = _M_sums / _M_counts;
                const auto center_norm = c.dot(c);

                _M_counts *= gamma;
                // _M_counts += (1 - gamma) * counts;

                _M_sums *= gamma;
                //_M_sums += (1 - gamma) * sums;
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
    /// \return the peak step size, in the range (0, 1].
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
};


} // namespace centroid_partition
