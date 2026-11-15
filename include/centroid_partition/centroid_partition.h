// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#pragma once

#include <cstddef>
#include <memory>
#include <random>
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
simd_mul(const T* a, const T* b, T* out, std::size_t n);


template <typename T>
void
simd_mul(T* a, std::size_t n, T value);


template <typename T>
void
simd_store(T* a, std::size_t n, const T& value);


template <typename T>
void
simd_store(T* dst, const T* src, std::size_t n);


template <typename T>
void
simd_square(T* a, std::size_t n);


/// Chooses \p k of \p n indices without replacement using selection sampling (Knuth,
/// Algorithm S) and calls \p op with every chosen index in ascending order. It makes a
/// single pass and needs no memory proportional to \p n.
///
/// \param n the number of elements to choose from.
/// \param k the number of elements to choose, must not exceed \p n.
/// \param rng uniform random bit generator.
/// \param op unary operation called with the index of every chosen element.
template <typename Rng, typename UnaryOp>
void
choose(std::size_t n, std::size_t k, Rng& rng, UnaryOp op)
{
    for (std::size_t i = 0, chosen = 0; chosen < k; ++i) {
        std::uniform_int_distribution<std::size_t> dist(0, n - i - 1);
        if (dist(rng) < k - chosen) {
            op(i);
            ++chosen;
        }
    }
}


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
    operator-(const simd_vector& other) const
    {
        simd_vector result(_M_size);
        simd_sub(_M_data.get(), other._M_data.get(), result._M_data.get(), _M_size);
        return result;
    }

    simd_vector
    operator*(const simd_vector& other) const
    {
        simd_vector result(_M_size);
        simd_mul(_M_data.get(), other._M_data.get(), result._M_data.get(), _M_size);
        return result;
    }

    simd_vector&
    operator*=(const T& value)
    {
        simd_mul(_M_data.get(), _M_size, value);
        return *this;
    }

    simd_vector&
    operator=(const T& value)
    {
        simd_store(_M_data.get(), _M_size, value);
        return *this;
    }

    simd_vector&
    operator=(const simd_vector& other)
    {
        if (_M_data.get() != other._M_data.get()) {
            simd_store(_M_data.get(), other._M_data.get(), _M_size);
        }
        return *this;
    }

    simd_vector&
    square_()
    {
        simd_square(_M_data.get(), _M_size);
        return *this;
    }
};


template <typename T> struct simd_matrix {
    using value_type = T;

    std::shared_ptr<T> _M_data;
    std::size_t _M_size0;
    std::size_t _M_size1;

    simd_matrix(std::size_t size0, std::size_t size1)
    : _M_data(std::make_shared<T[]>(size0 * size1)),
      _M_size0(size0),
      _M_size1(size1)
    {}

    simd_matrix(T* data, std::size_t size0, std::size_t size1)
    : _M_data(std::shared_ptr<T>(data, noop_delete)),
      _M_size0(size0),
      _M_size1(size1)
    {}

    inline T&
    operator[](std::size_t i, std::size_t j)
    {
        return *(_M_data.get() + _M_size1 * i + j);
    }

    auto
    operator[](std::size_t i)
    {
        return simd_vector<T>(_M_data.get() + _M_size1 * i, _M_size1);
    }

    simd_matrix&
    operator-(const T& value)
    {
        for (std::size_t i = 0; i < _M_size0; ++i) {
            auto row = this->operator[](i);
            row = value;
        }
        return *this;
    }

    simd_matrix&
    square_()
    {
        for (std::size_t i = 0; i < _M_size0; ++i) {
            auto row = this->operator[](i);
            row.square_();
        }
        return *this;
    }

    auto
    narrow(std::size_t start, std::size_t length) const
    {
        return simd_matrix<T>(_M_data.get() + _M_size1 * start, length, _M_size1);
    }

    std::size_t
    size0() const noexcept
    {
        return _M_size0;
    }

    std::size_t
    size1() const noexcept
    {
        return _M_size1;
    }
};


} // namespace detail


template <typename T> struct centroid_partition_options {
    std::size_t seed = 1;
    std::size_t n_epochs = 100;
    T revival_threshold = 0.1f;
};


/// K-means clustering algorithm with exponential-moving-average centroid update algorithm.
///
/// \tparam T data type of the elements (float, double, etc.).
template <typename T> class centroid_partition {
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
        detail::simd_matrix<T> input(data, size, _M_dim);

        const T epsilon = T(std::pow(10, -10));
        _M_counts = epsilon;

        // Random initialization of the centroids from the input data.
        std::mt19937_64 random_generator(_M_options.seed);
        std::size_t row = 0;

        detail::choose(size, _M_k, random_generator, [&](std::size_t index) {
            _M_sums[row] = input[index];
            _M_sums[row] *= epsilon;
            ++row;
        });

        return *this;
    }

    // void
    // predict(const value_type* data, size_type size) const;

private:
    void
    update(const detail::simd_matrix<T>& m)
    {}
};


} // namespace centroid_partition
