// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#pragma once

#include <cassert>
#include <concepts>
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
    std::size_t n_epochs = 100;
    T revival_threshold = 0.1f;
};


/// K-means clustering algorithm with exponential-moving-average centroid update algorithm.
///
/// \tparam T data type of the elements (float, double, etc.).
template <typename T> class centroid_partition {
private:
    centroid_partition_options<T> _M_options;
    detail::simd_matrix<T> _M_centroids;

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
      _M_centroids(k, dim)
    {}

    const centroid_partition_options<T>&
    options() const noexcept
    {
        return _M_options;
    }

    centroid_partition&
    operator()(const value_type* data, std::size_t size)
    {
        detail::simd_matrix<T> input(data, size, _M_centroids.size1());
        update(input);
        return *this;
    }

    // void
    // predict(const value_type* data, size_type size) const;

private:
    void
    update(const detail::simd_matrix<T>& m)
    {}
};


void
AddArrays(const float* a, const float* b, float* c, std::size_t n);


} // namespace centroid_partition
