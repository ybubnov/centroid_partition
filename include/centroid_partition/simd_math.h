// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#pragma once

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <execution>
#include <memory>
#include <ranges>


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


/// Divides the vector by a scalar, \p out[i] = \p a[i] / \p value. The output can be the vector
/// itself.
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


/// Adds the scaled vector to another one, \p y += \p a * \p x element-wise. The vectors must not
/// overlap.
template <typename T>
void
simd_fma(T* y, const T* x, std::size_t n, T a);


/// The number of elements of a SIMD vector on the target selected at run time.
template <typename T>
std::size_t
simd_lanes();


/// The unsigned integer type of the same size as the floating-point type T. It is the type of the
/// index of a cluster, since the lanes of the index vectors of simd_search_nearest have the same
/// width as the lanes of the data.
///
/// The types of 4 and 8 bytes are supported, and the trait is incomplete for any other size.
template <typename T> struct integer_type;

template <typename T> requires std::floating_point<T> && (sizeof(T) == 4)
struct integer_type<T> {
    using type = std::uint32_t;
};

template <typename T> requires std::floating_point<T> && (sizeof(T) == 8)
struct integer_type<T> {
    using type = std::uint64_t;
};

template <typename T> using integer_type_t = typename integer_type<T>::type;


/// Assigns every point to the nearest centroid.
///
/// \param points The \p n points, in the rows of the row-major matrix of \p n x \p dim elements.
/// \param n The number of points.
/// \param centers The transposed centroids, the row-major matrix of \p dim x \p k_padded elements.
/// \param bias The squared norms of the centroids, \p k_padded elements, infinite for the padding.
/// \param k_padded The number of centroids padded up to a multiple of simd_lanes.
/// \param dim The dimensionality of the points and of the centroids.
/// \param out The \p n indices of the nearest centroids.
template <typename T>
void
simd_search_nearest(
    const T* points,
    std::size_t n,
    const T* centers,
    const T* bias,
    std::size_t k_padded,
    std::size_t dim,
    integer_type_t<T>* out
);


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

    /// Divides every element of the vector by the scalar, in place.
    simd_vector&
    operator/=(const T& value)
    {
        simd_div(data(), value, data(), _M_size);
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

    /// Adds \p v, scaled by \p alpha, to a vector in-place.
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
    : _M_owner(new T[size0 * size1](), std::default_delete<T[]>()),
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

    /// Adds \p m, scaled by \p alpha, to a matrix in-place.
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

    /// The view of the rows [\p start, \p start + \p length) of the matrix, the \p length is cut to
    /// the number of the remaining rows. The view shares the elements with the matrix, and writes
    /// through.
    simd_matrix<T>
    narrow(std::size_t start, std::size_t length)
    {
        assert(start < _M_size0);

        auto size0 = start + length < _M_size0 ? length : _M_size0 - start;
        return simd_matrix<T>(data() + _M_size1 * start, size0, _M_size1);
    }

    /// The constant view of the rows [\p start, \p start + \p length) of the matrix, the \p length
    /// is cut to the number of the remaining rows.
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
        const auto indices = std::views::iota(0uz, blocks);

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
        const auto indices = std::views::iota(0uz, _M_size0);
        std::for_each(std::execution::par, indices.begin(), indices.end(), [&](std::size_t i) {
            const auto row = at(i);
            func(i, row);
        });
    }
};


} // namespace detail
} // namespace centroid_partition
