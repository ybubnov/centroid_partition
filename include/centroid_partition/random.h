// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <random>


namespace centroid_partition {
namespace detail {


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


} // namespace detail
} // namespace centroid_partition
