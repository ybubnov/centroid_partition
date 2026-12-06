// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <tuple>
#include <type_traits>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>

#include <centroid_partition/centroid_partition.h>


namespace nb = nanobind;
namespace cp = centroid_partition;


namespace {


template <typename T>
using matrix = nb::ndarray<const T, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;


/// The type of the labels, which is the signed integer of the width of the elements: the labels
/// are the indices of the clusters, and they are returned as the signed numbers, like the labels
/// of the other clustering libraries.
template <typename T>
using label_type = std::make_signed_t<typename cp::centroid_nearest_search<T>::index_type>;

/// The two-dimensional and the one-dimensional NumPy arrays, which the functions return.
template <typename U> using array2d = nb::ndarray<nb::numpy, U, nb::shape<-1, -1>>;
template <typename U> using array1d = nb::ndarray<nb::numpy, U, nb::shape<-1>>;


template <typename U>
void
delete_array(void* data) noexcept
{
    delete[] static_cast<U*>(data);
}


/// Makes the NumPy array of the buffer, which is freed with the array.
///
/// The buffer is held by the owner of the array, as soon as the capsule of the owner is created,
/// so the memory is not leaked, if the creation of the array throws.
///
/// \tparam Array The type of the array, such as \ref array2d or \ref array1d.
template <typename Array>
Array
make_array(
    std::unique_ptr<typename Array::Scalar[]> buffer, std::initializer_list<std::size_t> shape
)
{
    nb::capsule owner(buffer.get(), &delete_array<typename Array::Scalar>);
    return Array(buffer.release(), shape, owner);
}


/// The scaling policy, in which the batch size and the peak step size can be set explicitly,
/// while the scaling laws of the default policy give the unset ones.
template <typename T> struct bound_scaling_policy : cp::default_scaling_policy<T> {
    using base_type = cp::default_scaling_policy<T>;

    std::optional<std::size_t> fixed_batch;
    std::optional<T> fixed_alpha0;

    std::size_t
    batch_size(std::size_t k, std::size_t n, std::size_t epochs) const
    {
        if (fixed_batch) {
            return std::min(*fixed_batch, n);
        }
        return base_type::batch_size(k, n, epochs);
    }

    T
    alpha0(std::size_t k, std::size_t batch, std::size_t n, std::size_t epochs) const
    {
        if (fixed_alpha0) {
            return *fixed_alpha0;
        }
        return base_type::alpha0(k, batch, n, epochs);
    }
};


template <typename T>
std::tuple<array2d<T>, array1d<label_type<T>>>
fit(matrix<T> points,
    std::size_t n_clusters,
    std::size_t n_epochs,
    std::size_t seed,
    double revival_threshold,
    double revival_delta,
    std::size_t revival_period,
    std::optional<std::size_t> batch_size,
    std::optional<double> alpha0)
{
    const std::size_t n = points.shape(0);
    const std::size_t dim = points.shape(1);
    const std::size_t k = n_clusters;

    // The checks protect the algorithm from the arguments, which it does not handle: the number
    // of the points is chosen from, the empty batch never advances, and so on.
    if (k == 0) {
        throw nb::value_error("n_clusters must be positive");
    }
    if (dim == 0) {
        throw nb::value_error("the samples must have at least one feature");
    }
    if (n < k) {
        throw nb::value_error("the number of samples must not be less than n_clusters");
    }
    if (batch_size && *batch_size == 0) {
        throw nb::value_error("batch_size must be positive");
    }
    if (alpha0 && !(*alpha0 > 0 && *alpha0 < 1)) {
        throw nb::value_error("alpha0 must be in the range (0, 1)");
    }
    if (!(revival_threshold >= 0)) {
        throw nb::value_error("revival_threshold must not be negative");
    }
    if (!(revival_delta >= 0 && revival_delta < 1)) {
        throw nb::value_error("revival_delta must be in the range [0, 1)");
    }

    cp::centroid_partition_options<T> options;
    options.seed = seed;
    options.n_epochs = n_epochs;
    options.revival_threshold = static_cast<T>(revival_threshold);
    options.revival_delta = static_cast<T>(revival_delta);
    options.revival_period = revival_period;

    bound_scaling_policy<T> policy;
    policy.fixed_batch = batch_size;
    if (alpha0) {
        policy.fixed_alpha0 = static_cast<T>(*alpha0);
    }

    using clustering_type = cp::centroid_partition<T, bound_scaling_policy<T>>;
    using index_type = typename clustering_type::index_type;

    std::unique_ptr<T[]> centroids(new T[k * dim]);
    std::unique_ptr<label_type<T>[]> labels(new label_type<T>[n]);

    {
        // The clustering does not touch the Python objects, so other threads can run meanwhile.
        nb::gil_scoped_release release;

        clustering_type clustering(k, dim, options, policy);

        // The indices are the non-negative numbers of the width of the labels, so they are
        // written through the unsigned type of the same width.
        clustering(
            points.data(),
            points.data() + n * dim,
            reinterpret_cast<index_type*>(labels.get()),
            centroids.get()
        );
    }

    return {
        make_array<array2d<T>>(std::move(centroids), {k, dim}),
        make_array<array1d<label_type<T>>>(std::move(labels), {n}),
    };
}


template <typename T>
array1d<label_type<T>>
predict(matrix<T> points, matrix<T> centroids)
{
    const std::size_t n = points.shape(0);
    const std::size_t dim = points.shape(1);
    const std::size_t k = centroids.shape(0);

    if (k == 0) {
        throw nb::value_error("there are no centroids");
    }
    if (dim == 0) {
        throw nb::value_error("the samples must have at least one feature");
    }
    if (centroids.shape(1) != dim) {
        throw nb::value_error("the samples and the centroids have different numbers of features");
    }

    using search_type = cp::centroid_nearest_search<T>;
    using index_type = typename search_type::index_type;

    std::unique_ptr<label_type<T>[]> labels(new label_type<T>[n]);

    if (n > 0) {
        nb::gil_scoped_release release;

        search_type nearest_search(k, dim, centroids.data());
        nearest_search(
            points.data(),
            points.data() + n * dim,
            reinterpret_cast<index_type*>(labels.get())
        );
    }

    return make_array<array1d<label_type<T>>>(std::move(labels), {n});
}


/// Registers the functions for the type of the elements. The functions are overloaded, and the
/// overload is chosen by the type of the array, which is not converted: the Python side casts the
/// arrays, so that the choice of the type is explicit, and nothing is silently copied here.
template <typename T>
void
bind(nb::module_& m)
{
    // clang-format off
    m.def(
        "fit", &fit<T>,
        nb::arg("X").noconvert(),
        nb::arg("n_clusters"),
        nb::arg("n_epochs"),
        nb::arg("seed"),
        nb::arg("revival_threshold"),
        nb::arg("revival_delta"),
        nb::arg("revival_period"),
        nb::arg("batch_size") = nb::none(),
        nb::arg("alpha0") = nb::none(),
        "Trains the centroids on the samples, and returns the centroids and the labels."
    );

    m.def(
        "predict", &predict<T>,
        nb::arg("X").noconvert(),
        nb::arg("centroids").noconvert(),
        "Finds the nearest centroid of every sample."
    );
    // clang-format on
}


} // namespace


NB_MODULE(_cc, m)
{
    m.doc() = "SIMD-accelerated centroid clustering";

    bind<float>(m);
    bind<double>(m);
}
