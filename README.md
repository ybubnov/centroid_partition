# Centroid Partition - SIMD-accelerated K-means clustering

This is a SIMD-accelerated library for centroid-based clustering. The implementation is based
on E-means algorithm, introduced by Swann Bessa, et al.[^1].

The original code from the paper is distributed along with
[faiss](https://github.com/facebookresearch/faiss/tree/v1.16.0/contrib/e_means) library. The
Centroid Partition library is written to keep the library size small within a minimum set of
dependencies. The Centroid Partition library exposes both C++ and Python API.

# Installation

The C++ library could be installed into your project using `vcpkg` (release in progress).
```sh
vcpkg install centroid-partition
```

The Python bindings could be installed from PyPI like following:
```sh
pip install centroid-partition
```

## Building

The dependencies are installed by [vcpkg](https://vcpkg.io), so point `VCPKG_ROOT` to its checkout:

```sh
export VCPKG_ROOT=$HOME/vcpkg
cmake --preset=default
cmake --build build --config Release
```

## Usage

```c++
#include <centroid_partition/centroid_partition.h>
```

## License

The `centroid_partition` library is distributed under BSD 3-clause license.
See the [LICENSE](LICENSE) file for full license text.

[^1]: Swann Bessa and Pierre-Emmanuel Mazaré and Gergely Szilvasy and Hugo Touvron and
      David Picard and Matthijs Douze and Hervé Jégou -
      [e-means: outperforming k-means (in one-tenth the epochs)](https://arxiv.org/abs/2611.09501).
