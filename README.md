# Centroid Partition - SIMD-accelerated centroid clustering algorithms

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
