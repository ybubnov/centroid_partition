# The Python extension. It is built when CENTROID_PARTITION_BUILD_PYTHON is set, which the wheel
# build does through the scikit-build-core settings in pyproject.toml.

find_package(
    Python 3.12
    REQUIRED COMPONENTS
    Interpreter
    Development.Module
    Development.SABIModule
)

# The wheel build (scikit-build-core) puts the site-packages directory into CMAKE_PREFIX_PATH, which
# is where CMake finds nanobind. For a plain CMake build pass the directory of the package:
#   -DCMAKE_PREFIX_PATH=$(python -m nanobind --cmake_dir)
find_package(nanobind CONFIG REQUIRED)

# The extension carries its own copy of Highway, so the wheel does not depend on a shared library of
# it. The library installed by vcpkg is static for the default triplets of macOS and Linux.
get_target_property(project_HWY_TYPE hwy::hwy TYPE)
if(NOT project_HWY_TYPE STREQUAL "STATIC_LIBRARY")
    message(FATAL_ERROR
        "The Python extension requires the static Highway library, found ${project_HWY_TYPE}")
endif()

nanobind_add_module(_C STABLE_ABI NB_STATIC centroid_partition.cc)
target_link_libraries(_C PRIVATE ${project_OBJECTS})

install(TARGETS _C LIBRARY DESTINATION centroid_partition)
