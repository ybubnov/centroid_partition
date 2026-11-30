cmake_minimum_required(VERSION 3.31 FATAL_ERROR)

project(centroid_partition VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_WARN_DEPRECATED OFF)
# The public interface has no export annotations, so on Windows, where a DLL exports nothing by
# default, CMake exports all the symbols of the library. The variable has no effect elsewhere, and
# it initializes the property of the targets created after it.
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

option(CENTROID_PARTITION_BUILD_TESTS "Build the unit tests" ON)
option(CENTROID_PARTITION_BUILD_PYTHON "Build the Python extension" OFF)

find_package(hwy CONFIG REQUIRED)
find_package(TBB CONFIG REQUIRED)

include_directories(${PROJECT_SOURCE_DIR}/include)
aux_source_directory(lib project_LIBRARY_SOURCES)

if(CENTROID_PARTITION_BUILD_TESTS)
    enable_testing()
    add_subdirectory(test)
endif()

# The sources are compiled once, and their objects go both into the shared library and into the
# Python extension. The objects are position-independent, since the extension is a shared object.
set(project_OBJECTS "${CMAKE_PROJECT_NAME}_objects")
add_library(${project_OBJECTS} OBJECT ${project_LIBRARY_SOURCES})
set_target_properties(${project_OBJECTS} PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(${CMAKE_PROJECT_NAME} SHARED)
target_link_libraries(${CMAKE_PROJECT_NAME} PUBLIC ${project_OBJECTS})

set_target_properties(
    ${CMAKE_PROJECT_NAME}
    PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

# Highway re-includes source files once per SIMD target via HWY_TARGET_INCLUDE,
# so the path in that macro must resolve from the project root.
target_include_directories(${project_OBJECTS} PRIVATE ${PROJECT_SOURCE_DIR}/lib)

target_link_libraries(${project_OBJECTS} PUBLIC hwy::hwy)
target_link_libraries(${project_OBJECTS} PUBLIC TBB::tbb TBB::tbbmalloc)

# The parallel algorithms of libc++ are experimental: par, par_unseq is only defined
# with this flag. It is public, because the public header uses them.
target_compile_options(${project_OBJECTS} PUBLIC
    $<$<CXX_COMPILER_ID:AppleClang,Clang>:-fexperimental-library>)
target_link_options(${project_OBJECTS} PUBLIC
    $<$<CXX_COMPILER_ID:AppleClang,Clang>:-fexperimental-library>)

if(CENTROID_PARTITION_BUILD_PYTHON)
    add_subdirectory(src)
endif()
