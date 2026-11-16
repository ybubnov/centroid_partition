cmake_minimum_required(VERSION 3.31 FATAL_ERROR)

project(centroid_partition
        LANGUAGES CXX)

set(project_LIBRARY_VERSION "1.0.0")
set(project_LIBRARY_SOVERSION "1")
set(project_SHADER_LIBRARY "${CMAKE_PROJECT_NAME}.spvlib")

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_WARN_DEPRECATED OFF)

find_package(hwy CONFIG REQUIRED)
find_package(TBB CONFIG REQUIRED)

include_directories(${PROJECT_SOURCE_DIR}/include)
aux_source_directory(lib project_LIBRARY_SOURCES)

enable_testing()
add_subdirectory(test)

add_library(${CMAKE_PROJECT_NAME} SHARED ${project_LIBRARY_SOURCES})

set_target_properties(
    ${CMAKE_PROJECT_NAME}
    PROPERTIES
    VERSION ${project_LIBRARY_VERSION}
    SOVERSION ${project_LIBRARY_SOVERSION}
)

# Highway re-includes source files once per SIMD target via HWY_TARGET_INCLUDE,
# so the path in that macro must resolve from the project root.
target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE ${PROJECT_SOURCE_DIR}/lib)

target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE hwy::hwy)
target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE TBB::tbb TBB::tbbmalloc)

# The parallel algorithms of libc++ are experimental: par, par_unseq is only defined
# with this flag. It is public, because the public header uses them.
target_compile_options(${CMAKE_PROJECT_NAME} PUBLIC
    $<$<CXX_COMPILER_ID:AppleClang,Clang>:-fexperimental-library>)
target_link_options(${CMAKE_PROJECT_NAME} PUBLIC
    $<$<CXX_COMPILER_ID:AppleClang,Clang>:-fexperimental-library>)
