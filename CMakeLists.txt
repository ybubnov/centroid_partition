cmake_minimum_required(VERSION 3.31 FATAL_ERROR)

project(centroid_partition VERSION 1.0.2 LANGUAGES CXX)

# The installation of the C++ library. Its rules belong to the "cxx" component, and the rules of
# the Python extension (see src/CMakeLists.txt) to the "python" one, so that the wheel build
# installs the "python" component only, see install.components in pyproject.toml.
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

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
option(BUILD_SHARED_LIBS "Build the shared library instead of the static one" ON)

find_package(hwy CONFIG REQUIRED)
find_package(TBB CONFIG REQUIRED)

include_directories(${PROJECT_SOURCE_DIR}/include)
aux_source_directory(lib project_LIBRARY_SOURCES)

if(CENTROID_PARTITION_BUILD_TESTS)
    enable_testing()
    add_subdirectory(test)
endif()

# The sources are compiled once, and their objects go both into the library and into the Python
# extension. The objects are position-independent, since the extension is a shared object.
set(project_OBJECTS "${CMAKE_PROJECT_NAME}_objects")
set(project_CONFIG_DIR ${CMAKE_INSTALL_DATADIR}/${CMAKE_PROJECT_NAME})

add_library(${project_OBJECTS} OBJECT ${project_LIBRARY_SOURCES})
set_target_properties(${project_OBJECTS} PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The library takes the objects as its sources instead of linking the object library, so that the
# object library is not a part of the installed interface.
add_library(${CMAKE_PROJECT_NAME} $<TARGET_OBJECTS:${project_OBJECTS}>)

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

if(APPLE)
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    target_link_libraries(${project_OBJECTS} PUBLIC ${ACCELERATE_FRAMEWORK})
    target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE ${ACCELERATE_FRAMEWORK})
else()
    find_package(OpenBLAS CONFIG REQUIRED)
    target_link_libraries(${project_OBJECTS} PUBLIC OpenBLAS::OpenBLAS)
    target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE OpenBLAS::OpenBLAS)
endif()

# The size of the L2 cache of a core, which the search tiles the matrices by.
target_link_libraries(${project_OBJECTS} PUBLIC hwy::hwy_contrib)
target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE hwy::hwy_contrib)

# The parallel algorithms of libc++ are experimental: par, par_unseq is only defined
# with this flag. It is public, because the public header uses them.
set(project_PARALLEL_FLAGS $<$<CXX_COMPILER_ID:AppleClang,Clang>:-fexperimental-library>)
target_compile_options(${project_OBJECTS} PUBLIC ${project_PARALLEL_FLAGS})
target_link_options(${project_OBJECTS} PUBLIC ${project_PARALLEL_FLAGS})

# The usage requirements of the library, which are exported to its consumers. Highway is private,
# since the public headers do not include it.
target_compile_features(${CMAKE_PROJECT_NAME} PUBLIC cxx_std_23)
target_include_directories(${CMAKE_PROJECT_NAME} PUBLIC $<INSTALL_INTERFACE:include>)
target_compile_options(${CMAKE_PROJECT_NAME} PUBLIC ${project_PARALLEL_FLAGS})
target_link_options(${CMAKE_PROJECT_NAME} PUBLIC ${project_PARALLEL_FLAGS})
target_link_libraries(${CMAKE_PROJECT_NAME} PUBLIC TBB::tbb TBB::tbbmalloc PRIVATE hwy::hwy)

if(CENTROID_PARTITION_BUILD_PYTHON)
    add_subdirectory(src)
endif()

install(
    TARGETS ${CMAKE_PROJECT_NAME}
    EXPORT ${CMAKE_PROJECT_NAME}-targets
    COMPONENT cxx
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(
    DIRECTORY ${PROJECT_SOURCE_DIR}/include/centroid_partition
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    COMPONENT cxx
)
install(
    EXPORT ${CMAKE_PROJECT_NAME}-targets
    NAMESPACE ${CMAKE_PROJECT_NAME}::
    DESTINATION ${project_CONFIG_DIR}
    COMPONENT cxx
)

configure_package_config_file(
    ${PROJECT_SOURCE_DIR}/cmake/${CMAKE_PROJECT_NAME}-config.cmake.in
    ${PROJECT_BINARY_DIR}/${CMAKE_PROJECT_NAME}-config.cmake
    INSTALL_DESTINATION ${project_CONFIG_DIR}
)
write_basic_package_version_file(
    ${PROJECT_BINARY_DIR}/${CMAKE_PROJECT_NAME}-config-version.cmake
    COMPATIBILITY SameMajorVersion
)
install(
    FILES
        ${PROJECT_BINARY_DIR}/${CMAKE_PROJECT_NAME}-config.cmake
        ${PROJECT_BINARY_DIR}/${CMAKE_PROJECT_NAME}-config-version.cmake
    DESTINATION ${project_CONFIG_DIR}
    COMPONENT cxx
)
