include_directories(${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_WARN_DEPRECATED OFF)
set(project_TEST_SPEC ${CATCH_TEST_SPEC})

find_package(Catch2 3 REQUIRED)

set(project_TEST_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/test_simd_math.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/test_random.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/test_centroid_partition.cc
)


foreach(project_TEST_SOURCE ${project_TEST_SOURCES})
    # Extract extension from the file name.
    get_filename_component(project_TEST ${project_TEST_SOURCE} NAME_WE)

    add_executable(${project_TEST} ${project_TEST_SOURCE})
    target_link_libraries(${project_TEST} Catch2::Catch2WithMain)
    target_link_libraries(${project_TEST} ${CMAKE_PROJECT_NAME})
    target_link_libraries(${project_TEST} hwy::hwy)

    # Define a new test from the source file.
    add_test(
        NAME ${project_TEST}
        COMMAND ${project_TEST} ${project_TEST_SPEC}
            --skip-benchmarks --allow-running-no-tests
        WORKING_DIRECTORY ${PROJECT_BINARY_DIR}
    )
    # Windows looks the DLLs up in the directory of the executable, so copy there the library and
    # the DLLs of its dependencies (Highway, oneTBB), when they are dynamic.
    if(WIN32)
        add_custom_command(
            TARGET ${project_TEST} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy
                $<TARGET_RUNTIME_DLLS:${project_TEST}> $<TARGET_FILE_DIR:${project_TEST}>
            COMMAND_EXPAND_LISTS
        )
    endif()
endforeach(project_TEST_SOURCE)
