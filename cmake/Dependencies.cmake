include(FetchContent)

if(NOT DEPENDENCIES_FORCE_DOWNLOAD)
    find_package(GTest QUIET)
endif()
if(NOT TARGET GTest::GTest AND NOT TARGET GTest::gtest)
    option(BUILD_GTEST "Builds the googletest subproject" ON)
    option(BUILD_GMOCK "Builds the googlemock subproject" OFF)
    option(INSTALL_GTEST "Enable installation of googletest." OFF)
    if(EXISTS /usr/src/googletest AND NOT DEPENDENCIES_FORCE_DOWNLOAD)
        FetchContent_Declare(
        googletest
        SOURCE_DIR /usr/src/googletest
        )
    else()
        message(STATUS "Google Test not found. Fetching...")
        FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG        v1.17.0
        )
    endif()
    FetchContent_MakeAvailable(googletest)
    add_library(GTest::GTest ALIAS gtest)
    add_library(GTest::Main  ALIAS gtest_main)
else()
    find_package(GTest REQUIRED)
    if(TARGET GTest::gtest_main AND NOT TARGET GTest::Main)
        add_library(GTest::GTest ALIAS GTest::gtest)
        add_library(GTest::Main  ALIAS GTest::gtest_main)
    endif()
endif()

if(NOT DEPENDENCIES_FORCE_DOWNLOAD)
    find_package(benchmark CONFIG QUIET)
endif()
if(NOT TARGET benchmark::benchmark)
    message(STATUS "Google Benchmark not found. Fetching...")
    option(BENCHMARK_ENABLE_TESTING "Enable testing of the benchmark library." OFF)
    option(BENCHMARK_ENABLE_INSTALL "Enable installation of benchmark." OFF)
    FetchContent_Declare(
        googlebench
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG        v1.9.5
    )
    set(HAVE_STD_REGEX ON)
    set(RUN_HAVE_STD_REGEX 1)
    FetchContent_MakeAvailable(googlebench)
    if(NOT TARGET benchmark::benchmark)
        add_library(benchmark::benchmark ALIAS benchmark)
    endif()
else()
    find_package(benchmark CONFIG REQUIRED)
endif()

# rmtile, pinned to a commit. To build against a local checkout instead, pass
# -DFETCHCONTENT_SOURCE_DIR_RMTILE=/path/to/rmtile.
FetchContent_Declare(
    rmtile
    GIT_REPOSITORY https://github.com/adelj88/rmtile.git
    GIT_TAG        809095f97f0c5b5d3894be124fea8cdea85abdf9
)
FetchContent_MakeAvailable(rmtile)

# salbo, pinned to a commit. To build against a local checkout instead, pass
# -DFETCHCONTENT_SOURCE_DIR_SALBO=/path/to/salbo.
FetchContent_Declare(
    salbo
    GIT_REPOSITORY https://github.com/adelj88/salbo.git
    GIT_TAG        f95de0953eaa9bfcdc3186dd244e32db892a3a2c
)
FetchContent_MakeAvailable(salbo)
