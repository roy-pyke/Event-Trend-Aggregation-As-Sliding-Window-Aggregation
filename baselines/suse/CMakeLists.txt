# Builds the SuSe authors' code (Purtzel & Weidlich, SIGMOD'25) as a baseline.
#
# The sources are not part of this repository: scripts/setup_suse.sh clones https://github.com/spurtzel/SuSe at the
# pinned commit into third_party/SuSe and applies the two patches in patches/ (two undefined-behaviour fixes in
# nfa.cpp, and a compile-time switch for the width of the match counters in summary_selector.cpp).  The algorithms
# are untouched.  Differences from the authors' own CMakeLists.txt: Boost is taken from the system (header-only
# multiprecision) instead of a 7z download, and -Werror is dropped because Apple clang emits extra warnings.
#
# Targets
#   summary_selector            authors' CLI, 128-bit counters (as published)
#   summary_selector_wide       same code, 512-bit counters   (used for the head-to-head comparison, Table 3)
#   summary_selector_unbounded  same code, arbitrary-precision counters (windows much larger than the summary, Table 4)
#   suse_tests                  the authors' unit tests
cmake_minimum_required(VERSION 3.16)
project(suse_baseline CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(SUSE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/SuSe/src CACHE PATH "patched SuSe sources")
if(NOT EXISTS ${SUSE_SRC}/summary_selector.cpp)
  message(FATAL_ERROR "SuSe sources not found in ${SUSE_SRC}; run scripts/setup_suse.sh first")
endif()

include(FetchContent)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
FetchContent_Declare(doctest GIT_REPOSITORY https://github.com/doctest/doctest.git GIT_TAG v2.4.11 GIT_SHALLOW TRUE)
FetchContent_Declare(fmt GIT_REPOSITORY https://github.com/fmtlib/fmt.git GIT_TAG 10.0.0 GIT_SHALLOW TRUE)
set(CXXOPTS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(CXXOPTS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CXXOPTS_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(cxxopts GIT_REPOSITORY https://github.com/jarro2783/cxxopts.git GIT_TAG v3.1.1 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(doctest fmt cxxopts)
find_package(Boost REQUIRED)

set(core ${SUSE_SRC}/edgelist.cpp ${SUSE_SRC}/nfa.cpp ${SUSE_SRC}/regex.cpp)

function(suse_cli name)
  add_executable(${name} ${core} ${SUSE_SRC}/summary_selector.cpp)
  target_compile_definitions(${name} PRIVATE DOCTEST_CONFIG_DISABLE ${ARGN})
  target_include_directories(${name} PRIVATE ${SUSE_SRC} ${Boost_INCLUDE_DIRS})
  target_link_libraries(${name} PRIVATE fmt::fmt doctest cxxopts)
  set_property(TARGET ${name} PROPERTY CXX_STANDARD 20)
endfunction()

suse_cli(summary_selector)
suse_cli(summary_selector_wide SUSE_WIDE_COUNTERS)
suse_cli(summary_selector_unbounded SUSE_UNBOUNDED_COUNTERS)

file(GLOB test_sources ${SUSE_SRC}/*.tests.cpp)
add_executable(suse_tests ${core} ${test_sources} ${SUSE_SRC}/test_main.cpp)
target_include_directories(suse_tests PRIVATE ${SUSE_SRC} ${Boost_INCLUDE_DIRS})
target_link_libraries(suse_tests PRIVATE fmt::fmt doctest)
set_property(TARGET suse_tests PROPERTY CXX_STANDARD 20)
