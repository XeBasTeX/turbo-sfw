cmake_minimum_required(VERSION 3.20)
project(og_smlm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Let clangd and clang-tidy use the exact command lines produced by CMake.
# This is harmless for generators that do not support compilation databases.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# scikit-build-core sets Python_EXECUTABLE; ensure that's used for find_package.
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

# ---------------------------------------------------------------------------
# Eigen — try system first, fall back to FetchContent so wheel builds in
# minimal containers don't need eigen3-devel.
# ---------------------------------------------------------------------------
find_package(Eigen3 3.4 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
    message(STATUS "Eigen3 not found on system; fetching")
    include(FetchContent)
    FetchContent_Declare(
        eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG 3.4.0
        GIT_SHALLOW TRUE
    )
    set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(eigen)
endif()

# ---------------------------------------------------------------------------
# cppoptlib (header-only, vendored in third_party/)
# ---------------------------------------------------------------------------
set(CPPOPTLIB_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cppoptlib/include")
if(NOT EXISTS "${CPPOPTLIB_INCLUDE_DIR}/cppoptlib/solver/lbfgs.h")
    message(FATAL_ERROR
        "cppoptlib headers not found at ${CPPOPTLIB_INCLUDE_DIR}. They are "
        "vendored into the source tree — see third_party/cppoptlib/VENDORED.md.")
endif()

# ---------------------------------------------------------------------------
# FFTW3 — optional (cppoptlib and Ceres backends both fall back to kissfft).
# ---------------------------------------------------------------------------
option(SFW_WITH_FFTW "Use FFTW3 when available (OFF forces the kissfft fallback)" ON)
find_path(FFTW3_INCLUDE_DIR fftw3.h
    HINTS /opt/homebrew/opt/fftw/include /usr/local/include /usr/include)
find_library(FFTW3_DOUBLE_LIB NAMES fftw3
    HINTS /opt/homebrew/opt/fftw/lib /usr/local/lib /usr/lib)
find_library(FFTW3_FLOAT_LIB NAMES fftw3f
    HINTS /opt/homebrew/opt/fftw/lib /usr/local/lib /usr/lib)

set(HAVE_FFTW3 FALSE)
if(SFW_WITH_FFTW AND FFTW3_INCLUDE_DIR AND FFTW3_DOUBLE_LIB AND FFTW3_FLOAT_LIB)
    set(HAVE_FFTW3 TRUE)
    message(STATUS "FFTW3 found: ${FFTW3_INCLUDE_DIR}")
else()
    message(STATUS "FFTW3 disabled or not found — using Eigen/kissfft fallback")
endif()

# ---------------------------------------------------------------------------
# Common compile options.
#
# Fast-math subset: -ffp-contract=fast + flush errno/signed-zeros/trapping
# stay safe; full -ffast-math (-fassociative-math, FZ/DAZ flags) breaks the
# SFW L1 subgradient at a=0.
# ---------------------------------------------------------------------------
set(SFW_FASTMATH_FLAGS
    -fno-math-errno
    -fno-signed-zeros
    -fno-trapping-math
    -ffp-contract=fast)

set(SFW_WARN_FLAGS
    -Wall
    -Wextra
    -Wno-overloaded-virtual
    -Wno-unused-parameter)

# Distributable arch baseline (mirror build scripts). Wheel builds want this
# OFF the developer machine so binaries run anywhere — leave -march=native
# off by default. Override with -DSFW_NATIVE_ARCH=ON for local dev builds.
option(SFW_NATIVE_ARCH "Use -march/-mcpu=native (non-distributable)" OFF)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    if(SFW_NATIVE_ARCH)
        set(SFW_ARCH_FLAG "-mcpu=native")
    elseif(APPLE)
        set(SFW_ARCH_FLAG "-mcpu=apple-m1")
    else()
        set(SFW_ARCH_FLAG "-march=armv8-a")
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    if(SFW_NATIVE_ARCH)
        set(SFW_ARCH_FLAG "-march=native")
    else()
        set(SFW_ARCH_FLAG "-march=x86-64-v3")
    endif()
else()
    set(SFW_ARCH_FLAG "")
endif()

# ---------------------------------------------------------------------------
# Helper: apply shared compile options to a target.
# ---------------------------------------------------------------------------
function(sfw_apply_common_options tgt)
    target_compile_options(${tgt} PRIVATE
        ${SFW_WARN_FLAGS}
        $<$<CONFIG:Release,RelWithDebInfo>:${SFW_FASTMATH_FLAGS} ${SFW_ARCH_FLAG} -fvisibility=hidden>
        $<$<CONFIG:Release,RelWithDebInfo>:-DNDEBUG -DEIGEN_NO_DEBUG>)
    target_include_directories(${tgt} PRIVATE
        ${CPPOPTLIB_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src/sfw/_cpp)
    target_link_libraries(${tgt} PRIVATE Eigen3::Eigen)
    if(HAVE_FFTW3)
        target_compile_definitions(${tgt} PRIVATE SFW_HAVE_FFTW3)
        target_include_directories(${tgt} PRIVATE ${FFTW3_INCLUDE_DIR})
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Target 1: _cpp_sfw — cppoptlib L-BFGS backend (always built)
# ---------------------------------------------------------------------------
pybind11_add_module(_cpp_sfw MODULE src/sfw/_cpp/cpp_sfw.cpp)
sfw_apply_common_options(_cpp_sfw)
if(HAVE_FFTW3)
    target_link_libraries(_cpp_sfw PRIVATE ${FFTW3_DOUBLE_LIB} ${FFTW3_FLOAT_LIB})
endif()
install(TARGETS _cpp_sfw LIBRARY DESTINATION sfw)

# ---------------------------------------------------------------------------
# Target 2: _cpp_sfw_ceres — Ceres L-BFGS backend (optional)
# ---------------------------------------------------------------------------
find_package(Ceres QUIET CONFIG)
if(Ceres_FOUND)
    message(STATUS "Ceres found (${Ceres_VERSION}); building _cpp_sfw_ceres")
    pybind11_add_module(_cpp_sfw_ceres MODULE src/sfw/_cpp/cpp_sfw_ceres.cpp)
    sfw_apply_common_options(_cpp_sfw_ceres)
    target_compile_definitions(_cpp_sfw_ceres PRIVATE GLOG_USE_GLOG_EXPORT)
    if(HAVE_FFTW3)
        target_link_libraries(_cpp_sfw_ceres PRIVATE ${FFTW3_DOUBLE_LIB})
    endif()
    target_link_libraries(_cpp_sfw_ceres PRIVATE Ceres::ceres)
    install(TARGETS _cpp_sfw_ceres LIBRARY DESTINATION sfw)
else()
    message(STATUS "Ceres not found — skipping _cpp_sfw_ceres "
        "(install ceres-solver-devel or brew install ceres-solver to enable)")
endif()
