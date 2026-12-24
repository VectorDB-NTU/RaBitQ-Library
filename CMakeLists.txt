cmake_minimum_required(VERSION 3.20)

project(RaBitQLib VERSION 0.10.1 LANGUAGES CXX)

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(RABITQ_BUILD_FASTSCAN "Build batch scoring and FastScan SIMD kernels" ON)
option(RABITQ_BUILD_INDEX "Build ANN indexes and clustering" ON)
option(RABITQ_BUILD_SAMPLES "Build C++ sample programs" ON)
option(RABITQ_BUILD_TESTS "Build C++ tests" OFF)
option(RABITQ_BUILD_BENCHMARKS "Build component quantization and hot-path benchmarks" OFF)
option(RABITQ_BUILD_PYTHON_BINDINGS "Build Python bindings" OFF)
option(RABITQ_USE_OPENMP "Use OpenMP for parallel helpers (required by ANN indexes)" ON)
option(RABITQ_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
# Native tuning defaults to ON only when this project is the top-level build; add_subdirectory
# and FetchContent consumers get portable code unless they opt in. Distributed packages must
# set it OFF explicitly. PROJECT_IS_TOP_LEVEL would need CMake 3.21.
set(rabitq_native_default OFF)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(rabitq_native_default ON)
endif()
option(
    RABITQ_ENABLE_NATIVE_OPTIMIZATION
    "Optimize generic code for the build machine"
    ${rabitq_native_default}
)
# Keep the parent project's setting. AUTO enables IVF-SSD on Linux when index
# support is enabled and CMake finds libaio.
if(NOT DEFINED RABITQ_BUILD_IVF_SSD)
    set(RABITQ_BUILD_IVF_SSD AUTO CACHE STRING
        "Build the IVF-SSD component (Linux, libaio): AUTO, ON or OFF")
    set_property(CACHE RABITQ_BUILD_IVF_SSD PROPERTY STRINGS AUTO ON OFF)
endif()
# Local race checks of the C++ tests; see tests/README.md. Not run in CI.
option(RABITQ_ENABLE_TSAN "Enable ThreadSanitizer" OFF)

if(RABITQ_ENABLE_TSAN AND RABITQ_ENABLE_SANITIZERS)
    message(FATAL_ERROR "RABITQ_ENABLE_TSAN cannot be combined with RABITQ_ENABLE_SANITIZERS")
endif()

if(RABITQ_ENABLE_TSAN AND RABITQ_BUILD_PYTHON_BINDINGS)
    message(FATAL_ERROR "RABITQ_ENABLE_TSAN supports C++ test builds only; disable RABITQ_BUILD_PYTHON_BINDINGS")
endif()

# The instrumentation flags below apply only to Clang and GCC; others would build untested.
if(RABITQ_ENABLE_TSAN AND NOT CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|GNU)$")
    message(FATAL_ERROR "RABITQ_ENABLE_TSAN requires Clang or GCC, not ${CMAKE_CXX_COMPILER_ID}")
endif()

if(RABITQ_BUILD_INDEX AND NOT RABITQ_BUILD_FASTSCAN)
    message(FATAL_ERROR "RABITQ_BUILD_INDEX requires RABITQ_BUILD_FASTSCAN=ON")
endif()

if(RABITQ_BUILD_PYTHON_BINDINGS AND NOT RABITQ_BUILD_INDEX)
    message(FATAL_ERROR "RABITQ_BUILD_PYTHON_BINDINGS requires RABITQ_BUILD_INDEX=ON")
endif()

if(RABITQ_BUILD_INDEX AND NOT RABITQ_USE_OPENMP)
    message(FATAL_ERROR "ANN indexes require RABITQ_USE_OPENMP=ON; disable RABITQ_BUILD_INDEX for an OpenMP-free numerical library")
endif()

if(RABITQ_USE_OPENMP)
    include(cmake/rabitqOpenMP.cmake)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()

string(TOUPPER "${RABITQ_BUILD_IVF_SSD}" rabitq_ivf_ssd_mode)
if(NOT rabitq_ivf_ssd_mode MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "RABITQ_BUILD_IVF_SSD must be AUTO, ON or OFF")
endif()
set(RABITQ_IVF_SSD_BUILT OFF)
if(NOT rabitq_ivf_ssd_mode STREQUAL "OFF")
    set(rabitq_ivf_ssd_missing "")
    if(NOT RABITQ_BUILD_INDEX)
        set(rabitq_ivf_ssd_missing "RABITQ_BUILD_INDEX=ON")
    elseif(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(rabitq_ivf_ssd_missing "Linux")
    else()
        include(cmake/rabitqLibaio.cmake)
        if(NOT TARGET rabitqlib::libaio)
            set(rabitq_ivf_ssd_missing "libaio (libaio.h and the aio library)")
        endif()
    endif()
    if(rabitq_ivf_ssd_missing)
        if(rabitq_ivf_ssd_mode STREQUAL "ON")
            message(FATAL_ERROR
                "RABITQ_BUILD_IVF_SSD=ON requires ${rabitq_ivf_ssd_missing}")
        endif()
        message(STATUS "Not building the IVF-SSD component: it requires "
            "${rabitq_ivf_ssd_missing}")
    else()
        set(RABITQ_IVF_SSD_BUILT ON)
    endif()
endif()

add_library(rabitq_compile_options INTERFACE)
target_compile_features(rabitq_compile_options INTERFACE cxx_std_17)
target_compile_definitions(rabitq_compile_options INTERFACE
    RABITQ_USE_OPENMP=$<BOOL:${RABITQ_USE_OPENMP}>
    # Eigen-backed TLS/storage may be allocated by native code and freed by a
    # generic consumer. Keep its layout and aligned-allocation policy identical.
    EIGEN_MAX_ALIGN_BYTES=64 EIGEN_MAX_STATIC_ALIGN_BYTES=64)
if(RABITQ_USE_OPENMP)
    target_link_libraries(rabitq_compile_options INTERFACE OpenMP::OpenMP_CXX)
endif()
if(MSVC)
    # MSVC spells the GNU restrict extension differently. Public headers use
    # __restrict__, so consumers need the same definition as the library.
    target_compile_definitions(rabitq_compile_options INTERFACE __restrict__=__restrict)
    # Eigen's inline code must have one ISA-independent definition across the
    # generic, AVX2, and AVX-512 translation units on MSVC.
    target_compile_definitions(rabitq_compile_options INTERFACE EIGEN_DONT_VECTORIZE)
endif()
if(RABITQ_ENABLE_SANITIZERS)
    # Keep sanitizer instrumentation consistent across public inline code and
    # compiled components, including their runtime linkage.
    # float-cast-overflow and float-divide-by-zero are not part of "undefined";
    # quantization converts floats to integers, so enable them explicitly.
    target_compile_options(rabitq_compile_options INTERFACE
        "$<$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>:-fsanitize=address,undefined,float-cast-overflow,float-divide-by-zero;-fno-omit-frame-pointer>"
    )
    target_link_options(rabitq_compile_options INTERFACE
        $<$<CXX_COMPILER_ID:Clang,GNU>:-fsanitize=address,undefined,float-cast-overflow,float-divide-by-zero>
    )
endif()
if(RABITQ_ENABLE_TSAN)
    # Like the sanitizers above, instrument public inline code and compiled components.
    target_compile_options(rabitq_compile_options INTERFACE
        "$<$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>:-fsanitize=thread;-fno-omit-frame-pointer>"
    )
    target_link_options(rabitq_compile_options INTERFACE
        $<$<CXX_COMPILER_ID:Clang,GNU>:-fsanitize=thread>
    )
endif()

function(rabitq_configure_target target)
    # Apply project build policy only to first-party targets, never consumers.
    target_compile_options(${target} PRIVATE
        $<$<AND:$<CONFIG:Release>,$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>>:-O3>
        $<$<AND:$<BOOL:${RABITQ_ENABLE_NATIVE_OPTIMIZATION}>,$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>>:-march=native>
        "$<$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>:-Wall;-Wextra>"
    )
endfunction()

set(RABITQ_CORE_SOURCES
    src/core/api.cpp
    src/core/blob.cpp
    src/core/encoder.cpp
    src/core/fast_scale_table.cpp
    src/core/pack_excode.cpp
    src/core/provisional.cpp
    src/core/query.cpp
    src/core/rabitq_impl.cpp
    src/core/rabitq_impl_codes.cpp
    src/core/random_matrix.cpp
    src/core/rotator.cpp
    src/utils/cpu_features.cpp
    src/utils/input_checks.cpp
    src/utils/space.cpp
    src/utils/thread_count.cpp
    src/utils/warmup_space.cpp
    src/simd/dispatch.cpp
    src/simd/space_generic.cpp
    src/simd/quantization_generic.cpp
    src/simd/matrix_generic.cpp
)

set(RABITQ_CORE_AVX2_SOURCES
    src/simd/quantization_avx2.cpp
    src/simd/pack_excode_avx2.cpp
    src/simd/space_excode_avx2.cpp
    src/simd/space_avx2.cpp
    src/simd/matrix_avx2.cpp
    src/simd/warmup_avx2.cpp
    src/simd/rotator_avx2.cpp
)

set(RABITQ_CORE_AVX512_SOURCES
    src/simd/quantization_avx512.cpp
    src/simd/pack_excode_avx512.cpp
    src/simd/space_excode_avx512.cpp
    src/simd/space_avx512.cpp
    src/simd/matrix_avx512.cpp
    src/simd/rotator_avx512.cpp
)

set(RABITQ_AVX512_POPCNT_SOURCES
    src/simd/warmup_avx512.cpp
)

set(RABITQ_FASTSCAN_AVX2_SOURCES
    src/fastscan/fastscan_avx2.cpp
    src/fastscan/estimator_avx2.cpp
)

set(RABITQ_FASTSCAN_AVX512_SOURCES
    src/fastscan/fastscan_avx512.cpp
    src/fastscan/estimator_avx512.cpp
)

set(RABITQ_HNSW_AVX2_SOURCES
    src/index/hnsw/hnsw_search_avx2.cpp
)

set(RABITQ_HNSW_AVX512_CORE_SOURCES
    src/index/hnsw/hnsw_search_avx512_core.cpp
)

set(RABITQ_HNSW_AVX512_POPCNT_SOURCES
    src/index/hnsw/hnsw_search_avx512_popcnt.cpp
)

# Select source groups from the target architecture, never the build host's ISA.
set(RABITQ_TARGET_PROCESSOR "${CMAKE_SYSTEM_PROCESSOR}")
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(RABITQ_TARGET_PROCESSOR "${CMAKE_OSX_ARCHITECTURES}")
endif()
string(TOLOWER "${RABITQ_TARGET_PROCESSOR}" RABITQ_TARGET_PROCESSOR)
if(RABITQ_TARGET_PROCESSOR MATCHES "^(x86_64|amd64)$")
    set(RABITQ_ARCH_SOURCES
        ${RABITQ_CORE_AVX2_SOURCES}
        ${RABITQ_CORE_AVX512_SOURCES}
        ${RABITQ_AVX512_POPCNT_SOURCES}
    )
    set(RABITQ_FASTSCAN_ARCH_SOURCES
        ${RABITQ_FASTSCAN_AVX2_SOURCES}
        ${RABITQ_FASTSCAN_AVX512_SOURCES}
    )
    set(RABITQ_INDEX_ARCH_SOURCES
        ${RABITQ_HNSW_AVX2_SOURCES}
        ${RABITQ_HNSW_AVX512_CORE_SOURCES}
        ${RABITQ_HNSW_AVX512_POPCNT_SOURCES}
    )
elseif(RABITQ_TARGET_PROCESSOR MATCHES "^(arm64|aarch64)$")
    set(RABITQ_ARCH_SOURCES
        src/simd/space_neon.cpp
        src/simd/space_packed_neon.cpp
        src/simd/rotator_neon.cpp
        src/simd/query_neon.cpp
    )
    set(RABITQ_FASTSCAN_ARCH_SOURCES src/fastscan/fastscan_neon.cpp)
    set(RABITQ_INDEX_ARCH_SOURCES src/index/hnsw/hnsw_search_neon.cpp)
else()
    message(FATAL_ERROR "Supported targets are x86-64 and ARM64 (single architecture)")
endif()

add_library(rabitq_core STATIC
    ${RABITQ_CORE_SOURCES}
    ${RABITQ_ARCH_SOURCES}
    src/simd/portable_generic.cpp
)
add_library(rabitqlib::core ALIAS rabitq_core)

target_include_directories(rabitq_core PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(rabitq_core PUBLIC rabitq_compile_options)
set_target_properties(rabitq_core PROPERTIES
    EXPORT_NAME core
    POSITION_INDEPENDENT_CODE ON
)
rabitq_configure_target(rabitq_core)

if(MSVC)
    set_source_files_properties(
        ${RABITQ_CORE_AVX2_SOURCES} ${RABITQ_FASTSCAN_AVX2_SOURCES}
        ${RABITQ_HNSW_AVX2_SOURCES}
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
    )
    # MSVC enables the complete F/CD/VL/BW/DQ group. Keep the optional
    # backend's runtime guard in cpu_features.cpp aligned with this flag.
    set_source_files_properties(
        ${RABITQ_CORE_AVX512_SOURCES} ${RABITQ_FASTSCAN_AVX512_SOURCES}
        ${RABITQ_AVX512_POPCNT_SOURCES}
        ${RABITQ_HNSW_AVX512_CORE_SOURCES} ${RABITQ_HNSW_AVX512_POPCNT_SOURCES}
        PROPERTIES COMPILE_OPTIONS "/arch:AVX512"
    )
else()
    set_source_files_properties(
        ${RABITQ_CORE_AVX2_SOURCES} ${RABITQ_FASTSCAN_AVX2_SOURCES}
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma"
    )
    set_source_files_properties(
        ${RABITQ_CORE_AVX512_SOURCES} ${RABITQ_FASTSCAN_AVX512_SOURCES}
        PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mfma"
    )
    set_source_files_properties(${RABITQ_AVX512_POPCNT_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vpopcntdq;-mfma"
    )
    set_source_files_properties(${RABITQ_HNSW_AVX2_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-mavx2;-mfma"
    )
    set_source_files_properties(${RABITQ_HNSW_AVX512_CORE_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx2;-mfma"
    )
    set_source_files_properties(${RABITQ_HNSW_AVX512_POPCNT_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vpopcntdq;-mfma"
    )
endif()

set(RABITQ_INSTALL_TARGETS rabitq_core rabitq_compile_options)
if(RABITQ_BUILD_FASTSCAN)
    add_library(rabitq_fastscan STATIC
        src/fastscan/encoder.cpp
        src/fastscan/encoder_parallel.cpp
        src/fastscan/estimator.cpp
        src/fastscan/estimator_generic.cpp
        src/fastscan/fastscan_dispatch.cpp
        src/fastscan/fastscan_generic.cpp
        src/fastscan/lut.cpp
        src/fastscan/pack_codes.cpp
        src/fastscan/provisional.cpp
        src/fastscan/query.cpp
        ${RABITQ_FASTSCAN_ARCH_SOURCES}
    )
    add_library(rabitqlib::fastscan ALIAS rabitq_fastscan)
    target_link_libraries(rabitq_fastscan PUBLIC rabitq_core)
    set_target_properties(rabitq_fastscan PROPERTIES
        EXPORT_NAME fastscan
        POSITION_INDEPENDENT_CODE ON
    )
    rabitq_configure_target(rabitq_fastscan)
    list(APPEND RABITQ_INSTALL_TARGETS rabitq_fastscan)
endif()
if(RABITQ_BUILD_INDEX)
    add_library(rabitq_index STATIC
        src/clustering/kmeans.cpp
        src/clustering/qg_assigner.cpp
        src/clustering/qgemeans.cpp
        src/clustering/qgkmeans.cpp
        src/clustering/rabitqkmeans.cpp
        src/index/format/format2.cpp
        src/index/hnsw/hnsw.cpp
        src/index/hnsw/hnsw_format.cpp
        src/index/hnsw/hnsw_index.cpp
        src/index/hnsw/hnsw_legacy.cpp
        src/index/ivf/ivf.cpp
        src/index/ivf/ivf_format.cpp
        src/index/ivf/ivf_index.cpp
        src/index/ivf/ivf_initializer.cpp
        src/index/ivf/ivf_legacy.cpp
        src/index/ivf/ivf_search.cpp
        src/index/symqg/symqg.cpp
        src/index/symqg/symqg_builder.cpp
        src/index/symqg/symqg_format.cpp
        src/index/symqg/symqg_legacy.cpp
        src/index/symqg/symqg_index.cpp
        src/index/symqg/pipnn.cpp
        src/index/hnsw/hnsw_dispatch.cpp
        src/index/hnsw/hnsw_search_generic.cpp
        src/index/common/visited_set_hash.cpp
        ${RABITQ_INDEX_ARCH_SOURCES}
    )
    add_library(rabitqlib::index ALIAS rabitq_index)
    target_link_libraries(rabitq_index PUBLIC rabitq_fastscan)
    # Index files record the library version that wrote them.
    target_compile_definitions(rabitq_index PRIVATE
        RABITQ_LIBRARY_VERSION="${PROJECT_VERSION}"
    )
    set_target_properties(rabitq_index PROPERTIES
        EXPORT_NAME index
        POSITION_INDEPENDENT_CODE ON
    )
    rabitq_configure_target(rabitq_index)
    # QGEMeans' e-means updates in this file round every float operation separately,
    # so their results do not depend on -march/-mtune, RABITQ_ENABLE_NATIVE_OPTIMIZATION
    # or whether the target has FMA. GCC fuses a * b + c across statements wherever FMA
    # is available (aarch64, -mfma, -march=native), and Clang/AppleClang within an
    # expression. Centroid-graph construction, graph-search distances, the iteration
    # shift and the exact final assignment are computed in other sources with the
    # library's flags, so QGEMeans as a whole is still neither build-independent nor
    # bitwise identical across platforms. MSVC does not contract by default.
    set_source_files_properties(src/clustering/qgemeans.cpp PROPERTIES COMPILE_OPTIONS
        "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>"
    )

    list(APPEND RABITQ_INSTALL_TARGETS rabitq_index)
endif()
if(RABITQ_IVF_SSD_BUILT)
    add_library(rabitq_ivf_ssd STATIC
        src/index/ivf_ssd/aio.cpp
        src/index/ivf_ssd/codec.cpp
        src/index/ivf_ssd/collector.cpp
        src/index/ivf_ssd/engine.cpp
        src/index/ivf_ssd/irq.cpp
        src/index/ivf_ssd/ivf_ssd_index.cpp
        src/index/ivf_ssd/layout.cpp
        src/index/ivf_ssd/persistence.cpp
        src/index/ivf_ssd/routing.cpp
        src/index/ivf_ssd/search.cpp
        src/index/ivf_ssd/writer.cpp
    )
    add_library(rabitqlib::ivf_ssd ALIAS rabitq_ivf_ssd)
    target_link_libraries(rabitq_ivf_ssd PUBLIC rabitq_index PRIVATE rabitqlib::libaio)
    target_compile_definitions(rabitq_ivf_ssd PRIVATE
        RABITQ_LIBRARY_VERSION="${PROJECT_VERSION}"
    )
    set_target_properties(rabitq_ivf_ssd PROPERTIES
        EXPORT_NAME ivf_ssd
        POSITION_INDEPENDENT_CODE ON
    )
    rabitq_configure_target(rabitq_ivf_ssd)
    list(APPEND RABITQ_INSTALL_TARGETS rabitq_ivf_ssd)
endif()
set_target_properties(rabitq_compile_options PROPERTIES EXPORT_NAME compile_options)

install(TARGETS ${RABITQ_INSTALL_TARGETS}
    EXPORT rabitqlibTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
# Install only the enabled components and their header dependencies. Detail headers
# carry the templates and declarations public headers need, but are not supported
# public APIs.
set(rabitq_include_dir "${CMAKE_INSTALL_INCLUDEDIR}/rabitqlib")
install(DIRECTORY include/rabitqlib/core DESTINATION "${rabitq_include_dir}")
install(FILES
    include/rabitqlib/utils/bitops.hpp
    include/rabitqlib/utils/cpu_features.hpp
    include/rabitqlib/utils/input_checks.hpp
    include/rabitqlib/utils/memory.hpp
    include/rabitqlib/utils/openmp.hpp
    include/rabitqlib/utils/packed.hpp
    include/rabitqlib/utils/path.hpp
    include/rabitqlib/utils/space.hpp
    include/rabitqlib/utils/tools.hpp
    include/rabitqlib/utils/warmup_space.hpp
    DESTINATION "${rabitq_include_dir}/utils")
install(DIRECTORY include/rabitqlib/third/Eigen
    DESTINATION "${rabitq_include_dir}/third")
if(RABITQ_BUILD_FASTSCAN)
    install(DIRECTORY include/rabitqlib/fastscan DESTINATION "${rabitq_include_dir}")
endif()
if(RABITQ_BUILD_INDEX)
    install(DIRECTORY include/rabitqlib/index include/rabitqlib/clustering
        DESTINATION "${rabitq_include_dir}"
        PATTERN "ivf_ssd_index.hpp" EXCLUDE
        PATTERN "ivf_ssd" EXCLUDE)
    install(FILES include/rabitqlib/utils/io.hpp
        include/rabitqlib/utils/stopw.hpp DESTINATION "${rabitq_include_dir}/utils")
    # The library compiles the vendored hnswlib, and HNSW-RaBitQ derives from it;
    # its headers stay private, but its license ships with the binaries.
    install(FILES include/rabitqlib/third/hnswlib/LICENSE
        DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/doc/rabitqlib" RENAME hnswlib-LICENSE)
endif()
if(RABITQ_IVF_SSD_BUILT)
    install(FILES include/rabitqlib/index/ivf_ssd_index.hpp
        DESTINATION "${rabitq_include_dir}/index")
    install(DIRECTORY include/rabitqlib/index/ivf_ssd
        DESTINATION "${rabitq_include_dir}/index")
endif()

set(rabitqlib_cmake_dir "${CMAKE_INSTALL_LIBDIR}/cmake/rabitqlib")
configure_package_config_file(
    cmake/rabitqlibConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/rabitqlibConfig.cmake"
    INSTALL_DESTINATION "${rabitqlib_cmake_dir}"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/rabitqlibConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    # Before 1.0 a minor release may break the API.
    COMPATIBILITY SameMinorVersion
)
install(EXPORT rabitqlibTargets
    FILE rabitqlibTargets.cmake
    NAMESPACE rabitqlib::
    DESTINATION "${rabitqlib_cmake_dir}"
)
install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/rabitqOpenMP.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/rabitqlibConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/rabitqlibConfigVersion.cmake"
    DESTINATION "${rabitqlib_cmake_dir}"
)
if(RABITQ_IVF_SSD_BUILT)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/cmake/rabitqLibaio.cmake"
        DESTINATION "${rabitqlib_cmake_dir}")
endif()

if(RABITQ_BUILD_TESTS OR RABITQ_BUILD_BENCHMARKS)
    enable_testing()
endif()

if(RABITQ_BUILD_SAMPLES)
    add_subdirectory(sample/cpp)
endif()

if(RABITQ_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks/core)
    add_subdirectory(benchmarks/hotpaths)
endif()

if(RABITQ_BUILD_PYTHON_BINDINGS)
    add_subdirectory(python_bindings)
endif()

if(RABITQ_BUILD_TESTS)
    add_subdirectory(tests)
endif()
