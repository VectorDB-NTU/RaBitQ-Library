cmake_minimum_required(VERSION 3.20)

project(rabitqlib_consumer LANGUAGES CXX)

set(RABITQ_SOURCE_DIR "" CACHE PATH "Consume the source tree instead of an installed package")
option(RABITQ_EXPECT_SANITIZERS "Require sanitizer usage requirements from the package" OFF)
option(RABITQ_EXPECT_IVF_SSD "Require the ivf_ssd component" OFF)
find_package(OpenMP REQUIRED)
if(RABITQ_SOURCE_DIR)
    set(RABITQ_BUILD_SAMPLES OFF)
    set(RABITQ_BUILD_TESTS OFF)
    set(RABITQ_BUILD_PYTHON_BINDINGS OFF)
    add_subdirectory("${RABITQ_SOURCE_DIR}" rabitqlib)
    set(rabitq_options_target rabitq_compile_options)
    if(TARGET rabitqlib::ivf_ssd)
        set(rabitq_ivf_ssd_found TRUE)
    else()
        set(rabitq_ivf_ssd_found FALSE)
    endif()
else()
    # The ivf_ssd target is exported whenever the component was installed; only the
    # component's FOUND variable tells whether its libaio dependency was found too.
    find_package(rabitqlib CONFIG REQUIRED OPTIONAL_COMPONENTS ivf_ssd)
    set(rabitq_options_target rabitqlib::compile_options)
    set(rabitq_ivf_ssd_found ${rabitqlib_ivf_ssd_FOUND})
    # Check the installation the package was found in, however it was located.
    get_target_property(rabitq_include rabitqlib::index INTERFACE_INCLUDE_DIRECTORIES)
    list(GET rabitq_include 0 rabitq_include)
    # Private since 0.10: the library compiles these, and no installed header needs them.
    foreach(path IN ITEMS third/hnswlib index/detail index/hnsw index/ivf/initializer.hpp
            index/ivf/detail index/ivf/ivf.hpp index/ivf/cluster.hpp index/symqg/detail
            index/symqg/qg.hpp index/symqg/qg_builder.hpp)
        if(EXISTS "${rabitq_include}/rabitqlib/${path}")
            message(FATAL_ERROR "Private header installed: ${path}")
        endif()
    endforeach()
    # The library's license and those of the code it compiles; this assumes the default
    # install layout.
    get_filename_component(rabitq_prefix "${rabitq_include}" DIRECTORY)
    foreach(license IN ITEMS share/doc/rabitqlib/LICENSE share/doc/rabitqlib/faiss-LICENSE
            share/doc/rabitqlib/hnswlib-LICENSE include/rabitqlib/third/Eigen/COPYING.MPL2)
        if(NOT EXISTS "${rabitq_prefix}/${license}")
            message(FATAL_ERROR "License not installed: ${license}")
        endif()
    endforeach()
endif()
if(RABITQ_EXPECT_IVF_SSD AND NOT rabitq_ivf_ssd_found)
    message(FATAL_ERROR "RABITQ_EXPECT_IVF_SSD=ON, but the ivf_ssd component was not found")
endif()

# Check the raw public interface as well as evaluated consumer options below.
# The optimization generators are inactive with AppleClang, so an evaluated-only
# check would miss an accidental declaration that affects GCC and upstream Clang.
get_target_property(rabitq_public_options ${rabitq_options_target} INTERFACE_COMPILE_OPTIONS)
foreach(forbidden IN ITEMS -O3 -march=native -Wall -Wextra -fno-fast-math)
    if("${rabitq_public_options}" MATCHES "${forbidden}")
        message(FATAL_ERROR "Unexpected public compile option: ${forbidden}")
    endif()
endforeach()

add_executable(rabitqlib_consumer main.cpp)
target_link_libraries(rabitqlib_consumer PRIVATE rabitqlib::index)
if(TARGET rabitqlib::rabitqlib OR TARGET rabitq_headers)
    message(FATAL_ERROR "Removed full-library compatibility target is still exported")
endif()

# The supported index classes must not parse encoding, scoring or persistence
# implementations, k-means or the training defaults. hnswlib is no longer installed, but
# add_subdirectory consumers still see it in the source tree.
# index_api_contract.cpp checks their shared contract at compile time.
add_executable(index_api_header_boundary
    index_api_headers_main.cpp hnsw_index_headers.cpp ivf_index_headers.cpp
    symqg_index_headers.cpp index_api_contract.cpp)
target_link_libraries(index_api_header_boundary PRIVATE rabitqlib::index)
foreach(header IN ITEMS
    core/encoder.hpp core/estimator.hpp core/query.hpp core/rotator.hpp
    fastscan/encoder.hpp fastscan/estimator.hpp fastscan/query.hpp
    third/Eigen/Core third/Eigen/Dense
    third/hnswlib/hnswlib.h)
    get_filename_component(directory "${header}" DIRECTORY)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/forbidden/rabitqlib/${directory}")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/forbidden/rabitqlib/${header}"
        "#error Index public header imports an implementation dependency\n")
endforeach()
foreach(header IN ITEMS index/training.hpp
        clustering/rabitqkmeans.hpp clustering/qgkmeans.hpp clustering/qgemeans.hpp
        clustering/detail/kmeans.hpp)
    get_filename_component(directory "${header}" DIRECTORY)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/index-api-forbidden/rabitqlib/${directory}")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/index-api-forbidden/rabitqlib/${header}"
        "#error Index API header imports an implementation dependency\n")
endforeach()
target_include_directories(index_api_header_boundary BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/forbidden" "${CMAKE_CURRENT_BINARY_DIR}/index-api-forbidden")

# K-means, e-means and the training defaults are compiled in the library; their
# headers keep only declarations.
add_library(clustering_header_boundary OBJECT clustering_headers.cpp)
target_link_libraries(clustering_header_boundary PRIVATE rabitqlib::index)
foreach(header IN ITEMS
    core/encoder.hpp core/rotator.hpp
    fastscan/data_layout.hpp fastscan/encoder.hpp fastscan/estimator.hpp
    fastscan/fastscan.hpp fastscan/highacc_fastscan.hpp fastscan/pack_codes.hpp
    fastscan/query.hpp fastscan/detail/lut.hpp
    utils/input_checks.hpp utils/openmp.hpp utils/space.hpp utils/tools.hpp)
    get_filename_component(directory "${header}" DIRECTORY)
    file(MAKE_DIRECTORY
        "${CMAKE_CURRENT_BINARY_DIR}/clustering-forbidden/rabitqlib/${directory}")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/clustering-forbidden/rabitqlib/${header}"
        "#error K-means header imports an implementation dependency\n")
endforeach()
target_include_directories(clustering_header_boundary BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/clustering-forbidden")

add_library(index_types_boundary OBJECT index_types.cpp)
target_link_libraries(index_types_boundary PRIVATE rabitqlib::index)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/types-forbidden/rabitqlib/third/Eigen")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/types-forbidden/rabitqlib/third/Eigen/Dense"
    "#error Index identifiers and candidate values must not depend on Eigen\n")
target_include_directories(index_types_boundary BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/types-forbidden")

# The public headers compile after <windows.h> without NOMINMAX.
add_library(min_max_macros OBJECT min_max_macros.cpp)
target_link_libraries(min_max_macros PRIVATE rabitqlib::index)

add_executable(hnswlib_interposition hnswlib_interposition.cpp)
target_link_libraries(hnswlib_interposition PRIVATE rabitqlib::index)

enable_testing()
add_test(NAME rabitqlib_consumer COMMAND rabitqlib_consumer)
add_test(NAME index_api_header_boundary COMMAND index_api_header_boundary)
add_test(NAME hnswlib_interposition COMMAND hnswlib_interposition)

if(rabitq_ivf_ssd_found)
    # The IVF-SSD class also hides libaio.
    add_executable(ivf_ssd_index_header_boundary ivf_ssd_index_headers.cpp)
    target_link_libraries(ivf_ssd_index_header_boundary PRIVATE rabitqlib::ivf_ssd)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/ivf-ssd-forbidden")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/ivf-ssd-forbidden/libaio.h"
        "#error IVF-SSD API header imports libaio\n")
    target_include_directories(ivf_ssd_index_header_boundary BEFORE PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}/forbidden"
        "${CMAKE_CURRENT_BINARY_DIR}/index-api-forbidden"
        "${CMAKE_CURRENT_BINARY_DIR}/ivf-ssd-forbidden")
    add_test(NAME ivf_ssd_index_header_boundary COMMAND ivf_ssd_index_header_boundary)
endif()

# Inspect evaluated, transitive usage requirements rather than just the direct
# properties of the public interface target. This works with multi-config builds.
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/consumer-options-$<CONFIG>-$<COMPILE_LANGUAGE>.cmake"
    CONTENT "
set(consumer_options [==[$<TARGET_PROPERTY:rabitqlib_consumer,COMPILE_OPTIONS>]==])
set(consumer_features [==[$<TARGET_PROPERTY:rabitqlib_consumer,COMPILE_FEATURES>]==])
set(consumer_definitions [==[$<TARGET_PROPERTY:rabitqlib_consumer,COMPILE_DEFINITIONS>]==])
set(consumer_link_options [==[$<TARGET_PROPERTY:rabitqlib_consumer,LINK_OPTIONS>]==])
set(openmp_options [==[$<TARGET_PROPERTY:OpenMP::OpenMP_CXX,INTERFACE_COMPILE_OPTIONS>]==])
set(expect_msvc ${MSVC})
set(expect_sanitizers ${RABITQ_EXPECT_SANITIZERS})
"
    TARGET rabitqlib_consumer
)
add_test(NAME rabitqlib_consumer_options
    COMMAND "${CMAKE_COMMAND}"
        "-DOPTIONS_FILE=${CMAKE_CURRENT_BINARY_DIR}/consumer-options-$<CONFIG>-CXX.cmake"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/check_options.cmake"
)
