# Run with -DRABITQ_SOURCE_DIR=<checkout> -DWORK_DIR=<scratch directory> -DGENERATOR=<name>
# [-DGENERATOR_PLATFORM=...] [-DGENERATOR_TOOLSET=...] [-DMAKE_PROGRAM=...]
# [-DCXX_COMPILER=...] -P check_native_default.cmake.
# Checks the defaults of RABITQ_ENABLE_NATIVE_OPTIMIZATION and RABITQ_BUILD_SAMPLES: ON for
# a top-level build, OFF under add_subdirectory unless the parent opts in. Also checks that
# a parent's -ffast-math is turned off again for every core source.
#
# Configure only, never build: ccache keys -march=native literally, so building the
# native top-level case in a ccache-enabled CI job could cache objects that a runner
# with another CPU restores (docs/maintaining.md, compiler caches).
cmake_minimum_required(VERSION 3.20)
if(NOT RABITQ_SOURCE_DIR OR NOT WORK_DIR OR NOT GENERATOR)
    message(FATAL_ERROR "RABITQ_SOURCE_DIR, WORK_DIR and GENERATOR are required")
endif()

# Forward the parent build's generator and compiler so that each host configures with the
# compiler it tests. Toolchain files, compiler flags and a compiler given with arguments
# (CXX="ccache g++") are not forwarded; CI sets launchers through the environment.
set(toolchain_options -G "${GENERATOR}")
if(GENERATOR_PLATFORM)
    list(APPEND toolchain_options -A "${GENERATOR_PLATFORM}")
endif()
if(GENERATOR_TOOLSET)
    list(APPEND toolchain_options -T "${GENERATOR_TOOLSET}")
endif()
# Visual Studio and Xcode select the compiler from the platform and toolset.
if(NOT GENERATOR MATCHES "^(Visual Studio|Xcode)")
    if(MAKE_PROGRAM)
        list(APPEND toolchain_options "-DCMAKE_MAKE_PROGRAM=${MAKE_PROGRAM}")
    endif()
    if(CXX_COMPILER)
        list(APPEND toolchain_options "-DCMAKE_CXX_COMPILER=${CXX_COMPILER}")
    endif()
endif()
# Core only without OpenMP: no OpenMP discovery (macOS) and no googletest download.
set(core_options -DRABITQ_BUILD_INDEX=OFF -DRABITQ_BUILD_FASTSCAN=OFF
    -DRABITQ_USE_OPENMP=OFF -DRABITQ_BUILD_TESTS=OFF)

# option() never replaces a cached value, so every case starts from an empty directory.
file(REMOVE_RECURSE "${WORK_DIR}")

function(configure source binary)
    execute_process(COMMAND "${CMAKE_COMMAND}" -S "${source}" -B "${binary}"
        ${toolchain_options} ${core_options} ${ARGN}
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "Configuring ${source} failed (${result}):\n${output}${error}")
    endif()
    set(configure_output "${output}" PARENT_SCOPE)
endfunction()

configure("${RABITQ_SOURCE_DIR}" "${WORK_DIR}/top-level")
foreach(option IN ITEMS RABITQ_ENABLE_NATIVE_OPTIMIZATION RABITQ_BUILD_SAMPLES)
    file(STRINGS "${WORK_DIR}/top-level/CMakeCache.txt" entry REGEX "^${option}:BOOL=")
    if(NOT entry STREQUAL "${option}:BOOL=ON")
        message(FATAL_ERROR "Top-level ${option} default is not ON: '${entry}'")
    endif()
endforeach()

# Read the value rabitq_core received and whether a sample target exists rather than the
# parent's cache, which has no entry when a parent sets a normal variable.
file(MAKE_DIRECTORY "${WORK_DIR}/parent")
file(WRITE "${WORK_DIR}/parent/CMakeLists.txt" [=[
cmake_minimum_required(VERSION 3.20)
project(rabitq_native_default_parent LANGUAGES CXX)
if(NOT MSVC)
    string(APPEND CMAKE_CXX_FLAGS " -ffast-math")
    message(STATUS "parent uses -ffast-math")
endif()
add_subdirectory("${RABITQ_SOURCE_DIR}" rabitq)
get_target_property(options rabitq_core COMPILE_OPTIONS)
if(NOT options MATCHES "<BOOL:([^>]*)>,[^;]*:-march=native>")
    message(FATAL_ERROR "No -march=native option on rabitq_core: ${options}")
endif()
message(STATUS "rabitq_core native optimization: ${CMAKE_MATCH_1}")
if(TARGET core_example)
    message(STATUS "rabitq samples: ON")
else()
    message(STATUS "rabitq samples: OFF")
endif()
]=])

function(check_parent name expected)
    configure("${WORK_DIR}/parent" "${WORK_DIR}/add-subdirectory-${name}"
        "-DRABITQ_SOURCE_DIR=${RABITQ_SOURCE_DIR}" ${ARGN})
    if(NOT configure_output MATCHES "rabitq_core native optimization: ([^\n]*)\n")
        message(FATAL_ERROR "add_subdirectory (${name}) did not report the native option")
    endif()
    if(NOT CMAKE_MATCH_1 STREQUAL expected)
        message(FATAL_ERROR
            "add_subdirectory (${name}) native option is '${CMAKE_MATCH_1}', expected ${expected}")
    endif()
    if(NOT configure_output MATCHES "rabitq samples: ${expected}\n")
        message(FATAL_ERROR "add_subdirectory (${name}) samples are not ${expected}")
    endif()
    # Visual Studio and Xcode write no compile_commands.json.
    if(configure_output MATCHES "parent uses -ffast-math"
            AND NOT GENERATOR MATCHES "^(Visual Studio|Xcode)")
        file(STRINGS "${WORK_DIR}/add-subdirectory-${name}/compile_commands.json" commands
            REGEX "\"command\":")
        if(NOT commands)
            message(FATAL_ERROR "add_subdirectory (${name}) has no compile commands")
        endif()
        foreach(command IN LISTS commands)
            if(NOT command MATCHES " -ffast-math .* -fno-fast-math ")
                message(FATAL_ERROR "-ffast-math is not turned off: ${command}")
            endif()
        endforeach()
    endif()
endfunction()

check_parent(default OFF)
check_parent(opt-in ON -DRABITQ_ENABLE_NATIVE_OPTIMIZATION=ON -DRABITQ_BUILD_SAMPLES=ON)
message(STATUS "Native optimization, sample and fast-math settings are correct")
