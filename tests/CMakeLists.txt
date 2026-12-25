# Fetch Google Test from its checksummed release archive rather than cloning the repository.
include(FetchContent)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(
  googletest
  URL      https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
  URL_HASH SHA256=8ad598c73ad796e0d8280b082cebd82a630d73e73cd3c70057938a6501bba5d7
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# Automatically register the unit and kernel-reference tests.
file(GLOB_RECURSE UNIT_TESTS CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/unit/*_test.cpp
)
file(GLOB_RECURSE COMMON_SRCS CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/common/*.cpp
)

# Core-only builds must not compile index/clustering tests or their consumers.
set(RABITQ_TEST_TARGET rabitqlib::core)
if(RABITQ_BUILD_FASTSCAN)
    set(RABITQ_TEST_TARGET rabitqlib::fastscan)
else()
    list(FILTER UNIT_TESTS EXCLUDE REGEX "/fastscan/")
endif()
if(RABITQ_BUILD_INDEX)
    set(RABITQ_TEST_TARGET rabitqlib::index)
else()
    list(FILTER UNIT_TESTS EXCLUDE REGEX "/(index|clustering)/")
    list(FILTER UNIT_TESTS EXCLUDE REGEX "/(neon_hnsw|thread_count|buffer|visited_set)_test[.]cpp$")
endif()
if(RABITQ_IVF_SSD_BUILT)
    set(RABITQ_TEST_TARGET rabitqlib::ivf_ssd)
else()
    list(FILTER UNIT_TESTS EXCLUDE REGEX "/ivf_ssd(_index_test[.]cpp$|/)")
endif()

# add executables
add_executable(rabitq_tests
    ${COMMON_SRCS}
    ${UNIT_TESTS}
)
target_include_directories(rabitq_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/common)
target_include_directories(rabitq_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/src/core
    ${PROJECT_SOURCE_DIR}/src/simd)
target_compile_definitions(rabitq_tests PRIVATE
    RABITQ_TEST_LIBRARY_VERSION="${PROJECT_VERSION}"
)
if(RABITQ_BUILD_FASTSCAN)
    target_include_directories(rabitq_tests PRIVATE ${PROJECT_SOURCE_DIR}/src/fastscan)
endif()
if(RABITQ_BUILD_INDEX)
    target_include_directories(rabitq_tests PRIVATE
        ${PROJECT_SOURCE_DIR}/src/clustering
        ${PROJECT_SOURCE_DIR}/src/index)
endif()
set_source_files_properties(unit/rabitqlib/utils/blob_test.cpp
    unit/rabitqlib/fastscan/provisional_quantize_test.cpp
    PROPERTIES COMPILE_DEFINITIONS
    "RABITQ_QUANT_FIXTURE_ROOT=\"${CMAKE_CURRENT_SOURCE_DIR}/python/fixtures/quant\"")
set_source_files_properties(unit/rabitqlib/index/historical_persistence_test.cpp
    unit/rabitqlib/index/ivf_index_test.cpp
    unit/rabitqlib/index/hnsw_index_test.cpp
    unit/rabitqlib/index/hnsw_test.cpp
    unit/rabitqlib/index/symqg_index_test.cpp
    PROPERTIES COMPILE_DEFINITIONS
    "RABITQ_TEST_FIXTURE_ROOT=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures/persistence\"")
rabitq_configure_target(rabitq_tests)

# Link GoogleTest and the library module under test
target_link_libraries(rabitq_tests
    PRIVATE
        GTest::gtest_main
        ${RABITQ_TEST_TARGET}
)

# Discover tests for CTest
include(GoogleTest)
# Allow bounded executable startup time on hosted runners before test enumeration.
gtest_discover_tests(rabitq_tests DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT 30)

add_test(NAME CoreModuleBoundary COMMAND "${CMAKE_COMMAND}"
    "-DRABITQ_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/core_consumer/check_core_boundary.cmake")

# Configures (never builds) the project top-level and under add_subdirectory with this
# build's toolchain. Three Visual Studio configures can exceed run.cmake's 120 s --timeout.
add_test(NAME NativeOptimizationDefault COMMAND "${CMAKE_COMMAND}"
    "-DRABITQ_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
    "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/native-default"
    "-DGENERATOR=${CMAKE_GENERATOR}"
    "-DGENERATOR_PLATFORM=${CMAKE_GENERATOR_PLATFORM}"
    "-DGENERATOR_TOOLSET=${CMAKE_GENERATOR_TOOLSET}"
    "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
    "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/core_consumer/check_native_default.cmake")
set_tests_properties(NativeOptimizationDefault PROPERTIES TIMEOUT 300)

# Registers <test> for an object target that must fail to compile with a message matching
# <expected>. One test builds all of these targets in parallel (the build tree allows one
# build at a time) and each <test> checks the output of its own target. They depend on the
# compiler only: CI runs them in one job per compiler and skips the label elsewhere.
set(rabitq_compile_failure_log "${CMAKE_CURRENT_BINARY_DIR}/compile_failures.log")
function(rabitq_add_compile_failure test target source expected)
    add_library(${target} OBJECT EXCLUDE_FROM_ALL ${source})
    # These units fail to compile by design; keep them out of compile_commands.json,
    # which clang-tidy and editors read. A compiler cache cannot store failures and only
    # slows them down.
    set_target_properties(${target} PROPERTIES
        EXPORT_COMPILE_COMMANDS OFF CXX_COMPILER_LAUNCHER "")
    set_property(GLOBAL APPEND PROPERTY rabitq_compile_failure_targets ${target})
    add_test(NAME ${test} COMMAND "${CMAKE_COMMAND}"
        "-DLOG=${rabitq_compile_failure_log}" -DTARGET=${target}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/core_consumer/compile_failures.cmake")
    # A successful build cannot print the message, so matching it implies the failure.
    set_tests_properties(${test} PROPERTIES
        PASS_REGULAR_EXPRESSION "${expected}"
        FIXTURES_REQUIRED rabitq_compile_failures
        LABELS compile-failure)
endfunction()

# The utils, rabitq_impl, encoder, SplitSingleQuery and rotator templates compiled for fixed
# types: the accepted types compile and link with the tests; each rejected case is
# built on its own and must fail with its message.
add_library(rabitq_template_types OBJECT core_consumer/template_types.cpp)
target_link_libraries(rabitq_template_types PRIVATE rabitqlib::core)
target_link_libraries(rabitq_tests PRIVATE rabitq_template_types)
set(rabitq_float_double "supports only float and double")
set(rabitq_impl_codes "supports only float or double with uint8_t, uint16_t, uint32_t or int codes")
set(rabitq_compact_code_words "supports only float or double with uint8_t, uint16_t, uint32_t or uint64_t words")
set(rabitq_compact_words "supports only float or double with uint8_t\\*, uint16_t\\*, uint32_t\\* or uint64_t\\* codes")
set(rabitq_template_type_cases
    "euclidean_sqr|euclidean_sqr ${rabitq_float_double}"
    "dot_product_dis|dot_product_dis ${rabitq_float_double}"
    "l2norm_sqr|l2norm_sqr ${rabitq_float_double}"
    "dot_product|dot_product ${rabitq_float_double}"
    "data_range|data_range ${rabitq_float_double}"
    "compute_centroid|compute_centroid ${rabitq_float_double}"
    "vec_rescale|vec_rescale ${rabitq_float_double}"
    "normalize_vec|normalize_vec ${rabitq_float_double}"
    "all_finite|all_finite ${rabitq_float_double}"
    "random_gaussian_matrix|random_gaussian_matrix ${rabitq_float_double}"
    "pack_binary_to_bytes|pack_binary_to_bytes supports only uint8_t, uint16_t, uint32_t and uint64_t words"
    "pack_binary|pack_binary_to_bytes supports only uint8_t, uint16_t, uint32_t and uint64_t words"
    "scalar_quantize_normal|scalar_quantize_normal supports only uint8_t, uint16_t and uint32_t codes"
    "scalar_quantize|scalar_quantize_normal supports only uint8_t, uint16_t and uint32_t codes"
    "ip_fxi_float_type|ip_fxi supports only float or double with uint8_t, uint16_t, uint32_t or int"
    "ip_fxi_code_type|ip_fxi supports only float or double with uint8_t, uint16_t, uint32_t or int"
    "compact_one_bit_code_type|quantize_compact_one_bit ${rabitq_compact_words}"
    "compact_one_bit_signed_word|quantize_compact_one_bit ${rabitq_compact_words}"
    "compact_one_bit_char_word|quantize_compact_one_bit ${rabitq_compact_words}"
    "compact_one_bit_data_type|quantize_compact_one_bit ${rabitq_float_double}"
    "compact_ex_bits|quantize_compact_ex_bits ${rabitq_float_double}"
    "compact_codes_code_type|one_bit_compact_codes ${rabitq_compact_code_words}"
    "compact_codes_signed_word|one_bit_compact_codes ${rabitq_compact_code_words}"
    "compact_codes_other_u64|one_bit_compact_codes ${rabitq_compact_code_words}"
    "compact_codes_data_type|one_bit_compact_codes ${rabitq_compact_code_words}"
    "compact_codes_accessor|one_bit_compact_codes ${rabitq_compact_code_words}, and T. or PackedArrayView<T> factors"
    "compact_code_char_word|one_bit_compact_code ${rabitq_compact_code_words}"
    "compact_code_other_u64|one_bit_compact_code ${rabitq_compact_code_words}"
    "quantize_full_single|quantize_full_single ${rabitq_impl_codes}"
    "quantize_full_single_centroid|quantize_full_single ${rabitq_impl_codes}"
    "quantize_scalar|quantize_scalar ${rabitq_impl_codes}"
    "quantize_scalar_centroid|quantize_scalar ${rabitq_impl_codes}"
    "reconstruct_vec|reconstruct_vec ${rabitq_impl_codes}"
    "reconstruct_full_vec|reconstruct_full_vec ${rabitq_impl_codes}"
    "split_single_query|SplitSingleQuery supports only float"
    "one_bit_code_with_factor|one_bit_code_with_factor ${rabitq_float_double}"
    "one_bit_compact_code_to_bytes|one_bit_compact_code_to_bytes supports only float or double with uint8_t, uint16_t, uint32_t or uint64_t words"
    "best_rescale_factor|best_rescale_factor ${rabitq_float_double}"
    "quantize_ex|quantize_ex ${rabitq_impl_codes}"
    "faster_quantize_ex|faster_quantize_ex ${rabitq_impl_codes}"
    "ex_bits_code|ex_bits_code ${rabitq_impl_codes}"
    "ex_bits_code_with_factor|ex_bits_code_with_factor ${rabitq_impl_codes}"
    "ex_bits_compact_code|ex_bits_compact_code supports only float or double with uint8_t codes"
    "combined_code|combined_code ${rabitq_impl_codes}"
    "rabitq_scalar_impl|rabitq_scalar_impl ${rabitq_impl_codes}"
    "rabitq_full_impl|rabitq_full_impl ${rabitq_impl_codes}"
    "code_factors|code_factors ${rabitq_float_double}"
    "split_code_with_factor|split_code_with_factor ${rabitq_float_double}"
    "choose_rotator|choose_rotator ${rabitq_float_double}"
    "matrix_rotator|MatrixRotator ${rabitq_float_double}")
foreach(type_case IN LISTS rabitq_template_type_cases)
    string(FIND "${type_case}" "|" separator)
    string(SUBSTRING "${type_case}" 0 ${separator} case_name)
    math(EXPR message_start "${separator} + 1")
    string(SUBSTRING "${type_case}" ${message_start} -1 case_message)
    set(case_target rabitq_template_type_${case_name})
    rabitq_add_compile_failure(CoreTemplateTypeSets.${case_name} ${case_target}
        core_consumer/template_types.cpp "${case_message}")
    target_link_libraries(${case_target} PRIVATE rabitqlib::core)
    target_compile_definitions(${case_target} PRIVATE RABITQ_TYPE_CASE_${case_name})
endforeach()
# An unsupported type of the compact one-bit encoders is reported once, for the function
# the caller named, not again for one_bit_compact_code_to_bytes.
foreach(case_name IN ITEMS compact_codes_code_type compact_codes_signed_word
        compact_codes_other_u64 compact_codes_data_type compact_code_char_word
        compact_code_other_u64)
    set_tests_properties(CoreTemplateTypeSets.${case_name} PROPERTIES
        FAIL_REGULAR_EXPRESSION "one_bit_compact_code_to_bytes supports")
endforeach()

# The FastScan query classes and templates compiled for fixed types, checked like the
# core ones above.
if(RABITQ_BUILD_FASTSCAN)
    add_library(rabitq_fastscan_template_types OBJECT core_consumer/fastscan_template_types.cpp)
    target_link_libraries(rabitq_fastscan_template_types PRIVATE rabitqlib::fastscan)
    target_link_libraries(rabitq_tests PRIVATE rabitq_fastscan_template_types)
    set(rabitq_fastscan_template_type_cases
        "lut|Lut ${rabitq_float_double}"
        "batch_query|BatchQuery ${rabitq_float_double}"
        "split_batch_query|SplitBatchQuery supports only float"
        "pack_lut|pack_lut ${rabitq_float_double}"
        "qg_batch_estdist|qg_batch_estdist supports only float or double with int32_t accumulation"
        "quantize_one_batch|quantize_one_batch ${rabitq_float_double}"
        "quantize_one_batch_centroid_free|quantize_one_batch ${rabitq_float_double}"
        "quantize_qg_batch|quantize_qg_batch ${rabitq_float_double}"
        "quantize_qg_batch_centroid_free|quantize_qg_batch ${rabitq_float_double}")
    foreach(type_case IN LISTS rabitq_fastscan_template_type_cases)
        string(FIND "${type_case}" "|" separator)
        string(SUBSTRING "${type_case}" 0 ${separator} case_name)
        math(EXPR message_start "${separator} + 1")
        string(SUBSTRING "${type_case}" ${message_start} -1 case_message)
        set(case_target rabitq_fastscan_template_type_${case_name})
        rabitq_add_compile_failure(FastScanTemplateTypeSets.${case_name} ${case_target}
            core_consumer/fastscan_template_types.cpp "${case_message}")
        target_link_libraries(${case_target} PRIVATE rabitqlib::fastscan)
        target_compile_definitions(${case_target} PRIVATE RABITQ_TYPE_CASE_${case_name})
    endforeach()
endif()

# Rotator cannot be implemented outside the library: its constructors are private and
# the library rotators are final. Each case derives from and constructs a Rotator, or
# derives from a library rotator, and must fail to compile.
add_library(rabitq_rotator_subclass OBJECT core_consumer/rotator_subclass.cpp)
target_link_libraries(rabitq_rotator_subclass PRIVATE rabitqlib::core)
target_link_libraries(rabitq_tests PRIVATE rabitq_rotator_subclass)
# GCC quotes 'final' with typographic quotes in UTF-8 locales; Clang and MSVC do not.
set(rabitq_final_base "cannot derive from|is marked .final|declared as .final")
set(rabitq_rotator_subclass_cases
    "float_interface|private[ a-z]*(constructor|member|within)"
    "double_interface|private[ a-z]*(constructor|member|within)"
    "matrix|${rabitq_final_base}"
    "fht_kac|${rabitq_final_base}"
    "fht_block|${rabitq_final_base}")
foreach(subclass_case IN LISTS rabitq_rotator_subclass_cases)
    string(FIND "${subclass_case}" "|" separator)
    string(SUBSTRING "${subclass_case}" 0 ${separator} case_name)
    math(EXPR message_start "${separator} + 1")
    string(SUBSTRING "${subclass_case}" ${message_start} -1 case_message)
    set(case_target rabitq_rotator_subclass_${case_name})
    rabitq_add_compile_failure(CoreRotatorSubclass.${case_name} ${case_target}
        core_consumer/rotator_subclass.cpp "${case_message}")
    target_link_libraries(${case_target} PRIVATE rabitqlib::core)
    target_compile_definitions(${case_target} PRIVATE RABITQ_ROTATOR_CASE_${case_name})
endforeach()

get_property(rabitq_compile_failure_targets GLOBAL PROPERTY rabitq_compile_failure_targets)
add_custom_target(rabitq_compile_failures)
add_dependencies(rabitq_compile_failures ${rabitq_compile_failure_targets})
# The build goes through CMake so that every generator supplies its compiler environment.
add_test(NAME CompileFailureBuild COMMAND "${CMAKE_COMMAND}"
    "-DLOG=${rabitq_compile_failure_log}" "-DBUILD_DIR=${CMAKE_BINARY_DIR}"
    -DCONFIG=$<CONFIG> "-DGENERATOR=${CMAKE_GENERATOR}" -DJOBS=4
    -P "${CMAKE_CURRENT_SOURCE_DIR}/core_consumer/compile_failures.cmake")
set_tests_properties(CompileFailureBuild PROPERTIES
    FIXTURES_SETUP rabitq_compile_failures
    PROCESSORS 4
    TIMEOUT 600
    LABELS compile-failure)

add_test(NAME CoreOpenMPFlagCheck COMMAND "${CMAKE_COMMAND}"
    "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/openmp-flag-check"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/core_consumer/check_no_openmp_test.cmake")

# The OpenMP OFF symbol check must reject each runtime family in this platform's object
# format (Mach-O prefixes C names with an underscore). The fixtures do not link rabitqlib.
if(CMAKE_NM AND NOT MSVC)
    foreach(symbol IN ITEMS GOMP OMP KMPC)
        set(fixture_target rabitq_openmp_symbol_${symbol})
        add_library(${fixture_target} STATIC core_consumer/openmp_symbol_fixture.cpp)
        target_compile_definitions(${fixture_target} PRIVATE RABITQ_OPENMP_SYMBOL_${symbol})
        add_test(NAME CoreOpenMPSymbolCheck.${symbol} COMMAND "${CMAKE_COMMAND}"
            "-DNM=${CMAKE_NM}" "-DCORE=$<TARGET_FILE:${fixture_target}>"
            "-DCONSUMER=$<TARGET_FILE:${fixture_target}>" -DUSE_OPENMP=OFF
            -P "${CMAKE_CURRENT_SOURCE_DIR}/core_consumer/check_symbols.cmake")
        set_tests_properties(CoreOpenMPSymbolCheck.${symbol} PROPERTIES
            PASS_REGULAR_EXPRESSION "OpenMP runtime symbol in disabled build")
    endforeach()
endif()

add_test(NAME PackageVersionCompatibility COMMAND "${CMAKE_COMMAND}"
    "-DVERSION_FILE=${PROJECT_BINARY_DIR}/rabitqlibConfigVersion.cmake"
    "-DPROJECT_VERSION=${PROJECT_VERSION}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/core_consumer/check_package_version.cmake")

add_executable(core_api_v1_consumer fixtures/core_api_v1/consumer.cpp)
target_link_libraries(core_api_v1_consumer PRIVATE rabitqlib::core)
add_test(NAME CoreApiV1Consumer COMMAND core_api_v1_consumer)

foreach(mode IN ITEMS dispatch scalar)
    set(target core_api_no_alloc_${mode})
    add_executable(${target} allocation/core_api_no_alloc.cpp)
    target_link_libraries(${target} PRIVATE rabitqlib::core)
    rabitq_configure_target(${target})
    if(mode STREQUAL "scalar")
        target_compile_definitions(${target} PRIVATE RABITQ_FORCE_SCALAR)
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(${target} PRIVATE RABITQ_WRAP_MALLOC)
        target_link_options(${target} PRIVATE
            -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=realloc
            -Wl,--wrap=aligned_alloc -Wl,--wrap=posix_memalign)
    endif()
    add_test(NAME ${target} COMMAND ${target})
endforeach()

# Core sources that include Eigen under a namespace of their own must reference no symbol
# of the real one, so a consumer's Eigen copies cannot replace theirs.
if(CMAKE_NM AND NOT MSVC)
    add_test(NAME CoreVendoredSymbols COMMAND "${CMAKE_COMMAND}"
        "-DNM=${CMAKE_NM}" "-DARCHIVE=$<TARGET_FILE:rabitq_core>" -DCHECK=eigen
        "-DMEMBERS=rabitq_impl.cpp.o,rotator.cpp.o,space.cpp.o"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/integration/check_vendored_symbols.cmake")
endif()

if(RABITQ_BUILD_INDEX)
    if(CMAKE_NM AND NOT MSVC)
        add_test(NAME IndexVendoredSymbols COMMAND "${CMAKE_COMMAND}"
            "-DNM=${CMAKE_NM}" "-DARCHIVE=$<TARGET_FILE:rabitq_index>" -DCHECK=hnswlib
            -P "${CMAKE_CURRENT_SOURCE_DIR}/integration/check_vendored_symbols.cmake")
        if(RABITQ_IVF_SSD_BUILT)
            add_test(NAME IvfSsdVendoredSymbols COMMAND "${CMAKE_COMMAND}"
                "-DNM=${CMAKE_NM}" "-DARCHIVE=$<TARGET_FILE:rabitq_ivf_ssd>" -DCHECK=hnswlib
                -P "${CMAKE_CURRENT_SOURCE_DIR}/integration/check_vendored_symbols.cmake")
        endif()
    endif()

    if(RABITQ_BUILD_SAMPLES)
        # The Python CLI integration test validates indexes without Python bindings.
        add_executable(cpp_example_index_check integration/cpp_example_index_check.cpp)
        target_link_libraries(cpp_example_index_check PRIVATE rabitqlib::index)
        rabitq_configure_target(cpp_example_index_check)
        set_target_properties(cpp_example_index_check PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/bin")
    endif()

    # Binding is initialized before main; test it in its own process.
    add_test(NAME OpenMPBinding COMMAND rabitq_tests
        --gtest_filter=ThreadCount.BoundParallelForUsesRuntimePlacementAndPropagatesErrors)
    # GoogleTest exits 0 when a filter matches nothing; require the one expected test
    # to be selected. It skips itself on runtimes without thread placement (MSVC).
    set_tests_properties(OpenMPBinding PROPERTIES
        ENVIRONMENT "OMP_PROC_BIND=spread;OMP_PLACES=threads;OMP_NUM_THREADS=4"
        PASS_REGULAR_EXPRESSION "\\[  PASSED  \\] 1 test\\.;\\[  SKIPPED \\] 1 test"
        FAIL_REGULAR_EXPRESSION "\\[  FAILED  \\]")

    # Substitute CPU predicates only in this executable to exercise real cached dispatch
    # on a CPU without SIMD. The static library's detector object is not linked here.
    add_executable(fastscan_no_simd_test dispatch/fastscan_no_simd_test.cpp
        dispatch/fastscan_backend_test.cpp)
    target_include_directories(fastscan_no_simd_test PRIVATE
        ${PROJECT_SOURCE_DIR}/src/clustering
        ${PROJECT_SOURCE_DIR}/src/fastscan)
    target_link_libraries(fastscan_no_simd_test PRIVATE GTest::gtest_main rabitqlib::index)
    rabitq_configure_target(fastscan_no_simd_test)
    gtest_discover_tests(fastscan_no_simd_test DISCOVERY_MODE PRE_TEST)

    add_executable(construction_failure_test failures/construction_failure_test.cpp)
    target_link_libraries(construction_failure_test PRIVATE GTest::gtest_main rabitqlib::index)
    target_include_directories(construction_failure_test PRIVATE ${PROJECT_SOURCE_DIR}/src/index)
    rabitq_configure_target(construction_failure_test)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(construction_failure_test PRIVATE RABITQ_WRAP_CONSTRUCTION_ALLOCATIONS)
        target_link_options(construction_failure_test PRIVATE
            -Wl,--wrap=malloc -Wl,--wrap=aligned_alloc -Wl,--wrap=free)
    endif()
    gtest_discover_tests(construction_failure_test DISCOVERY_MODE PRE_TEST)

    # Keep the global allocation-failure override isolated from the main suite.
    add_executable(hnsw_add_allocation_test failures/hnsw_add_allocation_test.cpp)
    target_link_libraries(hnsw_add_allocation_test PRIVATE GTest::gtest_main rabitqlib::index)
    target_include_directories(hnsw_add_allocation_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/common ${PROJECT_SOURCE_DIR}/src/index)
    rabitq_configure_target(hnsw_add_allocation_test)
    gtest_discover_tests(hnsw_add_allocation_test DISCOVERY_MODE PRE_TEST)

    add_executable(ivf_index_allocation_test failures/ivf_index_allocation_test.cpp)
    target_link_libraries(ivf_index_allocation_test PRIVATE GTest::gtest_main rabitqlib::index)
    rabitq_configure_target(ivf_index_allocation_test)
    gtest_discover_tests(ivf_index_allocation_test DISCOVERY_MODE PRE_TEST)

    if(RABITQ_IVF_SSD_BUILT)
        # Isolated like the allocation tests: it wraps system calls for the whole program.
        add_executable(ivf_ssd_failure_test failures/ivf_ssd_failure_test.cpp)
        target_include_directories(ivf_ssd_failure_test PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/common
        )
        target_link_libraries(ivf_ssd_failure_test PRIVATE
            GTest::gtest_main
            rabitqlib::ivf_ssd
        )
        target_link_options(ivf_ssd_failure_test PRIVATE
            -Wl,--wrap=pwrite,--wrap=fstatvfs,--wrap=io_setup,--wrap=io_destroy)
        rabitq_configure_target(ivf_ssd_failure_test)
        gtest_discover_tests(ivf_ssd_failure_test DISCOVERY_MODE PRE_TEST)
    endif()

endif()

# Message to verify files are found
message(STATUS "Discovered test files:")
foreach(TEST_SRC ${UNIT_TESTS})
    file(RELATIVE_PATH REL_PATH ${CMAKE_CURRENT_SOURCE_DIR} ${TEST_SRC})
    message(STATUS "  - ${REL_PATH}")
endforeach()

add_executable(core_static_init core_consumer/core_static_init.cpp)
target_link_libraries(core_static_init PRIVATE rabitqlib::core)
add_test(NAME CoreStaticInitialization COMMAND core_static_init)

if(RABITQ_BUILD_FASTSCAN)
    add_executable(fastscan_backend_test dispatch/fastscan_backend_test.cpp)
    target_include_directories(fastscan_backend_test PRIVATE ${PROJECT_SOURCE_DIR}/src/fastscan)
    target_link_libraries(fastscan_backend_test PRIVATE GTest::gtest_main rabitqlib::fastscan)
    rabitq_configure_target(fastscan_backend_test)
    gtest_discover_tests(fastscan_backend_test DISCOVERY_MODE PRE_TEST TEST_PREFIX "Native.")

    add_executable(modules_static_init dispatch/modules_static_init.cpp)
    target_link_libraries(modules_static_init PRIVATE ${RABITQ_TEST_TARGET})
    target_include_directories(modules_static_init PRIVATE ${PROJECT_SOURCE_DIR}/src/simd)
    if(RABITQ_BUILD_INDEX)
        target_compile_definitions(modules_static_init PRIVATE RABITQ_TEST_INDEX)
        target_include_directories(modules_static_init PRIVATE ${PROJECT_SOURCE_DIR}/src/index)
    endif()
    add_test(NAME ModulesStaticInitialization COMMAND modules_static_init)
endif()

# Run allocation replacement in a separate process; this also exercises core-only builds.
add_executable(compact_codes_failure_test failures/compact_codes_failure_test.cpp)
target_link_libraries(compact_codes_failure_test PRIVATE GTest::gtest_main)
if(RABITQ_BUILD_FASTSCAN)
    target_link_libraries(compact_codes_failure_test PRIVATE rabitqlib::fastscan)
    target_include_directories(compact_codes_failure_test PRIVATE ${PROJECT_SOURCE_DIR}/src/fastscan)
    target_compile_definitions(compact_codes_failure_test PRIVATE RABITQ_TEST_FASTSCAN)
else()
    target_link_libraries(compact_codes_failure_test PRIVATE rabitqlib::core)
endif()
rabitq_configure_target(compact_codes_failure_test)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_definitions(compact_codes_failure_test PRIVATE RABITQ_WRAP_COMPACT_ALLOCATIONS)
    target_link_options(compact_codes_failure_test PRIVATE -Wl,--wrap=malloc -Wl,--wrap=realloc)
endif()
gtest_discover_tests(compact_codes_failure_test DISCOVERY_MODE PRE_TEST)
