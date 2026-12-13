# Keep each benchmark's dependency closure at the boundary it measures.
function(rabitq_hotpath_target name component)
    add_executable(rabitq_${name}_hotpaths ${name}.cpp)
    target_link_libraries(rabitq_${name}_hotpaths PRIVATE rabitqlib::${component})
    rabitq_configure_target(rabitq_${name}_hotpaths)
    set_target_properties(rabitq_${name}_hotpaths PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
endfunction()
rabitq_hotpath_target(core core)
add_test(NAME CoreHotpathEncoding COMMAND rabitq_core_hotpaths 64 32 1 2 1 encode)
add_test(NAME CoreHotpathL2 COMMAND rabitq_core_hotpaths 128 32 1 2 1 l2)
if(RABITQ_BUILD_FASTSCAN)
    rabitq_hotpath_target(fastscan fastscan)
    # The generic estimator it checks against is library-private since 0.10.
    target_include_directories(rabitq_fastscan_hotpaths PRIVATE ${PROJECT_SOURCE_DIR}/src/fastscan)
    add_test(NAME FastScanHotpathStandard COMMAND rabitq_fastscan_hotpaths 128 2 1 standard)
    add_test(NAME FastScanHotpathHacc COMMAND rabitq_fastscan_hotpaths 128 2 1 hacc)
endif()
if(RABITQ_BUILD_INDEX)
    rabitq_hotpath_target(load index)
    # The HNSW centroid router it times is library-private since 0.10.
    target_include_directories(rabitq_load_hotpaths PRIVATE ${PROJECT_SOURCE_DIR}/src/index)
    add_test(NAME SidecarHotpathPrepare COMMAND rabitq_load_hotpaths prepare
        "${CMAKE_CURRENT_BINARY_DIR}/sidecar-smoke" 128 64 1)
    add_test(NAME SidecarHotpathLoad COMMAND rabitq_load_hotpaths load
        "${CMAKE_CURRENT_BINARY_DIR}/sidecar-smoke" 128 64 2)
    set_tests_properties(SidecarHotpathPrepare PROPERTIES FIXTURES_SETUP sidecar_hotpath)
    set_tests_properties(SidecarHotpathLoad PROPERTIES FIXTURES_REQUIRED sidecar_hotpath)

    rabitq_hotpath_target(ivf_add index)
    rabitq_hotpath_target(ivf_search index)
    # It times ivf::IVF, library-private since 0.10, to keep its earlier measurements.
    target_include_directories(rabitq_ivf_search_hotpaths PRIVATE ${PROJECT_SOURCE_DIR}/src/index)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME IvfSearchHotpathReport COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/test_ivf_search.py"
            "$<TARGET_FILE:rabitq_ivf_search_hotpaths>"
            "${PROJECT_SOURCE_DIR}/tests/fixtures/persistence")
    endif()
    add_test(NAME IvfAddHotpathSingle COMMAND rabitq_ivf_add_hotpaths
        "${CMAKE_CURRENT_BINARY_DIR}/ivf-add-smoke-single" 64 8 256 16 1 single)
    add_test(NAME IvfAddHotpathRouted COMMAND rabitq_ivf_add_hotpaths
        "${CMAKE_CURRENT_BINARY_DIR}/ivf-add-smoke-routed" 64 8 256 16 1 routed)
    add_test(NAME IvfAddHotpathSmall COMMAND rabitq_ivf_add_hotpaths
        "${CMAKE_CURRENT_BINARY_DIR}/ivf-add-smoke-small" 64 8 8 1 1 single)
    # Public classes only; also builds standalone against an installed release.
    add_subdirectory(facade)
endif()
