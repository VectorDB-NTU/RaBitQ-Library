# 1. Tell pybind11 to use the modern FindPython module.
set(PYBIND11_FINDPYTHON ON)
if(PYTHON_EXECUTABLE AND NOT Python_EXECUTABLE)
    set(Python_EXECUTABLE "${PYTHON_EXECUTABLE}")
endif()

# 2. Locate Python, NumPy, and pybind11 from the active Python environment.
# Request module-development files without requiring libpython for embedding,
# which manylinux images do not provide.
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module NumPy)
find_package(pybind11 CONFIG REQUIRED)

# 3. Define the shared pybind11 module.
pybind11_add_module(_rabitqlib
    rabitq_bindings.cpp
    hnsw_bindings.cpp
    ivf_bindings.cpp
    symqg_bindings.cpp
    kmeans_bindings.cpp
    quant_bindings.cpp
)

add_library(rabitqlib::python ALIAS _rabitqlib)

target_include_directories(_rabitqlib PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
rabitq_configure_target(_rabitqlib)
# Release preparation keeps this in sync with the Python package version.
target_compile_definitions(_rabitqlib PRIVATE RABITQ_VERSION="${PROJECT_VERSION}")
# rabitqlib.quant results must not depend on the thread count or call site. GCC
# contracts a * b + c into FMA per compiled loop (the default -ffp-contract=fast on
# aarch64 or with -mfma), so the serial and OpenMP loops could round the inlined
# estimator differently. MSVC does not contract by default.
set_source_files_properties(quant_bindings.cpp PROPERTIES COMPILE_OPTIONS
    "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>"
)

# 4. Imported targets provide the matching Python, NumPy, and OpenMP settings.
target_link_libraries(_rabitqlib PRIVATE
    rabitqlib::index
    Python::NumPy
)

# Keep the OpenMP runtime discoverable in source installs and during wheel
# repair. Delocate copies it into the wheel and rewrites the loader path.
if(APPLE)
    set_property(TARGET _rabitqlib PROPERTY INSTALL_RPATH_USE_LINK_PATH TRUE)
    # CMake omits link directories inside the source/build tree from the
    # automatic install RPATH, including project-local Python environments.
    foreach(runtime IN LISTS OpenMP_CXX_LIBRARIES)
        get_filename_component(runtime_dir "${runtime}" DIRECTORY)
        set_property(TARGET _rabitqlib APPEND PROPERTY INSTALL_RPATH "${runtime_dir}")
    endforeach()
    install(FILES licenses/LLVM-OpenMP.txt DESTINATION rabitqlib/licenses)
endif()

# Linux release wheels bundle GNU OpenMP during auditwheel repair.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    install(FILES
        licenses/GNU-OpenMP.txt
        licenses/GPL-3.0.txt
        licenses/GCC-Runtime-Library-Exception.txt
        DESTINATION rabitqlib/licenses
    )
endif()
# The extension contains the vendored hnswlib and Eigen, and code based on Faiss. Wheels
# exclude the C++ headers and license directory, so the notices ship with the package.
set(third_party_dir "${PROJECT_SOURCE_DIR}/include/rabitqlib/third")
install(FILES "${third_party_dir}/hnswlib/LICENSE"
    DESTINATION rabitqlib/licenses RENAME hnswlib.txt)
install(FILES "${third_party_dir}/faiss/LICENSE"
    DESTINATION rabitqlib/licenses RENAME faiss.txt)
# Eigen's license files that apply to the headers the extension includes; none of these is
# under the Minpack license. AlignedBox.h and InverseSize4.h carry further notices for
# functions the library does not use.
foreach(license IN ITEMS MPL2 BSD APACHE)
    install(FILES "${third_party_dir}/Eigen/COPYING.${license}"
        DESTINATION rabitqlib/licenses RENAME "Eigen-COPYING.${license}.txt")
endforeach()
# MPL-2.0 section 3.2 requires telling recipients where to get the source.
install(FILES "${third_party_dir}/Eigen/README.rabitqlib.md"
    DESTINATION rabitqlib/licenses RENAME Eigen-source.md)
# The extension compiles pybind11's headers. This is an unmodified copy of its LICENSE, which
# is the same from 2.12 (the oldest version the build accepts) to 3.1.
install(FILES licenses/pybind11.txt DESTINATION rabitqlib/licenses)

# 5. Map files to a 'rabitqlib' directory
# inside the target wheel, completely bypassing your local layout.
install(TARGETS _rabitqlib DESTINATION rabitqlib)
install(FILES __init__.py __init__.pyi py.typed quant.py quant.pyi DESTINATION rabitqlib)

if(RABITQ_BUILD_BENCHMARKS)
    # Benchmark the production conversion helper without importing or replacing
    # the installed package. This module is never installed in the wheel.
    pybind11_add_module(rabitq_ids_benchmark NO_EXTRAS ../benchmarks/hotpaths/ids.cpp)
    target_include_directories(rabitq_ids_benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(rabitq_ids_benchmark PRIVATE rabitqlib::index)
    rabitq_configure_target(rabitq_ids_benchmark)
    set_target_properties(rabitq_ids_benchmark PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
    add_test(NAME PythonIdsHotpath COMMAND "${Python_EXECUTABLE}"
        "${PROJECT_SOURCE_DIR}/benchmarks/hotpaths/ids.py"
        --module-dir "$<TARGET_FILE_DIR:rabitq_ids_benchmark>" --rows 32 --iterations 2 --repetitions 1)
endif()
