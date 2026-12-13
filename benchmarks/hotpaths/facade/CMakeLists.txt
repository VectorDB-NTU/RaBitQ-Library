# Builds in the source tree or, with find_package, against an installed release (0.9 or later),
# so one driver source times every revision.
cmake_minimum_required(VERSION 3.20)
project(rabitqlib_facade_benchmark LANGUAGES CXX)
if(NOT TARGET rabitqlib::index)
    find_package(rabitqlib CONFIG REQUIRED COMPONENTS index)
    enable_testing()
endif()
add_executable(rabitq_facade_benchmark main.cpp)
target_link_libraries(rabitq_facade_benchmark PRIVATE rabitqlib::index)
set_target_properties(rabitq_facade_benchmark PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
if(COMMAND rabitq_configure_target)
    rabitq_configure_target(rabitq_facade_benchmark)
endif()
find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME FacadeBenchmarkSmoke COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/test_facade.py" "$<TARGET_FILE:rabitq_facade_benchmark>")
endif()
