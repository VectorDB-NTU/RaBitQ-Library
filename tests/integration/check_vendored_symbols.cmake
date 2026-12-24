# The library compiles vendored code under namespaces of its own, so that a program
# defining the same inline functions (upstream hnswlib, or Eigen compiled with other
# ISA flags) cannot replace the library's copies at link time. Mangled names spell a
# namespace as its length and name.
#   CHECK=hnswlib: ARCHIVE has symbols under rabitqlib_hnswlib (src/index/ivf/hnswlib.hpp)
#     and none under hnswlib.
#   CHECK=eigen: no archive member in MEMBERS (comma-separated object names of sources
#     that include Eigen under a private namespace) has a symbol under Eigen, defined or
#     referenced. Every member must be present, and together they must have a symbol under
#     a rabitqlib_eigen_ namespace (one member alone may inline all of its Eigen code).
execute_process(COMMAND "${NM}" "${ARCHIVE}" RESULT_VARIABLE result
    OUTPUT_VARIABLE symbols ERROR_VARIABLE error)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "Cannot inspect ${ARCHIVE}: ${error}")
endif()

if(CHECK STREQUAL "hnswlib")
    if(NOT symbols MATCHES "17rabitqlib_hnswlib")
        message(FATAL_ERROR "No symbol of the renamed hnswlib in ${ARCHIVE}")
    endif()
    string(REGEX MATCHALL "[^\n]*7hnswlib[^\n]*" leaked "${symbols}")
    if(leaked)
        list(LENGTH leaked count)
        list(GET leaked 0 first)
        message(FATAL_ERROR
            "${count} nm entries under namespace hnswlib in ${ARCHIVE}, e.g. ${first}")
    endif()
elseif(CHECK STREQUAL "eigen")
    string(REPLACE "," ";" members "${MEMBERS}")
    set(seen "")
    set(renamed 0)
    set(leaked "")
    set(member "")
    string(REPLACE "\n" ";" lines "${symbols}")
    foreach(line IN LISTS lines)
        # A member header: "name.o:" (GNU and LLVM nm on ELF) or "archive(name.o):".
        if(line MATCHES "^(.*[/(])?([^/():]+\\.o)\\)?:$")
            set(member "${CMAKE_MATCH_2}")
            list(APPEND seen "${member}")
            continue()
        endif()
        list(FIND members "${member}" index)
        if(index EQUAL -1)
            continue()
        endif()
        if(line MATCHES "rabitqlib_eigen_")
            math(EXPR renamed "${renamed} + 1")
        endif()
        if(line MATCHES "5Eigen")
            list(APPEND leaked "${member}: ${line}")
        endif()
    endforeach()
    foreach(name IN LISTS members)
        list(FIND seen "${name}" index)
        if(index EQUAL -1)
            message(FATAL_ERROR "No member ${name} in ${ARCHIVE}")
        endif()
    endforeach()
    if(renamed EQUAL 0)
        message(FATAL_ERROR "No symbol of a renamed Eigen in ${MEMBERS} of ${ARCHIVE}")
    endif()
    if(leaked)
        list(LENGTH leaked count)
        list(GET leaked 0 first)
        message(FATAL_ERROR "${count} nm entries under namespace Eigen, e.g. ${first}")
    endif()
else()
    message(FATAL_ERROR "CHECK must be hnswlib or eigen")
endif()
