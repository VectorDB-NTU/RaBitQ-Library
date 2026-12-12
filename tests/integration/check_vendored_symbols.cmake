# The library compiles the vendored hnswlib under a namespace of its own
# (src/index/hnswlib.hpp), so a program that also uses upstream hnswlib cannot replace
# the library's copies at link time. Mangled names spell a namespace as its length and
# name, so no symbol of the archive may contain 7hnswlib.
execute_process(COMMAND "${NM}" "${ARCHIVE}" RESULT_VARIABLE result
    OUTPUT_VARIABLE symbols ERROR_VARIABLE error)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "Cannot inspect ${ARCHIVE}: ${error}")
endif()
if(NOT symbols MATCHES "17rabitqlib_hnswlib")
    message(FATAL_ERROR "No symbol of the renamed hnswlib in ${ARCHIVE}")
endif()
string(REGEX MATCHALL "[^\n]*7hnswlib[^\n]*" leaked "${symbols}")
if(leaked)
    list(LENGTH leaked count)
    list(GET leaked 0 first)
    message(FATAL_ERROR "${count} nm entries under namespace hnswlib in ${ARCHIVE}, e.g. ${first}")
endif()
