# Builds the targets that must fail to compile once, in one build that keeps going, then
# prints the compiler output of one target so that its test can look for its message.
#   -DLOG=<file> -DBUILD_DIR=... -DCONFIG=... -DGENERATOR=... -DJOBS=...
#   -DLOG=<file> -DTARGET=<name>
if(BUILD_DIR)
    # MSBuild builds every dependency of the aggregate target despite failures.
    set(options --parallel ${JOBS})
    if(GENERATOR MATCHES "Ninja")
        list(APPEND options -- -k 0)
    elseif(GENERATOR MATCHES "Makefiles")
        # Make can interleave the output of parallel compilations.
        set(options --parallel 1 -- -k)
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" --build "${BUILD_DIR}" --config "${CONFIG}"
        --target rabitq_compile_failures ${options}
        OUTPUT_FILE "${LOG}" ERROR_FILE "${LOG}")
    return()
endif()

file(READ "${LOG}" log)
string(FIND "${log}" "CMakeFiles/${TARGET}.dir/" start)
if(NOT start EQUAL -1)
    # Ninja and Make print one block per object, headed by its "Building" line.
    string(SUBSTRING "${log}" ${start} -1 output)
    string(FIND "${output}" "Building CXX object " end)
    string(SUBSTRING "${output}" 0 ${end} output)
else()
    # MSBuild ends each diagnostic with the project it belongs to.
    string(REGEX MATCHALL "[^\n]*[\\/]${TARGET}\\.vcxproj[^\n]*" output "${log}")
endif()
if(NOT output)
    message(FATAL_ERROR "${TARGET} was not built; see ${LOG}")
endif()
message("${output}")
