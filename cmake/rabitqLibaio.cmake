# The build and the installed package both need to locate libaio.
if(NOT TARGET rabitqlib::libaio)
    find_path(RABITQ_LIBAIO_INCLUDE_DIR libaio.h)
    find_library(RABITQ_LIBAIO_LIBRARY NAMES aio)
    if(RABITQ_LIBAIO_INCLUDE_DIR AND RABITQ_LIBAIO_LIBRARY)
        add_library(rabitqlib::libaio UNKNOWN IMPORTED)
        set_target_properties(rabitqlib::libaio PROPERTIES
            IMPORTED_LOCATION "${RABITQ_LIBAIO_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${RABITQ_LIBAIO_INCLUDE_DIR}"
        )
    endif()
endif()
