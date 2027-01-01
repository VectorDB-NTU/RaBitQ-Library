#include <pybind11/detail/common.h>
#include <pybind11/pybind11.h>

#include <exception>
#include <filesystem>
#include <stdexcept>
#include <typeinfo>

#include "bindings_common.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/index/format_error.hpp"
#include "rabitqlib/utils/tools.hpp"

namespace py = pybind11;

namespace {
// rabitqlib.FormatError; the module keeps it alive for the interpreter's lifetime.
PyObject* format_error_type = nullptr;

constexpr const char* kFormatErrorDoc =
    "A damaged or mismatched index file or serialized byte string, or one this release "
    "cannot read. A subclass of both ValueError and RuntimeError.";
}  // namespace

// Forward declarations of registration functions implemented in other cpp files
void register_hnsw(py::module_& m);
void register_ivf(py::module_& m);
void register_symqg(py::module_& m);
void register_kmeans(py::module_& m);
void register_quant(py::module_& m);

PYBIND11_MODULE(_rabitqlib, m) {
    m.doc() = "RabitQ Python bindings combined module";

    m.attr("__version__") = RABITQ_VERSION;

    // One exception for every rejected file or byte string, registered before the
    // modules that raise it.
    {
        const py::object builtins = py::module_::import("builtins");
        const py::tuple bases =
            py::make_tuple(builtins.attr("ValueError"), builtins.attr("RuntimeError"));
        PyObject* type = PyErr_NewExceptionWithDoc(
            "rabitqlib.FormatError", kFormatErrorDoc, bases.ptr(), nullptr
        );
        if (type == nullptr) {
            throw py::error_already_set();
        }
        m.attr("FormatError") = py::reinterpret_steal<py::object>(type);
        format_error_type = type;
    }
    // pybind11 translators take std::exception_ptr by value.
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    py::register_exception_translator([](std::exception_ptr exception) {
        try {
            if (exception) {
                std::rethrow_exception(exception);
            }
        } catch (const rabitqlib::FormatError& error) {
            PyErr_SetString(format_error_type, error.what());
        }
    });
#if !defined(_WIN32)
    // Messages that name a file hold its path_string bytes, which PyErr_SetString would
    // reject with UnicodeDecodeError unless they are UTF-8, as they are on Windows.
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    py::register_local_exception_translator([](std::exception_ptr exception) {
        try {
            if (exception) {
                std::rethrow_exception(exception);
            }
        } catch (const std::runtime_error& error) {
            const auto& type = typeid(error);
            if ((type != typeid(std::runtime_error) &&
                 type != typeid(std::filesystem::filesystem_error)) ||
                PyErr_Occurred() != nullptr) {
                // Other types have their own translations, and the default translator
                // chains a pending Python error.
                throw;
            }
            const auto message =
                py::reinterpret_steal<py::object>(PyUnicode_DecodeFSDefault(error.what()));
            if (message) {
                PyErr_SetObject(PyExc_RuntimeError, message.ptr());
            }
        }
    });
#endif
    m.def("_available_cpu_count", &rabitqlib::total_threads);
    m.def("_default_thread_count", &rabitqlib::default_threads);

    // Register shared enums once
    py::enum_<rabitqlib::MetricType>(m, "MetricType")
        .def(
            "__reduce_ex__",
            &rabitqlib::python_bindings::reduce_ex_with_protocol_2,
            py::arg("protocol"),
            rabitqlib::python_bindings::kReduceExDoc
        )
        .value("L2", rabitqlib::METRIC_L2)
        .value("IP", rabitqlib::METRIC_IP)
        .export_values();

    py::enum_<rabitqlib::RotatorType>(m, "RotatorType")
        .def(
            "__reduce_ex__",
            &rabitqlib::python_bindings::reduce_ex_with_protocol_2,
            py::arg("protocol"),
            rabitqlib::python_bindings::kReduceExDoc
        )
        .value("FhtKacRotator", rabitqlib::RotatorType::FhtKacRotator)
        .value("MatrixRotator", rabitqlib::RotatorType::MatrixRotator)
        .value("FhtBlockRotator", rabitqlib::RotatorType::FhtBlockRotator)
        .export_values();

    // Register each index's bindings into the same module
    register_hnsw(m);
    register_ivf(m);
    register_symqg(m);
    register_kmeans(m);
    register_quant(m);
}
