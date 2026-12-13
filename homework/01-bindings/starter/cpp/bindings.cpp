#include "kernel.h"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <string>

namespace py = pybind11;

namespace {

void validate(const py::array& arr, const char* name) {
    if (!arr.dtype().equal(py::dtype::of<double>())) {
        throw py::type_error(std::string(name) + " must be native-endian float64");
    }
    if (arr.ndim() != 3) {
        throw py::value_error(std::string(name) + " must have exactly 3 axes");
    }
    if (!(arr.flags() & py::array::c_style)) {
        throw py::value_error(std::string(name) + " must be C-contiguous");
    }
    if (!arr.attr("flags").attr("aligned").cast<bool>()) {
        throw py::value_error(std::string(name) + " must be aligned");
    }
}

}  // namespace

py::array mac(const py::array& a, const py::array& b, const py::array& c) {
    validate(a, "a");
    validate(b, "b");
    validate(c, "c");

    for (py::ssize_t axis = 0; axis < 3; ++axis) {
        if (a.shape(axis) != b.shape(axis) || a.shape(axis) != c.shape(axis)) {
            throw py::value_error("a, b, c must have identical shapes");
        }
    }

    py::array_t<double> out({a.shape(0), a.shape(1), a.shape(2)});

    const auto size = static_cast<std::size_t>(a.size());
    if (size == 0) {
        // Inputs are already validated; return an empty result of the same shape
        // without touching any pointers.
        return out;
    }

    mac_kernel(
        static_cast<const double*>(a.data()),
        static_cast<const double*>(b.data()),
        static_cast<const double*>(c.data()),
        out.mutable_data(),
        size);

    return out;
}

PYBIND11_MODULE(_core, module) {
    module.doc() = "Elementwise A*B+C on three 3D float64 arrays";
    module.def("mac", &mac,
               py::arg("a").noconvert(),
               py::arg("b").noconvert(),
               py::arg("c").noconvert());
}
