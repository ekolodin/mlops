#include "kernel.h"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>

namespace py = pybind11;

py::array mac(const py::array& a, const py::array& b, const py::array& c) {
    // TODO 2: validate dtype, ndim, matching shapes, contiguous/aligned buffers.
    // Allocate an independent output, call mac_kernel, and return the array.
    // The Python contract and exception types are specified in ../README.md.
    // throw std::logic_error("TODO 2: implement array binding");
    if (a.ndim() != 3) {
        throw py::value_error("a must be 3D array");
    }
    if (b.ndim() != 3) {
        throw py::value_error("b must be 3D array");
    }
    if (c.ndim() != 3) {
        throw py::value_error("c must be 3D array");
    }

    if (!a.dtype().equal(py::dtype::of<double>())) {
        throw py::type_error("a's dtypemust be float64");
    }
    if (!b.dtype().equal(py::dtype::of<double>())) {
        throw py::type_error("b's dtypemust be float64");
    }
    if (!c.dtype().equal(py::dtype::of<double>())) {
        throw py::type_error("c's dtypemust be float64");
    }

    for (int axis = 0; axis < 3; ++axis) {
        if (a.shape(axis) != b.shape(axis) || a.shape(axis) != c.shape(axis)) {
            throw py::value_error("a, b, and c must have the same shape");
        }
    }

    if (!(a.flags() & py::array::c_style) != 0 || !a.attr("flags").attr("aligned").cast<bool>()) {
        throw py::value_error("a must be C-contiguous and aligned");
    }

    if (!(b.flags() & py::array::c_style) != 0 || !b.attr("flags").attr("aligned").cast<bool>()) {
        throw py::value_error("b must be C-contiguous and aligned");
    }

    if (!(c.flags() & py::array::c_style) != 0 || !c.attr("flags").attr("aligned").cast<bool>()) {
        throw py::value_error("c must be C-contiguous and aligned");
    }

    py::array_t<double> output({a.shape(0), a.shape(1), a.shape(2)});
    const auto size = static_cast<std::size_t>(output.size());
    mac_kernel(
        static_cast<const double*> (a.data()), 
        static_cast<const double*> (b.data()), 
        static_cast<const double*> (c.data()), 
        output.mutable_data(), 
        size
    );

    return output;
}


PYBIND11_MODULE(_core, module) {
    module.doc() = "Elementwise operation on three 3D float64 arrays";
    // TODO 2: expose mac(a, b, c). Do not allow implicit argument conversions.
    module.def(
        "mac", 
        &mac, 
        py::arg("a").noconvert(), 
        py::arg("b").noconvert(), 
        py::arg("c").noconvert()
    );
}
