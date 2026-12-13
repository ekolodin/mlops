#include "kernel.h"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

py::array mac(const py::array& a, const py::array& b, const py::array& c) {
    const auto dtype = py::dtype::of<double>();
    constexpr int aligned_flag = py::detail::npy_api::NPY_ARRAY_ALIGNED_;
    
    const py::array* inputs[] = {&a, &b, &c};
    for (const auto* input : inputs) {
        if (!input->dtype().equal(dtype)) {
            throw py::type_error("Inputs must have native-endian float64 dtype");
        }
        if (input->ndim() != 3) {
            throw py::value_error("Inputs must have exactly three dimensions");
        }
        const int flags = input->flags();
        if (!(flags & py::array::c_style) || !(flags & aligned_flag)) {
            throw py::value_error("Inputs must be C-contiguous and aligned");
        }
    }

    for (py::ssize_t axis = 0; axis < 3; ++axis) {
        if (a.shape(axis) != b.shape(axis) || a.shape(axis) != c.shape(axis)) {
            throw py::value_error("Inputs must have identical shapes");
        }
    }

    py::array_t<double> out({a.shape(0), a.shape(1), a.shape(2)});
    const auto size = static_cast<std::size_t>(out.size());
    if (size != 0) {
        mac_kernel(static_cast<const double*>(a.data()),
                   static_cast<const double*>(b.data()),
                   static_cast<const double*>(c.data()), out.mutable_data(), size);
    }
    return out;
}

PYBIND11_MODULE(_core, module) {
    module.doc() = "Elementwise operation on three 3D float64 arrays";
    module.def("mac", &mac, py::arg("a").noconvert(), py::arg("b").noconvert(),
               py::arg("c").noconvert());
}
