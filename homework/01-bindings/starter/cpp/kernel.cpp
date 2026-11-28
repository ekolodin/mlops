#include "kernel.h"
#include <stdexcept>

void mac_kernel(const double* a, const double* b, const double* c,
                double* out, std::size_t size) {
    // TODO 1: compute the elementwise operation in C++, without calling NumPy.
    // throw std::logic_error("TODO 1: implement mac_kernel");

    for (std::size_t i = 0; i < size; ++i) {
        *out = *a * *b + *c;
        ++a;
        ++b;
        ++c;
        ++out;
    }

    return;
}
