#include <nanobind/nanobind.h>

#include "bindings/driver.hpp"

namespace nb = nanobind;

using namespace gbkfit;

NB_MODULE(EXTENSION_NAME, m)
{
    // The classes of each precision: float32 (suffix f32) and float64
    // (suffix f64)
    bindings::bind_driver<float, nb::device::cuda>(m, "f32");
    bindings::bind_driver<double, nb::device::cuda>(m, "f64");
}
