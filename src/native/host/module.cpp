#include <nanobind/nanobind.h>

#include "bindings/driver.hpp"
#include "bindings/fft.hpp"
#include "bindings/gravity.hpp"
#include "bindings/jeans.hpp"

namespace nb = nanobind;

using namespace gbkfit;

NB_MODULE(EXTENSION_NAME, m)
{
    // The classes of each precision: float32 (suffix f32) and float64
    // (suffix f64)
    bindings::bind_driver<float, nb::device::cpu>(m, "f32");
    bindings::bind_driver<double, nb::device::cpu>(m, "f64");

    // The convolutions by Fourier transforms, and those of float32 cubes by
    // float64 transforms
    bindings::FFT<float, float>::bind(m, "f32");
    bindings::FFT<double, double>::bind(m, "f64");
    bindings::FFT<float, double>::bind(m, "f32f64");

    // The Jeans equations (float64, whatever the driver)
    bindings::Jeans::bind(m);

    // The gravity of flattened masses (float64, whatever the driver)
    bindings::Gravity::bind(m);
}
