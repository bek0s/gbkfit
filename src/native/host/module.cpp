
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>

#include "bindings/dmodel.hpp"
#include "bindings/fft.hpp"
#include "bindings/gmodel.hpp"
#include "bindings/jeans.hpp"
#include "bindings/lensing.hpp"
#include "bindings/objective.hpp"
#include "bindings/orbits.hpp"
#include "host/kernels.hpp"

using namespace gbkfit;

namespace nb = nanobind;

template<typename T, typename Device> void
bind_precision(nb::module_& m, const std::string& suffix)
{
    using Kernels = host::Wrapper<T>;
    bindings::DModel<T, Device, Kernels>::bind(m, suffix);
    bindings::GModel<T, Device, Kernels>::bind(m, suffix);
    bindings::Lensing<T, Device, Kernels>::bind(m, suffix);
    bindings::Objective<T, Device, Kernels>::bind(m, suffix);
    bindings::Orbits<T, Device, Kernels>::bind(m, suffix);
    bindings::FFT<T, T>::bind(m, suffix);
}

NB_MODULE(EXTENSION_NAME, m)
{
    using Device = nb::device::cpu;

    // The classes of each precision: float32 (suffix f32) and float64
    // (suffix f64)
    bind_precision<float, Device>(m, "f32");
    bind_precision<double, Device>(m, "f64");

    // The convolutions of float32 cubes by float64 transforms
    bindings::FFT<float, double>::bind(m, "f32f64");

    // The Jeans equations (float64, whatever the driver)
    bindings::Jeans::bind(m);
}
