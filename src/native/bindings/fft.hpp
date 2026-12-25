#pragma once

#include <array>
#include <string>

#include "bindings/arrays.hpp"
#include "bindings/gil.hpp"
#include "host/fft.hpp"

namespace gbkfit::bindings {

// The FFT convolutions of the host module (see host::FFTConvolution), of
// cubes of type T by transforms of type U
template<typename T, typename U>
struct FFT
{
    using Convolution = host::FFTConvolution<T, U>;
    using Cube = Array<nb::device::cpu, T, nb::ndim<3>>;
    using Kernel = Array<nb::device::cpu, const U, nb::ndim<3>>;
    using Shape = pocketfft::shape_t;

    static void
    init(Convolution* self, Kernel kernel, std::array<int, 3> shape,
         const Shape& axes)
    {
        const Shape cube_shape(shape.begin(), shape.end());
        const Shape kernel_shape{
                kernel.shape(0), kernel.shape(1), kernel.shape(2)};
        const bool whole = axes == Shape{0, 1, 2};
        require(whole || axes == Shape{1, 2},
                "axes must be (0, 1, 2) or (1, 2)");
        require(kernel_shape == cube_shape || (!whole
                        && kernel_shape[0] == 1
                        && kernel_shape[1] == cube_shape[1]
                        && kernel_shape[2] == cube_shape[2]),
                "the kernel must have the shape of the cubes, or one image "
                "for all their channels (axes (1, 2))");
        new (self) Convolution(kernel.data(), kernel_shape, cube_shape, axes);
    }

    static void
    convolve(Convolution& self, Cube cube)
    {
        require(Shape{cube.shape(0), cube.shape(1), cube.shape(2)}
                        == self.shape(),
                "the cube must have the shape of the convolution");
        self.convolve(cube.data());
    }

    static void
    bind(nb::module_& m, const std::string& suffix)
    {
        nb::class_<Convolution>(m, ("FFTConvolution" + suffix).c_str())
                .def("__init__", &init,
                        nb::arg("kernel").noconvert(),
                        nb::arg("shape"),
                        nb::arg("axes"))
                .def("__call__", &convolve,
                        ReleaseGil(),
                        nb::arg("cube").noconvert());
    }
};

} // namespace gbkfit::bindings
