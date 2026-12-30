#pragma once

#include <array>
#include <string>

#include <nanobind/stl/array.h>

#include "bindings/arrays.hpp"
#include "bindings/gil.hpp"
#include "kernels.hpp"

namespace gbkfit::bindings {

// The operations of the cubes of an observation, on the device of the
// array that each writes
template<typename T, typename Device>
struct Cubes
{
    using Cube = Array<Device, T, nb::ndim<3>>;
    using ConstCube = Array<Device, const T, nb::ndim<3>>;
    using Image = Array<Device, T, nb::ndim<2>>;
    using ConstImage = Array<Device, const T, nb::ndim<2>>;
    using Indices = Array<Device, const int, nb::ndim<1>>;
    using Weights = Array<Device, const T, nb::ndim<1>>;

    // Average blocks of scale pixels of src, starting at offset, into dst
    static void
    downscale(
            std::array<int, 3> scale, std::array<int, 3> offset,
            ConstCube src, Cube dst)
    {
        const kernels::DeviceScope scope(dst.device_id());
        const auto src_size = size_xyz(src);
        const auto dst_size = size_xyz(dst);
        DownscaleArgs<T> a;
        for (int i = 0; i < 3; ++i) {
            require(offset[i] + dst_size[i] * scale[i] <= src_size[i],
                    "the downscaled cube does not fit in the source cube");
            a.scale[i] = scale[i];
            a.offset[i] = offset[i];
            a.src_size[i] = src_size[i];
            a.dst_size[i] = dst_size[i];
        }
        a.src = src.data();
        a.dst = dst.data();
        kernels::cube_downscale(a);
    }

    // Convolve the spectra of cube along z, in place, with a kernel for
    // each channel: kernels has shape (nz, nk), nk odd (see
    // gbkfit::ConvolveArgs). scratch, of the shape of cube, is working
    // memory.
    static void
    convolve_z(ConstImage kernels, Cube cube, Cube scratch)
    {
        const kernels::DeviceScope scope(cube.device_id());
        require_same_shape(scratch, cube, "scratch", "cube");
        const auto size = size_xyz(cube);
        require(int(kernels.shape(0)) == size[2],
                "kernels must have a row for each channel of cube");
        require(kernels.shape(1) % 2 == 1,
                "the kernels must have an odd size");
        ConvolveArgs<T> a;
        for (int i = 0; i < 3; ++i)
            a.size[i] = size[i];
        a.nk = int(kernels.shape(1));
        a.kernels = kernels.data();
        a.src = cube.data();
        a.dst = scratch.data();
        kernels::cube_convolve_z(a, cube.data());
    }

    // The weighted sums of the pixels of regions in each channel of cube
    // (nz, ny, nx), into out (nz, nregions). The regions are a CSR matrix
    // (indptr, indices, weights) of nregions rows and nx * ny columns:
    // region r has the pixels indices[k] of a channel (flat indices),
    // with the weights weights[k], for k from indptr[r] to indptr[r + 1]
    // - 1. The indices must be smaller than nx * ny.
    static void
    regions_sum(
            Indices indptr, Indices indices, Weights weights,
            ConstCube cube, Image out)
    {
        const kernels::DeviceScope scope(out.device_id());
        const auto size = size_xyz(cube);
        const int nregions = int(out.shape(1));
        require(int(out.shape(0)) == size[2],
                "out must have shape (nz, nregions)");
        require(int(indptr.shape(0)) == nregions + 1,
                "indptr must have nregions + 1 values");
        require(indices.shape(0) == weights.shape(0),
                "indices and weights must have the same length");
        RegionsArgs<T> a;
        a.nregions = nregions;
        a.npix = size[0] * size[1];
        a.size_z = size[2];
        a.indptr = indptr.data();
        a.indices = indices.data();
        a.weights = weights.data();
        a.cube = cube.data();
        a.out = out.data();
        kernels::cube_regions_sum(a);
    }

    // Give pixels of dst, those from corner, the means of the points of src
    // over them, added to before (see gbkfit::MeansArgs)
    static void
    means(
            std::array<int, 2> corner, ConstImage x_weights,
            ConstImage y_weights, ConstImage share, ConstCube src,
            ConstCube before, Cube dst)
    {
        const kernels::DeviceScope scope(dst.device_id());
        const auto size = size_xyz(before);
        const auto src_size = size_xyz(src);
        const auto dst_size = size_xyz(dst);
        require(src_size[2] == size[2] && dst_size[2] == size[2],
                "src, before and dst must have the same channels");
        require(int(share.shape(0)) == size[1]
                && int(share.shape(1)) == size[0],
                "share must have a value for each pixel of before");
        const ConstImage* weights[2] = {&x_weights, &y_weights};
        MeansArgs<T> a;
        a.size[2] = size[2];
        for (int i = 0; i < 2; ++i) {
            require(int(weights[i]->shape(0)) == size[i]
                    && int(weights[i]->shape(1)) == src_size[i],
                    "the weights must have shape (pixels, points of src)");
            require(corner[i] >= 0 && corner[i] + size[i] <= dst_size[i],
                    "the pixels do not fit in dst");
            a.size[i] = size[i];
            a.corner[i] = corner[i];
            a.src_size[i] = src_size[i];
            a.dst_size[i] = dst_size[i];
        }
        a.x_weights = x_weights.data();
        a.y_weights = y_weights.data();
        a.share = share.data();
        a.src = src.data();
        a.before = before.data();
        a.dst = dst.data();
        kernels::cube_means(a);
    }

    static void
    bind(nb::module_& m, const std::string& suffix)
    {
        nb::class_<Cubes>(m, ("Cubes" + suffix).c_str())
                .def(nb::init<>())
                .def_static("downscale", &downscale,
                        ReleaseGil(),
                        nb::arg("scale"), nb::arg("offset"),
                        nb::arg("src").noconvert(),
                        nb::arg("dst").noconvert())
                .def_static("convolve_z", &convolve_z,
                        ReleaseGil(),
                        nb::arg("kernels").noconvert(),
                        nb::arg("cube").noconvert(),
                        nb::arg("scratch").noconvert())
                .def_static("regions_sum", &regions_sum,
                        ReleaseGil(),
                        nb::arg("indptr").noconvert(),
                        nb::arg("indices").noconvert(),
                        nb::arg("weights").noconvert(),
                        nb::arg("cube").noconvert(),
                        nb::arg("out").noconvert())
                .def_static("means", &means,
                        ReleaseGil(),
                        nb::arg("corner"),
                        nb::arg("x_weights").noconvert(),
                        nb::arg("y_weights").noconvert(),
                        nb::arg("share").noconvert(),
                        nb::arg("src").noconvert(),
                        nb::arg("before").noconvert(),
                        nb::arg("dst").noconvert());
    }
};

} // namespace gbkfit::bindings
