#pragma once

#include <array>
#include <string>
#include <vector>

#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>

#include "bindings/arrays.hpp"
#include "bindings/gil.hpp"
#include "core/constants.hpp"
#include "kernels.hpp"

namespace gbkfit::bindings {

// The arrays of an emitter of the march of radiative transfer (see
// gbkfit::TransferEmitter): its fields, those of a volume (of shape
// (nslots, nz, ny, nx), with j, v and s in the first three slots, and
// with line opacity, a slot for each line after them) or of a layer (of
// shape (4, ny, nx)); its lines (of shape (nlines, 3)); and with opacity,
// a row of the ratios of the cubes of opacity for each line (of shape
// (nlines, nopacity)). They are created once, and their values are
// updated in place before each march.
template<typename T, typename Device>
struct TransferEmitterArrays
{
    using Fields = Array<Device, const T>;
    using Rows = Array<Device, const T, nb::ndim<2>>;

    bool layer;
    bool line_opacity;
    Fields fields;
    Rows lines;
    Rows opacity_ratios;

    static void
    bind(nb::module_& m, const std::string& suffix)
    {
        nb::class_<TransferEmitterArrays>(
                m, ("TransferEmitter" + suffix).c_str())
                .def(nb::init<bool, bool, Fields, Rows, Rows>(),
                        nb::arg("layer"), nb::arg("line_opacity"),
                        nb::arg("fields").noconvert(),
                        nb::arg("lines").noconvert(),
                        nb::arg("opacity_ratios").noconvert().none()
                                = nb::none());
    }
};

// The march of radiative transfer, and the opacity of the dust that dims
// the light of the components without it, on the device of the arrays
template<typename T, typename Device>
struct Transfer
{
    using Data = Array<Device, T>;
    using ConstData = Array<Device, const T>;
    using Ratios = Array<Device, const T, nb::ndim<2>>;
    using Emitter = TransferEmitterArrays<T, Device>;

    // Turn the optical depth of each voxel of an opacity cube (in (x, y, z)
    // order, of size spat_size) into the optical depth from the viewer to
    // the far side of the voxel, in place, as the disk kernels read it (see
    // gbkfit::gmodel_opacity_accumulate)
    static void
    opacity_accumulate(std::array<int, 3> spat_size, Data opacity)
    {
        const kernels::DeviceScope scope(opacity.device_id());
        require(opacity.size()
                == size_t(spat_size[0]) * spat_size[1] * spat_size[2],
                "opacity has the wrong number of elements");
        kernels::opacity_accumulate(
                spat_size[0], spat_size[1], spat_size[2], opacity.data());
    }

    // March along each line of sight of the grid through the planes of a
    // slab, adding the light of the emitters that reaches the viewer to
    // out, the image or the spectral cube (see gbkfit::TransferArgs and
    // gbkfit::gmodel_transfer_march), at the given number of sub-channels
    // of each of its channels (spec_size, spec_step and spec_zero are those
    // of out)
    static void
    march(
            const std::vector<Emitter>& emitters,
            std::array<int, 3> spat_size, int slab_zero, int depth_size,
            bool image, int spec_size, T spec_step, T spec_zero,
            int subchannels,
            ConstData opacity, Data opacity_front, Data tau, Data out)
    {
        const kernels::DeviceScope scope(out.device_id());
        TransferArgs<T> a;
        for (int i = 0; i < 3; ++i)
            a.spat_size[i] = spat_size[i];
        a.slab_zero = slab_zero;
        a.depth_size = depth_size;
        require(slab_zero >= 0 && slab_zero + spat_size[2] <= depth_size,
                "the slab must be within the depth axis");
        require(!image || spec_size == 1, "an image has one channel");
        require(subchannels >= 1
                && subchannels <= TRANSFER_SUBCHANNEL_NUM_MAX
                && (!image || subchannels == 1),
                "subchannels must be from 1 to "
                + std::to_string(TRANSFER_SUBCHANNEL_NUM_MAX)
                + ", and 1 in an image");
        // (the centre of the first sub-channel is half a sub-channel above
        // the lower edge of the first channel)
        a.image = image;
        a.subchannels = subchannels;
        a.spec_size = spec_size * subchannels;
        a.spec_step = spec_step / subchannels;
        a.spec_zero = spec_zero
                + (T{1} / (2 * subchannels) - T{0.5}) * spec_step;
        const size_t nimage = size_t(spat_size[0]) * spat_size[1];
        const size_t nslab = nimage * spat_size[2];
        require(out.size() == nimage * spec_size,
                "out has the wrong number of elements");
        a.out = out.data();

        // The dust: images in front of the slab, and cubes of the slab if
        // it has dust of its own
        require(!opacity.is_valid() || opacity_front.is_valid(),
                "opacity needs opacity_front");
        if (opacity_front.is_valid()) {
            const size_t nopacity = opacity_front.size() / nimage;
            require(nopacity >= 1 && nopacity <= size_t(OPACITY_NUM_MAX)
                    && opacity_front.size() == nopacity * nimage,
                    "opacity_front needs from 1 to "
                    + std::to_string(OPACITY_NUM_MAX) + " images");
            require(!opacity.is_valid()
                    || opacity.size() == nopacity * nslab,
                    "opacity needs a cube of the slab for each image of "
                    "opacity_front");
            a.nopacity = int(nopacity);
            a.opacity = data(opacity);
            a.opacity_front = opacity_front.data();
        }

        // The optical depth of the lines in front of the slab, with line
        // opacity
        require(!tau.is_valid() || tau.size() == nimage * a.spec_size,
                "tau needs a value for each sub-channel of each spaxel");
        a.tau = data(tau);

        require(emitters.size() <= size_t(TRANSFER_EMITTER_NUM_MAX),
                "the march takes at most "
                + std::to_string(TRANSFER_EMITTER_NUM_MAX) + " emitters");
        a.nemitters = int(emitters.size());
        for (size_t e = 0; e < emitters.size(); ++e)
        {
            const Emitter& em = emitters[e];
            const auto& f = em.fields;
            require(em.layer
                    ? f.ndim() == 3 && f.shape(0) == 4
                      && f.shape(1) == size_t(spat_size[1])
                      && f.shape(2) == size_t(spat_size[0])
                    : f.ndim() == 4 && f.shape(0) >= 3
                      && f.shape(1) == size_t(spat_size[2])
                      && f.shape(2) == size_t(spat_size[1])
                      && f.shape(3) == size_t(spat_size[0]),
                    "the fields of a layer have the shape (4, ny, nx), and "
                    "those of a volume (nslots >= 3, nz, ny, nx) on the "
                    "planes of the slab");
            const size_t nlines = em.lines.shape(0);
            require(em.lines.shape(1) == 3 && nlines >= 1
                    && (!image || nlines == 1),
                    "an emitter needs lines of shape (nlines, 3), and one "
                    "row in an image");
            require(!em.line_opacity
                    || (!em.layer && tau.is_valid()
                        && f.shape(0) >= 3 + nlines),
                    "an emitter with line opacity needs to be a volume with "
                    "a field of each line, and the march tau");
            require(em.opacity_ratios.is_valid() == opacity_front.is_valid()
                    && (!opacity_front.is_valid()
                        || (em.opacity_ratios.shape(0) == nlines
                            && em.opacity_ratios.shape(1)
                               == size_t(a.nopacity))),
                    "with dust (opacity_front), an emitter needs a row of "
                    "opacity_ratios for each line, and a column for each "
                    "image of opacity_front");
            a.emitters[e] = {
                    em.layer, em.line_opacity, f.data(), int(nlines),
                    em.lines.data(), data(em.opacity_ratios)};
        }
        kernels::transfer_march(a);
    }

    // Write the transmission of the whole line of sight of each spaxel of
    // a march, after its last slab, for light from behind it, into out
    // (nrows, ny, nx), a row for each channel of the march (or with line
    // opacity, each sub-channel; see gbkfit::gmodel_transfer_transmission):
    // of the dust in front of the far end, opacity_front (ncubes, ny, nx),
    // with the ratios of the cubes at the wavelength of each row, ratios
    // (nrows, ncubes) (both None without dust), and of the lines at each
    // row, tau (nrows, ny, nx; None without line opacity)
    static void
    transmission(
            ConstData opacity_front, Ratios ratios, ConstData tau, Data out)
    {
        const kernels::DeviceScope scope(out.device_id());
        require(out.ndim() == 3, "out must have shape (nrows, ny, nx)");
        const int nrows = int(out.shape(0));
        const int ny = int(out.shape(1));
        const int nx = int(out.shape(2));
        require(opacity_front.is_valid() == ratios.is_valid(),
                "opacity_front and ratios are given together");
        int nopacity = 0;
        if (opacity_front.is_valid()) {
            require(opacity_front.ndim() == 3
                    && int(opacity_front.shape(1)) == ny
                    && int(opacity_front.shape(2)) == nx
                    && opacity_front.shape(0) >= 1
                    && opacity_front.shape(0) <= size_t(OPACITY_NUM_MAX),
                    "opacity_front must have shape (ncubes, ny, nx) of "
                    "out, of 1 to " + std::to_string(OPACITY_NUM_MAX)
                    + " cubes");
            nopacity = int(opacity_front.shape(0));
            require(int(ratios.shape(0)) == nrows
                    && int(ratios.shape(1)) == nopacity,
                    "ratios must have shape (nrows, ncubes)");
        }
        require_same_shape(tau, out, "tau", "out");
        TransmissionArgs<T> a;
        a.nx = nx;
        a.ny = ny;
        a.nrows = nrows;
        a.nopacity = nopacity;
        a.opacity_front = data(opacity_front);
        a.ratios = data(ratios);
        a.tau = data(tau);
        a.out = out.data();
        kernels::transfer_transmission(a);
    }

    static void
    bind(nb::module_& m, const std::string& suffix)
    {
        nb::class_<Transfer>(m, ("Transfer" + suffix).c_str())
                .def(nb::init<>())
                .def_static("opacity_accumulate", &opacity_accumulate,
                        ReleaseGil(),
                        nb::arg("spat_size"),
                        nb::arg("opacity").noconvert())
                .def_static("march", &march,
                        ReleaseGil(),
                        nb::arg("emitters"), nb::arg("spat_size"),
                        nb::arg("slab_zero"), nb::arg("depth_size"),
                        nb::arg("image"), nb::arg("spec_size"),
                        nb::arg("spec_step"), nb::arg("spec_zero"),
                        nb::arg("subchannels"),
                        nb::arg("opacity").noconvert().none() = nb::none(),
                        nb::arg("opacity_front").noconvert().none()
                                = nb::none(),
                        nb::arg("tau").noconvert().none() = nb::none(),
                        nb::arg("out").noconvert())
                .def_static("transmission", &transmission,
                        ReleaseGil(),
                        nb::arg("opacity_front").noconvert().none(),
                        nb::arg("ratios").noconvert().none(),
                        nb::arg("tau").noconvert().none(),
                        nb::arg("out").noconvert());
    }
};

} // namespace gbkfit::bindings
