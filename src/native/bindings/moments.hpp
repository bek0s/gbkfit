#pragma once

#include <string>

#include "bindings/arrays.hpp"
#include "bindings/gil.hpp"
#include "kernels.hpp"

namespace gbkfit::bindings {

// The moment maps of the spectra of a cube, on the device of the arrays:
// of the given orders, with the width of its channels (step) and the centre
// of the first (zero)
template<typename T, typename Device>
struct Moments
{
    using Cube = Array<Device, T, nb::ndim<3>>;
    using ConstCube = Array<Device, const T, nb::ndim<3>>;
    using Image = Array<Device, T, nb::ndim<2>>;
    using Orders = Array<Device, const int, nb::ndim<1>>;

    // The moment maps of cube_d (nz, ny, nx), into mmaps_d (norders, ny,
    // nx), with their mask in mmaps_m and, with the weights cube_w, their
    // weights in mmaps_w (both (ny, nx): one mask and one weight map for
    // all the orders)
    static void
    evaluate(
            T step, T zero, ConstCube cube_d, ConstCube cube_w,
            T cutoff, Orders orders,
            Cube mmaps_d, Image mmaps_m, Image mmaps_w)
    {
        const kernels::DeviceScope scope(mmaps_d.device_id());
        auto a = args(step, zero, cube_d, cutoff, orders, mmaps_d, mmaps_m);
        require_same_shape(cube_w, cube_d, "cube_w", "cube_d");
        require(!cube_w.is_valid() || mmaps_w.is_valid(),
                "mmaps_w is required with cube_w");
        require_same_shape(mmaps_w, mmaps_m, "mmaps_w", "mmaps_m");
        a.cube_w = data(cube_w);
        a.mmaps_w = data(mmaps_w);
        kernels::moments_evaluate(a);
    }

    // The moment maps (of orders 0, 1 and 2) of a Gaussian fitted to each
    // spectrum of cube_d, or with hermite, of a Gauss-Hermite series (also
    // of orders 3 and 4: h3 and h4)
    static void
    evaluate_gaussian(
            T step, T zero, ConstCube cube_d, T cutoff, Orders orders,
            Cube mmaps_d, Image mmaps_m, bool hermite)
    {
        const kernels::DeviceScope scope(mmaps_d.device_id());
        kernels::moments_evaluate_gaussian(
                args(step, zero, cube_d, cutoff, orders, mmaps_d, mmaps_m),
                hermite);
    }

    static void
    bind(nb::module_& m, const std::string& suffix)
    {
        nb::class_<Moments>(m, ("Moments" + suffix).c_str())
                .def(nb::init<>())
                .def_static("evaluate", &evaluate,
                        ReleaseGil(),
                        nb::arg("step"), nb::arg("zero"),
                        nb::arg("cube_d").noconvert(),
                        nb::arg("cube_w").noconvert().none(),
                        nb::arg("cutoff"),
                        nb::arg("orders").noconvert(),
                        nb::arg("mmaps_d").noconvert(),
                        nb::arg("mmaps_m").noconvert(),
                        nb::arg("mmaps_w").noconvert().none())
                .def_static("evaluate_gaussian", &evaluate_gaussian,
                        ReleaseGil(),
                        nb::arg("step"), nb::arg("zero"),
                        nb::arg("cube_d").noconvert(),
                        nb::arg("cutoff"),
                        nb::arg("orders").noconvert(),
                        nb::arg("mmaps_d").noconvert(),
                        nb::arg("mmaps_m").noconvert(),
                        nb::arg("hermite"));
    }

private:
    static MomentsArgs<T>
    args(
            T step, T zero, const ConstCube& cube_d, T cutoff,
            const Orders& orders, const Cube& mmaps_d, const Image& mmaps_m)
    {
        const auto size = size_xyz(cube_d);
        const int norders = int(orders.shape(0));
        require(mmaps_d.shape(0) == size_t(norders)
                && int(mmaps_d.shape(1)) == size[1]
                && int(mmaps_d.shape(2)) == size[0],
                "mmaps_d must have shape (norders, ny, nx)");
        require(int(mmaps_m.shape(0)) == size[1]
                && int(mmaps_m.shape(1)) == size[0],
                "mmaps_m must have shape (ny, nx)");
        MomentsArgs<T> a;
        for (int i = 0; i < 3; ++i)
            a.size[i] = size[i];
        a.step_z = step;
        a.zero_z = zero;
        a.cube_d = cube_d.data();
        a.cutoff = cutoff;
        a.norders = norders;
        a.orders = orders.data();
        a.mmaps_d = mmaps_d.data();
        a.mmaps_m = mmaps_m.data();
        return a;
    }
};

} // namespace gbkfit::bindings
