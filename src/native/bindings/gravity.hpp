#pragma once

#include "bindings/arrays.hpp"
#include "bindings/gil.hpp"
#include "host/gravity.hpp"

namespace gbkfit::bindings {

// The gravity of the host module: the integrals of the forces of a
// flattened spheroid (see gbkfit::flattened_integrals), in float64 on the
// host, whatever the driver of the model
struct Gravity
{
    using Values = Array<nb::device::cpu, const double, nb::ndim<1>>;
    using Coefs = Array<nb::device::cpu, const double, nb::shape<-1, 4>>;
    using Out = Array<nb::device::cpu, double, nb::ndim<1>>;

    static void
    flattened_integrals(
            double start, double step, double slope, Coefs coefs, double q,
            Values phi, Values weights, Values R, Values z,
            Out out_R, Out out_z)
    {
        require(coefs.shape(0) >= 1 && step > 0,
                "the table of the density needs at least one step, of a "
                "width above 0");
        require_same_shape(weights, phi, "weights", "phi");
        require_same_shape(z, R, "z", "R");
        require_same_shape(out_R, R, "out_R", "R");
        require_same_shape(out_z, R, "out_z", "R");
        const DensityTable density{
                int(coefs.shape(0)), start, step, slope, coefs.data()};
        gbkfit::flattened_integrals(
                density, q, int(phi.shape(0)), phi.data(), weights.data(),
                int(R.shape(0)), R.data(), z.data(),
                out_R.data(), out_z.data());
    }

    static void
    bind(nb::module_& m)
    {
        m.def("flattened_integrals", &flattened_integrals,
              nb::arg("start"), nb::arg("step"), nb::arg("slope"),
              nb::arg("coefs").noconvert(), nb::arg("q"),
              nb::arg("phi").noconvert(), nb::arg("weights").noconvert(),
              nb::arg("R").noconvert(), nb::arg("z").noconvert(),
              nb::arg("out_R").noconvert(), nb::arg("out_z").noconvert(),
              ReleaseGil());
    }
};

} // namespace gbkfit::bindings
