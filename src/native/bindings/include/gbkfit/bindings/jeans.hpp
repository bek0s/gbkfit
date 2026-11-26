#pragma once

#include <vector>

#include "gbkfit/bindings/arrays.hpp"
#include "gbkfit/bindings/gil.hpp"
#include "gbkfit/gmodel/jeans.hpp"

namespace gbkfit::bindings {

// The Jeans equations of the host module: the pressure of a spheroid with
// its velocity ellipsoid aligned with spheres (see
// gbkfit::jeans_spherical_pressure), in float64 on the host, whatever the
// driver of its model (its tables are made in Python, then written to the
// buffer of its model)
struct Jeans
{
    using Values = Array<nb::device::cpu, const double, nb::ndim<1>>;
    using Grid = Array<nb::device::cpu, const double, nb::ndim<2>>;
    using Out = Array<nb::device::cpu, double, nb::ndim<2>>;

    static void
    spherical_pressure(
            Values lnr, Grid nu, Grid log_nu, Grid dphi_dz, Grid beta,
            Grid a, int substeps, Out pressure)
    {
        const size_t nlev = nu.shape(0);
        const size_t nth = nu.shape(1);
        require(nlev >= 2 && nth >= 2 && lnr.shape(0) == nlev,
                "the grid needs at least two levels and two angles, and a "
                "radius for each level");
        for (const auto* grid : {&log_nu, &dphi_dz, &beta, &a})
            require(grid->shape(0) == nlev && grid->shape(1) == nth,
                    "the grids need the shape of nu");
        require(pressure.shape(0) == nlev && pressure.shape(1) == nth,
                "pressure needs the shape of nu");
        require(substeps >= 1, "substeps must be at least 1");
        JeansSphericalGrid g;
        g.nlev = int(nlev);
        g.nth = int(nth);
        g.step = M_PI / 2 / double(nth - 1);
        g.lnr = lnr.data();
        g.nu = nu.data();
        g.log_nu = log_nu.data();
        g.dphi_dz = dphi_dz.data();
        g.beta = beta.data();
        g.a = a.data();
        std::vector<double> scratch(3 * (nlev - 1) * nth);
        jeans_spherical_pressure(
                g, substeps, scratch.data(), pressure.data());
    }

    static void
    bind(nb::module_& m)
    {
        m.def("jeans_spherical_pressure", &spherical_pressure,
              nb::arg("lnr").noconvert(), nb::arg("nu").noconvert(),
              nb::arg("log_nu").noconvert(), nb::arg("dphi_dz").noconvert(),
              nb::arg("beta").noconvert(), nb::arg("a").noconvert(),
              nb::arg("substeps"), nb::arg("pressure").noconvert(),
              ReleaseGil());
    }
};

} // namespace gbkfit::bindings
