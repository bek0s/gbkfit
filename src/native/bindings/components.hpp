#pragma once

#include <cmath>
#include <optional>
#include <string>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "bindings/arrays.hpp"
#include "bindings/bar.hpp"
#include "bindings/cloud_sums.hpp"
#include "bindings/cone.hpp"
#include "bindings/disk.hpp"
#include "bindings/gil.hpp"
#include "bindings/grid.hpp"
#include "bindings/spheroid.hpp"
#include "bindings/trait_set.hpp"
#include "core/constants.hpp"
#include "kernels.hpp"

namespace gbkfit::bindings {

// The components of the galaxies: their evaluation on a grid, and that of
// their traits at points, on the device of their arrays
template<typename T, typename Device>
struct Components
{
    using Disk = DiskArrays<T, Device>;
    using Cone = ConeArrays<T, Device>;
    using Spheroid = SpheroidArrays<T, Device>;
    using Bar = BarArrays<T, Device>;
    using Grid = bindings::Grid<T, Device>;
    using Outputs = bindings::Outputs<T, Device>;
    using ConstData = Array<Device, const T>;
    using Values = Array<Device, const T, nb::ndim<1>>;
    using Ints = Array<Device, const int, nb::ndim<1>>;
    using Bools = Array<Device, const bool, nb::ndim<1>>;
    using TraitValues = Array<Device, T, nb::ndim<2>>;

    static void
    smooth_disk_evaluate(
            const Disk& disk, const Grid& grid, const Outputs& outputs)
    {
        const kernels::DeviceScope scope(disk.device_id());
        const auto a = disk.args();
        const auto g = grid_args(disk.thick(), grid, outputs);
        kernels::smooth_disk_evaluate(a, g, fields_args(
                disk.thick(), gmodel_fields_lines(a, g), g, outputs));
    }

    // The clouds of the disk: of each pool (see gbkfit::MCDiskArgs), and
    // the words of their sums (see cloud_sums_args)
    static void
    cloud_disk_evaluate(
            const Disk& disk, const Grid& grid, const Outputs& outputs,
            ConstData cloud_flux, ConstData last_cloud_flux,
            unsigned int seed, bool quasi, bool linear,
            int nclouds, Ints ncloudscsum, Bools has_analytical_integral,
            const CloudWords<Device>& sums, CloudFlag<Device> sums_bad,
            double light, double line_flux)
    {
        const kernels::DeviceScope scope(disk.device_id());
        const auto a = disk.args();
        const auto g = grid_args(disk.thick(), grid, outputs);
        require(disk.thick(),
                "a Monte Carlo disk needs density height traits");
        const int nopaque = gmodel_fields_lines(a, g);
        const auto f = fields_args(true, nopaque, g, outputs);
        require(has_analytical_integral.shape(0) == size_t(a.rpt.n),
                "has_analytical_integral needs one value for each density "
                "trait");
        require(cloud_flux.shape(0) == ncloudscsum.shape(0)
                && last_cloud_flux.shape(0) == ncloudscsum.shape(0),
                "cloud_flux and last_cloud_flux need one value for each pool "
                "of clouds");
        MCDiskArgs<T> mc;
        mc.cloud_flux = cloud_flux.data();
        mc.last_cloud_flux = last_cloud_flux.data();
        mc.seed = seed;
        mc.quasi = quasi;
        mc.linear = linear;
        mc.nclouds = nclouds;
        mc.ncloudscsum = ncloudscsum.data();
        mc.ncloudscsum_len = int(ncloudscsum.shape(0));
        mc.has_analytical_integral = has_analytical_integral.data();
        mc.sums = cloud_sums_args<T, Device>(
                g, f, nopaque, sums, sums_bad, light, line_flux);
        kernels::cloud_disk_evaluate(a, g, mc, f);
    }

    static void
    cone_evaluate(
            const Cone& cone, const Grid& grid, const Outputs& outputs)
    {
        const kernels::DeviceScope scope(cone.device_id());
        const auto a = cone.args();
        const auto g = grid_args(true, grid, outputs);
        kernels::cone_evaluate(a, g, fields_args(
                true, gmodel_fields_lines(a, g), g, outputs));
    }

    // The spheroid, or its projection on the sky (projected; see
    // gbkfit::SpheroidArgs)
    static void
    spheroid_evaluate(
            const Spheroid& spheroid, const Grid& grid,
            const Outputs& outputs, bool projected)
    {
        const kernels::DeviceScope scope(spheroid.device_id());
        const auto a = spheroid.args(projected);
        const auto g = projected_grid_args(projected, grid, outputs);
        require(!g.scube || gmodel_spheroid_moves(a),
                "a spheroid in a spectral cube needs its kinematics");
        kernels::spheroid_evaluate(a, g, fields_args(
                !projected, gmodel_fields_lines(a, g), g, outputs));
    }

    // The bar on a grid, without a depth axis (projected: a thick one is
    // then its projection on the sky; see gbkfit::BarArgs) or with one
    static void
    bar_evaluate(
            const Bar& bar, const Grid& grid, const Outputs& outputs,
            bool projected)
    {
        const kernels::DeviceScope scope(bar.device_id());
        const auto a = bar.args(projected);
        const auto g = bar.thick()
                ? projected_grid_args(projected, grid, outputs)
                : grid_args(false, grid, outputs);
        require(!g.scube || a.vpt.uids,
                "a bar in a spectral cube needs its kinematics");
        kernels::bar_evaluate(a, g, fields_args(
                bar.thick() && !projected, gmodel_fields_lines(a, g), g,
                outputs));
    }

    // Evaluate each polar trait of one kind of a disk ('rpt', 'vpt',
    // 'dpt', 'zpt', 'spt' or 'opt') at the points (r, theta) of its plane,
    // into out (a row for each trait), as the disk kernels evaluate them
    // (see gbkfit::gmodel_disk_traits_point). incl projects the velocity
    // traits on the line of sight (without it, their speeds), and is for
    // them only.
    static void
    disk_ptraits_evaluate(
            const Disk& disk, const std::string& kind,
            Values r, Values theta, TraitValues out, std::optional<T> incl)
    {
        ptraits_evaluate(disk, kind, r, theta, out, [&](auto& a) {
            require(!incl.has_value() || a.kind == TraitKind::VPT,
                    "incl is for the velocity traits ('vpt') only");
            a.project = incl.has_value();
            a.incl = incl.value_or(0);
        });
    }

    // Evaluate each polar trait of one kind of a cone ('rpt', 'vpt', 'dpt'
    // or 'spt') at the points (r, theta) of the mid-surface of its walls
    // (r: the distance from its apex), into out (a row for each trait), as
    // the cone kernels evaluate them: at the planar coordinates r
    // sin(wall) (cos theta, sin theta), of the angle wall (degrees) of its
    // walls from its axis (see gbkfit::DiskTraitsArgs). The velocity
    // traits give their speeds, each along its direction.
    static void
    cone_ptraits_evaluate(
            const Cone& cone, const std::string& kind,
            Values r, Values theta, TraitValues out, T wall)
    {
        ptraits_evaluate(cone, kind, r, theta, out, [&](auto& a) {
            a.xy_scale = std::sin(wall * DEG_TO_RAD<T>);
        });
    }

    // Evaluate each polar trait of one kind of a spheroid ('vpt' or 'dpt')
    // at the points (R, theta) of its midplane (R: the distance from its
    // axis), into out (a row for each trait), as the spheroid kernels
    // evaluate them; the velocity traits give their speeds, each along its
    // direction
    static void
    spheroid_ptraits_evaluate(
            const Spheroid& spheroid, const std::string& kind,
            Values r, Values theta, TraitValues out)
    {
        ptraits_evaluate(spheroid, kind, r, theta, out, [](auto&) {});
    }

    // Evaluate each polar trait of one kind of a bar ('vpt' or 'dpt') at
    // the points (r, theta) (r: the radius of its shape, theta: the azimuth
    // from its long axis), into out, as those of a spheroid
    static void
    bar_ptraits_evaluate(
            const Bar& bar, const std::string& kind,
            Values r, Values theta, TraitValues out)
    {
        ptraits_evaluate(bar, kind, r, theta, out, [](auto&) {});
    }

    // Evaluate each height trait of one kind of a component ('rht', 'vht'
    // or 'dht'; spheroids and bars have no 'rht') at the points (r, z),
    // into out (a row for each trait), as its kernels evaluate them. In a
    // disk, r is the radius in its plane and z the height above its
    // midplane; in a cone, r is the distance from its apex and z that from
    // the mid-surface of its walls; in a spheroid, r is the distance from
    // its axis and z the height along it; in a bar, r is the radius of its
    // shape and z the height above its plane.
    template<typename Component> static void
    htraits_evaluate(
            const Component& component, const std::string& kind,
            Values r, Values z, TraitValues out)
    {
        const kernels::DeviceScope scope(out.device_id());
        auto a = trait_values_args<T>(component, kind, false, r, out);
        require(z.shape(0) == r.shape(0), "z needs one value for each point");
        a.z = z.data();
        kernels::trait_values_evaluate(a);
    }

    static void
    bind(nb::module_& m, const std::string& suffix)
    {
        nb::class_<Components> cls(m, ("Components" + suffix).c_str());
        cls.def(nb::init<>());
        cls.def_static("smooth_disk_evaluate", &smooth_disk_evaluate,
                ReleaseGil(),
                nb::arg("disk"), nb::arg("grid"), nb::arg("outputs"));
        cls.def_static("cloud_disk_evaluate", &cloud_disk_evaluate,
                ReleaseGil(),
                nb::arg("disk"), nb::arg("grid"), nb::arg("outputs"),
                nb::arg("cloud_flux").noconvert(),
                nb::arg("last_cloud_flux").noconvert(),
                nb::arg("seed"), nb::arg("quasi"), nb::arg("linear"),
                nb::arg("nclouds"), nb::arg("ncloudscsum").noconvert(),
                nb::arg("has_analytical_integral").noconvert(),
                nb::arg("sums"), nb::arg("sums_bad").noconvert(),
                nb::arg("light"), nb::arg("line_flux"));
        cls.def_static("cone_evaluate", &cone_evaluate,
                ReleaseGil(),
                nb::arg("cone"), nb::arg("grid"), nb::arg("outputs"));
        cls.def_static("spheroid_evaluate", &spheroid_evaluate,
                ReleaseGil(),
                nb::arg("spheroid"), nb::arg("grid"), nb::arg("outputs"),
                nb::arg("projected"));
        cls.def_static("bar_evaluate", &bar_evaluate,
                ReleaseGil(),
                nb::arg("bar"), nb::arg("grid"), nb::arg("outputs"),
                nb::arg("projected"));
        cls.def_static("disk_ptraits_evaluate", &disk_ptraits_evaluate,
                ReleaseGil(),
                nb::arg("disk"), nb::arg("kind"),
                nb::arg("r").noconvert(), nb::arg("theta").noconvert(),
                nb::arg("out").noconvert(),
                nb::arg("incl").none() = nb::none());
        cls.def_static("cone_ptraits_evaluate", &cone_ptraits_evaluate,
                ReleaseGil(),
                nb::arg("cone"), nb::arg("kind"),
                nb::arg("r").noconvert(), nb::arg("theta").noconvert(),
                nb::arg("out").noconvert(), nb::arg("wall"));
        cls.def_static(
                "spheroid_ptraits_evaluate", &spheroid_ptraits_evaluate,
                ReleaseGil(),
                nb::arg("spheroid"), nb::arg("kind"),
                nb::arg("r").noconvert(), nb::arg("theta").noconvert(),
                nb::arg("out").noconvert());
        cls.def_static("bar_ptraits_evaluate", &bar_ptraits_evaluate,
                ReleaseGil(),
                nb::arg("bar"), nb::arg("kind"),
                nb::arg("r").noconvert(), nb::arg("theta").noconvert(),
                nb::arg("out").noconvert());
        bind_htraits<Disk>(cls);
        bind_htraits<Cone>(cls);
        bind_htraits<Spheroid>(cls);
        bind_htraits<Bar>(cls);
    }

private:
    // The grid of a component of a light profile, or of its projection on
    // the sky (projected)
    static GridArgs<T>
    projected_grid_args(
            bool projected, const Grid& grid, const Outputs& outputs)
    {
        const auto g = grid_args(!projected, grid, outputs);
        require(!projected
                || (g.spat_size[2] == 1 && g.spat_step[2] == 0
                    && !g.opacity && !g.scube && !outputs.fields.is_valid()),
                "a projection is evaluated on a grid without a depth axis, "
                "into an image, without opacity");
        return g;
    }

    // Evaluate the polar traits of one kind of a component, with the
    // options of the component, which set writes into the arguments
    template<typename Component, typename Set> static void
    ptraits_evaluate(
            const Component& component, const std::string& kind,
            const Values& r, const Values& theta, const TraitValues& out,
            const Set& set)
    {
        const kernels::DeviceScope scope(out.device_id());
        auto a = trait_values_args<T>(component, kind, true, r, out);
        require(theta.shape(0) == r.shape(0),
                "theta needs one value for each point");
        a.theta = theta.data();
        set(a);
        kernels::trait_values_evaluate(a);
    }

    template<typename Component> static void
    bind_htraits(nb::class_<Components>& cls)
    {
        const std::string name = Component::NAME;
        cls.def_static(
                (name + "_htraits_evaluate").c_str(),
                &htraits_evaluate<Component>, ReleaseGil(),
                nb::arg(Component::NAME), nb::arg("kind"),
                nb::arg("r").noconvert(), nb::arg("z").noconvert(),
                nb::arg("out").noconvert());
    }
};

} // namespace gbkfit::bindings
