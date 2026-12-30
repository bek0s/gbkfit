#pragma once

#include <array>
#include <string>

#include "bindings/arrays.hpp"
#include "bindings/trait_set.hpp"
#include "core/components/disk_args.hpp"

namespace gbkfit::bindings {

// The arrays that describe a disk: its radial nodes, its geometry (with
// the sines and cosines of posa and incl of a loose or tilted disk, see
// gbkfit::DiskArgs), its traits (with the direction of each velocity
// polar trait, and of each dispersion polar trait if any is not
// isotropic) and the dispersion of its vertical equilibrium, if any (with
// whether it is along z only).
// They are created once, and their values are updated in place before
// each evaluation.
template<typename T, typename Device>
struct DiskArrays
{
    static constexpr const char* NAME = "disk";

    using Ints = Array<Device, const int, nb::ndim<1>>;
    using Values = Array<Device, const T, nb::ndim<1>>;
    using Traits = OptionalTraits<T, Device>;

    bool loose;
    bool tilted;
    Values rnodes;
    Values vsys;
    Values xpos;
    Values ypos;
    Values posa;
    Values incl;
    Values theta0;
    Values incl0;
    Traits rpt;
    Traits rht;
    Traits vpt;
    Traits vht;
    Traits dpt;
    Traits dht;
    Traits zpt;
    Traits spt;
    Traits opt;
    Ints vpt_directions;
    Ints dpt_directions;
    Ints opt_rows;
    Values posa_incl_sincos;
    Values ring_bounds;
    Values deq;
    bool deq_vertical;
    Values vpress;

    static constexpr auto
    kinds()
    {
        return std::array<ComponentTraits<DiskArrays>, 9>{{
                {"rpt", TraitKind::RPT, true, &DiskArrays::rpt},
                {"rht", TraitKind::RHT, false, &DiskArrays::rht},
                {"vpt", TraitKind::VPT, true, &DiskArrays::vpt},
                {"vht", TraitKind::VHT, false, &DiskArrays::vht},
                {"dpt", TraitKind::DPT, true, &DiskArrays::dpt},
                {"dht", TraitKind::DHT, false, &DiskArrays::dht},
                {"zpt", TraitKind::ZPT, true, &DiskArrays::zpt},
                {"spt", TraitKind::SPT, true, &DiskArrays::spt},
                {"opt", TraitKind::OPT, true, &DiskArrays::opt}}};
    }

    int
    device_id() const
    {
        return rnodes.device_id();
    }

    // Whether it is a volume or, without density height traits, a plane
    bool
    thick() const
    {
        return rht.has_value();
    }

    DiskArgs<T>
    args() const
    {
        DiskArgs<T> a;
        a.loose = loose;
        a.tilted = tilted;
        a.nrnodes = int(rnodes.shape(0));
        a.rnodes = rnodes.data();
        require(a.nrnodes >= 2, "a disk needs at least two radial nodes");
        geometry_args(a);

        require(rpt.has_value(), "a disk needs density traits");
        a.rpt = trait_set_args(rpt);
        a.rht = trait_set_args(rht);
        a.vpt = trait_set_args(vpt);
        a.vpt_directions = vpt_directions_args(*this);
        a.vht = trait_set_args(vht);
        a.dpt = trait_set_args(dpt);
        a.dpt_directions = dpt_directions_args(*this);
        a.dht = trait_set_args(dht);
        a.zpt = trait_set_args(zpt);
        a.spt = trait_set_args(spt);
        require((!rht || a.rht.n == a.rpt.n)
                && (!vht || a.vht.n == a.vpt.n)
                && (!dht || a.dht.n == a.dpt.n),
                "height traits must have as many traits as polar traits");
        // A thick disk multiplies each polar trait by its height trait
        require(!thick() || ((!vpt || vht) && (!dpt || dht)),
                "a thick disk (with density height traits) needs the height "
                "traits of its velocity and dispersion traits");
        line_opacity_args(a, *this);

        require(!deq.is_valid() || deq.shape(0) == size_t(a.nrnodes),
                "deq needs a value for each node");
        a.deq = data(deq);
        require(!deq_vertical || deq.is_valid(), "deq_vertical needs deq");
        a.deq_vertical = deq_vertical;
        require(!vpress.is_valid() || vpress.shape(0) == size_t(a.nrnodes),
                "vpress needs a value for each node");
        a.vpress = data(vpress);
        return a;
    }

    static void
    bind(nb::module_& m, const std::string& suffix)
    {
        nb::class_<DiskArrays>(m, ("Disk" + suffix).c_str())
                .def(nb::init<
                                bool, bool, Values, Values, Values, Values,
                                Values, Values, Values, Values, Traits,
                                Traits, Traits, Traits, Traits, Traits,
                                Traits, Traits, Traits, Ints, Ints, Ints,
                                Values, Values, Values, bool, Values>(),
                        nb::arg("loose"), nb::arg("tilted"),
                        nb::arg("rnodes").noconvert(),
                        nb::arg("vsys").noconvert().none() = nb::none(),
                        nb::arg("xpos").noconvert(),
                        nb::arg("ypos").noconvert(),
                        nb::arg("posa").noconvert(),
                        nb::arg("incl").noconvert(),
                        nb::arg("theta0").noconvert().none() = nb::none(),
                        nb::arg("incl0").noconvert().none() = nb::none(),
                        nb::arg("rpt").none() = nb::none(),
                        nb::arg("rht").none() = nb::none(),
                        nb::arg("vpt").none() = nb::none(),
                        nb::arg("vht").none() = nb::none(),
                        nb::arg("dpt").none() = nb::none(),
                        nb::arg("dht").none() = nb::none(),
                        nb::arg("zpt").none() = nb::none(),
                        nb::arg("spt").none() = nb::none(),
                        nb::arg("opt").none() = nb::none(),
                        nb::arg("vpt_directions").noconvert().none()
                                = nb::none(),
                        nb::arg("dpt_directions").noconvert().none()
                                = nb::none(),
                        nb::arg("opt_rows").noconvert().none() = nb::none(),
                        nb::arg("posa_incl_sincos").noconvert().none()
                                = nb::none(),
                        nb::arg("ring_bounds").noconvert().none()
                                = nb::none(),
                        nb::arg("deq").noconvert().none() = nb::none(),
                        nb::arg("deq_vertical") = false,
                        nb::arg("vpress").noconvert().none() = nb::none());
    }

private:
    // Its geometric parameters, and what the search of its rings takes
    void
    geometry_args(DiskArgs<T>& a) const
    {
        a.vsys = data(vsys);
        a.xpos = xpos.data();
        a.ypos = ypos.data();
        a.posa = posa.data();
        a.incl = incl.data();
        a.theta0 = data(theta0);
        a.incl0 = data(incl0);
        a.posa_incl_sincos = data(posa_incl_sincos);
        a.ring_bounds = data(ring_bounds);
        const size_t nloose = loose ? a.nrnodes : 1;
        const size_t ntilted = tilted ? a.nrnodes : 1;
        require((!vsys.is_valid() || vsys.shape(0) == nloose)
                && xpos.shape(0) == nloose && ypos.shape(0) == nloose
                && posa.shape(0) == ntilted && incl.shape(0) == ntilted,
                "the geometry needs a value for each node of a loose or "
                "tilted disk, and one value otherwise");
        require((!theta0.is_valid() || theta0.shape(0) == ntilted)
                && (!incl0.is_valid() || incl0.shape(0) == ntilted),
                "theta0 and incl0 need a value for each value of posa");
        // The disks that search their rings, see DiskArgs::ring_bounds
        const bool search = loose || tilted || (thick() && zpt.has_value());
        require(!search
                || (posa_incl_sincos.is_valid()
                    && posa_incl_sincos.shape(0) == 4 * ntilted),
                "a loose or tilted disk, or a thick one whose midplane is "
                "displaced, needs posa_incl_sincos: sin posa, cos posa, "
                "sin incl and cos incl of each value of posa");
        require(!search
                || (ring_bounds.is_valid() && ring_bounds.shape(0) == 6),
                "a loose or tilted disk, or a thick one whose midplane is "
                "displaced, needs ring_bounds, the six bounds of the "
                "search of its rings (see DiskArgs::ring_bounds)");
    }
};

} // namespace gbkfit::bindings
