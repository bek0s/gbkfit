#pragma once

#include <array>
#include <string>

#include "bindings/arrays.hpp"
#include "bindings/trait_set.hpp"
#include "core/components/cone_args.hpp"

namespace gbkfit::bindings {

// The arrays that describe a cone: its sides, its radial nodes (shells),
// its geometry and its traits (with the direction of each velocity polar
// trait, and the row of the line of each trait of line opacity; see
// gbkfit::ConeArgs). They are created once, and their values are updated
// in place before each evaluation.
template<typename T, typename Device>
struct ConeArrays
{
    static constexpr const char* NAME = "cone";

    using Ints = Array<Device, const int, nb::ndim<1>>;
    using Values = Array<Device, const T, nb::ndim<1>>;
    using Traits = OptionalTraits<T, Device>;

    bool positive;
    bool negative;
    Values rnodes;
    Values vsys;
    Values xpos;
    Values ypos;
    Values posa;
    Values incl;
    Values wall;
    Values theta0;
    Traits rpt;
    Traits rht;
    Traits vpt;
    Traits vht;
    Traits dpt;
    Traits dht;
    Traits spt;
    Traits opt;
    Ints vpt_directions;
    Ints opt_rows;

    static constexpr auto
    kinds()
    {
        return std::array<ComponentTraits<ConeArrays>, 7>{{
                {"rpt", TraitKind::RPT, true, &ConeArrays::rpt},
                {"rht", TraitKind::RHT, false, &ConeArrays::rht},
                {"vpt", TraitKind::VPT, true, &ConeArrays::vpt},
                {"vht", TraitKind::VHT, false, &ConeArrays::vht},
                {"dpt", TraitKind::DPT, true, &ConeArrays::dpt},
                {"dht", TraitKind::DHT, false, &ConeArrays::dht},
                {"spt", TraitKind::SPT, true, &ConeArrays::spt}}};
    }

    int
    device_id() const
    {
        return rnodes.device_id();
    }

    ConeArgs<T>
    args() const
    {
        ConeArgs<T> a;
        a.positive = positive;
        a.negative = negative;
        a.nrnodes = int(rnodes.shape(0));
        a.rnodes = rnodes.data();
        require(a.nrnodes >= 2, "a cone needs at least two radial nodes");
        require(!vsys.is_valid() || vsys.shape(0) == 1,
                "vsys needs one value");
        require(xpos.shape(0) == 1 && ypos.shape(0) == 1
                && posa.shape(0) == 1 && incl.shape(0) == 1
                && wall.shape(0) == 1
                && (!theta0.is_valid() || theta0.shape(0) == 1),
                "the geometry of a cone needs one value of each parameter");
        a.vsys = data(vsys);
        a.xpos = xpos.data();
        a.ypos = ypos.data();
        a.posa = posa.data();
        a.incl = incl.data();
        a.wall = wall.data();
        a.theta0 = data(theta0);

        require(rpt.has_value() && rht.has_value(),
                "a cone needs density traits and density height traits");
        a.rpt = trait_set_args(rpt);
        a.rht = trait_set_args(rht);
        a.vpt = trait_set_args(vpt);
        a.vpt_directions = vpt_directions_args(*this);
        a.vht = trait_set_args(vht);
        a.dpt = trait_set_args(dpt);
        a.dht = trait_set_args(dht);
        a.spt = trait_set_args(spt);
        require(a.rht.n == a.rpt.n
                && vpt.has_value() == vht.has_value() && a.vht.n == a.vpt.n
                && dpt.has_value() == dht.has_value() && a.dht.n == a.dpt.n,
                "a cone needs a height trait for each polar trait");
        line_opacity_args(a, *this);
        return a;
    }

    static void
    bind(nb::module_& m, const std::string& suffix)
    {
        nb::class_<ConeArrays>(m, ("Cone" + suffix).c_str())
                .def(nb::init<
                                bool, bool, Values, Values, Values, Values,
                                Values, Values, Values, Values, Traits,
                                Traits, Traits, Traits, Traits, Traits, Traits,
                                Traits, Ints, Ints>(),
                        nb::arg("positive"), nb::arg("negative"),
                        nb::arg("rnodes").noconvert(),
                        nb::arg("vsys").noconvert().none() = nb::none(),
                        nb::arg("xpos").noconvert(),
                        nb::arg("ypos").noconvert(),
                        nb::arg("posa").noconvert(),
                        nb::arg("incl").noconvert(),
                        nb::arg("wall").noconvert(),
                        nb::arg("theta0").noconvert().none() = nb::none(),
                        nb::arg("rpt").none() = nb::none(),
                        nb::arg("rht").none() = nb::none(),
                        nb::arg("vpt").none() = nb::none(),
                        nb::arg("vht").none() = nb::none(),
                        nb::arg("dpt").none() = nb::none(),
                        nb::arg("dht").none() = nb::none(),
                        nb::arg("spt").none() = nb::none(),
                        nb::arg("opt").none() = nb::none(),
                        nb::arg("vpt_directions").noconvert().none()
                                = nb::none(),
                        nb::arg("opt_rows").noconvert().none()
                                = nb::none());
    }
};

} // namespace gbkfit::bindings
