#pragma once

#include <array>
#include <string>

#include "bindings/arrays.hpp"
#include "bindings/light_profile.hpp"
#include "bindings/trait_set.hpp"
#include "core/components/bar_args.hpp"

namespace gbkfit::bindings {

// The arrays that describe a bar: where it is, its shape, its light
// profile, and its kinematics, if any: its pattern speed, and on its radial
// nodes, its traits (with the direction of each dispersion polar trait if
// any is not isotropic); and of a thick one, its height and the traits of
// its line opacity, if any, with the row of the line of each (see
// gbkfit::BarArgs). They are created once, and their values are updated in
// place before each evaluation.
template<typename T, typename Device>
struct BarArrays
{
    static constexpr const char* NAME = "bar";

    using Ints = Array<Device, const int, nb::ndim<1>>;
    using Values = Array<Device, const T, nb::ndim<1>>;
    using Traits = OptionalTraits<T, Device>;

    Values xpos;
    Values ypos;
    Values vsys;
    Values frame;
    Values width;
    Values corners;
    Values reach;
    LightProfileArrays<T, Device> profile;
    Values pattern;
    Values height;
    Values rnodes;
    Traits vpt;
    Traits vht;
    Traits dpt;
    Traits dht;
    Traits opt;
    Ints vpt_directions;
    Ints dpt_directions;
    Ints opt_rows;

    static constexpr auto
    kinds()
    {
        return std::array<ComponentTraits<BarArrays>, 4>{{
                {"vpt", TraitKind::VPT, true, &BarArrays::vpt},
                {"vht", TraitKind::VHT, false, &BarArrays::vht},
                {"dpt", TraitKind::DPT, true, &BarArrays::dpt},
                {"dht", TraitKind::DHT, false, &BarArrays::dht}}};
    }

    int
    device_id() const
    {
        return xpos.device_id();
    }

    // Whether it has a height
    bool
    thick() const
    {
        return height.is_valid();
    }

    // Its arguments, evaluated as its projection on the sky or not
    BarArgs<T>
    args(bool projected) const
    {
        BarArgs<T> a;
        a.projected = projected;
        require(xpos.shape(0) == 1 && ypos.shape(0) == 1
                && vsys.shape(0) == 1 && width.shape(0) == 1
                && (!thick() || height.shape(0) == 1)
                && corners.shape(0) == 1 && reach.shape(0) == 1
                && pattern.shape(0) == 1,
                "the geometry and the shape of a bar need one value of "
                "each parameter");
        require(frame.shape(0) == 9, "the frame of a bar has nine values");
        a.xpos = xpos.data();
        a.ypos = ypos.data();
        a.vsys = vsys.data();
        a.frame = frame.data();
        a.width = width.data();
        a.height = data(height);
        a.corners = corners.data();
        a.reach = reach.data();
        a.pattern = pattern.data();
        a.profile = profile.args();
        require(a.profile.nterms == 1,
                "the light profile of a bar has one term");
        const bool traits = vpt || vht || dpt || dht;
        require(!traits || (vpt && vht && dpt && dht),
                "the kinematic traits of a bar are its velocity and "
                "dispersion polar and height traits");
        require(rnodes.is_valid() == traits && (traits || !opt),
                "the radial nodes of a bar go with its kinematic traits, "
                "as the traits of its line opacity do");
        a.nrnodes = traits ? int(rnodes.shape(0)) : 0;
        a.rnodes = data(rnodes);
        require(!traits || a.nrnodes >= 2,
                "the traits of a bar need at least two radial nodes");
        a.vpt = trait_set_args(vpt);
        a.vht = trait_set_args(vht);
        a.dpt = trait_set_args(dpt);
        a.dpt_directions = dpt_directions_args(*this);
        a.dht = trait_set_args(dht);
        require(a.vht.n == a.vpt.n && a.dht.n == a.dpt.n,
                "height traits must have as many traits as polar traits");
        line_opacity_args(a, *this);
        require(thick() || !opt,
                "a thin bar takes no traits of line opacity");
        return a;
    }

    static void
    bind(nb::module_& m, const std::string& suffix)
    {
        nb::class_<BarArrays>(m, ("Bar" + suffix).c_str())
                .def(nb::init<
                                Values, Values, Values, Values, Values,
                                Values, Values,
                                LightProfileArrays<T, Device>, Values,
                                Values, Values, Traits, Traits, Traits, Traits,
                                Traits, Ints, Ints, Ints>(),
                        nb::arg("xpos").noconvert(),
                        nb::arg("ypos").noconvert(),
                        nb::arg("vsys").noconvert(),
                        nb::arg("frame").noconvert(),
                        nb::arg("width").noconvert(),
                        nb::arg("corners").noconvert(),
                        nb::arg("reach").noconvert(),
                        nb::arg("profile"),
                        nb::arg("pattern").noconvert(),
                        nb::arg("height").noconvert().none() = nb::none(),
                        nb::arg("rnodes").noconvert().none() = nb::none(),
                        nb::arg("vpt").none() = nb::none(),
                        nb::arg("vht").none() = nb::none(),
                        nb::arg("dpt").none() = nb::none(),
                        nb::arg("dht").none() = nb::none(),
                        nb::arg("opt").none() = nb::none(),
                        nb::arg("vpt_directions").noconvert().none()
                                = nb::none(),
                        nb::arg("dpt_directions").noconvert().none()
                                = nb::none(),
                        nb::arg("opt_rows").noconvert().none()
                                = nb::none());
    }
};

} // namespace gbkfit::bindings
