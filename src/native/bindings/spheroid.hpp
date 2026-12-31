#pragma once

#include <array>
#include <string>

#include <nanobind/stl/array.h>

#include "bindings/arrays.hpp"
#include "bindings/trait_set.hpp"
#include "core/components/spheroid_args.hpp"

namespace gbkfit::bindings {

// The arrays that describe a spheroid: its geometry, its extent, the
// terms of its density, their function and its table or its pieces, if
// any, and its kinematics, if any: the tables of its Jeans equations, of
// the given shape, or its radial nodes and its traits (with the direction
// of each velocity polar trait, and of each dispersion polar trait if any
// is not isotropic); and the traits of its line opacity, if any, on its
// radial nodes, with the row of the line of each (see
// gbkfit::SpheroidArgs). They are created once, and their values are
// updated in place before each evaluation.
template<typename T, typename Device>
struct SpheroidArrays
{
    static constexpr const char* NAME = "spheroid";

    using Ints = Array<Device, const int, nb::ndim<1>>;
    using Values = Array<Device, const T, nb::ndim<1>>;
    using Traits = OptionalTraits<T, Device>;

    Values xpos;
    Values ypos;
    Values posa;
    Values incl;
    Values vsys;
    Values theta0;
    T rmax;
    Values terms;
    Values function;
    Values table;
    Values table_range;
    bool projected_table;
    Values pieces;
    Values jeans;
    Values jeans_range;
    std::array<int, 2> jeans_shape;
    bool jeans_spherical;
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
        return std::array<ComponentTraits<SpheroidArrays>, 4>{{
                {"vpt", TraitKind::VPT, true, &SpheroidArrays::vpt},
                {"vht", TraitKind::VHT, false, &SpheroidArrays::vht},
                {"dpt", TraitKind::DPT, true, &SpheroidArrays::dpt},
                {"dht", TraitKind::DHT, false, &SpheroidArrays::dht}}};
    }

    int
    device_id() const
    {
        return terms.device_id();
    }

    // Its arguments, evaluated as its projection on the sky or not
    SpheroidArgs<T>
    args(bool projected) const
    {
        SpheroidArgs<T> a;
        a.projected = projected;
        require(xpos.shape(0) == 1 && ypos.shape(0) == 1
                && posa.shape(0) == 1 && incl.shape(0) == 1
                && vsys.shape(0) == 1
                && (!theta0.is_valid() || theta0.shape(0) == 1),
                "the geometry of a spheroid needs one value of each "
                "parameter");
        a.xpos = xpos.data();
        a.ypos = ypos.data();
        a.posa = posa.data();
        a.incl = incl.data();
        a.vsys = vsys.data();
        a.theta0 = data(theta0);
        require(rmax > 0, "rmax must be greater than zero");
        a.rmax = rmax;
        density_args(a);
        motion_args(a);
        line_opacity_args(a, *this);
        return a;
    }

    static void
    bind(nb::module_& m, const std::string& suffix)
    {
        nb::class_<SpheroidArrays>(m, ("Spheroid" + suffix).c_str())
                .def(nb::init<
                                Values, Values, Values, Values, Values,
                                Values, T, Values, Values, Values, Values,
                                bool, Values, Values, Values,
                                std::array<int, 2>, bool,
                                Values, Traits, Traits, Traits, Traits,
                                Traits, Ints, Ints, Ints>(),
                        nb::arg("xpos").noconvert(),
                        nb::arg("ypos").noconvert(),
                        nb::arg("posa").noconvert(),
                        nb::arg("incl").noconvert(),
                        nb::arg("vsys").noconvert(),
                        nb::arg("theta0").noconvert().none() = nb::none(),
                        nb::arg("rmax"),
                        nb::arg("terms").noconvert(),
                        nb::arg("function").noconvert(),
                        nb::arg("table").noconvert().none() = nb::none(),
                        nb::arg("table_range").noconvert().none()
                                = nb::none(),
                        nb::arg("projected_table") = false,
                        nb::arg("pieces").noconvert().none() = nb::none(),
                        nb::arg("jeans").noconvert().none() = nb::none(),
                        nb::arg("jeans_range").noconvert().none()
                                = nb::none(),
                        nb::arg("jeans_shape") = std::array<int, 2>{0, 0},
                        nb::arg("jeans_spherical") = false,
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

private:
    // The terms of its density, their function, and its table or pieces
    void
    density_args(SpheroidArgs<T>& a) const
    {
        require(terms.shape(0) % 3 == 0,
                "terms needs three values for each term");
        a.nterms = int(terms.shape(0) / 3);
        a.terms = terms.data();
        require(function.shape(0) == 2,
                "function needs two values: c and p");
        a.function = function.data();
        require(table.is_valid() == table_range.is_valid()
                && (!table.is_valid()
                    || (table.shape(0) >= 2 && table_range.shape(0) == 3)),
                "a table needs at least two values, and its range three");
        a.ntable = table.is_valid() ? int(table.shape(0)) : 0;
        a.table = data(table);
        a.table_range = data(table_range);
        require(!projected_table || table.is_valid(),
                "projected_table needs a table");
        a.projected_table = projected_table;
        require(!pieces.is_valid()
                || (pieces.shape(0) >= 6 && pieces.shape(0) % 6 == 0
                    && a.nterms == 1 && a.ntable == 0),
                "pieces need six values for each piece, and one term "
                "without a table");
        a.npieces = pieces.is_valid() ? int(pieces.shape(0) / 6) : 0;
        a.pieces = data(pieces);
    }

    // Its kinematics: the tables of its Jeans equations, or its velocity
    // and dispersion traits with their height traits; and the radial nodes
    // of its traits, from 0 to rmax at least, which those of its line
    // opacity are on too
    void
    motion_args(SpheroidArgs<T>& a) const
    {
        const auto [nr, nz] = jeans_shape;
        require(jeans.is_valid() == jeans_range.is_valid()
                && (!jeans.is_valid()
                    || (nr >= 2 && nz >= 2
                        && jeans.shape(0) == size_t(4 * nr * nz)
                        && jeans_range.shape(0) == 4)),
                "the tables of the kinematics need at least two points on "
                "each axis, four planes of their shape, and their range "
                "four values");
        a.jeans_nr = jeans.is_valid() ? nr : 0;
        a.jeans_nz = jeans.is_valid() ? nz : 0;
        a.jeans_spherical = jeans_spherical;
        a.jeans = data(jeans);
        a.jeans_range = data(jeans_range);

        const bool traits = vpt || vht || dpt || dht;
        require(!traits || (vpt && vht && dpt && dht),
                "the kinematic traits of a spheroid are its velocity and "
                "dispersion polar and height traits");
        require(!(traits && jeans.is_valid()),
                "a spheroid moves by its Jeans tables or by its traits, "
                "not both");
        require(rnodes.is_valid() == (traits || opt),
                "the radial nodes of a spheroid go with its kinematic "
                "traits or the traits of its line opacity");
        a.nrnodes = rnodes.is_valid() ? int(rnodes.shape(0)) : 0;
        a.rnodes = data(rnodes);
        require(!rnodes.is_valid() || a.nrnodes >= 2,
                "the traits of a spheroid need at least two radial nodes");
        a.vpt = trait_set_args(vpt);
        a.vpt_directions = vpt_directions_args(*this);
        a.vht = trait_set_args(vht);
        a.dpt = trait_set_args(dpt);
        a.dpt_directions = dpt_directions_args(*this);
        a.dht = trait_set_args(dht);
        require(a.vht.n == a.vpt.n && a.dht.n == a.dpt.n,
                "height traits must have as many traits as polar traits");
    }
};

} // namespace gbkfit::bindings
