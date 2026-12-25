#pragma once

#include <algorithm>
#include <optional>
#include <string>

#include <nanobind/stl/optional.h>

#include "bindings/arrays.hpp"
#include "core/components/disk_args.hpp"
#include "core/constants.hpp"

namespace gbkfit::bindings {

// The arrays of a set of traits (see gbkfit::TraitSet)
template<typename T, typename Device>
struct TraitSetArrays
{
    using Ints = Array<Device, const int, nb::ndim<1>>;
    using Values = Array<Device, const T, nb::ndim<1>>;

    Ints uids;
    Values cvalues;
    Ints ccounts;
    Values pvalues;
    Ints pcounts;

    TraitSet<T>
    args() const
    {
        const auto n = uids.shape(0);
        require(ccounts.shape(0) == n && pcounts.shape(0) == n,
                "a trait set needs a constant and a parameter count "
                "for each trait");
        // The kernels take at most TRAIT_NUM_MAX traits of a set, e.g. the
        // coefficients of the line opacity are in arrays of that size
        require(n <= size_t(TRAIT_NUM_MAX),
                "a trait set has at most " + std::to_string(TRAIT_NUM_MAX)
                + " traits");
        return {int(n), uids.data(), cvalues.data(), ccounts.data(),
                pvalues.data(), pcounts.data()};
    }

    static void
    bind(nb::module_& m, const std::string& suffix)
    {
        nb::class_<TraitSetArrays>(m, ("TraitSet" + suffix).c_str())
                .def(nb::init<Ints, Values, Ints, Values, Ints>(),
                        nb::arg("uids").noconvert(),
                        nb::arg("cvalues").noconvert(),
                        nb::arg("ccounts").noconvert(),
                        nb::arg("pvalues").noconvert(),
                        nb::arg("pcounts").noconvert());
    }
};

// The traits of one kind of a component, if it has any
template<typename T, typename Device>
using OptionalTraits = std::optional<TraitSetArrays<T, Device>>;

// The arguments of a set of traits: of no traits without the set
template<typename T, typename Device> TraitSet<T>
trait_set_args(const OptionalTraits<T, Device>& set)
{
    return set ? set->args() : TraitSet<T>{};
}

// A kind of the traits of a component: its name (that of the Python
// components), whether its traits are polar or height traits, and its set
// in the arrays of the component
template<typename Component>
struct ComponentTraits
{
    const char* name;
    TraitKind kind;
    bool polar;
    typename Component::Traits Component::* set;
};

// The direction of each velocity polar trait of a component: given with
// those traits, and only with them
template<typename Component> const int*
vpt_directions_args(const Component& component)
{
    const auto& directions = component.vpt_directions;
    require(directions.is_valid() == component.vpt.has_value()
            && (!component.vpt
                || directions.shape(0) == component.vpt->uids.shape(0)),
            "vpt_directions needs a direction for each velocity polar "
            "trait, and goes with them only");
    return data(directions);
}

// The direction of each dispersion polar trait of a component, if any of
// them is not isotropic
template<typename Component> const int*
dpt_directions_args(const Component& component)
{
    const auto& directions = component.dpt_directions;
    require(!directions.is_valid()
            || (component.dpt
                && directions.shape(0) == component.dpt->uids.shape(0)),
            "dpt_directions needs a direction for each dispersion polar "
            "trait, and goes with them only");
    return data(directions);
}

// The traits of the line opacity of a component and the row of the line of
// each, into its arguments a (see gbkfit::DiskArgs::opt)
template<typename Args, typename Component> void
line_opacity_args(Args& a, const Component& component)
{
    a.opt = trait_set_args(component.opt);
    require(!component.opt
            || (component.opt_rows.is_valid()
                && component.opt_rows.shape(0) == size_t(a.opt.n)),
            "the traits of line opacity (opt) need the row of the line of "
            "each (opt_rows)");
    a.opt_rows = data(component.opt_rows);
}

// The arguments of an evaluation of the traits of one kind of a component
// at the points of radii r, into out (see gbkfit::DiskTraitsArgs): of its
// polar traits (polar) or of its height traits
template<typename T, typename Component, typename Values, typename Out>
DiskTraitsArgs<T>
trait_values_args(
        const Component& component, const std::string& kind, bool polar,
        const Values& r, const Out& out)
{
    const auto kinds = Component::kinds();
    std::string names;
    for (const auto& k : kinds)
        if (k.polar == polar)
            names += (names.empty() ? "'" : ", '") + std::string(k.name)
                    + "'";
    const auto it = std::find_if(
            kinds.begin(), kinds.end(), [&](const auto& k) {
                return k.polar == polar && kind == k.name;
            });
    require(it != kinds.end(),
            "kind must be one of " + names + "; it is '" + kind + "'");
    const auto& set = component.*(it->set);
    const std::string name = Component::NAME;
    require(set.has_value(),
            "the " + name + " has no traits of kind '" + kind + "'");

    DiskTraitsArgs<T> a;
    a.kind = it->kind;
    a.nrnodes = int(component.rnodes.shape(0));
    a.rnodes = component.rnodes.data();
    require(a.nrnodes >= 2,
            "a " + name + " needs at least two radial nodes");
    a.traits = set->args();
    if (a.kind == TraitKind::VPT)
        a.directions = vpt_directions_args(component);
    a.npoints = int(r.shape(0));
    a.r = r.data();
    require(out.shape(0) == size_t(a.traits.n) && out.shape(1) == r.shape(0),
            "out needs a row for each trait, and a value for each point");
    a.out = out.data();
    return a;
}

} // namespace gbkfit::bindings
