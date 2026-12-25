#pragma once

// The height traits: a density over the height

#include <cassert>
#include <cmath>

#include "core/compiler.hpp"
#include "core/math/distributions.hpp"
#include "core/math/truncated.hpp"
#include "core/random.hpp"
#include "core/traits/height_table.hpp"
#include "core/traits/nodes.hpp"
#include "core/traits/uids.hpp"

namespace gbkfit {

// The density height traits: the vertical distribution of the density
// (light or absorbers) around the midplane, which vertical distortion
// traits displace, a pdf (it integrates to 1) at the height z above the
// midplane. The density lies within zmax (consts[0]) of the midplane: the
// profile is truncated to the heights [-zmax, zmax] and renormalised
// there, so that each column keeps its density (see Truncated). Its
// parameters are node-wise if consts[1].

// Give f the profile of a density height trait at the radius r: a type
// with pdf(z), window(z, w) (over the heights [z - w, z + w], see
// Window1d) and sample(rng), a random height; nothing for an unknown uid
template<typename T, typename F> constexpr void
with_height_profile(
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes, T r, const F& f)
{
    const auto truncated = [&]<typename Distribution>() {
        const bool use_rnodes = consts[1];
        return Truncated<T, Distribution>{
                distribution_of<Distribution>([&](int i) {
                    return use_rnodes
                            ? nodewise(
                                    r, rnidx, rnodes, params, i * nrnodes, 1)
                            : params[i];
                }),
                consts[0]};
    };
    switch (uid)
    {
    case RHT_UID_UNIFORM:
        f(truncated.template operator()<Uniform<T>>());
        break;
    case RHT_UID_EXP:
        f(truncated.template operator()<Exponential<T>>());
        break;
    case RHT_UID_GAUSS:
        f(truncated.template operator()<Gaussian<T>>());
        break;
    case RHT_UID_GGAUSS:
        f(truncated.template operator()<
                OutOfLine<T, GeneralisedGaussian<T>>>());
        break;
    case RHT_UID_LORENTZ:
        f(truncated.template operator()<Lorentzian<T>>());
        break;
    case RHT_UID_MOFFAT:
        f(truncated.template operator()<
                OutOfLine<T, Moffat<T>>>());
        break;
    case RHT_UID_SECH2:
        f(truncated.template operator()<Sech2<T>>());
        break;
    case RHT_UID_TABLE:
        f(HeightTable<T>{rnidx, rnodes, nrnodes, r, consts, params});
        break;
    default:
        assert(false);
        break;
    }
}

// A density height trait at the height z
template<typename T> constexpr void
rh_trait(
        T& out,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T r, T z)
{
    out = NAN;
    with_height_profile(
            uid, consts, params, rnidx, rnodes, nrnodes, r,
            [&](const auto& profile) { out = profile.pdf(z); });
}

// A density height trait over the heights [z - w, z + w]: what a voxel that
// spans them takes of a profile, its mean there, and where in the voxel,
// the offset of the centroid of its light there from z; exact for a profile
// thinner than the voxel. Its pdf at z and no offset for w = 0.
template<typename T> GBKFIT_HOST_NOINLINE constexpr void
rh_trait_window(
        Window1d<T>& out,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T r, T z, T w)
{
    out.mean = out.offset = NAN;
    with_height_profile(
            uid, consts, params, rnidx, rnodes, nrnodes, r,
            [&](const auto& profile) { out = profile.window(z, w); });
}

// A random height of a density height trait: NaN if its truncated profile
// is none
template<typename T> constexpr void
rh_trait_rnd(
        T& out, RNG<T>& rng,
        int uid, const T* consts, const T* params,
        int rnidx, const T* rnodes, int nrnodes,
        T r)
{
    out = NAN;
    with_height_profile(
            uid, consts, params, rnidx, rnodes, nrnodes, r,
            [&](const auto& profile) { out = profile.sample(rng); });
}

} // namespace gbkfit
