#pragma once

// The values of the traits of a disk at given points

#include <cmath>

#include "core/components/disk_args.hpp"
#include "core/components/grid_args.hpp"
#include "core/components/rings.hpp"
#include "core/components/trait_sums.hpp"
#include "core/constants.hpp"
#include "core/traits/distortion.hpp"
#include "core/traits/factors.hpp"
#include "core/traits/height.hpp"
#include "core/traits/polar.hpp"
#include "core/traits/selection.hpp"
#include "core/traits/velocity.hpp"

namespace gbkfit {

// The polar traits of the set of a DiskTraitsArgs at its point j, in the
// ring rnidx, passed to visit(i, value) one at a time (see traits_each):
// at its planar coordinates r xy_scale (cos theta, sin theta)
template<auto PTraitFunT, typename T, typename VisitT> constexpr void
gmodel_disk_ptraits_point(
        VisitT visit, int j, int rnidx, const DiskTraitsArgs<T>& a)
{
    const TraitSet<T>& t = a.traits;
    const T r = a.r[j];
    const T theta = a.theta[j] * DEG_TO_RAD<T>;
    const T planar = r * a.xy_scale;
    traits_each<PTraitFunT>(
            visit, t.n, t.uids, t.cvalues, t.ccounts, t.pvalues, t.pcounts,
            rnidx, a.rnodes, a.nrnodes,
            planar * std::cos(theta), planar * std::sin(theta), r, theta);
}

// The height traits of the set of a DiskTraitsArgs at its point j, in the
// ring rnidx, passed to visit(i, value) one at a time: at |z|, as the
// disk kernels evaluate them
template<auto HTraitFunT, typename T, typename VisitT> constexpr void
gmodel_disk_htraits_point(
        VisitT visit, int j, int rnidx, const DiskTraitsArgs<T>& a)
{
    const TraitSet<T>& t = a.traits;
    traits_each<HTraitFunT>(
            visit, t.n, t.uids, t.cvalues, t.ccounts, t.pvalues, t.pcounts,
            rnidx, a.rnodes, a.nrnodes, a.r[j], std::abs(a.z[j]));
}

// Evaluate each trait of the set of a DiskTraitsArgs at its point j, as
// the disk kernels do: in the ring of the radius of the point, with the
// node-wise parameters interpolated linearly between the (sub)nodes. The
// values are those of the traits before the kernels combine them (e.g.
// a velocity trait projected, if asked, without the systemic velocity;
// a dispersion trait without the equilibrium of the disk); beyond the
// last node, with the tails of the density traits (see rp_trait_tail)
// and the node-wise values of the last node (see nodewise).
template<typename T> constexpr void
gmodel_disk_traits_point(int j, const DiskTraitsArgs<T>& a)
{
    // (the value of trait i goes to row i of the output)
    auto write = [&](int i, T value) { a.out[i * a.npoints + j] = value; };
    const int rnidx = ring_index(a.r[j], a.nrnodes, a.rnodes);
    switch (a.kind)
    {
    case TraitKind::RPT:
        gmodel_disk_ptraits_point<rp_trait<T>>(write, j, rnidx, a);
        break;
    case TraitKind::VPT:
        if (a.project) {
            // (polar traits, in the plane of the disk: z = 0)
            const T theta = a.theta[j] * DEG_TO_RAD<T>;
            const T incl = a.incl * DEG_TO_RAD<T>;
            gmodel_disk_ptraits_point<vp_trait<T>>(
                    [&](int i, T value) {
                        write(i, vp_disk_project(
                                value, a.directions[i], a.r[j], theta, T(0),
                                incl));
                    },
                    j, rnidx, a);
        } else {
            gmodel_disk_ptraits_point<vp_trait<T>>(write, j, rnidx, a);
        }
        break;
    case TraitKind::DPT:
        gmodel_disk_ptraits_point<dp_trait<T>>(write, j, rnidx, a);
        break;
    case TraitKind::ZPT:
        gmodel_disk_ptraits_point<zp_trait<T>>(write, j, rnidx, a);
        break;
    case TraitKind::SPT:
        gmodel_disk_ptraits_point<sp_trait<T>>(write, j, rnidx, a);
        break;
    case TraitKind::OPT:
        gmodel_disk_ptraits_point<op_trait<T>>(write, j, rnidx, a);
        break;
    case TraitKind::RHT:
        gmodel_disk_htraits_point<rh_trait<T>>(write, j, rnidx, a);
        break;
    case TraitKind::VHT:
        gmodel_disk_htraits_point<vh_trait<T>>(write, j, rnidx, a);
        break;
    case TraitKind::DHT:
        gmodel_disk_htraits_point<dh_trait<T>>(write, j, rnidx, a);
        break;
    }
}

} // namespace gbkfit
