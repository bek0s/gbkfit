#pragma once

// Sums over the traits of a set

#include <cmath>

#include "core/components/grid_args.hpp"
#include "core/traits/selection.hpp"

namespace gbkfit {

// Evaluate the ntraits traits of a set with Fun (a polar or a height
// trait function, see rp_trait and rh_trait) one at a time, and pass the
// index and the value of each to visit(i, value): no array holds their
// values, so that the kernels keep none on their stack, whatever
// TRAIT_NUM_MAX (on a GPU, it would take registers or local memory)
template<auto Fun, typename T, typename VisitT, typename ...Ts>
constexpr void
traits_each(
        VisitT visit,
        int ntraits, const int* uids,
        const T* cvalues, const int* ccounts,
        const T* pvalues, const int* pcounts,
        int rnidx, const T* rnodes, int nrnodes,
        Ts ...args)
{
    for (int i = 0; i < ntraits; ++i)
    {
        T value = 0;
        Fun(value, uids[i], cvalues, pvalues, rnidx, rnodes, nrnodes, args...);
        visit(i, value);
        cvalues += ccounts[i];
        pvalues += pcounts[i];
    }
}

// Whether every selection trait of the set spt keeps the point (x, y, r,
// theta) of the plane of a component, in the ring rnidx (a point is kept
// only if every trait selects it)
template<typename T> constexpr bool
gmodel_selected(
        const TraitSet<T>& spt,
        int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta)
{
    // (plain loops in the kernels, not traits_each: on a GPU, the locals
    // that a lambda captures by reference can go to local memory)
    const T* cvalues = spt.cvalues;
    const T* pvalues = spt.pvalues;
    for (int i = 0; i < spt.n; ++i)
    {
        T value = 0;
        sp_trait<T>(
                value, spt.uids[i], cvalues, pvalues, rnidx, rnodes, nrnodes,
                x, y, r, theta);
        if (!value)
            return false;
        cvalues += spt.ccounts[i];
        pvalues += spt.pcounts[i];
    }
    return true;
}

// The sum of the polar traits of the set pt at the point (x, y, r, theta)
// of the plane of a component, in the ring rnidx (e.g. the displacement
// of the vertical distortion traits)
template<auto PTraitFunT, typename T> constexpr T
gmodel_ptraits_sum(
        const TraitSet<T>& pt,
        int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta)
{
    const T* cvalues = pt.cvalues;
    const T* pvalues = pt.pvalues;
    T sum = 0;
    for (int i = 0; i < pt.n; ++i)
    {
        T value = 0;
        PTraitFunT(
                value, pt.uids[i], cvalues, pvalues, rnidx, rnodes, nrnodes,
                x, y, r, theta);
        sum += value;
        cvalues += pt.ccounts[i];
        pvalues += pt.pcounts[i];
    }
    return sum;
}

// Each polar trait i of the set pt and its height trait of the set ht
// (one for each, or none: a thin component), passed to
// fn(i, pconsts, pparams, hconsts, hparams) one at a time, of their
// constants and parameters (those of the height trait null without
// height traits)
template<typename T, typename F> constexpr void
gmodel_traits_pairs(const TraitSet<T>& pt, const TraitSet<T>& ht, F fn)
{
    const T* pcvalues = pt.cvalues;
    const T* ppvalues = pt.pvalues;
    const T* hcvalues = ht.cvalues;
    const T* hpvalues = ht.pvalues;
    for (int i = 0; i < pt.n; ++i)
    {
        fn(i, pcvalues, ppvalues, hcvalues, hpvalues);
        pcvalues += pt.ccounts[i];
        ppvalues += pt.pcounts[i];
        if (ht.uids)
        {
            hcvalues += ht.ccounts[i];
            hpvalues += ht.pcounts[i];
        }
    }
}

// Each polar trait of the set pt at the point (x, y, r, theta) of the
// plane of a component, in the ring rnidx, times its height trait of the
// set ht at the height |h| (or alone without height traits: a thin
// component), passed to visit(i, value) one at a time (no array of their
// values, see traits_each). project(i, value) transforms the value of
// polar trait i first (e.g. the speed of a velocity trait onto the line
// of sight; see vp_disk_project).
template<auto PTraitFunT, auto HTraitFunT, typename T, typename VisitT,
         typename ProjectT>
constexpr void
gmodel_traits_each(
        VisitT visit, const TraitSet<T>& pt, const TraitSet<T>& ht,
        int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta, T h, ProjectT project)
{
    gmodel_traits_pairs(pt, ht, [&](
            int i, const T* pconsts, const T* pparams, const T* hconsts,
            const T* hparams) {
        T value = 0;
        PTraitFunT(
                value, pt.uids[i], pconsts, pparams, rnidx, rnodes, nrnodes,
                x, y, r, theta);
        value = project(i, value);
        if (ht.uids)
        {
            T hvalue = 0;
            HTraitFunT(
                    hvalue, ht.uids[i], hconsts, hparams, rnidx, rnodes,
                    nrnodes, r, std::abs(h));
            value *= hvalue;
        }
        visit(i, value);
    });
}

// The sum of the traits of gmodel_traits_each
template<auto PTraitFunT, auto HTraitFunT, typename T, typename ProjectT>
constexpr T
gmodel_traits_sum(
        const TraitSet<T>& pt, const TraitSet<T>& ht,
        int rnidx, const T* rnodes, int nrnodes,
        T x, T y, T r, T theta, T h, ProjectT project)
{
    T sum = 0;
    gmodel_traits_each<PTraitFunT, HTraitFunT>(
            [&](int, T value) { sum += value; },
            pt, ht, rnidx, rnodes, nrnodes, x, y, r, theta, h, project);
    return sum;
}

} // namespace gbkfit
