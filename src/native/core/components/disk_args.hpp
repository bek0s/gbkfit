#pragma once

#include "core/components/grid_args.hpp"
#include "core/fixed_sums.hpp"

namespace gbkfit {

// A disk, as the smooth and Monte Carlo disk kernels take it (with the
// grid it is evaluated on and the outputs: see GridArgs). Plain data, so
// that it can be passed by value to a cuda kernel.
template<typename T>
struct DiskArgs
{
    // The radial nodes, and the geometry at each node, or a single value
    // if the disk is not loose (vsys, xpos, ypos) or tilted (posa, incl).
    // There is no vsys without velocity traits.
    bool loose = false;
    bool tilted = false;
    int nrnodes = 0;
    const T* rnodes = nullptr;
    const T* vsys = nullptr;
    const T* xpos = nullptr;
    const T* ypos = nullptr;
    const T* posa = nullptr;
    const T* incl = nullptr;
    // The azimuth of the line of nodes of each ring (degrees), measured
    // from the origin of its patterns: a point at the azimuth theta from
    // the line of nodes (see DiskPoint) is at theta + theta0 for the
    // traits. One value for each value of posa. Only a disk that is seen
    // from another side than that of its parameters has it (see Turn in
    // geometries.py). Without it, the patterns start at the line of nodes.
    const T* theta0 = nullptr;
    // With theta0, the inclination of each ring of its parameters
    // (degrees), if the disk has velocity traits along the line of sight:
    // this line is that of the parameters
    const T* incl0 = nullptr;
    // sin(posa), cos(posa), sin(incl) and cos(incl) of each value of posa
    // and incl, for the search of the rings through a point of a loose or
    // tilted disk (see ring_crossing), or through a voxel of a thick disk
    // that is loose or tilted or whose midplane is displaced (see
    // SmdiskVoxel), made once per evaluation
    const T* posa_incl_sincos = nullptr;
    // The bounds of that search (see ring_crossings_start), made once per
    // evaluation: the smallest |cos(incl)| of the nodes; the largest
    // distance of the centre of a node from that of the first, and between
    // the centres of two nodes in a row; the largest turn of the axis of
    // the rings between two nodes in a row (|d incl| + |d posa|, radians);
    // the largest height of the light above the plane of a ring (of its
    // height traits and its vertical distortions; 0 for a thin disk); and
    // a bound of the change of the height of a point above the midplane
    // of its ring per unit of depth along the line of sight (|area /
    // volume|, see gmodel_disk_jacobian; infinite if there is none), by
    // which a voxel of a thick disk skips the pieces of its line of sight
    // far from the light (see SmdiskVoxel::piece)
    const T* ring_bounds = nullptr;

    // Density (r), velocity (v) and dispersion (d) polar and height
    // traits, and vertical distortion (z) and selection (s) polar traits.
    // A height trait set has as many traits as its polar trait set, or
    // none (a thin disk). The velocity polar traits are speeds, each along
    // its direction (VPT_DIRECTION_*, see vp_disk_project). The dispersion
    // polar traits are isotropic, or each along its direction
    // (DPT_DIRECTION_*, see gmodel_disk_dispersion; none: all isotropic).
    TraitSet<T> rpt, rht, vpt, vht, dpt, dht, zpt, spt;
    const int* vpt_directions = nullptr;
    const int* dpt_directions = nullptr;

    // The polar traits of the coefficients of its line opacity, and the
    // line of each: its row in GridArgs::lines, or -1 if the line is not
    // evaluated. The coefficient of a line is the sum of its traits.
    TraitSet<T> opt;
    const int* opt_rows = nullptr;

    // The dispersion of the vertical equilibrium of the disk at each node,
    // if it has one: it adds to that of the dispersion traits in
    // quadrature, along every direction or along z only (deq_vertical)
    const T* deq = nullptr;
    bool deq_vertical = false;

    // The pressure support of the disk at each node, (R / rho) d(rho
    // sigma^2)/dR ((km/s)^2), if its fitted tangential velocity traits take
    // it: their speed v is sign(v) sqrt(max(0, v^2 + vpress)), the
    // circular velocity of the traits corrected for the pressure (see
    // gmodel_disk_tangential)
    const T* vpress = nullptr;
};

// The kinds of traits of a disk: the trait sets of DiskArgs
enum class TraitKind
{
    RPT, RHT, VPT, VHT, DPT, DHT, ZPT, SPT, OPT
};

// The evaluation of the traits of one kind of a disk at points of its
// plane, each trait apart (see gmodel_disk_traits_point): the (sub)nodes
// of the disk and its traits of that kind; the radius r of each point,
// and its azimuth theta (degrees) for polar traits or its height z above
// the midplane for height traits; and if project, the inclination
// (degrees) at which the velocity polar traits are projected on the line
// of sight, each by its direction (directions; otherwise their speeds).
// out gets the value of trait i at point j at i * npoints + j. The traits
// of a cone and of a spheroid are evaluated alike (their nodes and
// traits are those of a disk), at the points of the mid-surface of the
// walls of a cone: r the distance from its apex, and its planar
// coordinates r xy_scale (cos theta, sin theta), xy_scale the sine of the
// angle of its walls from its axis (1 for a disk or a spheroid).
template<typename T>
struct DiskTraitsArgs
{
    TraitKind kind = TraitKind::RPT;
    int nrnodes = 0;
    const T* rnodes = nullptr;
    TraitSet<T> traits;
    const int* directions = nullptr;
    int npoints = 0;
    const T* r = nullptr;
    const T* theta = nullptr;
    const T* z = nullptr;
    bool project = false;
    T incl = 0;
    T xy_scale = 1;
    T* out = nullptr;
};

// The sums that the clouds of a Monte Carlo disk add their light to, in
// fixed point (see FixedPlane), so that the outputs do not depend on the
// order in which the threads add: a plane for each output of GridArgs
// that the kernel writes (of its size; vvec_cmp of its three planes), and
// one for its fields (their j, the moments of the clouds, the light times
// the coefficient of each line, and the absolute light: see
// gmodel_mcdisk_write_voxel). The kernel then adds each plane to its
// output (see fixed_merge), and turns that of the fields into
// them (see gmodel_mcdisk_fields_moments). They share one flag (bad) of
// a term out of range (see fixed_add), which turns them all to NaN.
template<typename T>
struct CloudSums
{
    FixedPlane<T> image;
    FixedPlane<T> scube;
    FixedPlane<T> rdata;
    FixedPlane<T> rdata_cmp;
    FixedPlane<T> ordata;
    FixedPlane<T> ordata_cmp;
    FixedPlane<T> vdata_cmp;
    FixedPlane<T> ddata_cmp;
    FixedPlane<T> vdweight_cmp;
    FixedPlane<T> vvec_cmp;
    FixedPlane<T> fields;
    int* bad = nullptr;
};

// The extra arguments of the Monte Carlo disk kernel. The clouds are made
// in pools: one for each density trait with an analytical integral, and
// one for each ring of the others. The arguments are the seed of the
// random numbers, the number of clouds, and for each pool the cumulative
// number of clouds, the (signed) flux of each of its clouds but the last,
// and that of its last (of a count that follows the flux, the rest of
// the flux of the pool, so that a cloud fades in or out as the flux
// changes; see CloudDiskPlan); whether each density trait has an
// analytical integral; whether the first random numbers of the clouds
// of a pool are quasi-random (see RNG); and whether the light of each
// cloud is shared among the cells of the grid around it by linear
// weights along each axis (so that the model changes continuously as the
// clouds move), or goes all to its nearest cell; and the sums its clouds
// add to (see CloudSums).
template<typename T>
struct MCDiskArgs
{
    const T* cloud_flux = nullptr;
    const T* last_cloud_flux = nullptr;
    unsigned int seed = 0;
    bool quasi = false;
    bool linear = true;
    int nclouds = 0;
    const int* ncloudscsum = nullptr;
    int ncloudscsum_len = 0;
    const bool* has_analytical_integral = nullptr;
    CloudSums<T> sums;
};

} // namespace gbkfit
