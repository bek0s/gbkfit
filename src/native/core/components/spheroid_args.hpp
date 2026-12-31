#pragma once

#include "core/components/grid_args.hpp"

namespace gbkfit {

// A spheroid, as the smooth spheroid kernel takes it (with the grid it is
// evaluated on and the outputs: see GridArgs). Its frame is that of a
// thick disk whose spin axis is the axis of the spheroid: the centre at
// its origin, R the distance from the axis and z the height along it.
// Plain data, so that it can be passed by value to a cuda kernel.
template<typename T>
struct SpheroidArgs
{
    // The geometry: one value each (vsys with kinematics only)
    const T* xpos = nullptr;
    const T* ypos = nullptr;
    const T* posa = nullptr;
    const T* incl = nullptr;
    const T* vsys = nullptr;
    // The azimuth of its line of nodes, if it is seen from another side
    // (see DiskArgs::theta0). Only its traits depend on the azimuth.
    const T* theta0 = nullptr;

    // The radius (arcsec) of the sphere around the centre that holds the
    // density (see terms)
    T rmax = 0;

    // The density: the sum of nterms terms, term k of the amplitude a,
    // the scale s and the axis ratio q in terms[3k], terms[3k + 1] and
    // terms[3k + 2] (its height over its width): a f(m / s), m^2 = R^2 +
    // z^2 / q^2, up to m = rmax / max(1, q), the largest spheroid of its
    // shape in the sphere of radius rmax. f(u) = exp(T(ln u) - c u^p),
    // with c and p in function[0] and function[1], and T the table (see
    // table), or 0 without one: e.g. a Gaussian, exp(-u^2 / 2), of c =
    // 1/2 and p = 2.
    int nterms = 0;
    const T* terms = nullptr;
    const T* function = nullptr;

    // The table T (optional): at ln u = table_range[0] + i *
    // table_range[1] for i in [0, ntable), linear in between; below its
    // first point, along the slope table_range[2] (a power law of u), and
    // beyond its last one, -infinity (f is 0). Its projection takes it only
    // with projected_table (see projected).
    bool projected_table = false;
    int ntable = 0;
    const T* table = nullptr;
    const T* table_range = nullptr;

    // Or its pieces (optional; with them, its one term is of the scale 1,
    // and its function is not used): the face-on surface density S(R) of
    // a sphere in npieces pieces, piece k from the radius pieces[6k] to
    // pieces[6k + 1] (from 0, one after the other), on which S is the
    // cubic pieces[6k + 2] t^3 + pieces[6k + 3] t^2 + pieces[6k + 4] t +
    // pieces[6k + 5] of t = R - pieces[6k], and 0 beyond the last piece.
    // f is then the density of the sphere, the exact Abel deprojection of
    // S (see gmodel_spheroid_pieces_density), and seen on the sky, S
    int npieces = 0;
    const T* pieces = nullptr;

    // Its kinematics (optional): the tables of its Jeans equations, of
    // a velocity ellipsoid aligned with cylinders, at the radii R =
    // exp(jeans_range[0] + i jeans_range[1]) and the heights |z| =
    // exp(jeans_range[2] + j jeans_range[3]) (arcsec) for i in [0,
    // jeans_nr) and j in [0, jeans_nz): <v_phi>, sigma_R, sigma_phi and
    // sigma_z (km/s); or aligned with spheres (jeans_spherical), at the
    // spherical radii r = exp(jeans_range[0] + i jeans_range[1])
    // (arcsec) and the polar angles from the axis jeans_range[2] + j
    // jeans_range[3] (radians, to pi / 2, mirrored below the midplane):
    // <v_phi>, sigma_r, sigma_phi and sigma_theta. One plane after the
    // other (jeans[(p jeans_nr + i) jeans_nz + j] of plane p),
    // bilinear, and at the nearest point of the tables beyond them.
    // Each point moves with a Gaussian distribution of velocities, of
    // the mean vsys + <v_phi> cos(theta) sin(incl) and the dispersion
    // of the velocity ellipsoid on the line of sight (see
    // gmodel_ellipsoid_dispersion and
    // gmodel_spherical_ellipsoid_dispersion).
    int jeans_nr = 0;
    int jeans_nz = 0;
    bool jeans_spherical = false;
    const T* jeans = nullptr;
    const T* jeans_range = nullptr;

    // Or its kinematics of traits (optional): on radial nodes, from 0 to
    // rmax at least (radii on its midplane), the velocity (v) polar traits
    // of R and the azimuth theta with height traits of |z|, one for each
    // (cylinders, as those of a thick disk, see DiskArgs), and the
    // dispersion (d) polar traits of the spherical radius r and theta
    // (spheres; their height traits are those of the factor one). The
    // velocity polar traits are speeds, each along its direction
    // (VPT_DIRECTION_TAN, see vp_disk_project); the dispersion polar
    // traits each along its direction (DPT_DIRECTION_*: along r, theta and
    // the polar angle, those of the cylinder at the midplane), or all
    // isotropic without dpt_directions. Each point moves with a Gaussian
    // distribution of velocities, of the mean vsys plus the sum of the
    // velocity traits on the line of sight, and the dispersion of the
    // velocity ellipsoid aligned with spheres of the sums of the
    // dispersion traits along each direction (see
    // gmodel_spherical_ellipsoid_dispersion), or the absolute value of
    // their sum when they are all isotropic.
    int nrnodes = 0;
    const T* rnodes = nullptr;
    TraitSet<T> vpt, vht, dpt, dht;
    const int* vpt_directions = nullptr;
    const int* dpt_directions = nullptr;
    // The polar traits of the coefficients of its line opacity (optional),
    // on its radial nodes, of the spherical radius r and the azimuth theta
    // (spheres, as the dispersion traits), and the line of each: its row in
    // GridArgs::lines, or -1 if the line is not evaluated (see
    // DiskArgs::opt)
    TraitSet<T> opt;
    const int* opt_rows = nullptr;

    // Whether it is evaluated as its projection on the sky, on a grid
    // without a depth axis, of the surface density of the sum of its
    // terms, each a f(m / s), m^2 = x^2 + y^2 / q^2 (x along the major axis
    // of the projection, y along its minor axis; q is that of the
    // projection), without a table (unless projected_table; or S of its
    // pieces) and to any radius; or else on the voxels of a grid with a
    // depth axis
    bool projected = false;
};

// Whether the stars of a spheroid move: it has kinematics, of the Jeans
// tables or of traits (see SpheroidArgs::jeans and SpheroidArgs::vpt)
template<typename T> constexpr bool
gmodel_spheroid_moves(const SpheroidArgs<T>& a)
{
    return a.jeans || a.vpt.uids;
}

} // namespace gbkfit
