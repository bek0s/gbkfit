#pragma once

#include "core/components/grid_args.hpp"
#include "core/components/light_profile.hpp"

namespace gbkfit {

// A bar, thin or thick, as the smooth bar kernel takes it (with the grid
// it is evaluated on and the outputs: see GridArgs). Its frame has the
// centre at its origin, x along the bar, y across it in the plane of its
// galaxy, and z the height above the plane. Plain data, so that it can be
// passed by value to a cuda kernel.
template<typename T>
struct BarArgs
{
    // The centre on the sky, and the systemic velocity (with kinematics
    // only): one value each
    const T* xpos = nullptr;
    const T* ypos = nullptr;
    const T* vsys = nullptr;
    // The turn of the sky to its frame (3 by 3, row by row): row i is its
    // axis i as a vector of the sky (x, y and the line of sight, away from
    // the viewer)
    const T* frame = nullptr;

    // Its shape: the radius of the point (x, y) of its plane is s =
    // (|x|^c + |y / p|^c)^(1 / c), of the width p of the bar over its
    // length, and c = 2 for an oval; the height q of a thick bar over its
    // length (none for a thin one, whose light is in its plane); how far
    // its outline reaches from the centre over its radius s (the corners of
    // a boxy one: more than 1). One value each.
    const T* width = nullptr;
    const T* height = nullptr;
    const T* corners = nullptr;
    const T* reach = nullptr;

    // Its light profile, of the radius s and the height z: of one term, of
    // its density (of the axis ratio q), or, of a thin bar and for the
    // projection of an oval (see projected), of the surface density of the
    // profile seen face-on
    LightProfileArgs<T> profile;

    // Its kinematics (optional): the pattern speed, that of its turn as a
    // whole around the z axis (km/s per arcsec, one value), and on radial
    // nodes, from 0 to rmax at least, the velocity (v) polar traits of s
    // with height traits of |z|, one for each, the speed of the stars along
    // the curves of a constant s where they cross the short axis of the
    // bar, and the dispersion (d) polar traits of the radius sqrt(s^2 +
    // z^2) and the azimuth from the long axis (their height traits are
    // those of the factor one), each along an axis of the bar
    // (DPT_DIRECTION_ALONG, ACROSS and VER), or all isotropic without
    // dpt_directions. The stars at a point move with a Gaussian
    // distribution of velocities, of the mean velocity
    //     Omega (-y, x) + V p (-ds/dy, ds/dx)
    // in the plane, and the dispersion of the ellipsoid along the axes.
    const T* pattern = nullptr;
    int nrnodes = 0;
    const T* rnodes = nullptr;
    TraitSet<T> vpt, vht, dpt, dht;
    const int* dpt_directions = nullptr;
    // The polar traits of the coefficients of its line opacity (optional),
    // on its radial nodes, of the radius and the azimuth of its dispersion
    // traits, and the line of each (see DiskArgs::opt)
    TraitSet<T> opt;
    const int* opt_rows = nullptr;

    // Whether it is evaluated on a grid without a depth axis: a thick bar as
    // its projection on the sky, or else on the voxels of the grid. On a
    // grid with a depth axis, its light is within the sphere of radius rmax
    // around its centre (see LightProfileArgs::rmax).
    bool projected = false;
};

} // namespace gbkfit
