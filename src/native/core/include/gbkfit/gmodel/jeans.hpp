#pragma once

#include <algorithm>
#include <cmath>

namespace gbkfit {

// The grid of the pressure of the Jeans equations of a spheroid with its
// velocity ellipsoid aligned with spheres: nlev levels ln r (lnr, from the
// centre out) by nth polar angles from 0 to pi / 2 (evenly spaced, of the
// step step), arrays of nlev * nth values (level after level): the density
// nu of its light (and its logarithm, -infinity where it is 0), r dPhi/dz
// (dphi_dz), the anisotropy beta and a = sin(theta) dbeta/dtheta + 2 beta
// cos(theta) (see jeans_spherical_pressure)
struct JeansSphericalGrid
{
    int nlev;
    int nth;
    double step;
    const double* lnr;
    const double* nu;
    const double* log_nu;
    const double* dphi_dz;
    const double* beta;
    const double* a;
};

// The value of a grid at the fraction t of the way from the level k to
// k + 1 and the angle theta: bilinear
inline double
jeans_grid_at(const JeansSphericalGrid& g, const double* values,
              int k, double t, double theta)
{
    const double p = std::clamp(theta / g.step, 0.0, double(g.nth - 1));
    const int i = std::min(int(p), g.nth - 2);
    const double w = p - i;
    const double* low = values + k * g.nth + i;
    const double* high = low + g.nth;
    return (1 - t) * ((1 - w) * low[0] + w * low[1])
            + t * ((1 - w) * high[0] + w * high[1]);
}

// The density nu of a grid at the fraction t of the way from the level k
// to k + 1 and the angle theta: bilinear in ln nu where nu is above 0 at
// the four points around (it falls by orders of magnitude), else in nu
inline double
jeans_grid_nu_at(const JeansSphericalGrid& g, int k, double t, double theta)
{
    const double p = std::clamp(theta / g.step, 0.0, double(g.nth - 1));
    const int i = std::min(int(p), g.nth - 2);
    const double* low = g.nu + k * g.nth + i;
    const double* high = low + g.nth;
    if (low[0] > 0 && low[1] > 0 && high[0] > 0 && high[1] > 0)
        return std::exp(jeans_grid_at(g, g.log_nu, k, t, theta));
    return jeans_grid_at(g, g.nu, k, t, theta);
}

// The pressure P = nu <v_r^2> of the Jeans equations of a spheroid with
// its velocity ellipsoid aligned with spheres (Cappellari 2026 eq 7) on a
// grid (see JeansSphericalGrid), into pressure (nlev * nth values): along
// the characteristics, d ln r / ds = -cos(theta), dtheta/ds = (1 - beta)
// sin(theta), on which dP/ds = nu r dPhi/dz + a P; inward from 0 at the
// last level. From each point of a level, its characteristic back to the
// level beyond, in substeps steps of ln r, each at the beta of its
// midpoint (of the beta of the step before), on which sin(theta) e^((1 -
// beta) ln r) holds, its length ds = d ln tan(theta / 2) / (1 - beta) (d
// ln r on the axis), and the source and a P by the trapezoid rule in s;
// at the end of its characteristic on the level beyond, nu (see
// jeans_grid_nu_at) times <v_r^2> = P / nu, linear (it changes little);
// 0 where there is no light. The characteristics hold beta, not P: all
// at once (on several threads), then the pressure level by level.
// Scratch holds 3 * (nlev - 1) * nth values.
inline void
jeans_spherical_pressure(
        const JeansSphericalGrid& g, int substeps, double* scratch,
        double* pressure)
{
    const int nth = g.nth;
    const int npoints = (g.nlev - 1) * nth;
    double* ends = scratch;
    double* factors = scratch + npoints;
    double* added = scratch + 2 * npoints;
    #pragma omp parallel for schedule(static)
    for (int index = 0; index < npoints; ++index)
    {
        const int k = index / nth;
        const int j = index % nth;
        const double dx = (g.lnr[k + 1] - g.lnr[k]) / substeps;
        // (sin(theta), its logarithm, and ln tan(theta / 2) = ln
        // sin(theta) - ln(1 + cos(theta)) along the characteristic, and
        // the factor e^(int a ds) of the way so far)
        double theta = j * g.step;
        double sine = std::sin(theta);
        double logsin = std::log(sine);
        double lntan = logsin - std::log1p(std::cos(theta));
        double carried = 1;
        double gathered = 0;
        double source = g.nu[index] * g.dphi_dz[index];
        double a_old = g.a[index];
        double b_old = g.beta[index];
        for (int n = 0; n < substeps; ++n)
        {
            const double tm = (n + 0.5) / substeps;
            const double t1 = (n + 1.0) / substeps;
            const double half = std::asin(
                    sine * std::exp(-(1 - b_old) * dx / 2));
            const double bm = jeans_grid_at(g, g.beta, k, tm, half);
            const double decay = (1 - bm) * dx;
            sine *= std::exp(-decay);
            logsin -= decay;
            const double theta_new = std::asin(sine);
            const double lntan_new = logsin - std::log1p(
                    std::sqrt(std::max(1 - sine * sine, 0.0)));
            const double ds = theta > 1e-9
                    ? (lntan - lntan_new) / (1 - bm) : dx;
            const double source_new = jeans_grid_nu_at(g, k, t1, theta_new)
                    * jeans_grid_at(g, g.dphi_dz, k, t1, theta_new);
            const double a_new = jeans_grid_at(g, g.a, k, t1, theta_new);
            const double carried_new = carried
                    * std::exp((a_old + a_new) / 2 * ds);
            gathered += (source * carried + source_new * carried_new) / 2
                    * ds;
            theta = theta_new;
            lntan = lntan_new;
            carried = carried_new;
            source = source_new;
            a_old = a_new;
            b_old = bm;
        }
        const double nu = g.nu[index];
        ends[index] = theta;
        factors[index] = nu > 0
                ? carried * jeans_grid_nu_at(g, k, 1.0, theta) / nu : 0.0;
        added[index] = nu > 0 ? gathered / nu : 0.0;
    }
    // <v_r^2> level by level inward, then the pressure
    double* speed = pressure;
    std::fill(speed + npoints, speed + npoints + nth, 0.0);
    for (int k = g.nlev - 2; k >= 0; --k)
    {
        const double* beyond = speed + (k + 1) * nth;
        for (int j = 0; j < nth; ++j)
        {
            const int index = k * nth + j;
            const double p = std::clamp(
                    ends[index] / g.step, 0.0, double(nth - 1));
            const int i = std::min(int(p), nth - 2);
            const double w = p - i;
            speed[index] = factors[index]
                    * ((1 - w) * beyond[i] + w * beyond[i + 1])
                    + added[index];
        }
    }
    for (int index = 0; index < g.nlev * nth; ++index)
        pressure[index] *= g.nu[index];
}

} // namespace gbkfit
