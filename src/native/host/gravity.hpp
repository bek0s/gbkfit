#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace gbkfit {

// The density of a sphere as a table (the DensityTable of Python): ln(rho)
// is a cubic of ln(r) on each of size steps of ln(r), of the width step,
// from start on; the four coefficients of each, of the powers 3 to 0 of
// ln(r) minus the start of the step. Below the table, the density is a
// power law of the slope; beyond it, it is 0
struct DensityTable
{
    int size;
    double start;
    double step;
    double slope;
    const double* coefs;

    double
    at(double log_r) const
    {
        const double x = log_r - start;
        if (x > size * step)
            return 0;
        // (written so that a NaN gives NaN, not an index)
        if (!(x >= 0))
            return std::exp(coefs[3] + slope * x);
        const int i = std::min(int(x / step), size - 1);
        const double t = x - i * step;
        const double* c = coefs + 4 * i;
        return std::exp(((c[0] * t + c[1]) * t + c[2]) * t + c[3]);
    }
};

// The integrals of the forces of a flattened spheroid of the axis ratio q
// (see ShapeFlattened of Python) at npoints points (R, z), but the centre:
// with x = sin(phi) and s = 1 - (1 - q^2) x^2, those over phi of rho(m) x^2
// cos(phi) times s^(-1/2) (into out_R) and s^(-3/2) (into out_z), m^2 = x^2
// (R^2 + z^2 / s), at the nnodes nodes phi of a quadrature of the weights
inline void
flattened_integrals(
        const DensityTable& density, double q,
        int nnodes, const double* phi, const double* weights,
        int npoints, const double* R, const double* z,
        double* out_R, double* out_z)
{
    // What the nodes have in common for all points
    struct Node { double x2, inverse_s, weight; };
    std::vector<Node> nodes(nnodes);
    for (int i = 0; i < nnodes; ++i)
    {
        const double sine = std::sin(phi[i]);
        const double cosine = std::cos(phi[i]);
        const double x2 = sine * sine;
        const double s = cosine * cosine + q * q * x2;
        nodes[i] = {x2, 1 / s, weights[i] * x2 * cosine / std::sqrt(s)};
    }
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < npoints; ++j)
    {
        const double R2 = R[j] * R[j];
        const double z2 = z[j] * z[j];
        double sum_R = 0;
        double sum_z = 0;
        for (const Node& node : nodes)
        {
            const double m2 = node.x2 * (R2 + z2 * node.inverse_s);
            const double term = density.at(std::log(m2) / 2) * node.weight;
            sum_R += term;
            sum_z += term * node.inverse_s;
        }
        out_R[j] = sum_R;
        out_z[j] = sum_z;
    }
}

} // namespace gbkfit
