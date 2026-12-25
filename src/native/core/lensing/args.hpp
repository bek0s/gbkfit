#pragma once

namespace gbkfit {

// The most terms of the vertical structure of a thick layer (see
// LensHeights), whose tops cut the rule of its height
constexpr int LENS_HEIGHT_TERMS = 8;

// The fewest nodes of the quadrature of the height of a thick layer at a
// point (see lens_height_rule)
constexpr int LENS_HEIGHT_FEWEST = 3;

// The Gauss-Legendre rules of 1 to n nodes over [-1, 1] (see
// _layers.gauss_legendre): those of the rule of m nodes at the offset m
// (m - 1) / 2 of nodes and weights
template<typename T>
struct LensGauss
{
    int n = 0;
    const T* nodes = nullptr;
    const T* weights = nullptr;
};

// The vertical structure of a thick layer (see sky.HeightProfile): of
// each of its nterms terms at each of its nknots knots (radii in its
// plane, kpc), the pdf of the height (1/kpc) at ntable heights evenly
// from 0 to the top of the term, cubic between them (as lens_table, of
// the values) and 0 beyond, and the share of the term; of each term, its
// top and its scale height (kpc). Its shape at a knot is the sum over its
// terms of their shares times their pdfs, linear in the radius between
// the knots and held beyond the first and the last. Of a thin layer,
// nterms is 0. The Gauss-Legendre rules of the quadratures of its height
// (see lens_height_rule) and of its sheets near their line (see
// lens_elliptical_slice), of a thin layer too.
template<typename T>
struct LensHeights
{
    int nterms = 0, nknots = 0;
    const T* knots = nullptr;
    const T* shares = nullptr;
    int ntable = 0;
    const T* tables = nullptr;
    const T* tops = nullptr;
    const T* scales = nullptr;
    LensGauss<T> gauss;
};

// An elliptical layer (see _layers._elliptical): its frame (the sine and
// cosine of the position angle of its major axis, its axis ratio q and
// sigma1), its centre, the normal of its plane, the table of the surface
// density in its plane (n values of the logarithm at the radii exp(start
// + k step)), the nodes of the quadrature of its sheets (see LensNodes)
// and its vertical structure (none, thin)
template<typename T>
struct LensEllipse
{
    T sin_p, cos_p, q, sigma1;
    T cx, cy, nx, ny;
    int n;
    T start, step;
    const T* table;
    int nnodes;
    const T* nodes;
    LensHeights<T> heights;
};

// Bands of rings (see _layers._bands): of each of nbands, its centre
// (centres, (nbands, 2)), its frame (frames, (nbands, 5): the sine and
// cosine of the position angle of its major axis, its axis ratio q and
// its inner and outer semi-major axes), the normal of its plane (normals,
// (nbands, 2)) and the coefficients of q Sigma_sky(a) (coefficients,
// (nbands, 2, 3)); thin, of the first row, and thick (of their vertical
// structure, see LensHeights), of the sum of the rows times the shapes at
// the knots of their indices (knots, (nbands, 2))
template<typename T>
struct LensBands
{
    int nbands;
    const T* centres;
    const T* frames;
    const T* normals;
    const T* coefficients;
    const int* knots;
    LensHeights<T> heights;
};

} // namespace gbkfit
