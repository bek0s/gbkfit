#pragma once

#include <cmath>
#include <limits>

namespace gbkfit {

template<typename T> struct RNG;

template<typename T>
constexpr T PI = T{3.14159265358979323846};

template<typename T>
constexpr T DEG_TO_RAD = PI<T> / 180;

template<typename T>
constexpr T RAD_TO_DEG = 180 / PI<T>;

template<typename T> constexpr T
deg_to_rad(T deg)
{
    return deg * DEG_TO_RAD<T>;
}

template<typename T> constexpr T
rad_to_deg(T rad)
{
    return rad * RAD_TO_DEG<T>;
}

// The angle (radians) in [-pi, pi]: off by the nearest whole number of
// turns (no loop: an angle that is not finite gives NaN)
template<typename T> constexpr T
wrap_angle(T angle)
{
    return angle - 2 * PI<T> * std::rint(angle / (2 * PI<T>));
}

template <typename T> constexpr int
sign(T x)
{
    return (T{0} < x) - (x < T{0});
}

// x to the power n >= 0, by multiplication: std::pow computes an
// integer power of a float in double precision, which is slow on gpus
template<typename T> constexpr T
ipow(T x, int n)
{
    T result = 1;
    for (int i = 0; i < n; ++i)
        result *= x;
    return result;
}

template<typename T> constexpr void
transform_lh_rotate_x(T& out_y, T& out_z, T y, T z, T theta)
{
    T sintheta = std::sin(theta);
    T costheta = std::cos(theta);
    out_y =   y * costheta + z * sintheta;
    out_z = - y * sintheta + z * costheta;
}

template<typename T> constexpr void
transform_lh_rotate_y(T& out_x, T& out_z, T x, T z, T theta)
{
    T sintheta = std::sin(theta);
    T costheta = std::cos(theta);
    out_x = x * costheta - z * sintheta;
    out_z = x * sintheta + z * costheta;
}

template<typename T> constexpr void
transform_lh_rotate_z(T& out_x, T& out_y, T x, T y, T theta)
{
    T sintheta = std::sin(theta);
    T costheta = std::cos(theta);
//  out_x = + x * costheta + y * sintheta;
//  out_y = - x * sintheta + y * costheta;
    out_x = - x * sintheta + y * costheta;
    out_y = - x * costheta - y * sintheta;
}

template<typename T> constexpr void
transform_rh_rotate_x(T& out_y, T& out_z, T y, T z, T theta)
{
    T sintheta = std::sin(theta);
    T costheta = std::cos(theta);
    out_y = y * costheta - z * sintheta;
    out_z = y * sintheta + z * costheta;
}

template<typename T> constexpr void
transform_rh_rotate_y(T& out_x, T& out_z, T x, T z, T theta)
{
    T sintheta = std::sin(theta);
    T costheta = std::cos(theta);
    out_x =   x * costheta + z * sintheta;
    out_z = - x * sintheta + z * costheta;
}

template<typename T> constexpr void
transform_rh_rotate_z(T& out_x, T& out_y, T x, T y, T theta)
{
    T sintheta = std::sin(theta);
    T costheta = std::cos(theta);
    out_x = x * costheta - y * sintheta;
    out_y = x * sintheta + y * costheta;
}

template<auto FUN, typename T, typename ...Ts> constexpr T
_trunc_1d_fun(T xmin, T xmax, T x, Ts ...args)
{
    return x >= xmin && x <= xmax
            ? FUN(x, args...)
            : 0;
}

// The least share of a distribution that a truncation keeps (see
// _trunc_1d_pdf)
template<typename T>
constexpr T TRUNC_MASS_MIN = T{1e-3};

// A distribution truncated to [xmin, xmax] and renormalised there; one
// whose range holds less than TRUNC_MASS_MIN of it is none (e.g. a
// vertical profile far wider than the heights it is truncated to): its
// density is 0, and its random numbers are NaN
template<auto PDF, auto CDF, typename T, typename ...Ts> constexpr T
_trunc_1d_pdf(T xmin, T xmax, T x, Ts ...args)
{
    const T mass = CDF(xmax, args...) - CDF(xmin, args...);
    return x >= xmin && x <= xmax && mass >= TRUNC_MASS_MIN<T>
            ? PDF(x, args...) / mass
            : 0;
}

// The nodes of the Gauss-Legendre rule of 8 nodes over [a, b] (see
// gauss_legendre_8) in pairs, from the middle out: fn(x0, x1, weight) of
// each pair x0 < x1, of the weight of each over [-1, 1]
template<typename T, typename F> constexpr void
gauss_legendre_8_pairs(T a, T b, const F& fn)
{
    // (the nodes over [-1, 1], +-x[i])
    const T x[4] = {
        T(0.1834346424956498), T(0.5255324099163290),
        T(0.7966664774136267), T(0.9602898564975363)};
    const T w[4] = {
        T(0.3626837833783620), T(0.3137066458778873),
        T(0.2223810344533745), T(0.1012285362903763)};
    const T mid = (a + b) / 2;
    const T half = (b - a) / 2;
    for (int i = 0; i < 4; ++i)
        fn(mid - half * x[i], mid + half * x[i], w[i]);
}

// The integral of f over [a, b] by the Gauss-Legendre rule of 8 nodes
// (exact for polynomials of degree 15 or less)
template<typename T, typename F> constexpr T
gauss_legendre_8(T a, T b, const F& f)
{
    T sum = 0;
    gauss_legendre_8_pairs(a, b, [&](T x0, T x1, T weight) {
        sum += weight * (f(x0) + f(x1));
    });
    return (b - a) / 2 * sum;
}

// The CDF of a distribution symmetric about b, of TAIL(u, args...), its
// probability beyond the distance u >= 0 from b on one side: precise
// below b, where it is TAIL (1 - TAIL is not, where TAIL is small)
template<auto TAIL, typename T, typename ...Ts> constexpr T
_symmetric_1d_cdf(T x, T b, Ts ...args)
{
    return x < b ? TAIL(b - x, args...) : 1 - TAIL(x - b, args...);
}

// A distribution over an interval [x - w, x + w] (see _trunc_1d_window):
// its mean there, and the offset of its centroid there from x
template<typename T>
struct Window1d
{
    T mean = 0;
    T offset = 0;
};

// The factor by which the pdf of a distribution changes over a stretch of
// an interval at or above which _window_1d takes the probability there
// from the tails of the distribution, not by integrating its pdf
template<typename T>
constexpr T WINDOW_TAIL_RATIO = T{4};

// A distribution of the centre b, symmetric about b and monotonic on each
// side, of the probability mass within [xmin, xmax] (none beyond), over the
// interval [x - w, x + w] (w > 0): its mean there (its probability there
// over the width of the interval), and the offset of its centroid there
// from x (its first moment about x there over its probability; kept within
// the interval, which it leaves only by rounding, where the probability
// there is tiny).
//
// Each stretch of the interval on one side of b and within [xmin, xmax],
// from x + u0 to x + u1, adds its probability and its first moment about x
// to share and moment, by one of two functions of (u0, u1, share, moment):
// - flat, where the pdf, pdf(u) at x + u, changes by less than
//   WINDOW_TAIL_RATIO over it: from its integral, at the distances from x.
//   That is precise to the rounding of floats, as differences of the CDF
//   are not there (they keep only the digits in which the CDF at the two
//   ends differs, and the moment about x fewer still).
// - steep, elsewhere: from the tails beyond the ends of the stretch. That
//   is precise there, as its probability is no small part of the tail
//   beyond its nearer end.
//
// An interval whose densest point, the nearest to b, has a pdf below the
// rounding of the pdf at b (machine epsilon times it) is dark, of the mean
// 0: the light of a layer there is below the rounding of that of its
// densest part (most voxels of a thick disk, which then write nothing).
template<typename T, typename P, typename F, typename S>
constexpr Window1d<T>
_window_1d(
        T xmin, T xmax, T x, T w, T b, T mass,
        const P& pdf, const F& flat, const S& steep)
{
    Window1d<T> window;
    const T lo = std::max(-w, xmin - x);
    const T hi = std::min(w, xmax - x);
    if (!(hi > lo))
        return window;
    const T centre = b - x;
    const T densest = std::min(std::max(centre, lo), hi);
    if (pdf(densest) < std::numeric_limits<T>::epsilon() * pdf(centre))
        return window;
    T share = 0, moment = 0;
    const auto stretch = [&](T u0, T u1) {
        const T f0 = pdf(u0), f1 = pdf(u1);
        if (std::max(f0, f1) < WINDOW_TAIL_RATIO<T> * std::min(f0, f1))
            flat(u0, u1, share, moment);
        else
            steep(u0, u1, share, moment);
    };
    if (lo < centre && centre < hi) {
        stretch(lo, centre);
        stretch(centre, hi);
    } else {
        stretch(lo, hi);
    }
    window.mean = share / mass / (2 * w);
    if (share > 0)
        window.offset = std::min(std::max(moment / share, lo), hi);
    return window;
}

// A distribution of the centre b truncated to [xmin, xmax] (see
// _trunc_1d_pdf), symmetric about b and monotonic on each side, over the
// interval [x - w, x + w] (see _window_1d), exact whatever the width (e.g.
// of a profile far narrower than the interval). Of a stretch over which
// its pdf changes little, by the Gauss-Legendre rule of 8 nodes of its pdf
// (see gauss_legendre_8_pairs): to the rounding of floats, of a pdf smooth
// there (that of a generalised Gaussian of a shape under 1 has a cusp at
// b: to about 1e-4 of a stretch from there). Of another, from TAIL, its
// probability beyond a distance from b on one side (see
// _symmetric_1d_cdf), and MOMENT, an antiderivative of (x - b) times its
// pdf, each precise in its tails. For w = 0, its pdf at x and no offset.
template<auto PDF, auto TAIL, auto MOMENT, typename T, typename ...Ts>
constexpr Window1d<T>
_trunc_1d_window(T xmin, T xmax, T x, T w, T b, Ts ...args)
{
    Window1d<T> window;
    const T mass = _symmetric_1d_cdf<TAIL>(xmax, b, args...)
            - _symmetric_1d_cdf<TAIL>(xmin, b, args...);
    if (!(mass >= TRUNC_MASS_MIN<T>))
        return window;
    if (!(w > 0)) {
        if (x >= xmin && x <= xmax)
            window.mean = PDF(x, b, args...) / mass;
        return window;
    }
    const auto pdf = [&](T u) { return PDF(x + u, b, args...); };
    const auto flat = [&](T u0, T u1, T& share, T& moment) {
        T sum = 0, sum_u = 0;
        gauss_legendre_8_pairs(u0, u1, [&](T v0, T v1, T weight) {
            const T f0 = pdf(v0), f1 = pdf(v1);
            sum += weight * (f0 + f1);
            sum_u += weight * (v0 * f0 + v1 * f1);
        });
        share += (u1 - u0) / 2 * sum;
        moment += (u1 - u0) / 2 * sum_u;
    };
    const auto steep = [&](T u0, T u1, T& share, T& moment) {
        const T p = std::abs(TAIL(std::abs(x + u0 - b), args...)
                             - TAIL(std::abs(x + u1 - b), args...));
        share += p;
        moment += MOMENT(x + u1, b, args...) - MOMENT(x + u0, b, args...)
                - (x - b) * p;
    };
    return _window_1d(xmin, xmax, x, w, b, mass, pdf, flat, steep);
}

template<auto FUN, auto CDF, typename T, typename ...Ts> constexpr T
_trunc_1d_rnd(T xmin, T xmax, RNG<T>& rng, Ts ...args)
{
    if (!(CDF(xmax, args...) - CDF(xmin, args...) >= TRUNC_MASS_MIN<T>))
        return NAN;
    // Rejection sampling: draw until the value is within the range (at
    // most 1 / TRUNC_MASS_MIN draws on average)
    T x = 0;
    do {
        x = FUN(rng, args...);
    } while (x < xmin || x > xmax);
    return x;
}

template<typename T> constexpr T
uniform_1d_fun(T x, T a, T b, T c)
{
    return x >= b && x <= c ? a : 0;
}

template<typename T> constexpr T
uniform_1d_cdf(T x, T b, T c)
{
    return x < b ? 0 : (x > c ? 1 : ((x - b) / (c - b)));
}

template<typename T> constexpr T
uniform_1d_pdf(T x, T b, T c)
{
    T a = 1 / (c - b);
    return uniform_1d_fun(x, a, b, c);
}

template<typename T> constexpr T
uniform_1d_pdf_trunc(T x, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_pdf<uniform_1d_pdf<T>, uniform_1d_cdf<T>>(
            xmin, xmax, x, b, c);
}

template<typename T> constexpr T
uniform_1d_rnd(RNG<T>& rng, T b, T c)
{
    return b + rng() * (c - b);
}

template<typename T> constexpr T
uniform_1d_rnd_trunc(RNG<T>& rng, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_rnd<uniform_1d_rnd<T>, uniform_1d_cdf<T>>(
            xmin, xmax, rng, b, c);
}

template<typename T> constexpr T
uniform_wm_1d_fun(T x, T a, T b, T c)
{
    return uniform_1d_fun(x, a, b - c, b + c);
}

template<typename T> constexpr T
uniform_wm_1d_fun_trunc(T x, T a, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_fun<uniform_wm_1d_fun<T>>(xmin, xmax, x, a, b, c);
}

// The probability of uniform_wm_1d_pdf beyond the distance u from b on
// one side (see _symmetric_1d_cdf), (c - u) / (2 c) within c
template<typename T> constexpr T
uniform_wm_1d_tail(T u, T c)
{
    return std::max(c - u, T{0}) / (2 * c);
}

template<typename T> constexpr T
uniform_wm_1d_cdf(T x, T b, T c)
{
    return _symmetric_1d_cdf<uniform_wm_1d_tail<T>>(x, b, c);
}

template<typename T> constexpr T
uniform_wm_1d_pdf(T x, T b, T c)
{
    return uniform_1d_pdf(x, b - c, b + c);
}

// An antiderivative of (x - b) times the pdf of uniform_wm_1d_pdf (see
// _trunc_1d_window): minus its first moment about b beyond the distance
// |u| on one side, (u - c) (u + c) / (4 c) of u = x - b within [-c, c]
// (u^2 - c^2 loses the precision of a u near c)
template<typename T> constexpr T
uniform_wm_1d_moment(T x, T b, T c)
{
    const T u = std::min(std::max(x - b, -c), c);
    return (u - c) * (u + c) / (4 * c);
}

template<typename T> constexpr T
uniform_wm_1d_pdf_trunc(T x, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_pdf<uniform_1d_pdf<T>, uniform_1d_cdf<T>>(
            xmin, xmax, x, b - c, b + c);
}

template<typename T> constexpr T
uniform_wm_1d_rnd(RNG<T>& rng, T b, T c)
{
    return uniform_1d_rnd(rng, b - c, b + c);
}

template<typename T> constexpr T
uniform_wm_1d_rnd_trunc(RNG<T>& rng, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_rnd<uniform_1d_rnd<T>, uniform_1d_cdf<T>>(
            xmin, xmax, rng, b - c, b + c);
}

// A standard normal random number (Box-Muller)
template<typename T> constexpr T
normal_rnd(RNG<T>& rng)
{
    // In this order on every driver (the operands of an expression are
    // not evaluated in a given order)
    const T u1 = rng();
    const T u2 = rng();
    return std::sqrt(-2 * std::log(u1)) * std::cos(2 * PI<T> * u2);
}

// The point x of [a, b] where the integral of a density f >= 0 from a
// (by gauss_legendre_8) is target, of 0 <= target <= mass, its integral
// over [a, b]. By Newton's method, from the point of the density linear
// between f(a) and f(b), and by bisection where a step leaves the
// bracket of the point: until the steps are at the rounding of x, so
// that x moves continuously with target and f (for inverse transform
// sampling).
template<typename T, typename F> constexpr T
invert_integral(T a, T b, T mass, T target, const F& f)
{
    const T eps = std::numeric_limits<T>::epsilon();
    const T width = b - a;
    const T q = mass > 0 ? target / mass : T(0.5);
    const T fa = f(a);
    const T fb = f(b);
    const T root = fa + std::sqrt((1 - q) * fa * fa + q * fb * fb);
    T x = a + (root > 0 ? q * (fa + fb) / root : q) * width;
    T lo = a;
    T hi = b;
    for (int i = 0; i < 100; ++i) {
        const T excess = gauss_legendre_8(a, x, f) - target;
        (excess > 0 ? hi : lo) = x;
        const T next = x - excess / f(x);
        if (next >= lo && next <= hi) {
            // (the steps fall quadratically: one of sqrt(eps) of the
            // width leaves x at its rounding)
            const bool done = std::abs(next - x) <= std::sqrt(eps) * width;
            x = next;
            if (done)
                break;
        } else {
            x = (lo + hi) / 2;
            if (hi - lo <= 4 * eps * width)
                break;
        }
    }
    return x;
}

// A random number of the gamma distribution of shape k and scale 1
// (Marsaglia and Tsang 2000; for k < 1, through the shape k + 1)
template<typename T> constexpr T
gamma_rnd(RNG<T>& rng, T k)
{
    const T boost = k < 1 ? std::pow(rng(), 1 / k) : T{1};
    const T d = (k < 1 ? k + 1 : k) - T{1} / 3;
    const T c = 1 / std::sqrt(9 * d);
    while (true)
    {
        const T x = normal_rnd(rng);
        T v = 1 + c * x;
        if (v <= 0)
            continue;
        v = v * v * v;
        const T u = rng();
        if (u < 1 - T{0.0331} * x * x * x * x
                || std::log(u) < T{0.5} * x * x + d * (1 - v + std::log(v)))
            return boost * d * v;
    }
}

template<typename T> constexpr T
exponential_1d_fun(T x, T a, T b, T c)
{
    return a * std::exp(-std::abs(x - b) / c);
}

template<typename T> constexpr T
exponential_1d_fun_trunc(T x, T a, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_fun<exponential_1d_fun<T>>(xmin, xmax, x, a, b, c);
}

// The probability of exponential_1d_pdf beyond the distance u from b on
// one side (see _symmetric_1d_cdf), exp(-u / c) / 2
template<typename T> constexpr T
exponential_1d_tail(T u, T c)
{
    return std::exp(-u / c) / 2;
}

template<typename T> constexpr T
exponential_1d_cdf(T x, T b, T c)
{
    return _symmetric_1d_cdf<exponential_1d_tail<T>>(x, b, c);
}

template<typename T> constexpr T
exponential_1d_pdf(T x, T b, T c)
{
    T a = 1 / (2 * c);
    return exponential_1d_fun(x, a, b, c);
}

// An antiderivative of (x - b) times the pdf of exponential_1d_pdf: its
// first moment about b below x, up to a constant (see _trunc_1d_window),
// -(|u| + c) exp(-|u| / c) / 2 of u = x - b
template<typename T> constexpr T
exponential_1d_moment(T x, T b, T c)
{
    const T u = std::abs(x - b);
    return -(u + c) * std::exp(-u / c) / 2;
}

template<typename T> constexpr T
exponential_1d_pdf_trunc(T x, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_pdf<exponential_1d_pdf<T>, exponential_1d_cdf<T>>(
            xmin, xmax, x, b, c);
}

template<typename T> constexpr T
exponential_1d_rnd(RNG<T>& rng, T b, T c)
{
    // Inverse transform sampling of the Laplace distribution,
    // with u uniform in (-0.5, 0.5)
    T u = rng() - T{0.5};
    return b - c * sign(u) * std::log(1 - 2 * std::abs(u));
}

template<typename T> constexpr T
exponential_1d_rnd_trunc(RNG<T>& rng, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_rnd<exponential_1d_rnd<T>, exponential_1d_cdf<T>>(
            xmin, xmax, rng, b, c);
}

template<typename T> constexpr T
gauss_1d_fun(T x, T a, T b, T c)
{
    return a * std::exp(-(x - b) * (x - b) / (2 * c * c));
}

template<typename T> constexpr T
gauss_1d_fun_trunc(T x, T a, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_fun<gauss_1d_fun<T>>(xmin, xmax, x, a, b, c);
}

// The probability of gauss_1d_pdf beyond the distance u from b on one
// side (see _symmetric_1d_cdf), erfc(u / (c sqrt(2))) / 2; none of a width
// 0, a step at b
template<typename T> constexpr T
gauss_1d_tail(T u, T c)
{
    return c == 0 ? T{0} : std::erfc(u / (c * std::sqrt(T{2}))) / 2;
}

template<typename T> constexpr T
gauss_1d_cdf(T x, T b, T c)
{
    return _symmetric_1d_cdf<gauss_1d_tail<T>>(x, b, c);
}

// The log of the normal cdf, log Phi(z), precise over its whole range (in
// double precision): from its upper tail above 0, and from the
// asymptotic series of its lower tail where erfc underflows
constexpr double
log_ndtr(double z)
{
    const double root2 = std::sqrt(2.0);
    if (z > 0)
        return std::log1p(-0.5 * std::erfc(z / root2));
    if (z > -30)
        return std::log(0.5 * std::erfc(-z / root2));
    const double z2 = z * z;
    return -0.5 * z2 - std::log(-z) - 0.5 * std::log(2 * PI<double>)
            + std::log1p(-1 / z2 + 3 / (z2 * z2));
}

// A point x of a Gaussian, as the mass of its tail beyond x: below x if
// x is below the mean, else above (upper). erfc gives these masses with
// the precision of the type even far in the wings, where the cdf is too
// near 0 or 1 for differences of it to be precise (see gauss_1d_mass).
template<typename T>
struct GaussTail
{
    T mass;
    bool upper;
};

template<typename T> constexpr GaussTail<T>
gauss_1d_tail_at(T x, T b, T c)
{
    return {gauss_1d_tail(std::abs(x - b), c), x >= b};
}

// The mass of a Gaussian between two of its points x1 <= x2, given as
// their tails (see gauss_1d_tail_at): a difference of two tails, or one
// minus both, never a difference of two values near 1.
template<typename T> constexpr T
gauss_1d_mass(GaussTail<T> x1, GaussTail<T> x2)
{
    if (x1.upper)
        return x1.mass - x2.mass;
    if (!x2.upper)
        return x2.mass - x1.mass;
    return 1 - x1.mass - x2.mass;
}

template<typename T> constexpr T
gauss_1d_pdf(T x, T b, T c)
{
    T a = 1 / (c * std::sqrt(2 * PI<T>));
    return gauss_1d_fun(x, a, b, c);
}

// An antiderivative of (x - b) times the pdf of gauss_1d_pdf: its first
// moment about b below x, up to a constant (see _trunc_1d_window), -c^2
// times its pdf; 0 of a width 0, a step at b (as for gauss_1d_cdf)
template<typename T> constexpr T
gauss_1d_moment(T x, T b, T c)
{
    return c == 0 ? T{0} : -c * c * gauss_1d_pdf(x, b, c);
}

template<typename T> constexpr T
gauss_1d_pdf_trunc(T x, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_pdf<gauss_1d_pdf<T>, gauss_1d_cdf<T>>(
            xmin, xmax, x, b, c);
}

template<typename T> constexpr T
gauss_1d_rnd(RNG<T>& rng, T b, T c)
{
    return b + c * normal_rnd(rng);
}

template<typename T> constexpr T
gauss_1d_rnd_trunc(RNG<T>& rng, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_rnd<gauss_1d_rnd<T>, gauss_1d_cdf<T>>(
            xmin, xmax, rng, b, c);
}

template<typename T> constexpr T
ggauss_1d_fun(T x, T a, T b, T c, T d)
{
    return a * std::exp(-std::pow(std::abs(x - b) / c, d));
}

template<typename T> constexpr T
ggauss_1d_fun_trunc(T x, T a, T b, T c, T d, T xmin, T xmax)
{
    return _trunc_1d_fun<ggauss_1d_fun<T>>(xmin, xmax, x, a, b, c, d);
}

// The regularised upper incomplete gamma function Q(a, x) = 1 - P(a, x),
// for a > 0 and x >= 0: by the series of P for x < a + 1, and otherwise
// by its continued fraction (modified Lentz), precise where it is small
template<typename T> constexpr T
gamma_q(T a, T x)
{
    constexpr int MAX_TERMS = 500;
    constexpr T EPS = sizeof(T) == sizeof(float) ? T{1.2e-7} : T{2.3e-16};
    constexpr T TINY = T{1e-30};
    if (x <= 0)
        return 1;
    const T scale = std::exp(-x + a * std::log(x) - std::lgamma(a));
    if (x < a + 1)
    {
        T ap = a;
        T term = 1 / a;
        T sum = term;
        for (int n = 0; n < MAX_TERMS; ++n)
        {
            ap += 1;
            term *= x / ap;
            sum += term;
            if (std::abs(term) < std::abs(sum) * EPS)
                break;
        }
        return 1 - sum * scale;
    }
    T b = x + 1 - a;
    T c = 1 / TINY;
    T d = 1 / b;
    T h = d;
    for (int i = 1; i < MAX_TERMS; ++i)
    {
        const T an = -i * (i - a);
        b += 2;
        d = an * d + b;
        d = std::abs(d) < TINY ? TINY : d;
        c = b + an / c;
        c = std::abs(c) < TINY ? TINY : c;
        d = 1 / d;
        const T delta = d * c;
        h *= delta;
        if (std::abs(delta - 1) < EPS)
            break;
    }
    return scale * h;
}

// The regularised incomplete beta function I_x(a, b), for a, b > 0 and
// 0 <= x <= 1: by its continued fraction (modified Lentz), for
// x < (a + 1) / (a + b + 2), and otherwise by 1 - I_{1 - x}(b, a)
template<typename T> constexpr T
beta_inc(T a, T b, T x)
{
    constexpr int MAX_TERMS = 500;
    constexpr T EPS = sizeof(T) == sizeof(float) ? T{1.2e-7} : T{2.3e-16};
    constexpr T TINY = T{1e-30};
    if (x <= 0)
        return 0;
    if (x >= 1)
        return 1;
    const bool swap = x > (a + 1) / (a + b + 2);
    if (swap)
    {
        const T a_ = a;
        a = b;
        b = a_;
        x = 1 - x;
    }
    const T scale = std::exp(
            std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b)
            + a * std::log(x) + b * std::log1p(-x)) / a;
    T c = 1;
    T d = 1 - (a + b) * x / (a + 1);
    d = std::abs(d) < TINY ? TINY : d;
    d = 1 / d;
    T h = d;
    for (int m = 1; m < MAX_TERMS; ++m)
    {
        // The even and the odd step of the fraction
        const T even = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m));
        d = 1 + even * d;
        d = std::abs(d) < TINY ? TINY : d;
        c = 1 + even / c;
        c = std::abs(c) < TINY ? TINY : c;
        d = 1 / d;
        h *= d * c;
        const T odd =
                -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1));
        d = 1 + odd * d;
        d = std::abs(d) < TINY ? TINY : d;
        c = 1 + odd / c;
        c = std::abs(c) < TINY ? TINY : c;
        d = 1 / d;
        const T delta = d * c;
        h *= delta;
        if (std::abs(delta - 1) < EPS)
            break;
    }
    return swap ? 1 - scale * h : scale * h;
}

// The probability of the generalised Gaussian exp(-(|x - b| / c)^d)
// (normalised) beyond the distance u from b on one side (see
// _symmetric_1d_cdf), Q(1 / d, (u / c)^d) / 2 (see gamma_q)
template<typename T> constexpr T
ggauss_1d_tail(T u, T c, T d)
{
    return gamma_q(1 / d, std::pow(u / c, d)) / 2;
}

template<typename T> constexpr T
ggauss_1d_cdf(T x, T b, T c, T d)
{
    return _symmetric_1d_cdf<ggauss_1d_tail<T>>(x, b, c, d);
}

template<typename T> constexpr T
ggauss_1d_pdf(T x, T b, T c, T d)
{
    T a = d / (2 * c * std::tgamma(1 / d));
    return ggauss_1d_fun(x, a, b, c, d);
}

// An antiderivative of (x - b) times the pdf of ggauss_1d_pdf (see
// _trunc_1d_window): minus its first moment about b beyond the distance
// |x - b| on one side,
// -c Gamma(2 / d) / (2 Gamma(1 / d)) Q(2 / d, (|x - b| / c)^d) (see
// gamma_q)
template<typename T> constexpr T
ggauss_1d_moment(T x, T b, T c, T d)
{
    const T ratio = std::exp(std::lgamma(2 / d) - std::lgamma(1 / d));
    const T q = gamma_q(2 / d, std::pow(std::abs(x - b) / c, d));
    return -c * ratio * q / 2;
}

template<typename T> constexpr T
ggauss_1d_pdf_trunc(T x, T b, T c, T d, T xmin, T xmax)
{
    return _trunc_1d_pdf<ggauss_1d_pdf<T>, ggauss_1d_cdf<T>>(
            xmin, xmax, x, b, c, d);
}

// A random number of the generalised Gaussian: |x - b| / c is a gamma
// random number of shape 1 / d to the power 1 / d, on either side of b
template<typename T> constexpr T
ggauss_1d_rnd(RNG<T>& rng, T b, T c, T d)
{
    const T distance = c * std::pow(gamma_rnd(rng, 1 / d), 1 / d);
    return rng() < T{0.5} ? b - distance : b + distance;
}

template<typename T> constexpr T
ggauss_1d_rnd_trunc(RNG<T>& rng, T b, T c, T d, T xmin, T xmax)
{
    return _trunc_1d_rnd<ggauss_1d_rnd<T>, ggauss_1d_cdf<T>>(
            xmin, xmax, rng, b, c, d);
}

template<typename T> constexpr T
lorentz_1d_fun(T x, T a, T b, T c)
{
    return a * c * c / ((x - b) * (x - b) + c * c);
}

template<typename T> constexpr T
lorentz_1d_fun_trunc(T x, T a, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_fun<lorentz_1d_fun<T>>(xmin, xmax, x, a, b, c);
}

// The probability of lorentz_1d_pdf beyond the distance u from b on one
// side (see _symmetric_1d_cdf), atan(c / u) / pi
template<typename T> constexpr T
lorentz_1d_tail(T u, T c)
{
    return std::atan2(c, u) / PI<T>;
}

template<typename T> constexpr T
lorentz_1d_cdf(T x, T b, T c)
{
    return _symmetric_1d_cdf<lorentz_1d_tail<T>>(x, b, c);
}

template<typename T> constexpr T
lorentz_1d_pdf(T x, T b, T c)
{
    T a = 1 / (PI<T> * c);
    return lorentz_1d_fun(x, a, b, c);
}

// An antiderivative of (x - b) times the pdf of lorentz_1d_pdf: its first
// moment about b below x, up to a constant (see _trunc_1d_window; it has
// none over the whole line, but a truncated one has),
// c log(1 + u^2) / (2 pi) of u = (x - b) / c
template<typename T> constexpr T
lorentz_1d_moment(T x, T b, T c)
{
    const T u = (x - b) / c;
    return c * std::log1p(u * u) / (2 * PI<T>);
}

template<typename T> constexpr T
lorentz_1d_pdf_trunc(T x, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_pdf<lorentz_1d_pdf<T>, lorentz_1d_cdf<T>>(
            xmin, xmax, x, b, c);
}

template<typename T> constexpr T
lorentz_1d_rnd(RNG<T>& rng, T b, T c)
{
    T u = rng() * 2 - T{1};
    return b + c * std::tan(PI<T> * T{0.5} * u);
}

template<typename T> constexpr T
lorentz_1d_rnd_trunc(RNG<T>& rng, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_rnd<lorentz_1d_rnd<T>, lorentz_1d_cdf<T>>(
            xmin, xmax, rng, b, c);
}

template<typename T> constexpr T
moffat_1d_fun(T x, T a, T b, T c, T d)
{
    return a / std::pow(1 + ((x - b) / c) * ((x - b) / c), d);
}

template<typename T> constexpr T
moffat_1d_fun_trunc(T x, T a, T b, T c, T d, T xmin, T xmax)
{
    return _trunc_1d_fun<moffat_1d_fun<T>>(xmin, xmax, x, a, b, c, d);
}

// The probability of the Moffat profile (1 + ((x - b) / c)^2)^-d
// (normalised, for d > 1/2), a Student's t distribution of 2d - 1 degrees
// of freedom, beyond the distance u from b on one side (see
// _symmetric_1d_cdf): with v = u / c, half of I_{1 / (1 + v^2)}(d - 1/2,
// 1/2) = 1 - I_{v^2 / (1 + v^2)}(1/2, d - 1/2), whichever has an argument
// of at most 1/2 (1 - x loses the precision of an x near 1)
template<typename T> constexpr T
moffat_1d_tail(T u, T c, T d)
{
    const T v2 = (u / c) * (u / c);
    const T beyond = v2 > 1
            ? beta_inc(d - T{0.5}, T{0.5}, 1 / (1 + v2))
            : 1 - beta_inc(T{0.5}, d - T{0.5}, v2 / (1 + v2));
    return beyond / 2;
}

template<typename T> constexpr T
moffat_1d_cdf(T x, T b, T c, T d)
{
    return _symmetric_1d_cdf<moffat_1d_tail<T>>(x, b, c, d);
}

template<typename T> constexpr T
moffat_1d_pdf(T x, T b, T c, T d)
{
    T a = std::exp(std::lgamma(d) - std::lgamma(d - T{0.5}))
            / (c * std::sqrt(PI<T>));
    return moffat_1d_fun(x, a, b, c, d);
}

// An antiderivative of (x - b) times the pdf of moffat_1d_pdf (see
// _trunc_1d_window), of u = (x - b) / c and a its pdf at b: for d >= 3/2,
// minus its first moment about b beyond the distance |x - b| on one side,
// -a c^2 (1 + u^2)^(1 - d) / (2 (d - 1)) (at most a c^2 in size, and
// precise far from b, where the moments of stretches are small); for
// d < 3/2, its first moment about b between b and x (for d <= 1, it has
// none over the whole line, but a truncated one has), a c^2
// ((1 + u^2)^(1 - d) - 1) / (2 (1 - d)), and a c^2 log(1 + u^2) / 2 at
// d = 1 (expm1 keeps it precise near there)
template<typename T> constexpr T
moffat_1d_moment(T x, T b, T c, T d)
{
    const T u = (x - b) / c;
    const T log = std::log1p(u * u);
    const T e = 1 - d;
    const T power = d >= T{1.5} ? std::exp(e * log) / e
                  : e == 0 ? log : std::expm1(e * log) / e;
    return moffat_1d_pdf(b, b, c, d) * c * c * power / 2;
}

template<typename T> constexpr T
moffat_1d_pdf_trunc(T x, T b, T c, T d, T xmin, T xmax)
{
    return _trunc_1d_pdf<moffat_1d_pdf<T>, moffat_1d_cdf<T>>(
            xmin, xmax, x, b, c, d);
}

// A random number of the Moffat profile: (x - b) / c is a normal random
// number over the square root of twice a gamma random number of shape
// d - 1/2 (a Student's t random number over the square root of 2d - 1)
template<typename T> constexpr T
moffat_1d_rnd(RNG<T>& rng, T b, T c, T d)
{
    const T z = normal_rnd(rng);
    return b + c * z / std::sqrt(2 * gamma_rnd(rng, d - T{0.5}));
}

template<typename T> constexpr T
moffat_1d_rnd_trunc(RNG<T>& rng, T b, T c, T d, T xmin, T xmax)
{
    return _trunc_1d_rnd<moffat_1d_rnd<T>, moffat_1d_cdf<T>>(
            xmin, xmax, rng, b, c, d);
}

template<typename T> constexpr T
sech2_1d_fun(T x, T a, T b, T c)
{
    const T sech = 1 / std::cosh((x - b) / c);
    return a * sech * sech;
}

template<typename T> constexpr T
sech2_1d_fun_trunc(T x, T a, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_fun<sech2_1d_fun<T>>(xmin, xmax, x, a, b, c);
}

// The probability of sech2_1d_pdf beyond the distance u from b on one
// side (see _symmetric_1d_cdf), (1 - tanh(u / c)) / 2, as e / (1 + e) of
// e = exp(-2 u / c)
template<typename T> constexpr T
sech2_1d_tail(T u, T c)
{
    const T e = std::exp(-2 * u / c);
    return e / (1 + e);
}

template<typename T> constexpr T
sech2_1d_cdf(T x, T b, T c)
{
    return _symmetric_1d_cdf<sech2_1d_tail<T>>(x, b, c);
}

template<typename T> constexpr T
sech2_1d_pdf(T x, T b, T c)
{
    T a = 1 / (2 * c);
    return sech2_1d_fun(x, a, b, c);
}

// An antiderivative of (x - b) times the pdf of sech2_1d_pdf: its first
// moment about b below x, up to a constant (see _trunc_1d_window),
// (u tanh(u / c) - c log cosh(u / c)) / 2 of u = x - b, as
// -|u| e / (1 + e) - c log(1 + e) / 2 of e = exp(-2 |u| / c) (with
// neither the large terms that cancel far from b, nor overflow)
template<typename T> constexpr T
sech2_1d_moment(T x, T b, T c)
{
    const T u = std::abs(x - b);
    const T e = std::exp(-2 * u / c);
    return -u * e / (1 + e) - c * std::log1p(e) / 2;
}

template<typename T> constexpr T
sech2_1d_pdf_trunc(T x, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_pdf<sech2_1d_pdf<T>, sech2_1d_cdf<T>>(
            xmin, xmax, x, b, c);
}

template<typename T> constexpr T
sech2_1d_rnd(RNG<T>& rng, T b, T c)
{
    T u = rng() * 2 - T{1};
    return b + c * std::atanh(u);
}

template<typename T> constexpr T
sech2_1d_rnd_trunc(RNG<T>& rng, T b, T c, T xmin, T xmax)
{
    return _trunc_1d_rnd<sech2_1d_rnd<T>, sech2_1d_cdf<T>>(
            xmin, xmax, rng, b, c);
}

template<typename T> constexpr T
lerp(T x, int idx, const T* xdata, const T* ydata, int offset, int stride)
{
    int idx1 = idx - 1;
    int idx2 = idx;
    T x1 = xdata[idx1];
    T x2 = xdata[idx2];
    T y1 = ydata[offset + idx1 * stride];
    T y2 = ydata[offset + idx2 * stride];
    T t = (x - x1) / (x2 - x1);
    return y1 + t * (y2 - y1);
}

template<typename T> constexpr T
lerp(T x, int index, const T* xdata, const T* ydata)
{
    return lerp(x, index, xdata, ydata, 0, 1);
}

} // namespace gbkfit
