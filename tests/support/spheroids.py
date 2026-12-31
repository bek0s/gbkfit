"""
Spheroids for the tests: of exact projections, and of stars that move by
the Jeans equations.
"""

import numpy as np
import scipy.integrate
import scipy.interpolate
import scipy.optimize
import scipy.special

from gbkfit.math.curves import BrokenExponential, CoreSersic, Ferrers, sersic_b
from gbkfit.model import galaxy_parser


GEOMETRY = dict(xpos=1.5, ypos=-1, posa=30, incl=60)


# The pixels of the images (see image), in arcsec
STEP = 0.5


def image(driver, spheroid, dtype='float32', size=64):
    """
    A case of an image of size by size pixels of STEP arcsec of a
    spheroid, with a depth axis of voxels of 0.25 arcsec, if it is
    evaluated on one: an image sees the projection of a spheroid on the
    plane of the sky, unless the tests force a depth axis
    (see force_evaluation), or another component needs one.
    """
    return dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_brightness', size=[size, size], step=[STEP, STEP],
            dtype=dtype),
        depth=dict(step=0.25),
        galaxy=dict(components=[spheroid]))


def sersic_light(n, ie, re):
    """The total light of a Sersic profile."""
    b = sersic_b(n)
    return 2 * np.pi * n * re ** 2 * ie * np.exp(b) * b ** (-2 * n) \
        * scipy.special.gamma(2 * n)


# The light profiles of the curves of several scales: the values of
# their parameters, the names of their amplitudes, and their curves
CURVES = dict(
    broken_exponential=(
        dict(i0=2, s1=4, s2=1.5, rb=5, w=0.8), 'i0',
        BrokenExponential(4, 1.5, 5, 0.8)),
    core_sersic=(
        dict(ib=2, re=3, n=1, rb=2, g=0.1, b=3), 'ib',
        CoreSersic(3, 1, 2, 0.1, 3)),
    ferrers=(dict(i0=2, rout=12, b=2.5), 'i0', Ferrers(12, 2.5)))


# A profile given at nodes (LightNodewise): its face-on surface
# brightness at each node but the last (0 there), interpolated between
# them
NODES = [0, 1, 2.5, 4, 6, 9]


BRIGHTNESS = [6, 4, 2.5, 1.2, 0.5]


SCIPY_INTERPOLATORS = dict(
    linear=lambda x, y: scipy.interpolate.interp1d(x, y),
    akima=scipy.interpolate.Akima1DInterpolator,
    pchip=scipy.interpolate.PchipInterpolator)


def nodewise_brightness(interp, R):
    """
    The face-on surface brightness of a nodewise profile
    (NODES, BRIGHTNESS) of the given interpolation at the radii R, by
    scipy alone.
    """
    curve = SCIPY_INTERPOLATORS[interp](NODES, BRIGHTNESS + [0])
    R = np.asarray(R, dtype=float)
    return np.where(R < NODES[-1], curve(np.minimum(R, NODES[-1])), 0.0)


def nodewise_light(interp):
    """
    The total light of a nodewise profile (see nodewise_brightness).
    """
    return scipy.integrate.quad(
        lambda R: 2 * np.pi * R * nodewise_brightness(interp, R),
        0, NODES[-1], points=NODES, epsrel=1e-12)[0]


DISTANCE = dict(type='parameter')


# A round Gaussian of stars of dispersion S arcsec, of Jeans kinematics,
# around a point mass of 10^LOG_M Msun (its own mass left out):
# isotropic (beta_z = 0) and without rotation, the exact sigma^2(r) = G
# M [1 / r - sqrt(pi / 2) / s exp(r^2 / (2 s^2)) erfc(r / (sqrt(2) s))],
# s in kpc
S = 10


LOG_M = 10


JEANS_SPHEROID = dict(
    type='continuum_jeans_spheroid', name='stars', rmax=40,
    profile=dict(type='mge', ngauss=1), alignment='cylindrical')


JEANS_PROPERTIES = dict(
    stars_xpos=0, stars_ypos=0, stars_posa=30, stars_incl=60,
    stars_vsys=1000, stars_i0=[1],
    stars_sigma=[S], stars_q=[1], stars_beta_z=0, stars_kappa=0,
    mass_bh_log_m=LOG_M, distance=10)


def jeans_galaxy(spheroid=JEANS_SPHEROID):
    """
    A galaxy of a spheroid of Jeans kinematics around a point mass.
    """
    return galaxy_parser.load(dict(
        components=[spheroid],
        mass=[dict(type='point', name='bh')], distance=DISTANCE))


def table_points(tables):
    """The radii and heights (arcsec) of the nodes of Jeans tables."""
    shape = tables.sigma_z.shape
    R = np.exp(tables.lnr_zero + tables.lnr_step * np.arange(shape[0]))
    z = np.exp(tables.lnz_zero + tables.lnz_step * np.arange(shape[1]))
    return np.meshgrid(R, z, indexing='ij')


# The Jeans kinematics of a spheroid with its velocity ellipsoid aligned
# with spheres (JAM 9, Cappellari 2026): the same round Gaussian, where
# the two alignments agree (isotropic), and flattened, anisotropic and
# rotating
JEANS_SPHERICAL = JEANS_SPHEROID | dict(alignment='spherical')


SPHERICAL_PROPERTIES = {
    name: value for name, value in JEANS_PROPERTIES.items()
    if name != 'stars_beta_z'} | dict(stars_gamma=0)


# sigma_theta / sigma_r from ratio on the midplane to 1 / ratio on the
# axis, the stand-in of C26 eq 37 for cylinders
EQ37 = '1 - ratio**(-2 * np.cos(2 * theta))'


def hernquist_mge(a, ngauss=60):
    """
    The dispersions (arcsec) and the peak surface brightnesses of an MGE
    of the Hernquist profile of the scale radius a (arcsec), of unit
    light: Gaussians of dispersions geometric from 1e-5 a to 1e3 a, of
    the amplitudes of least squares of the relative error, within 3e-4
    from 1e-3 a to 30 a.
    """
    sigma = np.geomspace(1e-5 * a, 1e3 * a, ngauss)
    r = np.geomspace(3e-6 * a, 3e3 * a, 800)
    density = a / (2 * np.pi * r * (r + a) ** 3)
    design = np.exp(-r[:, None] ** 2 / (2 * sigma ** 2)) / density[:, None]
    scale = np.abs(design).max(axis=0)
    amplitudes = scipy.optimize.lsq_linear(
        design / scale, np.ones_like(r), bounds=(0, np.inf), tol=1e-14,
        max_iter=20000).x / scale
    return sigma, amplitudes * np.sqrt(2 * np.pi) * sigma
