"""
Tests for the disks of mass: their forces and potentials against
independent integrals, their weights, and the layers of components that
they follow.
"""

import dataclasses
import functools

import numpy as np
import pytest
import scipy.integrate
import scipy.sparse
import scipy.special
import threadpoolctl

from gbkfit.model.mass import (
    MassDisk, MassModel, ShapeFlattened, SurfaceExponential, SurfaceGaussRing,
    SurfaceNodewise, TracedDisk, VerticalComponent, VerticalExponential,
    VerticalGauss, VerticalSech2, VerticalThin, _cache, _disk_forces,
    _disk_gravity, _exponential, _rings)
from gbkfit.model.mass.base import MassContext
from gbkfit.params import ModelEvaluationError
from support.mass import (
    CONTEXT, LAWS, SPHERES, G, at, exponential_disk, spheroid)


def nodewise_disk(nodes, vertical='thin'):
    """A nodewise mass disk of a vertical law."""
    return MassDisk('gas', SurfaceNodewise(nodes), LAWS[vertical]())


def test_exponential_disk_is_its_potential():
    # The circular velocity of a thin disk from its potential, by the
    # Hankel transform of its surface density (Binney & Tremaine 2.165):
    # v^2 = 2 pi G r int_0^inf S(k) k J1(k r) dk, with S(k) = sigma0
    # rd^2 (1 + k^2 rd^2)^(-3/2) for an exponential disk
    log_m, rd = 10.5, 3.0
    sigma0 = 10 ** log_m / (2 * np.pi * rd ** 2)

    def vcirc2(r):
        # Integrated between the zeros of J1, up to where the rest of
        # the integral is negligible
        if r == 0:
            return 0
        edges = np.concatenate(([0], scipy.special.jn_zeros(1, 500) / r))
        integral = sum(
            scipy.integrate.quad(
                lambda k: k * scipy.special.j1(k * r)
                * (1 + (k * rd) ** 2) ** -1.5, a, b)[0]
            for a, b in zip(edges[:-1], edges[1:]))
        return 2 * np.pi * G * sigma0 * rd ** 2 * r * integral

    radius = np.array([0, 0.1, 1, 3, 6.6, 10])
    result = exponential_disk().vcirc2(
        radius, dict(log_m=log_m, rd=rd), CONTEXT)
    np.testing.assert_allclose(
        result, [vcirc2(r) for r in radius], rtol=1e-4)


@pytest.mark.parametrize('vertical', ['exponential', 'sech2', 'sech', 'gauss'])
def test_thick_disks_of_vanishing_thickness_are_thin(vertical):
    # The numerical integral of a thick disk against Freeman's closed
    # form; the transforms and shares of the vertical laws against their
    # densities
    radius = np.concatenate(([0], np.geomspace(1e-3, 1e3, 61)))
    thin = exponential_disk().vcirc2(
        radius, dict(log_m=10, rd=3), CONTEXT)
    thick = exponential_disk(vertical).vcirc2(
        radius, dict(log_m=10, rd=3, hz=1e-9), CONTEXT)
    np.testing.assert_allclose(thick, thin, rtol=1e-6)
    for k in (0, 0.3, 5):
        expected, _ = scipy.integrate.quad(
            lambda z: 2 * LAWS[vertical].pdf(z, 0.7) * np.exp(-k * z),
            0, np.inf)
        assert LAWS[vertical].transform(np.array(k), 0.7) \
            == pytest.approx(expected, rel=1e-10)
    share, _ = scipy.integrate.quad(
        lambda z: 2 * LAWS[vertical].pdf(z, 0.7), 0, 1.3)
    assert LAWS[vertical].within(np.array(1.3), 0.7) \
        == pytest.approx(share, rel=1e-10)


@pytest.mark.parametrize('vertical', ['thin', 'sech2', 'sech', 'gauss'])
def test_disks_of_any_profile_are_exponential_disks(vertical):
    # The pull of the rings of an exponential profile (up to 30 rd,
    # where it is negligible) against the exponential disk (Freeman's
    # closed form, or the Hankel transform when thick), at hz / rd from
    # 1e-3
    log_m, rd = 10, 2.0
    knots = np.linspace(0, 30 * rd, 61)
    radius = knots[1:41]
    if vertical == 'thin':
        gravity = _disk_gravity.thin_disk_gravity(knots, radius, degree=5)
        result = gravity.vcirc2(
            10 ** log_m / (2 * np.pi * rd ** 2) * np.exp(-gravity.radii / rd))
        expected = exponential_disk().vcirc2(
            radius, dict(log_m=log_m, rd=rd), CONTEXT)
        np.testing.assert_allclose(result, expected, rtol=1e-8)
        return
    gravity = _disk_gravity.thick_disk_gravity(knots, radius, degree=5)
    sigma = 10 ** log_m / (2 * np.pi * rd ** 2) * np.exp(-gravity.radii / rd)
    for eta in (1e-3, 0.03, 0.3):
        result = gravity.vcirc2(
            sigma[None], LAWS[vertical].pdf(gravity.heights, eta * rd))
        expected = G * 10 ** log_m / rd * _exponential.vcirc2_shape_direct(
            radius / rd, functools.partial(LAWS[vertical].transform, h=eta))
        np.testing.assert_allclose(result, expected, rtol=1e-7)


NODEWISE_DISK = nodewise_disk([0, 1, 2.5, 4, 7, 10])


NODEWISE_SIGMA = np.log10([50, 80, 40, 30, 10])


def test_nodewise_disk_is_the_integral_of_its_rings():
    # Thin: 2 G int sigma(a) [a K / (a + R) - a E / (a - R)] da, its
    # principal value by subtraction of sigma(R) (the ln of the two
    # sides of R add up), on the pieces between the nodes and R
    params = dict(log_sigma=NODEWISE_SIGMA)
    nodes = NODEWISE_DISK.surface().nodes()

    def sigma(a):
        return NODEWISE_DISK.surface().surface_density(a, params, CONTEXT)

    def pull(a, R):
        # With 1 - m = ((a - R) / (a + R))^2, which keeps K finite
        p = ((a - R) / (a + R)) ** 2
        return a * scipy.special.ellipkm1(p) / (a + R) \
            - (a * scipy.special.ellipe(1 - p) - R) / (a - R)

    def vcirc2(R):
        pieces = np.unique(np.append(nodes, R))
        pieces = pieces[pieces <= nodes[-1]]
        integral = 0
        for a0, a1 in zip(pieces[:-1], pieces[1:]):
            integral += scipy.integrate.quad(
                lambda a: sigma(a) * pull(a, R)
                - R * (sigma(a) - sigma(R)) / (a - R), a0, a1,
                epsabs=0, epsrel=1e-12, limit=200)[0]
        log = np.log((nodes[-1] - R) / R) if R < nodes[-1] else 0
        return 2 * G * (integral - R * sigma(R) * log)

    radius = np.array([0.5, 1, 1.7, 2.5, 5.5, 7, 9.9, 10, 12, 30])
    np.testing.assert_allclose(
        NODEWISE_DISK.vcirc2(radius, params, CONTEXT),
        [vcirc2(R) for R in radius], rtol=1e-9)


@pytest.mark.parametrize('vertical', ['thin', 'sech2'])
def test_disks_far_away_are_their_multipoles(vertical):
    # In the plane, far away: v^2 = G M / R (1 + 3 (<a^2> / 4 - <z^2> /
    # 2) / R^2 + 15 / 64 <8 z^4 - 24 a^2 z^2 + 3 a^4> / R^4), with the
    # means over the mass (the multipoles 2 and 4; the rest is of order
    # R^-6), to the precision of thick disks
    hz = 0.3
    disk = nodewise_disk(NODEWISE_DISK.surface().nodes(), vertical)
    params = dict(log_sigma=NODEWISE_SIGMA, hz=hz)
    nodes = NODEWISE_DISK.surface().nodes()

    def mean(power):
        def integral(p):
            return scipy.integrate.quad(
                lambda a: 2 * np.pi * a ** (p + 1)
                * disk.surface().surface_density(a, params, CONTEXT),
                0, nodes[-1], points=nodes, epsabs=0, epsrel=1e-13)[0]
        return integral(power) / integral(0)

    mass = 2 * np.pi * scipy.integrate.quad(
        lambda a: a * disk.surface().surface_density(a, params, CONTEXT),
        0, nodes[-1], points=nodes, epsabs=0, epsrel=1e-13)[0]
    # The moments of sech^2(z / hz) / (2 hz)
    z2, z4 = (np.pi ** 2 * hz ** 2 / 12, 7 * np.pi ** 4 * hz ** 4 / 240) \
        if vertical == 'sech2' else (0, 0)
    radius = np.array([200.0, 1000.0])
    expected = G * mass / radius * (
        1 + 3 * (mean(2) / 4 - z2 / 2) / radius ** 2
        + 15 / 64 * (8 * z4 - 24 * mean(2) * z2 + 3 * mean(4)) / radius ** 4)
    np.testing.assert_allclose(
        disk.vcirc2(radius, params, CONTEXT), expected, rtol=1e-8)


def test_disks_at_jumps_of_their_density():
    # A thin disk pulls infinitely at a jump of its surface density (the
    # edge of a hole), outwards; a thick one does not; one without a
    # jump does not (the density is 0 at the last node)
    params = dict(log_sigma=[2, 2], hz=0.1)
    radius = np.array([0.999, 1, 1.001, 3])
    thin = nodewise_disk([1, 2, 3]).vcirc2(radius, params, CONTEXT)
    thick = nodewise_disk([1, 2, 3], 'sech2').vcirc2(
        radius, params, CONTEXT)
    assert thin[1] == -np.inf
    assert np.all(np.isfinite(thin[[0, 2, 3]]))
    assert np.all(np.isfinite(thick))


def ring_vertical_force(sigma, R, z, edges):
    """
    The vertical force of a thin disk of the surface density sigma(a),
    zero outside the edges, at (R, z): its rings by adaptive quadrature,
    split at its edges and around R.
    """
    def pull(a):
        near2, far2 = (a - R) ** 2 + z ** 2, (a + R) ** 2 + z ** 2
        return -G * z * float(sigma(np.array(a))) * a * 4 \
            * scipy.special.ellipe(1 - near2 / far2) / (near2 * np.sqrt(far2))
    lo, hi = edges[0], edges[-1]
    points = sorted(
        p for p in {*edges, R, R - 10 * abs(z), R + 10 * abs(z)}
        if lo < p < hi)
    return scipy.integrate.quad(
        pull, lo, hi, points=points, limit=2000, epsabs=0, epsrel=1e-11)[0]


def test_vertical_forces_of_thin_disks_are_the_pull_of_their_rings():
    # Off the plane, the pull of their rings: a nodewise disk with a
    # hole (a jump at its first node), and an exponential one (from its
    # tables); across the plane, the pull of an infinite sheet, 2 pi G
    # Sigma (of the mean of the two sides at a jump)
    nodewise = MassDisk('d', SurfaceNodewise([1, 3, 6, 10]), VerticalThin())
    params = dict(log_sigma=[8, 7.5, 7])
    sigma = functools.partial(
        nodewise.surface_density, params=params, context=CONTEXT)
    R, z = np.meshgrid([0.5, 1, 2, 5, 10], [0.01, 0.3, 2])
    np.testing.assert_allclose(
        nodewise.vertical_force(R, z, params, CONTEXT),
        np.vectorize(lambda r, h: ring_vertical_force(
            sigma, r, h, [1, 3, 6, 10]))(R, z), rtol=2e-5)
    np.testing.assert_allclose(
        nodewise.vertical_force([2, 1], [-1e-9, 1e-9], params, CONTEXT),
        [2 * np.pi * G * sigma(2), -np.pi * G * 1e8], rtol=1e-6)
    exponential = MassDisk('d', SurfaceExponential(), VerticalThin())
    params = dict(log_m=10, rd=3)
    sigma = functools.partial(
        exponential.surface_density, params=params, context=CONTEXT)
    R, z = np.meshgrid([0, 1, 5, 20], [0.005, 0.2, 3])
    np.testing.assert_allclose(
        exponential.vertical_force(R, z, params, CONTEXT),
        np.vectorize(lambda r, h: ring_vertical_force(
            sigma, r, h, [0, 120]))(R, z), rtol=1e-3)


def test_vertical_forces_of_thick_disks_are_their_stacked_sheets():
    # int p(h) F_thin(R, z - h) dh, of an exponential disk of an
    # exponential vertical law
    thick = MassDisk('d', SurfaceExponential(), VerticalExponential())
    params = dict(log_m=10, rd=3, hz=0.3)
    sigma = functools.partial(
        thick.surface_density, params=params, context=CONTEXT)

    def stacked(R, z):
        return scipy.integrate.quad(
            lambda h: VerticalExponential.pdf(h, 0.3) * ring_vertical_force(
                sigma, R, z - h, [0, 120]), -12, 12, points=[0, z],
            limit=200, epsabs=0, epsrel=1e-9)[0]
    R, z = np.array([2, 5, 10]), np.array([0.1, 0.5, 0.05])
    np.testing.assert_allclose(
        thick.vertical_force(R, z, params, CONTEXT),
        [stacked(*point) for point in zip(R, z)], rtol=5e-4)


def test_vertical_forces_of_thick_disks_far_above_them():
    # At a point far above a thick disk, alone at its radius (no other
    # heights between it and the plane), that of the disk made thin: the
    # pull of its slab takes all of its column (it took 8 points over
    # [0, z], and missed a disk 400 times thinner: +4778 for -2.97)
    params = dict(log_m=10, rd=3, hz=0.3)
    R, z = np.array([0.0, 10.0]), np.array([120.0, 120.0])
    np.testing.assert_allclose(
        MassDisk('d', SurfaceExponential(), VerticalSech2()).vertical_force(
            R, z, params, CONTEXT),
        MassDisk('d', SurfaceExponential(), VerticalThin()).vertical_force(
            R, z, params, CONTEXT), rtol=1e-4)


@pytest.mark.parametrize('vertical', [VerticalThin(), VerticalSech2()])
def test_disks_give_their_forces_far_from_them(vertical):
    # Beyond their tables (5 outer radii from their plane: 600 kpc for
    # an exponential disk of rd = 3 kpc; and 1000 rd from its axis), the
    # multipole series of their mass: across the edge of the tables as
    # within them, and far away, the pull of a point of their mass
    disk = MassDisk('d', SurfaceExponential(), vertical)
    params = dict(log_m=10, rd=3, hz=0.3)
    R = np.array([0.0, 60.0])
    inside = disk.forces(R, np.full(2, 600 - 1e-6), params, CONTEXT)
    outside = disk.forces(R, np.full(2, 600 + 1e-6), params, CONTEXT)
    np.testing.assert_allclose(outside, inside, rtol=1e-4)
    R, z = np.array([5e3, 4e3]), np.array([7e3, 0.0])
    point = -G * 1e10 * np.array([R, z]) / np.hypot(R, z) ** 3
    np.testing.assert_allclose(
        disk.forces(R, z, params, CONTEXT), point, rtol=1e-5, atol=1e-12)


def ring_radial_force(sigma, R, z, edges):
    """
    The radial force of a thin disk (see ring_vertical_force): the pull
    of its rings, -G sigma(a) 2 a / (R D) [K(m) - E(m) (a^2 - R^2 + z^2)
    / ((a - R)^2 + z^2)] da, D^2 = (a + R)^2 + z^2, m = 4 a R / D^2 (of
    1 - m = ((a - R)^2 + z^2) / D^2, which keeps its precision near R).
    """
    def pull(a):
        near2, far2 = (a - R) ** 2 + z ** 2, (a + R) ** 2 + z ** 2
        p = near2 / far2
        return -G * float(sigma(np.array(a))) * 2 * a / (R * np.sqrt(far2)) \
            * (scipy.special.ellipkm1(p) - scipy.special.ellipe(1 - p)
               * (a ** 2 - R ** 2 + z ** 2) / near2)
    lo, hi = edges[0], edges[-1]
    points = sorted(
        p for p in {*edges, R, R - 10 * abs(z), R + 10 * abs(z)}
        if lo < p < hi)
    return scipy.integrate.quad(
        pull, lo, hi, points=points, limit=2000, epsabs=0, epsrel=1e-11)[0]


def test_radial_forces_of_disks_are_the_pull_of_their_rings():
    # Off the plane, the pull of their rings: a thin nodewise disk with
    # a hole, a thin exponential one (from its tables), and a thick one,
    # its stacked sheets (to about 1e-3, see _disk_forces); in the
    # plane, that of the circular velocity, which they approach
    nodewise = MassDisk('d', SurfaceNodewise([1, 3, 6, 10]), VerticalThin())
    params = dict(log_sigma=[8, 7.5, 7])
    sigma = functools.partial(
        nodewise.surface_density, params=params, context=CONTEXT)
    R, z = np.meshgrid([0.5, 1, 2, 5, 10, 14], [0.01, 0.3, 2, -1])
    np.testing.assert_allclose(
        nodewise.forces(R, z, params, CONTEXT)[0],
        np.vectorize(lambda r, h: ring_radial_force(
            sigma, r, h, [1, 3, 6, 10]))(R, z), rtol=1e-4)
    R = np.array([2.0, 5.0])
    in_plane = -nodewise.vcirc2(R, params, CONTEXT) / R
    np.testing.assert_array_equal(
        nodewise.forces(R, 0, params, CONTEXT)[0], in_plane)
    np.testing.assert_allclose(
        nodewise.forces(R, 1e-6, params, CONTEXT)[0], in_plane, rtol=1e-5)
    exponential = MassDisk('d', SurfaceExponential(), VerticalThin())
    params = dict(log_m=10, rd=3)
    sigma = functools.partial(
        exponential.surface_density, params=params, context=CONTEXT)
    R, z = np.meshgrid([1, 5, 20], [0.005, 0.2, 3])
    np.testing.assert_allclose(
        exponential.forces(R, z, params, CONTEXT)[0],
        np.vectorize(lambda r, h: ring_radial_force(
            sigma, r, h, [0, 120]))(R, z), rtol=5e-4)
    thick = MassDisk('d', SurfaceExponential(), VerticalExponential())
    params = dict(log_m=10, rd=3, hz=0.3)

    def stacked(R, z):
        return scipy.integrate.quad(
            lambda h: VerticalExponential.pdf(h, 0.3) * ring_radial_force(
                sigma, R, z - h, [0, 120]), -12, 12, points=[0, z],
            limit=200, epsabs=0, epsrel=1e-9)[0]
    R, z = np.array([2, 5, 10]), np.array([0.1, 0.5, 0.05])
    np.testing.assert_allclose(
        thick.forces(R, z, params, CONTEXT)[0],
        [stacked(*point) for point in zip(R, z)], rtol=1e-3)


def test_unresolved_heights_are_errors():
    disk = nodewise_disk([0, 1, 2], 'sech2')
    with pytest.raises(
            ModelEvaluationError, match="heights are not resolved"):
        disk.vcirc2([0.5, 1], dict(log_sigma=[2, 2], hz=1e-12), CONTEXT)


def test_pdfs_of_no_mass_are_errors():
    # A pdf that is NaN (e.g. of a scale height of 0) integrates to no
    # mass: an evaluation error, as one that the heights miss
    grid = _rings.height_grid((), 10.0)
    with pytest.raises(ModelEvaluationError, match="integrates to nan"):
        _rings.check_pdfs(
            np.ones(1), np.full((1, len(grid.nodes)), np.nan), 10.0, grid)


@pytest.mark.parametrize('nodes, message', [
    ([1], "a list of at least 2 values"),
    ([0, 2, 1], "nodes: the radii must be increasing"),
    ([-1, 1], r"item \[0\] must be at least 0"),
    ([0, np.inf], r"item \[1\] must be finite")])
def test_nodes_of_nodewise_disks_are_checked(nodes, message):
    with pytest.raises(ValueError, match=message):
        SurfaceNodewise(nodes)


@pytest.mark.parametrize('fwhm', [2.0, 0.1])
def test_gaussian_rings_are_the_pull_of_their_rings(fwhm):
    # Against the pull of the rings of a polynomial of degree 5 on fine
    # panels within 10 dispersions of the peak (thin_disk_gravity); far
    # away, v^2 = G M / R (1 + 3 <a^2> / (4 R^2)), to its next multipole
    ring = MassDisk('ring', SurfaceGaussRing(), VerticalThin())
    params = dict(log_m=10, r_peak=5, fwhm=fwhm)
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    radius = np.concatenate((np.geomspace(0.05, 30, 60), [5.0]))
    knots = np.linspace(max(0, 5 - 10 * sigma), 5 + 10 * sigma, 801)
    gravity = _disk_gravity.thin_disk_gravity(knots, radius, degree=5)
    expected = gravity.vcirc2(ring.surface_density(
        gravity.radii, params, CONTEXT))
    result = ring.vcirc2(radius, params, CONTEXT)
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=1e-8 * np.abs(expected).max())
    assert np.any(result < 0)
    a = np.linspace(knots[0], knots[-1], 20001)
    weight = a * ring.surface_density(a, params, CONTEXT)
    mean_a2 = np.trapezoid(weight * a ** 2, a) / np.trapezoid(weight, a)
    assert ring.vcirc2(np.array([1e3]), params, CONTEXT)[0] \
        == pytest.approx(G * 1e10 / 1e3 * (1 + 3 * mean_a2 / 4e6), rel=1e-8)


@pytest.mark.parametrize('peak, fwhm', [(5, 2), (10, 0.1), (0.5, 2), (0, 3)])
def test_forces_of_gaussian_rings_are_the_pull_of_their_rings(peak, fwhm):
    # Off the plane, against the pull of their rings by adaptive
    # quadrature: about the ring and close to its plane (where the
    # kernels peak within |z| of R), near the axis (of rings that reach
    # it) and far away, to 1e-6 of the jump of the vertical force across
    # the ring, 2 pi G S_0
    ring = SurfaceGaussRing()
    params = dict(log_m=10, r_peak=peak, fwhm=fwhm)
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    radius = np.abs(np.concatenate((
        peak + sigma * np.array([-1.5, 0.1, 0.3, 20]),
        sigma * np.array([0.01, 0.5]))))
    height = sigma * np.array([1e-6, -1e-2, 0.5, -30])
    R, z = np.meshgrid(radius, height, indexing='ij')
    edges = np.unique(np.clip(
        peak + sigma * np.arange(-12, 12.5, 0.5), 0, None))

    def density(a):
        return ring.surface_density(a, params, CONTEXT)
    jump = 2 * np.pi * G * density(peak)
    for axis, pull in (('R', ring_radial_force), ('z', ring_vertical_force)):
        expected = np.vectorize(
            lambda r, h: pull(density, r, h, edges))(R, z)
        np.testing.assert_allclose(
            ring.force(axis, R, z, VerticalThin(), params, CONTEXT),
            expected, rtol=1e-6, atol=1e-6 * jump)


@pytest.mark.parametrize('peak, fwhm', [(5, 2), (0.5, 2)])
def test_radial_forces_of_gaussian_rings_in_their_plane(peak, fwhm):
    # -v^2 / R of their circular velocity, of the principal value of the
    # pole of their kernel (see _ring_vcirc2), to 1e-6 of 2 pi G S_0
    ring = SurfaceGaussRing()
    params = dict(log_m=10, r_peak=peak, fwhm=fwhm)
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    R = np.concatenate((
        np.geomspace(1e-3, 30, 40), peak + sigma * np.array([-0.3, 0, 0.3])))
    expected = -ring.vcirc2(R, VerticalThin(), params, CONTEXT) / R
    jump = 2 * np.pi * G * ring.surface_density(peak, params, CONTEXT)
    np.testing.assert_allclose(
        ring.force('R', R, 0.0, VerticalThin(), params, CONTEXT), expected,
        rtol=0, atol=1e-6 * jump)


def test_vertical_forces_of_gaussian_rings_jump_across_them():
    # Just off their plane, the pull of an infinite sheet of their
    # surface density there, -2 pi G S(R) sign(z) (near the axis too);
    # 0 in it
    ring = SurfaceGaussRing()
    params = dict(log_m=10, r_peak=5, fwhm=2)
    R = np.array([0.5, 4, 5, 6, 9])
    sheet = 2 * np.pi * G * ring.surface_density(R, params, CONTEXT)
    jump = 2 * np.pi * G * ring.surface_density(5.0, params, CONTEXT)
    above = ring.force('z', R, 1e-9, VerticalThin(), params, CONTEXT)
    below = ring.force('z', R, -1e-9, VerticalThin(), params, CONTEXT)
    np.testing.assert_allclose(above, -sheet, rtol=0, atol=1e-6 * jump)
    np.testing.assert_array_equal(below, -above)
    assert np.all(ring.force('z', R, 0.0, VerticalThin(), params, CONTEXT)
                  == 0)


class Layers:
    """
    The density of a component (see mass.ComponentDensity) between 0.5
    and 10 kpc: a sech2 layer of the scale height 0.3 + flare * 0.04 R,
    and, if flare, a Gaussian one of dispersion 0.5 (kpc).
    """

    def __init__(self, flare):
        self._flare = flare

    def knots(self, rstep):
        return np.linspace(0.5, 10, 20)

    def thick(self):
        return True

    def surface_densities(self, R):
        R = np.asarray(R, dtype=float)
        return np.array([np.exp(-R / 3), self._flare * 0.3 * np.exp(-R / 1.5)])

    def height_pdfs(self, R, z):
        h = 0.3 + self._flare * 0.04 * np.asarray(R, dtype=float)[:, None]
        sech2 = VerticalSech2.pdf(z, h)
        gauss = VerticalGauss.pdf(z, 0.5) * np.ones_like(h)
        return np.array([sech2, gauss])

    def mass_per_unit(self):
        return None

    def height_cuts(self):
        # Its layers are not cut
        return ()


def test_the_heights_of_a_thick_disk_are_split_where_its_pdfs_end():
    # A sech2 pdf cut at 3.75 scale heights (as a density height trait
    # is at its zmax), the cut within a panel of the heights: on the
    # heights split at the cut it integrates to 1, as its gravity
    # checks; on those that are not, only to about its jump times the
    # width of the panel
    outer, h, cut = 10.0, 0.16, 0.6

    def pdf(z):
        inside = np.abs(z) <= cut
        return np.where(inside, VerticalSech2.pdf(z, h) / np.tanh(cut / h), 0)
    split = _rings.height_grid([cut], outer)
    assert np.any(np.isclose(split.edges, cut / outer, rtol=0, atol=1e-12))
    assert 2 * outer * (pdf(split.nodes * outer) @ split.weights) \
        == pytest.approx(1, abs=1e-9)
    plain = _rings.height_grid([], outer)
    assert abs(2 * outer * (pdf(plain.nodes * outer) @ plain.weights) - 1) \
        > 1e-6


def test_the_weights_of_a_disk_do_not_depend_on_the_threads():
    geometry = _rings.Geometry.from_knots(
        np.linspace(0, 10, 11), np.linspace(0, 12, 15), 1)

    def weights(threads):
        with threadpoolctl.threadpool_limits(threads, user_api='blas'):
            return _disk_forces.sheet_weights.__wrapped__(
                geometry.knots_key, geometry.radii_key, 1, axis).weights

    for axis in ('R', 'z'):
        np.testing.assert_array_equal(weights(1), weights(4))


@pytest.mark.parametrize('axis', ['R', 'z'])
def test_the_weights_of_a_disk_do_not_depend_on_the_blocks_of_panels(
        monkeypatch, axis):
    geometry = _rings.Geometry.from_knots(
        np.linspace(0, 10, 21), np.linspace(0, 12, 7), 2)

    def weights(panels):
        monkeypatch.setattr(_rings, '_FAR_PANELS', panels)
        return _disk_forces.sheet_weights.__wrapped__(
            geometry.knots_key, geometry.radii_key, 2, axis).weights
    np.testing.assert_array_equal(weights(3), weights(1000))


def test_the_weights_of_disks_are_cached_by_their_bytes():
    # The cache is bounded by the bytes of its entries, so that each of
    # them must count those it holds
    knots = np.linspace(0, 10, 11)
    radius = np.linspace(0.5, 10, 20)
    R, z = np.meshgrid(radius, np.linspace(0, 1, 5), indexing='ij')
    _disk_gravity.thin_disk_gravity(knots, radius)
    _disk_gravity.thick_disk_gravity(knots, radius)
    _disk_forces.disk_force('z', knots, R, z)
    entries = dict(_cache._cache.items())
    # Named by module and function, so that two of one name differ
    assert {key[0] for key in entries} >= {
        'gbkfit.model.mass._disk_gravity._thin_weights',
        'gbkfit.model.mass._disk_gravity._thick_weights',
        'gbkfit.model.mass._rings.height_grid_of',
        'gbkfit.model.mass._disk_forces.sheet_weights',
        'gbkfit.model.mass._disk_forces._radial_weights'}
    assert all(_cache.nbytes(entry) > 0 for entry in entries.values())
    assert _cache._cache.currsize <= _cache._MAX_BYTES


def test_the_bytes_of_an_entry_are_those_of_its_arrays():
    @dataclasses.dataclass(frozen=True)
    class Entry:
        weights: np.ndarray
        sheets: scipy.sparse.csr_array
        key: bytes
        parts: tuple[np.ndarray, ...]
        name: str
    sheets = scipy.sparse.csr_array(np.eye(3))
    entry = Entry(
        np.zeros(4), sheets, b'abc', (np.zeros(2), np.zeros(1, np.float32)),
        'thick')
    assert _cache.nbytes(entry) == 32 + (
        sheets.data.nbytes + sheets.indices.nbytes + sheets.indptr.nbytes) \
        + 3 + 16 + 4


def test_mass_disks_follow_one_component_or_two():
    # E.g. H2 of a CO surface density in the layer of the HI
    # (each with its option)
    disk = MassDisk('d', SurfaceExponential(), VerticalComponent('hi'))
    assert disk.followed_components() == dict(hi=('vertical', 'component'))
    assert TracedDisk('gas', 'hi').followed_components() == dict(
        hi=('component',))
    h2 = TracedDisk('h2', 'co', vertical=VerticalComponent('hi'))
    assert h2.followed_components() == dict(
        co=('component',), hi=('vertical', 'component'))
    with pytest.raises(ValueError, match="vertical: .* leave this out"):
        TracedDisk('gas', 'hi', vertical=VerticalComponent('hi'))


def test_a_traced_disk_in_its_layer_has_the_density_of_its_gravity():
    # Between two subnodes, the sum over the terms of their surface
    # density times the pdf of their height, linear in R, as its gravity
    # takes it (was the product of the linear surface density and the
    # linear shape, which differs for a flaring disk of two terms); its
    # column is its surface density, and 0 beyond the subnodes
    layers = Layers(flare=1)
    context = MassContext(1, 1, 0, 0, dict(hi=layers))
    disk = TracedDisk('gas', 'hi')
    params = dict(upsilon=2.0)
    knots = layers.knots(None)
    z = np.array([0.0, 0.2, 0.7, 1.5])

    def column(k):
        pdfs = layers.height_pdfs(knots[k:k + 1], z)
        return 2.0 * layers.surface_densities(knots[k:k + 1])[:, 0] \
            @ pdfs[:, 0]
    R = 0.25 * knots[3] + 0.75 * knots[4]
    np.testing.assert_allclose(
        disk.density(R, z, params, context),
        0.25 * column(3) + 0.75 * column(4), rtol=1e-12)
    old = disk.surface_density(R, params, context) \
        * VerticalComponent('hi').height_pdf(R, z, params, context)
    assert not np.allclose(disk.density(R, z, params, context), old,
                           rtol=1e-6)
    heights = np.linspace(-6, 6, 4001)
    np.testing.assert_allclose(
        np.trapezoid(disk.density(R, heights, params, context), heights),
        disk.surface_density(R, params, context), rtol=1e-6)
    assert np.all(disk.density(11.0, z, params, context) == 0)
    # Its mass within a height: that of the same interpolant
    within = disk._column_within(np.array([R]), np.array([0.7]), params,
                                 context)
    inside = np.linspace(-0.7, 0.7, 2001)
    np.testing.assert_allclose(
        within, np.trapezoid(
            disk.density(R, inside, params, context), inside), rtol=1e-6)


def test_a_traced_disk_in_the_layer_of_another_component():
    # Its surface density, in the shape of the other component's layer:
    # as a disk of that surface density as a law in that layer
    co, hi = Layers(flare=0), Layers(flare=1)
    context = MassContext(1, 1, 0, 0, dict(co=co, hi=hi))
    h2 = TracedDisk('h2', 'co', vertical=VerticalComponent('hi'))
    params = dict(upsilon=1.0)
    knots = co.knots(None)
    # A node-wise surface of the same values, 0 just beyond the last
    nodewise = MassDisk(
        'n', SurfaceNodewise([*knots, knots[-1] + 1e-6]),
        VerticalComponent('hi'))
    log_sigma = np.log10(h2.surface_density(knots, params, context))
    R = np.array([1.0, 3.0, 6.0])
    np.testing.assert_allclose(
        h2.vcirc2(R, params, context),
        nodewise.vcirc2(R, dict(log_sigma=log_sigma), context), rtol=1e-4)
    own = TracedDisk('h2', 'co')
    assert not np.allclose(
        h2.vcirc2(R, params, context), own.vcirc2(R, params, context),
        rtol=1e-3)


def test_vertical_structure_of_a_component():
    # The shape of its density at its subnodes; where it has none, that
    # of the nearest subnodes with density, interpolated between them
    class Gap(Layers):
        def surface_densities(self, R):
            return super().surface_densities(R) * (np.abs(R - 5) > 0.3)
    context = MassContext(1, 1, 0, 0, dict(hi=Gap(flare=1)))
    knots = Gap(flare=1).knots(None)
    z = np.array([0, 0.2, 1])
    shapes = VerticalComponent('hi').shapes(
        np.array([0, 4.5, 5.0, 5.5, 20]), z, context)
    sigmas = Gap(flare=1).surface_densities(knots)
    pdfs = Gap(flare=1).height_pdfs(knots, z)
    total = sigmas.sum(axis=0)
    full = np.einsum('tk,tkz->kz', sigmas, pdfs) \
        / np.where(total > 0, total, 1)[:, None]
    # The subnode 5.0 is empty, between 4.5 and 5.5
    np.testing.assert_allclose(
        knots[[0, 8, 9, 10, 19]], [0.5, 4.5, 5, 5.5, 10])
    np.testing.assert_allclose(shapes[0], full[0])
    np.testing.assert_allclose(shapes[1], full[8])
    np.testing.assert_allclose(shapes[2], (full[8] + full[10]) / 2)
    np.testing.assert_allclose(shapes[3], full[10])
    np.testing.assert_allclose(shapes[4], full[19])


@pytest.mark.parametrize('surface', ['exponential', 'nodewise'])
@pytest.mark.parametrize('flare', [0, 1])
def test_disks_as_thick_as_a_component(surface, flare):
    # Of one layer of constant thickness, the disk of its vertical law;
    # flaring, of two layers, the pull of its rings out to 40 rd (where
    # the exponential is negligible)
    context = MassContext(1, 1, 0, 0, dict(hi=Layers(flare)))
    radius = np.geomspace(0.05, 30, 40)
    vertical = VerticalComponent('hi')
    if surface == 'exponential':
        params = dict(log_m=10.3, rd=0.4 if flare else 2.0)
        disk = MassDisk('d', SurfaceExponential(), vertical)
        outer = 40 * params['rd']
    else:
        params = dict(log_sigma=NODEWISE_SIGMA)
        disk = MassDisk('d', NODEWISE_DISK.surface(), vertical)
        outer = NODEWISE_DISK.surface().nodes()[-1]
    result = disk.vcirc2(radius, params, context)
    if not flare:
        law = MassDisk('d', disk.surface(), VerticalSech2())
        np.testing.assert_allclose(
            result, law.vcirc2(radius, params | dict(hz=0.3), context),
            rtol=1e-6)
        return
    knots = np.union1d(np.linspace(0, outer, 801), vertical.knots(context))
    gravity = _disk_gravity.thick_disk_gravity(knots, radius, degree=5)
    expected = gravity.vcirc2(
        disk.surface().surface_density(gravity.radii, params, context)[None],
        vertical.shapes(gravity.radii, gravity.heights, context)[None])
    np.testing.assert_allclose(result, expected, rtol=1e-6)


@pytest.mark.parametrize('surface', ['exponential', 'nodewise'])
def test_forces_of_disks_as_thick_as_a_flaring_component(surface):
    # Off their plane, at several radii: those of the pull of their
    # rings out to 40 rd (an exponential disk, of its tables to about
    # 1e-3) or to its last node
    context = MassContext(1, 1, 0, 0, dict(hi=Layers(flare=1)))
    vertical = VerticalComponent('hi')
    if surface == 'exponential':
        disk = MassDisk('d', SurfaceExponential(), vertical)
        params, outer, rtol = dict(log_m=10.3, rd=0.4), 16.0, 2e-3
    else:
        disk = MassDisk('d', NODEWISE_DISK.surface(), vertical)
        params, outer, rtol = dict(log_sigma=NODEWISE_SIGMA), 10.0, 1e-9
    R = np.array([0.3, 1.0, 2.0, 4.0, 8.0])
    z = np.array([0.1, 0.4, 1.0, 0.25, 2.0])
    knots = np.union1d(np.linspace(0, outer, 801), vertical.knots(context))
    for axis, result in zip('Rz', disk.forces(R, z, params, context)):
        rings = _disk_forces.disk_force(axis, knots, R, z, degree=5)
        sigma = disk.surface().surface_density(rings.radii, params, context)
        expected = rings.thick(
            sigma[None],
            vertical.shapes(rings.radii, rings.heights, context)[None],
            lambda r, h: vertical.shapes(r, h, context)[None])
        np.testing.assert_allclose(result, expected, rtol=rtol)


def sphere_integral(density, radius, epsrel=1e-10):
    """
    The integral of a density(R, z) over the sphere of a radius about
    the centre (in spherical coordinates, and even in z): 4 pi
    int_0^radius s^2 int_0^1 density(s sqrt(1 - mu^2), s mu) dmu ds.
    """
    def shell(mu, s):
        return s ** 2 * float(density(s * np.sqrt(1 - mu ** 2), s * mu))
    return 4 * np.pi * scipy.integrate.dblquad(
        shell, 0, radius, 0, 1, epsabs=0, epsrel=epsrel)[0]


@pytest.mark.parametrize(
    'vertical', ['thin', 'exponential', 'sech2', 'sech', 'gauss'])
def test_disks_enclose_the_mass_of_their_density_within_spheres(vertical):
    # Thin: M (1 - (1 + x) exp(-x)), x = r / rd; thick: the integral of
    # its density over the sphere
    disk = exponential_disk(vertical)
    params = dict(log_m=10, rd=2, hz=0.4)
    radius = np.array([0.5, 3, 12])
    if vertical == 'thin':
        x = radius / 2
        expected = 1e10 * (1 - (1 + x) * np.exp(-x))
    else:
        expected = [sphere_integral(
            lambda R, z: disk.density(R, z, params, CONTEXT), r)
            for r in radius]
    np.testing.assert_allclose(
        disk.enclosed_mass(radius, params, CONTEXT), expected, rtol=1e-8)


@pytest.mark.parametrize('fwhm', [2, 0.1, 0.02])
def test_gaussian_rings_hold_their_mass(fwhm):
    # Within a cylinder, in closed form: of any width, all of it far
    # beyond its peak, and in cells about its peak, the differences
    disk = MassDisk('ring', SurfaceGaussRing(), VerticalThin())
    params = dict(log_m=9, r_peak=10, fwhm=fwhm)
    radius = np.array([5, 9.9, 10, 10.1, 50])

    def ring(R):
        return 2 * np.pi * R * float(
            disk.surface_density(R, params, CONTEXT))
    expected = [scipy.integrate.quad(
        ring, 0, r, points=[10.0] if r > 10 else None, epsabs=0,
        epsrel=1e-12, limit=400)[0] for r in radius]
    masses = disk.enclosed_mass(radius, params, CONTEXT)
    np.testing.assert_allclose(masses, expected, rtol=1e-10, atol=1e-3)
    assert masses[-1] == pytest.approx(1e9, rel=1e-12)
    cells = disk.cell_masses(
        np.concatenate(([0], radius)), np.array([0.0, 1]), params, CONTEXT)
    np.testing.assert_allclose(
        np.cumsum(cells[:, 0]), masses, rtol=1e-12, atol=1e-3)


def test_gaussian_rings_are_thin_only_and_not_cached():
    # A thick ring is refused; its forces, of nodes that change with its
    # parameters, keep nothing in the cache (they would push out the
    # weights of the other disks)
    with pytest.raises(ValueError, match="thin only"):
        MassModel([MassDisk('ring', SurfaceGaussRing(), VerticalSech2())])
    disk = MassDisk('ring', SurfaceGaussRing(), VerticalThin())
    before = list(_cache._cache)
    disk.forces(np.array([3.0, 9]), np.array([0.5, 1]),
                dict(log_m=9, r_peak=7.3, fwhm=1.7), CONTEXT)
    assert list(_cache._cache) == before


def test_thin_nodewise_disks_have_the_mass_of_their_cells():
    # Linear between its nodes, where it bends: exactly, in cells that
    # hold the bends
    nodes = [1.0, 2, 5, 10]
    disk = nodewise_disk(nodes)
    params = dict(log_sigma=[8, 7.8, 7.5])
    edges = np.array([0.0, 3, 6, 9, 12])

    def ring(R):
        return 2 * np.pi * R * float(
            disk.surface_density(R, params, CONTEXT))
    expected = [scipy.integrate.quad(
        ring, a, b, points=nodes, epsabs=0, epsrel=1e-12, limit=200)[0]
        for a, b in zip(edges[:-1], edges[1:])]
    np.testing.assert_allclose(
        disk.cell_masses(edges, np.array([0.0, 1]), params, CONTEXT)[:, 0],
        expected, rtol=1e-12)


def test_exponential_disks_pull_as_points_far_out():
    # Near the ends of its tables (866 and 1000 rd) and beyond, as a
    # point of its mass, to the precision of its tables there
    R = np.array([500.0, 800, 870, 950, 1000, 2000])
    force = _exponential.exponential_force('R', R, np.ones(R.shape), 1.0)
    np.testing.assert_allclose(
        force.thin(1e10), -G * 1e10 * R / np.hypot(R, 1) ** 3, rtol=1e-3)


@pytest.mark.parametrize('vertical', ['thin', 'exponential'])
def test_nodewise_disks_enclose_their_mass_of_every_radius(vertical):
    # Linear between its nodes, where it bends: 2 pi int Sigma(R) s(R,
    # sqrt(r^2 - R^2)) R dR, between the nodes; all of it beyond them
    nodes = [0.0, 0.3, 0.6, 1.2]
    disk = MassDisk('d', SurfaceNodewise(nodes), LAWS[vertical]())
    params = dict(log_sigma=[8, 7.8, 7.5], hz=0.05)
    radius = np.array([0.1, 0.45, 0.9, 1.2, 50.0, 1e4])

    def mass(r):
        def ring(R):
            sigma = disk.surface().surface_density(R, params, CONTEXT)
            height = np.sqrt(max(r ** 2 - R ** 2, 0))
            share = disk.vertical().share_within(R, height, params, CONTEXT)
            return 2 * np.pi * R * sigma * share
        return scipy.integrate.quad(
            ring, 0, min(r, nodes[-1]), epsabs=0, epsrel=1e-12, limit=200,
            points=[node for node in nodes[1:-1] if node < r])[0]
    np.testing.assert_allclose(
        disk.enclosed_mass(radius, params, CONTEXT),
        [mass(r) for r in radius], rtol=1e-10)


def test_disks_as_thick_as_a_component_enclose_their_density():
    # Of two flaring layers: the integral of its density over the
    # sphere, 2 pi int R int_-h^h rho dz dR (h = sqrt(r^2 - R^2)), with
    # R = r sin(phi), by Gauss-Legendre rules between its subnodes,
    # where its shape bends
    context = MassContext(1, 1, 0, 0, dict(hi=Layers(flare=1)))
    vertical = VerticalComponent('hi')
    disk = MassDisk('d', SurfaceExponential(), vertical)
    params = dict(log_m=10, rd=2)
    radius = 4.0
    t, w = np.polynomial.legendre.leggauss(60)
    knots = vertical.knots(context)
    edges = np.arcsin(np.union1d([0, radius], knots[knots < radius]) / radius)
    expected = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        phi = (a + b) / 2 + (b - a) / 2 * t
        R, h = radius * np.sin(phi), radius * np.cos(phi)
        z = h[:, None] * (1 + t) / 2
        rho = disk.density(
            np.broadcast_to(R[:, None], z.shape), z, params, context)
        column = h * (rho @ w)
        expected += 2 * np.pi * (b - a) / 2 * np.sum(w * R * column * h)
    np.testing.assert_allclose(
        disk.enclosed_mass(radius, params, context), expected, rtol=1e-7)


@pytest.mark.parametrize('q', [0.3, 1.0, 2.0])
def test_flattened_spheroids_enclose_the_mass_of_their_density(q):
    # Oblate, a sphere and prolate: the integral of the density over the
    # sphere; at q = 1, the mass of the profile
    profile, params = SPHERES[1]
    flat = spheroid(profile, ShapeFlattened())
    params = params | dict(q=q)
    radius = np.array([0.5, 4, 30])
    expected = [sphere_integral(
        lambda R, z: flat.density(R, z, params, CONTEXT), r) for r in radius]
    np.testing.assert_allclose(
        flat.enclosed_mass(radius, params, CONTEXT), expected, rtol=1e-8)
    if q == 1:
        np.testing.assert_allclose(
            flat.enclosed_mass(radius, params, CONTEXT),
            at(profile, params).enclosed_mass(radius),
            rtol=1e-12)
