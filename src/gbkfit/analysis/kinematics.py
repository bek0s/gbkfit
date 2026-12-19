"""
Measurements of the kinematics of a galaxy from its maps: the global
kinematic position angle of a velocity field, by its symmetrisation
(Krajnovic et al. 2006, Appendix C, as PaFit); kinemetry (Krajnovic et
al. 2006), the harmonic expansion of a map along the ellipses that fit
it best, ring by ring; and the pattern speed, by the method of Tremaine
& Weinberg (1984), from the flux and velocity maps.
"""

import dataclasses
import math

import numpy as np
import numpy.typing as npt
import scipy.optimize

from ._fields import (
    Field, errors_like, galaxy_axes, galaxy_coords, reflections, spacing)


__all__ = [
    'KinematicPA',
    'Kinemetry',
    'PatternSpeed',
    'kinematic_pa',
    'kinemetry',
    'pattern_speed',
]


# The points along each ellipse, at even steps of the eccentric anomaly
_SAMPLES = 100
# The grid of position angles (degrees, over 180) and axis ratios that
# start the fit of the ellipse of each ring
_GRID_PA = np.arange(0, 180, 10.0)
_GRID_Q = np.arange(0.1, 1.01, 0.1)
# The least axis ratio of an ellipse
_MIN_Q = 0.05
# The misfit of each term of an ellipse that the map does not cover
_UNCOVERED = 1e10



@dataclasses.dataclass(frozen=True)
class KinematicPA:
    """
    The global kinematic position angle of a velocity field
    (see kinematic_pa).

    Attributes
    ----------
    pa : float
        The position angle (degrees, in [0, 360)) of the receding half
        of the major axis, as that of the models (posa): from +y towards
        -x.
    pa_error : float
        Its error (degrees; see kinematic_pa).
    systemic : float
        The systemic velocity: the median of the field, corrected by the
        median difference between the field and its symmetrisation.
    angles, chi2 : np.ndarray
        The angles tried (degrees, in [0, 180)) and the chi-square of
        each.
    """
    pa: float
    pa_error: float
    systemic: float
    angles: np.ndarray
    chi2: np.ndarray



@dataclasses.dataclass(frozen=True)
class Kinemetry:
    """
    The kinemetry of a map (see kinemetry): of each ring, the ellipse
    that fits the map best and the harmonic expansion of the map along
    it, of psi the eccentric anomaly from the major axis (towards the
    position angle):

        K(psi) = A0 + sum_n (A_n sin(n psi) + B_n cos(n psi))

    NaN in the rings that the map does not cover.

    Attributes
    ----------
    radii : np.ndarray
        The semi-major axes of the rings.
    pa : np.ndarray
        The position angle of each ring (degrees, as that of the models:
        from +y towards -x), of the receding side for an odd map.
    q : np.ndarray
        The axis ratio of each ring.
    a0 : np.ndarray
        A0 of each ring (e.g. the systemic velocity of a velocity
        field).
    a, b : np.ndarray
        A_n and B_n of each ring (rings, n = 1 to nterms).
    coverage : np.ndarray
        The fraction of each ellipse with values of the map.
    """
    radii: np.ndarray
    pa: np.ndarray
    q: np.ndarray
    a0: np.ndarray
    a: np.ndarray
    b: np.ndarray
    coverage: np.ndarray

    def k(self) -> np.ndarray:
        """
        Return the amplitudes k_n = sqrt(A_n^2 + B_n^2) of each ring
        (rings, n = 1 to nterms): k1, the rotation of a velocity field,
        and k5 / k1, its departure from simple rotation.
        """
        return np.hypot(self.a, self.b)



@dataclasses.dataclass(frozen=True)
class PatternSpeed:
    """
    The pattern speed of a galaxy (see pattern_speed).

    Attributes
    ----------
    omega_sini : float
        Omega_p sin(i): the slope of <V> against <X> over the slits (in
        the units of the velocities per those of the coordinates, e.g.
        km/s/arcsec); positive for a pattern that turns as a disk whose
        receding side is at the position angle.
    omega_sini_error : float
        Its error (1 sigma), from the scatter of the slits about the
        line.
    omega, omega_error : float or None
        Omega_p and its error, if the inclination is given.
    intercept : float
        The intercept of the line (0 for the right systemic velocity and
        centre).
    offsets : np.ndarray
        The offset of each slit from the major axis.
    x, v : np.ndarray
        <X> and <V> of each slit: the flux-weighted means of the
        position along the major axis and of the velocity (less the
        systemic).
    """
    omega_sini: float
    omega_sini_error: float
    omega: float | None
    omega_error: float | None
    intercept: float
    offsets: np.ndarray
    x: np.ndarray
    v: np.ndarray



def kinematic_pa(
        values: npt.ArrayLike,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        centre: tuple[float, float],
        errors: npt.ArrayLike | None = None,
        step: float = 0.5,
        maxd: float | None = None
) -> KinematicPA:
    """
    Return the global kinematic position angle of a velocity field, as
    Krajnovic et al. (2006, Appendix C) and PaFit: for each angle, the
    chi-square between the field (less its median) and its
    symmetrisation about the axes of that angle (the mean of the field
    and of its reflections about the major axis, and of the other sign
    about the minor axis and through the centre: see asymmetry_maps);
    the angle of the least chi-square (refined by a parabola), turned to
    the receding side. Its error, as PaFit's: with the chi-square scaled
    to a reduced one of 1, a third of the half-width of the angles
    within

        Delta chi^2 = 9 + 3 sqrt(2 N)

    of the least (N the number of values; the 3-sigma range of Krajnovic
    et al. 2006), and at least half a step. PaFit calls it 1 sigma; it
    is conservative (some 1.6 to 2.7 times the scatter of the angles of
    fields of noise).

    Parameters
    ----------
    values : ArrayLike
        The velocity field (NaN where it has no value): of a regular
        grid, or of bins.
    x, y : ArrayLike
        The positions of its points (see asymmetry_maps).
    centre : tuple of float
        The centre (x, y) of the galaxy.
    errors : ArrayLike, optional
        The errors of the values (1 without; the values of errors that
        are not finite and positive are left out).
    step : float, optional
        The step of the angles tried (degrees; that of a whole number of
        steps in 180 degrees).
    maxd : float, optional
        The farthest a reflected point may be from the nearest point
        with a value (see asymmetry_maps).

    Returns
    -------
    KinematicPA
        The position angle.

    Raises
    ------
    ValueError
        If the shapes differ, the field has fewer than three values, or
        the step is not in (0, 90].

    References
    ----------
    Krajnovic, D., Cappellari, M., de Zeeuw, P. T., & Copin, Y. 2006,
        MNRAS, 366, 787
    """
    if not 0 < step <= 90:
        raise ValueError(f"step must be in (0, 90]; it is {step}")
    values = np.asarray(values, dtype=float)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    field = Field(values, x, y, maxd)
    e = errors_like(errors, values)
    with np.errstate(invalid='ignore'):
        good = np.isfinite(values) & np.isfinite(e) & (e > 0)
    median = float(np.nanmedian(values))
    f = values - median
    points = x[good], y[good]

    def symmetrised(angle: float) -> np.ndarray:
        # Of the field less its median: odd about the minor axis and
        # through the centre
        mirrors = reflections(*points, centre, angle)
        return np.nanmean([
            f[good], field(*mirrors['major']) - median,
            median - field(*mirrors['minor']),
            median - field(*mirrors['rotation'])], axis=0)

    # A whole number of steps in 180 degrees, for the parabola round it
    nangles = max(round(180 / step), 2)
    step = 180 / nangles
    angles = np.arange(nangles) * step
    chi2 = np.array([
        np.sum(((f[good] - symmetrised(angle)) / e[good]) ** 2)
        for angle in angles])
    best = int(np.argmin(chi2))
    # A parabola through the least and its neighbours, round 180
    # degrees
    lo, mid, hi = chi2[best - 1], chi2[best], chi2[(best + 1) % len(chi2)]
    curvature = lo - 2 * mid + hi
    shift = 0.5 * (lo - hi) / curvature if curvature > 0 else 0.0
    angle = angles[best] + step * float(np.clip(shift, -1, 1))
    n = int(good.sum())
    scaled = (chi2 - chi2.min()) * n / max(chi2.min(), np.finfo(float).tiny)
    inside = angles[scaled <= 9 + 3 * math.sqrt(2 * n)]
    # The half-width of the angles inside, about the best, round 180
    offsets = (inside - angles[best] + 90) % 180 - 90
    error = max((offsets.max() - offsets.min()) / 2 / 3, step / 2)
    along, _ = galaxy_coords(*points, centre, angle)
    if np.mean(f[good] * np.sign(along)) < 0:
        angle += 180
    systemic = median + float(np.median(f[good] - symmetrised(angle)))
    return KinematicPA(
        pa=angle % 360, pa_error=float(error), systemic=systemic,
        angles=angles, chi2=chi2)



def kinemetry(
        values: npt.ArrayLike,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        centre: tuple[float, float],
        radii: npt.ArrayLike | None = None,
        odd: bool = True,
        nterms: int = 5,
        cover: float = 0.75,
        maxd: float | None = None
) -> Kinemetry:
    """
    Return the kinemetry of a map (Krajnovic et al. 2006): for each
    ring, the ellipse (position angle and axis ratio, about the given
    centre) that fits the map best, and the harmonic expansion of the
    map along it (see Kinemetry). The best ellipse of an odd map (e.g. a
    velocity field) makes A1, A3 and B3 least, that of an even one
    (e.g. a dispersion or flux map) A1, B1, A2 and B2: by least squares,
    from the best of a grid of angles and axis ratios. The map is
    sampled at 100 points along each ellipse, interpolated linearly
    between its points with values (see asymmetry_maps); a ring of which
    less than cover of the points have values is not fitted.

    Parameters
    ----------
    values : ArrayLike
        The map (NaN where it has no value): of a regular grid, or of
        bins.
    x, y : ArrayLike
        The positions of its points (see asymmetry_maps).
    centre : tuple of float
        The centre (x, y) of the galaxy.
    radii : ArrayLike, optional
        The semi-major axes of the rings: by default, from the spacing
        of the map, by steps of 10% (at least the spacing), to the
        farthest point with a value.
    odd : bool, optional
        Whether the map is odd (e.g. a velocity field) or even.
    nterms : int, optional
        The number of harmonics, at least 3.
    cover : float, optional
        The least fraction of an ellipse with values, in (0, 1].
    maxd : float, optional
        The farthest a point of an ellipse may be from the nearest point
        with a value (see asymmetry_maps).

    Returns
    -------
    Kinemetry
        The kinemetry.

    Raises
    ------
    ValueError
        If the shapes differ, the map has fewer than three values,
        nterms is less than 3, or cover is not in (0, 1].

    References
    ----------
    Krajnovic, D., Cappellari, M., de Zeeuw, P. T., & Copin, Y. 2006,
        MNRAS, 366, 787
    """
    if nterms < 3:
        raise ValueError(f"nterms must be at least 3; it is {nterms}")
    if not 0 < cover <= 1:
        raise ValueError(f"cover must be in (0, 1]; it is {cover}")
    values = np.asarray(values, dtype=float)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    field = Field(values, x, y, maxd)
    if radii is None:
        radii = _default_radii(values, x, y, centre, field.maxd())
    radii = np.asarray(radii, dtype=float)
    psi = np.linspace(0, 2 * np.pi, _SAMPLES, endpoint=False)
    n = np.arange(1, nterms + 1)
    design = np.column_stack([
        np.ones_like(psi), np.sin(np.outer(psi, n)),
        np.cos(np.outer(psi, n))])
    # The terms that the best ellipse makes least: A1, A3, B3 of an odd
    # map, A1, B1, A2, B2 of an even one; columns of the design
    least = [1, 3, nterms + 3] if odd else [1, nterms + 1, 2, nterms + 2]

    def expansion(
            radius: float, pa: float, q: float
    ) -> tuple[np.ndarray | None, float]:
        """The coefficients along an ellipse, and its coverage."""
        major, minor = galaxy_axes(pa)
        along, across = radius * np.cos(psi), radius * q * np.sin(psi)
        samples = field(
            centre[0] + along * major[0] + across * minor[0],
            centre[1] + along * major[1] + across * minor[1])
        good = np.isfinite(samples)
        coverage = good.mean()
        if coverage < cover:
            return None, coverage
        coefficients, *_ = np.linalg.lstsq(
            design[good], samples[good], rcond=None)
        return coefficients, coverage

    def misfit(params: np.ndarray, radius: float) -> np.ndarray:
        coefficients, _ = expansion(radius, *params)
        if coefficients is None:
            return np.full(len(least), _UNCOVERED)
        return coefficients[least]

    rows = []
    for radius in radii:
        starts = [(pa, q) for pa in _GRID_PA for q in _GRID_Q]
        costs = [np.sum(misfit(np.array(s), radius) ** 2) for s in starts]
        best = np.array(starts[int(np.argmin(costs))])
        # No start covered by the map
        if np.min(costs) >= _UNCOVERED ** 2:
            rows.append(None)
            continue
        fit = scipy.optimize.least_squares(
            misfit, best, args=(radius,),
            bounds=([best[0] - 90, _MIN_Q], [best[0] + 90, 1.0]))
        pa, q = fit.x
        coefficients, coverage = expansion(radius, pa, q)
        if coefficients is None:
            rows.append(None)
            continue
        # An odd map: the receding side, where B1 > 0
        if odd and coefficients[nterms + 1] < 0:
            pa += 180
            coefficients, coverage = expansion(radius, pa, q)
        rows.append((pa % 360 if odd else pa % 180, q, coefficients, coverage))
    return _collect(radii, rows, nterms)



def pattern_speed(
        flux: npt.ArrayLike,
        velocity: npt.ArrayLike,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        centre: tuple[float, float],
        pa: float,
        incl: float | None = None,
        systemic: float = 0.0,
        width: float | None = None,
        offsets: npt.ArrayLike | None = None
) -> PatternSpeed:
    """
    Return the pattern speed of a galaxy by the method of Tremaine &
    Weinberg (1984): along slits parallel to its major axis, the
    flux-weighted means of the position along the axis, <X>, and of the
    velocity less the systemic, <V>, which a pattern that turns at
    Omega_p makes

        <V> = Omega_p sin(i) <X>

    Omega_p sin(i) is the slope of the straight line fitted to the slits
    (with an intercept, which takes errors of the systemic velocity and
    of the centre; as Merrifield & Kuijken 1995). The tracer must obey
    the continuity equation (e.g. old stars), and the points of the maps
    be of equal areas (e.g. pixels). A point on the edge between two
    slits is in the one of the greater offset.

    Parameters
    ----------
    flux, velocity : ArrayLike
        The flux and the velocity at the points (NaN where none).
    x, y : ArrayLike
        The positions of the points (see asymmetry_maps).
    centre : tuple of float
        The centre (x, y) of the galaxy.
    pa : float
        The position angle (degrees) of its major axis, as that of the
        models: from +y towards -x.
    incl : float, optional
        Its inclination (degrees), for Omega_p.
    systemic : float, optional
        Its systemic velocity.
    width : float, optional
        The width of the slits: by default, the spacing of the points.
    offsets : ArrayLike, optional
        The offsets of the slits from the major axis: by default, every
        width across the points.

    Returns
    -------
    PatternSpeed
        The pattern speed.

    Raises
    ------
    ValueError
        If the shapes differ, or fewer than three slits have flux.

    References
    ----------
    Tremaine, S., & Weinberg, M. D. 1984, ApJ, 282, L5
    Merrifield, M. R., & Kuijken, K. 1995, MNRAS, 274, 933
    """
    flux, velocity, x, y = (
        np.asarray(a, dtype=float) for a in (flux, velocity, x, y))
    if not flux.shape == velocity.shape == x.shape == y.shape:
        raise ValueError(
            f"the flux, the velocity and the coordinates must have one "
            f"shape; they are {flux.shape}, {velocity.shape}, {x.shape} "
            f"and {y.shape}")
    good = (np.isfinite(flux) & np.isfinite(velocity)
            & np.isfinite(x) & np.isfinite(y))
    flux, velocity = flux[good], velocity[good] - systemic
    along, across = galaxy_coords(x[good], y[good], centre, pa)
    if width is None:
        width = spacing(x[good], y[good])
    if offsets is None:
        reach = np.max(np.abs(across))
        offsets = np.arange(-reach, reach + width / 2, width)
    rows = []
    for offset in np.asarray(offsets, dtype=float):
        # Half-open, so that no point is in two slits
        distance = across - offset
        inside = (-width / 2 <= distance) & (distance < width / 2)
        total = flux[inside].sum()
        if inside.any() and total != 0:
            rows.append((
                offset, np.sum(flux[inside] * along[inside]) / total,
                np.sum(flux[inside] * velocity[inside]) / total))
    if len(rows) < 3:
        raise ValueError(
            f"fewer than three slits have flux ({len(rows)}): too few to "
            f"fit the line")
    offsets, mean_x, mean_v = map(np.array, zip(*rows))
    (slope, intercept), covariance = np.polyfit(mean_x, mean_v, 1, cov=True)
    error = float(np.sqrt(covariance[0, 0]))
    omega = omega_error = None
    if incl is not None:
        sin_i = np.sin(np.radians(incl))
        omega, omega_error = float(slope / sin_i), error / sin_i
    return PatternSpeed(
        omega_sini=float(slope), omega_sini_error=error, omega=omega,
        omega_error=omega_error, intercept=float(intercept),
        offsets=offsets, x=mean_x, v=mean_v)



def _default_radii(
        values: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        centre: tuple[float, float],
        spacing: float
) -> np.ndarray:
    """
    Return the semi-major axes of the rings of a map: from its spacing,
    by steps of 10% (at least the spacing), to its farthest point with a
    value.
    """
    good = np.isfinite(values)
    farthest = float(np.max(np.hypot(
        x[good] - centre[0], y[good] - centre[1])))
    radii = [spacing]
    while True:
        following = max(radii[-1] * 1.1, radii[-1] + spacing)
        if following > farthest:
            return np.array(radii)
        radii.append(following)



def _collect(
        radii: np.ndarray,
        rows: list[tuple[float, float, np.ndarray, float] | None],
        nterms: int
) -> Kinemetry:
    """Return the kinemetry of the rings (None: not fitted)."""
    pa, q, a0, coverage = (np.full(len(radii), np.nan) for _ in range(4))
    a, b = (np.full((len(radii), nterms), np.nan) for _ in range(2))
    for i, row in enumerate(rows):
        if row is None:
            continue
        pa[i], q[i], coefficients, coverage[i] = row
        a0[i] = coefficients[0]
        a[i] = coefficients[1:nterms + 1]
        b[i] = coefficients[nterms + 1:]
    return Kinemetry(
        radii=radii, pa=pa, q=q, a0=a0, a=a, b=b, coverage=coverage)
