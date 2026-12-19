"""
The global kinematic position angle of a velocity field, by its
symmetrisation (Krajnovic et al. 2006, Appendix C, as PaFit).
"""

import dataclasses
import math

import numpy as np
import numpy.typing as npt

from ._fields import Field, errors_like, galaxy_coords, reflections


__all__ = [
    'KinematicPA',
    'kinematic_pa'
]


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
