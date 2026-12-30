"""
The geometric parameters of the components of galaxies, and of their
mass: their centre, orientation and systemic velocity, each its own
(components that share them, and the mass, tie them in the parameter
space); the systemic velocity of a component (systemic_velocity), and
where the points of a disk are on the sky (disk_to_sky, of the turn of
the sky to its plane: plane_frame); and the turn of a galaxy that is
seen from another side (Turn).
"""

import dataclasses
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from gbkfit.params import (
    ParamDesc, ParamScalarDesc, ParamValues, ParamVectorDesc)


__all__ = [
    'Turn',
    'plane_frame'
]


# A ring that is tilted by less than this against the sky (radians) is
# face-on: its line of nodes would be made of rounding errors
_FACE_ON = 1e-6


# The geometric parameters of the components, and the warp that makes
# each of them node-wise (one value for each ring): loose (the centre
# and the systemic velocity) or tilted (the position angle and the
# inclination)
GEOMETRY_PARAMS = dict(
    vsys='loose',
    xpos='loose',
    ypos='loose',
    posa='tilted',
    incl='tilted')

# The units of the geometric parameters of the components
GEOMETRY_UNITS = dict(
    vsys='km/s',
    xpos='arcsec',
    ypos='arcsec',
    posa='deg',
    incl='deg')
# and their typical values (see ParamDesc): at the centre, inclined
_DEFAULTS = dict(vsys=0, xpos=0, ypos=0, posa=0, incl=45)
# and their titles and descriptions (see ParamDesc)
_TITLES = dict(
    vsys='Systemic velocity',
    xpos='Centre (x)',
    ypos='Centre (y)',
    posa='Position angle',
    incl='Inclination')
_DESCS = dict(
    vsys="the relativistic line-of-sight velocity of the centre (1000 "
         "km/s is at 998.34 on a radio axis, 1001.67 on an optical one)",
    xpos="the x coordinate of the centre on the sky (of a cone, its apex)",
    ypos="the y coordinate of the centre on the sky (of a cone, its apex)",
    posa="the position angle of the major axis, from north through east",
    incl="the angle of the spin axis from the line of sight (0: face-on)")


def geometry_pdesc(
        name: str, nnodes: int | None = None, desc: str | None = None
) -> ParamDesc:
    """
    Return the description of a geometric parameter
    (see GEOMETRY_UNITS): a scalar, or node-wise (one value for each of
    nnodes rings) if nnodes is given, of the description of a component,
    or the one given (e.g. of the centre of the mass). The position
    angle repeats every 360 degrees.

    Parameters
    ----------
    name : str
        The parameter (e.g. 'posa').
    nnodes : int, optional
        The number of rings, if node-wise.
    desc : str, optional
        Its description, if not that of a component.

    Returns
    -------
    ParamDesc
        The description.
    """
    title, desc = _TITLES[name], _DESCS[name] if desc is None else desc
    options: dict[str, Any] = dict(
        unit=GEOMETRY_UNITS[name], default=_DEFAULTS[name],
        period=360 if name == 'posa' else None)
    if nnodes is None:
        return ParamScalarDesc(title=title, desc=desc, **options)
    return ParamVectorDesc(nnodes, title=title, desc=desc, **options)


def systemic_velocity(params: ParamValues) -> float:
    """
    Return the systemic velocity of a component: its parameter vsys
    (the mean of its values at the nodes, if node-wise), or 0 without
    one (e.g. a disk without velocity traits).

    Parameters
    ----------
    params : ParamValues
        The values of the parameters of the component, by its own names.

    Returns
    -------
    float
        The systemic velocity (km/s).
    """
    return float(np.mean(params.get('vsys', 0.0)))


def disk_to_sky(
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray | float,
        xpos: np.ndarray | float,
        ypos: np.ndarray | float,
        posa: np.ndarray | float,
        incl: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return where points of a disk are on the sky, as the kernels place
    them (transform_cpos_posa_incl_inverse in core/sky.hpp). The
    arguments broadcast together.

    Parameters
    ----------
    x, y : numpy.ndarray
        The positions of the points in the plane of the disk (arcsec): x
        along the azimuth 0, y along the azimuth 90 degrees.
    z : numpy.ndarray or float
        Their heights above the plane (arcsec).
    xpos, ypos : numpy.ndarray or float
        The centre of the disk on the sky (arcsec).
    posa, incl : numpy.ndarray or float
        Its position angle and inclination (degrees).

    Returns
    -------
    x, y : numpy.ndarray
        The positions of the points on the sky (arcsec, as xpos and
        ypos).
    depth : numpy.ndarray
        Their depths along the line of sight (arcsec, away from the
        viewer).
    """
    # The frame turns the sky to the plane, so its transpose turns the
    # plane to the sky: each point is x, y and z times its rows
    frame = plane_frame(posa, incl)
    sky_x, sky_y, depth = (
        frame[..., 0, axis] * x + frame[..., 1, axis] * y
        + frame[..., 2, axis] * z
        for axis in range(3))
    return sky_x + xpos, sky_y + ypos, depth


def plane_frame(posa: npt.ArrayLike, incl: npt.ArrayLike) -> np.ndarray:
    """
    Return the turns of the sky to the planes of disks of position
    angles and inclinations, as the kernels turn it (transform_posa and
    transform_incl in core/sky.hpp). The arguments broadcast together.

    Parameters
    ----------
    posa, incl : array_like
        The position angles and inclinations (degrees).

    Returns
    -------
    numpy.ndarray
        The turns (3 by 3, after the shape of the arguments), whose rows
        are the axes of each plane on the sky (x, y and the line of
        sight, away from the viewer): its major axis (its line of nodes,
        x of the plane), its minor axis (y) and its normal (z).
    """
    p, i = np.radians(posa), np.radians(incl)
    p, i = np.broadcast_arrays(p, i)
    zero = np.zeros_like(p)
    return np.stack([
        np.stack([-np.sin(p), np.cos(p), zero], axis=-1),
        np.stack([-np.cos(i) * np.cos(p), -np.cos(i) * np.sin(p),
                  np.sin(i)], axis=-1),
        np.stack([np.sin(i) * np.cos(p), np.sin(i) * np.sin(p),
                  np.cos(i)], axis=-1)], axis=-2)


class TurnedRings(NamedTuple):
    """
    The orientation of the rings of a component after a turn
    (see Turn.rings).

    Attributes
    ----------
    posa, incl : numpy.ndarray
        The position angles and the inclinations (degrees). An
        inclination can be negative.
    theta0 : numpy.ndarray
        The azimuth of the line of nodes of each ring (degrees), from
        the origin of its patterns (see the native DiskArgs::theta0).
    """
    posa: np.ndarray
    incl: np.ndarray
    theta0: np.ndarray


@dataclasses.dataclass(frozen=True)
class Turn:
    """
    A turn of a galaxy as a rigid body, to see it from another side
    (see Galaxy.turn_to and Galaxy.turned).

    Attributes
    ----------
    rotation : numpy.ndarray
        The rotation (3 by 3) of x, y and the line of sight (away from
        the viewer).
    """
    rotation: np.ndarray

    def vectors(
            self,
            x: npt.ArrayLike,
            y: npt.ArrayLike,
            z: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return vectors after the turn, e.g. positions from the centre of
        the galaxy or velocities.

        Parameters
        ----------
        x, y : array_like
            Their parts on the sky.
        z : array_like
            Their parts along the line of sight.
        """
        x, y, z = (
            row[0] * np.asarray(x) + row[1] * np.asarray(y)
            + row[2] * np.asarray(z) for row in self.rotation)
        return x, y, z

    def axis(self, params: ParamValues) -> dict[str, Any]:
        """
        Return the values of the parameters of a component with one
        axis, e.g. a cone, after the turn: those given, with its posa,
        its incl and its theta0 (see TurnedRings).
        """
        rings = self.rings(params['posa'], params['incl'])
        return dict(params) | {
            name: float(values[0])
            for name, values in rings._asdict().items()}

    def rings(
            self, posa: npt.ArrayLike, incl: npt.ArrayLike
    ) -> TurnedRings:
        """
        Return the orientation of the rings of a component after the
        turn.

        The angles change smoothly from ring to ring, so that they can
        be interpolated between two rings. Where rings turn through
        face-on, the inclination changes its sign and the position angle
        stays. A ring that is face-on has no line of nodes, and takes
        the position angle of a ring beside it.

        Parameters
        ----------
        posa, incl : array_like
            The position angles and the inclinations before the turn
            (degrees), one for each ring, in order.
        """
        frames = plane_frame(np.ravel(posa), np.ravel(incl)) \
            @ self.rotation.T
        normal_x, normal_y, normal_z = frames[:, 2].T
        lines = np.arctan2(normal_y, normal_x)
        tilted = np.flatnonzero(np.hypot(normal_x, normal_y) > _FACE_ON)
        if tilted.size:
            rings = np.arange(len(frames))
            beside = np.searchsorted(tilted, rings)
            lines = lines[tilted[np.minimum(beside, tilted.size - 1)]]
        else:
            lines = np.arctan2(-frames[:, 0, 0], frames[:, 0, 1])
        lines = np.unwrap(lines, period=np.pi)
        incls = np.arctan2(
            normal_x * np.cos(lines) + normal_y * np.sin(lines), normal_z)
        nodes = np.column_stack(
            [-np.sin(lines), np.cos(lines), np.zeros_like(lines)])
        azimuths = np.arctan2(
            np.sum(frames[:, 1] * nodes, axis=1),
            np.sum(frames[:, 0] * nodes, axis=1))
        # Where the line of nodes of a ring that is nearly face-on turns
        # by an angle, the origin of the patterns stays on the sky, so
        # that theta0 changes by that angle too
        turns = np.diff(lines) * np.sign(np.cos(incls[1:]))
        steps = np.diff(azimuths) - turns
        steps -= 2 * np.pi * np.round(steps / (2 * np.pi))
        azimuths[1:] = azimuths[0] + np.cumsum(steps + turns)
        return TurnedRings(
            np.degrees(lines), np.degrees(incls), np.degrees(azimuths))
