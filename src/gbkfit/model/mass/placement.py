"""
Where a galaxy places its mass on the sky (SkyPlacement): the centre and
the plane of its mass (MassPlace), and the components that its mass
follows (the disks by their rings, the spheroids by their axes); the
contract of the mass components that lay out their mass there
(SkyProjected); and how a sheet in a plane or the projection of a
spheroid is stretched onto the sky. Positions are in the frame of the
layers (kpc, see sky).
"""

import dataclasses
import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, NamedTuple, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from gbkfit.params import ParamValues
from .sky import SkyLayer

if TYPE_CHECKING:
    from .base import MassContext


__all__ = [
    'MassPlace',
    'MassPlane',
    'RingGeometry',
    'RingPlacement',
    'SkyPlacement',
    'SkyProjected',
    'SpheroidAxis',
    'plane_tilt',
    'projected_ratio'
]


class MassPlane(NamedTuple):
    """
    The plane of the mass of a galaxy (see MassPlace): its position
    angle and inclination (degrees), as those of disks.
    """
    posa: float
    incl: float


class MassPlace(NamedTuple):
    """
    Where the mass of a galaxy is on the sky (see MassModel.place): its
    centre (x, y; arcsec, in the frame of the parameters of the galaxy)
    and its plane, each None if it has none (no mass component lies at
    it, or in it: see MassModel.takes_mass_centre and takes_mass_plane;
    e.g. no plane for a halo and a point mass, and neither for parts
    that all follow components, which lie on them).
    """
    centre: tuple[float, float] | None
    plane: MassPlane | None


class SpheroidAxis(NamedTuple):
    """
    Where a spheroid of a galaxy is: its centre (x, y; kpc, see the
    module), and the position angle and inclination (degrees) of its
    axis, None for a sphere.
    """
    x: float
    y: float
    posa: float | None
    incl: float | None


@dataclasses.dataclass(frozen=True, eq=False)
class RingGeometry:
    """
    Where rings of a disk of a galaxy are, as the disk draws them, at
    the radii asked (see RingPlacement): each ring's centre (x, y; kpc,
    see sky), the position angle and inclination (degrees) of its
    plane, and its vertical distortions (those of order 0 and 1, the
    displacement of each point of the ring along the normal of its
    plane: lift + tilt_x x_d + tilt_y y_d, x_d along its major axis and
    y_d 90 degrees from it in its plane, as the coordinates of the plane
    of a disk): its lift (kpc) and the slopes of its tilt (kpc per kpc).
    The rings of a disk of distortions of higher orders are not ellipses
    on the sky, and have no geometry here.

    Attributes
    ----------
    x, y, posa, incl, lift, tilt_x, tilt_y : np.ndarray
        Of each ring (see above).
    """
    x: np.ndarray
    y: np.ndarray
    posa: np.ndarray
    incl: np.ndarray
    lift: np.ndarray
    tilt_x: np.ndarray
    tilt_y: np.ndarray


class RingPlacement(Protocol):
    """Where the rings of a disk of a galaxy are (see RingGeometry)."""

    def rings(self, radii: np.ndarray) -> RingGeometry:
        """
        Return the geometry of its rings at the radii (kpc, in their
        planes), as the disk draws them: of each, its parameters
        interpolated as the disk interpolates them, and beyond its first
        and last rings, those of its first and last.
        """
        ...


@dataclasses.dataclass(frozen=True, eq=False)
class SkyPlacement:
    """
    Where a galaxy places its mass on the sky: where the mass is (its
    centre and its plane, if it has them; see MassPlace), and the
    components that its mass follows (the disks by their rings, the
    spheroids by their axes), by name. A mass component that follows a
    component takes its geometry (see rings and axis); the others lie at
    the centre of the mass (see centre), in its plane if they are not
    round (see plane).

    Attributes
    ----------
    mass_centre : tuple of float or None
        The centre of the mass (kpc, see sky), if it has one.
    mass_plane : MassPlane or None
        The plane of the mass, if it has one.
    disks : Mapping
        The rings of each disk, by the name of its component.
    spheroids : Mapping
        The axis of each spheroid, by the name of its component.
    """
    mass_centre: tuple[float, float] | None = None
    mass_plane: MassPlane | None = None
    disks: Mapping[str, RingPlacement] = dataclasses.field(
        default_factory=dict)
    spheroids: Mapping[str, SpheroidAxis] = dataclasses.field(
        default_factory=dict)

    def rings(self, component: str, radii: np.ndarray) -> RingGeometry:
        """
        Return the geometry of the rings of the disk of a component at
        the radii (kpc; see RingPlacement).

        Raises
        ------
        ValueError
            If the placement has no disk of the name.
        """
        if component not in self.disks:
            raise ValueError(
                f"the mass follows the disk {component!r}, which does not "
                f"place it; the disks that do: {list(self.disks)}")
        return self.disks[component].rings(np.asarray(radii, dtype=float))

    def axis(self, component: str) -> SpheroidAxis:
        """
        Return the axis of the spheroid of a component.

        Raises
        ------
        ValueError
            If the placement has no spheroid of the name.
        """
        if component not in self.spheroids:
            raise ValueError(
                f"the mass follows the spheroid {component!r}, which does "
                f"not place it; the spheroids that do: "
                f"{list(self.spheroids)}")
        return self.spheroids[component]

    def centre(self) -> tuple[float, float]:
        """
        Return the centre of the mass (kpc).

        Raises
        ------
        ValueError
            If the mass has no centre (see MassPlace).
        """
        if self.mass_centre is None:
            raise ValueError(
                "a mass component lies at the centre of the mass of its "
                "galaxy, which has none (see MassModel.takes_mass_centre)")
        return self.mass_centre

    def plane(self) -> MassPlane:
        """
        Return the plane of the mass.

        Raises
        ------
        ValueError
            If the mass has no plane (see MassPlace).
        """
        if self.mass_plane is None:
            raise ValueError(
                "a mass component lies in the plane of the mass of its "
                "galaxy, which has none (see MassModel.takes_mass_plane)")
        return self.mass_plane


def plane_normal(posa: float, incl: float) -> np.ndarray:
    """
    Return the normal of a plane of the given position angle and
    inclination (degrees, as those of disks).

    Parameters
    ----------
    posa, incl : float
        The position angle and the inclination (degrees).

    Returns
    -------
    np.ndarray
        The unit normal in 3d: along the sky x and y (as the normals of
        layers, see sky) and the line of sight.
    """
    p, i = math.radians(posa), math.radians(incl)
    return np.array([
        math.sin(i) * math.cos(p), math.sin(i) * math.sin(p), math.cos(i)])


def plane_tilt(
        first: tuple[float, float], second: tuple[float, float]
) -> float:
    """
    Return the angle between two planes.

    Parameters
    ----------
    first, second : tuple of float
        The position angle and the inclination (degrees) of each.

    Returns
    -------
    float
        The angle (degrees, from 0 to 90) between them, atan2(|n1 x n2|,
        |n1 . n2|) of their normals (see plane_normal): exact for planes
        that agree but for the last bits (unlike the arc cosine of n1 .
        n2).
    """
    n1, n2 = plane_normal(*first), plane_normal(*second)
    return math.degrees(math.atan2(
        float(np.linalg.norm(np.cross(n1, n2))), abs(float(n1 @ n2))))


@runtime_checkable
class SkyProjected(Protocol):
    """
    A mass component that can lay out its mass on the sky (see the
    module): every mass component but those that do not say where their
    mass is (tables of circular velocities, and functions of the user).
    """

    def takes_mass_centre(self) -> bool:
        """
        Check whether its layers lie at the centre of the mass of its
        galaxy (see SkyPlacement.centre), which its mass model then has
        (see MassModel.takes_mass_centre): not those of a component that
        it follows, which lie on it.
        """
        ...

    def takes_mass_plane(self) -> bool:
        """
        Check whether its layers lie in the plane of the mass of its
        galaxy (see SkyPlacement.plane), which its mass model then has
        (see MassModel.takes_mass_plane); only those that lie at its
        centre can (see takes_mass_centre).
        """
        ...

    def sky_layers(
            self,
            params: ParamValues,
            context: MassContext,
            placement: SkyPlacement
    ) -> tuple[SkyLayer, ...]:
        """
        Return its layers on the sky.

        Parameters
        ----------
        params : ParamValues
            The values of its parameters, by name.
        context : MassContext
            Its context (see MassComponent.vcirc2), of a galaxy with a
            distance.
        placement : SkyPlacement
            Where its galaxy places its mass.

        Returns
        -------
        tuple of SkyLayer
            Its layers.

        Raises
        ------
        ModelEvaluationError
            If the values give no layers (e.g. a projected mass that is
            infinite, or a placement that disagrees).
        """
        ...


def projected_ratio(q: npt.ArrayLike, incl: float) -> np.ndarray:
    """
    Return the axis ratio q' of the projection of a spheroid: q'^2 =
    cos^2(incl) + q^2 sin^2(incl), complete the square of m^2 along the
    line of sight (face-on 1, edge-on q).

    Parameters
    ----------
    q : array_like
        The axis ratio of the spheroid (its height over its width).
    incl : float
        The inclination of its axis (degrees).

    Returns
    -------
    np.ndarray
        The axis ratio of its projection, of the shape of q.
    """
    i = np.radians(incl)
    return np.sqrt(np.cos(i) ** 2 + np.asarray(q) ** 2 * np.sin(i) ** 2)


def plane_stretch(
        plane: MassPlane
) -> tuple[float, tuple[float, float], tuple[float, float]]:
    """
    Return how a sheet in a plane is laid out on the sky.

    Parameters
    ----------
    plane : MassPlane
        The plane.

    Returns
    -------
    tuple
        The position angle of its major axis (degrees), its stretch (1
        and |cos(incl)|) and the normal of the plane (see sky).
    """
    p, i = math.radians(plane.posa), math.radians(plane.incl)
    return (plane.posa, (1.0, abs(math.cos(i))),
            (math.sin(i) * math.cos(p), math.sin(i) * math.sin(p)))


def spheroid_stretch(
        q: float, posa: float, incl: float
) -> tuple[float, tuple[float, float]]:
    """
    Return how the projection of a spheroid is laid out on the sky:
    Sigma_sph(m') / q' on the ellipses m'^2 = x'^2 + y'^2 / q'^2 (x'
    along posa, its line of nodes; see projected_ratio), so a sheet of
    Sigma_sph stretched by 1 and q' along and across posa, or by q' and
    1 across and along it if q' > 1 (a prolate spheroid, longer along
    its projected axis).

    Parameters
    ----------
    q : float
        The axis ratio of the spheroid.
    posa, incl : float
        The position angle and the inclination of its axis (degrees).

    Returns
    -------
    tuple
        The position angle of the major axis of its projection (degrees)
        and its stretch (sigma1 >= sigma2).
    """
    ratio = float(projected_ratio(q, incl))
    if ratio > 1:
        return posa + 90, (ratio, 1.0)
    return posa, (1.0, ratio)


def ring_geometry(
        placement: SkyPlacement, component: str
) -> Callable[[np.ndarray], tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Return the geometry of bands on the rings of the disk of a
    component: of each, that of its ring at the middle of the band (a
    tilted ring of the mass, as the disk is drawn between its rings to
    second order in the change of its geometry across a band): its
    centre, lifted along the normal of its plane, and the image of its
    plane on the sky, tilted by its tilt, stretched along its singular
    vectors (see RingGeometry).

    Parameters
    ----------
    placement : SkyPlacement
        Where the galaxy places its mass.
    component : str
        The name of the component.

    Returns
    -------
    Callable
        The geometry (see band_layer).
    """
    def geometry(radii: np.ndarray) -> tuple[
            np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rings = placement.rings(component, radii)
        p, i = np.radians(rings.posa), np.radians(rings.incl)
        sin_p, cos_p, sin_i, cos_i = np.sin(p), np.cos(p), np.sin(i), np.cos(i)
        normals = np.stack([sin_i * cos_p, sin_i * sin_p], axis=1)
        # The image on the sky of the plane of each ring (x_d, y_d):
        # that of transform_cpos_posa_incl_inverse, plus its tilt along
        # normal
        image = np.empty((len(radii), 2, 2))
        image[:, 0, 0] = -sin_p + normals[:, 0] * rings.tilt_x
        image[:, 0, 1] = -cos_i * cos_p + normals[:, 0] * rings.tilt_y
        image[:, 1, 0] = cos_p + normals[:, 1] * rings.tilt_x
        image[:, 1, 1] = -cos_i * sin_p + normals[:, 1] * rings.tilt_y
        vectors, stretch, _ = np.linalg.svd(image)
        major = vectors[:, :, 0]
        posa = np.degrees(np.arctan2(-major[:, 0], major[:, 1]))
        centres = np.stack([rings.x, rings.y], axis=1) \
            + rings.lift[:, None] * normals
        return centres, posa, stretch, normals
    return geometry
