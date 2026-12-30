"""
The components of a galaxy laid flat, and the way back to the sky.

A component that is laid flat has all its rings face-on, about one
centre. Its light is then simple to evaluate: a thin disk is an image,
and the extent of any component can be read from a coarse grid, however
thin and tilted the component is. Lifts moves each ring back to where it
is in space.
"""

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from gbkfit.model import Bounded, plane_frame
from gbkfit.params import ParamValues

from .light import SKY_ORIGIN, LoadedLight


__all__ = [
    'FlatComponent',
    'Lifts',
    'lay_flat'
]


# Points of a bent component move with the nearest of this many rings
_NRINGS = 2048

# The turn from the sky to the plane of a ring that is laid flat
_FLAT = plane_frame(0, 0)


class Lifts(NamedTuple):
    """
    The movements of some rings from where they are laid flat to where
    they are in space. A point p of a ring moves to `centres + turns @
    p`, with p relative to the centre of the ring.

    Attributes
    ----------
    centres : ndarray
        The centre of each ring (n, 3), in arcsec from the centre of the
        galaxy.
    turns : ndarray
        The rotation of each ring (n, 3, 3).
    """
    centres: np.ndarray
    turns: np.ndarray


class FlatComponent:
    """
    A component of a galaxy that is laid flat (see lay_flat).

    Attributes
    ----------
    index : int
        The index of the component.
    radius : float
        The radius of the last ring of the component, in arcsec, or its
        bounding radius if it has no rings. A point has neither, and
        gets the radius of the galaxy.
    is_thin : bool
        Whether the component is a disk without thickness.
    is_bent : bool
        Whether the rings have different centres or angles.
    """

    def __init__(
            self, loaded: LoadedLight, index: int, values: ParamValues,
            flat: ParamValues, origin: np.ndarray):
        galaxy = loaded.galaxy
        component = galaxy.components()[index]
        frame = component.frame_params()
        own = galaxy.component_values(index, values)
        nodes = component.constants().get('rnodes')
        self.index = index
        self.is_thin = component.is_thin()
        self.radius = loaded.radius
        if nodes is not None:
            self.radius = float(nodes[-1])
        elif isinstance(component, Bounded):
            self.radius = component.bounding_radius()
        self.is_bent = any(
            np.ndim(own[name]) > 0
            for name in (frame.x, frame.y, frame.posa, frame.incl)
            if name is not None)
        self._loaded = loaded
        self._flat = flat
        self._centre = np.array([
            _first(own[frame.x]), _first(own[frame.y]), 0.0])
        self._own = own
        self._frame = frame
        self._nodes = np.zeros(1) if nodes is None else np.asarray(nodes)
        self._profiles = loaded.profiles[index]
        self._origin = origin

    def light(
            self, shape: Sequence[int], step: np.ndarray, first: np.ndarray
    ) -> np.ndarray:
        """
        Return the light of the component on a grid, laid flat (see
        LoadedLight.evaluate). `first` is relative to the centre of the
        component.
        """
        return self._loaded.evaluate(
            self._flat, [self.index], shape, step,
            first + self._centre[:len(shape)], is_flat=True)

    def lifts(self, radii: np.ndarray) -> Lifts:
        """Return the lifts of the rings at some radii (arcsec)."""
        frame, own = self._frame, self._own
        centres = np.zeros((len(radii), 3))
        for axis, name in enumerate((frame.x, frame.y)):
            centres[:, axis] = np.interp(
                radii, self._nodes,
                np.broadcast_to(own[name], self._nodes.shape)
            ) - self._origin[axis]
        if frame.posa is None or frame.incl is None:
            return Lifts(centres, np.broadcast_to(
                np.eye(3), (len(radii), 3, 3)))
        posa, incl = (
            self._angle(name, radii) for name in (frame.posa, frame.incl))
        # A frame takes the sky to the plane of a ring, so its transpose
        # takes the plane to the sky
        return Lifts(centres, np.swapaxes(
            plane_frame(posa, incl), -1, -2) @ _FLAT)

    def lifted(self, points: np.ndarray) -> np.ndarray:
        """
        Return the positions in space of points that are laid flat.

        Parameters
        ----------
        points : ndarray
            The positions (n, 3) relative to the centre of the
            component, in arcsec.

        Returns
        -------
        ndarray
            The positions (n, 3) relative to the centre of the galaxy.
        """
        if not self.is_bent:
            [centre], [turn] = self.lifts(np.zeros(1))
            return centre + points @ turn.T
        centres, turns = self.lifts(np.linspace(0, self.radius, _NRINGS))
        # Beyond its last ring, the component is flat
        radii = np.hypot(points[:, 0], points[:, 1]) / self.radius
        nearest = np.rint(
            np.minimum(radii, 1) * (_NRINGS - 1)).astype(int)
        return centres[nearest] + np.einsum(
            'nij,nj->ni', turns[nearest], points)

    def _angle(self, name: str, radii: np.ndarray) -> np.ndarray:
        """Return the posa or the incl of the rings, in degrees."""
        value = self._own[name]
        if np.ndim(value) == 0:
            return np.full(len(radii), float(value))
        return self._profiles.orientation(self._own, radii, name)


def lay_flat(
        loaded: LoadedLight, components: list[int], values: ParamValues,
        origin: np.ndarray
) -> list[FlatComponent]:
    """
    Lay components of a galaxy flat.

    Parameters
    ----------
    loaded : LoadedLight
        The galaxy.
    components : list of int
        The indices of the components.
    values : dict
        The values of the parameters of the galaxy.
    origin : ndarray
        The centre of the galaxy (x, y), in arcsec.
    """
    galaxy = loaded.galaxy
    flat: dict[str, Any] = dict(values)
    # All components are laid flat together, because the mass of the
    # galaxy needs the disks that it follows in one plane
    for index in range(len(galaxy.components())):
        frame = galaxy.component_frame_params(index)
        for name in (frame.posa, frame.incl):
            if name is not None:
                flat[name] = np.zeros_like(
                    np.asarray(values[name], dtype=float))
        for name in (frame.x, frame.y):
            value = np.asarray(values[name], dtype=float)
            flat[name] = np.full_like(value, _first(value))
        # The maps that stand for its images (see
        # LoadedLight.flat_galaxy)
        names = galaxy.component_param_names(index)
        maps = galaxy.components()[index].images_as_maps(
            galaxy.component_values(index, values), SKY_ORIGIN)
        flat |= {names[name]: light for name, light in maps.items()}
    return [
        FlatComponent(loaded, index, values, flat, origin)
        for index in components]


def _first(value: Any) -> float:
    """Return a value, or the first one if each ring has its own."""
    return float(np.ravel(np.asarray(value, dtype=float))[0])
