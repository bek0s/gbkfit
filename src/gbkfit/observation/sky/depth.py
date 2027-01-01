"""
The depth axis of the observations on the sky, along the line of sight
(Depth), whose galaxies need one (see Scene.evaluation of
gbkfit.model). Along it, the viewer is in front of its first voxel.
"""

from typing import Annotated, Any, Literal, TypeAlias

import numpy as np
from annotated_types import Ge, Le
from pydantic import PositiveInt

from gbkfit.config import Choices, Serializable, check_options, warn
from gbkfit.grid import Grid, Length
from gbkfit.model import MAX_SUBCHANNELS
from gbkfit.model.components.plan import DepthAxis


__all__ = [
    'Depth'
]


# The extents of a depth axis that are not lengths (see Depth)
_Extent: TypeAlias = Annotated[
    Literal['galaxy', 'diagonal', 'legacy'], Choices(
        galaxy='Spans the galaxies', diagonal='Diagonal of the image',
        legacy='Longer image axis (legacy)')]

# The length of each plane beyond the voxels of the extent 'galaxy',
# over the distance of its near side from the centre: the light of an
# exponential disk at 82 degrees is within 0.1% with these, and the
# pixels of one of a value per ring within 10% (40% at 0.25)
_GROWTH = 0.12


class Depth(Serializable):
    """
    The depth axis of the grid of an observation, along the line of
    sight: centred on the plane of the sky. The observations whose
    galaxies need one have it (thick components, or opacity;
    see Scene.evaluation), and radiative transfer along it takes the
    options slab and subchannels (line opacity, or galaxies that dim one
    another); the others ignore them.

    Parameters
    ----------
    extent : str or float, optional
        Its length (arcsec), or:

        - 'galaxy' (the default): that which holds the galaxies the
          observation evaluates, at any inclination: that of 'diagonal',
          and beyond its ends, longer planes for the light of thick
          disks and cones, which do not end at their last node (see
          Disk): a field that is smaller than an inclined disk sees what
          is in front of its centre and behind it. Each plane is 12% as
          long as it is far from the centre; there are none if the
          light does not go that far. The extra outputs do not show
          them, and the galaxies of a group that can pass through each
          other (see ObservationGroup: depth_order) do not have them;
        - 'diagonal': the diagonal of the x and y axes of the grid the
          galaxies are evaluated on (the grid of the data, oversampled
          and padded for the convolutions), the longest line across the
          field, or twice the bounding radius of the largest of the
          components that have one (e.g. a spheroid, see Bounded), if
          longer; through radiative transfer, where each galaxy has a
          depth axis of its own, that of each galaxy;
        - 'legacy': the longer (in arcsec) of those x and y axes, as the
          3d models of earlier versions took it.

        An axis that is shorter than the light loses what is beyond its
        ends: a warning says so for a length shorter than 'diagonal'
        (see warn); 'legacy' always is, by choice.
    step : float, optional
        The size of its voxels (arcsec); by default that of the pixels
        along the longer (in arcsec) of the x and y axes of that grid.
    slab : int, optional
        By radiative transfer, the number of its planes evaluated at
        once, which bounds the memory of the evaluation (the fields of
        the emitters and the cubes of opacity of a slab of planes); all
        by default (fastest). The clouds of Monte Carlo disks are drawn
        again for each slab.
    subchannels : int, optional
        By radiative transfer with line opacity, the number of
        sub-channels of each channel that the march transfers the light
        at: the light of a channel is their mean (from 1, the default,
        to 64). Line opacity averaged over a channel wider than its
        lines dims their light too little; sub-channels resolve the
        lines, at their number times the time of the march (light
        without line opacity needs none).
    """

    config_titles = dict(
        extent='Extent',
        step='Voxel size',
        slab='Planes per slab',
        subchannels='Sub-channels')

    def dump(self) -> dict[str, Any]:
        return dict(
            extent=self._extent, step=self._step, slab=self._slab,
            subchannels=self._subchannels)

    def __init__(
            self,
            extent: _Extent | Length = 'galaxy',
            step: Length | None = None,
            slab: PositiveInt | None = None,
            subchannels: Annotated[int, Ge(1), Le(MAX_SUBCHANNELS)] = 1
    ):
        check_options(Depth.__init__, locals())
        self._extent = extent
        self._step = step
        self._slab = slab
        self._subchannels = subchannels

    def extent(self) -> str | float:
        """Return its extent: a length, or the name of one."""
        return self._extent

    def step(self) -> float | None:
        """Return the size of its voxels, if given."""
        return self._step

    def slab(self) -> int | None:
        """
        Return the number of planes radiative transfer evaluates at
        once, if given.
        """
        return self._slab

    def subchannels(self) -> int:
        """
        Return the number of sub-channels of each channel of radiative
        transfer with line opacity.
        """
        return self._subchannels

    def axis(
            self, grid: Grid, bounding_radius: float, light_reach: float
    ) -> DepthAxis:
        """
        Return the axis on the given grid of the x and y axes, for
        galaxies of the given bounding radius (arcsec, of those of their
        components that have one; see Bounded): as many voxels as cover
        the extent, centred on 0.

        Parameters
        ----------
        grid : Grid
            The grid of the x and y axes the galaxies are evaluated on.
        bounding_radius : float
            The bounding radius of the galaxies (arcsec).
        light_reach : float
            How far from their centres their light is taken (arcsec, of
            those of their components that fade out; see Fading).

        Returns
        -------
        DepthAxis
            The axis.
        """
        # The longer axis in arcsec, which pixels that are not square
        # can make the one of fewer pixels
        lengths = [n * abs(d) for n, d in zip(grid.size, grid.coords.step)]
        longest = int(lengths[0] < lengths[1])
        step = (
            grid.coords.step[longest] if self._step is None else self._step)
        galaxy = max(float(np.hypot(*lengths)), 2 * bounding_radius)
        if self._extent in ('galaxy', 'diagonal'):
            extent = galaxy
        elif self._extent == 'legacy':
            extent = lengths[longest]
        else:
            extent = self._extent
        size = max(1, int(np.ceil(extent / step - 1e-9)))
        # Legacy is shorter than the diagonal by choice
        if self._extent != 'legacy' and size * step < galaxy * (1 - 1e-9):
            warn(
                f"the depth axis ({size * step:g} arcsec) is shorter than "
                f"the galaxies need ({galaxy:g} arcsec, the diagonal of the "
                f"grid or twice their bounding radius): their density "
                f"beyond its ends is lost; its extent 'galaxy' holds it")
        ends = _growing_planes(size * step / 2, light_reach, step) \
            if self._extent == 'galaxy' else ()
        return DepthAxis(size, step, -(size / 2 - 0.5) * step, ends)


def _growing_planes(start: float, end: float, step: float) -> tuple[float, ...]:
    """
    Return the lengths of planes from the distance start of the centre
    to end, one after the other (see _GROWTH), none shorter than step.
    """
    lengths = []
    while start < end:
        lengths.append(max(_GROWTH * start, step))
        start += lengths[-1]
    return tuple(lengths)
