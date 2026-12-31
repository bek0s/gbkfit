"""
The sky background of an image (see ObservationPixelBrightness and
SkyBackground).
"""

from typing import Annotated, Literal, TypeAlias

import astropy.units
import numpy as np

import gbkfit.units
from gbkfit.config import Choices, InputError
from gbkfit.driver import DeviceArray, Driver
from gbkfit.grid import Grid
from gbkfit.params import ParamDesc, ParamScalarDesc, ParamValues


# The sky backgrounds that an image can have (see SkyBackground)
BackgroundKind: TypeAlias = Annotated[
    Literal['constant', 'plane'], Choices(
        constant='Constant', plane='Tilted plane')]


def check_background(kind: BackgroundKind | None, name: str | None) -> None:
    """
    Raise InputError if an observation with a sky background has no
    name, which names its parameters.
    """
    if kind is not None and name is None:
        raise InputError(
            "an observation with a sky background needs a name, which names "
            "its parameters (e.g. '{name}_background')", ['name'])


def _text(unit: astropy.units.UnitBase | None) -> str | None:
    """Return a unit as text, None if it is not known."""
    return None if unit is None else gbkfit.units.format_unit(unit)


class SkyBackground:
    """
    The sky background of an image: light that is of no galaxy, under
    all of it (e.g. what is left of the sky after its subtraction). It
    has a level and, if it is a plane, a slope along x and along y.

    Parameters
    ----------
    kind : BackgroundKind
        Whether it is constant or a plane.
    name : str
        The name of the observation, with which its parameters start.
    grid : Grid
        The grid of the image.
    """

    def __init__(self, kind: BackgroundKind, name: str, grid: Grid):
        self._level = f'{name}_background'
        self._slopes = () if kind == 'constant' else (
            f'{name}_background_dx', f'{name}_background_dy')
        # The positions of the columns and rows from the centre of the
        # image (arcsec): there, the slopes leave the level as it is
        self._positions = [
            (np.arange(size) - (size - 1) / 2) * step
            for size, step in zip(grid.size, grid.coords.step)]

    def params(self) -> tuple[str, ...]:
        """Return the names of its parameters."""
        return self._level, *self._slopes

    def pdescs(
            self, unit: astropy.units.UnitBase | None
    ) -> dict[str, ParamDesc]:
        """
        Return its parameters, for an image in a unit (None if it is not
        known).
        """
        per_arcsec = None if unit is None else unit / astropy.units.arcsec
        level = ParamScalarDesc(
            title='Sky background',
            desc="the sky background at the centre of the image",
            unit=_text(unit), default=0)
        slopes = [
            ParamScalarDesc(
                title=f'Sky slope ({axis})',
                desc=f"the change of the sky background along the {axis} axis "
                     f"of the image", unit=_text(per_arcsec), default=0)
            for axis in 'xy']
        return dict(zip(self.params(), [level, *slopes]))

    def add(
            self, driver: Driver, image: DeviceArray, params: ParamValues
    ) -> None:
        """
        Add it to an image on the grid (rows, columns), of the values of
        its parameters.
        """
        if not self._slopes:
            driver.math_add(image, params[self._level], out=image)
            return
        # The sum of a row and a column
        x, y = (
            params[slope] * positions
            for slope, positions in zip(self._slopes, self._positions))
        for line in (params[self._level] + x, y[:, None]):
            driver.math_add(
                image, driver.mem_copy_h2d(line.astype(image.dtype)),
                out=image)
