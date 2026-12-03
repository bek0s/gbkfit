"""
The types of the options of grids on the sky (see make_grid and Coords).

The configurations of everything on a grid share them
(e.g. observations, datasets, images of PSFs and of primary beams,
deflection maps of lenses). An option of the two axes on the sky (x, y)
is one value for both, or one for each; an option of a single axis
(along a slit) is one value, or a list of one. Their parts (a length, an
offset and an angle on the sky) are the types of other options too.
"""

from collections.abc import Sequence
from typing import Annotated, TypeAlias

from annotated_types import Gt, Len
from pydantic import FiniteFloat, PositiveInt

from gbkfit.config import Unit


__all__ = [
    'GRID_TITLES',
    'Angle',
    'Length',
    'Lengths',
    'Offset',
    'Rota',
    'Rpix',
    'Rval',
    'Size',
    'SkyPosition',
    'SlitRpix',
    'SlitRval',
    'SlitSize',
    'SlitStep',
    'Step'
]


# The titles of the options of a grid of pixels on the sky, of the types
# below (see Serializable.config_titles)
GRID_TITLES = dict(
    step='Pixel size',
    rpix='Reference pixel',
    rval='Reference position',
    rota='Rotation')

# A length, an offset and an angle on the sky
Length: TypeAlias = Annotated[FiniteFloat, Gt(0), Unit('arcsec')]
Offset: TypeAlias = Annotated[float, Unit('arcsec')]
Angle: TypeAlias = Annotated[float, Unit('deg')]

# Of the two axes on the sky
Size: TypeAlias = PositiveInt | Annotated[Sequence[PositiveInt], Len(2, 2)]
Lengths: TypeAlias = Length | Annotated[Sequence[Length], Len(2, 2)]
Step: TypeAlias = Lengths
Rpix: TypeAlias = float | Annotated[Sequence[float], Len(2, 2)]
Rval: TypeAlias = Angle | Annotated[Sequence[Angle], Len(2, 2)]
Rota: TypeAlias = Angle

# Of one axis on the sky (along a slit)
SlitSize: TypeAlias = PositiveInt | Annotated[Sequence[PositiveInt], Len(1, 1)]
SlitStep: TypeAlias = Length | Annotated[Sequence[Length], Len(1, 1)]
SlitRpix: TypeAlias = float | Annotated[Sequence[float], Len(1, 1)]
SlitRval: TypeAlias = Angle | Annotated[Sequence[Angle], Len(1, 1)]

# A position on the sky: its RA and Dec (degrees)
SkyPosition: TypeAlias = Annotated[Sequence[Angle], Len(2, 2)]
