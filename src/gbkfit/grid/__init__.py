"""
Grids of pixels with world coordinates (see Grid and Coords), their
axes on the sky (see spatial) and their spectral axes (see SpectralAxis
and VelocityConvention), and the types of the options of grids in
configurations (see options).
"""

from . import coords, options, spatial, spectral
from .coords import *
from .options import *
from .spatial import *
from .spectral import *


__all__ = []
__all__ += coords.__all__
__all__ += options.__all__
__all__ += spatial.__all__
__all__ += spectral.__all__
