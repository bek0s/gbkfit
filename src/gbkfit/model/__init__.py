"""
The model of galaxies: galaxies (see Galaxy and galaxy_parser) made of
components that emit light or absorb it (thin and thick disks, cones,
spheroids, points and particles; see gbkfit.model.components), their
mass and its gravity (see gbkfit.model.mass and gbkfit.model.gravity),
and their distance (see distance). Scenes draw galaxies together on the
grid of an image or a spectral cube (see scenes), and an evaluation also
gives what it computes on the way (see extras). The model never imports
the datasets: observations (see gbkfit.observation) turn it into the
data of a dataset.
"""

from . import (
    components, distance, extras, galaxy, geometries, gravity, linearity,
    mass, orbits, scenes)
from ._capabilities import Capability, Need
from ._functions import GalaxyFunctions
from ._galaxy_light import GalaxyLight
from ._galaxy_stage import GalaxyStage, GalaxyState
from .components import *
from .distance import *
from .extras import *
from .galaxy import *
from .geometries import *
from .gravity import *
from .linearity import *
from .mass import *
from .scenes import *


__all__ = [
    'Capability',
    'GalaxyFunctions',
    'GalaxyLight',
    'GalaxyStage',
    'GalaxyState',
    'Need'
]
__all__ += components.__all__
__all__ += distance.__all__
__all__ += extras.__all__
__all__ += galaxy.__all__
__all__ += geometries.__all__
__all__ += gravity.__all__
__all__ += linearity.__all__
__all__ += mass.__all__
__all__ += scenes.__all__
