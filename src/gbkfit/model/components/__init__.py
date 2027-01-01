"""
The components of galaxies: disks, cones, spheroids, bars, points and
particles, with what they are made of: their traits (see traits),
their light, of lines or a continuum, or their dust (see roles, lines
and extinction), what observations trace of them (see tracers), and
their nodes (see nodes); and the parser of their configurations
(component_parser).
"""

from gbkfit.config import TypedParser
from . import (
    base, component_traits, extinction, light_profiles, lines, nodes,
    particles, plan, points, roles, stage, tracers)
from .base import *
from .component_traits import *
from .depth import *
from .extinction import *
from .light_profiles import *
from .lines import *
from .nodes import *
from .particles import *
from .plan import *
from .points import *
from .roles import *
from .stage import *
from .tracers import *

from . import bars, cones, disks, spheroids, traits
from ._line_opacity import LineOpacity
from ._nodal import TraitTable
from ._profiles import DISPERSION_DIRECTIONS, ComponentProfiles
from ._units import (
    DataUnit, check_data_unit, check_line_units_agree, mass_ratio_unit)
from .bars import (
    Bar, BarBoxy, BarOval, BarShape, ContinuumThickBar, ContinuumThinBar,
    DustThickBar, LineThickBar, LineThinBar, ThickBar, ThinBar)
from .cones import Cone, ContinuumCone, DustCone, LineCone
from .disks import (
    Clouds, CloudsFixedCount, CloudsFixedFlux, ContinuumThickDisk,
    ContinuumThinDisk, Disk, DustThickDisk, LineThickDisk, LineThinDisk,
    ThickDisk, ThinDisk)
from .spheroids import (
    AnisotropyFormula, ContinuumJeansSpheroid, ContinuumOrbitSpheroid,
    ContinuumSpheroid, DustSpheroid, JeansSpheroid, LineJeansSpheroid,
    LineSpheroid, OrbitLibraryState, OrbitSpheroid, Spheroid,
    TraitSpheroid)


component_parser = TypedParser(Component, [
    LineThinDisk,
    LineThickDisk,
    LineCone,
    LineSpheroid,
    LineJeansSpheroid,
    LineThinBar,
    LineThickBar,
    LinePoint,
    LineParticles,
    ContinuumThinDisk,
    ContinuumThickDisk,
    ContinuumCone,
    ContinuumSpheroid,
    ContinuumJeansSpheroid,
    ContinuumOrbitSpheroid,
    ContinuumThinBar,
    ContinuumThickBar,
    ContinuumPoint,
    ContinuumParticles,
    DustThickDisk,
    DustCone,
    DustSpheroid,
    DustThickBar], family='component', family_title='Component')


# Not in it: check_line_units_agree and mass_ratio_unit, the units of
# the components that their galaxy checks
__all__ = [
    'AnisotropyFormula',
    'Bar',
    'BarBoxy',
    'BarOval',
    'BarShape',
    'Clouds',
    'CloudsFixedCount',
    'CloudsFixedFlux',
    'Cone',
    'ContinuumCone',
    'ContinuumJeansSpheroid',
    'ContinuumOrbitSpheroid',
    'ContinuumSpheroid',
    'ContinuumThickBar',
    'ContinuumThickDisk',
    'ContinuumThinBar',
    'ContinuumThinDisk',
    'DataUnit',
    'Disk',
    'DustCone',
    'DustSpheroid',
    'DustThickBar',
    'DustThickDisk',
    'JeansSpheroid',
    'LineCone',
    'LineJeansSpheroid',
    'LineOpacity',
    'LineSpheroid',
    'LineThickBar',
    'LineThickDisk',
    'LineThinBar',
    'LineThinDisk',
    'OrbitLibraryState',
    'OrbitSpheroid',
    'Spheroid',
    'ThickBar',
    'ThickDisk',
    'ThinBar',
    'ThinDisk',
    'TraitSpheroid',
    'TraitTable',
    'check_data_unit',
    'component_parser'
]
__all__ += base.__all__
__all__ += component_traits.__all__
__all__ += depth.__all__
__all__ += extinction.__all__
__all__ += light_profiles.__all__
__all__ += lines.__all__
__all__ += nodes.__all__
__all__ += particles.__all__
__all__ += plan.__all__
__all__ += points.__all__
__all__ += roles.__all__
__all__ += stage.__all__
__all__ += tracers.__all__
