"""
The components of galaxies: disks, cones, spheroids, points and
particles, with what they are made of: their traits (see traits),
their light, of lines or a continuum, or their dust (see roles, lines
and extinction), what observations trace of them (see tracers), and
their nodes (see nodes).
"""

from ._units import DataUnit, LightUnit, check_data_unit
from .base import *
from .extinction import *
from .lines import *
from .nodes import *
from .particles import *
from .parts import *
from .points import *
from .roles import *
from .tracers import *

from . import cones, disks, spheroids, traits
from ._nodal import TraitTable
from .cones import Cone, ContinuumCone, DustCone, LineCone
from .disks import (
    Clouds, ContinuumThickDisk, ContinuumThinDisk, Disk, DustThickDisk,
    LineThickDisk, LineThinDisk, ThickDisk, ThinDisk)
from ._line_opacity import LineOpacity
from .spheroids import (
    AnisotropyFormula, ContinuumJeansSpheroid, ContinuumOrbitSpheroid,
    ContinuumSpheroid, DustSpheroid, JeansSpheroid, LightMGE, LightNodewise,
    LightSersic, LineJeansSpheroid, LineSpheroid, OrbitSpheroid, Spheroid,
    TraitSpheroid)

from .cones._build import CONE_TRAITS as _CONE_TRAITS
from .disks._build import (
    THICK_DISK_TRAITS as _THICK_DISK_TRAITS,
    THIN_DISK_TRAITS as _THIN_DISK_TRAITS)
from .spheroids._motion import SPHEROID_TRAITS as _SPHEROID_TRAITS

# The traits that each type of component takes, by its type
# (see TraitTable; of a spheroid, those of its motion of traits)
TRAIT_TABLES: dict[str, TraitTable] = {
    cls.type(): table for classes, table in (
        ((LineThinDisk, ContinuumThinDisk), _THIN_DISK_TRAITS),
        ((LineThickDisk, ContinuumThickDisk, DustThickDisk),
         _THICK_DISK_TRAITS),
        ((LineCone, ContinuumCone, DustCone), _CONE_TRAITS),
        ((LineSpheroid, ContinuumSpheroid, DustSpheroid), _SPHEROID_TRAITS))
    for cls in classes}
