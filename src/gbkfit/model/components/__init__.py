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
from .cones import Cone
from .disks import Clouds, Disk, ThickDisk, ThinDisk
from ._line_opacity import LineOpacity
from .spheroids import (
    AnisotropyFormula, JeansSpheroid, LightMGE, LightNodewise, LightSersic,
    OrbitSpheroid, Spheroid, TraitSpheroid)

from .cones._build import CONE_TRAITS as _CONE_TRAITS
from .disks._build import (
    THICK_DISK_TRAITS as _THICK_DISK_TRAITS,
    THIN_DISK_TRAITS as _THIN_DISK_TRAITS)
from .spheroids._motion import SPHEROID_TRAITS as _SPHEROID_TRAITS

# The traits that each type of component takes, by its type (see
# TraitTable; of a spheroid, those of its motion of traits)
TRAIT_TABLES: dict[str, TraitTable] = dict(
    thin_disk=_THIN_DISK_TRAITS, thick_disk=_THICK_DISK_TRAITS,
    cone=_CONE_TRAITS, spheroid=_SPHEROID_TRAITS)
