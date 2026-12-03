"""
The spheroid components: the light of a spheroid of stars, laid out
in a shape, that moves as traits give, by the Jeans equations, or as
orbits (see spheroid), and their light profiles (see light_profiles).
"""

from .light_profiles import *
from .spheroid import *
from ._orbits import (
    OrbitIntegrator, OrbitRecords, PotentialTable, SkyGrid, potential_at,
    potential_table)
from ._schwarzschild import OrbitLibraryState
