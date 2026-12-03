"""
The drivers that evaluate models (see Driver), registered in their
family: the host (the CPU) and cuda (an NVIDIA GPU), each with its
native module.
"""

from gbkfit.driver.base import driver_parser
from .cuda import DriverCuda
from .host import DriverHost


# The drivers (each needs its native module, and cuda CuPy: see their
# requires)
driver_parser.register([
    DriverCuda,
    DriverHost,
])
