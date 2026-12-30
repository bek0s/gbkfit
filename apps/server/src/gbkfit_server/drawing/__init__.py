"""
The drawings of a galaxy, for its editor:

- its curves, which are functions of the radius (see curves)
- its maps (see maps)
- its light in 3d (see light_in_3d, and volume)
- slices through its light (see slices)
- any other output of the library (see extra)

The maps and the other outputs come from ideal observations of the
galaxy (see ideal). The light in 3d and the slices come from its light
alone (see light). All drawings except the curves show a field around
the galaxy (see field), and the galaxy can be turned (see orientation).

This module imports nothing, so that a worker imports only the modules
that it needs.
"""
