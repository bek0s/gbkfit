"""The size of a galaxy (see largest_radius)."""

from gbkfit.model import Bounded, Galaxy


__all__ = [
    'FIELD',
    'largest_radius'
]


# The radius of a galaxy whose components have no radius (arcsec)
FIELD = 20.0


def largest_radius(galaxy: Galaxy) -> float:
    """
    Return the largest radius of a galaxy (arcsec). The radius of a disk
    or a cone is that of its last node. The radius of any other
    component is its bounding radius.
    """
    radii = [
        float(nodes[-1]) for name, nodes in galaxy.constants().items()
        if name == 'rnodes' or name.endswith('_rnodes')]
    radii += [
        cmp.bounding_radius() for cmp in galaxy.components()
        if isinstance(cmp, Bounded)]
    radius = max(radii, default=0.0)
    return radius if radius > 0 else FIELD
