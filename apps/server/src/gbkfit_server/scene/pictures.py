"""Which datasets can be drawn as a picture (see has_picture)."""

from gbkfit.dataset import Dataset, DatasetGrid


__all__ = [
    'has_picture'
]


def has_picture(type_: type[Dataset]) -> bool:
    """
    Check whether the datasets of a type can be drawn as a picture:
    those on a grid, with a value in each of its cells (e.g. a pixel of
    the sky, or a channel at a position along a slit). Those of regions,
    of radii and of visibilities are not.
    """
    return issubclass(type_, DatasetGrid)
