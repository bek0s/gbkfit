"""The types of datasets that have a picture (see has_picture)."""

from gbkfit.dataset import Dataset, DatasetGrid


__all__ = [
    'has_picture'
]


def has_picture(type_: type[Dataset]) -> bool:
    """
    Return whether the datasets of a type can be drawn as a picture.
    This needs a grid with a value in each cell, e.g. in each pixel of
    the sky, or in each channel at each position along a slit. Datasets
    of regions, of radii and of visibilities have no such grid.
    """
    return issubclass(type_, DatasetGrid)
