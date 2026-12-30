"""Options that say how a data file is read (see Reading)."""

from typing import Annotated

from pydantic import Field

import gbkfit.io
from gbkfit.grid import DopplerConvention, Medium, SpectralKind
from gbkfit_server.model import Model


__all__ = [
    'Reading',
    'SpectralReading'
]


class SpectralReading(Model):
    """
    The option `spectral` of a dataset. It describes the spectral axis
    of a file where the header is incomplete; null means that the header
    is used.
    """
    rest: str | None = None
    convention: DopplerConvention | None = None
    kind: SpectralKind | None = None
    unit: str | None = None
    medium: Medium | None = None

    def for_library(self) -> gbkfit.io.SpectralReading:
        """Return the object of the library with these options."""
        return gbkfit.io.SpectralReading(
            rest=self.rest, convention=self.convention, kind=self.kind,
            unit=self.unit, medium=self.medium)


class Reading(Model):
    """
    Options that say how a dataset reads a file; null means that the
    header is used.
    """
    spectral: SpectralReading = SpectralReading()
    unit: str | None = None
    """The unit of the values."""
    plane: Annotated[int, Field(ge=0)] | None = None
    """The image to read if the array has several, from 0."""
