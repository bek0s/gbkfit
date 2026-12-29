"""How the files of data of a workspace are read (see Reading)."""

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
    What the spectral axis of a file is, where its header does not say:
    the option `spectral` of a dataset. null: as its header says.
    """
    rest: str | None = None
    convention: DopplerConvention | None = None
    kind: SpectralKind | None = None
    unit: str | None = None
    medium: Medium | None = None

    def for_library(self) -> gbkfit.io.SpectralReading:
        """Return it as the library takes it."""
        return gbkfit.io.SpectralReading(
            rest=self.rest, convention=self.convention, kind=self.kind,
            unit=self.unit, medium=self.medium)


class Reading(Model):
    """How a dataset reads a file; null: as its header says."""
    spectral: SpectralReading = SpectralReading()
    unit: str | None = None
    """Of its values."""
    plane: Annotated[int, Field(ge=0)] | None = None
    """Of an array of several images, from 0."""
