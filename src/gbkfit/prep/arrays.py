"""
Data read from files and prepared for the datasets of gbkfit
(see FitsArrays): in the orientation of the model, cropped, padded,
masked and clipped.
"""

import dataclasses
from collections.abc import Callable, Sequence

import astropy.io.fits as fits
import astropy.units
import astropy.wcs
import numpy as np
import numpy.typing as npt

from gbkfit.config import DataFile
from gbkfit.grid import DopplerConvention, SpectralKind
from gbkfit.io import (
    Arrays, Beam, ErrorKind, MaskKind, SpectralReading, read_arrays,
    read_footprint, read_sky_map, shifted_header, write_image)
from .masks import bounding_box


__all__ = [
    'FitsArrays'
]


@dataclasses.dataclass(frozen=True)
class FitsArrays(Arrays):
    """
    Data read from files (see Arrays), being prepared for a dataset: in
    the orientation of the model (see read_arrays; e.g. RA before Dec,
    and velocities increasing), the data and errors NaN where the mask
    is 0, with where the instrument looked, if given (footprint,
    see read_footprint: of the shape of the data, or of the sky of a
    cube).

    The methods return new arrays; those that move the first pixel
    (crop, minified, padded) keep the world coordinates of the pixels,
    and have no orientation (they are no longer on the pixels of the
    file, see read_sky_map).
    """

    footprint: np.ndarray | None = None

    @classmethod
    def read(
            cls,
            data: DataFile,
            error: DataFile | None = None,
            mask: DataFile | None = None,
            *,
            convention: DopplerConvention | None = None,
            rest: str | astropy.units.Quantity | None = None,
            error_kind: ErrorKind = 'sigma',
            mask_kind: MaskKind = 'valid',
            spectral_kind: SpectralKind | None = None,
            spectral_unit: str | None = None,
            unit: str | None = None,
            footprint: DataFile | None = None
    ) -> FitsArrays:
        """
        Read the data, errors, mask and footprint from files in the
        orientation of the model, as the model reads them
        (see read_arrays and read_footprint): ranges of pixels
        (see crop) are those of the data it sees, with the spectral axis
        in velocities of the rest, if given.

        Parameters
        ----------
        data : DataFile
            The file of the data (with the world coordinates): a
            filename (its first HDU with data), or a filename and the
            HDU.
        error, mask : DataFile, optional
            The files of the errors and the mask.
        convention : DopplerConvention, optional
            The convention of the velocities of the spectral axis,
            'radio' or 'optical', where the header does not state it.
        rest : str or Quantity, optional
            The rest that turns a spectral axis of wavelengths or
            frequencies into velocities (see model_header).
        error_kind : ErrorKind, optional
            What the file of the errors holds (see read_arrays).
        mask_kind : MaskKind, optional
            What the file of the mask marks (see read_arrays).
        spectral_kind : SpectralKind, optional
            The type of a spectral axis whose header gives one that FITS
            does not define, or none (see model_header).
        spectral_unit : str, optional
            The unit of a spectral axis whose header gives none or one
            that is not valid (see SpectralAxis, option unit); it is not
            used for others.
        unit : str, optional
            The unit of the data, which replaces that of their header
            (BUNIT; see read_arrays).
        footprint : DataFile, optional
            The file of where the instrument looked
            (see read_footprint).

        Returns
        -------
        FitsArrays
            The arrays.

        Raises
        ------
        ValueError
            If the files cannot be read as data, errors, mask and
            footprint (see read_arrays and read_footprint; their errors
            at the options of a dataset that fix them, e.g.
            ['spectral', 'rest']), or the rest is given for data without
            a spectral axis.
        """
        spectral = SpectralReading(
            rest=rest, convention=convention, kind=spectral_kind,
            unit=spectral_unit)
        arrays = read_arrays(
            data, error, mask, error_kind=error_kind, mask_kind=mask_kind,
            unit=unit, spectral=spectral)
        footprints = (None if footprint is None else read_footprint(
            footprint, data, spectral=spectral))
        header = arrays.header
        # A header without world coordinates has no spectral axis
        if rest is not None and astropy.wcs.WCS(header).wcs.spec < 0:
            raise ValueError(
                f"the data have no spectral axis to give the rest {rest}")
        return cls(**vars(arrays), footprint=footprints)

    def read_sky_map(
            self, file: DataFile, plane: int | None = None
    ) -> tuple[np.ndarray, fits.Header]:
        """
        Read an image of the sky of the data (e.g. the bin of each
        pixel; of a plane of a file of them, if given) on their pixels,
        as their errors and mask are read (see gbkfit.io.read_sky_map),
        and its header.

        Parameters
        ----------
        file : DataFile
            The file of the image.
        plane : int, optional
            The plane of a file of several.

        Returns
        -------
        np.ndarray, Header
            The image and its header.

        Raises
        ------
        ValueError
            As read_sky_map (e.g. if the arrays were cropped or padded).
        """
        return read_sky_map(file, self, plane)

    def masked(self, mask: npt.ArrayLike) -> FitsArrays:
        """
        Return the arrays with the pixels a mask marks invalid (0 or
        False) also invalid.

        Parameters
        ----------
        mask : ArrayLike
            The mask, of the shape of the data.

        Returns
        -------
        FitsArrays
            The arrays masked.
        """
        valid = (self.mask != 0) & (np.asarray(mask) != 0)
        data = np.where(valid, self.data, np.nan)
        error = (None if self.error is None
                 else np.where(valid, self.error, np.nan))
        return dataclasses.replace(
            self, data=data, error=error, mask=valid.astype(float))

    def crop(self, slices: Sequence[slice]) -> FitsArrays:
        """
        Return the arrays cropped to ranges of pixels.

        Parameters
        ----------
        slices : Sequence of slice
            The ranges: one slice for each numpy axis, of step 1.

        Returns
        -------
        FitsArrays
            The arrays cropped.

        Raises
        ------
        ValueError
            If the slices are not one for each axis, or of step 1.
        """
        slices = tuple(slices)
        if (len(slices) != self.data.ndim
                or any(s.step not in (None, 1) for s in slices)):
            raise ValueError(
                f"the ranges must be one slice for each of the "
                f"{self.data.ndim} axes, of step 1; they are {slices}")
        offset = [s.indices(n)[0] for s, n in zip(slices, self.data.shape)]
        return dataclasses.replace(
            self, data=self.data[slices],
            error=None if self.error is None else self.error[slices],
            mask=self.mask[slices], header=shifted_header(self.header, offset),
            beam=self._channels(lambda values: values[slices[0]]),
            # Of the sky of a cube, its slices on the sky
            footprint=(None if self.footprint is None
                       else self.footprint[slices[-self.footprint.ndim:]]),
            orientation=None)

    def minified(self) -> FitsArrays:
        """
        Return the arrays cropped to their valid pixels
        (see bounding_box).

        Raises
        ------
        ValueError
            If no pixel is valid.
        """
        return self.crop(bounding_box(self.mask))

    def padded(self, size: int) -> FitsArrays:
        """
        Return the arrays padded with invalid pixels on every side.

        Parameters
        ----------
        size : int
            The number of pixels on each side.

        Returns
        -------
        FitsArrays
            The arrays padded.
        """
        def pad(array: np.ndarray, value: float) -> np.ndarray:
            return np.pad(array, size, 'constant', constant_values=value)
        # The beams of the channels padded with those of the end
        # channels, of the invalid pixels
        return dataclasses.replace(
            self, data=pad(self.data, np.nan),
            error=None if self.error is None else pad(self.error, np.nan),
            mask=pad(self.mask, 0),
            header=shifted_header(self.header, [-size] * self.data.ndim),
            beam=self._channels(lambda values: np.pad(values, size, 'edge')),
            footprint=(None if self.footprint is None
                       else pad(self.footprint, 0)),
            orientation=None)

    def _channels(
            self, change: Callable[[np.ndarray], np.ndarray]
    ) -> Beam | None:
        """
        Return its beam, its beams of the channels of a cube (if it has
        those) changed as its channels (by change, of an array along the
        channels, its first axis).
        """
        if (self.beam is None or self.beam.spectral is None
                or self.data.ndim != 3):
            return self.beam
        return Beam(*(change(value) for value in self.beam))

    def write(
            self,
            data: str,
            error: str | None = None,
            mask: str | None = None,
            footprint: str | None = None,
            dtype: npt.DTypeLike = np.float32
    ) -> None:
        """
        Write the data, errors, mask and footprint (if given filenames)
        as FITS files, with the header of the data (of their sky, for
        the footprint of the sky of a cube) and their unit (the mask and
        the footprint without one).

        Parameters
        ----------
        data : str
            The file of the data.
        error, mask, footprint : str, optional
            The files of the errors, the mask and the footprint.
        dtype : DTypeLike, optional
            The type of the values.
        """
        # Each file is of one array, which an HDU name of the input,
        # e.g. SCI, would misname
        header = self.header.copy()
        header.remove('EXTNAME', ignore_missing=True)
        for filename, array, unit in (
                (data, self.data, self.unit),
                (error, self.error, self.unit),
                (mask, self.mask, None)):
            if filename is not None and array is not None:
                write_image(
                    filename, array.astype(dtype), header, unit=unit,
                    overwrite=True)
        if footprint is not None and self.footprint is not None:
            sky = self.footprint.ndim < self.data.ndim
            write_image(
                footprint, self.footprint.astype(dtype),
                astropy.wcs.WCS(header).celestial.to_header() if sky
                else header, overwrite=True)
