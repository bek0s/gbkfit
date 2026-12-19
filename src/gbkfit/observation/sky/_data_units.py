"""
The units of the light of the data of the observations on the sky
(see ObservationSky.data_unit): of the pixels of grids, and of fluxes,
sums of the light of pixels (e.g. of regions, or visibilities).
"""

from collections.abc import Mapping
from typing import NamedTuple, TypeAlias

import astropy.units
import numpy as np

import gbkfit.units
from gbkfit.io import Beam
from gbkfit.model import DataUnit


# The unit and the beam of each item of data, by name
# (see DataProperties.units)
ItemUnits: TypeAlias = Mapping[
    str, tuple[astropy.units.UnitBase | None, Beam | None]]


class LightUnit(NamedTuple):
    """
    The unit of the light of the model of an observation without data,
    as the observation gives it, with the solid angle of the beam
    (arcsec^2) of a unit per beam: one, or one for each of the spectral
    points beam_spectral (as DataUnit).
    """
    unit: astropy.units.UnitBase
    beam: float | np.ndarray | None = None
    beam_spectral: astropy.units.Quantity | None = None


def data_unit(
        units: ItemUnits | None,
        key: str | None,
        pixel: float,
        integrated: bool,
        light: LightUnit | None = None
) -> DataUnit | None:
    """
    Return the unit of the light of data (see ObservationSky.data_unit),
    of the units and beams of their items: that of their item of the
    given key (None: they have none), with its beam, whose pixels have
    the given solid angle (arcsec^2), and whose light is integrated over
    the lines or not; without data (units None), that of the given
    light, if any; None without either, or without an item of light.
    """
    if key is None:
        return None
    if units is None:
        return None if light is None else DataUnit(
            light.unit, pixel, light.beam, light.beam_spectral, integrated)
    unit, beam = units[key]
    return DataUnit(
        unit, pixel,
        None if beam is None else beam.area(),
        None if beam is None else beam.spectral, integrated)


def flux_data_unit(
        units: ItemUnits | None,
        key: str | None,
        integrated: bool,
        light: LightUnit | None = None
) -> DataUnit | None:
    """
    Return the unit of the light of data of fluxes (see data_unit; e.g.
    of regions, or visibilities): the sums of the surface brightness of
    the model over pixels, times the area of each (see flux_weights), so
    the model takes the unit per arcsec^2 (see flux_per_area).
    """
    result = data_unit(units, key, 1.0, integrated, light)
    if result is None or result.unit is None:
        return result
    return result._replace(
        unit=flux_per_area(result.unit), beam=None, beam_spectral=None)


def flux_per_area(unit: astropy.units.UnitBase) -> astropy.units.UnitBase:
    """
    Return the unit of light per arcsec^2 whose sums over the area of
    regions are data of the given unit, a flux (e.g. Jy,
    1e-20 erg/s/cm2/Angstrom, Jy km/s). Raise ValueError if the unit is
    per beam or per solid angle (the light of a pixel, not of a region).
    """
    if gbkfit.units.spatial_unit(unit) != astropy.units.dimensionless_unscaled:
        raise ValueError(
            f"the data are fluxes, sums over pixels (e.g. of regions, or "
            f"visibilities): their unit is one of flux (e.g. 'Jy', "
            f"'1e-20 erg/s/cm2/Angstrom', 'Jy km/s'); "
            f"{gbkfit.units.format_unit(unit)!r} is not")
    return unit / astropy.units.arcsec ** 2
