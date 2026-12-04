"""
The data items of the columns of tables (e.g. of profiles, or of the
moments of regions).
"""

import astropy.units
import numpy as np
from astropy.table import Table

from gbkfit.config import InputError, config_path
from gbkfit.io import read_column
from .data import Data, DataColumns


def table_item(table: Table, columns: DataColumns) -> Data:
    """
    Return a data item of the columns of a table: its values, errors and
    mask, in its unit (by default that of its column). Errors without a
    unit are in that of the column of the values (or in the unit given,
    if the column has none). Raise InputError, at its option, if one
    error is not positive, or the errors are in a unit of another kind.
    """
    with config_path('column'):
        values = read_column(table, columns.column, columns.unit)
    unit = (
        None if values.unit is astropy.units.dimensionless_unscaled
        else values.unit)
    error = columns.error
    if isinstance(error, bool):
        raise InputError("a bool · give a column or a number", ['error'])
    if isinstance(error, int | float):
        if not error > 0:
            raise InputError(f"{error} · must be positive", ['error'])
        error = np.full(values.shape, float(error))
    elif error is not None:
        with config_path('error'):
            error = read_column(table, error, None)
            if error.unit is astropy.units.dimensionless_unscaled:
                error = error.value * (
                    table[columns.column].unit or values.unit)
            try:
                error = error.to_value(values.unit)
            except astropy.units.UnitConversionError:
                raise InputError(
                    f"errors in '{error.unit}' · the values are in "
                    f"'{values.unit}'") from None
    mask = None
    if columns.mask is not None:
        with config_path('mask'):
            mask = np.nan_to_num(
                read_column(table, columns.mask, None).value)
    return Data(values.value, mask, error, unit)
