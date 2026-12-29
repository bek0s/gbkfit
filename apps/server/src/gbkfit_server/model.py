"""
The base of the shapes of the contract, and those that they share: what
clients send and what the server answers (see api/contract.py).
"""

import dataclasses
import datetime
import math
from collections.abc import Collection, Iterable
from typing import Annotated, Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from pydantic_core import CoreSchema, core_schema


__all__ = [
    'CardDriver',
    'DeviceDriver',
    'Model',
    'OneOf',
    'OptionPath',
    'Options',
    'Point',
    'Problem',
    'Problems',
    'ProcessorDriver',
    'Quantity',
    'Series',
    'Time',
    'Unit',
    'finite',
    'now',
    'series'
]


class Model(BaseModel):
    """
    A shape of the contract: it has the fields it names and no others,
    never changes, and has no number that JSON cannot say (NaN is null).
    The docstrings under its fields are their descriptions there.
    """
    model_config = ConfigDict(
        extra='forbid', frozen=True, allow_inf_nan=False,
        use_attribute_docstrings=True,
        json_schema_serialization_defaults_required=True)


# The options of a piece, or of a part of one, as its file has them
type Options = dict[str, Any]

# The path of an option in those of a piece: ('components', 0, 'name')
type OptionPath = tuple[str | int, ...]

type Time = AwareDatetime

type Unit = Annotated[str | None, Field(description=(
    "Its names with their powers, e.g. `Jy km beam-1 s-1`; empty: a number "
    "without one; null: not known."))]

# Numbers in a row, null where there is none
type Series = tuple[float | None, ...]

type Point = Annotated[
    tuple[float, float], Field(description="Along x, then along y.")]


def now() -> Time:
    """Return the time now."""
    return datetime.datetime.now(datetime.UTC)


def finite(value: float | None) -> float | None:
    """Return a number, or None if there is none or it is not finite."""
    return None if value is None or not math.isfinite(value) \
        else float(value)


def series(values: Iterable[float]) -> Series:
    """Return numbers in a row, None for those that are not finite."""
    return tuple(map(finite, values))


@dataclasses.dataclass(frozen=True)
class OneOf:
    """
    What a text is, in its type: a word of a list that the library
    keeps, which the contract then gives.

        type FitterFamily = Annotated[str, OneOf(FITTER_FAMILY_TITLES)]
    """
    words: Collection[str]

    def __get_pydantic_core_schema__(self, *_: Any) -> CoreSchema:
        return core_schema.literal_schema(list(self.words))


class Quantity(Model):
    """A number and its unit."""
    value: float
    unit: str


class ProcessorDriver(Model):
    """The driver of the library that uses the processor."""
    type: Literal['host']


class CardDriver(Model):
    """The driver of the library that uses a graphics card."""
    type: Literal['cuda']
    device: int
    """The number of the card, as CUDA counts them."""


# That of a device of the machine, as the section 'driver' of a setup
# has it
type DeviceDriver = Annotated[
    ProcessorDriver | CardDriver, Field(discriminator='type')]


class Problem(Model):
    """What is wrong with options, as the library says it."""
    severity: Literal['error', 'warning']
    path: OptionPath
    """That of the option that mends it; empty if no one does."""
    message: str


class Problems(Model):
    """What is described, with what is wrong with it."""
    problems: tuple[Problem, ...]
