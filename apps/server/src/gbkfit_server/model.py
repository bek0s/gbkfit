"""
The base class of the shapes of the contract (see Model), and the shapes
that several modules use. The shapes are what clients send and what the
server answers (see api/contract.py).
"""

import dataclasses
import datetime
import math
from collections.abc import Collection, Iterable
from typing import Annotated, Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from pydantic_core import CoreSchema, core_schema


__all__ = [
    'DEFAULT_CARD',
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
    'Vector',
    'finite',
    'now',
    'series'
]


class Model(BaseModel):
    """
    A shape of the contract. A shape cannot have other fields than its
    own, and cannot be changed after it was made. It has no NaN or
    infinity, because JSON has neither. The docstrings under the fields
    are the descriptions in the contract.
    """
    model_config = ConfigDict(
        extra='forbid', frozen=True, allow_inf_nan=False,
        use_attribute_docstrings=True,
        json_schema_serialization_defaults_required=True)


# The options of a piece or of a part, as they are in the file
type Options = dict[str, Any]

# The path of an option in a piece, e.g. ('components', 0, 'name')
type OptionPath = tuple[str | int, ...]

type Time = AwareDatetime

type Unit = Annotated[str | None, Field(description=(
    "The names of the units with their powers, e.g. `Jy km beam-1 s-1`. "
    "Empty for a number without a unit. null if the unit is not known."))]

# A list of numbers. A number that is missing or not finite is null.
type Series = tuple[float | None, ...]

type Point = Annotated[
    tuple[float, float], Field(description="Along x, then along y.")]

type Vector = Annotated[tuple[float, float, float], Field(description=(
    "Along x, then along y, then along the line of sight, away from the "
    "observer."))]


def now() -> Time:
    """Return the present time."""
    return datetime.datetime.now(datetime.UTC)


def finite(value: float | None) -> float | None:
    """Return a number; None if it is None or not finite."""
    return None if value is None or not math.isfinite(value) \
        else float(value)


def series(values: Iterable[float]) -> Series:
    """Return a list of numbers, with None if one is not finite."""
    return tuple(map(finite, values))


@dataclasses.dataclass(frozen=True)
class OneOf:
    """
    An annotation for the type of a text that must be one of several
    words. The words come from the library, and the contract lists them:

        type FitterFamily = Annotated[str, OneOf(FITTER_FAMILY_TITLES)]
    """
    words: Collection[str]

    def __get_pydantic_core_schema__(self, *_: Any) -> CoreSchema:
        return core_schema.literal_schema(list(self.words))


class Quantity(Model):
    """A number with a unit."""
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


# The card that draws the previews, unless the user prefers another
# device. Without this card, the processor draws them.
DEFAULT_CARD = CardDriver(type='cuda', device=0)


# The driver of a device of the machine, with the same options as in the
# section `driver` of a setup
type DeviceDriver = Annotated[
    ProcessorDriver | CardDriver, Field(discriminator='type')]


class Problem(Model):
    """A problem of options, with the message of the library."""
    severity: Literal['error', 'warning']
    path: OptionPath
    """
    The path of the option that has to be changed. Empty if the problem
    is not about one option.
    """
    message: str


class Problems(Model):
    """The base class of descriptions that can have problems."""
    problems: tuple[Problem, ...]
