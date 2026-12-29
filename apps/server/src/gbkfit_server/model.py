"""
The base of the shapes of the contract, and those that they share: what
clients send and what the server answers (see api/contract.py).
"""

from collections.abc import Collection
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    WithJsonSchema,
)


__all__ = [
    'Model',
    'OptionPath',
    'Options',
    'Point',
    'Problem',
    'Quantity',
    'Series',
    'Time',
    'Unit',
    'word_of'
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

# A unit: '' of a number without one, null if it is not known
type Unit = str | None

# Numbers in a row, null where there is none
type Series = tuple[float | None, ...]

# A position: x, y
type Point = tuple[float, float]


def word_of(words: Collection[str]) -> Any:
    """
    Return the type of a word of a list that the library keeps, which
    the contract then gives (e.g. of the families of the fitters).
    """
    def check(word: str) -> str:
        if word not in words:
            raise ValueError(f"must be one of {', '.join(words)}")
        return word
    return Annotated[
        str, AfterValidator(check),
        WithJsonSchema(dict(type='string', enum=list(words)))]


class Quantity(Model):
    """A number and its unit."""
    value: float
    unit: str


class Problem(Model):
    """What is wrong with options, as the library says it."""
    severity: Literal['error', 'warning']
    path: OptionPath
    """That of the option that mends it; empty if no one does."""
    message: str
