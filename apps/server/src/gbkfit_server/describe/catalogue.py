"""
What the library has to choose from, for the forms of the pieces: the
schema of its configurations, the folders of the pieces, its types of
components and its fitters, and the emission lines of its catalogue.
"""

import functools
from collections.abc import Iterable
from typing import Annotated, cast

import astropy.units as u

import gbkfit
import gbkfit.model
import gbkfit.project
from gbkfit.config import registered_families
from gbkfit.fitting import FITTER_FAMILY_TITLES, Fitter
from gbkfit.grid import (
    AIR_MIN_WAVELENGTH,
    Medium,
    VelocityConvention,
    air_refractive_index,
)
from gbkfit.units import format_unit
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.model import Model, OneOf, Options, Quantity
from gbkfit_server.workspace.folders import PieceFolder


__all__ = [
    'ComponentPart',
    'ComponentType',
    'FitterKind',
    'Library',
    'LineRest',
    'PieceFolderFacts',
    'emission_lines',
    'library',
    'readable_rest',
    'rest_text'
]


class ComponentPart(Model):
    """A part of a type of component (see gbkfit's ComponentPart)."""
    option: str
    """Its option among those of the component."""
    heights: str | None
    """The option of the heights of its traits; null: it has none."""


class ComponentType(Model):
    """
    A type of component: its role and its shape, the two halves of its
    type (e.g. 'line' and 'thick_disk'), its parts, and the traits it
    takes.
    """
    role: str
    role_title: str
    shape: str
    shape_title: str
    parts: tuple[ComponentPart, ...]
    """In the order people read them; its other options are settings."""
    traits: dict[str, tuple[str, ...]]
    """The types of its traits, by their kind (e.g. 'vpt')."""
    directions: tuple[str, ...]
    """Those that its velocity traits take."""
    dispersion_directions: tuple[str, ...]


type FitterFamily = Annotated[str, OneOf(FITTER_FAMILY_TITLES)]


class FitterKind(Model):
    """A kind of fitter, as it declares itself (see its FitterInfo)."""
    type: str
    family: FitterFamily
    family_title: str
    provides: tuple[str, ...]
    """
    What it gives besides its solutions and their uncertainty (e.g.
    'posterior', 'evidence').
    """
    needs: tuple[str, ...]
    """What it needs of the objective (e.g. 'residuals')."""
    is_batched: bool
    """Whether it evaluates many points at once."""
    min_free: int
    """The fewest free elements it fits."""
    properties: tuple[str, ...] | None
    """
    The properties of a free element that it reads (e.g. 'prior'); null:
    those that the fitter it runs reads.
    """


class PieceFolderFacts(Model):
    """A folder of the pieces of a project."""
    name: PieceFolder
    family: str | None
    """That of its pieces in the schema; null: they are of no one."""


class Library(Model):
    """What the library has to choose from: it changes with it only."""
    version: str
    options_schema: Options
    """The JSON Schema of the options of the pieces."""
    piece_folders: tuple[PieceFolderFacts, ...]
    component_types: dict[str, ComponentType]
    """By their type, in the order of the library."""
    fitter_kinds: tuple[FitterKind, ...]
    """By their family."""


@functools.cache
def library() -> Library:
    """Return what the library has to choose from, made once."""
    components = cast(
        dict[str, type[gbkfit.model.Component]],
        gbkfit.model.component_parser.registered_classes())
    families = list(FITTER_FAMILY_TITLES)
    return Library(
        version=gbkfit.__version__,
        options_schema=gbkfit.schema(),
        piece_folders=tuple(
            PieceFolderFacts(
                name=folder, family=gbkfit.project.piece_family(folder))
            for folder in gbkfit.project.FOLDERS),
        component_types={
            type_: _component_type(cls) for type_, cls in components.items()},
        fitter_kinds=tuple(sorted(
            (_fitter_kind(member.type, cast(type[Fitter], member.cls))
             for member in registered_families()['fitter'].members),
            key=lambda kind: families.index(kind.family))))


def _component_type(cls: type[gbkfit.model.Component]) -> ComponentType:
    """Return the type of component of a class."""
    table = cls.trait_table()
    return ComponentType(
        role=cls.role_name, role_title=cls.role_title,
        shape=cls.shape_name, shape_title=cls.shape_title,
        parts=tuple(
            ComponentPart(option=part.option, heights=part.heights)
            for part in cls.parts()),
        traits={} if table is None else {
            kind: tuple(trait.type() for trait in classes)
            for kind, classes in table.classes.items()},
        directions=() if table is None else tuple(table.directions),
        dispersion_directions=() if table is None
        else tuple(table.dispersion_directions))


def _fitter_kind(type_: str, cls: type[Fitter]) -> FitterKind:
    """Return the kind of fitter of a class."""
    info = cls.info
    # A fitter that runs another has no class of free elements
    params = info.fit_param_class
    return FitterKind(
        type=type_, family=info.family,
        family_title=FITTER_FAMILY_TITLES[info.family],
        provides=tuple(info.gives), needs=tuple(info.needs),
        is_batched=info.batches, min_free=info.min_free,
        properties=None if params is None else tuple(params.properties))


class LineRest(Model):
    """The rest of an emission line of the catalogue of the library."""
    name: str
    rest: Quantity
    """In the unit that people read it in; in vacuum."""
    values: dict[str, float | None]
    """
    By the units asked for, in the medium asked for; null: one of the
    other kind, or a wavelength below 2000 Angstrom, which has none in
    air.
    """
    velocity: float | None
    """From the rest asked for (km/s); null: none was."""


def emission_lines(
        units: Iterable[str] = (), medium: Medium | None = None,
        near: str | None = None
) -> tuple[LineRest, ...]:
    """
    Return the rests of the emission lines of the catalogue.

    Parameters
    ----------
    units : Iterable of str, optional
        The units of wavelengths or frequencies to give them in.
    medium : Medium, optional
        What the wavelengths are in, of the units and of near. The
        default is vacuum.
    near : str, optional
        The rest that their velocities are from (e.g. '6562.8
        Angstrom'), in its convention: optical of a wavelength, radio of
        a frequency.

    Raises
    ------
    Invalid
        If a unit is not one of wavelengths or frequencies, or near is
        not a rest (see gbkfit's make_rest).
    """
    with input_errors(str):
        in_units = {unit: u.Unit(unit) for unit in units}
        convention = None if near is None else VelocityConvention(
            near, medium)
    for given, unit in in_units.items():
        if u.get_physical_type(unit) not in ('length', 'frequency'):
            raise Invalid(
                f"the unit of the rests must be one of wavelengths or "
                f"frequencies; it is {given!r}")
    catalogue = gbkfit.model.LineCatalogue()
    lines = []
    for name in catalogue.names():
        rest = catalogue.line(name).rest()
        lines.append(LineRest(
            name=name, rest=readable_rest(rest),
            values={
                given: _rest_in(rest, unit, medium)
                for given, unit in in_units.items()},
            velocity=None if convention is None else float(
                convention.velocity_at(
                    _value(rest.to(u.Hz, u.spectral()), u.Hz)))))
    return tuple(lines)


def _rest_in(
        rest: u.Quantity, unit: u.UnitBase, medium: Medium | None
) -> float | None:
    """
    Return a rest in a unit, a wavelength in a medium (see LineRest).
    """
    kind = u.get_physical_type(unit)
    if kind != u.get_physical_type(rest):
        return None
    if medium != Medium.AIR or kind != 'length':
        return _value(rest, unit)
    metres = _value(rest, u.m)
    if metres < AIR_MIN_WAVELENGTH:
        return None
    return _value(u.Quantity(metres / air_refractive_index(metres), u.m), unit)


def readable_rest(rest: u.Quantity) -> Quantity:
    """
    Return a rest in the unit that people read it in: a wavelength in
    Angstrom (um from 1 um), a frequency in GHz (MHz below 1 GHz).
    """
    if u.get_physical_type(rest) == 'length':
        unit = u.Angstrom if _value(rest, u.um) < 1 else u.um
    else:
        unit = u.GHz if _value(rest, u.GHz) >= 1 else u.MHz
    return Quantity(value=_value(rest, unit), unit=format_unit(unit))


def _value(quantity: u.Quantity, unit: u.UnitBase) -> float:
    """Return the number of a quantity in a unit."""
    return float(cast(float, quantity.to_value(unit)))


def rest_text(rest: u.Quantity) -> str:
    """Return a rest as short text (see readable_rest)."""
    readable = readable_rest(rest)
    return f"{readable.value:.7g} {readable.unit}"
