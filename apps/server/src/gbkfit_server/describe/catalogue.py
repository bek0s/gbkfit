"""
What the library has to choose from, for the forms of the pieces: the
schema of its configurations, the folders of the pieces, its types of
components and its fitters, and the emission lines of its catalogue.
"""

import functools
from typing import Annotated, Any, cast

import astropy.units as u
from pydantic import BaseModel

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
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.model import Model, OneOf, Options
from gbkfit_server.workspace.folders import PieceFolder


__all__ = [
    'CatalogueLine',
    'ComponentPart',
    'ComponentType',
    'FitterKind',
    'Library',
    'PieceFolderFacts',
    'emission_lines',
    'library',
    'rest_text'
]


class CatalogueLine(BaseModel):
    """
    An emission line of the catalogue of GBKFIT (see its LineCatalogue):
    its name and its rest as text (e.g. '6564.61 Angstrom', in vacuum);
    and if asked (see the route /lines), its rest in the unit of a
    spectral axis, its wavelength in the medium of the axis (none of a
    rest of the other kind, or in air below 2000 Angstrom), and its
    velocity from a rest (km/s, of the convention of that rest: optical
    of a wavelength, radio of a frequency).
    """
    name: str
    rest: str
    value: float | None = None
    velocity: float | None = None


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


def emission_lines(
        unit: str | None = None, medium: Medium | None = None,
        near: str | None = None
) -> list[CatalogueLine]:
    """
    Return the emission lines of the catalogue of GBKFIT; if given, with
    their rests in the unit of a spectral axis of wavelengths or
    frequencies and the medium of its wavelengths (vacuum by default),
    and their velocities from a rest of it (near, e.g.
    '6562.8 Angstrom', in that medium).

    Raises
    ------
    Invalid
        If the unit is not one of wavelengths or frequencies, or near is
        not a rest of them (see gbkfit's make_rest).
    """
    with input_errors(str):
        in_unit = None if unit is None else u.Unit(unit)
        convention = None if near is None else VelocityConvention(
            near, medium)
    if in_unit is not None \
            and in_unit.physical_type not in ('length', 'frequency'):
        raise Invalid(
            f"the unit of the rests must be one of wavelengths or "
            f"frequencies; it is {unit!r}")
    catalogue = gbkfit.model.LineCatalogue()
    return [
        _catalogue_line(catalogue.line(name), in_unit, medium, convention)
        for name in catalogue.names()]


def _catalogue_line(
        line: Any, unit: u.UnitBase | None,
        medium: Medium | None, near: VelocityConvention | None
) -> CatalogueLine:
    """
    Return a line of the catalogue (see CatalogueLine), with its rest in
    a unit and medium, and its velocity from a rest, if given.
    """
    rest = line.rest()
    value = None
    if unit is not None and unit.physical_type == rest.unit.physical_type:
        if medium != Medium.AIR or rest.unit.physical_type != 'length':
            value = rest.to_value(unit)
        elif (metres := rest.to_value('m')) >= AIR_MIN_WAVELENGTH:
            air = metres / air_refractive_index(metres)
            value = (air * u.m).to_value(unit)
    velocity = None if near is None else float(near.velocity_at(
        rest.to_value(u.Hz, u.spectral())))
    return CatalogueLine(
        name=line.name(), rest=rest_text(rest), value=value,
        velocity=velocity)


def rest_text(rest: u.Quantity) -> str:
    """
    Return a rest wavelength or frequency as short text, as the Studio
    shows it: a wavelength in Angstrom (um from 1 um), a frequency in
    GHz (MHz below 1 GHz).
    """
    if u.get_physical_type(rest) == 'length':
        unit = 'Angstrom' if rest < u.Quantity(1, 'um') else 'um'
    else:
        unit = 'GHz' if rest >= u.Quantity(1, 'GHz') else 'MHz'
    return f"{rest.to_value(unit):.7g} {unit}"
