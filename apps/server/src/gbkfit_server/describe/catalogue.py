"""
What the library has to choose from, for the forms of the pieces: the
schema of its configurations, the folders of the pieces, its types of
components, and the emission lines of its catalogue.
"""

import functools
from typing import Any, cast

import astropy.units as u
from pydantic import BaseModel

import gbkfit
import gbkfit.model
import gbkfit.project
from gbkfit.grid import (
    AIR_MIN_WAVELENGTH,
    Medium,
    VelocityConvention,
    air_refractive_index,
)
from gbkfit_server.errors import Invalid, input_errors


__all__ = [
    'CatalogueLine',
    'ComponentPartInfo',
    'ComponentType',
    'PieceFolder',
    'component_types',
    'config_schema',
    'emission_lines',
    'piece_folders',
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


class ComponentPartInfo(BaseModel):
    """
    A part of a type of component (see gbkfit's ComponentPart): its
    option, and the option of the height traits paired with its traits,
    if any.
    """
    option: str
    heights: str | None


class ComponentType(BaseModel):
    """
    A type of component: its role and its shape, the two halves of its
    type, with their titles (e.g. 'line', 'Lines'; 'thick_disk',
    'Thick disk'; see gbkfit's Component.role_name), its parts, in the
    order people read them (see Component.parts; its other options are
    its settings), and the traits it takes (see TraitTable), if it takes
    traits: the types of its traits of each kind
    (e.g. 'vpt': ['uniform', 'arctan', ...]), and the directions of its
    velocity and dispersion traits.
    """
    role: str
    role_title: str
    shape: str
    shape_title: str
    parts: list[ComponentPartInfo]
    traits: dict[str, list[str]]
    directions: list[str]
    dispersion_directions: list[str]


class PieceFolder(BaseModel):
    """
    A folder of the pieces (or the setups) of projects (see
    gbkfit.project.FOLDERS): its name (e.g. 'psfs'), and the family of
    its pieces in the schema, if they are members of one (e.g. 'psf').
    """
    name: str
    family: str | None = None


@functools.cache
def config_schema() -> dict[str, Any]:
    """
    Return the JSON Schema of the configurations of GBKFIT (see
    gbkfit.schema), made once.
    """
    return gbkfit.schema()


def piece_folders() -> list[PieceFolder]:
    """
    Return the folders of the pieces and setups of projects, each with
    the family of its pieces in the schema, if any.
    """
    return [
        PieceFolder(name=folder, family=gbkfit.project.piece_family(folder))
        for folder in gbkfit.project.FOLDERS]


def component_types() -> dict[str, ComponentType]:
    """
    Return each type of component, by its type, in the order of the
    library: its parts, and the traits it takes
    (see Component.trait_table).
    """
    registered = cast(
        dict[str, type[gbkfit.model.Component]],
        gbkfit.model.component_parser.registered_classes())
    types = {}
    for type_, cls in registered.items():
        table = cls.trait_table()
        types[type_] = ComponentType(
            role=cls.role_name, role_title=cls.role_title,
            shape=cls.shape_name, shape_title=cls.shape_title,
            parts=[
                ComponentPartInfo(option=part.option, heights=part.heights)
                for part in cls.parts()],
            traits={} if table is None else {
                kind: [trait.type() for trait in classes]
                for kind, classes in table.classes.items()},
            directions=[] if table is None else list(table.directions),
            dispersion_directions=[] if table is None
            else list(table.dispersion_directions))
    return types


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
