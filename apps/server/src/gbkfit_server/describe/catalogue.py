"""
What the library has to choose from, for the forms of the pieces: the
schemas of its configurations and of its preparations of data, the
folders of the pieces, its types of components and of datasets and its
fitters, and the emission lines of its catalogue.
"""

import functools
import inspect
import typing
from collections.abc import Iterable
from typing import Annotated, Literal, cast

import astropy.units as u

import gbkfit
import gbkfit.model
import gbkfit.project
import gbkfit.tasks
from gbkfit.config import SchemaWriter, option_types, registered_families
from gbkfit.dataset import Dataset, dataset_parser
from gbkfit.fitting import FITTER_FAMILY_TITLES, Fitter
from gbkfit.grid import (
    AIR_MIN_WAVELENGTH,
    Medium,
    VelocityConvention,
    air_refractive_index,
)
from gbkfit.model import Disk, Particles, Point
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.model import Model, OneOf, Options, Quantity
from gbkfit_server.scene.axes import readable_rest, value_in
from gbkfit_server.scene.pictures import has_picture
from gbkfit_server.workspace.folders import (
    PIECE_FOLDERS,
    STUDIO_PIECES,
    PieceFolder,
)


__all__ = [
    'ComponentPart',
    'ComponentType',
    'DatasetType',
    'FitterKind',
    'Library',
    'LineRest',
    'PieceFolderFacts',
    'PreparationTask',
    'emission_lines',
    'library'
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
    has_height: bool
    """false: it lies in a plane; edge-on, it is a line."""
    has_depth: bool
    """
    Whether its maps are of voxels along the line of sight: they cost
    as the cube of their size, those of others as its square.
    """
    parts: tuple[ComponentPart, ...]
    """In the order people read them; its other options are settings."""
    traits: dict[str, tuple[str, ...]]
    """The types of its traits, by their kind (e.g. 'vpt')."""
    directions: tuple[str, ...]
    """Those that its velocity traits take."""
    dispersion_directions: tuple[str, ...]


class DatasetType(Model):
    """A type of dataset."""
    has_picture: bool
    """
    Whether `/renders/dataset-thumbnail` draws it: it is on a grid, e.g.
    of pixels.
    """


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
    folder: PieceFolder
    family: str | None
    """That of its pieces in the schema; null: they are of no one."""
    options: str | None
    """
    Where in `options_schema` those of its pieces are, e.g.
    `#/$defs/Galaxy`; null: of `comparisons`, whose one option, `runs`,
    has the runs that are compared, each from its project (e.g.
    `runs/thin/2`).
    """


type PreparationTask = Literal[
    'prep_pixel_brightness', 'prep_pixel_spectra', 'prep_pixel_moments']


class Library(Model):
    """What the library has to choose from: it changes with it only."""
    version: str
    options_schema: Options
    """The JSON Schema of the options of the pieces."""
    preparation_options: dict[PreparationTask, Options]
    """
    That of the options of each task that prepares files of data, as
    `POST /preparations` takes them.
    """
    piece_folders: tuple[PieceFolderFacts, ...]
    component_types: dict[str, ComponentType]
    """By their type, in the order of the library."""
    dataset_types: dict[str, DatasetType]
    """By their type, in the order of the library."""
    fitter_kinds: tuple[FitterKind, ...]
    """By their family."""


# Where the options of the pieces of no family are in the schema
_OPTIONS = dict(
    galaxies='#/$defs/Galaxy', lenses='#/$defs/Lens',
    params='#/properties/params', setups='#')


@functools.cache
def library() -> Library:
    """Return what the library has to choose from, made once."""
    components = cast(
        dict[str, type[gbkfit.model.Component]],
        gbkfit.model.component_parser.registered_classes())
    datasets = cast(
        dict[str, type[Dataset]], dataset_parser.registered_classes())
    families = list(FITTER_FAMILY_TITLES)
    return Library(
        version=gbkfit.__version__,
        options_schema=gbkfit.schema(),
        preparation_options={
            task: _task_schema(task)
            for task in typing.get_args(PreparationTask.__value__)},
        piece_folders=tuple(map(_folder_facts, PIECE_FOLDERS)),
        component_types={
            type_: _component_type(cls) for type_, cls in components.items()},
        dataset_types={
            type_: DatasetType(has_picture=has_picture(cls))
            for type_, cls in datasets.items()},
        fitter_kinds=tuple(sorted(
            (_fitter_kind(member.type, cast(type[Fitter], member.cls))
             for member in registered_families()['fitter'].members),
            key=lambda kind: families.index(kind.family))))


def _task_schema(task: PreparationTask) -> Options:
    """
    Return the JSON Schema of the options of a task of the library, but
    of where it writes: the server says that.
    """
    function = gbkfit.tasks.task_function(task)
    writer, options, needed = SchemaWriter(), {}, []
    defaults = inspect.signature(function).parameters
    for name, type_ in option_types(function).items():
        if name in ('output_dir', 'if_exists'):
            continue
        options[name] = writer.option(type_)
        if (default := defaults[name].default) is inspect.Parameter.empty:
            needed.append(name)
        else:
            options[name] |= dict(default=default)
    return writer.document(task, dict(
        type='object', properties=options, required=needed,
        additionalProperties=False))


def _folder_facts(folder: str) -> PieceFolderFacts:
    """Return what a folder of pieces has."""
    if folder in STUDIO_PIECES:
        return PieceFolderFacts(folder=folder, family=None, options=None)
    family = gbkfit.project.piece_family(folder)
    return PieceFolderFacts(
        folder=folder, family=family,
        options=_OPTIONS[folder] if family is None else f'#/$defs/{family}')


def _component_type(cls: type[gbkfit.model.Component]) -> ComponentType:
    """Return the type of component of a class."""
    table = cls.trait_table()
    return ComponentType(
        role=cls.role_name, role_title=cls.role_title,
        shape=cls.shape_name, shape_title=cls.shape_title,
        has_height=_has_height(cls),
        # Particles have a height, but are drawn one by one
        has_depth=_has_height(cls) and not issubclass(cls, Particles),
        parts=tuple(
            ComponentPart(option=part.option, heights=part.heights)
            for part in cls.parts()),
        traits={} if table is None else {
            kind: tuple(trait.type() for trait in classes)
            for kind, classes in table.classes.items()},
        directions=() if table is None else tuple(table.directions),
        dispersion_directions=() if table is None
        else tuple(table.dispersion_directions))


def _has_height(cls: type[gbkfit.model.Component]) -> bool:
    """
    Check whether the components of a class reach out of a plane: disks
    say it of themselves, and points do not.
    """
    if issubclass(cls, Disk):
        return cls.has_height()
    return not issubclass(cls, Point)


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
                    value_in(rest.to(u.Hz, u.spectral()), u.Hz)))))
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
        return value_in(rest, unit)
    metres = value_in(rest, u.m)
    if metres < AIR_MIN_WAVELENGTH:
        return None
    return value_in(u.Quantity(metres / air_refractive_index(metres), u.m), unit)
