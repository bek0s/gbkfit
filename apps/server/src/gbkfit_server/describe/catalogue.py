"""
The choices that the library offers, for the forms of the pages: the
schemas of the options, the folders of pieces, the types of components
and datasets, the fitters, and the emission lines.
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
    """
    A part of a component that a user chooses, e.g. its velocity traits
    (see ComponentPart of the library).
    """
    option: str
    """The option of the component that has the part."""
    heights: str | None
    """
    The option that has the heights of the traits of the part; null if
    there is none.
    """


class ComponentType(Model):
    """
    A type of component. The name of the type has two halves: the role,
    e.g. 'line', and the shape, e.g. 'thick_disk'.
    """
    role: str
    role_title: str
    shape: str
    shape_title: str
    has_height: bool
    """
    Whether the component extends out of a plane. If not, it is a line
    when it is seen edge-on.
    """
    has_depth: bool
    """
    Whether the maps of the component are made from voxels along the
    line of sight. The time to make them then grows with the cube of
    their size, and otherwise with the square.
    """
    parts: tuple[ComponentPart, ...]
    """
    The parts, in the order for people to read. The other options of the
    component are settings.
    """
    traits: dict[str, tuple[str, ...]]
    """The types of traits, by their kind, e.g. `vpt`."""
    directions: tuple[str, ...]
    """The directions that the velocity traits can have."""
    dispersion_directions: tuple[str, ...]
    """The directions that the dispersion traits can have."""


class DatasetType(Model):
    """A type of dataset."""
    has_picture: bool
    """
    Whether `/renders/dataset-thumbnail` can draw the dataset. The data
    must be on a grid, e.g. of pixels.
    """


type FitterFamily = Annotated[str, OneOf(FITTER_FAMILY_TITLES)]


class FitterKind(Model):
    """A type of fitter (see FitterInfo of the library)."""
    type: str
    family: FitterFamily
    family_title: str
    provides: tuple[str, ...]
    """
    What the fitter gives besides solutions and their uncertainty, e.g.
    'posterior' or 'evidence'.
    """
    needs: tuple[str, ...]
    """What the fitter needs from the objective, e.g. 'residuals'."""
    is_batched: bool
    """Whether the fitter evaluates many points at once."""
    min_free: int
    """The smallest number of free elements that the fitter can fit."""
    properties: tuple[str, ...] | None
    """
    The properties of a free element that the fitter reads, e.g.
    'prior'. null for a fitter that runs another fitter: the properties
    are then those of the other fitter.
    """


class PieceFolderFacts(Model):
    """A folder of pieces of a project."""
    folder: PieceFolder
    family: str | None
    """
    The family of the pieces in the schema; null if they have none.
    """
    options: str | None
    """
    The place of the options of the pieces in `options_schema`, e.g.
    `#/$defs/Galaxy`. null for `comparisons`. A comparison has one
    option, `runs`: the runs to compare, each with its path in its
    project, e.g. `runs/thin/2`.
    """


type PreparationTask = Literal[
    'prep_pixel_brightness', 'prep_pixel_spectra', 'prep_pixel_moments']


class Library(Model):
    """
    The choices that the library offers. They change only with the
    version of the library.
    """
    version: str
    options_schema: Options
    """The JSON Schema of the options of all pieces."""
    preparation_options: dict[PreparationTask, Options]
    """
    The JSON Schema of the options of each task that prepares files of
    data (see `POST /preparations`).
    """
    piece_folders: tuple[PieceFolderFacts, ...]
    component_types: dict[str, ComponentType]
    """The types of components, in the order of the library."""
    dataset_types: dict[str, DatasetType]
    """The types of datasets, in the order of the library."""
    fitter_kinds: tuple[FitterKind, ...]
    """The types of fitters, sorted by family."""


# The places in the schema of the options of pieces that have no family
_OPTIONS = dict(
    galaxies='#/$defs/Galaxy', lenses='#/$defs/Lens',
    params='#/properties/params', setups='#')


@functools.cache
def library() -> Library:
    """
    Return the choices that the library offers. They are made once.
    """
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
    Return the JSON Schema of the options of a task of the library. The
    options for the output are left out, because the server chooses
    where the files go.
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
    """Return the facts about a folder of pieces."""
    if folder in STUDIO_PIECES:
        return PieceFolderFacts(folder=folder, family=None, options=None)
    family = gbkfit.project.piece_family(folder)
    return PieceFolderFacts(
        folder=folder, family=family,
        options=_OPTIONS[folder] if family is None else f'#/$defs/{family}')


def _component_type(cls: type[gbkfit.model.Component]) -> ComponentType:
    """Return the description of a class of components."""
    table = cls.trait_table()
    return ComponentType(
        role=cls.role_name, role_title=cls.role_title,
        shape=cls.shape_name, shape_title=cls.shape_title,
        has_height=_has_height(cls),
        # Particles have heights too, but are drawn one by one, not as
        # voxels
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
    Check whether the components of a class extend out of a plane. A
    class of disks tells this itself. Points do not, and all others do.
    """
    if issubclass(cls, Disk):
        return cls.has_height()
    return not issubclass(cls, Point)


def _fitter_kind(type_: str, cls: type[Fitter]) -> FitterKind:
    """Return the description of a class of fitters."""
    info = cls.info
    # A fitter that runs another fitter has no class for its free
    # elements
    params = info.fit_param_class
    return FitterKind(
        type=type_, family=info.family,
        family_title=FITTER_FAMILY_TITLES[info.family],
        provides=tuple(info.gives), needs=tuple(info.needs),
        is_batched=info.batches, min_free=info.min_free,
        properties=None if params is None else tuple(params.properties))


class LineRest(Model):
    """An emission line of the catalogue, with its rest."""
    name: str
    rest: Quantity
    """
    The rest, in the unit that people use for the line. A wavelength is
    in vacuum.
    """
    values: dict[str, float | None]
    """
    The rest in each unit of the request, for the medium of the request.
    null if the unit is of the other kind, e.g. a frequency for a rest
    that is a wavelength, or for a wavelength in air below 2000
    Angstrom.
    """
    velocity: float | None
    """
    The velocity of the line from the rest `near` of the request (km/s);
    null if the request has none.
    """


def emission_lines(
        units: Iterable[str] = (), medium: Medium | None = None,
        near: str | None = None
) -> tuple[LineRest, ...]:
    """
    Return the emission lines of the catalogue, with their rests.

    Parameters
    ----------
    units : Iterable of str, optional
        More units for the rests: units of wavelength or of frequency.
    medium : Medium, optional
        The medium of the wavelengths, in the result and in `near`. The
        default is vacuum.
    near : str, optional
        A rest, e.g. '6562.8 Angstrom'. The velocity of each line is
        measured from this rest, in the optical convention for a
        wavelength, and in the radio convention for a frequency.

    Raises
    ------
    Invalid
        If a unit is not one of wavelength or frequency, or if near is
        not a rest (see make_rest of the library).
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
    Return a rest in a unit, as a wavelength in a medium or as a
    frequency. None if the rest has no value in this unit (see
    LineRest).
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
