"""
The observations of the projects, as their screens show them: the
problems of an observation of the options of a piece alone, without
data, as the library finds them (see gbkfit.setup.describe_observation;
those of the data it is paired with are of the setups that pair them)
and what it takes from those data (see ObservationDescription); the
problems of a part that observations share by name (a PSF, an LSF or a
noise); the sampling of an observation (its field, its slit or its
regions on the sky, and its channels, see Sampling); and what a dataset
gives an observation of a kind (its sampling and its beam, see
DatasetGives), to copy it.
"""

import dataclasses
import math
import os
from collections.abc import Mapping
from typing import Any, Literal, cast

import numpy as np

import gbkfit.project
import gbkfit.units
from gbkfit.config import (
    ConfigProblem,
    collect_problems,
    paths_relative_to,
    start_config,
    strict_mode,
)
from gbkfit.dataset import Dataset
from gbkfit.grid import Grid, SpectralAxis, sky_positions
from gbkfit.instrument import WIDTH_KINDS, lsf_parser, psf_parser
from gbkfit.observation import (
    Observation,
    ObservationRegionMoments,
    ObservationRegionSpectra,
    ObservationSky,
    ObservationSlitSpectra,
    noise_parser,
    observation_parser,
)
from gbkfit.setup import describe_observation

from .datasets import load_dataset
from .errors import input_errors
from .workspace import Workspace, setup_lines


__all__ = [
    'Channels',
    'DatasetGives',
    'Field',
    'ObservationDescription',
    'Observations',
    'PartDescription',
    'RegionMap',
    'Sampling',
    'Slit',
    'channel_velocities',
    'channels_of',
    'field_of'
]


@dataclasses.dataclass
class Field:
    """
    The field of an observation on the sky: its centre (x, y; arcsec, as
    the model measures positions: from the reference pixel of its grid,
    see sky_positions; not that pixel itself, which can be off the
    image), its width and height (arcsec), the rotation of its pixels on
    the sky (degrees; see Coords.rota), and its pixels: how many across
    and up, and their size (arcsec).
    """
    centre: tuple[float, float]
    size: tuple[float, float]
    rota: float
    pixels: tuple[int, int]
    step: tuple[float, float]


@dataclasses.dataclass
class Slit:
    """
    The slit of an observation on the sky: its centre (x, y; arcsec, as
    the model measures positions, see Field), its length and its width
    (arcsec), and its position angle, the way the positions along it
    increase (degrees).
    """
    centre: tuple[float, float]
    length: float
    width: float
    angle: float


@dataclasses.dataclass
class RegionMap:
    """
    The regions of an observation of data in regions over its field: a
    map of it of so many pixels across and up, and the region of each
    (x fastest; -1: in none).
    """
    pixels: tuple[int, int]
    region: list[int]


@dataclasses.dataclass
class Channels:
    """
    The channels of an observation: the velocities of the first and of
    the last (km/s, in the convention of its spectral axis), their width
    (km/s) and their number.
    """
    first: float
    last: float
    step: float
    size: int


@dataclasses.dataclass
class Sampling:
    """
    The sampling of an observation, as far as it is known (None for what
    it has not, or what cannot be known, e.g. of an observation with a
    problem): its field on the sky (of a grid of pixels on the sky), its
    channels, its slit, and its regions and their number.
    """
    field: Field | None = None
    channels: Channels | None = None
    slit: Slit | None = None
    regions: RegionMap | None = None
    nregions: int | None = None


@dataclasses.dataclass
class ObservationDescription:
    """
    An observation as the library describes it alone, without data: its
    problems, each at the path of its option; the options that it takes
    from the data of a fit, of one that gives none of those of its kind
    that are needed without data (e.g. neither pixels nor channels:
    that they are not given is then no problem); and whether its model
    can have missing values where the data have some (None if it cannot
    be made; see ObservationSky.model_can_have_missing_values).
    """
    problems: list[dict[str, Any]]
    from_data: list[str]
    missing_values: bool | None


@dataclasses.dataclass
class DatasetGives:
    """
    What a dataset gives an observation of a kind, to copy into it: the
    type of that kind; the options of its sampling (see
    Observation.data_options; None for one that cannot be copied, only
    taken from the data, e.g. their regions); and its PSF, the Gaussian
    of the beam of the data, if they have one beam (None, with why in
    psf_note, if not).
    """
    type: str
    sampling: dict[str, Any]
    psf: dict[str, Any] | None
    psf_note: str | None


@dataclasses.dataclass
class PartDescription:
    """
    A part that observations share (a PSF, an LSF or a noise) as the
    library describes it: its problems, each at the path of its option,
    and of an LSF with no error, the units of its widths, each with its
    kind (see LSF.width_units and WIDTH_KINDS), which tell what it needs
    to be drawn (e.g. Angstrom, of wavelength: a rest of a line).
    """
    problems: list[dict[str, Any]]
    widths: list[dict[str, str | None]] | None


# The pixels across a map of apertures, about: fine enough for the shape
# of a fibre of a few pixels of the observation (see RegionMap)
_MAP_PIXELS = 256

# The observations of data in regions
_IN_REGIONS = (ObservationRegionMoments, ObservationRegionSpectra)

# The parsers of the parts that observations share, by family
_PARTS = dict(psf=psf_parser, lsf=lsf_parser, noise=noise_parser)


class Observations:
    """The observations of the projects of a workspace."""

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def describe(
            self, project: str, observation: str | Mapping[str, Any]
    ) -> ObservationDescription:
        """
        Describe an observation of a project alone, without data: a
        piece of it by name, or the options of one (with the pieces it
        names, of the project), as the library does (see
        describe_observation and ObservationDescription).

        Raises
        ------
        NotFound
            If the project does not exist.
        """
        opened = self._workspace.open_project(project)
        problems, options = _resolved(opened, observation)
        made = None
        from_data = []
        if options is not None:
            problems, made = _made(opened, options)
            needed, from_data = _taken_from_data(options)
            if from_data:
                problems = [
                    problem for problem in problems
                    if tuple(problem.path) not in needed]
                # Its model, of the sampling that its kind starts with
                _, made = _made(opened, options | _start_of(
                    options['type'], from_data))
        return ObservationDescription(
            [_problem(problem) for problem in problems], from_data,
            made.model_can_have_missing_values()
            if isinstance(made, ObservationSky) else None)

    def sampling(
            self, project: str, observation: str | Mapping[str, Any]
    ) -> Sampling:
        """
        Return the sampling of an observation of the options of a piece
        of a project alone (with the pieces it names, of the project):
        its field, slit or regions on the sky and its channels, as far
        as the library can make it (none of them, for an observation it
        cannot make).

        Raises
        ------
        NotFound
            If the project does not exist.
        """
        opened = self._workspace.open_project(project)
        _, options = _resolved(opened, observation)
        made = None if options is None else _made(opened, options)[1]
        if made is None:
            return Sampling()
        return Sampling(
            field_of(made), channels_of(made), _slit_of(made),
            _regions_of(made), nregions_of(made))

    def of_dataset(
            self,
            project: str,
            dataset: str | Mapping[str, Any],
            type_: str | None = None
    ) -> DatasetGives:
        """
        Return what a dataset (a piece of a project by name, or its
        options) gives an observation of a type, by default that of
        such data: the options of its sampling and its beam
        (see DatasetGives).

        Raises
        ------
        NotFound
            If the project does not exist.
        Invalid
            If the type is not one of an observation, or the dataset
            cannot be read, or is of another kind of data.
        """
        data = load_dataset(self._workspace.open_project(project), dataset)
        with input_errors():
            kind = _kind_of(data) if type_ is None else cast(
                type[Observation], observation_parser.registered_class(type_))
            sampling = dict.fromkeys(
                key for key in kind.options_from_data(data) if key != 'unit'
            ) | kind.data_options(data)
        type_ = kind.type()
        beams = [item.beam() for item in data.values()]
        beams = [beam for beam in beams if beam is not None]
        if not beams:
            return DatasetGives(
                type_, sampling, None, "the data have no beam")
        beam = beams[0]
        if beam.spectral is not None:
            return DatasetGives(
                type_, sampling, None,
                "the data have a beam for each channel, which a table of "
                "the PSF gives (prep psf_casa_beams)")
        psf = dict(
            type='gauss', bmaj=float(beam.bmaj), bmin=float(beam.bmin),
            bpa=float(beam.bpa))
        return DatasetGives(type_, sampling, psf, None)

    def describe_part(
            self,
            project: str,
            family: Literal['psf', 'lsf', 'noise'],
            part: Mapping[str, Any]
    ) -> PartDescription:
        """
        Describe a part that observations share (a PSF, an LSF or a
        noise) of the options of a piece of a project (its files
        relative to the project; see PartDescription).

        Raises
        ------
        NotFound
            If the project does not exist.
        """
        root = self._workspace.open_project(project).path
        with strict_mode(False), collect_problems() as problems, \
                paths_relative_to(root):
            made = _PARTS[family].load(dict(part))
        widths = None
        if family == 'lsf' and not any(
                problem.severity == 'error' for problem in problems):
            widths = [
                dict(unit=gbkfit.units.format_unit(unit),
                     kind=WIDTH_KINDS.kind_of(unit))
                for unit in sorted(made.width_units(), key=str)]
        return PartDescription(
            [_problem(problem) for problem in problems], widths)


def field_of(observation: Any) -> Field | None:
    """
    Return the field of an observation on the sky (see Field): of its
    grid of pixels on the sky, if it has one whose first two axes are x
    and y; else None.
    """
    if not isinstance(observation, ObservationSky):
        return None
    grid = observation.grid()
    spatial = [
        axis for axis in range(len(grid.size))
        if axis != grid.spectral_axis]
    if spatial[:2] != [0, 1]:
        return None
    x, y = sky_positions(grid)
    # The middle of the first and the last pixels: that of the field
    centre = (float(x[0, 0] + x[-1, -1]) / 2, float(y[0, 0] + y[-1, -1]) / 2)
    nx, ny = grid.size[:2]
    step = (abs(float(grid.coords.step[0])), abs(float(grid.coords.step[1])))
    return Field(
        centre, (nx * step[0], ny * step[1]), float(grid.coords.rota),
        (int(nx), int(ny)), step)


def channels_of(observation: Any) -> Channels | None:
    """
    Return the channels of an observation (see Channels), if it has a
    spectral axis of a known number of them; else None.
    """
    spectral = observation.spectral() \
        if isinstance(observation, ObservationSky) else None
    if spectral is None:
        return None
    velocities, step = channel_velocities(spectral), spectral.step()
    if velocities is None or step is None:
        return None
    return Channels(
        float(velocities[0]), float(velocities[-1]), step, len(velocities))


def channel_velocities(axis: SpectralAxis) -> np.ndarray | None:
    """
    Return the velocities of the channels of a spectral axis (km/s);
    None of one that does not give them all (e.g. that takes them from
    data).
    """
    size, step, rpix, rval = axis.size(), axis.step(), axis.rpix(), axis.rval()
    if size is None or step is None or rpix is None or rval is None:
        return None
    return rval + step * (np.arange(size) - rpix)


def nregions_of(observation: Any) -> int | None:
    """
    Return the number of the regions of an observation of data in
    regions; None of the others.
    """
    return observation.regions().nregions() \
        if isinstance(observation, _IN_REGIONS) else None


def _slit_of(observation: Any) -> Slit | None:
    """Return the slit of an observation (see Slit), if it has one."""
    if not isinstance(observation, ObservationSlitSpectra):
        return None
    size, coords = observation.grid().size[0], observation.grid().coords
    step = float(coords.step[0])
    middle = float(coords.rval[0] + step * ((size - 1) / 2 - coords.rpix[0]))
    angle = np.radians(observation.slit_pa())
    # From north through east, x to the west
    return Slit(
        (float(-np.sin(angle)) * middle, float(np.cos(angle)) * middle),
        size * abs(step), float(observation.slit_width()),
        float(observation.slit_pa()))


def _regions_of(observation: Any) -> RegionMap | None:
    """
    Return the regions of an observation of data in regions, on a map of
    its field (see RegionMap), None of the others: bins on their pixels,
    apertures on finer ones. A pixel is in the region that covers at
    least half of it, the smallest of those that overlap; a region too
    small for that has the pixel that it covers the most.
    """
    if not isinstance(observation, _IN_REGIONS):
        return None
    regions, grid = observation.regions(), observation.grid().spatial()
    if regions.grid() is None:
        grid = _finer(grid, max(1, _MAP_PIXELS // max(grid.size)))
    weights = regions.weights(grid)
    region = np.full(math.prod(grid.size), -1)
    areas = np.asarray(weights.sum(axis=1)).ravel()
    for i in np.argsort(-areas, kind='stable'):
        row = slice(weights.indptr[i], weights.indptr[i + 1])
        pixels, covered = weights.indices[row], weights.data[row]
        region[pixels[covered >= min(0.5, covered.max(initial=0))]] = i
    return RegionMap((int(grid.size[0]), int(grid.size[1])), region.tolist())


def _finer(grid: Grid, factor: int) -> Grid:
    """Return a grid, each side of its pixels divided by a factor."""
    coords = grid.coords
    return Grid(
        tuple(size * factor for size in grid.size), coords._replace(
            step=tuple(step / factor for step in coords.step),
            rpix=tuple(
                (rpix + 0.5) * factor - 0.5 for rpix in coords.rpix)),
        grid.spectral_axis)


def _resolved(
        project: gbkfit.project.Project, observation: str | Mapping[str, Any]
) -> tuple[list[ConfigProblem], dict[str, Any] | None]:
    """
    Return the options of an observation of a project (a piece by name,
    or the options of one) with the pieces it names in place, None if
    they cannot be read, and their problems.
    """
    resolved = None
    # As the observation of a setup
    with collect_problems() as problems:
        resolved = gbkfit.project.resolve(
            dict(observations=[
                observation if isinstance(observation, str)
                else dict(observation)]),
            os.path.join(project.path, 'observe.yaml'), project)
    return list(problems), \
        None if resolved is None else resolved.config['observations'][0]


def _made(
        project: gbkfit.project.Project, options: Mapping[str, Any]
) -> tuple[list[ConfigProblem], Any]:
    """
    Return the problems of an observation of options (see _resolved)
    alone, without data, and the observation, if the library could make
    it (see describe_observation).
    """
    # It may name the lines that the setups of the project declare
    description = describe_observation(
        options, project.path, setup_lines(project))
    return list(description.problems), description.observation


def _taken_from_data(
        options: Mapping[str, Any]
) -> tuple[list[tuple[str]], list[str]]:
    """
    Return the paths of the options that an observation needs without
    data, and the names of all those that data give it, if it gives none
    of those it needs: it takes its sampling from the data of a fit.
    None of either, if it gives one, or is of a kind (or of no known
    kind) that declares none (see ObservationSky.required_without_data).
    """
    kind = observation_parser.registered_classes().get(
        str(options.get('type')))
    if kind is None or not issubclass(kind, ObservationSky):
        return [], []
    needed = kind.required_without_data
    if not needed or any(options.get(key) is not None for key in needed):
        return [], []
    names = [*needed, *kind.defaults_without_data]
    if 'size' in needed:
        # The centre of the grid without data, which has no default
        names.append('rpix')
    return [(key,) for key in needed], names


def _start_of(type_: str, names: list[str]) -> dict[str, Any]:
    """
    Return the options of some names that a new observation of a type
    starts with (see start_config).
    """
    start = start_config(observation_parser.registered_class(type_))
    return {key: start[key] for key in names if key in start}


def _kind_of(data: Dataset) -> type[Observation]:
    """Return the class of the observations of the kind of a dataset."""
    return next(
        kind for kind in observation_parser.registered_classes().values()
        if issubclass(kind, Observation)
        and isinstance(data, kind.dataset_class))


def _problem(problem: ConfigProblem) -> dict[str, Any]:
    """
    Return a problem as the API gives it, at the path of its option in
    the observation (not in the setup it is resolved in, see describe).
    """
    path = list(problem.path)
    if path[:2] == ['observations', 0]:
        path = path[2:]
    return dict(severity=problem.severity, path=path, message=problem.message)
