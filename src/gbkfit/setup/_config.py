"""
The configurations of setups: their sections (see schema), the families
of their options (see catalogue), and their reading (read_config),
description without devices (describe) and setting up (load).
"""

import collections
import dataclasses
import json
import logging
import os
import typing
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, NamedTuple

import annotated_types
import astropy.units
from pydantic import PositiveInt
import ruamel.yaml

from gbkfit.config import (
    FORMAT_VERSION, ConfigError, ConfigLeaf, ConfigProblem, Family, Parser,
    SchemaWriter,
    collect_problems, config_leaves, config_path, from_config,
    name_problem, paths_relative_to, plain_values, raise_all,
    registered_families, report_unknown, strict_mode, type_problem, warn)
from gbkfit.cosmology import Cosmology, cosmology_parser
from gbkfit.dataset import Dataset, dataset_parser
import gbkfit.lensing
import gbkfit.model
import gbkfit.observation
import gbkfit.project
from gbkfit.driver import Driver, driver_by_name, driver_parser
from gbkfit.driver.drivers import DriverHost
from gbkfit.fitting import BootstrapOptions, Fitter, fitter_parser
from gbkfit.objective import Likelihood, Likelihoods, check_solves
from gbkfit.observation import DepthGroup, ObservationGroup
from gbkfit.parallel import Workers, workers_parser
from gbkfit.params import (
    ParamDesc, ParamSpace, ParamSpaceConfig, load_pdescs,
    param_space_parser)
from gbkfit.utils import iterutils
from ._setup import MockOptions, Setup


__all__ = [
    'ConfigFile',
    'Description',
    'GalaxyDescription',
    'ObservationDescription',
    'catalogue',
    'describe',
    'describe_galaxy',
    'describe_observation',
    'load',
    'read_config',
    'schema',
    'setup_leaves'
]


_log = logging.getLogger(__name__)


class _Section(NamedTuple):
    """
    A section of configurations (see schema): the type of its
    value, as that of an option; what it is; whether it is required;
    whether it can be a list of values of the type (or one); and the
    options that each of them has besides its own.
    """

    type: Any
    desc: str
    required: bool = False
    listed: bool = False
    item_options: Mapping[str, Any] = {}


# The form of the section 'likelihoods': one likelihood for every
# observation (a dictionary with its type), or likelihoods by
# observation name (see Likelihoods)
_LIKELIHOODS = Likelihood | Mapping[str, Likelihood]


# A group of the section 'depth_order': {name: [galaxies]}
_DEPTH_GROUP = Annotated[
    Mapping[str, Sequence[str]], annotated_types.Len(1, 1)]


# The sections of configurations, by name
_SECTIONS = dict(
    version=_Section(
        PositiveInt,
        "The version of the format of the configuration (gbkfit-cli "
        "migrate rewrites those of older versions)."),
    root=_Section(
        str,
        "The directory that the relative paths of the configuration are "
        "relative to, itself relative to the directory of its file."),
    galaxies=_Section(
        gbkfit.model.Galaxy, "The galaxies.", True, True,
        dict(driver=str)),
    lenses=_Section(
        gbkfit.lensing.Lens,
        "The gravitational lenses, which bend the light of the galaxies "
        "behind them in every observation.", False, True),
    observations=_Section(
        gbkfit.observation.Observation, "The observations of the galaxies.",
        True, True, dict(driver=str)),
    seen=_Section(
        Sequence[str | Sequence[str] | None],
        "What each observation sees, one item for each, in their order: "
        "null for everything, or names of galaxies, which it sees whole, "
        "and of components ('galaxy.component', or the component alone "
        "when there is one galaxy), which it sees alone of their galaxies; "
        "without it, every observation sees everything."),
    datasets=_Section(
        Dataset | None,
        "The data of the observations, one for each, in their order (null "
        "for one without data); without it, no observation has data. The "
        "data win: they give the options of their observation that data "
        "give (e.g. its grid).", False, True),
    likelihoods=_Section(
        _LIKELIHOODS,
        "How the models of the observations with data are compared with "
        "them: one likelihood for every observation, or likelihoods by "
        "observation name (Gaussian for the others); Gaussian by default."),
    params=_Section(ParamSpaceConfig, "The parameters.", True),
    pdescs=_Section(
        Mapping[str, ParamDesc],
        "The descriptions of parameters of the configuration, by name."),
    driver=_Section(Driver, "The driver of the galaxies and observations."),
    drivers=_Section(
        Mapping[str, Driver],
        "The drivers, by name, which galaxies and observations name."),
    lines=_Section(
        Mapping[str, str | astropy.units.Quantity],
        "Emission lines, by name: their rest wavelength or frequency."),
    bands=_Section(
        Mapping[str, str | astropy.units.Quantity],
        "Bands, by name: their effective wavelength."),
    depth_order=_Section(
        Sequence[str | _DEPTH_GROUP],
        "The order of the galaxies along the line of sight: names, and "
        "groups of them as {name: [galaxies]}."),
    cosmology=_Section(
        Cosmology,
        "The cosmology of the galaxies: of their epochs and of their "
        "cosmological distances; Planck18 by default."),
    fitter=_Section(Fitter, "The fitter."),
    workers=_Section(
        Workers, "The workers of evaluations of several parameters at once."),
    mock=_Section(MockOptions, "Mock data of the observations."),
    bootstrap=_Section(BootstrapOptions, "A bootstrap of a fit."))


# The sections that are lists of items (or one), and the required
# sections, and the others (but those read before them,
# see _check_version and _root)
_LISTED = tuple(k for k, v in _SECTIONS.items() if v.listed)
_REQUIRED = tuple(k for k, v in _SECTIONS.items() if v.required)
_OPTIONAL = tuple(
    k for k, v in _SECTIONS.items()
    if not v.required and k not in ('version', 'root'))

# The sections that are dictionaries (of options, or by name): all but
# those read first, the listed ones and the lists (e.g. 'seen')
_DICTIONARIES = tuple(
    k for k, v in _SECTIONS.items()
    if k not in ('version', 'root') and not v.listed
    and typing.get_origin(v.type) is not Sequence)


class ConfigFile(NamedTuple):
    """
    A configuration read from its file (see read_config): the
    configuration, the directory its relative paths are relative to (its
    root), and the project it is in, if any (see gbkfit.project), with
    the name of its setup (if it is in the folder of the setups) and its
    sources (see gbkfit.project.Sources).

    Attributes
    ----------
    config : dict
        The configuration.
    root : str
        The directory its relative paths are relative to.
    project : Project or None
        The project it is in, if any.
    setup : str or None
        The name of its setup in the project, if it is one.
    sources : Sources or None
        The files of it and of its pieces; None if it is not read from
        a file.
    """
    config: dict[str, Any]
    root: str
    project: gbkfit.project.Project | None
    setup: str | None
    sources: gbkfit.project.Sources | None


@dataclasses.dataclass(frozen=True)
class Description:
    """
    A configuration described without devices (see describe).

    Attributes
    ----------
    problems : tuple of ConfigProblem
        Its warnings and its unknown names, then its error, if any, each
        with its path in the configuration (see ConfigProblem).
    config : dict or None
        The configuration, as plain values (see read_config), if it
        could be read.
    group : ObservationGroup or None
        Its galaxies and their observations, if it has no error before
        them.
    likelihoods : Likelihoods or None
        The likelihoods of its observations, if it has no error before
        them.
    params : ParamSpace or None
        Its parameters, with their descriptions, if it has no error
        before them.
    fitter : Fitter or None
        Its fitter, if it has one and no error before it.
    sources : Sources or None
        The files of it and of its pieces, if it was read from a file.
    root : str or None
        The directory that its relative paths are relative to
        (see load), if it could be read.
    """
    problems: tuple[ConfigProblem, ...]
    config: dict[str, Any] | None
    group: ObservationGroup | None
    likelihoods: Likelihoods | None
    params: ParamSpace | None
    fitter: Fitter | None
    sources: gbkfit.project.Sources | None
    root: str | None


@dataclasses.dataclass(frozen=True)
class GalaxyDescription:
    """
    The configuration of a galaxy alone, described without devices or
    observations (see describe_galaxy).

    Attributes
    ----------
    problems : tuple of ConfigProblem
        Its warnings and its unknown names, then its error, if any, each
        with its path in the configuration of the galaxy.
    galaxy : Galaxy or None
        The galaxy, if it has no error: its parameters
        (see Galaxy.pdescs) and the options that make them
        (see Galaxy.param_owners).
    """
    problems: tuple[ConfigProblem, ...]
    galaxy: gbkfit.model.Galaxy | None


@dataclasses.dataclass(frozen=True)
class ObservationDescription:
    """
    The configuration of an observation alone, described without devices
    or galaxies (see describe_observation).

    Attributes
    ----------
    problems : tuple of ConfigProblem
        Its warnings and its unknown names, then its error, if any, each
        with its path in the configuration of the observation.
    observation : Observation or None
        The observation, if it has no error.
    """
    problems: tuple[ConfigProblem, ...]
    observation: gbkfit.observation.Observation | None


@dataclasses.dataclass
class _Sections:
    """
    The sections of a configuration, loaded (see _load_sections): None
    for those it does not have, or that an error came before.

    Attributes
    ----------
    group : ObservationGroup or None
        Its galaxies and their observations.
    likelihoods : Likelihoods or None
        The likelihoods of its observations.
    params : ParamSpace or None
        Its parameters.
    fitter : Fitter or None
        Its fitter.
    mock : MockOptions or None
        Its options of mock data.
    bootstrap : BootstrapOptions or None
        Its options of a bootstrap.
    driver : Driver or None
        The driver of the galaxies and observations that name none
        (see _load_placement).
    placement : dict or None
        The drivers of those that name one, by label.
    workers : Workers or None
        Its workers.
    """
    group: ObservationGroup | None = None
    likelihoods: Likelihoods | None = None
    params: ParamSpace | None = None
    fitter: Fitter | None = None
    mock: MockOptions | None = None
    bootstrap: BootstrapOptions | None = None
    driver: Any = None
    placement: dict[str, Any] | None = None
    workers: Workers | None = None


def catalogue() -> dict[str, Family]:
    """
    Return the catalogue of GBKFIT: its families, the base classes whose
    configurations choose one of their members by its type (the option
    'type'; e.g. the PSFs), and their members (see Family).

    A member that needs modules GBKFIT does not always have (e.g. the
    nautilus fitter, or the cuda driver; see Serializable.requires) is
    in it whether they are installed or not, with what to install.

    Returns
    -------
    dict
        The families, by name, in the order of their names.
    """
    # This module imports the whole library, and so every family
    return registered_families()


def setup_leaves(config: Mapping[str, Any]) -> Iterator[ConfigLeaf]:
    """
    Yield the leaves of a configuration (as plain values) that name
    files or other parts of it (see gbkfit.config.config_leaves), by the
    types of its sections. Unknown sections have none.

    Parameters
    ----------
    config : Mapping
        The configuration.

    Yields
    ------
    ConfigLeaf
        Each leaf, with its path from the configuration (its section
        first; e.g. ('datasets', 0, 'data')).
    """
    for name, value in config.items():
        if (section := _SECTIONS.get(name)) is None:
            continue
        type_ = section.type | list[section.type] if section.listed \
            else section.type
        for leaf in config_leaves(value, type_):
            yield leaf._replace(path=(name, *leaf.path))


def schema() -> dict[str, Any]:
    """
    Return the JSON Schema (2020-12) of the configurations of GBKFIT.

    It is written from the signatures of the constructors that
    configurations call: the options of each, with their types, ranges,
    choices, units (the keyword 'unit'), defaults and descriptions. The
    members of families that need modules that are not installed are in
    it too, with the keywords 'available' (false) and 'requires' (what
    to install): it is the same on every machine. Classes have the
    schemas of their own configurations (see Serializable.schema).

    Returns
    -------
    dict
        The schema.
    """
    writer = SchemaWriter()
    properties = {}
    for name, section in _SECTIONS.items():
        value = writer.option(section.type)
        if section.item_options:
            value = writer.with_options(value, section.item_options)
        if section.listed:
            value = {'anyOf': [value, {'type': 'array', 'items': value}]}
        if not section.required and name != 'version':
            # Null: as if left out, or empty (see _prepare_config)
            value = {'anyOf': [value, {'type': 'null'}]}
        properties[name] = value | {'description': section.desc}
    # Of a configuration out of a project, which gives its version
    return writer.document('GBKFIT configuration', {
        'type': 'object', 'properties': properties,
        'required': ['version', *_REQUIRED], 'additionalProperties': False})


def read_config(
        filename: str,
        required: tuple[str, ...] = _REQUIRED,
        optional: tuple[str, ...] = _OPTIONAL,
        texts: Mapping[str, str] | None = None
) -> ConfigFile:
    """
    Read a configuration file (YAML or JSON), with the pieces of its
    project that it names in place (see gbkfit.project.resolve), and
    check its sections.

    Parameters
    ----------
    filename : str
        The file.
    required, optional : tuple of str, optional
        The names of the required and the optional sections; by default
        those of every configuration, and all the others (see above).
    texts : Mapping of str to str, optional
        Texts to read in place of files, by their absolute paths: of the
        configuration, or of pieces of its project (e.g. edits not saved
        yet).

    Returns
    -------
    ConfigFile
        The configuration, as plain JSON values (see load). Its root is
        its optional section 'root' (itself relative to the file), or by
        default the folder of its project, or else the directory of the
        file.

    Raises
    ------
    OSError
        If the file cannot be read (e.g. it is missing).
    ConfigError
        If it is not YAML or JSON (as its extension says) or not a
        dictionary, its project or the pieces it names are invalid
        (see gbkfit.project.resolve), it is not of the current version
        of the format, a required section is missing, or a section is
        unknown (see report_unknown) or of the wrong type.
    """
    filename = os.path.abspath(filename)
    texts = texts or {}
    text = (texts[filename] if filename in texts
            else Path(filename).read_text(encoding='utf-8'))
    # JSON by its extension, else YAML 1.2 (the round-trip loader of
    # ruamel.yaml; its fast one reads YAML 1.1)
    language = 'JSON' if filename.endswith('.json') else 'YAML'
    try:
        cfg = (json.loads(text, object_pairs_hook=_json_object)
               if language == 'JSON' else ruamel.yaml.YAML().load(text))
    except (ruamel.yaml.YAMLError, ValueError) as e:
        raise ConfigError(
            f"the configuration file {filename} is not {language}: "
            f"{e}") from e
    if cfg is None:
        # An empty file
        cfg = {}
    if not isinstance(cfg, dict):
        what = 'a list' if isinstance(cfg, list) else repr(cfg)
        raise ConfigError(
            f"the configuration file {filename} must be a dictionary of "
            f"sections; it is {what}")
    root = _root(cfg)
    try:
        project = gbkfit.project.find(filename)
    except ValueError as e:
        raise ConfigError(str(e)) from e
    if project is not None and texts:
        project = gbkfit.project.Project(project.path, texts)
    _check_version(cfg, project)
    directory = (os.path.dirname(filename) if project is None
                 else project.path)
    if root is not None:
        directory = os.path.normpath(
            os.path.join(os.path.dirname(filename), root))
    setup = None
    if project is not None:
        setup = project.setup_name(filename)
        _log.info(f"in the project {project.path}")
    cfg, sources = gbkfit.project.resolve(cfg, filename, project)
    return ConfigFile(
        _prepare_config(cfg, required, optional), directory, project, setup,
        sources)


def describe(
        config: str | Mapping[str, Any],
        texts: Mapping[str, str] | None = None
) -> Description:
    """
    Describe a configuration without devices: load its galaxies, their
    observations and likelihoods, its parameters, its fitter and its
    options of mock data and of a bootstrap as descriptions, with every
    rule of them checked (see ObservationGroup), but no drivers and no
    plans; and collect its problems, past its unknown names
    (see collect_problems). Its drivers are checked by name and type
    only.

    Parameters
    ----------
    config : str or Mapping
        The configuration: its file (see read_config), or a dictionary
        (see load).
    texts : Mapping of str to str, optional
        Texts to read in place of files, by their absolute paths
        (see read_config): of the configuration, or of the pieces of its
        project (e.g. edits not saved yet).

    Returns
    -------
    Description
        What it describes, as far as it could be loaded, and its
        problems.
    """
    file = None
    # Filled as they load: those before an error are described
    sections = _Sections()
    # Lenient, to list every unknown name
    with strict_mode(False), collect_problems() as problems:
        file = (read_config(config, texts=texts) if isinstance(config, str)
                else _config_file(config))
        with paths_relative_to(file.root):
            _load_sections(
                file.config, None, described=True, sections=sections)
    return Description(
        tuple(problems), None if file is None else file.config,
        sections.group, sections.likelihoods, sections.params,
        sections.fitter, None if file is None else file.sources,
        None if file is None else file.root)


def describe_galaxy(
        config: Mapping[str, Any],
        root: str | None = None,
        lines: gbkfit.model.LineCatalogue | None = None
) -> GalaxyDescription:
    """
    Describe the configuration of a galaxy alone, without devices or
    observations: load it, with every rule of the galaxy checked (those
    of what observations see of it are theirs), and collect its
    problems, past its unknown names (see collect_problems). Its option
    driver, which places it in a setup, is not looked at.

    Parameters
    ----------
    config : Mapping
        The configuration of the galaxy, of the current format.
    root : str, optional
        The directory that its relative paths are relative to; the
        current directory by default.
    lines : LineCatalogue, optional
        The lines and bands that it may name (e.g. those that the setups
        of its project declare); by default those of GBKFIT.

    Returns
    -------
    GalaxyDescription
        The galaxy, if it could be loaded, and its problems.
    """
    return GalaxyDescription(
        *_load_alone(gbkfit.model.galaxy_parser, config, root, lines))


def describe_observation(
        config: Mapping[str, Any],
        root: str | None = None,
        lines: gbkfit.model.LineCatalogue | None = None
) -> ObservationDescription:
    """
    Describe the configuration of an observation alone, without devices,
    galaxies or data: load it, with its PSF, LSF and noise given in
    place, with every rule of the observation without data checked
    (those of what it sees of galaxies, and of the data it is made for,
    are of the setups that have them), and collect its problems, past
    its unknown names (see collect_problems). Its option driver, which
    places it in a setup, is not looked at.

    Parameters
    ----------
    config : Mapping
        The configuration of the observation, of the current format (of
        a project, see gbkfit.project.resolve: the pieces it names, in
        place).
    root : str, optional
        The directory that its relative paths are relative to; the
        current directory by default.
    lines : LineCatalogue, optional
        The lines and bands that it may name (e.g. those that the setups
        of its project declare); by default those of GBKFIT.

    Returns
    -------
    ObservationDescription
        The observation, if it could be loaded, and its problems.
    """
    return ObservationDescription(
        *_load_alone(
            gbkfit.observation.observation_parser, config, root, lines))


def load(
        config: str | ConfigFile | Mapping[str, Any],
        drivers: Mapping[str | None, Driver] | None = None
) -> Setup:
    """
    Set up a configuration: the plan of the observations of its galaxies
    on its drivers, the likelihoods of the observations, its parameters,
    its objective if an observation has data, its fitter, its workers
    and its options of mock data and of a bootstrap if it has them
    (see Setup). Its fitter, workers and bootstrap need data only to fit
    (see Setup.fit).

    Parameters
    ----------
    config : str, ConfigFile or Mapping
        The configuration: its file (see read_config), the configuration
        read from its file, or a dictionary, whose relative paths are
        relative to its optional section 'root' (itself relative to the
        current directory), or else to the current directory.
    drivers : Mapping of str or None to Driver, optional
        The drivers to evaluate on, by name, in place of those that the
        configuration declares (its section 'driver', of the name None,
        or 'drivers'; e.g. {None: DriverCuda()}), which its galaxies,
        observations and workers name.

    Returns
    -------
    Setup
        What it sets up.

    Raises
    ------
    OSError
        If a file cannot be read: of the configuration, or of its data.
    ConfigError
        If the configuration is invalid, at the path of the error in it
        (see config_path).
    InputError
        If a file of data cannot be read as it is (see InputError).
    ValueError
        If its options are invalid together (e.g. a fitter that cannot
        fit its parameters, see Fitter.check), at their path.

    Examples
    --------
    >>> import gbkfit
    >>> with gbkfit.load('config.yaml') as setup:
    ...     chi2 = setup.evaluate().objective.merits.chi2
    ...     result = setup.fit()
    """
    if isinstance(config, str):
        config = read_config(config)
    elif not isinstance(config, ConfigFile):
        config = _config_file(config)
    with paths_relative_to(config.root):
        if drivers is None:
            drivers = _load_drivers(config.config)
        sections = _load_sections(config.config, drivers)
        return Setup(
            sections.group, sections.params, sections.likelihoods,
            sections.fitter, sections.driver, sections.placement,
            sections.workers, sections.mock, sections.bootstrap)


def _load_sections(
        cfg: dict[str, Any],
        drivers: Mapping[str | None, Driver] | None,
        described: bool = False,
        sections: _Sections | None = None
) -> _Sections:
    """
    Load the sections of a configuration, each with its checks at its
    path (see config_path), in order: its galaxies and their
    observations, their likelihoods, its parameters (with the rules of
    their solved elements, see check_solves), its fitter (with the rules
    of the start of a fit, see Fitter.check), its options of mock data
    and of a bootstrap, where its galaxies and observations go among its
    drivers (see _load_placement), and its workers.

    Parameters
    ----------
    cfg : dict
        The configuration, as plain values (see read_config).
    drivers : Mapping of str or None to Driver, or None
        Its drivers, by name (see _load_drivers); if None, the
        configurations of those it declares, checked without loading
        them (see _declared_drivers), once the sections before them are
        loaded.
    described : bool, optional
        Whether it is described without devices (see describe): its
        workers are then on the host in place of its drivers, and a
        fitter without data is warned of.
    sections : _Sections, optional
        The sections to load into, which keep those loaded before an
        error (see describe); new ones by default.

    Returns
    -------
    _Sections
        The sections.
    """
    sections = _Sections() if sections is None else sections
    host = DriverHost()
    _log.info("setting up galaxies and observations...")
    group, datasets = _load_observation_group(cfg)
    sections.group = group
    likelihoods = sections.likelihoods = _load_likelihoods(
        cfg, group, datasets)
    _log.info("setting up params...")
    params = sections.params = _load_params(
        cfg, group.pdescs() | likelihoods.pdescs(), group.constants(),
        group.function_names())
    # The rules of the solved elements, as the objective of
    # observations compared checks them, but before any plan;
    # see check_solves
    if likelihoods.compared():
        with config_path('params'):
            raise_all(
                [ConfigError(problem) for problem in check_solves(
                    group, likelihoods, params.solves())],
                "problems of the solved elements")
    fitter = sections.fitter = _load_fitter(cfg)
    if fitter is not None:
        # The rules of the start of a fit, at the paths of the options
        # they are about: of the parameters or of the fitter
        fitter.check(params, likelihoods)
        if described and not likelihoods.compared():
            with config_path('fitter'):
                warn(
                    "a fit needs data, and no observation has any: the "
                    "configuration can only be evaluated")
    sections.mock = _load_mock(cfg)
    sections.bootstrap = _load_bootstrap(cfg, likelihoods, params)
    if drivers is None:
        drivers = _declared_drivers(cfg)
    sections.driver, sections.placement = _load_placement(
        cfg, group, drivers, host)
    sections.workers = _load_workers(
        cfg, drivers, host if described else None)
    return sections


def _load_alone(
        parser: Parser,
        config: Mapping[str, Any],
        root: str | None,
        lines: gbkfit.model.LineCatalogue | None
) -> tuple[tuple[ConfigProblem, ...], Any]:
    """
    Load the configuration of a galaxy or an observation alone
    (see describe_galaxy), leniently, of the given lines, without its
    option driver, and return its problems and what it loads, if it
    can be loaded.
    """
    loaded = None
    with (strict_mode(False), collect_problems() as problems,
          paths_relative_to(root or os.getcwd()),
          gbkfit.model.lines_from(lines or gbkfit.model.LineCatalogue())):
        loaded = parser.load(_without_driver([dict(config)])[0])
    return tuple(problems), loaded


def _root(config: dict[str, Any]) -> str | None:
    """
    Remove the section 'root' of a configuration, and return it, if it
    has one.

    Raises
    ------
    ConfigError
        If it is not a directory.
    """
    root = config.pop('root', None)
    if root is not None and not isinstance(root, str):
        raise ConfigError(f"must be a directory; it is {root!r}", ['root'])
    return root


def _config_file(config: Mapping[str, Any]) -> ConfigFile:
    """
    Return a configuration given as a dictionary as if read from its
    file (see read_config and load).
    """
    config = dict(config)
    root = os.path.abspath(_root(config) or os.curdir)
    _check_version(config, None)
    return ConfigFile(_prepare_config(config), root, None, None, None)


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """
    Return an object of JSON as a dict, refusing names given more than
    once, as YAML does (JSON leaves their meaning undefined: RFC 8259,
    section 4).
    """
    counts = collections.Counter(name for name, _ in pairs)
    if repeated := sorted(name for name, n in counts.items() if n > 1):
        raise ValueError(f"names given more than once: {repeated}")
    return dict(pairs)


def _check_version(
        config: dict[str, Any], project: gbkfit.project.Project | None
) -> None:
    """
    Remove the section 'version' of a configuration, and check that it
    is the current version of the format
    (see gbkfit.config.FORMAT_VERSION); a setup of a project is of the
    version of its project, which it need not give.

    Raises
    ------
    ConfigError
        If the configuration has no version, or is of another one.
    """
    version = config.pop('version', None)
    if version is not None and not isinstance(version, int):
        raise ConfigError(
            f"must be an integer, the version of the format; it is "
            f"{version!r}", ['version'])
    current = FORMAT_VERSION
    if project is not None:
        if version not in (None, project.version()):
            raise ConfigError(
                f"the configuration is of version {version!r}, but its "
                f"project is of version {project.version()}", ['version'])
        if project.version() != current:
            raise ConfigError(
                f"the project {project.path} is of version "
                f"{project.version()} of the format, not {current}, that "
                f"of this gbkfit (gbkfit-cli migrate rewrites it)")
        return
    if version is None:
        raise ConfigError(
            f"the configuration has no version: 'version: {current}' for "
            f"the format of this gbkfit (gbkfit-cli migrate rewrites "
            f"configurations of older ones)")
    if version != current:
        raise ConfigError(
            f"the configuration is of version {version!r} of the format, "
            f"not {current}, that of this gbkfit (gbkfit-cli migrate "
            f"rewrites older ones)", ['version'])


def _prepare_config(
        config: Mapping[str, Any],
        required: tuple[str, ...] = _REQUIRED,
        optional: tuple[str, ...] = _OPTIONAL
) -> dict[str, Any]:
    """
    Check the sections of a configuration, and return it as plain values
    (see _plain): unknown sections are reported (see report_unknown)
    and left out, null sections of dictionaries are empty and the other
    null sections left out, and the sections of items (e.g. 'galaxies')
    are lists.

    Raises
    ------
    ConfigError
        If a required section is missing, or a section is of the wrong
        type.
    """
    known = required + optional
    if unknown := [s for s in config if s not in known]:
        report_unknown(
            "unknown configuration sections", unknown, known)
    # Null sections of dictionaries are loaded as empty, for clearer
    # messages (e.g. 'fitter:' needs a type)
    config = {
        s: {} if value is None else value for s, value in config.items()
        if s in known and (value is not None or s in _DICTIONARIES)}
    if missing := [s for s in required if s not in config]:
        raise ConfigError(
            f"the configuration needs the sections {missing}")
    for s, value in config.items():
        if s in _DICTIONARIES and not iterutils.is_mapping(value):
            raise ConfigError(f"must be a dictionary; it is {value!r}", [s])
        if s in _LISTED:
            if not iterutils.is_sequence_or_mapping(value):
                raise ConfigError(
                    f"must be a dictionary or a list; it is {value!r}", [s])
            config[s] = iterutils.listify(value)
    return plain_values(config)


def _merge_pdescs(
        known: dict[str, ParamDesc],
        declared: dict[str, ParamDesc]
) -> dict[str, ParamDesc]:
    """
    Return the descriptions of the parameters of the galaxies, the
    observations and the likelihoods (known), and those that a
    configuration declares (its section 'pdescs'), which must have other
    names.

    Raises
    ------
    ConfigError
        If names are in both.
    """
    if conflicting := sorted(set(known) & set(declared)):
        raise ConfigError(
            f"these are parameters of the galaxies, observations or "
            f"likelihoods already: {conflicting}")
    return known | declared


def _declared_drivers(cfg: dict[str, Any]) -> dict[str | None, Any]:
    """
    Return the configurations of the drivers of a configuration, by name
    (see _load_drivers), with their names and types checked, without
    loading them, which needs their packages (e.g. CuPy).

    Raises
    ------
    ConfigError
        If it has both sections 'driver' and 'drivers', a name is
        invalid, or a driver is not a dictionary of a known type.
    """
    if 'driver' in cfg and 'drivers' in cfg:
        raise ConfigError(
            "the configuration must have either a section 'driver' (one "
            "driver) or a section 'drivers' (several, by name), not both")
    declared = {None: cfg['driver']} if 'driver' in cfg \
        else dict(cfg.get('drivers', {}))
    for name, info in declared.items():
        with config_path(*_driver_path(name)):
            if (name is not None
                    and (problem := name_problem(name)) is not None):
                raise ConfigError(problem)
            _check_driver(info)
    return declared


def _check_driver(info: Any) -> None:
    """
    Check that the configuration of a driver is a dictionary of a known
    type, without loading it, which needs its packages (e.g. CuPy).

    Raises
    ------
    ConfigError
        If it is not.
    """
    type_ = info.get('type') if isinstance(info, Mapping) else None
    if type_ not in driver_parser.types():
        raise ConfigError(
            f"a driver is a dictionary of one of the types "
            f"{driver_parser.types()}; it is {info!r}")


def _load_drivers(cfg: dict[str, Any]) -> dict[str | None, Driver]:
    """
    Return the drivers of a configuration, by name: the one of its
    section 'driver' (named None), those of its section 'drivers' (a
    dict of drivers by name), or none.

    Raises
    ------
    ConfigError
        If it has both sections, a name is invalid, or a driver has an
        error.
    """
    drivers = {}
    for name, info in _declared_drivers(cfg).items():
        with config_path(*_driver_path(name)):
            drivers[name] = driver_parser.load(info)
    return drivers


def _driver_path(name: str | None) -> tuple[str, ...]:
    """
    Return the path of the driver of a name in a configuration: its
    section 'driver' (the name None), or its item of the section
    'drivers'.
    """
    return ('driver',) if name is None else ('drivers', name)


def _load_observation_group(
        cfg: dict[str, Any]
) -> tuple[ObservationGroup, list[Dataset | None]]:
    """
    Return the galaxies, lenses and observations of a configuration, as
    an ObservationGroup, the observations made for their data
    (see Observation.load), with the order of the galaxies along the
    line of sight of its section 'depth_order', the cosmology of its
    section 'cosmology', and what each observation sees of the galaxies
    of its section 'seen' (see _load_seen); and the data of each
    observation (its section 'datasets', see _load_datasets). The
    galaxies and observations name lines of the catalogue of GBKFIT and
    of the section 'lines' of the configuration, and bands of its
    section 'bands' (see LineCatalogue and lines_from). Their option
    driver places them on a driver of the configuration
    (see _load_placement).
    """
    lines = gbkfit.model.LineCatalogue(cfg.get('lines'), cfg.get('bands'))
    infos = _without_driver(cfg['observations'])
    with gbkfit.model.lines_from(lines):
        with config_path('galaxies'):
            galaxies = gbkfit.model.galaxy_parser.load(
                _without_driver(cfg['galaxies']))
        datasets = _load_datasets(cfg, infos)
        with config_path('observations'):
            observations = gbkfit.observation.observation_parser.load(
                infos, dataset=datasets)
    lenses = []
    if 'lenses' in cfg:
        with config_path('lenses'):
            lenses = gbkfit.lensing.lens_parser.load(cfg['lenses'])
    with config_path('depth_order'):
        depth_order = _load_depth_order(cfg.get('depth_order'))
    cosmology = None
    if 'cosmology' in cfg:
        with config_path('cosmology'):
            cosmology = cosmology_parser.load(cfg['cosmology'])
    seen = _load_seen(cfg)
    group = gbkfit.observation.ObservationGroup(
        galaxies, observations, lenses, depth_order, cosmology, seen)
    return group, datasets


def _load_seen(
        cfg: dict[str, Any]
) -> list[str | list[str] | None] | None:
    """
    Return what each observation of a configuration sees of its
    galaxies: its section 'seen' (see ObservationGroup), if any.

    Raises
    ------
    ConfigError
        If the section is not a list, or an item is not null, a name or
        a list of names.
    """
    if (info := cfg.get('seen')) is None:
        return None
    with config_path('seen'):
        if not iterutils.is_sequence(info):
            raise ConfigError(
                "the section is a list of one item for each observation, "
                "in their order")
        for i, item in enumerate(info):
            names = [item] if isinstance(item, str) else item
            if item is not None and not (
                    iterutils.is_sequence(names)
                    and all(isinstance(name, str) for name in names)):
                with config_path(i):
                    raise ConfigError(
                        "an item is null (everything), or a name or a list "
                        "of names of galaxies and components")
    return list(info)


def _load_datasets(
        cfg: dict[str, Any], observations: Sequence[Any]
) -> list[Dataset | None]:
    """
    Return the datasets of the section 'datasets' of a configuration:
    the data of each of its observations (see _load_observation_group),
    in their order, each of the kind of its observation
    (see Observation.check_dataset_class), or None for one without data;
    all None without the section.

    Raises
    ------
    ConfigError
        If the section has not one item for each observation, or a
        dataset has an error.
    InputError
        If a dataset is not of the kind of its observation.
    """
    if 'datasets' not in cfg:
        return [None] * len(observations)
    infos = cfg['datasets']
    datasets = []
    with config_path('datasets'):
        if len(infos) != len(observations):
            raise ConfigError(
                f"the section has {len(infos)} datasets for "
                f"{len(observations)} observations: give one for each "
                f"observation, in their order (null for one without data)")
        classes = (
            gbkfit.observation.observation_parser.registered_classes())
        for i, (observation, info) in enumerate(zip(observations, infos)):
            if info is None:
                datasets.append(None)
                continue
            with config_path(i):
                dataset = dataset_parser.load(info)
                # Of an observation of a known type; the others have
                # the errors of their types
                type_ = observation.get('type') \
                    if isinstance(observation, dict) else None
                if (isinstance(type_, str)
                        and (cls := classes.get(type_)) is not None):
                    cls.check_dataset_class(dataset)
            datasets.append(dataset)
    return datasets


def _load_likelihoods(
        cfg: dict[str, Any],
        group: ObservationGroup,
        datasets: Sequence[Dataset | None]
) -> Likelihoods:
    """
    Return the likelihoods of the observations of a group of a
    configuration, with their data (see Likelihoods): of its section
    'likelihoods' (one likelihood, a dictionary with its type, or
    likelihoods by observation name), or by default Gaussian, checked
    against the observations and their data; of every observation in a
    configuration of mock data (its section mock), whose fits compare
    them with its mock data.

    Raises
    ------
    ConfigError
        If the section is not of either form.
    """
    given = None
    with config_path('likelihoods'):
        if 'likelihoods' in cfg:
            given = from_config(cfg['likelihoods'], _LIKELIHOODS)
            if problem := type_problem(given, _LIKELIHOODS):
                raise ConfigError(problem)
            # None by name (e.g. 'likelihoods:' alone) is the default
            if isinstance(given, Mapping) and not given:
                given = None
        return Likelihoods(group, datasets, given, mocked='mock' in cfg)


def _without_driver(infos: Sequence[Any]) -> list[Any]:
    """
    Return the configurations of galaxies or observations without their
    option driver (see _load_placement).
    """
    return [
        {key: value for key, value in info.items() if key != 'driver'}
        if isinstance(info, dict) else info for info in infos]


def _load_placement[T](
        cfg: dict[str, Any],
        group: ObservationGroup,
        drivers: Mapping[str | None, T],
        host: T
) -> tuple[T, dict[str, T]]:
    """
    Return where the galaxies and observations of a configuration
    (see _load_observation_group) go among its drivers (or anything that
    stands for them, e.g. their configurations, to check the names only;
    see describe), as Setup takes it: the driver of those that name
    none, and the drivers of those that name one, by label
    (see place_drivers, which places the others).

    The option driver of a galaxy or an observation is not a driver but
    the name of one of the drivers of the configuration, which declares
    them at its top level. An observation, and a galaxy with mass, can
    leave it out when there is one driver, and have the host when there
    are none. A galaxy without mass can leave it out whatever the
    drivers: it then has the driver of the observations that see it, if
    they share one, and else that of those that name none
    (see place_drivers).

    Raises
    ------
    ConfigError
        If an option driver is not the name of one of the drivers, or is
        left out while there are several.
    """
    placement = {}

    def place(section: str, index: int, owner: str, label: str) -> None:
        info = cfg[section][index]
        with config_path(section, index, 'driver'):
            # Also when left out: it may be required
            driver = driver_by_name(info.get('driver'), drivers, owner)
        if 'driver' in info:
            placement[label] = host if driver is None else driver

    for i in range(group.nobservations()):
        place('observations', i, 'observation', group.observation_label(i))
    for g, info in enumerate(cfg['galaxies']):
        if 'driver' in info or not group.follows_observations(g):
            place('galaxies', g, 'galaxy', group.galaxy_label(g))
    # Of those that name none: the only driver, or else the host
    driver = next(iter(drivers.values())) if len(drivers) == 1 else host
    return driver, placement


def _load_params(
        cfg: dict[str, Any],
        pdescs: dict[str, ParamDesc],
        constants: dict[str, Any],
        function_names: Sequence[str]
) -> ParamSpace:
    """
    Return the parameters of a configuration (its section 'params'),
    with the descriptions of the parameters of the galaxies and those of
    its optional section 'pdescs', and the names of the functions of the
    galaxies that its derived values can use.
    """
    if 'pdescs' in cfg:
        with config_path('pdescs'):
            pdescs = _merge_pdescs(pdescs, load_pdescs(cfg['pdescs']))
    with config_path('params'):
        return param_space_parser.load(
            cfg['params'], pdescs=pdescs, constants=constants,
            function_names=function_names)


def _load_fitter(cfg: dict[str, Any]) -> Fitter | None:
    """
    Return the fitter of a configuration (its section 'fitter'), if it
    has one.
    """
    if 'fitter' not in cfg:
        return None
    _log.info("setting up fitter...")
    with config_path('fitter'):
        return fitter_parser.load(cfg['fitter'])


def _load_mock(cfg: dict[str, Any]) -> MockOptions | None:
    """
    Return the options of mock data of a configuration (its section
    'mock'), if it has them (the noise of each observation is its own,
    see noise_of).
    """
    if 'mock' not in cfg:
        return None
    with config_path('mock'):
        return MockOptions.load(cfg['mock'])


def _load_bootstrap(
        cfg: dict[str, Any], likelihoods: Likelihoods, params: ParamSpace
) -> BootstrapOptions | None:
    """
    Return the options of a bootstrap of a configuration (its section
    'bootstrap'), if it has them, checked for a fit of the data of the
    likelihoods, if they have some, and the parameters.
    """
    if 'bootstrap' not in cfg:
        return None
    with config_path('bootstrap'):
        options = BootstrapOptions.load(cfg['bootstrap'])
        if likelihoods.observations():
            options.check(likelihoods, params)
    return options


def _load_workers(
        cfg: dict[str, Any],
        drivers: Mapping[str | None, Any],
        stand_in: Driver | None = None
) -> Workers | None:
    """
    Return the workers of the section 'workers' of a configuration, if
    it has one (see Workers): their placements are names of the given
    drivers (those of the configuration, or anything that stands for
    them, see _load_placement), or drivers; all of them on the stand-in
    driver, if given (e.g. to check the section without devices).

    Raises
    ------
    ConfigError
        If the section has an error, or a name is not one of the
        drivers.
    """
    if 'workers' not in cfg:
        return None

    def load_driver(item: Any) -> Any:
        if isinstance(item, str):
            # The name is checked also when the stand-in replaces it
            driver = driver_by_name(item, drivers, 'workers')
            return driver if stand_in is None else stand_in
        if stand_in is None:
            return driver_parser.load(item)
        _check_driver(item)
        return stand_in

    with config_path('workers'):
        info = dict(cfg['workers'])
        if iterutils.is_sequence(items := info.get('drivers')):
            loaded = []
            for i, item in enumerate(items):
                with config_path('drivers', i):
                    loaded.append(load_driver(item))
            info['drivers'] = loaded
        return workers_parser.load(info)


def _load_depth_order(info: Any) -> list[str | DepthGroup] | None:
    """
    Return the depth order of a configuration (see ObservationGroup):
    names of galaxies, and groups of them as {name: [galaxies]}.

    Raises
    ------
    ConfigError
        If it is not a list, or an item is neither a name nor a group of
        one name.
    """
    if info is None:
        return None
    if not iterutils.is_sequence(info):
        raise ConfigError(f"must be a list; it is {info!r}")
    order = []
    for i, item in enumerate(info):
        if not iterutils.is_mapping(item):
            order.append(item)
            continue
        with config_path(i):
            if len(item) != 1:
                raise ConfigError(
                    f"a group is {{name: [galaxies]}}, of one name; it is "
                    f"{item}")
            (name, galaxies), = item.items()
            if not iterutils.is_sequence(galaxies):
                raise ConfigError(
                    f"the galaxies of the group {name!r} must be a list")
            order.append(DepthGroup(name, tuple(galaxies)))
    return order
