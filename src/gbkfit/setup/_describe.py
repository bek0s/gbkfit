"""
The descriptions of configurations without devices (see describe), and
of a galaxy, an observation or a lens alone (describe_galaxy,
describe_observation, describe_lens): what they load, as far as they
can, and their problems.
"""

import dataclasses
import os
from collections.abc import Mapping
from typing import Any

from gbkfit.config import (
    ConfigProblem, Parser, collect_problems, paths_relative_to, strict_mode)
from gbkfit.fitting import Fitter
import gbkfit.lensing
import gbkfit.model
import gbkfit.observation
from gbkfit.objective import Likelihoods
from gbkfit.observation import ObservationGroup
from gbkfit.params import ParamSpace
import gbkfit.project
from ._config import (
    _config_file, _load_sections, _Sections, _without_driver, read_config)
from ._setup import fit_refusal


__all__ = [
    'Description',
    'GalaxyDescription',
    'LensDescription',
    'ObservationDescription',
    'describe',
    'describe_galaxy',
    'describe_lens',
    'describe_observation'
]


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

    def fit_refusal(self) -> str | None:
        """
        Return why the configuration cannot be fitted: it has no fitter,
        no observation has data (or mock data), or no parameter is free;
        None if it can be, or if it has an error (see problems).
        """
        if any(problem.severity == 'error' for problem in self.problems):
            return None
        return fit_refusal(
            self.fitter, bool(self.likelihoods.compared()), self.params)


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


@dataclasses.dataclass(frozen=True)
class LensDescription:
    """
    The configuration of a lens alone, described without devices or
    galaxies (see describe_lens).

    Attributes
    ----------
    problems : tuple of ConfigProblem
        Its warnings and its unknown names, then its error, if any, each
        with its path in the configuration of the lens.
    lens : Lens or None
        The lens, if it has no error: its parameters (see Lens.pdescs).
    """
    problems: tuple[ConfigProblem, ...]
    lens: gbkfit.lensing.Lens | None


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


def describe_lens(
        config: Mapping[str, Any], root: str | None = None
) -> LensDescription:
    """
    Describe the configuration of a lens alone, without devices or
    galaxies: load it, with every rule of the lens checked, and collect
    its problems, past its unknown names (see collect_problems).

    Parameters
    ----------
    config : Mapping
        The configuration of the lens, of the current format.
    root : str, optional
        The directory that its relative paths are relative to; the
        current directory by default.

    Returns
    -------
    LensDescription
        The lens, if it could be loaded, and its problems.
    """
    return LensDescription(
        *_load_alone(gbkfit.lensing.lens_parser, config, root, None))


def _load_alone(
        parser: Parser,
        config: Mapping[str, Any],
        root: str | None,
        lines: gbkfit.model.LineCatalogue | None
) -> tuple[tuple[ConfigProblem, ...], Any]:
    """
    Load the configuration of a galaxy, an observation or a lens alone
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
