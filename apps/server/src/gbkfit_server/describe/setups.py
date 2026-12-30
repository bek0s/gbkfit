"""
What the library says of a setup, the recipe of a fit, without devices:
its parameters, each with the file that gives it its properties, what
its observations sample, the errors of its data, and its problems.
"""

from collections.abc import Mapping
from typing import Any, cast

import numpy as np

import gbkfit.objective
import gbkfit.setup
from gbkfit.config import config_text
from gbkfit.fitting.fitparams import FitParamBounded
from gbkfit.fitting.uncertainty import finite_difference_steps
from gbkfit.objective import Likelihoods
from gbkfit.observation import FluxScale, ObservationGroup
from gbkfit.params import (
    ParamEvaluationError,
    ParamSpace,
    SolveGauss,
    solve_parser,
)
from gbkfit.units import format_unit
from gbkfit_server.errors import input_errors
from gbkfit_server.model import Model, Options, Problem, Problems, Unit
from gbkfit_server.scene.placement import off_observations
from gbkfit_server.scene.sampling import Sampling, sampling_of
from gbkfit_server.workspace.drafts import SetupDraft
from gbkfit_server.workspace.piece_files import piece_file, setup_file
from gbkfit_server.workspace.workspace import Workspace

from .nodes import element_radii_in_setup
from .owners import parameter_owners
from .parameters import Parameter, parameter_of
from .problems import problem_of


__all__ = [
    'FLUX_SCALE_SOLVE',
    'DataErrors',
    'SetupDescription',
    'SetupParameter',
    'describe_setup',
    'setup_problems'
]


# The solve that takes a flux scale from the data: the prior that the
# library describes for them (see ObservationSky)
FLUX_SCALE_SOLVE = SolveGauss(mean=1, std=0.5, min=0)


class SetupParameter(Parameter):
    """A parameter of a setup."""
    item: str
    """
    The galaxy, the lens or the observation it is of, by its name; ''
    for one galaxy without a name.
    """
    properties: Options
    """
    Those that the layers of the setup give it, by key: its name, or
    that of some of its elements.
    """
    layer: str | None
    """The file that gives them, in the project; null: none does."""
    solve: Options | None
    """
    The property 'solve' that takes it from the data; null: it cannot be
    solved.
    """
    step_scale: float | None
    """
    What the relative step of the finite differences of least squares is
    a fraction of, of a free one; null: not one for all its elements.
    """


class DataErrors(Model):
    """
    The errors of a data item of an observation, as a fit counts them.
    """
    item: str
    unit: Unit
    has_errors: bool
    is_unit_noise: bool
    """Whether its values count with a noise of 1 in its unit."""


class SetupDescription(Problems):
    """What the library says of a setup."""
    parameters: tuple[SetupParameter, ...]
    """In the order of the library."""
    observations: tuple[Sampling, ...]
    """
    What each samples as a fit makes it: as its data do, if it has some.
    """
    fit_problem: str | None
    """
    Why it cannot be fitted (e.g. it has no data); null: it can, or it
    has an error.
    """
    errors: tuple[tuple[DataErrors, ...] | None, ...]
    """
    Those of the data of each observation; null: it has no data, or the
    fit makes its own.
    """
    derived: dict[str, str]
    """The expressions of its derived values, by name."""
    joint_priors: tuple[Options, ...]
    """Its priors on several parameters."""


def describe_setup(
        workspace: Workspace, draft: SetupDraft) -> SetupDescription:
    """
    Describe a setup, with a warning for each galaxy that starts off an
    observation.

    Raises
    ------
    NotFound
        If there is no such project, or no such setup saved.
    """
    project = workspace.open_project(draft.project)
    if draft.content is None:
        file, texts = setup_file(project, draft.setup), None
    else:
        with input_errors():
            file = str(piece_file(project, 'setups', draft.setup))
        texts = {file: config_text(draft.content)}
    description = gbkfit.setup.describe(file, texts)
    group = description.group
    params = (description.config or {}).get('params')
    return SetupDescription(
        problems=setup_problems(description),
        parameters=() if group is None else _parameters(
            description, group, params),
        observations=() if group is None else tuple(
            map(sampling_of, group.observations())),
        fit_problem=description.fit_refusal(),
        errors=() if description.likelihoods is None
        else _errors(description.likelihoods),
        derived=_derived(params), joint_priors=_joint_priors(params))


def setup_problems(
        description: gbkfit.setup.Description) -> tuple[Problem, ...]:
    """
    Return the problems of a setup; of one without errors, with its
    galaxies that start off an observation.
    """
    problems = tuple(map(problem_of, description.problems))
    group, space = description.group, description.params
    if group is None or space is None \
            or any(problem.severity == 'error' for problem in problems):
        return problems
    return (*problems, *_off_at_start(group, space))


def _parameters(
        description: gbkfit.setup.Description, group: ObservationGroup,
        params: Any
) -> tuple[SetupParameter, ...]:
    """
    Return the parameters of a setup, of the items of its group and its
    option 'params', resolved.
    """
    space = description.params
    pdescs = group.pdescs() if space is None else space.pdescs()
    properties = params.get('properties', {}) \
        if isinstance(params, Mapping) else {}
    sources = (
        description.sources and description.sources.parameters) or {}
    owners = parameter_owners(group, pdescs)
    solvable = _solvable_scales(group, description.likelihoods)
    scales = {} if space is None else _step_scales(space)
    parameters = []
    for name, desc in pdescs.items():
        # The keys of its properties: its name, or with elements
        keys = [
            key for key in properties
            if key.split('[', 1)[0].strip() == name]
        owner = owners[name]
        parameters.append(SetupParameter(
            **dict(parameter_of(
                name, owner.key, desc, owner.option,
                element_radii_in_setup(group, owner.option, desc))),
            item=owner.item,
            properties={key: properties[key] for key in keys},
            layer=next(
                (sources[key] for key in keys if key in sources), None),
            solve=dict(cast(Options, solve_parser.dump(FLUX_SCALE_SOLVE)))
            if name in solvable else None,
            step_scale=scales.get(name)))
    return tuple(parameters)


def _derived(params: Any) -> dict[str, str]:
    """
    Return the expressions of the derived values of the option 'params'
    of a setup, as given; none of what is not one, a problem of it.
    """
    derived = params.get('derived') if isinstance(params, Mapping) else None
    if not isinstance(derived, Mapping):
        return {}
    return {
        name: str(value['expr'] if isinstance(value, Mapping) else value)
        for name, value in derived.items()
        if not isinstance(value, Mapping) or 'expr' in value}


def _joint_priors(params: Any) -> tuple[Options, ...]:
    """
    Return the priors on several parameters of the option 'params' of a
    setup, as given; none of what is not one, a problem of it.
    """
    priors = params.get('priors') if isinstance(params, Mapping) else None
    if not isinstance(priors, list):
        return ()
    return tuple(dict(prior) for prior in priors if isinstance(prior, Mapping))


def _off_at_start(
        group: ObservationGroup, space: ParamSpace
) -> list[Problem]:
    """
    Return a warning for each galaxy of a setup that starts off an
    observation (see off_observations), at the parameter that takes it
    there; none, if the parameters have no value to start at.
    """
    try:
        values = space.reference()
    except (ValueError, ParamEvaluationError):
        return []
    return [
        Problem(
            severity='warning', path=('params', 'properties', name),
            message=message)
        for name, message in off_observations(group, values)]


def _solvable_scales(
        group: ObservationGroup, likelihoods: Likelihoods | None
) -> set[str]:
    """
    Return the flux scales of the observations of a setup that its fit
    can take from the data, by the names of their parameters
    (see gbkfit.objective.solvable); all of them while it has no data.
    """
    scales = {
        scale[0] for observation in group.observations()
        if (scale := observation.flux_scale()) is not None}
    if likelihoods is None or not likelihoods.compared():
        return scales
    forms = gbkfit.objective.solvable(group, likelihoods)
    return {name for name in scales if isinstance(forms[name], FluxScale)}


def _step_scales(space: ParamSpace) -> dict[str, float]:
    """
    Return what the relative step of the finite differences of least
    squares is a fraction of (the value, or its typical scale if that is
    larger; see finite_difference_steps), of each parameter with free
    elements that have it alike.
    """
    scales: dict[str, set[float]] = {}
    for name, element in space.free_elements().items():
        try:
            param = FitParamBounded.of(element, {})
        except ValueError:
            # (e.g. without a value: its fitter says so)
            continue
        [scale] = finite_difference_steps(
            np.array([param.value()]), np.array([param.scale()]), 1)
        scales.setdefault(name.split('[', 1)[0], set()).add(float(scale))
    return {
        name: next(iter(each)) for name, each in scales.items()
        if len(each) == 1}


def _errors(
        likelihoods: Likelihoods
) -> tuple[tuple[DataErrors, ...] | None, ...]:
    """
    Return the errors of the data of each observation of a setup (see
    SetupDescription). Not their values: a description reads none of the
    data (e.g. a cube of hundreds of MB, at each edit).
    """
    if likelihoods.mocked():
        return (None,) * len(likelihoods.datasets())
    errors: list[tuple[DataErrors, ...] | None] = []
    for i, data in enumerate(likelihoods.datasets()):
        if data is None:
            errors.append(None)
            continue
        unit_noise = likelihoods.of(i).unit_noise_items(data)
        errors.append(tuple(
            DataErrors(
                item=key,
                unit=None if (unit := item.unit()) is None
                else format_unit(unit),
                has_errors=item.has_error(), is_unit_noise=key in unit_noise)
            for key, item in data.items()))
    return tuple(errors)
