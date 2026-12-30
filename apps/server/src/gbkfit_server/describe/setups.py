"""
The descriptions of setups: the parameters, each with the file that sets
its properties, the sampling of the observations, the errors of the
data, and the problems. No device is needed for this.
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


# How a fit solves a flux scale. The prior is the one that the library
# recommends for flux scales (see ObservationSky).
FLUX_SCALE_SOLVE = SolveGauss(mean=1, std=0.5, min=0)


class SetupParameter(Parameter):
    """A parameter of a setup."""
    item: str
    """
    The name of the galaxy, the lens or the observation that has the
    parameter; empty for a single galaxy without a name.
    """
    properties: Options
    """
    The properties of the parameter in the setup, by key. A key is the
    name of the parameter, or names some of its elements.
    """
    layer: str | None
    """
    The file in the project that sets the properties; null if no file
    does.
    """
    solve: Options | None
    """
    The property `solve` with which a fit solves the parameter from the
    data; null if the parameter cannot be solved.
    """
    step_scale: float | None
    """
    The value that a least-squares fitter multiplies its relative step
    by, for the finite differences of the parameter. null if the
    parameter is not free, or if its free elements have different
    values.
    """


class DataErrors(Model):
    """
    The errors of a data item of an observation, as a fit uses them.
    """
    item: str
    unit: Unit
    has_errors: bool
    is_unit_noise: bool
    """
    Whether the fit takes a noise of 1 for the values, in their unit.
    """


class SetupDescription(Problems):
    """The parameters, the sampling and the problems of a setup."""
    parameters: tuple[SetupParameter, ...]
    """In the order of the library."""
    observations: tuple[Sampling, ...]
    """
    The sampling of each observation in a fit. An observation that has
    data has their sampling.
    """
    fit_problem: str | None
    """
    Why the setup cannot be fitted, e.g. because it has no data. null if
    it can be fitted, or if `problems` has an error.
    """
    errors: tuple[tuple[DataErrors, ...] | None, ...]
    """
    The errors of the data of each observation. null for an observation
    without data, or if the fit makes mock data.
    """
    derived: dict[str, str]
    """The expressions of the derived values, by name."""
    joint_priors: tuple[Options, ...]
    """The priors on several parameters together."""


def describe_setup(
        workspace: Workspace, draft: SetupDraft) -> SetupDescription:
    """
    Describe a setup, with a warning for each galaxy that starts outside
    an observation.

    Raises
    ------
    NotFound
        If the project does not exist, or if the draft has no content
        and the setup is not saved.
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
    Return the problems of a setup. If there is no error, they include a
    warning for each galaxy that starts outside an observation.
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
    Return the parameters of a setup.

    Parameters
    ----------
    description : gbkfit.setup.Description
        The description of the setup by the library.
    group : ObservationGroup
        The observations, galaxies and lenses of the setup.
    params : object
        The option 'params' of the setup, with its layers merged.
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
        # A key is the name of the parameter, or the name with elements,
        # e.g. 'name[0]'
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
    Return the expressions of the derived values in the option 'params'
    of a setup. Values that are not valid are left out: the library
    reports them as problems.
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
    Return the priors on several parameters in the option 'params' of a
    setup. Priors that are not valid are left out: the library reports
    them as problems.
    """
    priors = params.get('priors') if isinstance(params, Mapping) else None
    if not isinstance(priors, list):
        return ()
    return tuple(dict(prior) for prior in priors if isinstance(prior, Mapping))


def _off_at_start(
        group: ObservationGroup, space: ParamSpace
) -> list[Problem]:
    """
    Return a warning for each galaxy that starts outside an observation
    (see off_observations), at the parameter that is the cause. There
    are no warnings if a parameter has no start value.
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
    Return the names of the flux scales that a fit can solve from the
    data (see gbkfit.objective.solvable). While the setup has no data,
    these are all flux scales.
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
    Return the step scale of each free parameter (see SetupParameter):
    the value, or the typical scale of the parameter if that is larger
    (see finite_difference_steps). Parameters whose free elements have
    different step scales are left out.
    """
    scales: dict[str, set[float]] = {}
    for name, element in space.free_elements().items():
        try:
            param = FitParamBounded.of(element, {})
        except ValueError:
            # The element has a problem, e.g. no value. The fitter
            # reports it.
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
    Return the errors of the data of each observation (see
    SetupDescription).

    The values of the data are not read. A cube can have hundreds of MB,
    and a setup is described after each edit.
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
