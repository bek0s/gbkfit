"""
Which parameters an objective can solve at each evaluation, rather than
fit, and the rules of the solves of an objective (see solvable and
check_solves): from the galaxies, the observations and their
likelihoods, without devices, for an objective (see Objective, which
solves them by the record of solved_elements) and for whoever asks
before one exists.
"""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np

from gbkfit.model import Additive, Orbits
from gbkfit.observation import FluxScale, Linearity, ObservationGroup
from gbkfit.params import (
    ElementId, ParamDesc, Solve, check_together, element_name,
    element_names)
from .likelihoods import Likelihoods, _observation_named


__all__ = [
    'SolveProblem',
    'check_solves',
    'solvable'
]


# Why a parameter cannot be solved that no observation compared takes:
# that of one that the models of observations without data take, and of
# any other
_NO_DATA = "no observation with data takes it"
_NOT_LINEAR = "the model is not linear in it"


class SolveProblem(NamedTuple):
    """
    A problem of the solves of elements of parameters
    (see check_solves): the name of the parameter to change (None for
    elements of no parameter), and its message.
    """
    param: str | None
    message: str


class AdditiveElements(NamedTuple):
    """
    Solved elements of the form Additive that an objective solves
    together (see AdditiveBlock): each the name of its parameter and its
    index (None for a scalar), in runs of one solve; the runs, each the
    solve and the number of its elements; and the observations with data
    whose models take them, by index.
    """
    elements: tuple[ElementId, ...]
    runs: tuple[tuple[Solve, int], ...]
    observations: tuple[int, ...]


class OrbitElements(NamedTuple):
    """
    The solved weights of the orbits of the stars of a spheroid
    (see OrbitBlock): the index of its galaxy in the group and its own
    index, the observations with data that measure them, by index, the
    names of the elements, and their solve.
    """
    galaxy: int
    component: int
    observations: tuple[int, ...]
    elements: tuple[str, ...]
    solve: Solve


class ScaleElements(NamedTuple):
    """
    Solved elements of the flux scale of an observation of one solve
    (see ScaleBlock): the observation, by index, the parameter of the
    scale, the indices of the elements (None for a scalar), how the
    scale scales the model, and their solve.
    """
    observation: int
    param: str
    indices: np.ndarray | None
    scale: FluxScale
    solve: Solve


class SolvedElements(NamedTuple):
    """
    The solved elements of an objective, by the form in which the models
    are linear in them (see solved_elements): of the form Additive, the
    weights of orbits, and flux scales.
    """
    additive: tuple[AdditiveElements, ...]
    orbits: tuple[OrbitElements, ...]
    scales: tuple[ScaleElements, ...]


def solvable(
        group: ObservationGroup, likelihoods: Likelihoods
) -> dict[str, Linearity]:
    """
    Return how the models are linear in each parameter of a group of
    observations and of their likelihoods, by name: the form in which an
    objective can solve its elements (see Linearity), or why it cannot.

    The models are those of the observations compared
    (see Likelihoods.compared): those with data, or every observation of
    a setup of mock data. Each that takes a parameter
    says how its model is linear in it, or why not
    (see ObservationGroup.linear_params), and its likelihood whether its
    residuals allow the form (see Likelihood.linear_form and
    Likelihood.pointwise_form). A parameter is solvable in the form they
    all give; else the first reason, or that no observation compared
    takes it (e.g. a flux scale of an observation without data), or that
    the model is not linear in it.

    Parameters
    ----------
    group : ObservationGroup
        The observations.
    likelihoods : Likelihoods
        Their likelihoods, with their data.

    Returns
    -------
    dict of str to Linearity
        The form of each parameter, or why it cannot be solved (a str),
        by name.
    """
    return _answers(group, likelihoods, _taking(group, likelihoods))


def check_solves(
        group: ObservationGroup,
        likelihoods: Likelihoods,
        solves: Mapping[str, Solve]
) -> list[SolveProblem]:
    """
    Return the problems of the solves of elements of parameters of a
    group of observations and of their likelihoods: those an objective
    of them cannot make (see Objective), all of them.

    Each solved element must be of a parameter that the models are
    linear in (see solvable); the weights of orbits are solved, all of
    them by one solve, wherever observations compared measure them; a
    solved flux scale goes alone (the model is not linear in it together
    with another solved value of the same observation); and the elements
    solved together must be solvable together (see check_together). The
    solves before the models are then independent of each other, in any
    order: no model reads an element of the form Additive but as a sum
    of parts (else its owner says why not, e.g. kinematics or a mass
    that take the light), and only the observations of the orbits read
    their weights.

    Parameters
    ----------
    group : ObservationGroup
        The observations.
    likelihoods : Likelihoods
        Their likelihoods, with their data.
    solves : Mapping of str to Solve
        The solve of each solved element, by element name
        (see ParamSpace.solves).

    Returns
    -------
    list of SolveProblem
        The problems; none if an objective can solve them.
    """
    return _solved(group, likelihoods, solves)[1]


def solved_elements(
        group: ObservationGroup,
        likelihoods: Likelihoods,
        solves: Mapping[str, Solve]
) -> SolvedElements:
    """
    Return the solved elements of an objective of a group of
    observations and of their likelihoods, by form (see SolvedElements),
    which the objective solves in blocks (see make_blocks).

    Parameters
    ----------
    group, likelihoods, solves
        See check_solves.

    Returns
    -------
    SolvedElements
        The solved elements.

    Raises
    ------
    ValueError
        If the solves have problems (all of them, see check_solves).
    """
    solved, problems = _solved(group, likelihoods, solves)
    if problems:
        raise ValueError('; '.join(message for _, message in problems))
    return solved


def _solved(
        group: ObservationGroup,
        likelihoods: Likelihoods,
        solves: Mapping[str, Solve]
) -> tuple[SolvedElements, list[SolveProblem]]:
    """
    Return the solved elements by form (see solved_elements) and the
    problems of the solves (see check_solves); the elements are those an
    objective solves only without problems.
    """
    pdescs = group.pdescs() | likelihoods.pdescs()
    indices = _solved_indices(pdescs, solves)
    taking = _taking(group, likelihoods)
    answers = _answers(group, likelihoods, taking)
    additive = _additive(answers, taking, indices, solves)
    orbits, orbit_problems = _orbits(group, pdescs, answers, taking, solves)
    scales, scale_problems = _scales(group, answers, taking, indices, solves)
    problems = [
        *_element_problems(answers, indices, solves),
        *_additive_problems(additive), *orbit_problems, *scale_problems]
    solved = SolvedElements(tuple(additive), tuple(orbits), tuple(scales))
    return solved, problems


def _solved_indices(
        pdescs: Mapping[str, ParamDesc], solves: Mapping[str, Solve]
) -> dict[str, list[int | None]]:
    """
    Return the indices of the solved elements of each parameter with
    some, None for a scalar, in the order of the parameters and their
    elements.
    """
    indices: dict[str, list[int | None]] = {}
    for param, pdesc in pdescs.items():
        every = [None] if pdesc.is_scalar() else range(pdesc.size())
        solved = [k for k in every if element_name(param, k) in solves]
        if solved:
            indices[param] = solved
    return indices


def _element_problems(
        answers: Mapping[str, Linearity],
        indices: Mapping[str, list[int | None]],
        solves: Mapping[str, Solve]
) -> list[SolveProblem]:
    """
    Return the problems of the solved elements on their own: those of no
    parameter, and of parameters that cannot be solved (see _answers).
    """
    problems = []
    if unknown := sorted(set(solves) - {
            element_name(param, index)
            for param, values in indices.items() for index in values}):
        problems.append(SolveProblem(
            None, f"these elements are not parameters: {unknown}"))
    for param in indices:
        if isinstance(reason := answers[param], str):
            problems.append(SolveProblem(
                param, f"{param} cannot be solved: {reason}; fit it instead"))
    return problems


def _taking(
        group: ObservationGroup, likelihoods: Likelihoods
) -> dict[str, dict[int, Linearity]]:
    """
    Return the observations compared (see Likelihoods.compared) that
    take each parameter of the group, by name, each with how its model
    is linear in it, or why not (see ObservationGroup.linear_params):
    also why not when its likelihood does not allow the form
    (see Likelihood.linear_form and Likelihood.pointwise_form), by
    index.
    """
    observations = group.observations()
    datasets = likelihoods.datasets()
    taking: dict[str, dict[int, Linearity]] = {}
    for i in likelihoods.compared():
        likelihood = likelihoods.of(i)
        for param, form in group.linear_params(i).items():
            if isinstance(form, Additive):
                reason = likelihood.linear_form(
                    observations[i].keys(), datasets[i])
            elif isinstance(form, Orbits):
                reason = likelihood.pointwise_form(
                    observations[i].keys(), datasets[i])
            elif isinstance(form, FluxScale):
                reason = likelihood.pointwise_form(form.items, datasets[i])
            else:
                reason = None
            if reason is not None:
                which = _observation_named(observations[i].name(), i)
                form = f"{reason} ({which})"
            taking.setdefault(param, {})[i] = form
    return taking


def _answers(
        group: ObservationGroup,
        likelihoods: Likelihoods,
        taking: Mapping[str, Mapping[int, Linearity]]
) -> dict[str, Linearity]:
    """
    Return the form of each parameter, or why it cannot be solved
    (see solvable), of the observations compared that take each
    (see _taking).
    """
    declared = {
        param
        for i in range(group.nobservations())
        for param, form in group.linear_params(i).items()
        if not isinstance(form, str)}
    answers: dict[str, Linearity] = {}
    for param in group.pdescs() | likelihoods.pdescs():
        forms = list(taking.get(param, {}).values())
        reasons = [form for form in forms if isinstance(form, str)]
        if reasons:
            answers[param] = reasons[0]
        elif forms:
            answers[param] = forms[0]
        else:
            answers[param] = _NO_DATA if param in declared else _NOT_LINEAR
    return answers


def _additive(
        answers: Mapping[str, Linearity],
        taking: Mapping[str, Mapping[int, Linearity]],
        indices: Mapping[str, list[int | None]],
        solves: Mapping[str, Solve]
) -> list[AdditiveElements]:
    """
    Return the solved elements of the form Additive that an objective
    solves together (see AdditiveElements): those of the parameters
    whose models fall on the same observations, of the form of each
    parameter (see _answers), the observations that take each
    (see _taking), the indices of the solved elements of each parameter
    and the solve of each solved element.
    """
    groups: list[tuple[list[str], set[int]]] = []
    for param in indices:
        if not isinstance(answers.get(param), Additive):
            continue
        observations = set(taking[param])
        joined = [g for g in groups if g[1] & observations]
        merged = ([param], observations)
        for g in joined:
            merged[0][:0] = g[0]
            merged[1].update(g[1])
            groups.remove(g)
        groups.append(merged)
    result = []
    for params, observations in groups:
        elements = tuple(
            (param, index) for param in params for index in indices[param])
        runs: list[tuple[Solve, int]] = []
        for element in elements:
            solve = solves[element_name(*element)]
            if runs and runs[-1][0] is solve:
                runs[-1] = (solve, runs[-1][1] + 1)
            else:
                runs.append((solve, 1))
        result.append(AdditiveElements(
            elements, tuple(runs), tuple(sorted(observations))))
    return result


def _additive_problems(
        additive: Sequence[AdditiveElements]
) -> list[SolveProblem]:
    """
    Return the problems of the elements that are solved together
    (see check_together).
    """
    problems = []
    for elements in additive:
        try:
            check_together(
                [solve for solve, _ in elements.runs],
                [count for _, count in elements.runs])
        except ValueError as error:
            params = list(
                dict.fromkeys(param for param, _ in elements.elements))
            problems.append(SolveProblem(
                params[0], f"{', '.join(params)}: {error}"))
    return problems


def _orbits(
        group: ObservationGroup,
        pdescs: Mapping[str, ParamDesc],
        answers: Mapping[str, Linearity],
        taking: Mapping[str, Mapping[int, Linearity]],
        solves: Mapping[str, Solve]
) -> tuple[list[OrbitElements], list[SolveProblem]]:
    """
    Return the solved weights of the orbits of each spheroid
    (see OrbitElements), and the problems of those that are not all
    solved, by one solve.
    """
    orbits, problems = [], []
    for param, form in answers.items():
        if not isinstance(form, Orbits):
            continue
        elements = tuple(element_names(param, range(pdescs[param].size())))
        if not all(element in solves for element in elements):
            problems.append(SolveProblem(
                param,
                f"the weights of the orbits {param!r} are solved to fit the "
                f"data: give them a solve, e.g. {param}: {{solve: {{type: "
                f"gauss, mean: 1, std: 1, min: 0, likelihood: profiled}}}}"))
        elif any(solves[e] != solves[elements[0]] for e in elements):
            problems.append(SolveProblem(
                param,
                f"the weights of the orbits {param!r} must all have the "
                f"same solve"))
        else:
            orbits.append(OrbitElements(
                *_component_of(group, param), tuple(sorted(taking[param])),
                elements, solves[elements[0]]))
    return orbits, problems


def _scales(
        group: ObservationGroup,
        answers: Mapping[str, Linearity],
        taking: Mapping[str, Mapping[int, Linearity]],
        indices: Mapping[str, list[int | None]],
        solves: Mapping[str, Solve]
) -> tuple[list[ScaleElements], list[SolveProblem]]:
    """
    Return the solved elements of the flux scale of each observation
    (see ScaleElements), those of each solve apart, and a problem for
    each other solved parameter of the same observation: its model is
    not linear in both.
    """
    scales, problems = [], []
    for param, form in answers.items():
        if not isinstance(form, FluxScale) or param not in indices:
            continue
        # The one observation of the scale
        (i,) = taking[param]
        which = _observation_named(group.observations()[i].name(), i)
        for other in indices:
            if (other != param and not isinstance(answers[other], str)
                    and i in taking[other]):
                problems.append(SolveProblem(
                    other,
                    f"{other} cannot be solved with the solved flux scale "
                    f"of {which} ({param}): the model is not linear in both"))
        of_solve: dict[int, tuple[Solve, list[int | None]]] = {}
        for index in indices[param]:
            solve = solves[element_name(param, index)]
            of_solve.setdefault(id(solve), (solve, []))[1].append(index)
        for solve, values in of_solve.values():
            scales.append(ScaleElements(
                i, param, None if values == [None] else np.array(values),
                form, solve))
    return scales, problems


def _component_of(group: ObservationGroup, param: str) -> tuple[int, int]:
    """
    Return the galaxy of a parameter of a component of a galaxy of a
    group, by index, and the component, by its index in the galaxy
    (see Galaxy.param_owners).
    """
    for g, (galaxy, mapping) in enumerate(
            zip(group.galaxies(), group.mappings())):
        names = {mapped: name for name, mapped in mapping.items()}
        if param in names:
            _, component, *_ = galaxy.param_owners()[names[param]]
            return g, component
    raise KeyError(param)
