"""
Models for the tests: groups of observations, from their configurations,
and the data of their models.
"""

import copy

from gbkfit.driver import DriverHost, driver_parser
from gbkfit.model import Extras, galaxy_parser
from gbkfit.observation import GroupPlan, ObservationGroup, observation_parser
from gbkfit.params import ParamSpace
from gbkfit.setup import _config


def split_case(case):
    """
    A galaxy, an observation of it and the configuration of its driver,
    from a case of the tests: a dict with a driver, a galaxy, an
    observation (its options, with the primary beam, psf and lsf of its
    instrument among them), an optional name, which names the galaxy,
    the optional depth axis and tracer of the observation, and the unit
    of the light of its model. The observation of a named galaxy sees it
    alone (see seen_of).
    """
    case = dict(case)
    driver = case.pop('driver')
    observation = dict(case.pop('observation'))
    observation['instrument'] = {
        k: observation.pop(k) for k in ('primary_beam', 'psf', 'lsf')
        if k in observation}
    for key in ('depth', 'tracer', 'unit'):
        if key in case:
            observation[key] = case.pop(key)
    galaxy = dict(case.pop('galaxy'))
    name = case.pop('name', None)
    if name is not None:
        galaxy['name'] = name
    if case:
        raise ValueError(f"unknown case keys: {list(case)}")
    return galaxy, observation, driver


def seen_of(case):
    """
    What the observation of a case of the tests sees (see split_case and
    ObservationGroup: seen): its galaxy alone, if named; else
    everything.
    """
    return None if case.get('name') is None else [case['name']]


def observation_group(cases):
    """An ObservationGroup of cases of the tests (see split_case)."""
    galaxies, observations, _ = zip(*[split_case(case) for case in cases])
    return ObservationGroup(
        galaxy_parser.load(list(galaxies)),
        observation_parser.load(list(observations)),
        seen=[seen_of(case) for case in cases])


def group_plan(cases):
    """
    A plan of the ObservationGroup of cases of the tests (see split_case
    and observation_group): each observation on the driver of its case,
    the galaxies on the host.
    """
    drivers = [split_case(case)[2] for case in cases]
    return GroupPlan(
        observation_group(cases), [DriverHost()] * len(cases),
        [driver_parser.load(driver) for driver in drivers])


def evaluate_cases(cases, properties, modes=None):
    """
    Evaluate cases of the tests (see split_case). Return the model data
    of every observation, on the host, and the extra outputs (e.g. the
    velocity field of each component; see gbkfit.model.Extras).
    """
    plan = group_plan(cases)
    group = plan.group()
    params = ParamSpace.from_properties(
        group.pdescs(), properties, constants=group.constants(), modes=modes)
    extra = Extras()
    data = plan.model_h(params.evaluate(), extra)
    return data, extra


def evaluate_model(driver, galaxy, observation, properties, **case):
    """
    Return the arrays of the model of one observation of a galaxy, by
    their names (e.g. 'spectra'). The configurations are left as they
    are; the case is the rest of it, e.g. its depth axis
    (see split_case).
    """
    (data,), _ = evaluate_cases([dict(
        driver=dict(type=driver.type()), galaxy=copy.deepcopy(galaxy),
        observation=copy.deepcopy(observation), **case)], properties)
    return {key: item.data for key, item in data.items()}


def config_group(config):
    """
    An ObservationGroup of the galaxies and observations of a config,
    loaded as gbkfit.load loads them (without their data).
    """
    return _config._load_observation_group(config)[0]


def config_group_plan(config):
    """
    A plan of the ObservationGroup of a config (see config_group) on its
    drivers, as gbkfit.load loads it.
    """
    group = config_group(config)
    return group.plan(*_config._load_placement(
        config, group, _config._load_drivers(config), DriverHost()))
