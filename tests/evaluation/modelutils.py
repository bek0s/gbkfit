"""
Helpers that build observation groups from the cases of the tests.
"""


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
    from gbkfit.model import galaxy_parser
    from gbkfit.observation import ObservationGroup, observation_parser
    galaxies, observations, _ = zip(*[split_case(case) for case in cases])
    return ObservationGroup(
        galaxy_parser.load(list(galaxies)),
        observation_parser.load(list(observations)),
        seen=[seen_of(case) for case in cases])


def group_plan(cases, reference=None):
    """
    A plan of the ObservationGroup of cases of the tests (see split_case
    and observation_group): each observation on the driver of its case,
    the galaxies on the host; with the reference values of the
    parameters, if given (see ObservationGroup.plan).
    """
    from gbkfit.driver import driver_parser
    from gbkfit.driver import DriverHost
    from gbkfit.observation import GroupPlan
    drivers = [split_case(case)[2] for case in cases]
    return GroupPlan(
        observation_group(cases), [DriverHost()] * len(cases),
        [driver_parser.load(driver) for driver in drivers], reference)


def config_group(config):
    """
    An ObservationGroup of the galaxies and observations of a config,
    loaded as gbkfit.load loads them (without their data).
    """
    from gbkfit.setup import _config
    return _config._load_observation_group(config)[0]


def config_group_plan(config):
    """
    A plan of the ObservationGroup of a config (see config_group) on its
    drivers, as gbkfit.load loads it.
    """
    from gbkfit.setup import _config
    group = config_group(config)
    from gbkfit.driver import DriverHost
    return group.plan(*_config._load_placement(
        config, group, _config._load_drivers(config), DriverHost()))


def located_message(error):
    """
    The message of an error of a configuration with its path in it: that
    of a ConfigError, and that of any other after its path, if any
    (see gbkfit.config.config_path).
    """
    from gbkfit.config import ConfigError, error_location, format_location
    where = format_location(*error_location(error))
    if isinstance(error, ConfigError) or not where:
        return str(error)
    return f"{where}: {error}"
