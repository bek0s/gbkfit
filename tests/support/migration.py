"""
Configurations of older versions for the tests of their migration.
"""

from gbkfit import migration


OBSERVATION = dict(
    type='sky', name='kmos',
    observable=dict(
        type='pixel_spectra', size=[4, 4],
        spectral=dict(size=5, convention='relativistic')))


def rewritten(config, from_version, to_version):
    """
    Rewrite a configuration of a version by the rules of the versions
    after it, up to a version, in place, and return the changes.
    """
    return [
        change for rule in migration.RULES
        if from_version < rule.version() <= to_version
        for change in rule.rewrite(config)]


def migrated(observation):
    """
    The configuration of an observation of version 9 or 10
    (see with_data) as it is in the current version: without its data,
    which the section datasets of its setup pairs it with (see DATA).
    """
    return {k: v for k, v in observation.items() if k != 'data'}
