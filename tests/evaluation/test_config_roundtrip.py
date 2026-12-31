"""
Configurations survive being dumped and loaded again: loading one,
dumping it, loading the dump and dumping that gives the same dump (which
is plain data, so it can be written as YAML or JSON), and the same
galaxies and observations.
"""

import copy
import io
import json
import pathlib
import typing

import astropy.units
import jsonschema
import numpy as np
import pytest
import ruamel.yaml

import gbkfit
import gbkfit.dataset
import gbkfit.driver
import gbkfit.params
import gbkfit.instrument
from gbkfit.config import family_of
from gbkfit.model.components import traits
from gbkfit.config import option_types
from gbkfit.utils import funcutils
from modelutils import config_group_plan


DATA_DIR = pathlib.Path(__file__).parents[1] / 'data'

CONFIGS = sorted(DATA_DIR.glob('*/*.yaml'))

# The types with a custom dump, which writes data files
FILE_TYPES = ('image', 'images', 'profile', 'profiles', 'array')

# Values for the required options of the types tested below
SAMPLE_OPTIONS = dict(
    nblobs=2, order=1, origin=0, alpha=1.5, beta=2, sigma=1, gamma=1,
    axis=0, angle=10, weight=2,
    psfs=[dict(type='gauss', sigma=1), dict(type='gauss', sigma=2)],
    lsfs=[dict(type='gauss', sigma='1 km/s'),
          dict(type='gauss', sigma='2 km/s')],
    weights=[1, 2], bmaj=3, bmin=2,
    fwhm=10, x=1, y=2, radius=3, a=2, b=1, length=4, width=1,
    vertices=[[0, 0], [1, 0], [0, 1]], zmax=5, size=[3, 2], step=2.0,
    direction='tan', gravity='sheet')


def roundtrip(parser, info):
    """Load, dump, load and dump; return the second dump."""
    dumped = parser.dump(parser.load(copy.deepcopy(info)))
    json.dumps(dumped)
    ruamel.yaml.YAML(typ='safe').dump(dumped, io.StringIO())
    again = parser.dump(parser.load(copy.deepcopy(dumped)))
    assert again == dumped
    return again


def sample_info(cls):
    """
    A configuration of a type, with its required options: those of
    Quantities (e.g. the widths of LSFs) in km/s.
    """
    required = funcutils.parameter_names(cls.__init__).required
    types = option_types(cls.__init__)
    return dict(type=cls.type()) | {
        name: f'{SAMPLE_OPTIONS[name]} km/s'
        if typing.get_args(types.get(name))[:1] == (astropy.units.Quantity,)
        else SAMPLE_OPTIONS[name] for name in required}


def registered_types(parsers):
    return [
        pytest.param(
            parser, cls, id=f'{name}-{cls.type()}',
            marks=[pytest.mark.cuda] if cls.type() == 'cuda' else [])
        for name, parser in parsers.items()
        for cls in parser.registered_classes().values()
        if cls.type() not in FILE_TYPES]


TRAIT_PARSERS = {
    name: getattr(traits, name)
    for name in dir(traits) if name.endswith('_parser')}

# The light and the dust of components are options of their types;
# see test_component_types
OTHER_PARSERS = dict(
    psf=gbkfit.instrument.psf_parser,
    lsf=gbkfit.instrument.lsf_parser,
    aperture=gbkfit.dataset.aperture_parser,
    primary_beam=gbkfit.instrument.primary_beam_parser,
    param_mode=gbkfit.params.param_mode_parser,
    driver=gbkfit.driver.driver_parser)


@pytest.fixture(scope='module')
def validate():
    """
    Return a function that validates a configuration against the schema
    of a family. The schema itself is large, and checked by test_schema:
    not again for each configuration.
    """
    defs = gbkfit.schema()['$defs']

    def validate_(info, family):
        jsonschema.Draft202012Validator(
            {'$ref': f'#/$defs/{family.name}', '$defs': defs}).validate(info)
    return validate_


@pytest.mark.parametrize(
    'parser, cls', registered_types(TRAIT_PARSERS | OTHER_PARSERS))
def test_type_roundtrip(parser, cls, validate):
    dumped = roundtrip(parser, sample_info(cls))
    # The dump is a configuration of its family, see gbkfit.schema
    validate(dumped, family_of(parser.cls()))


def test_pdescs_roundtrip():
    info = dict(
        a=dict(type='scalar', min=0, max=1, desc='a scalar'),
        v=dict(type='vector', size=3))
    pdescs = gbkfit.params.load_pdescs(copy.deepcopy(info))
    dumped = gbkfit.params.dump_pdescs(pdescs)
    again = gbkfit.params.dump_pdescs(
        gbkfit.params.load_pdescs(copy.deepcopy(dumped)))
    assert again == dumped


@pytest.mark.parametrize(
    'config', CONFIGS, ids=[f'{c.parent.name}/{c.stem}' for c in CONFIGS])
def test_config_roundtrip(config):
    from gbkfit.model import galaxy_parser
    from gbkfit.observation import observation_parser
    info = ruamel.yaml.YAML(typ='safe').load(config)
    # The dump of an observation has no driver, which configurations
    # declare at their top level
    dumped = dict(
        driver=info['driver'],
        galaxies=roundtrip(galaxy_parser, info['galaxies']),
        observations=roundtrip(observation_parser, info['observations']))
    # Both the configuration and its dump give the same model data
    properties = info['params']['properties']

    def evaluate(config_):
        plan = config_group_plan(config_)
        params = gbkfit.params.ParamSpace.from_properties(
            plan.group().pdescs(), properties,
            constants=plan.group().constants())
        return plan.model_h(params.evaluate())

    data = [dict(item) for item in evaluate(info)]
    data_dumped = evaluate(dumped)
    for model, model_dumped in zip(data, data_dumped):
        for key, value in model.items():
            np.testing.assert_allclose(
                model_dumped[key].data, value.data,
                rtol=1e-5, atol=1e-6 * np.nanmax(np.abs(value.data)))


GAUSS = dict(type='gauss', sigma=1)
# In the form of its dump: km/s as gbkfit writes it
GAUSS_LSF = dict(type='gauss', sigma='1.0 km s-1')

# Each type of observable, in an observation with every option set to a
# value other than its default
OBSERVABLES = dict(
    pixel_brightness=(dict(
        size=[20, 16], step=[2, 1], rpix=[3, 4], rval=[1, 2], rota=10),
        dict(psf=GAUSS), [2, 1]),
    pixel_spectra=(dict(
        size=[20, 16], step=[2, 1], rpix=[3, 4], rval=[1, 2], rota=10,
        spectral=dict(
            size=11, step=10, rpix=5, rval=3, convention='log',
            rest='6.56461e-07 m', medium='air'),
        smooth_weights=True),
        dict(psf=GAUSS, lsf=GAUSS_LSF), [2, 1, 1]),
    slit_spectra=(dict(
        size=[20], step=[2], rpix=[3], rval=[1], slit_pa=-80,
        spectral=dict(
            size=11, step=10, rpix=5, rval=3, convention='log',
            rest='6.56461e-07 m', medium='air'),
        slit_width=3, smooth_weights=True),
        dict(psf=GAUSS, lsf=GAUSS_LSF), [2, 1]),
    slitless_spectra=(dict(
        size=[20, 16], step=[2, 1], rpix=[3, 4], rval=[1, 2], rota=10,
        spectral=dict(
            size=11, step=30, rpix=4, rval=5, convention='log',
            rest='4e-06 m', medium='air'),
        trace=dict(
            type='polynomial', wave='3.9e-06 m', dx=[1, 2000],
            dy=[0.5, 10])),
        dict(psf=GAUSS, lsf=None), [2, 1]),
    pixel_moments=(dict(
        size=[20, 16], step=[2, 1], rpix=[3, 4], rval=[1, 2], rota=10,
        flux_floor=0.1, orders=[0, 1],
        spectral=dict(
            size=201, step=2, rpix=99, rval=1500, convention='log',
            rest='6.56461e-07 m')),
        dict(psf=GAUSS, lsf=GAUSS_LSF), [2, 1]))


# A depth axis other than the default one, of every option
DEPTH = dict(extent=21.0, step=1.5, slab=4, subchannels=2)


@pytest.mark.parametrize('observable_type', OBSERVABLES)
def test_observation_dump_has_every_option(observable_type):
    from gbkfit.observation import observation_parser
    observable, instrument, oversampling = OBSERVABLES[observable_type]
    info = dict(type=observable_type) | observable | dict(
        name='obs', tracer=dict(type='lines', lines=['ha']),
        depth=DEPTH,
        instrument=instrument,
        oversampling=oversampling, dtype='float64')
    dumped = json.loads(json.dumps(roundtrip(observation_parser, info)))
    for key in ('name', 'tracer', 'depth',
                'oversampling', 'dtype'):
        assert dumped[key] == info[key], key
    for key, value in observable.items():
        assert dumped[key] == value, key
    for key, value in instrument.items():
        if value is None:
            assert dumped['instrument'][key] is None
        else:
            assert dumped['instrument'][key]['sigma'] == value['sigma']
