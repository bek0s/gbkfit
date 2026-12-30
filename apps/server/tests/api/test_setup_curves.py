"""The routes of the curves of the galaxies of runs and setups."""

import pathlib
from urllib.parse import quote

import numpy as np
import pytest

import gbkfit.outputs
from gbkfit.config import FORMAT_VERSION
from gbkfit_server.evaluation.setup_source import SetupSource

from builders import write_pair


def run_curves(client, run_id, **asked):
    """Return the response with the curves of a run."""
    return client.get(f'/api/v1/runs/{quote(run_id)}/curves', params=asked)


def the(family, curves):
    """Return the only curve of a family."""
    [curve] = [
        curve for curve in curves.json()['curves']
        if curve['family'] == family]
    return curve


def test_the_curves_of_each_galaxy_of_a_run_are_given(client, root):
    run_id = write_pair(root)
    east, west = (
        the('rotation', run_curves(
            client, run_id, galaxy_index=index))['values']
        for index in (0, 1))
    assert west[-1] == pytest.approx(2 * east[-1])
    assert run_curves(client, run_id, galaxy_index=2).status_code == 422
    assert run_curves(client, 'study/runs/pair/9').status_code == 404


def test_the_curves_of_a_run_have_bands_of_its_samples(client, root):
    # The disk rotates at 100 km/s in the best fit, and at 90 to 110
    # km/s in the samples. The rotation curve is that of the best fit,
    # and its bands come from the samples: a posterior, a weighted
    # posterior of a nested sampler, or Laplace samples of a
    # least-squares fit. The first 40 weighted samples, at 140 km/s,
    # have almost no weight. A run without samples has no bands.
    from astropy.table import Table

    config = dict(
        version=FORMAT_VERSION, driver=dict(type='host'),
        galaxies=[dict(components=[dict(
            type='line_thin_disk', loose=False, tilted=False,
            rnodes=list(range(8)), rptraits=dict(type='exponential'),
            vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'))])],
        observations=[dict(
            type='pixel_spectra', size=[8, 8],
            spectral=dict(size=10, step=20, rval=-90, convention='radio'))],
        params=dict(properties=dict(
            xpos=0, ypos=0, posa=30, incl=60, rpt_a=1, rpt_s=3, vsys=0,
            vpt_rt=0.1, dpt_a=10, vpt_vt=dict(value=100, min=50, max=150))))
    speeds = np.linspace(90, 110, 21)
    samples = (
        ('posterior', dict(vpt_vt=speeds)),
        ('posterior', dict(
            vpt_vt=np.append(np.full(40, 140), speeds),
            weight=np.append(np.full(40, 1e-9), np.full(21, 1 / 21)))),
        ('laplace', dict(vpt_vt=speeds)),
        None)
    for number, sampled in enumerate(samples, 1):
        path = pathlib.Path(root, f'study/runs/disk/{number}')
        with gbkfit.outputs.create(str(path), 'fit') as writer:
            writer.write('fit/restart.yaml', 'restart_config', config)
            if sampled is not None:
                kind, table = sampled
                writer.write(f'fit/{kind}.ecsv', kind, Table(table))
    far = 100 * 2 / np.pi * np.arctan(7 / 0.1)
    for number in (1, 2, 3):
        curves = run_curves(client, f'study/runs/disk/{number}')
        assert curves.json()['nsamples'] == 21
        assert curves.json()['radii'][-1] == 7
        rotation = the('rotation', curves)
        assert rotation['values'][-1] == pytest.approx(far)
        assert rotation['p16'][-1] == pytest.approx(far * 0.9317, rel=3e-3)
        assert rotation['p84'][-1] == pytest.approx(far * 1.0683, rel=3e-3)
    alone = run_curves(client, 'study/runs/disk/4')
    assert alone.json()['nsamples'] == 0
    assert the('rotation', alone)['p16'] is None


def test_the_curves_of_a_setup_are_at_its_starts(client, monkeypatch):
    # The curves come with the scales of the mass, without errors. The
    # fitter of the setup does not matter. A galaxy that does not exist
    # is refused. The setup is loaded only once for several values.
    loaded, describe = [], SetupSource.describe
    monkeypatch.setattr(
        SetupSource, 'describe',
        lambda source: loaded.append(source) or describe(source))
    galaxy = dict(
        components=[dict(
            type='line_thin_disk', loose=False, tilted=False,
            rnodes=list(range(8)), rptraits=dict(type='exponential'),
            vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'))],
        distance=dict(type='parameter'),
        mass=[dict(type='halo', name='dark', profile=dict(
            type='nfw', parameterisation='velocity_concentration'))])
    setup = dict(
        galaxies=[galaxy], observations=[dict(
            type='pixel_spectra', size=[8, 8],
            spectral=dict(size=10, step=20, rval=-90, convention='radio'))],
        fitter=dict(type='no such fitter'))

    def curves(speed, galaxy_index=0):
        properties = dict(
            xpos=0, ypos=0, posa=30, incl=60, rpt_a=1, rpt_s=3, vsys=0,
            vpt_rt=0.1, dpt_a=10, distance=10, mass_dark_c=10,
            mass_dark_v=100, vpt_vt=dict(value=speed, min=50, max=400))
        return client.post('/api/v1/renders/setup-curves', json=dict(
            project='study', setup='new', galaxy_index=galaxy_index,
            content=dict(setup, params=dict(properties=properties))))
    slow, fast = (curves(speed) for speed in (100, 200))
    assert the('rotation', fast)['values'][-1] == pytest.approx(
        2 * the('rotation', slow)['values'][-1])
    assert slow.json()['nsamples'] == 0
    scales = slow.json()['mass_scales']
    assert scales and all(scale['error'] is None for scale in scales)
    assert curves(100, galaxy_index=1).status_code == 422
    assert len(loaded) == 1


def test_the_scales_of_the_mass_of_a_run_have_errors(client, root):
    # The halo has a velocity of 150 km/s and a concentration of 10 in
    # the best fit. For a posterior the value of a scale is the median,
    # and the errors reach to the 16th and the 84th percentile. For
    # refits and Laplace samples the value is that of the best fit, and
    # the error is half the distance between these percentiles. A sample
    # that the halo does not accept is left out. A scale that depends on
    # no free parameter has no errors.
    from astropy.table import Table

    config = dict(
        version=FORMAT_VERSION, driver=dict(type='host'),
        galaxies=[dict(
            components=[dict(
                type='line_thin_disk', loose=False, tilted=False,
                rnodes=list(range(8)), rptraits=dict(type='exponential'),
                vptraits=dict(type='arctan', direction='tan'),
                dptraits=dict(type='uniform'))],
            distance=dict(type='parameter'),
            mass=[dict(type='halo', name='dark', profile=dict(
                type='nfw', parameterisation='velocity_concentration'))])],
        observations=[dict(
            type='pixel_spectra', size=[8, 8],
            spectral=dict(size=10, step=20, rval=-90, convention='radio'))],
        params=dict(properties=dict(
            xpos=0, ypos=0, posa=30, incl=60, rpt_a=1, rpt_s=3, vsys=0,
            vpt_rt=0.1, dpt_a=10, vpt_vt=100, distance=10,
            mass_dark_c=10, mass_dark_v=dict(value=150, min=50, max=250))))
    speeds = np.linspace(100, 220, 121)
    samples = dict(
        posterior=dict(
            mass_dark_v=np.append(np.full(40, 60), speeds),
            weight=np.append(np.full(40, 1e-9), np.full(121, 1 / 121))),
        bootstrap=dict(mass_dark_v=speeds),
        laplace=dict(mass_dark_v=np.append(speeds, [-20, -10])))
    given = {}
    for number, (kind, columns) in enumerate(samples.items(), 1):
        run_id = f'study/runs/halo/{number}'
        with gbkfit.outputs.create(
                str(pathlib.Path(root, run_id)), 'fit') as writer:
            writer.write('fit/restart.yaml', 'restart_config', config)
            writer.write(f'fit/{kind}.ecsv', kind, Table(columns))
        masses = run_curves(client, run_id).json()['mass_scales']
        assert {scale['component'] for scale in masses} == {'dark'}
        given[kind] = {scale['name']: scale for scale in masses}
    speed = {kind: given[kind]['v200c_dark'] for kind in given}
    assert speed['posterior']['unit'] == 'km s-1'
    for kind, value in dict(posterior=160, bootstrap=150, laplace=150).items():
        assert speed[kind]['value'] == pytest.approx(value, abs=0.6)
        error = speed[kind]['error']
        assert error['kind'] == dict(laplace='covariance').get(kind, kind)
        assert error['below'] == pytest.approx(41, abs=0.6)
        assert error['above'] == pytest.approx(41, abs=0.6)
        concentration = given[kind]['c200c_dark']
        assert concentration['value'] == pytest.approx(10)
        assert concentration['error'] is None
        assert given[kind]['m200c_dark']['error']['above'] > 0
