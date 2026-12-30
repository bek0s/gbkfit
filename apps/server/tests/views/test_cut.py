"""Views that are cut from cubes, and the facts that come with them."""

import numpy as np
import pytest
from pydantic import TypeAdapter

import gbkfit_server.views.cut
from gbkfit_server.scene.axes import SpectralAxis, velocity_axis
from gbkfit_server.scene.lines import CubeLine
from gbkfit_server.views.cubes import Cube, Cubes
from gbkfit_server.views.cut import cut
from gbkfit_server.views.requests import AnyView


# 9 channels of 10 km/s
VELOCITIES = 10.0 * np.arange(9)

# A line in three channels, brighter than the noise
LINE = np.zeros(9)
LINE[3:6] = 20


def noise(seed=1):
    """Return a cube of 6 x 5 pixels with noise of 1."""
    return np.random.default_rng(seed).normal(0, 1, (9, 5, 6))


def cubes_of(*, of='tried', lines=(), **kinds):
    """
    Return the cubes of an item 'spectra', in Jy. `kinds` has the values
    of each kind.
    """
    axis = velocity_axis(VELOCITIES)
    return Cubes(of, {'spectra': {
        kind: Cube(
            values, 'Jy', axis, 'sigma' if kind == 'error' else None)
        for kind, values in kinds.items()}}, lines=lines)


def seen(cubes, masking=None, **view):
    """Return a view of cubes, and its arrays."""
    return cut(cubes, TypeAdapter(AnyView).validate_python(view), masking)


@pytest.fixture
def data():
    """Data with the line in the pixels of the first row."""
    values = noise()
    values[:, 0] += LINE[:, None]
    return values


def test_a_view_has_the_kinds_that_are_there(data):
    cubes = cubes_of(data=data, model=np.ones((9, 5, 6)))
    view, arrays = seen(
        cubes, view='planes', channel=4, kinds=['data', 'residual', 'model'])
    assert [plane.kind for plane in view.planes] == ['data', 'model']
    assert view.nchannels == 9
    assert (view.position.value, view.position.unit) == (40, 'km s-1')
    np.testing.assert_array_equal(arrays['data'], data[4])
    view, _ = seen(cubes, view='planes', kinds=['residual'])
    assert view.view == 'refused'
    assert view.problem == "no residual here, only data, model"


def test_a_view_that_cannot_be_made_says_why(data):
    cubes = cubes_of(data=data)
    for view, problem in (
            (dict(view='planes', channel=9), "no channel 9, only 0 to 8"),
            (dict(view='planes', item='moment1'),
             "no item 'moment1', only spectra"),
            (dict(view='spectra', region=dict(kind='pixel', x=6, y=0)),
             "x 6 to 6, y 0 to 0 is not in the 6 x 5 pixels"),
            (dict(view='moments', maps=['moment0'], line='HI'),
             "no line 'HI' here"),
            (dict(view='moments', maps=['moment0'], channels=[3, 9]),
             "the cube has 9 channels; not 3 to 9")):
        answer, arrays = seen(cubes, **view)
        assert (answer.view, answer.problem) == ('refused', problem)
        assert arrays == {}


def test_only_light_has_a_range_of_colours(data):
    cubes = cubes_of(
        data=data, error=np.ones((9, 5, 6)), residual=np.full(
            (9, 5, 6), np.nan))
    view, _ = seen(
        cubes, view='planes', kinds=['data', 'error', 'residual'])
    of_data, of_error, blank = view.planes
    low, high = of_data.display_range
    assert data.min() < low < high < data.max()
    assert of_data.data_range == (data.min(), data.max())
    assert of_error.display_range is None
    assert of_error.data_range == (1, 1)
    assert blank.data_range is None


def test_the_sum_of_errors_is_the_error_of_the_sum(data):
    cubes = cubes_of(data=data, error=np.full((9, 5, 6), 2.0))
    view, _ = seen(
        cubes, view='spectra', kinds=['data', 'error'],
        region=dict(kind='box', x0=0, x1=1, y0=2, y1=3))
    assert (view.reduction, view.npixels) == ('sum', 4)
    of_data, of_error = view.spectra
    np.testing.assert_allclose(
        of_data.values, data[:, 2:4, :2].sum(axis=(1, 2)))
    np.testing.assert_allclose(of_error.values, 4)
    view, _ = seen(
        cubes, view='spectra', kinds=['error'],
        region=dict(kind='pixel', x=0, y=0))
    assert (view.reduction, view.npixels) == ('pixel', 1)
    assert view.spectra[0].values == (2,) * 9


def test_the_profiles_are_over_the_signal_of_the_data(data):
    # The model is summed over the same pixels as the data, also in a
    # channel that has no data
    data[8] = np.nan
    model = np.ones((9, 5, 6))
    view, _ = seen(
        cubes_of(data=data, model=model, error=np.ones((9, 5, 6))),
        view='profiles', kinds=['data', 'model', 'error'])
    assert view.npixels == 6
    of_data, of_model, of_error = view.spectra
    assert of_data.values[8] is None
    np.testing.assert_allclose(of_data.values[:8], data[:8, 0].sum(axis=1))
    assert of_model.values == (6,) * 9
    np.testing.assert_allclose(of_error.values, np.sqrt(6))
    # Without data the sum is over the signal of the model itself
    model[:, 3:] = 0
    model[0, 3:] = -1e-6
    view, _ = seen(cubes_of(model=model), view='profiles', kinds=['model'])
    assert view.npixels == 18


def test_moments_say_what_mask_they_are_of(data):
    moments = dict(view='moments', maps=['moment0', 'moment1'])
    view, arrays = seen(cubes_of(data=data), **moments)
    assert (view.mask, view.noise) == ('signal', 'measured')
    assert (view.seed_snr, view.grown_to_snr) == (5, 2.5)
    assert view.channels == (0, 8)
    assert [(m.name, m.unit) for m in view.maps] == [
        ('moment0', 'Jy km s-1'), ('moment1', 'km s-1')]
    np.testing.assert_allclose(arrays['data/moment1'][0], 40, atol=2)
    assert np.isnan(arrays['data/moment0'][1:]).all()
    # The errors can give the noise. With a threshold of 0 all voxels
    # count. Without negative values the noise cannot be measured, and
    # all voxels with data count.
    errors = np.ones((9, 5, 6))
    view, _ = seen(cubes_of(data=data, error=errors), **moments)
    assert (view.mask, view.noise) == ('signal', 'given')
    view, arrays = seen(cubes_of(data=data), **moments, seed_snr=0)
    assert (view.mask, view.noise) == ('none', None)
    assert np.isfinite(arrays['data/moment0']).all()
    view, _ = seen(cubes_of(data=np.abs(data)), **moments)
    assert (view.mask, view.noise) == ('data', None)


def test_the_moments_of_a_model_are_where_the_data_have_signal(data):
    model = np.broadcast_to(LINE[:, None, None], (9, 5, 6))
    whole = cubes_of(data=data, model=model)
    moments = dict(view='moments', maps=['moment0'], kinds=['model'])
    view, arrays = seen(whole, **moments)
    assert (view.mask, view.noise) == ('signal', 'measured')
    np.testing.assert_allclose(arrays['model/moment0'][0], 600)
    assert np.isnan(arrays['model/moment0'][1:]).all()
    # Without data the model is measured everywhere. It can also be
    # measured where the data of another model have signal.
    part = cubes_of(of='a part', model=model / 2)
    view, arrays = seen(part, **moments)
    assert (view.mask, view.noise) == ('none', None)
    np.testing.assert_allclose(arrays['model/moment0'], 300)
    view, arrays = seen(part, whole, **moments)
    assert view.mask == 'signal'
    np.testing.assert_allclose(arrays['model/moment0'][0], 300)
    assert np.isnan(arrays['model/moment0'][1:]).all()
    # The two must have the same voxels
    small = cubes_of(of='small', data=data[:, :4])
    view, _ = seen(part, small, **moments)
    assert view.view == 'refused'


def test_the_signal_of_a_region_is_above_its_own_floor():
    # Three regions with a line of 20, 6 and 0, and noise of 1, 1 and 2
    model = LINE[:, None] * [1, 0.3, 0]
    draws = np.random.default_rng(4).choice([-1, 1], (9, 3))
    mock = model + draws * [1, 1, 2]
    axis = velocity_axis(VELOCITIES)
    cubes = Cubes('regions', {'spectra': {
        kind: Cube(values, 'Jy', axis, has_regions=True)
        for kind, values in dict(model=model, mock=mock).items()}})
    view, arrays = seen(
        cubes, view='moments', kinds=['mock'], maps=['moment0', 'moment1'],
        seed_snr=5)
    assert (view.mask, view.noise) == ('signal', 'measured')
    assert (view.seed_snr, view.grown_to_snr) == (5, 5)
    # Of the second region, only the channels that the noise lifts to 7
    # or leaves at 5, all of its line; of the third, none
    kept = np.where(mock >= [5, 5, 10], mock, 0)
    np.testing.assert_allclose(
        arrays['mock/moment0'][0, :2], 10 * kept.sum(axis=0)[:2])
    np.testing.assert_allclose(
        arrays['mock/moment1'][0, :2],
        (VELOCITIES @ kept / np.maximum(kept.sum(axis=0), 1))[:2])
    assert np.isnan(arrays['mock/moment0'][0, 2])
    # A model is measured in all its channels
    view, arrays = seen(
        cubes, view='moments', kinds=['model'], maps=['moment0'], seed_snr=0)
    np.testing.assert_allclose(
        arrays['model/moment0'], 10 * model.sum(axis=0)[None])
    # The spectra of all regions are one plane
    view, arrays = seen(cubes, view='planes', kinds=['model'])
    assert (view.nchannels, view.position) == (1, None)
    np.testing.assert_array_equal(arrays['model'], model)


def test_moments_about_a_line_are_of_its_channels(data):
    line = CubeLine('HI', slice(3, 6), np.array([-10.0, 0, 10]))
    view, arrays = seen(
        cubes_of(data=np.abs(data), lines=(line,)), view='moments',
        maps=['moment1'], line='HI')
    assert (view.line, view.channels) == ('HI', (3, 5))
    np.testing.assert_allclose(arrays['data/moment1'][0], 0, atol=1)


def test_moments_need_velocities(data):
    axis = SpectralAxis(
        quantity='wavelength', unit='um', values=tuple(range(9)))
    cubes = Cubes('tried', {'array': {'data': Cube(data, 'Jy', axis)}})
    view, _ = seen(cubes, view='moments', maps=['moment0'])
    assert view.view == 'refused' and 'velocities' in view.problem


def test_what_is_measured_of_data_serves_other_models_of_them(
        data, monkeypatch):
    # The two sets of cubes are evaluations of different models with the
    # same data
    grown = []
    measure = gbkfit_server.views.cut.grown_signal

    def counted(*args):
        grown.append(1)
        return measure(*args)
    monkeypatch.setattr(gbkfit_server.views.cut, 'grown_signal', counted)
    first = cubes_of(data=data, model=np.ones((9, 5, 6)))
    kept = first.items['spectra']['data']
    second = Cubes('tried', {'spectra': {
        'data': kept, 'model': cubes_of(model=data).items['spectra']['model']}})
    moments = dict(
        view='moments', kinds=['data', 'model'], maps=['moment0'], seed_snr=5)
    _, one = seen(first, **moments)
    _, two = seen(second, **moments)
    assert len(grown) == 1
    np.testing.assert_array_equal(one['data/moment0'], two['data/moment0'])
    assert not np.array_equal(one['model/moment0'], two['model/moment0'])
