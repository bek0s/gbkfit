"""
The radial profiles of the polar traits of density and dispersion: a
face-on thin disk has them at the radii of its pixels.
"""

import numpy as np
import pytest

from gbkfit.math.curves import BrokenExponential, CoreSersic, Ferrers


# The profiles at the radius r, of the parameters VALUES
PROFILES = dict(
    uniform=lambda r: 2 + 0 * r,
    exponential=lambda r: 2 * np.exp(-r / 3),
    gauss=lambda r: 2 * np.exp(-0.5 * (r / 3) ** 2),
    ggauss=lambda r: 2 * np.exp(-(r / 3) ** 1.5),
    lorentz=lambda r: 2 / (1 + (r / 3) ** 2),
    moffat=lambda r: 2 / (1 + (r / 3) ** 2) ** 1.5,
    sech2=lambda r: 2 / np.cosh(r / 3) ** 2,
    gauss_ring=lambda r: 2 * np.exp(-0.5 * ((r - 5) / 3) ** 2),
    broken_exponential=lambda r: 2 * np.exp(
        BrokenExponential(6, 2, 4, 0.5).log_value(r)),
    core_sersic=lambda r: 2 * np.exp(
        CoreSersic(9, 4, 4, 0, 1.5).log_value(r)),
    ferrers=lambda r: 2 * np.exp(Ferrers(7, 1.5).log_value(r)))

VALUES = dict(
    a=2.0, r=5.0, s=3.0, b=1.5, s1=6.0, s2=2.0, rb=4.0, w=0.5, re=9.0,
    n=4.0, g=0.0, rout=7.0)


def face_on_disk(driver, evaluate_cases, key, trait):
    """
    The image (key 'b') or the dispersion map (key 'd') of a face-on
    thin disk with a polar trait of the given type, and the radius of
    each pixel (pixels of 0.5, centred on the disk).
    """
    from gbkfit.model.components import traits
    parser = dict(b=traits.rpt_parser, d=traits.dpt_parser)[key]
    prefix = dict(b='rpt', d='dpt')[key]
    names = list(parser.load(dict(type=trait)).params_sm())
    density = dict(rptraits=dict(type=trait if key == 'b' else 'uniform'))
    kinematics = dict(
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type=trait if key == 'd' else 'uniform'))
    case = dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_spectra', size=[33, 33], step=[0.5, 0.5],
            spectral=dict(size=61, step=5, convention='relativistic')),
        galaxy=dict(components=[dict(
            type='line_thin_disk', loose=False, tilted=False,
            rnodes=list(range(0, 10)), **density, **kinematics)]))
    properties = dict(
        vsys=0, xpos=0, ypos=0, posa=0, incl=0, vpt_vt=0,
        rpt_a=1, dpt_a=10) | {f'{prefix}_{n}': VALUES[n] for n in names}
    _, extra = evaluate_cases([case], properties)
    output = dict(b='bdata', d='ddata')[key]
    data = extra.get(output, component='component0').data
    y, x = (np.indices((33, 33)) - 16) * 0.5
    return data.reshape(33, 33), np.hypot(x, y)


@pytest.mark.parametrize('key', ['b', 'd'])
@pytest.mark.parametrize('trait', list(PROFILES))
def test_polar_profiles(driver, evaluate_cases, key, trait):
    data, radius = face_on_disk(driver, evaluate_cases, key, trait)
    # Inside the last node, away from its edge
    inside = radius < 8.5
    np.testing.assert_allclose(
        data[inside], PROFILES[trait](radius[inside]), rtol=1e-5,
        atol=1e-7)


def map_component(ptraits):
    """A thin disk of the given density polar traits."""
    from gbkfit.model import component_parser
    return component_parser.load(dict(
        type='line_thin_disk', loose=False, tilted=False,
        rnodes=list(range(0, 10)), rptraits=ptraits,
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type='uniform')))


def map_values(interp, x, y):
    """
    The density of a map of 3 by 2 cells of 2 arcsec, of the densities
    1 to 6 row by row, of the given interpolation, at the points (x, y)
    of the plane of a face-on disk.
    """
    from gbkfit.driver import DriverHost
    disk = map_component(dict(
        type='map', size=[3, 2], step=2.0, interp=interp)).density_disk()
    params = dict(
        xpos=0, ypos=0, posa=0, incl=0, vsys=0, vpt_vt=0, dpt_a=1,
        rpt_a=np.arange(1.0, 7.0))
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return disk.plan(DriverHost(), 0, np.float64).evaluate_polar_traits(
        params, 'rpt', np.hypot(x, y), np.rad2deg(np.arctan2(y, x)))[0]


def test_map_is_its_cells():
    # Nearest: the density of each cell all over it (row by row, x along
    # the azimuth 0), and 0 beyond the grid (x within 3, y within 2)
    values = map_values(
        'nearest', [-2, 0, 2, -2, 0, 2, -2.9, 2.9, 3.5, 0],
        [-1, -1, -1, 1, 1, 1, -1.9, 1.9, 0, 2.5])
    np.testing.assert_array_equal(values, [1, 2, 3, 4, 5, 6, 1, 6, 0, 0])


def test_linear_map_is_bilinear_between_its_cells():
    # Linear: the density of each cell at its centre, bilinear between
    # the centres, and falling to 0 half a cell beyond the grid (x
    # within 4, y within 3)
    values = map_values(
        'linear', [-2, 0, 2, -2, 0, 2, -1, 0, 1, 3, 0, 4.5, 0],
        [-1, -1, -1, 1, 1, 1, -1, 0, 0, 1, 2, 0, 3.5])
    np.testing.assert_allclose(
        values,
        [1, 2, 3, 4, 5, 6, 1.5, 3.5, 4, 3, 2.5, 0, 0], atol=1e-12)


@pytest.mark.parametrize('interp', ['linear', 'nearest'])
def test_map_light_is_its_cells(driver, evaluate_cases, interp):
    # The light of a face-on map is sum(a) step^2 either way (its centre
    # a quarter of a pixel off theirs, so that no pixel is centred on
    # the edge of a cell)
    lit = 1.0 + (np.arange(24) * 7) % 5
    case = dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_spectra', size=[201, 201], step=[0.05, 0.05],
            spectral=dict(size=61, step=5, convention='relativistic')),
        galaxy=dict(components=[map_component(dict(
            type='map', size=[6, 4], step=1.0, interp=interp)).dump()]))
    properties = dict(
        vsys=0, xpos=0.0125, ypos=0.0125, posa=0, incl=0, vpt_vt=0,
        dpt_a=10, rpt_a=lit)
    _, extra = evaluate_cases([case], properties)
    image = extra.get('bdata', component='component0').data
    assert np.sum(image) * 0.05 ** 2 == pytest.approx(np.sum(lit), rel=1e-4)


@pytest.mark.parametrize('interp', ['linear', 'nearest'])
def test_linear_map_moves_smoothly(driver, evaluate_cases, interp):
    # A change of the position angle of 0.01 degrees moves the light of
    # an inclined map on the sky by at most ~1e-4 of its cells: that of
    # a linear map changes by about as much of its peak, and that of a
    # nearest one jumps by whole densities where a pixel crosses the
    # edge of a cell
    lit = 1.0 + (np.arange(24) * 7) % 5
    case = dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_spectra', size=[121, 121], step=[0.05, 0.05],
            spectral=dict(size=61, step=5, convention='relativistic')),
        galaxy=dict(components=[map_component(dict(
            type='map', size=[6, 4], step=1.0, interp=interp)).dump()]))
    images = []
    for posa in (30, 30.01):
        properties = dict(
            vsys=0, xpos=0, ypos=0, posa=posa, incl=60, vpt_vt=0,
            dpt_a=10, rpt_a=lit)
        _, extra = evaluate_cases([case], properties)
        images.append(extra.get('bdata', component='component0').data)
    change = np.max(np.abs(images[1] - images[0])) / np.max(images[0])
    if interp == 'linear':
        assert change < 3e-3
    else:
        assert change > 0.1


def test_map_lies_where_blobs_lie(driver, evaluate_cases):
    # Seen inclined, a map of one lit cell and a round blob at the
    # centre of that cell put their light at the same place on the sky
    # (the centroids of their images): the cell (4, 1) of a 6 by 4 map
    # of 1 arcsec has its centre at x = 1.5, y = -0.5 in the plane of
    # the disk
    x, y = 1.5, -0.5
    lit = np.zeros(24)
    lit[1 * 6 + 4] = 1
    cases = [
        (dict(type='map', size=[6, 4], step=1.0), dict(rpt_a=lit)),
        (dict(type='mixture_gauss', nblobs=1), dict(
            rpt_r=np.hypot(x, y), rpt_t=np.rad2deg(np.arctan2(y, x)), rpt_a=1,
            rpt_s=0.3, rpt_q=1, rpt_p=0))]
    yy, xx = (np.indices((121, 121)) - 60) * 0.05
    centroids = []
    for ptraits, values in cases:
        case = dict(
            driver=dict(type=driver.type()),
            observation=dict(
                type='pixel_spectra', size=[121, 121], step=[0.05, 0.05],
                spectral=dict(size=61, step=5, convention='relativistic')),
            galaxy=dict(components=[map_component(ptraits).dump()]))
        properties = dict(
            vsys=0, xpos=0, ypos=0, posa=30, incl=60, vpt_vt=0,
            dpt_a=10) | values
        _, extra = evaluate_cases([case], properties)
        image = extra.get('bdata', component='component0').data \
            .reshape(121, 121)
        centroids.append(
            np.array([np.sum(xx * image), np.sum(yy * image)])
            / np.sum(image))
    np.testing.assert_allclose(*centroids, atol=0.02)


@pytest.mark.parametrize('options, error, message', [
    (dict(size=[3], step=1.0), ValueError,
     "size: must be a list of 2 values"),
    (dict(size=[3, 0], step=1.0), ValueError,
     r"size: item \[1\] must be at least 1"),
    (dict(size=[3, 2.5], step=1.0), TypeError,
     r"size: item \[1\] must be of type"),
    (dict(size=[3, 2], step=0), ValueError,
     "step: must be greater than 0")])
def test_map_options_are_checked(options, error, message):
    from gbkfit.model.components import traits
    with pytest.raises(error, match=message):
        traits.RPTraitMap(**options)
