"""
Regression tests for the galaxies and their components: every kind of
observation of a galaxy (an image or a spectral cube, with or without a
depth axis), with every type of component, evaluated together with all
its extra outputs (e.g. the velocity field of each component). The cases
keep the names of the model types they replaced: intensity (an image),
kinematics (a spectral cube), 2d (a flat line of sight) and 3d (a grid
with a depth axis).

The references were made by the code itself, so these tests only catch
changes. Regenerate them (pytest --force-regen) after a deliberate
change of the models.
"""

import numpy as np
import pytest
from modelutils import split_case
from gbkfit.grid import Coords, Grid, GridData
from gbkfit.model import ContinuumTracer, View, galaxy_parser
from gbkfit.model.components.plan import PIXEL_CENTRES, SceneTarget
from gbkfit.model._opacity import opacity_cubes
from gbkfit.model.scenes import IMAGE_SPECTRAL_AXIS
from gbkfit.observation import Depth
from gbkfit.params import ParamModeOffsets


RNODES = list(range(0, 10, 2))


def smdisk(role, **options):
    """
    A smooth disk of a role (line, continuum or dust), thick if it has
    height traits.
    """
    shape = 'thick_disk' if 'rhtraits' in options else 'thin_disk'
    return dict(type=f'{role}_{shape}', rnodes=RNODES, **options)


def mcdisk(role, nclouds, seed=0, **options):
    """
    A thick disk of a number of clouds of a role (line, continuum or
    dust).
    """
    return dict(
        type=f'{role}_thick_disk', rnodes=RNODES,
        clouds=dict(type='fixed_count', nclouds=nclouds, seed=seed), **options)


# A galaxy seen by each kind of observation, and its parameter
# properties
CASES = dict(
    intensity_2d=(
        dict(
            observation=dict(type='pixel_brightness', size=[20, 16], rota=10),
            galaxy=dict(components=[
                smdisk(
                    'continuum', loose=True, tilted=True,
                    rptraits=[
                        dict(type='exponential'), dict(type='nw_uniform')],
                    sptraits=dict(type='azrange'))])),
        dict(
            xpos=[0.5, 0.1, 0.2, 0.3, 0.4], ypos=[-1, -1, -1.2, -1.4, -1.6],
            posa=[30, 32, 34, 36, 38], incl=[50, 52, 54, 56, 58],
            rpt_a=1, rpt_s=3, rpt2_a=[0.5, 0.4, 0.3, 0.2, 0.1],
            spt_p=45, spt_s=270)),
    kinematics_2d=(
        dict(
            observation=dict(
                type='pixel_spectra', size=[20, 16], step=[1, 1],
                spectral=dict(size=11, step=30, convention='relativistic')),
            galaxy=dict(components=[
                smdisk(
                    'line', name='disk1', loose=True, tilted=False,
                    rptraits=dict(type='gauss'),
                    vptraits=[
                        dict(type='arctan', direction='tan'),
                        dict(type='nw_uniform', direction='rad')],
                    dptraits=dict(type='uniform')),
                smdisk(
                    'line', name='disk2', loose=False, tilted=True,
                    rptraits=dict(type='exponential'),
                    vptraits=dict(type='tanh', direction='tan'),
                    dptraits=dict(type='nw_uniform'),
                    sptraits=dict(type='nw_azrange'))])),
        dict(
            disk1_vsys=[10, 5, 5, 5, 5], disk1_xpos=[0, 0.2, 0.4, 0.6, 0.8],
            disk1_ypos=[0] * 5, disk1_posa=30, disk1_incl=60,
            disk1_rpt_a=1, disk1_rpt_s=3, disk1_vpt_rt=2, disk1_vpt_vt=150,
            disk1_vpt2_vr=[0, 10, 20, 20, 10], disk1_dpt_a=25,
            disk2_vsys=0, disk2_xpos=1, disk2_ypos=-1,
            disk2_posa=[120, 122, 124, 126, 128],
            disk2_incl=[40, 45, 50, 55, 60],
            disk2_rpt_a=0.5, disk2_rpt_s=4, disk2_vpt_rt=3, disk2_vpt_vt=100,
            disk2_dpt_a=[40, 35, 30, 25, 20],
            disk2_spt_p=[0, 10, 20, 30, 40], disk2_spt_s=[300] * 5)),
    intensity_3d=(
        dict(
            observation=dict(type='pixel_brightness', size=[20, 16]),
            galaxy=dict(components=[
                smdisk(
                    'continuum', name='smooth', loose=False, tilted=True,
                    rptraits=dict(type='exponential'),
                    rhtraits=dict(type='sech2', zmax=8),
                    zptraits=dict(type='nw_uniform', zmax=1)),
                mcdisk(
                    'continuum', 50_000, name='clouds', loose=False,
                    tilted=False, seed=3, rptraits=dict(type='gauss'),
                    rhtraits=dict(type='exponential', zmax=8)),
                smdisk(
                    'dust', name='dust', loose=False, tilted=False,
                    rptraits=dict(type='exponential'),
                    rhtraits=dict(type='sech2', zmax=8)),
                mcdisk(
                    'dust', 2500, name='dust_clouds', loose=False,
                    tilted=False, rptraits=dict(type='gauss'),
                    rhtraits=dict(type='gauss', zmax=8))])),
        dict(
            smooth_xpos=0, smooth_ypos=0, smooth_posa=[30, 32, 34, 36, 38],
            smooth_incl=[60] * 5, smooth_rpt_a=1, smooth_rpt_s=3,
            smooth_rht_s=1, smooth_zpt_a=[0, 0.2, 0.4, 0.6, 0.8],
            clouds_xpos=1, clouds_ypos=1, clouds_posa=100, clouds_incl=30,
            clouds_rpt_a=2, clouds_rpt_s=2, clouds_rht_s=0.5,
            dust_xpos=0, dust_ypos=0, dust_posa=30, dust_incl=60,
            dust_rpt_a=0.05, dust_rpt_s=4, dust_rht_s=1,
            dust_clouds_xpos=1, dust_clouds_ypos=1, dust_clouds_posa=100,
            dust_clouds_incl=30, dust_clouds_rpt_a=0.1, dust_clouds_rpt_s=2,
            dust_clouds_rht_s=0.5)),
    kinematics_3d=(
        dict(
            observation=dict(
                type='pixel_spectra', size=[20, 16], step=[1, 1],
                spectral=dict(size=11, step=30, convention='relativistic')),
            depth=dict(extent=14 * 1.5, step=1.5),
            galaxy=dict(components=[
                smdisk(
                    'line', name='smooth', loose=True, tilted=True,
                    rptraits=dict(type='exponential'),
                    rhtraits=dict(type='sech2', zmax=8),
                    vptraits=dict(type='arctan', direction='tan'),
                    vhtraits=dict(type='one'),
                    dptraits=dict(type='uniform'),
                    zptraits=dict(type='nw_harmonic', order=1, zmax=1)),
                mcdisk(
                    'line', 28_000, name='clouds', loose=False,
                    tilted=False, rptraits=dict(type='exponential'),
                    rhtraits=dict(type='gauss', zmax=8),
                    vptraits=dict(type='tanh', direction='tan'),
                    dptraits=dict(type='gauss'),
                    sptraits=dict(type='azrange')),
                smdisk(
                    'dust', name='dust', loose=False, tilted=False,
                    rptraits=dict(type='exponential'),
                    rhtraits=dict(type='sech2', zmax=8))])),
        dict(
            smooth_vsys=[0, 5, 10, 15, 20],
            smooth_xpos=[0, 0.2, 0.4, 0.6, 0.8], smooth_ypos=[0] * 5,
            smooth_posa=[30, 32, 34, 36, 38], smooth_incl=[60, 61, 62, 63, 64],
            smooth_rpt_a=1, smooth_rpt_s=3, smooth_rht_s=1, smooth_vpt_rt=2,
            smooth_vpt_vt=150, smooth_dpt_a=25,
            smooth_zpt_a=[0, 0.2, 0.4, 0.6, 0.8],
            smooth_zpt_p=[0, 10, 20, 30, 40],
            clouds_vsys=-10, clouds_xpos=1, clouds_ypos=-1, clouds_posa=200,
            clouds_incl=45, clouds_rpt_a=0.5, clouds_rpt_s=3, clouds_rht_s=1,
            clouds_vpt_rt=3, clouds_vpt_vt=100, clouds_dpt_a=30,
            clouds_dpt_s=5, clouds_spt_p=90, clouds_spt_s=270,
            dust_xpos=0, dust_ypos=0, dust_posa=30, dust_incl=60,
            dust_rpt_a=0.05, dust_rpt_s=4, dust_rht_s=1)))

# The parameters of the cases given as offsets from their first element
MODES = dict(
    intensity_2d=dict(xpos=ParamModeOffsets()),
    kinematics_2d=dict(disk1_vsys=ParamModeOffsets()),
    intensity_3d=dict(smooth_posa=ParamModeOffsets()))


@pytest.mark.parametrize('name', CASES)
def test_model(driver, name, evaluate_cases, ndarrays_regression):
    case, properties = CASES[name]
    case = dict(case, driver=dict(type=driver.type()))
    data, extra = evaluate_cases([case], properties, MODES.get(name))
    # The extra outputs on a grid are compared by their data, named
    # after their ids and names
    # (e.g. 'observation0.galaxy0.disk1.vdata')
    outputs = {
        f'data_{key}': data_[key].data
        for data_ in data for key in data_} | {
        '.'.join([*x.ids.values(), x.name]):
            x.value.data if isinstance(x.value, GridData)
            else x.value
        for x in extra}
    # Every driver is compared with the outputs of the host (written
    # with --force-regen on the host). Each driver gives the same bits
    # every time, but the drivers round apart (e.g. the GPU fuses
    # multiplies and adds, and adds the light of the voxels of a spaxel
    # in another order); their float32 sums of many terms differ by
    # about 1e-5. The means weighted by the brightness
    # (velocities, dispersions) differ more where components of
    # opposite velocities share a voxel of little light: the drivers
    # round the positions of the clouds apart by about 1e-7 of a cell,
    # which moves the small shares of their linear deposit by about
    # 1e-4 of themselves, and the means then cancel
    means = ('vdata', 'vxdata', 'vydata', 'vzdata', 'ddata')
    tolerances = {
        key: dict(rtol=1e-4, atol=(1e-4 if key.endswith(means) else 1e-6)
                  * np.nanmax(np.abs(value)))
        for key, value in outputs.items()}
    ndarrays_regression.check(
        outputs, basename=f'test_model_{name}', tolerances=tolerances)


@pytest.mark.parametrize('name', CASES)
def test_galaxy_dump_and_load(driver, name, evaluate_cases):
    # A dumped galaxy loads back to the same galaxy (as the cases load
    # it)
    case, properties = CASES[name]
    case = dict(case, driver=dict(type=driver.type()))
    galaxy, _, _ = split_case(case)
    info = galaxy_parser.dump(galaxy_parser.load(galaxy))
    assert galaxy_parser.dump(galaxy_parser.load(info)) == info
    modes = MODES.get(name)
    data, _ = evaluate_cases([case], properties, modes)
    data_loaded, _ = evaluate_cases(
        [dict(case, galaxy=info)], properties, modes)
    # Thick disks on cuda differ by float32 rounding between runs
    for key, value in data[0].items():
        np.testing.assert_allclose(
            data_loaded[0][key].data, value.data,
            rtol=1e-4, atol=1e-6 * np.abs(value.data).max())


THICK_DISK = dict(components=smdisk(
    'continuum', loose=False, tilted=False,
    rptraits=dict(type='exponential'),
    rhtraits=dict(type='sech2', zmax=8)))


def image_plan(driver, galaxy, size):
    """
    The plan of an image of a galaxy (its first component) on a grid of
    the given size, with the depth axis of the legacy extent: that of
    the grid.
    """
    rpix = tuple(n / 2 - 0.5 for n in size)
    grid = Grid(size, Coords((1, 1), rpix, (0, 0), 0), None)
    return galaxy.plan(
        SceneTarget(
            driver, grid, IMAGE_SPECTRAL_AXIS, np.float32,
            View(False, ContinuumTracer()), None, None), (0,),
        opacity_cubes(
            [galaxy], [(0,)], View(False, ContinuumTracer()), np.float32)[0],
        Depth(extent='legacy').axis(grid, 0))


def evaluate_image(driver, plan, size, params):
    image = driver.mem_alloc_d(size[::-1], np.float32)
    driver.mem_fill(image, 0)
    plan.evaluate(params, {}, dict(image=image), PIXEL_CENTRES, None)
    return driver.mem_copy_d2h(image)


def test_the_depth_axis_follows_each_grid(driver):
    # Without a configured extent, the depth axis is that of the x and y
    # axes of the grid. An edge-on thick disk is cut off by a depth axis
    # that is too short, so a galaxy evaluated on a small grid and then
    # on a large one must give the same as one evaluated on the large
    # one only.
    params = dict(xpos=0, ypos=0, posa=0, incl=90, rpt_a=1, rpt_s=4, rht_s=3)
    galaxy = galaxy_parser.load(THICK_DISK)
    evaluate_image(driver, image_plan(driver, galaxy, (6, 6)), (6, 6), params)
    np.testing.assert_allclose(
        evaluate_image(
            driver, image_plan(driver, galaxy, (32, 32)), (32, 32), params),
        evaluate_image(
            driver, image_plan(driver, galaxy_parser.load(THICK_DISK),
                               (32, 32)), (32, 32), params),
        rtol=1e-5)


def test_one_galaxy_serves_several_grids(driver):
    # A galaxy is a description: each plan owns the memory of its own
    # grid, so plans of one galaxy on different grids, evaluated in
    # turn, give what separate galaxies give
    params = dict(xpos=0, ypos=0, posa=30, incl=60, rpt_a=1, rpt_s=4, rht_s=1)
    shared = galaxy_parser.load(THICK_DISK)
    small = image_plan(driver, shared, (12, 12))
    large = image_plan(driver, shared, (32, 32))
    results = [
        evaluate_image(driver, small, (12, 12), params),
        evaluate_image(driver, large, (32, 32), params),
        evaluate_image(driver, small, (12, 12), params)]
    alone = [
        evaluate_image(
            driver, image_plan(driver, galaxy_parser.load(THICK_DISK), size),
            size, params)
        for size in ((12, 12), (32, 32))]
    np.testing.assert_allclose(results[0], alone[0], rtol=1e-5)
    np.testing.assert_allclose(results[1], alone[1], rtol=1e-5)
    np.testing.assert_allclose(results[2], results[0], rtol=1e-5)
