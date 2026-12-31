"""
Tests for the components with opacity (dust): they absorb the light of
the components behind them along the line of sight.
"""


import gbkfit.model
import gbkfit.params
import numpy as np
import pytest
from modelutils import group_plan


DISK = dict(loose=False, tilted=False, rnodes=list(range(0, 12)))

# The density of a thick exponential disk
THICK_DENSITY = dict(
    rptraits=dict(type='exponential'), rhtraits=dict(type='sech2', zmax=8))

# Thick disks of lines, of a continuum and of dust
LINE_THICK_DISK = dict(DISK, type='line_thick_disk', **THICK_DENSITY)
CONTINUUM_THICK_DISK = dict(
    DISK, type='continuum_thick_disk', **THICK_DENSITY)
DUST_THICK_DISK = dict(DISK, type='dust_thick_disk', **THICK_DENSITY)

PROPERTIES = dict(
    gas_vsys=0, gas_xpos=0, gas_ypos=0, gas_posa=30, gas_incl=60,
    gas_rpt_a=1, gas_rpt_s=4, gas_rht_s=1, gas_vpt_rt=2, gas_vpt_vt=150,
    gas_dpt_a=20,
    dust_xpos=0, dust_ypos=0, dust_posa=30, dust_incl=60,
    dust_rpt_s=4, dust_rht_s=1)


def spectral_cube_case(driver, with_opacity):
    """
    A spectral cube, on a grid, of a galaxy of a thick disk of gas, and
    if with_opacity, of a thick disk of dust.
    """
    components = [dict(
        LINE_THICK_DISK, name='gas',
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))]
    if with_opacity:
        components.append(dict(DUST_THICK_DISK, name='dust'))
    return dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_spectra', size=[32, 32], step=[1, 1],
            spectral=dict(size=41, step=10, convention='relativistic')),
        galaxy=dict(components=components))


def evaluate(driver, with_opacity, opacity, times=1):
    """Evaluate a thick disk (with or without dust) several times."""
    plan = group_plan([spectral_cube_case(driver, with_opacity)])
    properties = dict(PROPERTIES, dust_rpt_a=opacity)
    if not with_opacity:
        properties = {
            k: v for k, v in properties.items() if not k.startswith('dust_')}
    params = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(), properties)
    values = params.evaluate()
    return [
        plan.model_h(values)[0]['spectra'].data
        for _ in range(times)]


def assert_same_model(actual, desired):
    """
    Compare two model cubes to float32 precision: a model with and one
    without opacity are evaluated by different code, which rounds
    apart.
    """
    np.testing.assert_allclose(
        actual, desired, rtol=1e-5, atol=1e-6 * np.abs(desired).max())


def test_zero_opacity_has_no_effect(driver):
    without, = evaluate(driver, with_opacity=False, opacity=0)
    with_zero, = evaluate(driver, with_opacity=True, opacity=0)
    assert_same_model(with_zero, without)


def test_opacity_absorbs_flux(driver):
    without, = evaluate(driver, with_opacity=False, opacity=0)
    absorbed, = evaluate(driver, with_opacity=True, opacity=0.05)
    assert absorbed.sum() < 0.99 * without.sum()


def test_opacity_does_not_accumulate(driver):
    first, second = evaluate(
        driver, with_opacity=True, opacity=0.05, times=2)
    np.testing.assert_array_equal(second, first)


def face_on_optical_depth(
        driver, evaluate_cases, disk_type,
        ptraits=(dict(type='exponential'),),
        dust_properties=dict(dust_rpt_a=0.5, dust_rpt_s=4, dust_rht_s=1)):
    """
    The optical depth of each line of sight through a face-on disk of
    dust of the given type and density polar traits (each with a sech2
    height trait, and their properties): the sum of the opacity cube
    along the depth axis.
    """
    dust = dict(
        DISK, type='dust_thick_disk', name='dust',
        rptraits=list(ptraits),
        rhtraits=[dict(type='sech2', zmax=8)] * len(ptraits))
    if disk_type == 'clouds':
        dust['clouds'] = dict(type='fixed_count', nclouds=500_000)
    stars = dict(CONTINUUM_THICK_DISK, name='stars')
    case = dict(
        driver=dict(type=driver.type()),
        observation=dict(type='pixel_brightness', size=[24, 24]),
        depth=dict(extent=40 * 0.25, step=0.25),
        galaxy=dict(components=[stars, dust]))
    properties = dict(
        stars_xpos=0, stars_ypos=0, stars_posa=0, stars_incl=0,
        stars_rpt_a=1, stars_rpt_s=4, stars_rht_s=1,
        dust_xpos=0, dust_ypos=0, dust_posa=0, dust_incl=0,
        **dust_properties)
    _, extra = evaluate_cases([case], properties)
    return extra.get('odata', component='dust').data.sum(axis=0)


def test_dust_density_gives_the_face_on_optical_depth(
        driver, evaluate_cases):
    # The polar trait is the optical depth of the disk seen face-on, and
    # the height trait distributes it along z (it integrates to 1), in
    # both types of disk
    y, x = np.indices((24, 24)) - 11.5
    radius = np.hypot(x, y)
    expected = 0.5 * np.exp(-radius / 4)
    inside = radius < 10
    smdisk = face_on_optical_depth(driver, evaluate_cases, 'smooth')
    np.testing.assert_allclose(smdisk[inside], expected[inside], rtol=1e-2)
    # The clouds of the Monte Carlo disk add up to the same optical
    # depth
    mcdisk = face_on_optical_depth(driver, evaluate_cases, 'clouds')
    np.testing.assert_allclose(
        mcdisk[inside].sum(), smdisk[inside].sum(), rtol=1e-2)


def test_monte_carlo_opacity_mixtures(driver, evaluate_cases):
    # A mixture of blobs and an exponential profile: the clouds of the
    # Monte Carlo disk add up to the optical depth of the smooth disk
    ptraits = (dict(type='mixture_gauss', nblobs=1), dict(type='exponential'))
    properties = dict(
        dust_rpt_r=[3.0], dust_rpt_t=[0.0], dust_rpt_a=[0.5],
        dust_rpt_s=[2.0], dust_rpt_q=[1.0], dust_rpt_p=[0.0],
        dust_rpt2_a=0.2, dust_rpt2_s=3.0, dust_rht_s=1, dust_rht2_s=1)
    smdisk, mcdisk = (
        face_on_optical_depth(
            driver, evaluate_cases, disk_type, ptraits, properties)
        for disk_type in ('smooth', 'clouds'))
    np.testing.assert_allclose(mcdisk.sum(), smdisk.sum(), rtol=1e-2)


def test_the_near_side_is_where_outflows_approach(driver, evaluate_cases):
    # A thick disk with an outflow and a thin layer of absorbers at its
    # midplane. Along the lines of sight of the near half of the disk,
    # its light behind the absorbers comes from closer to the centre (it
    # is brighter) than in the far half: the near half is the more
    # absorbed. Its outflow approaches the viewer (negative velocities).
    nodes = list(range(0, 16, 2))
    gas = dict(
        LINE_THICK_DISK, name='gas', rnodes=nodes,
        vptraits=dict(type='nw_uniform', direction='rad'),
        dptraits=dict(type='uniform'))
    properties = dict(
        gas_vsys=0, gas_xpos=0, gas_ypos=0, gas_posa=0, gas_incl=60,
        gas_rpt_a=1, gas_rpt_s=4, gas_rht_s=1,
        gas_vpt_vr=[50.0] * len(nodes), gas_dpt_a=20)

    def evaluate(components, properties):
        case = dict(
            driver=dict(type=driver.type()),
            observation=dict(
                type='pixel_spectra', size=[32, 32], step=[1, 1],
                spectral=dict(size=41, step=10, convention='relativistic')),
            galaxy=dict(components=components))
        data, _ = evaluate_cases([case], properties)
        return data[0]['spectra'].data
    clear = evaluate([gas], properties)
    dusty = evaluate(
        [gas, dict(DUST_THICK_DISK, name='dust', rnodes=nodes)],
        properties | dict(
            dust_xpos=0, dust_ypos=0, dust_posa=0, dust_incl=60,
            dust_rpt_a=2.0, dust_rpt_s=4, dust_rht_s=0.2))
    # The halves of the disk on either side of its major axis (x = 0)
    halves = (slice(4, 14), slice(18, 28))
    velocity = np.arange(-20, 21) * 10.0
    transmitted = [dusty[:, :, h].sum() / clear[:, :, h].sum() for h in halves]
    mean_velocity = [
        np.sum(velocity[:, None, None] * clear[:, :, h]) / clear[:, :, h].sum()
        for h in halves]
    near, far = np.argsort(transmitted)
    assert mean_velocity[near] < 0 < mean_velocity[far]


def image_and_optical_depth(driver, evaluate_cases, opacity, depth_step):
    """
    The image of an inclined thick disk whose dust has the same
    distribution as its light, with the given face-on optical depth at
    the centre, on a depth axis of the given step. Also return the
    optical depth of each line of sight (the sum of the opacity cube
    along the depth axis).
    """
    density = dict(rptraits=dict(type='gauss'))
    case = dict(
        driver=dict(type=driver.type()),
        observation=dict(type='pixel_brightness', size=[32, 32]),
        depth=dict(extent=24.0, step=depth_step),
        galaxy=dict(components=[
            dict(CONTINUUM_THICK_DISK, name='stars', **density),
            dict(DUST_THICK_DISK, name='dust', **density)]))
    properties = dict(
        stars_xpos=0, stars_ypos=0, stars_posa=30, stars_incl=60,
        stars_rpt_a=1, stars_rpt_s=4, stars_rht_s=1,
        dust_xpos=0, dust_ypos=0, dust_posa=30, dust_incl=60,
        dust_rpt_a=opacity, dust_rpt_s=4, dust_rht_s=1)
    data, extra = evaluate_cases([case], properties)
    tau = extra.get('odata', component='dust').data.sum(axis=0)
    return data[0]['brightness'].data, tau


@pytest.mark.parametrize('depth_step', [0.25, 1, 2])
def test_mixed_absorbers_let_through_the_exact_fraction(
        driver, evaluate_cases, depth_step):
    # When the absorbers have the same distribution as the emitters, a
    # line of sight of optical depth tau lets through (1 - exp(-tau)) /
    # tau of its light, whatever the size of the voxels
    clear, _ = image_and_optical_depth(
        driver, evaluate_cases, 0, depth_step)
    dimmed, tau = image_and_optical_depth(
        driver, evaluate_cases, 2, depth_step)
    assert tau.max() > 2
    visible = clear > 1e-3 * clear.max()
    np.testing.assert_allclose(
        dimmed[visible] / clear[visible],
        -np.expm1(-tau[visible]) / tau[visible], rtol=1e-4)


THIN_DENSITY = dict(rptraits=dict(type='exponential'))

# Thin disks of lines and of a continuum
LINE_THIN_DISK = dict(DISK, type='line_thin_disk', **THIN_DENSITY)
CONTINUUM_THIN_DISK = dict(DISK, type='continuum_thin_disk', **THIN_DENSITY)

THIN_GAS = dict(
    LINE_THIN_DISK, name='gas',
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'))

THIN_GAS_PROPERTIES = dict(
    gas_vsys=0, gas_xpos=0, gas_ypos=0, gas_posa=30, gas_incl=60,
    gas_rpt_a=1, gas_rpt_s=4, gas_vpt_rt=2, gas_vpt_vt=150, gas_dpt_a=20)


FLAT_OBSERVABLES = [
    (dict(type='pixel_brightness', size=[32, 32]), 'brightness'),
    (dict(
        type='pixel_spectra', size=[32, 32], step=[1, 1],
        spectral=dict(size=41, step=10, convention='relativistic')),
     'spectra')]


@pytest.mark.parametrize('observable, key', FLAT_OBSERVABLES)
def test_a_depth_axis_sees_a_thin_disk_as_the_sky_does(
        driver, evaluate_cases, force_evaluation, observable, key):
    # Without dust, the depth of the plane of the disk changes nothing:
    # a thin disk is seen on the plane of the sky, which gives what a
    # depth axis would
    component = THIN_GAS if key == 'spectra' else dict(
        CONTINUUM_THIN_DISK, name='gas')
    assert_a_depth_axis_changes_nothing(
        driver, evaluate_cases, force_evaluation, observable, key, component,
        THIN_GAS_PROPERTIES)


@pytest.mark.parametrize('observable, key', FLAT_OBSERVABLES)
def test_a_depth_axis_sees_a_thin_bar_as_the_sky_does(
        driver, evaluate_cases, force_evaluation, observable, key):
    # Within its rmax, which holds all its light
    component = dict(
        type='continuum_thin_bar', name='gas', profile=dict(type='ferrers'),
        rmax=12, shape=dict(type='boxy'))
    if key == 'spectra':
        component |= dict(
            type='line_thin_bar',
            vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'))
    assert_a_depth_axis_changes_nothing(
        driver, evaluate_cases, force_evaluation, observable, key, component,
        dict(gas_vsys=0, gas_xpos=0.5, gas_ypos=0, gas_posa=30, gas_incl=60,
             gas_azim=40, gas_i0=1, gas_rout=9, gas_b=2, gas_p=0.5, gas_c0=1,
             gas_omega=10, gas_vpt_rt=2, gas_vpt_vt=150, gas_dpt_a=20))


def assert_a_depth_axis_changes_nothing(
        driver, evaluate_cases, force_evaluation, observable, key, component,
        values):
    """
    Check that a thin component without dust is the same on the plane of
    the sky and on a depth axis, bit for bit. values has those of its
    kinematics too, which an image has not.
    """
    properties = {
        name: value for name, value in values.items() if key == 'spectra'
        or not name.startswith(('gas_v', 'gas_d', 'gas_omega'))}
    models = []
    for evaluation in ('plane', 'depth'):
        force_evaluation(evaluation)
        models.append(evaluate_cases([dict(
            driver=dict(type=driver.type()), observation=observable,
            galaxy=dict(components=[component]))], properties)[0][0])
    np.testing.assert_array_equal(models[1][key].data, models[0][key].data)


def face_on_dust_case(driver, components):
    """
    An image of a galaxy of the given components and a face-on thick
    disk of dust, symmetric about the plane of the sky, on a depth axis
    of an even number of voxels (that plane is between two of them).
    """
    dust = dict(DUST_THICK_DISK, name='dust')
    return dict(
        driver=dict(type=driver.type()),
        observation=dict(type='pixel_brightness', size=[24, 24]),
        depth=dict(extent=40 * 0.25, step=0.25),
        galaxy=dict(components=list(components) + [dust]))


FACE_ON_DUST = dict(
    dust_xpos=0, dust_ypos=0, dust_posa=0, dust_incl=0,
    dust_rpt_a=0.5, dust_rpt_s=4, dust_rht_s=1)


@pytest.mark.parametrize('stars, properties', [
    (CONTINUUM_THIN_DISK, dict(stars_rpt_a=1, stars_rpt_s=4)),
    (dict(type='continuum_thin_bar', profile=dict(type='ferrers'), rmax=12),
     dict(stars_i0=1, stars_rout=10, stars_b=2, stars_p=0.5, stars_azim=30))],
    ids=['disk', 'bar'])
def test_dust_dims_a_thin_component_in_front_of_its_plane(
        driver, evaluate_cases, stars, properties):
    # The light of a face-on one in the middle of the dust crosses half
    # of it
    stars = dict(stars, name='stars')
    properties = properties | dict(
        stars_xpos=0, stars_ypos=0, stars_posa=0, stars_incl=0)
    clear, _ = evaluate_cases(
        [face_on_dust_case(driver, [stars])],
        properties | FACE_ON_DUST | dict(dust_rpt_a=0))
    dimmed, extra = evaluate_cases(
        [face_on_dust_case(driver, [stars])], properties | FACE_ON_DUST)
    tau = extra.get('odata', component='dust').data.sum(axis=0)
    clear, dimmed = (data[0]['brightness'].data for data in (clear, dimmed))
    visible = clear > 1e-3 * clear.max()
    assert tau[visible].max() > 0.4
    np.testing.assert_allclose(
        dimmed[visible] / clear[visible], np.exp(-tau[visible] / 2),
        rtol=1e-5)


@pytest.mark.parametrize('depth, fraction', [
    (None, 0.5), (-100, 0), (0, 0.5), (100, 1)])
def test_dust_dims_a_point_in_front_of_its_depth(
        driver, evaluate_cases, depth, fraction):
    # A point at the centre of a pixel, by default in the plane of the
    # centre of its galaxy (in the middle of the dust), or at a depth in
    # front of the dust, in it, or behind it: it crosses that fraction
    # of the optical depth of its line of sight
    nucleus = dict(type='continuum_point', name='nucleus')
    properties = dict(nucleus_xpos=0.5, nucleus_ypos=0.5, nucleus_flux=1)
    if depth is not None:
        nucleus['depth'] = True
        properties['nucleus_depth'] = depth
    data, extra = evaluate_cases(
        [face_on_dust_case(driver, [nucleus])], properties | FACE_ON_DUST)
    tau = extra.get('odata', component='dust').data.sum(axis=0)[12, 12]
    assert data[0]['brightness'].data[12, 12] == pytest.approx(
        np.exp(-fraction * tau), rel=1e-5)
    # Its maps: its light, and its light after the opacity (on the depth
    # axis; off it, it is in none of its voxels)
    light, dimmed = (
        extra.get(name, component='nucleus').data.sum(axis=0)[12, 12]
        for name in ('bdata', 'obdata'))
    on_axis = depth in (None, 0)
    assert light == pytest.approx(1 if on_axis else 0)
    assert dimmed == pytest.approx(
        np.exp(-fraction * tau) if on_axis else 0, rel=1e-5)


# Extinction laws whose ratios differ much between halpha (6564.61 A)
# and nii6583 (6585.27 A): 1.031 and 0.721 (A), 1.469 and 1.779 (B)
TABLE_A = dict(type='table', wavelengths=[0.65, 0.66], ratios=[2.0, 0.5])
TABLE_B = dict(type='table', wavelengths=[0.65, 0.66], ratios=[0.5, 2.0])
RATIOS = {
    'A': dict(halpha=2 - 1.5 * 0.6461, nii6583=2 - 1.5 * 0.8527),
    'B': dict(halpha=0.5 + 1.5 * 0.6461, nii6583=0.5 + 1.5 * 0.8527)}

# The channels of each line (km/s; nii6583 is at 943.5 km/s)
LINE_WINDOWS = dict(halpha=(-300, 300), nii6583=(643, 1243))


def lines_in_dust(driver, evaluate_cases, emitter, laws, lines, opacity):
    """
    The spectral cube of halpha and nii6583 of a face-on thin disk or a
    point (emitter) in the middle of face-on disks of dust, one of each
    of the given laws, of the given face-on optical depth at V at the
    centre, seen in the given lines. Also return the optical depth at V
    of each disk of dust along each line of sight.
    """
    emission = ['halpha', 'nii6583']
    if emitter == 'disk':
        gas = dict(
            LINE_THIN_DISK, name='gas', lines=emission,
            vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'))
        properties = dict(
            gas_vsys=0, gas_xpos=0, gas_ypos=0, gas_posa=0, gas_incl=0,
            gas_rpt_a=1, gas_rpt_s=4, gas_vpt_rt=2, gas_vpt_vt=150,
            gas_dpt_a=20)
    else:
        gas = dict(
            type='line_point', name='gas', lines=emission,
            kinematics=dict(type='gauss'))
        properties = dict(
            gas_xpos=0.5, gas_ypos=0.5, gas_flux=1, gas_vsys=0, gas_disp=20)
    properties['gas_nii6583_ratio'] = 1
    dusts = [
        dict(DUST_THICK_DISK, name=f'dust{i}', law=law)
        for i, law in enumerate(laws)]
    for i in range(len(laws)):
        properties |= {
            f'dust{i}_{key.removeprefix("dust_")}': value
            for key, value in FACE_ON_DUST.items()}
        properties[f'dust{i}_rpt_a'] = opacity
    case = dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_spectra', size=[24, 24], step=[1, 1], rval=[0, 0],
            spectral=dict(
                size=81, step=25, rval=500, rest='6564.61 Angstrom')),
        depth=dict(extent=40 * 0.25, step=0.25),
        galaxy=dict(components=[gas] + dusts),
        **({} if lines is None
           else dict(tracer=dict(type='lines', lines=lines))))
    data, extra = evaluate_cases([case], properties)
    taus = [
        extra.get('odata', component=f'dust{i}').data.sum(axis=0)
        for i in range(len(laws))]
    return data[0]['spectra'].data, taus


def line_flux(cube, line):
    """The flux of a line in each spaxel: the sum of its channels."""
    velocity = 500 + (np.arange(81) - 40) * 25
    low, high = LINE_WINDOWS[line]
    return cube[(velocity > low) & (velocity < high)].sum(axis=0)


@pytest.mark.parametrize('emitter', ['disk', 'point'])
@pytest.mark.parametrize('laws, lines', [
    (('A',), None),
    # Two laws: a cube of opacity for each, or one for one wavelength
    (('A', 'B'), None),
    (('A', 'B'), ['halpha'])])
def test_dust_dims_each_line_by_its_law(
        driver, evaluate_cases, emitter, laws, lines):
    # The light of each line crosses half of the dust, whose optical
    # depth at the line is that at V times the ratio of its law there
    tables = dict(A=TABLE_A, B=TABLE_B)
    args = (
        driver, evaluate_cases, emitter, [tables[law] for law in laws],
        lines)
    clear, _ = lines_in_dust(*args, opacity=0)
    dimmed, taus = lines_in_dust(*args, opacity=0.5)
    for line in lines or ['halpha', 'nii6583']:
        tau = sum(RATIOS[law][line] * tau for law, tau in zip(laws, taus))
        flux = line_flux(clear, line)
        visible = flux > 1e-3 * flux.max()
        np.testing.assert_allclose(
            line_flux(dimmed, line)[visible] / flux[visible],
            np.exp(-tau[visible] / 2), rtol=1e-4)


def test_dust_of_a_law_needs_named_lines(driver):
    case = spectral_cube_case(driver, with_opacity=True)
    case['galaxy']['components'][1]['law'] = dict(type='ccm')
    with pytest.raises(ValueError, match="must name its lines"):
        group_plan([case])


# The law of Cardelli et al.
CCM = dict(type='ccm')


def dusty_galaxy(gas, laws=(CCM,), **options):
    """
    A galaxy of the given disk of gas and of a disk of dust of each of
    the given extinction laws.
    """
    dust = [dict(DUST_THICK_DISK, name=f'dust{i}', law=law)
            for i, law in enumerate(laws)]
    return gbkfit.model.galaxy_parser.load(
        dict(components=[gas] + dust) | options)


def test_dust_reads_its_law_in_its_frame():
    # At the wavelength of the light in the frame of the dust, at rest
    # in its galaxy (at 1 + z; dust has no systemic velocity): of the
    # band of an image, the band over 1 + z; of a line, its rest
    # wavelength times D(vsys of the gas), the law at its rest
    # wavelength at vsys 0
    from gbkfit.grid import doppler
    from gbkfit.model._opacity import opacity_cubes
    band = gbkfit.model.Band('r', '6166 Angstrom')
    galaxy = dusty_galaxy(
        dict(CONTINUUM_THIN_DISK, name='gas'), redshift=0.1)
    law = galaxy.components()[1].opacity().law()
    cubes = opacity_cubes(
        [galaxy], [[0]],
        gbkfit.model.View(False, gbkfit.model.ContinuumTracer(band)),
        np.float64)[0]
    cubes.model.update([{}])
    np.testing.assert_allclose(cubes.ratios[0], [[law.ratio(
        band.wavelength().to_value('um') / 1.1)]], rtol=1e-12)
    galaxy = dusty_galaxy(dict(THIN_GAS, lines=['halpha']))
    cubes = opacity_cubes(
        [galaxy], [[0]],
        gbkfit.model.View(True, gbkfit.model.LinesTracer(['halpha'])),
        np.float64)[0]
    rest = 0.656461
    for gas in (0, 3000):
        cubes.model.update([dict(gas_vsys=gas)])
        np.testing.assert_allclose(cubes.ratios[0], [[law.ratio(
            rest * doppler(gas))]], rtol=1e-6)


def test_dust_of_each_law_and_redshift_is_a_kind():
    # Several wavelengths: a cube of each kind of dust, at most 4; dust
    # has no systemic velocity, so a law is of one kind in each galaxy,
    # and of several in galaxies of several redshifts
    from gbkfit.model._opacity import opacity_cubes
    gas = dict(THIN_GAS, lines=['halpha', 'nii6583'])
    view = gbkfit.model.View(True, gbkfit.model.LinesTracer())

    def ncubes(galaxies):
        cubes = opacity_cubes(
            galaxies, [[0]] * len(galaxies), view, np.float64)
        return cubes[0].ncubes
    assert ncubes([dusty_galaxy(gas, laws=[CCM, CCM])]) == 1
    assert ncubes([dusty_galaxy(gas, laws=[CCM, dict(CCM, rv=4)])]) == 2
    assert ncubes([
        dusty_galaxy(gas, redshift=z) for z in (0.01, 0.02)]) == 2
    with pytest.raises(ValueError, match="at most 4 kinds"):
        ncubes([dusty_galaxy(
            gas, laws=[dict(CCM, rv=rv) for rv in (2, 3, 4, 5, 6)])])
