"""
Compare the code with the reference values of the member cases
(see tests/data/members/make_members.py): one small model for each
member of each family of the catalogue that makes models, on each
driver. A change that must not change a model must pass them as they
are; one that changes the model of a member on purpose makes its values
again (make_members.py values FAMILY), which its commit says.

Two checks keep the cases honest: every member of the catalogue is
checked by a member case or a golden case (tests/data/golden), or its
family or itself is listed with the tests that check it instead; and the
members of a family give models of their own (a case whose member does
not show in its model checks nothing).
"""

import importlib.util
import itertools
import json
import pathlib

import pytest


DATA = pathlib.Path(__file__).parents[1] / 'data'
TESTS = pathlib.Path(__file__).parents[1]


def _load(path: pathlib.Path):
    """Import a module of the data of the tests (not in a package)."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_members = _load(DATA / 'members' / 'make_members.py')
make_golden = make_members.make_golden

CASES = make_members.cases()

# The families whose members make no model (they fit, run, draw or
# weigh one), and the tests that check their members instead
OTHER_FAMILIES = {
    'fitter': ('unit/test_fitting.py', 'unit/test_fitter_dnest4.py',
               'tasks/test_fit.py'),
    'bootstrap_scheme': ('tasks/test_fit.py', 'unit/test_resampling.py'),
    'workers': ('unit/test_parallel.py',),
    'driver': ('conftest.py',),
    'prior': ('unit/test_params.py', 'unit/test_paramspace.py'),
    'joint_prior': ('unit/test_joint_priors.py',),
    'param_mode': ('unit/test_paramspace.py',),
    'pdesc': ('unit/test_paramspace.py',),
    'solve': (
        'evaluation/test_solved_light.py', 'evaluation/test_flux_scales.py'),
    'likelihood': ('evaluation/test_golden.py', 'unit/test_objective.py'),
    'noise': ('unit/test_noise.py', 'evaluation/test_mocks.py'),
    # The kinds of observation and of data, their regions, slits and
    # lenses, are checked end to end by the golden cases, and alone by
    # these
    'observation': ('evaluation/test_golden.py',),
    'dataset': ('evaluation/test_golden.py', 'unit/test_dataset.py'),
    'regions': ('unit/test_regions.py',),
    'aperture': ('unit/test_regions.py',),
    'slit_mask': ('evaluation/test_slitless_spectra.py',),
    'trace': ('evaluation/test_slitless_spectra.py',),
    'lens_piece': ('lensing/test_pieces.py',),
}

# Pairs of members of a family whose models are the same by design
SAME_BY_DESIGN = {
    frozenset({'component.continuum_jeans_spheroid',
               'component.line_jeans_spheroid'}):
        "the cube of the LOSVD of stars is that of a line of their "
        "kinematics",
    frozenset({'tracer.lines', 'tracer.losvd'}):
        "the cube of the LOSVD of stars is that of a line of their "
        "kinematics",
}


@pytest.mark.parametrize('name', sorted(CASES))
def test_member(name, driver):
    case = CASES[name]
    reference = make_members.reference(case, driver.type())
    assert reference is not None, (
        f"{name} has no reference values: make them "
        f"(make_members.py values {case.family})")
    actual = make_members.values(case, driver.type())
    problems = make_golden.compare(
        actual, reference, make_members.tolerance(case, driver.type()))
    assert not problems, f"{name} on {driver.type()}:\n" + '\n'.join(
        problems[:20])


# How far apart the models of two members of a family must be (in the
# terms of make_golden.compare): twice the tolerance of the host, the
# driver of the references, so that a change that turned a member into
# another fails its case
DISTINCT = 2 * make_golden.TOLERANCES[('float32', 'host')]


def test_the_members_of_a_family_give_models_of_their_own():
    # By their references (which test_member checks the models against):
    # two members of a family whose models a case cannot tell apart mean
    # a case whose member does not show, e.g. a trait at the values at
    # which it is another (ggauss with b = 1 is the exponential)
    same = []
    for family in sorted({case.family for case in CASES.values()}):
        with open(make_members.reference_file(family), encoding='utf-8') as f:
            stored = json.load(f)
        members = [c for c in CASES.values() if c.family == family]
        for a, b in itertools.combinations(members, 2):
            if frozenset({a.name, b.name}) in SAME_BY_DESIGN:
                continue
            if not make_golden.compare(
                    stored[a.member], stored[b.member], DISTINCT):
                same.append(f"{a.name} and {b.name}")
    assert not same, (
        "members with the same models (give their cases values that show "
        "them; see make_members.PARAMS): " + '; '.join(same))


def test_every_member_is_checked(monkeypatch):
    # A member is checked by its member case, by a golden case whose
    # configuration has it (as every class that a configuration names by
    # its type is loaded through its family's parser), or by the tests
    # named for its family (OTHER_FAMILIES) or for itself (NO_CASE)
    import gbkfit
    from gbkfit.config import FORMAT_VERSION
    from gbkfit.config import TypedParser, member_of
    from gbkfit.setup import read_config
    named = set()
    registered_class = TypedParser.registered_class

    def spy(self, type_):
        cls = registered_class(self, type_)
        if (found := member_of(cls)) is not None:
            named.add(f'{found[0].name}.{found[1].type}')
        return cls

    monkeypatch.setattr(TypedParser, 'registered_class', spy)
    golden = DATA / 'golden'
    for folder in sorted(p for p in golden.iterdir()
                         if (p / 'config.yaml').exists()):
        file = read_config(str(folder / 'config.yaml'))
        gbkfit.describe(dict(
            file.config, version=FORMAT_VERSION, root=str(file.root)))
    unchecked = []
    for family, members in gbkfit.catalogue().items():
        if family in OTHER_FAMILIES:
            continue
        for item in members.members:
            name = f'{family}.{item.type}'
            if name not in CASES and name not in named \
                    and name not in make_members.NO_CASE:
                unchecked.append(name)
    assert not unchecked, (
        "members that no case checks (add a slot or an entry of "
        "make_members.py): " + ', '.join(unchecked))
    # The members said to be checked elsewhere are: by a golden case,
    # or by tests that exist
    for name, reason in make_members.NO_CASE.items():
        files = [w for w in reason.split() if w.startswith('tests/')]
        assert name in named or (
            files and all((TESTS.parent / f).exists() for f in files)), (
            f"{name}: {reason!r} names no golden case that has it, nor "
            f"tests that exist")
    for family, files in OTHER_FAMILIES.items():
        for file in files:
            assert (TESTS / file).exists(), f"{family}: no {file}"
