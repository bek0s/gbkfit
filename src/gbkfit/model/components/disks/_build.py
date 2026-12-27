"""
Helpers of the disk components (ThinDisk and ThickDisk).
"""

import logging
import typing
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import scipy.optimize

from gbkfit.config import InputError, warn
from gbkfit.driver import Driver
from gbkfit.params import ParamValues
from gbkfit.utils import iterutils
from .. import traits
from .._line_opacity import nodal_options
from .._native import LightSetup, NativeComponentPlan
from .._nodal import MAX_TRAITS, TraitTable, parse_component_rnode_args
from ..base import Component, dump_name
from ..component_traits import KinematicTraits
from ..nodes import Nodes
from ..roles import Light, Opacity, role_options
from ..stage import ComponentState
from . import _nodal
from ._equilibrium import table_rms_heights
from ._profiles import surface_density
from .clouds import CloudDisk, Clouds
from .pressure import PressureSupport, pressure_support_parser
from .smooth import SmoothDisk


_log = logging.getLogger(__name__)

# The share of the profile of a density height trait beyond its zmax
# above which a warning says that zmax cuts the density, how many times
# zmax is doubled to find one that holds it (see height_cuts), and the
# azimuths where the displacements of vertical distortion traits are
# checked against their zmax (see DiskComponentPlan.warn_truncation)
_MAX_CUT = 0.01
_ZMAX_DOUBLINGS = 10
_CUT_AZIMUTHS = 64

# The thinnest layer, in steps of its table, that the equilibrium
# 'galaxy' of a thickness resolves (see _unresolved_layer): one of 2
# steps is drawn 2% too thick, one of 0.2 steps twice as thick
_MIN_LAYER_STEPS = 2

# The traits that the thick disks take: every type, along every
# direction, and the planar velocity traits, in their plane; dispersion
# traits isotropic or along each direction
THICK_DISK_TRAITS = TraitTable('thick disk', {
    kind: tuple(parser.registered_classes().values())
    for kind, parser in dict(
        rpt=traits.rpt_parser, rht=traits.rht_parser,
        vpt=traits.vpt_parser, vht=traits.vht_parser,
        dpt=traits.dpt_parser, dht=traits.dht_parser,
        zpt=traits.zpt_parser, spt=traits.spt_parser).items()},
    ('tan', 'rad', 'ver', 'away', 'out', 'los', 'plane'),
    tuple(traits.DPT_DIRECTIONS))

# The traits that the thin disks take: those of the thick ones, but the
# height traits, the vertical distortions and the dispersion of a
# vertical equilibrium (their kinds are there, empty), and velocity
# traits along every direction but away from the plane, whose faces only
# a thick disk has; of the density height traits, only the vertical
# equilibrium, which it does not draw (it gives its pressure support the
# density at its midplane; it is not among the traits that the disk
# evaluates, see NodalDisk.height_equilibrium)
_THIN_ONLY = dict(
    rht=(traits.RHTraitEquilibrium,),
    vht=(),
    dht=(),
    zpt=())
THIN_DISK_TRAITS = TraitTable('thin disk', {
    kind: _THIN_ONLY.get(kind, classes)
    for kind, classes in THICK_DISK_TRAITS.classes.items()},
    tuple(d for d in THICK_DISK_TRAITS.directions if d != 'away'),
    THICK_DISK_TRAITS.dispersion_directions)


def dump_disk_component(
        component: Component,
        disk: _nodal.NodalDisk,
        rnodes: Nodes,
        kinematics: KinematicTraits | None
) -> dict[str, Any]:
    """
    Return the configuration of a disk component made of the given disk,
    with its rings in the form they were given (rnodes).
    """
    info = dict(type=component.type()) | dump_name(component)
    info.update(
        loose=disk.loose(), tilted=disk.tilted(),
        rnodes=rnodes.dump(), rstep=disk.rstep(),
        interp=disk.interp().type(),
        rptraits=traits.rpt_parser.dump(list(disk.traits('rpt'))))
    if disk.traits('rht'):
        # A shared height trait once
        count = 1 if disk.shared('rht') else None
        info.update(rhtraits=traits.rht_parser.dump(
            list(disk.traits('rht')[:count])))
    elif (height := disk.height_equilibrium()) is not None:
        # Of a thin disk, not drawn
        info.update(rhtraits=traits.rht_parser.dump(height))
    if kinematics is not None:
        info.update(kinematics.dump())
    if (support := disk.pressure_support()) is not None:
        info.update(
            pressure_support=pressure_support_parser.dump(support))
    if fluid := disk.fluid():
        info.update(fluid=fluid[0] if len(fluid) == 1 else list(fluid))
    info.update(role_options(component.light(), component.opacity()))
    for key, kind, parser in (
            ('zptraits', 'zpt', traits.zpt_parser),
            ('sptraits', 'spt', traits.spt_parser)):
        if disk.traits(kind):
            info[key] = parser.dump(list(disk.traits(kind)))
    return info


def make_disk(
        *,
        rptraits: tuple[traits.RPTrait, ...],
        rhtraits: tuple[traits.RHTrait, ...],
        height: traits.RHTraitEquilibrium | None,
        kinematics: KinematicTraits | None,
        pressure_support: PressureSupport | None,
        fluid: tuple[str, ...],
        light: Light | None,
        opacity: Opacity | None,
        zptraits: traits.ZPTrait | Sequence[traits.ZPTrait] | None,
        sptraits: traits.SPTrait | Sequence[traits.SPTrait] | None,
        thick: bool,
        loose: bool,
        tilted: bool,
        rnodes: Nodes,
        rstep: float | None,
        interp: str,
        clouds: Clouds | None
) -> _nodal.NodalDisk:
    """
    Return the disk of a disk component, made of its traits
    (see ThinDisk and ThickDisk for the options): smooth, or made of its
    clouds (a thick one). A thick disk takes the default height traits
    of its velocity and dispersion traits where it has none; a thin one
    has no height traits, opacity, vertical distortions or clouds.

    Raises
    ------
    ValueError
        If the options are not valid, or the parts and roles do not go
        together (e.g. lines without kinematics).
    """
    node_args = parse_component_rnode_args(
        rnodes=rnodes, rstep=rstep, interp=interp)
    traits_ = _disk_traits(
        rptraits=rptraits, rhtraits=rhtraits, kinematics=kinematics,
        zptraits=zptraits, sptraits=sptraits, thick=thick)
    (THICK_DISK_TRAITS if thick else THIN_DISK_TRAITS).check(traits_)
    _check_waves(traits_)
    # Not the coefficients of line opacity: a uniform one is common,
    # e.g. one spin temperature
    _warn_discouraged(sum(traits_.values(), ()))
    options = dict(
        loose=loose, tilted=tilted, **node_args,
        **nodal_options(traits_, light, opacity),
        equilibrium=kinematics.equilibrium() if kinematics is not None
        else None,
        height=height, pressure_support=pressure_support, fluid=fluid,
        systemic=light is not None)
    if clouds is None:
        return SmoothDisk(**options)
    return CloudDisk(clouds, **options)


def _check_waves(traits_: dict[str, tuple[traits.Trait, ...]]) -> None:
    """
    Raise ValueError if a disk has a spiral density wave that takes its
    rotation (see traits.Spiral) but no tangential velocity
    traits.
    """
    waves = any(
        isinstance(trait, (traits.RPTraitSpiral, traits.VPTraitSpiral))
        and trait.takes_rotation()
        for kind in ('rpt', 'vpt') for trait in traits_.get(kind, ()))
    if waves and not any(
            trait.direction() == 'tan' for trait in traits_.get('vpt', ())):
        raise InputError(
            "the traits 'spiral' are a density wave in the rotation of "
            "their disk: give the disk tangential velocity traits",
            ['vptraits'])


def _warn_discouraged(traits_: Sequence[traits.Trait]) -> None:
    """
    Warn (see warn) of the traits of a disk that are discouraged: a
    uniform density, or a uniform height of the density.
    """
    for trait in traits_:
        trait_desc = traits.trait_desc(trait.__class__)
        if isinstance(trait, traits.RPTraitUniform):
            warn(
                f"the use of {trait_desc} is discouraged; "
                f"its main purpose is to facilitate software testing")
        if isinstance(trait, traits.RHTraitUniform):
            warn(
                f"the use of {trait_desc} is discouraged; "
                f"it may result in density overestimation due to aliasing")


def _disk_traits(
        *,
        rptraits: tuple[traits.RPTrait, ...],
        rhtraits: tuple[traits.RHTrait, ...],
        kinematics: KinematicTraits | None,
        zptraits: traits.ZPTrait | Sequence[traits.ZPTrait] | None,
        sptraits: traits.SPTrait | Sequence[traits.SPTrait] | None,
        thick: bool
) -> dict[str, tuple[traits.Trait, ...]]:
    """
    Return the traits of a disk by kind (see _nodal.TRAIT_KINDS): those
    of its options, and of a thick one, the default height traits of its
    velocity and dispersion traits where it has none. Raise ValueError
    if there are too many traits of a kind, or a velocity height trait
    'mass' reaches above the density height traits.
    """
    zptraits = iterutils.tuplify(zptraits)
    sptraits = iterutils.tuplify(sptraits)
    for name, value in (('zptraits', zptraits), ('sptraits', sptraits)):
        if len(value) > MAX_TRAITS:
            raise ValueError(
                f"at most {MAX_TRAITS} {name} are supported; "
                f"{len(value)} were given")
    result: dict[str, tuple[traits.Trait, ...]] = dict(
        rpt=rptraits, rht=rhtraits, zpt=zptraits, spt=sptraits)
    if kinematics is None:
        return result
    # The kernels evaluate the dispersion traits; its galaxy derives
    # the dispersion of the equilibrium
    result.update(kinematics.traits_by_kind(heights=thick))
    # Above the density, pressure support divides by a density of 0:
    # the table of a mass trait above it would be NaN, and its disk with
    # it
    zmax = max((trait.zmax() for trait in rhtraits), default=0)
    for trait in result.get('vht', ()):
        if isinstance(trait, traits.VHTraitMass) and trait.zmax() > zmax:
            raise ValueError(
                f"the zmax of a velocity height trait 'mass' is the top of "
                f"its table, which must not be above the zmax of the "
                f"density height traits, {zmax}; it is {trait.zmax()}")
    return result


class DiskComponentPlan(NativeComponentPlan):
    """
    The evaluation of a component made of one disk
    (see NativeComponentPlan), which warns where the zmax of its disk
    shapes its density (see warn_truncation).
    """

    def __init__(
            self,
            driver: Driver,
            disk: _nodal.NodalDisk,
            disk_plan_: _nodal.DiskPlan,
            light: LightSetup,
            opacity_ratios: np.ndarray | None = None
    ):
        super().__init__(driver, disk_plan_, light, opacity_ratios)
        self._disk = disk
        self._disk_plan = disk_plan_

    def warn_truncation(
            self,
            params: ParamValues,
            state: ComponentState | None,
            label: str
    ) -> None:
        """
        Log a warning for each density height trait of its disk whose
        zmax cuts more than 1% of its profile at a subring, and for each
        vertical distortion trait whose zmax limits its displacement
        somewhere (at a ring, at azimuths around it): zmax then shapes
        the disk, rather than holding it (see RHTrait and ZPTrait; and
        Truncated).
        """
        disk = self._disk
        values = disk.trait_inputs(typing.cast(_nodal.DiskState | None, state)) \
            | dict(params)
        for cut in height_cuts(disk, values):
            _log.warning(f"{label}: density height trait {cut.trait}: {cut}")
        thin = _unresolved_layer(disk, self._disk_plan, values)
        if thin is not None:
            radius, rms, step = thin
            _log.warning(
                f"{label}: the table of the equilibrium 'galaxy' of its "
                f"thickness (of steps of {step:g} arcsec) does not resolve "
                f"its layer at the radius {radius:g} (of an rms height of "
                f"{rms:.3g} arcsec): zmax shapes the density there; lower "
                f"it")
        for index, radius in _limited_displacements(
                disk, self._disk_plan, params):
            trait = disk.traits('zpt')[index]
            _log.warning(
                f"{label}: the zmax ({trait.zmax():g} arcsec) of its "
                f"vertical distortion trait {index} ({trait.type()}) "
                f"limits its displacement at the radius {radius:g}: "
                f"zmax shapes the disk there; raise it")


class HeightCut(NamedTuple):
    """
    What the zmax of a density height trait of a disk cuts of its
    profile (see height_cuts): the index of the trait, the largest share
    of the profile beyond zmax over the subrings, the radius where it is
    (arcsec; None if it is the same at all), and a zmax that holds the
    profile (arcsec; None if one many times as high does not, e.g. of a
    profile of long wings).
    """
    trait: int
    share: float
    radius: float | None
    enough: float | None

    def __str__(self) -> str:
        advice = 'raise it' if self.enough is None \
            else f'raise it to {self.enough:g} arcsec'
        where = '' if self.radius is None \
            else f' at the radius {self.radius:g}'
        return (f'the largest height cuts {self.share:.0%} of the density'
                f'{where} · {advice}')


def height_cuts(
        disk: _nodal.NodalDisk, params: ParamValues
) -> list[HeightCut]:
    """
    Return what the zmax of each density height trait of a disk cuts of
    its profile (see RHTrait), of those that cut more than _MAX_CUT of
    it at a subring, at the values of its parameters and those that its
    galaxy gives it.
    """
    radii = np.asarray(disk.subrnodes())
    # A shared height trait once
    count = 1 if disk.shared('rht') else None
    cuts = []
    for index, (trait, values) in enumerate(zip(
            disk.traits('rht')[:count], disk.trait_values('rht', params))):
        shares = np.broadcast_to(
            _shares_beyond(trait, values, trait.zmax()), radii.shape)
        ring = int(np.argmax(shares))
        if shares[ring] > _MAX_CUT:
            cuts.append(HeightCut(
                index, float(shares[ring]),
                None if np.ptp(shares) == 0 else float(radii[ring]),
                _enough_height(trait, values)))
    return cuts


def _shares_beyond(
        trait: traits.RHTrait, values: Mapping[str, np.ndarray], z: float
) -> np.ndarray:
    """
    Return the share of the profile of a density height trait beyond a
    height on either side of the surface, for the values of its
    parameters (see RHTrait.cdf).
    """
    return np.asarray(1 - (trait.cdf(z, values) - trait.cdf(-z, values)))


def _enough_height(
        trait: traits.RHTrait, values: Mapping[str, np.ndarray]
) -> float | None:
    """
    Return the zmax (arcsec, of two digits, rounded up) that would cut
    no more than _MAX_CUT of the profile of a density height trait at
    any of the values of its parameters, whose zmax cuts more; None if
    it is more than _ZMAX_DOUBLINGS doublings above it.
    """
    def excess(z: float) -> float:
        return float(_shares_beyond(trait, values, z).max()) - _MAX_CUT

    zmax = trait.zmax()
    for _ in range(_ZMAX_DOUBLINGS):
        if excess(2 * zmax) <= 0:
            height = scipy.optimize.brentq(excess, zmax, 2 * zmax)
            digit = 10.0 ** (np.floor(np.log10(height)) - 1)
            return float(np.ceil(height / digit) * digit)
        zmax *= 2
    return None


def _unresolved_layer(
        disk: _nodal.NodalDisk, plan: _nodal.DiskPlan, params: ParamValues
) -> tuple[float, float, float] | None:
    """
    Return where the table of the equilibrium 'galaxy' of the thickness
    of a disk, if it draws one (with its plan, and the values of its
    parameters and those its galaxy gives it), does not resolve its
    layer: the first subring with light of an rms height of fewer than
    _MIN_LAYER_STEPS steps of the table (its radius, that height and
    the step); None if there is none.
    """
    trait = disk.height_equilibrium()
    if trait is None or trait.gravity() != 'galaxy' or not trait.drawn():
        return None
    radii = np.asarray(disk.subrnodes())
    z = trait.heights()
    pdf = np.stack(
        [params[name] for name in disk.height_params()[:len(z)]], axis=1)
    rms = table_rms_heights(z, pdf)
    step = float(z[1] - z[0])
    thin = rms < _MIN_LAYER_STEPS * step
    if thin.any():
        thin &= surface_density(disk, plan, params, radii) > 0
    if not thin.any():
        return None
    first = np.flatnonzero(thin)[0]
    return float(radii[first]), float(rms[first]), step


def _limited_displacements(
        disk: _nodal.NodalDisk, plan: _nodal.DiskPlan, params: ParamValues
) -> list[tuple[int, float]]:
    """
    Return, for each vertical distortion trait of a disk (with its plan
    and parameters) whose zmax limits its displacement somewhere
    (see ZPTrait), over its rings and azimuths around them, the index of
    the trait and the first radius where it does.
    """
    if not disk.traits('zpt'):
        return []
    radii = np.asarray(disk.rnodes())
    azimuths = np.linspace(0, 360, _CUT_AZIMUTHS, endpoint=False)
    displacements = plan.evaluate_polar_traits(
        params, 'zpt', radii[:, None], azimuths)
    limited = []
    for index, (trait, values) in enumerate(zip(
            disk.traits('zpt'), displacements)):
        # A limited displacement is zmax, in the precision of the
        # kernels
        zmax = values.dtype.type(trait.zmax())
        rings = np.flatnonzero((np.abs(values) >= zmax).any(axis=1))
        if rings.size:
            limited.append((index, float(radii[rings[0]])))
    return limited
