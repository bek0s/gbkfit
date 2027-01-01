"""
What the components on radial nodes share: the disks (on rings) and the
cones (on shells). The traits that a type of them takes (TraitTable);
the traits on their nodes and the parameters of the traits
(NodalTraits), with their values in the buffer of a plan
(see _native.ParamBuffer) and in the native kernels (native_traits); and
their radial nodes (parse_component_rnode_args).
"""

import abc
import typing
from collections.abc import Callable, Mapping, Sequence
import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np

from gbkfit.config import InputError
from gbkfit.driver import DeviceArray, Driver
from gbkfit.math import interpolation
from gbkfit.math.interpolation import Interpolator
from gbkfit.params import ParamDesc, ParamValues
from gbkfit.utils import iterutils
from .nodes import Nodes
from ._native import ParamBuffer
from .base import FrameParams
from . import traits
from .traits import (
    DPT_DIRECTION_DEFAULT, Amplitude, Cores, DPTrait, GalaxyInput, HTrait,
    HeightInput, ImageInput, RPTrait, RotationFactorsInput, RotationInput,
    SAMPLING_TAIL, Trait, VPTrait, WaveInput, trait_desc)

# The most traits of one kind that the native kernels take
# (TRAIT_NUM_MAX in constants.hpp)
MAX_TRAITS = 16


# The options of the traits of each kind in the configurations of the
# components that have them (see NodalTraits.owners): disks, cones and
# spheroids, which take them as options of their own (the coefficients
# of line opacity have places of their own, see line_opacity_traits)
TRAIT_OPTIONS = dict(
    rpt=('rptraits',),
    rht=('rhtraits',),
    vpt=('vptraits',),
    vht=('vhtraits',),
    dpt=('dptraits',),
    dht=('dhtraits',),
    zpt=('zptraits',),
    spt=('sptraits',))


@dataclass(frozen=True)
class TraitTable:
    """
    The traits that a type of component takes: the classes of the traits
    of each of its kinds (e.g. 'vpt'), the directions of its velocity
    polar traits (see traits.VPT_DIRECTIONS; 'plane' for the planar
    ones, see traits.VPTraitPlanar) and those of its dispersion polar
    traits (see traits.DPT_DIRECTIONS): the isotropic one, and the axes
    of its velocity ellipsoid, if it takes one.
    """
    component: str
    classes: dict[str, tuple[type[Trait], ...]]
    directions: tuple[str, ...]
    dispersion_directions: tuple[str, ...]

    def check(self, traits_: dict[str, Sequence[Trait]]) -> None:
        """
        Raise ValueError if the component does not take one of the given
        traits (by kind), or if some of its dispersion traits are along
        an axis and another axis has none, its own or an isotropic one
        (see traits).
        """
        for kind, values in traits_.items():
            classes = self.classes[kind]
            for trait in values:
                desc = trait_desc(trait.__class__)
                if trait.__class__ not in classes:
                    raise ValueError(
                        f"a {self.component} does not take {desc}; it takes "
                        f"the types {[cls.type() for cls in classes]}")
                if isinstance(trait, VPTrait) \
                        and trait.direction() not in self.directions:
                    raise ValueError(
                        f"a {self.component} takes velocity traits along "
                        f"{list(self.directions)}; {desc} is along "
                        f"{trait.direction()!r}")
                if isinstance(trait, DPTrait) and trait.direction() \
                        not in self.dispersion_directions:
                    raise ValueError(
                        f"a {self.component} takes dispersion traits along "
                        f"{list(self.dispersion_directions)}; {desc} is "
                        f"along {trait.direction()!r}")
        given = {trait.direction() for trait in traits_.get('dpt', ())}
        if not given or DPT_DIRECTION_DEFAULT in given:
            return
        for direction in self.dispersion_directions:
            if direction != DPT_DIRECTION_DEFAULT and direction not in given:
                raise InputError(
                    f"no dispersion trait for the direction {direction!r}; "
                    f"give one, or an {DPT_DIRECTION_DEFAULT!r} trait",
                    ['dptraits'])


# The traits of motion of the components off the plane of a disk (cones
# and spheroids, see their TraitTables): every velocity polar trait but
# the rotation in the gravity of the galaxy (mass) and the flows in the
# wedges, along the bars and of the spiral waves of a disk; every
# velocity height trait but the rotation in the gravity at a height;
# and the dispersion polar traits of the radius and the azimuth alone
# (not the mixtures and maps of the plane of a disk)
OFF_DISK_MOTION = dict(
    vpt=tuple(
        cls for cls in traits.vpt_parser.registered_classes().values()
        if cls not in (
            traits.VPTraitMass, traits.VPTraitWedge, traits.VPTraitBar,
            traits.VPTraitNWBar, traits.VPTraitSpiral)),
    vht=tuple(
        cls for cls in traits.vht_parser.registered_classes().values()
        if cls is not traits.VHTraitMass),
    dpt=(
        traits.DPTraitUniform, traits.DPTraitExponential,
        traits.DPTraitGauss, traits.DPTraitGGauss, traits.DPTraitLorentz,
        traits.DPTraitMoffat, traits.DPTraitSech2,
        traits.DPTraitBrokenExponential, traits.DPTraitCoreSersic,
        traits.DPTraitFerrers, traits.DPTraitGaussRing,
        traits.DPTraitNWUniform, traits.DPTraitNWHarmonic))


# The kinds of the height traits, each with the kind of the polar traits
# it pairs with
HEIGHT_KINDS = dict(rht='rpt', vht='vpt', dht='dpt')


def with_default_height_traits(
        value: tuple[HTrait | None, ...] | None,
        default: type[HTrait]
) -> tuple[HTrait, ...]:
    """
    Return height traits, one for each polar trait or one that they
    share (see NodalTraits), with the missing ones (None items) of the
    default type, and one of it, shared, if value is None.
    """
    if value is None:
        value = (None,)
    return tuple(default() if trait is None else trait for trait in value)


@dataclass
class TraitParams:
    """
    The parameters of the traits of one kind, with prefixed names, and
    for each one where its values are given if it is node-wise (its
    trait's sampling, see traits.SAMPLINGS) or None, and its name in its
    trait. The keys of all dicts are in the same order: the order of the
    traits, and for each trait, the smooth parameters before the
    node-wise ones. The others have those whose values the galaxy gives
    (see traits.Trait.from_galaxy): circular_velocity the names of those
    whose values are the circular velocity of the mass of the galaxy
    (see traits.RotationInput), rotation_factor those whose values are
    the factors of the rotation in the gravity at a height, with their
    heights (see traits.RotationFactorsInput), height those whose values
    are the scale heights of a vertical equilibrium
    (see traits.HeightInput), wave those whose values are the tables of
    a density wave in the rotation of the disk (see traits.WaveInput),
    and image those whose values are the face-on light of an image
    (see traits.ImageInput).
    """
    pdescs: dict[str, ParamDesc]
    sampling: dict[str, str | None]
    pnames: tuple[dict[str, str], ...]
    circular_velocity: tuple[str, ...]
    rotation_factor: dict[str, float]
    height: tuple[str, ...]
    wave: tuple[str, ...]
    image: tuple[str, ...]


def trait_prefixes(names: Sequence[str | None], kind: str) -> list[str]:
    """
    Return the prefixes of the parameter names of a list of traits of
    one kind (e.g. 'rpt'), from their names if every trait has one, or
    else from their positions: the kind for the first, then the kind and
    the position from 2 (e.g. 'rpt_', 'rpt2_', 'rpt3_'), so that a trait
    added at the end renames none of the others; or the kind and the
    name (e.g. 'rpt_ring_'), so that traits of other kinds can share a
    name.

    Raises
    ------
    ValueError
        If only some of the traits have a name, or two share one.
    """
    named = [name is not None for name in names]
    if not any(named):
        return [f'{kind}{i + 1 if i else ""}_' for i in range(len(names))]
    if not all(named):
        raise ValueError(
            f"either all or none of the traits must have a name; only "
            f"{sum(named)} of {len(names)} have one")
    if repeated := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(
            f"two traits of a list cannot share a name; repeated: "
            f"{repeated}")
    return [f'{kind}_{name}_' for name in names]


def _trait_params(
        traits_: Sequence[Trait],
        prefix: str | Sequence[str],
        nrnodes: int,
        nsubrnodes: int,
        ntail: int,
        amplitude: Amplitude | None
) -> TraitParams:
    """
    Return the parameters of the traits of one kind, of the given prefix
    (see trait_prefixes), or of the given prefix of each trait. A
    node-wise parameter has a value for each node, or for each subnode
    if its trait samples it at the subnodes, and also for each of the
    ntail radii of the tail if beyond (see SAMPLING_TAIL). The
    amplitudes of density polar traits are the given one (None if they
    have none).
    """
    params_list = []
    for trait in traits_:
        sampling = trait.sampling()
        nnodes = {'subrings': nsubrnodes, SAMPLING_TAIL: nsubrnodes + ntail}
        nnodes = nnodes.get(sampling, nrnodes)
        params_sm, params_rnw = trait.params_sm(), trait.params_rnw(nnodes)
        if amplitude is not None and isinstance(trait, RPTrait):
            params_sm, params_rnw = (
                {name: trait.AMPLITUDE.as_other(pdesc, amplitude)
                 if name in trait.amplitudes() else pdesc
                 for name, pdesc in params.items()}
                for params in (params_sm, params_rnw))
        params_list.append(
            {name: (pdesc, None) for name, pdesc in params_sm.items()}
            | {name: (pdesc, sampling) for name, pdesc in params_rnw.items()})
    prefixes = list(prefix) if iterutils.is_sequence(prefix) \
        else trait_prefixes([trait.name() for trait in traits_], prefix)
    params, mappings = iterutils.merge_with_prefixes(params_list, prefixes)
    inputs = [
        (trait.from_galaxy(), mapping)
        for trait, mapping in zip(traits_, mappings)]

    def names(kind: type[GalaxyInput]) -> tuple[str, ...]:
        return tuple(
            mapping[name] for given, mapping in inputs
            if isinstance(given, kind) for name in given.params)
    return TraitParams(
        pdescs={name: tuple_[0] for name, tuple_ in params.items()},
        sampling={name: tuple_[1] for name, tuple_ in params.items()},
        pnames=mappings,
        circular_velocity=names(RotationInput),
        rotation_factor={
            mapping[name]: height for given, mapping in inputs
            if isinstance(given, RotationFactorsInput)
            for name, height in zip(given.params, given.heights)},
        height=names(HeightInput),
        wave=names(WaveInput),
        image=names(ImageInput))


def _trait_constants(
        traits_: Sequence[Trait],
        nnodes: int,
        nsubnodes: int,
        tail: Sequence[float],
        edge: float | None = None
) -> tuple[list[int], list[float], list[int], list[int]]:
    """
    Return the uids, constant values and their counts, and the parameter
    value counts of a set of traits. Each node-wise parameter has one
    value for each subnode, because the node values are interpolated,
    and those of the sampling SAMPLING_TAIL also one for each of the
    radii of the tail, which follow the constants of their trait (their
    number, then the radii). The constants of each trait start with the
    given edge of the tails of the density polar traits, if given
    (see TAIL_KIND).
    """
    uids, cvalues, ccounts, pcounts = [], [], [], []
    for trait in traits_:
        consts = list(trait.consts())
        if edge is not None:
            consts = [edge, *consts]
        nvalues = nsubnodes
        if trait.sampling() == SAMPLING_TAIL:
            consts += [len(tail), *tail]
            nvalues += len(tail)
        npvalues_sm = sum(p.size() for p in trait.params_sm().values())
        npvalues_nw = len(trait.params_rnw(nnodes)) * nvalues
        uids.append(trait.kernel_uid())
        cvalues += consts
        ccounts.append(len(consts))
        pcounts.append(npvalues_sm + npvalues_nw)
    return uids, cvalues, ccounts, pcounts


def fill_param_values(
        values: np.ndarray,
        params: ParamValues,
        pdescs: dict[str, ParamDesc],
        sampling: dict[str, str | None],
        nodes: Sequence[float],
        subnodes: Sequence[float],
        interp: type[Interpolator]
) -> None:
    """
    Write the values of the given parameters one after the other into
    values. The values of the node-wise parameters given at the nodes
    are replaced in params with their values interpolated to the
    subnodes (sampling has where the values of each parameter are given,
    see TraitParams).
    """
    start = 0
    for name in pdescs:
        if sampling[name] == 'rings':
            params[name] = interp(nodes, params[name])(subnodes)
        stop = start + np.size(params[name])
        values[start:stop] = params[name]
        start = stop


def subring_radii(
        rnodes: Sequence[float], rstep: float) -> tuple[float, ...]:
    """
    Return the radii of the rings (or shells) that a component of the
    given radial nodes is evaluated on, its subnodes: the first and the
    last node, and between them the centres of rings of equal width, at
    most rstep, that cover the radii between the two exactly.
    """
    nrings = max(1, int(np.ceil((rnodes[-1] - rnodes[0]) / rstep - 1e-9)))
    width = (rnodes[-1] - rnodes[0]) / nrings
    centres = rnodes[0] + (np.arange(nrings) + 0.5) * width
    subrnodes = np.concatenate(([rnodes[0]], centres, [rnodes[-1]]))
    return tuple(typing.cast(list, subrnodes.tolist()))


# The radii beyond the last node rl of a component that its mass takes
# its density at (see tail_radii), where it goes on as its tail
# (see RPTrait.tail_scale, whose scale is at most rl): to
# (1 + _TAIL_REACH) rl, where the tail is below exp(-_TAIL_REACH) of its
# value at rl (the mass beyond, below 3e-4 of that of the tail, is far
# below the error of any data), in steps that grow by _TAIL_GROWTH from
# half the width of the last ring (the tail of the scale of a ring is
# then as finely sampled as the rings, and those of larger scales finely
# enough)
_TAIL_REACH = 10.0
_TAIL_GROWTH = 1.2

# The scales of the longest tail of a component that its light is taken
# to (see light_end): it is below 1% of that at its last node there
_LIGHT_SCALES = 5.0


# The kind of the density polar traits, which go on beyond the last
# node as their tails (see RPTrait.tail_scale): the kernels take the
# constants of each with the edge of its component first
# (see tail_edge)
TAIL_KIND = 'rpt'


def tail_edge(rnodes: Sequence[float]) -> float:
    """
    Return the edge of a component of the given nodes, the longest
    scale of the tails of its density traits that do not fall by a
    formula (see RPTrait.tail_scale): half the last interval of its
    nodes, half its last ring, where the ring codes end it.
    """
    return (rnodes[-1] - rnodes[-2]) / 2


def light_end(
        rnodes: Sequence[float], rptraits: Sequence[traits.RPTrait]
) -> float:
    """
    Return the radius (arcsec) beyond which the tails of the density
    traits of a component of the given nodes are below
    exp(-_LIGHT_SCALES) of their values at its last node, whatever the
    values of their parameters.
    """
    last, edge = float(rnodes[-1]), tail_edge(rnodes)
    return last + _LIGHT_SCALES * max(
        trait.longest_tail(last, edge) for trait in rptraits)


def tail_end(subrnodes: Sequence[float]) -> float:
    """
    Return the end of the tail of a component of the given subnodes that
    its mass takes (see _TAIL_REACH): (1 + _TAIL_REACH) times the last.
    """
    return (1 + _TAIL_REACH) * subrnodes[-1]


def tail_radii(subrnodes: Sequence[float]) -> tuple[float, ...]:
    """
    Return the radii beyond the last of the given subnodes of a
    component that its mass takes its tail at, before its end
    (see tail_end): from the step of its last ring (half its width),
    growing by _TAIL_GROWTH.
    """
    end = tail_end(subrnodes)
    step = subrnodes[-1] - subrnodes[-2]
    radii = []
    r = subrnodes[-1] + step
    while r < end:
        radii.append(r)
        step *= _TAIL_GROWTH
        r += step
    return tuple(radii)


class NodalTraits:
    """
    The traits of a component on radial nodes, by kind, and their
    parameters (see TraitParams): named after their kind (e.g. 'rpt_*',
    'rpt2_*' for the density polar traits; see trait_prefixes), or with
    the prefix of each trait in prefixes (e.g. 'op_halpha_'), and those
    node-wise with a value for each node, or for each subnode where
    their trait samples them, each in its place in the configuration of
    its component: that of its kind in places, if given (e.g. of 'opt',
    see line_opacity_traits), else its option (see TRAIT_OPTIONS) and
    its index. A kind without traits has no parameters. amplitudes has
    what the amplitudes of the density polar traits of each kind are
    (see RPTrait.amplitudes; e.g. of 'rpt', a density in the unit of the
    light of a component that emits).
    """

    def __init__(
            self,
            kinds: Sequence[str],
            traits_: dict[str, Sequence[Trait]],
            prefixes: Mapping[str, Sequence[str]],
            amplitudes: Mapping[str, Amplitude],
            rnodes: Sequence[float],
            subrnodes: Sequence[float],
            interp: type[Interpolator],
            places: Mapping[str, Sequence[tuple[str | int, ...]]] = {}
    ):
        self._places = dict(places)
        self._rnodes = rnodes
        self._subrnodes = subrnodes
        self._tail = tail_radii(subrnodes)
        self._interp = interp
        self._traits = {kind: tuple(traits_.get(kind, ())) for kind in kinds}
        self._params = {
            kind: _trait_params(
                traits_of_kind, prefixes.get(kind, kind), len(rnodes),
                len(subrnodes), len(self._tail), amplitudes.get(kind))
            for kind, traits_of_kind in self._traits.items()}
        # A height trait that several polar traits share (one of its
        # kind) has one set of parameters; the native kernels pair the
        # traits of the two kinds by position, so that it is repeated,
        # with each copy of the same parameters (see fill)
        self._shared = {
            height: len(self._traits[polar])
            for height, polar in HEIGHT_KINDS.items()
            if height in self._traits and polar in self._traits
            and len(self._traits[height]) == 1
            and len(self._traits[polar]) > 1}
        for kind, count in self._shared.items():
            self._traits[kind] *= count
            self._params[kind] = dataclasses.replace(
                self._params[kind], pnames=self._params[kind].pnames * count)
        # The parameters whose values are the circular velocity of the
        # mass of their galaxy, and the radii of their values
        radii = {'subrings': tuple(subrnodes),
                 SAMPLING_TAIL: tuple(subrnodes) + self._tail}
        self._circular_velocity_params = {
            name: radii.get(params.sampling[name], tuple(rnodes))
            for params in self._params.values()
            for name in params.circular_velocity}
        self._rotation_factor_params = {
            name: height for params in self._params.values()
            for name, height in params.rotation_factor.items()}
        self._height_params = tuple(dict.fromkeys(
            name for params in self._params.values()
            for name in params.height))
        self._wave_params = tuple(
            name for params in self._params.values() for name in params.wave)
        self._image_params = tuple(
            name for params in self._params.values()
            for name in params.image)

    def kinds(self) -> tuple[str, ...]:
        """Return the kinds of its traits."""
        return tuple(self._traits)

    def traits(self, kind: str) -> tuple[Trait, ...]:
        """Return the traits of one kind."""
        return self._traits[kind]

    def params(self, kind: str) -> TraitParams:
        """Return the parameters of the traits of one kind."""
        return self._params[kind]

    def shared(self, kind: str) -> bool:
        """
        Check whether the traits of one kind are one height trait that
        the polar traits share (see traits; repeated in traits, one for
        each polar trait, with the same parameters).
        """
        return kind in self._shared

    def owners(self) -> dict[str, tuple[str | int, ...]]:
        """
        Return the option of each parameter of its traits
        (see Component.param_owners), by name: the place of its trait,
        given, or the option of the traits of its kind
        (see TRAIT_OPTIONS) and the index of its trait (0 of a shared
        height trait).
        """
        return {
            name: self._places[kind][index] if kind in self._places
            else (*TRAIT_OPTIONS[kind], index)
            for kind, params in self._params.items()
            for index, names in enumerate(
                params.pnames[:1] if kind in self._shared else params.pnames)
            for name in names.values()}

    def pdescs(self) -> dict[str, ParamDesc]:
        """
        Return the parameters of its traits, but those that its galaxy
        gives (see circular_velocity_params, rotation_factor_params,
        wave_params and image_params).
        """
        pdescs = {}
        for params in self._params.values():
            pdescs.update(params.pdescs)
        for name in [*self._circular_velocity_params,
                     *self._rotation_factor_params, *self._height_params,
                     *self._wave_params, *self._image_params]:
            del pdescs[name]
        return pdescs

    def circular_velocity_params(self) -> dict[str, tuple[float, ...]]:
        """
        Return the parameters whose values are not given, but are the
        circular velocity of the mass of their galaxy at the given radii
        (arcsec), by name.
        """
        return self._circular_velocity_params

    def rotation_factor_params(self) -> dict[str, float]:
        """
        Return the parameters whose values are not given, but are the
        factors of the rotation in the gravity of their galaxy at a
        height, at the subnodes: their heights (arcsec), by name
        (see traits.VHTraitMass).
        """
        return self._rotation_factor_params

    def height_params(self) -> tuple[str, ...]:
        """
        Return the parameters whose values are not given, but are the
        scale heights of a vertical equilibrium at the subnodes, which
        its galaxy derives (see traits.RHTraitEquilibrium).
        """
        return self._height_params

    def wave_params(self) -> tuple[str, ...]:
        """
        Return the names of the parameters whose values are not given,
        but are the tables of a density wave in the rotation of their
        disk, which its galaxy computes, at the subnodes
        (see traits.VPTraitSpiral).
        """
        return self._wave_params

    def image_params(self) -> tuple[str, ...]:
        """
        Return the names of the parameters whose values are not given,
        but are the face-on light of an image, which its galaxy makes
        (see traits.RPTraitImage).
        """
        return self._image_params

    def values(
            self, kind: str, params: ParamValues
    ) -> tuple[dict[str, np.ndarray], ...]:
        """
        Return the values of the parameters of each trait of one kind,
        by their names in the trait, from the values of the parameters
        of its component: the node-wise ones at the subnodes, as the
        component is evaluated.
        """
        trait_params = self._params[kind]
        out = []
        for names in trait_params.pnames:
            values = {}
            for name, full in names.items():
                value = np.asarray(params[full], dtype=float)
                if trait_params.sampling[full] == 'rings':
                    value = self._interp(self._rnodes, value)(self._subrnodes)
                values[name] = value
            out.append(values)
        return tuple(out)

    def constants(
            self, kind: str
    ) -> tuple[list[int], list[float], list[int], list[int]]:
        """
        Return the uids, constant values and their counts, and the
        parameter value counts of the traits of one kind, as the native
        kernels take them: with each node-wise parameter at the
        subnodes, and of the density polar traits, with the edge of
        their tails first (see TAIL_KIND).
        """
        edge = tail_edge(self._rnodes) if kind == TAIL_KIND else None
        return _trait_constants(
            self._traits[kind], len(self._rnodes), len(self._subrnodes),
            self._tail, edge)

    def sizes(self) -> dict[str, int]:
        """
        Return the number of parameter values of the traits of each
        kind, as the native kernels take them (see constants).
        """
        return {kind: sum(self.constants(kind)[3]) for kind in self._traits}

    def fill(self, buffer: ParamBuffer, params: ParamValues) -> None:
        """
        Write the parameter values of the traits of each kind into its
        group of the buffer, with the node-wise ones at the subnodes:
        those given at the nodes are interpolated, and replaced in
        params (see fill_param_values).
        """
        for kind, trait_params in self._params.items():
            values = buffer.host(kind)
            fill_param_values(
                values, params, trait_params.pdescs, trait_params.sampling,
                self._rnodes, self._subrnodes, self._interp)
            # A shared height trait: the same values for each copy
            if count := self._shared.get(kind):
                one = len(values) // count
                values[one:] = np.tile(values[:one], count - 1)


def native_traits(
        driver: Driver,
        dtype: np.dtype,
        nodal_traits: NodalTraits,
        buffer: ParamBuffer,
        opacity_rows: Sequence[int] | None = None
) -> dict[str, Any]:
    """
    Return the traits of a component as its native class takes them: the
    native set of the traits of each kind that has traits, with the
    values of their parameters in the group of their kind in the buffer;
    with velocity polar traits, the direction of each
    ('vpt_directions'); with dispersion polar traits not all isotropic,
    the direction of each ('dpt_directions'; without it, the kernels
    take them all as isotropic); and with traits of line opacity, the
    row of the line of each among the lines of its plan ('opt_rows',
    from opacity_rows; -1, of a line it does not evaluate, by default).
    """

    def to_device(values: list, dtype_: Any) -> DeviceArray:
        return driver.mem_copy_h2d(np.array(values, dtype_))

    trait_set_class = driver.native_class('TraitSet', dtype)
    result = {}
    for kind in nodal_traits.kinds():
        if nodal_traits.traits(kind):
            uids, cvalues, ccounts, pcounts = nodal_traits.constants(kind)
            result[kind] = trait_set_class(
                uids=to_device(uids, np.int32),
                cvalues=to_device(cvalues, dtype),
                ccounts=to_device(ccounts, np.int32),
                pvalues=buffer.device(kind),
                pcounts=to_device(pcounts, np.int32))
    if 'vpt' in result:
        result['vpt_directions'] = to_device(
            [trait.direction_uid() for trait in nodal_traits.traits('vpt')],
            np.int32)
    if 'dpt' in result and any(
            trait.direction() != DPT_DIRECTION_DEFAULT
            for trait in nodal_traits.traits('dpt')):
        result['dpt_directions'] = to_device(
            [trait.direction_uid() for trait in nodal_traits.traits('dpt')],
            np.int32)
    if 'opt' in result:
        result['opt_rows'] = to_device(
            [-1] * len(nodal_traits.traits('opt')) if opacity_rows is None
            else opacity_rows, np.int32)
    return result


def parse_component_rnode_args(
        rnodes: Nodes,
        rstep: float | None,
        interp: str
) -> dict[str, Any]:
    """
    Return the radial nodes of a component (the rings of a disk, the
    shells of a cone), the step of its subnodes (by default half the
    smallest separation of the nodes, at most 1), and the interpolation
    class of its node-wise parameters. Raise ValueError for invalid
    options.
    """
    nodes = rnodes.radii()
    limit = min(np.diff(nodes)) / 2
    step = rstep
    if step is None:
        # A float, as configurations take it
        step = float(min(1, limit))
    # Half the separation is allowed, also as it rounds
    if step <= 0 or step > limit * (1 + 1e-9):
        raise ValueError(
            f"rstep must be above 0 and at most half the smallest "
            f"separation of the rnodes, {limit:g}; it is {step:g}")
    return dict(
        rnodes=nodes, rstep=step,
        interp=interpolation.INTERPOLATORS[interp])


def evaluate_native_traits(
        driver: Driver,
        dtype: np.dtype,
        function: Callable[..., None],
        native: Any,
        nodal_traits: NodalTraits,
        kind: str,
        points: dict[str, np.ndarray],
        **options: Any
) -> np.ndarray:
    """
    Return the values of the polar or height traits of one kind of a
    component at points, by a native function of its polar or height
    traits (e.g. disk_ptraits_evaluate or disk_htraits_evaluate) and its
    native description: points has the arrays of the coordinates of the
    points by name (r, and theta of polar traits or z of height traits),
    of one shape, and options the other arguments of the function. An
    array of a row for each of its traits of the kind, of the shape of
    the points: no rows without them.

    Raises
    ------
    ValueError
        If kind is not one of the kinds of its polar (or height) traits.
    """
    polar = 'theta' in points
    kinds = [
        name for name in nodal_traits.kinds()
        if (name not in HEIGHT_KINDS) == polar]
    if kind not in kinds:
        raise ValueError(f"kind must be one of {kinds}; it is {kind!r}")
    ntraits = len(nodal_traits.traits(kind))
    shape = points['r'].shape
    if not ntraits:
        return np.zeros((0,) + shape)

    def to_device(values: np.ndarray) -> DeviceArray:
        return driver.mem_copy_h2d(np.ascontiguousarray(values.ravel(), dtype))
    out = driver.mem_alloc_d((ntraits, points['r'].size), dtype)
    function(
        native, out=out,
        **{name: to_device(values) for name, values in points.items()},
        kind=kind, **options)
    return np.asarray(driver.mem_copy_d2h(out)).reshape((ntraits,) + shape)


class Nodal(abc.ABC):
    """
    A component of traits on radial nodes (a disk or a cone;
    see NodalTraits): its nodes, the subnodes it is evaluated on
    (see subring_radii), how its node-wise parameters are interpolated
    between its nodes, its traits, and its parameters, those of its
    geometry (see geometry_pdescs) and of its traits.

    kinds are the kinds of traits it can have (e.g. 'rpt'), and traits_
    has its traits of each kind, which can leave kinds out (no traits);
    prefixes has the prefix of the parameters of each trait of the kinds
    that are not named after their kind (e.g. 'op_halpha_' of 'opt');
    amplitudes has what the amplitudes of the density polar traits of
    each kind are (see NodalTraits); opacity_lines the line of each
    trait of line opacity ('opt', see LineOpacity): its index among the
    lines of the light; and places the place of each trait of the kinds
    that are not in that of their option (see NodalTraits).
    """

    def __init__(
            self,
            kinds: Sequence[str],
            rnodes: Sequence[float],
            rstep: float,
            interp: type[Interpolator],
            traits_: Mapping[str, Sequence[Trait]],
            prefixes: Mapping[str, str | Sequence[str]],
            amplitudes: Mapping[str, Amplitude],
            opacity_lines: Sequence[int] = (),
            places: Mapping[str, Sequence[tuple[str | int, ...]]] = {}
    ):
        self._opacity_lines = tuple(opacity_lines)
        self._rnodes = rnodes
        self._rstep = rstep
        self._subrnodes = subring_radii(rnodes, rstep)
        self._interp = interp
        self._traits = NodalTraits(
            kinds, dict(traits_), dict(prefixes), dict(amplitudes),
            rnodes, self._subrnodes, interp, places)

    def rnodes(self) -> tuple[float, ...]:
        """Return its radial nodes (arcsec)."""
        return self._rnodes

    def rstep(self) -> float:
        """Return the most width of the rings between its subnodes."""
        return self._rstep

    def subrnodes(self) -> tuple[float, ...]:
        """Return the radii it is evaluated on (see subring_radii)."""
        return self._subrnodes

    def interp(self) -> type[Interpolator]:
        """
        Return how its node-wise parameters are interpolated between its
        nodes.
        """
        return self._interp

    def traits(self, kind: str) -> tuple[Trait, ...]:
        """Return its traits of one kind."""
        return self._traits.traits(kind)

    def light_height(self) -> float:
        """
        Return the largest height of its light above the surface of its
        rings or shells (arcsec): 0 if it is thin.
        """
        return max((trait.zmax() for trait in self.traits('rht')), default=0.0)

    def light_reach(self) -> float:
        """Return how far its light is taken (see Fading)."""
        if not self.traits('rht'):
            return 0.0
        return float(np.hypot(
            light_end(self._rnodes, self.traits(TAIL_KIND)),
            self.light_height()))

    def opacity_lines(self) -> tuple[int, ...]:
        """
        Return the line of each trait of line opacity ('opt'): its index
        among the lines of the light.
        """
        return self._opacity_lines

    def nodal_traits(self) -> NodalTraits:
        """
        Return its traits as its plans write them (see NodalTraits.fill
        and native_traits).
        """
        return self._traits

    def trait_owners(self) -> dict[str, tuple[str | int, ...]]:
        """
        Return the option of each parameter of its traits
        (see NodalTraits.owners), by name.
        """
        return self._traits.owners()

    def trait_values(
            self, kind: str, params: ParamValues
    ) -> tuple[dict[str, np.ndarray], ...]:
        """
        Return the values of the parameters of each trait of one kind,
        by their names in the trait, from the values of its parameters:
        the node-wise ones at the subnodes, as it is evaluated.
        """
        return self._traits.values(kind, params)

    def cores(self, params: ParamValues) -> Cores | None:
        """
        Return where its density traits peak, at the values of its
        parameters (see PTrait.cores); None if none does.
        """
        cores = [
            trait.cores(values) for trait, values in zip(
                self.traits('rpt'), self.trait_values('rpt', params))]
        cores = [core for core in cores if core is not None]
        return Cores(*map(np.concatenate, zip(*cores))) if cores else None

    def shared(self, kind: str) -> bool:
        """
        Check whether the traits of one kind are one height trait that
        the polar traits share (see NodalTraits.shared).
        """
        return self._traits.shared(kind)

    @abc.abstractmethod
    def geometry_pdescs(self) -> dict[str, ParamDesc]:
        """
        Return the descriptions of the parameters of its geometry, by
        name: its centre (xpos, ypos), its orientation (posa, incl), and
        with velocity traits, its systemic velocity (vsys); its own
        besides (e.g. the wall of a cone).
        """

    @abc.abstractmethod
    def pdescs(self) -> dict[str, ParamDesc]:
        """
        Return its parameters: those of its geometry and of its traits.
        """

    def frame_params(self) -> FrameParams:
        """Return its parameters that place it in a frame."""
        vsys = 'vsys' if 'vsys' in self.geometry_pdescs() else None
        return FrameParams('xpos', 'ypos', vsys, 'posa', 'incl')
