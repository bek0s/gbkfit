"""
The line opacity of components (LineOpacity): the opacity of a component
at its own lines (self-absorption), of coefficients that are traits of
the component (of a thick disk, a cone or a spheroid), and their traits
as the component holds them (line_opacity_traits; of a disk or a cone,
with the units of its densities, nodal_options).
"""

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

from gbkfit.config import Serializable, check_options
from gbkfit.utils import iterutils
from . import traits
from ._nodal import MAX_TRAITS, trait_prefixes
from ._units import density_unit, line_opacity_unit
from .roles import Light, Opacity
from .traits import Amplitude, RPTrait, rpt_parser


class LineOpacity(Opacity, Serializable):
    """
    The opacity of a component at its own lines (self-absorption, e.g.
    of HI; the option self_absorption of the types that take it,
    see SelfAbsorbingRole), of a coefficient 1/S of each line (S the
    source function). At each of its lines, it is its light there times
    the coefficient, so that the light j of a voxel has the optical
    depth j/S, with the shape of its line. Seen by radiative transfer,
    which it makes the observations that see the component use; the
    component must have depth (a thick disk, a cone or a spheroid) and
    emit lines. Without line opacity, the lines are optically thin.

    With a unit of its light (see LineLight), S is the brightness
    (radiation) temperature of the source function,
    J(T_ex) = (h nu / k) / (exp(h nu / k T_ex) - 1), in K, whatever the
    unit of the data, in the rest frame of the gas (nu its rest
    frequency): the coefficients are 1/S in 1/K (and j is the light of
    the voxel as brightness temperature as the galaxy emits it, at the
    frequency of the line at the systemic velocity of the component;
    see _units.OpacityScales), and the data see the light saturate at
    S / (1 + z). Without a unit, S is in the units of the model, those
    of the data.

    S is J(T_ex), not the excitation temperature T_ex: they differ where
    h nu / k is not small next to T_ex. For HI (h nu / k = 0.068 K), J
    is T_ex (the spin temperature) to 0.03% at 100 K; for CO 3-2
    (h nu / k = 16.6 K), J(10 K) = 3.9 K. To fit T_ex, give it a
    parameter of the user (pdescs) and the coefficient the expression of
    1/J, e.g. for CO 3-2: '(np.exp(16.6 / tex) - 1) / 16.6'. The
    background (e.g. the CMB) is left out: the light here saturates at
    S, whereas the light above a background of temperature T_bg would
    saturate at S - J(T_bg).

    Parameters
    ----------
    coefficients : RPTrait, or Sequence or Mapping (by str) of RPTrait
        The coefficient of each line: density polar traits, which add up
        (so it can vary in the component: in a disk, of its radius and
        azimuth in its plane; in a cone, of the distance from its apex
        and the azimuth; in a spheroid, of the spherical radius and the
        azimuth). For a light of one line without a name, its traits
        (parameters 'op_*', 'op2_*', ...); for named lines, a mapping of
        each line to its traits (parameters 'op_{line}_*',
        'op2_{line}_*', ...). Every line needs one (0 for a line that
        does not absorb).

    Raises
    ------
    ValueError
        If there are no traits, or a line has none.
    """

    config_titles = dict(coefficients='Coefficients')
    config_start = dict(coefficients=dict(type='uniform'))

    def dump(self) -> dict[str, Any]:
        coefficients = self._coefficients
        if isinstance(coefficients, Mapping):
            dumped = {
                name: rpt_parser.dump(list(traits))
                for name, traits in coefficients.items()}
        else:
            dumped = rpt_parser.dump(list(coefficients))
        return dict(coefficients=dumped)

    def role_options(self) -> dict[str, Any]:
        return dict(self_absorption=self.dump())

    def __init__(
            self,
            coefficients: (
                RPTrait | Sequence[RPTrait]
                | Mapping[str, RPTrait | Sequence[RPTrait]])
    ):
        check_options(LineOpacity.__init__, locals())
        if isinstance(coefficients, Mapping):
            coefficients = {
                name: iterutils.tuplify(traits)
                for name, traits in coefficients.items()}
            if empty := [name for name, traits in coefficients.items()
                         if not traits]:
                raise ValueError(
                    f"the lines {empty} have no coefficient traits")
        else:
            coefficients = iterutils.tuplify(coefficients)
        if not coefficients:
            raise ValueError("line opacity needs coefficient traits")
        self._coefficients = coefficients

    def dims_others(self) -> bool:
        return False

    def nonlinear(self) -> str:
        return "its light absorbs itself"

    def coefficients(
            self
    ) -> tuple[RPTrait, ...] | dict[str, tuple[RPTrait, ...]]:
        """
        Return the coefficient traits: those of one line without a name,
        or those of each named line.
        """
        return self._coefficients


def line_opacity_traits(
        opacity: Opacity | None,
        light: Light | None
) -> tuple[
        tuple[traits.RPTrait, ...], tuple[str, ...], tuple[int, ...],
        tuple[tuple[str | int, ...], ...]]:
    """
    Return the coefficient traits of the line opacity of a component (a
    thick disk, a cone or a spheroid) of the given light, if any
    (see LineOpacity), the prefix of the parameters of each (e.g. 'op_'
    for one line without a name, 'op2_halpha_' for the second trait of
    the line halpha), its line (its index among the lines of the light),
    and its place in the configuration of the component
    (see Component.param_owners): ('self_absorption', 'coefficients', i)
    of one line without a name, ('self_absorption', 'coefficients',
    line, i) of named lines, i its index among the traits of its line.

    Raises
    ------
    ValueError
        If the component does not emit lines, or the coefficients do not
        go with its lines (the traits of one line without a name, or a
        mapping of each of its named lines to its traits), or there are
        more traits than the kernels take.
    """
    if not isinstance(opacity, LineOpacity):
        return (), (), (), ()
    if light is None or not light.needs_velocities():
        raise ValueError(
            "line opacity is the opacity of the lines of a component: it "
            "needs emission lines")
    names = light.line_names()
    coefficients = opacity.coefficients()
    if not names:
        if isinstance(coefficients, dict):
            raise ValueError(
                "the light has one line without a name: the coefficients "
                "of its line opacity are the traits of that line, not a "
                "mapping of lines")
        lines = [('', None, coefficients)]
    else:
        if not isinstance(coefficients, dict):
            raise ValueError(
                f"the light has the lines {list(names)}: the coefficients "
                f"of its line opacity are a mapping of each line to its "
                f"traits")
        if missing := [name for name in names if name not in coefficients]:
            raise ValueError(
                f"the line opacity needs the coefficients of every line "
                f"(0 for a line that does not absorb); missing: {missing}")
        if unknown := [name for name in coefficients if name not in names]:
            raise ValueError(
                f"the line opacity has coefficients of lines that the "
                f"light does not have: {unknown}; its lines: "
                f"{list(names)}")
        lines = [(f'{name}_', name, coefficients[name]) for name in names]
    result = ([], [], [], [])
    for index, (suffix, name, line_traits) in enumerate(lines):
        prefixes = trait_prefixes(
            [trait.name() for trait in line_traits], 'op')
        place = ('self_absorption', 'coefficients') \
            + (() if name is None else (name,))
        for i, (trait, prefix) in enumerate(zip(line_traits, prefixes)):
            if not isinstance(trait, traits.RPTrait):
                raise ValueError(
                    f"the coefficients of line opacity are density polar "
                    f"traits; {traits.trait_desc(trait.__class__)} is not")
            for values, value in zip(
                    result, (trait, prefix + suffix, index, (*place, i))):
                values.append(value)
    if len(result[0]) > MAX_TRAITS:
        raise ValueError(
            f"line opacity takes at most {MAX_TRAITS} coefficient "
            f"traits; {len(result[0])} were given")
    return tuple(tuple(values) for values in result)


# What the amplitudes of density polar traits are where they are not
# densities (see Amplitude): the optical depth of dust, and the
# coefficients 1/S of line opacity (see LineOpacity)
_OPTICAL_DEPTH = Amplitude(
    quantity='optical depth', title='Optical depth (V)',
    desc="the optical depth at V, seen face-on",
    central_title='Central optical depth (V)',
    central_desc="the optical depth at V at the centre, seen face-on",
    unit=None, min=None, default=1)
_COEFFICIENT = Amplitude(
    quantity='coefficient', title='Coefficient',
    desc="the coefficient 1/S of the line opacity of its line (S its "
         "source function)",
    central_title='Central coefficient',
    central_desc="the coefficient 1/S of the line opacity of its line at "
                 "the centre",
    unit=None, min=None, default=1)


def density_amplitude(light: Light | None) -> Amplitude:
    """
    Return what the amplitudes of the density polar traits of a
    component of the given light are: densities of its light, or without
    light, the optical depth of its dust (see density_unit).
    """
    amplitude = _OPTICAL_DEPTH if light is None else RPTrait.AMPLITUDE
    return dataclasses.replace(amplitude, unit=density_unit(light))


def coefficient_amplitude(light: Light | None) -> Amplitude:
    """
    Return what the amplitudes of the coefficient traits of the line
    opacity of a component of the given light are
    (see line_opacity_unit).
    """
    return dataclasses.replace(_COEFFICIENT, unit=line_opacity_unit(light))


def nodal_options(
        traits_: Mapping[str, Sequence[traits.Trait]],
        light: Light | None,
        opacity: Opacity | None
) -> dict[str, Any]:
    """
    Return the options of a component of traits on radial nodes
    (see Nodal) that its traits by kind and its roles give: its
    traits with the coefficient traits of its line opacity, if any, and
    their prefixes, lines and places (see line_opacity_traits), and what
    their amplitudes are (see density_amplitude and
    coefficient_amplitude).

    Raises
    ------
    ValueError
        If its line opacity does not go with its light
        (see line_opacity_traits).
    """
    coefficients, prefixes, lines, places = line_opacity_traits(
        opacity, light)
    traits_ = dict(traits_)
    if coefficients:
        traits_['opt'] = coefficients
    return dict(
        traits_=traits_, prefixes=dict(opt=prefixes),
        amplitudes=dict(
            rpt=density_amplitude(light), opt=coefficient_amplitude(light)),
        opacity_lines=lines, places=dict(opt=places))
