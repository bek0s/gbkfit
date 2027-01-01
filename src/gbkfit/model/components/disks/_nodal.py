"""
The disks of nodes as the kernels evaluate them: a disk of rings with
its traits (NodalDisk), what its galaxy gives it in an evaluation
(DiskState), and its evaluation on a driver (DiskPlan).
"""

import abc
import dataclasses
import typing
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from gbkfit.driver import DeviceArray, Driver
from gbkfit.math.interpolation import Interpolator
from gbkfit.params import ParamDesc, ParamValues
from ..._capabilities import Capability, Need
from ...geometries import (
    GEOMETRY_PARAMS, Turn, disk_to_sky, geometry_pdesc)
from .._native import BufferedPlan
from .._nodal import (
    Nodal, TraitParams, evaluate_native_traits, fill_param_values,
    native_traits)
from ..peaks import Peak, widest_peak
from ..plan import PIXEL_CENTRE, NativeGrid, PixelPoint
from ..stage import ComponentState
from ..traits import (
    Amplitude, DispersionEquilibrium, RHTraitEquilibrium, Trait)
from .pressure import PressureSupport


# The kinds of traits of a disk: density (r), velocity (v) and
# dispersion (d) polar (p) and height (h) traits, vertical distortion
# (z) and selection (s) polar traits, and the polar traits of the
# coefficients of its line opacity (o)
TRAIT_KINDS = (
    'rpt', 'rht', 'vpt', 'vht', 'dpt', 'dht', 'zpt', 'spt', 'opt')


@dataclasses.dataclass(frozen=True)
class DiskState(ComponentState):
    """
    What the galaxy of a disk gives it in one evaluation
    (see DiskStage.state), which its plans read: the values of the
    parameters of its traits that the galaxy computes
    (see traits.Trait.from_galaxy), by name, of each kind: its rotation
    in the gravity of the mass at the radii of each parameter (km/s;
    see traits.RotationInput), the factors of that rotation at heights,
    at its subnodes (see traits.RotationFactorsInput), the tables of its
    density waves at its subnodes (see traits.WaveInput), the scale
    heights of the vertical equilibrium of its thickness at its
    subnodes, if it draws one (see traits.HeightInput), and the face-on
    light of its image traits (see traits.ImageInput); the dispersion of
    its vertical equilibrium at its subnodes (km/s), if it has one; and
    its pressure support at its subnodes ((km/s)^2), if it corrects its
    tangential velocity traits (see NodalDisk.pressure_corrects_traits).
    """
    rotation: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)
    rotation_factors: dict[str, np.ndarray] = dataclasses.field(
        default_factory=dict)
    waves: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)
    image_light: dict[str, np.ndarray] = dataclasses.field(
        default_factory=dict)
    heights: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)
    equilibrium: np.ndarray | None = None
    pressure: np.ndarray | None = None

    def inputs(self) -> ParamValues:
        """
        Return the values of the parameters of the traits that the
        galaxy computes, of all kinds (see the class), by name.
        """
        return self.rotation | self.rotation_factors | self.heights \
            | self.waves | self.image_light


class NodalDisk(Nodal):
    """
    A disk of rings as the kernels evaluate it: its geometry, its nodes
    and traits (see Nodal), and its equilibria (see __init__).
    Its centre and systemic velocity are node-wise if it is loose, and
    its position angle and inclination if it is tilted.
    """

    def __init__(
            self,
            loose: bool,
            tilted: bool,
            rnodes: Sequence[float],
            rstep: float,
            interp: type[Interpolator],
            traits_: dict[str, Sequence[Trait]],
            prefixes: dict[str, str | Sequence[str]],
            amplitudes: dict[str, Amplitude],
            opacity_lines: Sequence[int] = (),
            equilibrium: DispersionEquilibrium | None = None,
            height: RHTraitEquilibrium | None = None,
            pressure_support: PressureSupport | None = None,
            fluid: tuple[str, ...] = (),
            systemic: bool = True,
            places: Mapping[str, Sequence[tuple[str | int, ...]]] = {}
    ):
        """
        traits_, prefixes, amplitudes and opacity_lines are as those of
        Nodal. equilibrium is its vertical equilibrium, if any
        (see traits.DispersionEquilibrium; not in traits_, as the
        kernels do not evaluate it), height the vertical equilibrium of
        its thickness, if any (see traits.RHTraitEquilibrium: that of
        its density height traits, if thick, and not drawn, if thin),
        pressure_support how the rotation of its velocity trait 'mass'
        is corrected for its pressure, if at all, and fluid the names of
        the mass disks whose densities they take, if given (see Disk).
        With velocity traits, it has a systemic velocity if systemic
        (not dust, which moves only for the vertical equilibrium of its
        thickness). places are as those of Nodal.
        """
        super().__init__(
            TRAIT_KINDS, rnodes, rstep, interp, traits_, prefixes,
            amplitudes, opacity_lines, places)
        self._loose = loose
        self._tilted = tilted
        self._equilibrium = equilibrium
        self._height = height
        self._pressure_support = pressure_support
        self._fluid = tuple(fluid)

        # Make descs for the geometric parameters. There is no systemic
        # velocity without velocity traits, or of dust (see systemic).
        switches = dict(loose=loose, tilted=tilted)
        self._geometry_isnw = {
            name: switches[switch] for name, switch in GEOMETRY_PARAMS.items()}
        self._geometry_pdescs = {
            name: geometry_pdesc(
                name, len(rnodes) if self._geometry_isnw[name] else None)
            for name in GEOMETRY_PARAMS
            if name != 'vsys' or (self.traits('vpt') and systemic)}
        # Without those that the model gives
        self._pdescs = self._geometry_pdescs | self._traits.pdescs()

    def loose(self) -> bool:
        """
        Check whether its centre and systemic velocity are node-wise.
        """
        return self._loose

    def tilted(self) -> bool:
        """
        Check whether its position angle and inclination are node-wise.
        """
        return self._tilted

    def geometry_pdescs(self) -> dict[str, ParamDesc]:
        """
        Return the descriptions of the parameters of its geometry, by
        name (see Nodal.geometry_pdescs): of its value, or of
        its values at the nodes (see geometry_nodewise).
        """
        return self._geometry_pdescs

    def geometry_nodewise(self) -> dict[str, bool]:
        """
        Return whether each parameter of its geometry is node-wise (of a
        disk that is loose or tilts), by name.
        """
        return dict(self._geometry_isnw)

    def displacement(self) -> float:
        """
        Return the largest displacement of its midplane by its vertical
        distortions (arcsec).
        """
        return sum(trait.zmax() for trait in self.traits('zpt'))

    def light_height(self) -> float:
        """
        Return the largest height of its light above the plane of a ring
        (arcsec): that of its height traits, displaced; 0 if it is thin.
        """
        return super().light_height() + self.displacement() \
            if self.traits('rht') else 0.0

    def equilibrium(self) -> DispersionEquilibrium | None:
        """
        Return its vertical equilibrium, if any
        (see traits.DispersionEquilibrium): its galaxy gives its plans
        the dispersion of the equilibrium at its subnodes
        (see DiskState).
        """
        return self._equilibrium

    def height_equilibrium(self) -> RHTraitEquilibrium | None:
        """
        Return the vertical equilibrium of its thickness, if any
        (see traits.RHTraitEquilibrium): its galaxy gives the scale
        heights of the equilibrium at its subnodes (see DiskState).
        """
        return self._height

    def balance_gravity(self) -> str | None:
        """
        Return the gravity that its vertical equilibrium balances, of
        its dispersion or of its thickness (see traits.BalanceGravity),
        if it has one.
        """
        equilibrium = self._equilibrium if self._equilibrium is not None \
            else self._height
        return None if equilibrium is None else equilibrium.gravity()

    def height_params(self) -> tuple[str, ...]:
        """
        Return the parameters that are not in pdescs, but whose values
        are the scale heights of the vertical equilibrium of its
        thickness at its subnodes (of a thick disk, which draws it),
        which its galaxy gives (see DiskState).
        """
        return self._traits.height_params()

    def pressure_support(self) -> PressureSupport | None:
        """
        Return its pressure support, if any (see traits.VPTraitMass).
        """
        return self._pressure_support

    def fluid(self) -> tuple[str, ...]:
        """
        Return the names of the mass disks of its fluid, if given
        (see Disk): the densities that its pressure support takes, and
        the surface density of its equilibrium 'sheet'.
        """
        return self._fluid

    def galaxy_fluid(self, followers: tuple[str, ...]) -> tuple[str, ...]:
        """
        Return the names of the mass disks of its fluid in its galaxy,
        where the mass components of the given names follow it
        (see ComponentLinks): those that it names, or else, of its
        equilibrium 'sheet', those that follow it (mass disks, which
        alone follow disks); none otherwise.
        """
        if self._fluid or self.balance_gravity() != 'sheet':
            return self._fluid
        return followers

    def trait_params(self, kind: str) -> TraitParams:
        """
        Return the parameters of the traits of one kind (TraitParams).
        """
        return self._traits.params(kind)

    def geometry_at(
            self, params: ParamValues, R: np.ndarray, which: str
    ) -> np.ndarray:
        """
        Return a parameter of its geometry (which: e.g. 'posa' or
        'incl', degrees, or 'xpos' or 'ypos', arcsec) at the radii R
        (arcsec), as it is evaluated: of a disk that tilts (or wanders),
        its values at the nodes interpolated to the subnodes
        (see interp), linearly between them, and beyond them their first
        or last values; else its one value.
        """
        values = params[which]
        if not self._geometry_isnw[which]:
            return np.full(np.shape(R), float(values))
        subrnodes = self.subrnodes()
        at_subnodes = self._interp(self._rnodes, values)(subrnodes)
        return np.interp(R, subrnodes, at_subnodes)

    def trait_inputs(self, state: DiskState | None) -> ParamValues:
        """
        Return the values of the parameters of its traits that its
        galaxy gives (see traits.Trait.from_galaxy), by name: those of
        the state (see DiskState.inputs); and of those that it does not
        have (e.g. in the profiles that its galaxy takes before it gives
        them, which do not depend on them), NaN, but the tables of its
        density waves, 0 (its profiles take their azimuthal means, which
        are 0 whatever their tables).
        """
        missing = {}
        for kind in self._traits.kinds():
            params = self._traits.params(kind)
            missing |= {
                name: np.full(params.pdescs[name].size(), np.nan)
                for name in (*params.circular_velocity,
                             *params.rotation_factor, *params.height,
                             *params.image)}
            missing |= {
                name: np.zeros(params.pdescs[name].size())
                for name in params.wave}
        return missing if state is None else missing | state.inputs()

    def pdescs(self) -> dict[str, ParamDesc]:
        return self._pdescs

    def circular_velocity_params(self) -> dict[str, tuple[float, ...]]:
        """
        Return the parameters that are not in pdescs, but whose values
        are the circular velocity of the mass of their galaxy at the
        given radii (arcsec), by name, which its galaxy gives
        (see DiskState).
        """
        return self._traits.circular_velocity_params()

    def uses_mass(self) -> bool:
        """
        Check whether it takes anything from the mass of its galaxy,
        when there is one: it rotates in it
        (see circular_velocity_params), or its vertical equilibrium
        balances its gravity (all but 'rotation',
        see traits.BalanceGravity).
        """
        return bool(self.circular_velocity_params()) \
            or self.balance_gravity() not in (None, 'rotation')

    def needs(
            self, label: str, followers: tuple[str, ...]
    ) -> tuple[Need, ...]:
        """
        Return what it needs from its galaxy (see Need), as the disk of
        the component that messages mention by the given label (see
        Component.mention), which the mass components of the given names
        follow (see galaxy_fluid): the mass, for its
        velocity traits 'mass', the fluid that it names and its vertical
        equilibrium (but 'rotation', which takes the rotation of its
        traits); the forces of the mass, for its rotation at each height
        (see rotation_factor_params) and the equilibrium 'galaxy'; and
        the densities of the fluid that it names, for its pressure
        support, and the surface densities of its fluid in its galaxy
        (those that it names, or the mass disks that follow it), for the
        equilibrium 'sheet'.
        """
        needs: list[Need] = []
        if self.circular_velocity_params():
            needs.append(Need(
                Capability.MASS,
                f"the 'mass' velocity traits of {label} need the mass of "
                f"their galaxy"))
        if self._fluid:
            needs.append(Need(
                Capability.MASS,
                f"the fluid of {label} names mass disks: it needs the mass "
                f"of its galaxy"))
        if (support := self._pressure_support) is not None \
                and self._fluid:
            # Of a thin disk, the surface density of its fluid, as its
            # own, see DiskStage
            surface = not self.traits('rht')
            kind = 'surface density' if surface else 'density'
            needs.append(Need(
                Capability.MASS,
                f"the {support.type()} pressure support of {label} takes "
                f"the {kind}", self._fluid, surface, True))
        if self.rotation_factor_params():
            needs.append(Need(
                Capability.FORCES,
                f"the rotation at each height of {label} takes the radial "
                f"force of the gravity of its galaxy off its plane"))
        gravity = self.balance_gravity()
        if gravity in (None, 'rotation'):
            return tuple(needs)
        what = f"the vertical equilibrium {gravity!r} of {label}"
        needs.append(Need(
            Capability.MASS, f"{what} needs the mass of its galaxy"))
        if gravity == 'galaxy':
            needs.append(Need(
                Capability.FORCES,
                f"{what} takes the vertical force of the gravity of its "
                f"galaxy"))
            return tuple(needs)
        # 'sheet': the surface density of its fluid, a self-gravitating
        # sheet
        if fluid := self.galaxy_fluid(followers):
            needs.append(Need(
                Capability.MASS, f"{what} takes the surface density", fluid,
                True, True))
        needs.append(Need(
            Capability.SHEETS,
            f"{what} takes the vertical structure of self-gravitating sheets "
            f"in Newtonian gravity"))
        return tuple(needs)

    def pressure_supported_params(self) -> dict[str, PressureSupport]:
        """
        Return how those of its circular velocity parameters
        (see circular_velocity_params) whose values are corrected for
        its pressure are corrected, by their names: all of them, if it
        has a pressure support (see traits.VPTraitMass).
        """
        support = self._pressure_support
        return {} if support is None else dict.fromkeys(
            self.circular_velocity_params(), support)

    def pressure_corrects_traits(self) -> bool:
        """
        Return whether its pressure support corrects the rotation of its
        tangential velocity traits, as the kernels evaluate them
        (see DiskState.pressure): if it has one and no velocity trait
        'mass', whose rotation takes it instead
        (see pressure_supported_params).
        """
        return self._pressure_support is not None \
            and not self.circular_velocity_params()

    def rotation_factor_params(self) -> dict[str, float]:
        """
        Return the parameters that are not in pdescs, but whose values
        are the factors of the rotation in the gravity of their galaxy
        at a height, at the subnodes: their heights (arcsec), by name
        (see traits.VHTraitMass), which its galaxy gives
        (see DiskState).
        """
        return self._traits.rotation_factor_params()

    def wave_params(self) -> tuple[str, ...]:
        """
        Return the names of the parameters that are not in pdescs, but
        whose values are the tables of a density wave in its rotation,
        at its subnodes, which its galaxy computes
        (see traits.VPTraitSpiral; see DiskState).
        """
        return self._traits.wave_params()

    def image_params(self) -> tuple[str, ...]:
        """
        Return the names of the parameters that are not in pdescs, but
        whose values are the face-on light of an image, which its galaxy
        makes (see traits.RPTraitImage; see DiskState).
        """
        return self._traits.image_params()

    @abc.abstractmethod
    def plan(
            self,
            driver: Driver,
            nlines: int,
            dtype: np.dtype,
            opacity_rows: Sequence[int] | None = None,
            turn: Turn | None = None
    ) -> DiskPlan:
        """
        Plan the evaluation of the disk on the given driver and dtype (a
        DiskPlan), which owns the memory it needs. nlines is the number
        of emission lines it adds to spectral cubes (0 without them),
        and opacity_rows has the row of the line of each trait of line
        opacity among them, or -1 for a line that is not evaluated (all
        -1 if None). turn is the turn of its galaxy, if that is seen
        from another side.
        """


class DiskPlan(BufferedPlan):
    """
    The evaluation of a disk on a driver and dtype: the native
    description of the disk, and its parameter values (geometry and
    traits, and the values of its emission lines) in one buffer
    (see BufferedPlan).
    """

    def __init__(
            self,
            disk: NodalDisk,
            driver: Driver,
            nlines: int,
            dtype: np.dtype,
            opacity_rows: Sequence[int] | None = None,
            turn: Turn | None = None
    ):
        # The number of values of each group of parameters: one value
        # for each subnode for node-wise geometric parameters, and the
        # values of all the traits of each kind
        nsubrnodes = len(disk.subrnodes())
        nodewise = disk.geometry_nodewise()
        sizes = {
            name: nsubrnodes if nodewise[name] else 1
            for name in disk.geometry_pdescs()}
        sizes |= disk.nodal_traits().sizes()
        # The dispersion of the vertical equilibrium at each subnode
        sizes['deq'] = nsubrnodes if disk.equilibrium() is not None else 0
        # The pressure support of the tangential traits at each subnode
        sizes['vpress'] = nsubrnodes if disk.pressure_corrects_traits() \
            else 0
        # The sines and cosines of posa and incl, for the search of the
        # rings through each point of a loose or tilted disk (and
        # through each voxel of a thick disk whose midplane is
        # displaced), and the bounds of that search
        sizes['posa_incl_sincos'] = 4 * sizes['posa']
        # The azimuths of the lines of nodes of a disk that is seen from
        # another side, and the inclinations before the turn, for its
        # velocities along the line of sight
        if turn is not None:
            sizes['theta0'] = sizes['posa']
            if any(t.direction() == 'los' for t in disk.traits('vpt')):
                sizes['incl0'] = sizes['posa']
        sizes['ring_bounds'] = 6
        super().__init__(
            driver, dtype, sizes, nlines, bool(disk.traits('opt')))
        buffer = self._buffer

        # Describe the disk to the native module: its (sub)nodes, the
        # device memory of its geometric parameters, and its traits
        # (with the row of the line of each trait of line opacity)
        self._native_disk = driver.native_class('Disk', dtype)(
            loose=disk.loose(),
            tilted=disk.tilted(),
            rnodes=driver.mem_copy_h2d(np.array(disk.subrnodes(), dtype)),
            **{name: buffer.device(name)
               if name in disk.geometry_pdescs() else None
               for name in GEOMETRY_PARAMS},
            **native_traits(
                driver, dtype, disk.nodal_traits(), buffer, opacity_rows),
            theta0=buffer.device('theta0') if 'theta0' in sizes else None,
            incl0=buffer.device('incl0') if 'incl0' in sizes else None,
            posa_incl_sincos=buffer.device('posa_incl_sincos'),
            ring_bounds=buffer.device('ring_bounds'),
            deq=buffer.device('deq')
            if disk.equilibrium() is not None else None,
            deq_vertical=disk.equilibrium() is not None
            and disk.equilibrium().direction() == 'ver',
            vpress=buffer.device('vpress')
            if disk.pressure_corrects_traits() else None)
        self._disk = disk
        self._turn = turn
        self._displacement = disk.displacement()
        self._light_height = disk.light_height()

    def evaluate(
            self,
            params: ParamValues,
            grid: NativeGrid,
            outputs: dict[str, DeviceArray | None],
            out_extra: dict[str, Any] | None,
            density_key: str,
            lines: np.ndarray | None = None,
            rdata_scale: float = 1.0,
            image_scale: float = 1.0,
            state: ComponentState | None = None,
            point: PixelPoint = PIXEL_CENTRE
    ) -> None:
        state = typing.cast(DiskState | None, state)
        # (before the parameters are written: they evaluate its traits)
        peaks = self.peaks(params, grid)
        if self._disk.equilibrium() is not None:
            self._buffer.host('deq')[:] = state.equilibrium
        if self._disk.pressure_corrects_traits():
            self._buffer.host('vpress')[:] = state.pressure
        params = self._write_params(
            dict(params) | self._disk.trait_inputs(state), lines)
        self._evaluate_native(
            lambda *native: self._impl_evaluate(params, *native),
            grid, point, peaks, outputs, out_extra, density_key, rdata_scale,
            image_scale, velocity=bool(self._disk.traits('vpt')),
            dispersion=bool(self._disk.traits('dpt')))

    def peaks(self, params: ParamValues, grid: NativeGrid) -> Sequence[Peak]:
        disk = self._disk
        cores = disk.cores(disk.trait_inputs(None) | dict(params))
        if cores is None:
            return ()
        r, width = cores.r, cores.width
        posa, incl = (
            disk.geometry_at(params, r, name) for name in ('posa', 'incl'))
        if not disk.traits('rht'):
            # A thin disk is seen narrower along its minor axis
            tilt = np.cos(np.radians(incl))
            if self._turn is not None:
                tilt = self._turn.vectors(
                    *disk_to_sky(0, 0, 1, 0, 0, posa, incl))[2]
            width = width * np.abs(tilt)
        if not (width < widest_peak(grid)).any():
            return ()
        # Where they are from the centres of their rings
        theta = np.radians(cores.theta)
        height = 0.0
        if disk.traits('zpt'):
            height = self.evaluate_polar_traits(
                params, 'zpt', r, cores.theta).sum(axis=0)
        x, y, z = disk_to_sky(
            r * np.cos(theta), r * np.sin(theta), height, 0, 0, posa, incl)
        if self._turn is not None:
            x, y, z = self._turn.vectors(x, y, z)
        xpos, ypos = (
            disk.geometry_at(params, r, name) for name in ('xpos', 'ypos'))
        return [Peak(*peak) for peak in zip(xpos + x, ypos + y, z, width)]

    def evaluate_polar_traits(
            self,
            params: ParamValues,
            kind: str,
            r: npt.ArrayLike,
            theta: npt.ArrayLike,
            incl: float | None = None
    ) -> np.ndarray:
        """
        Evaluate each polar trait of one kind at points of the plane of
        the disk, as the disk is evaluated: with the node-wise
        parameters at the subnodes, and beyond the last, with the tails
        of the density traits (see traits.RPTrait.tail_scale) and the
        node-wise values of the last subnode.

        Parameters
        ----------
        params : ParamValues
            The parameters of the disk (see NodalDisk.pdescs).
        kind : str
            The kind of the polar traits: 'rpt', 'vpt', 'dpt', 'zpt' or
            'spt' (see TRAIT_KINDS).
        r, theta : array_like
            The radius (arcsec) and azimuth (degrees) of each point in
            the plane of the disk (see traits), broadcast together.
        incl : float, optional
            The inclination (degrees) at which the velocity traits
            ('vpt') project their velocities on the line of sight;
            without it, their speeds, each along its direction. For them
            only.

        Returns
        -------
        np.ndarray
            The values: one row for each trait, of the shape of the
            points.

        Raises
        ------
        ValueError
            If kind is not a kind of polar traits, the disk has no
            traits of the kind, or incl is given for traits other than
            the velocity traits.
        """
        r, theta = np.broadcast_arrays(r, theta)
        return self._evaluate_traits(
            self._backend.disk_ptraits_evaluate, params, kind,
            dict(r=r, theta=theta), incl=incl)

    def evaluate_height_traits(
            self,
            params: ParamValues,
            kind: str,
            r: npt.ArrayLike,
            z: npt.ArrayLike
    ) -> np.ndarray:
        """
        Evaluate each height trait of one kind at points of the plane of
        the disk, as the disk is evaluated: with the node-wise
        parameters at the subnodes, and beyond the last, their values
        there.

        Parameters
        ----------
        params : ParamValues
            The parameters of the disk (see NodalDisk.pdescs).
        kind : str
            The kind of the height traits: 'rht', 'vht' or 'dht'
            (see TRAIT_KINDS).
        r, z : array_like
            The radius (arcsec) of each point, and its height (arcsec)
            above the midplane (see traits), broadcast together.

        Returns
        -------
        np.ndarray
            The values: one row for each trait, of the shape of the
            points.

        Raises
        ------
        ValueError
            If kind is not a kind of height traits, or the disk has no
            traits of the kind.
        """
        r, z = np.broadcast_arrays(r, z)
        return self._evaluate_traits(
            self._backend.disk_htraits_evaluate, params, kind,
            dict(r=r, z=z))

    def _write_params(
            self, params: ParamValues, lines: np.ndarray | None = None
    ) -> ParamValues:
        """
        Write the parameter values into the host memory, with the
        node-wise parameters at the subnodes (interpolated if given at
        the nodes), and the values of the lines if given, and copy them
        to the device at once. Return the parameters with the node-wise
        values at the subnodes (a new dict: the caller's arrays are not
        modified).
        """
        disk = self._disk
        buffer = self._buffer
        # The values of the vertical distortion traits at the subnodes,
        # for the bounds of the search (before they are written, which
        # replaces those given at the nodes)
        displacements = [
            (trait.order(), values) for trait, values in zip(
                disk.traits('zpt'), disk.trait_values('zpt', params))]
        params = dict(params)
        nodewise = disk.geometry_nodewise()
        for name, pdesc in disk.geometry_pdescs().items():
            sampling = 'rings' if nodewise[name] else None
            fill_param_values(
                buffer.host(name), params, {name: pdesc}, {name: sampling},
                disk.rnodes(), disk.subrnodes(), disk.interp())
        disk.nodal_traits().fill(buffer, params)
        self._write_lines(lines)
        theta0 = self._write_turn()
        posa, incl, xpos, ypos = (
            buffer.host(name).astype(np.float64)
            for name in ('posa', 'incl', 'xpos', 'ypos'))
        posa, incl = np.deg2rad(posa), np.deg2rad(incl)
        buffer.host('posa_incl_sincos').reshape(-1, 4)[...] = \
            np.column_stack(
                [np.sin(posa), np.cos(posa), np.sin(incl), np.cos(incl)])
        # The bounds of the search (see the native
        # DiskArgs::ring_bounds; a disk that is not loose or tilted has
        # one value of each)
        buffer.host('ring_bounds')[...] = (
            np.min(np.abs(np.cos(incl))),
            np.max(np.hypot(xpos - xpos[0], ypos - ypos[0])),
            np.max(np.hypot(np.diff(xpos), np.diff(ypos)), initial=0),
            np.max(np.abs(np.diff(incl)) + np.abs(np.diff(posa)), initial=0),
            self._light_height,
            _height_slope_bound(
                np.asarray(disk.subrnodes(), float), posa, incl, theta0,
                xpos, ypos, displacements, self._displacement))
        buffer.copy_to_device()
        return params

    def _write_turn(self) -> np.ndarray:
        """
        Turn the orientation of the rings in the host memory, if the
        galaxy is seen from another side (see Turn.rings). Return the
        azimuths of their lines of nodes (radians; 0 without a turn).
        """
        if self._turn is None:
            return np.zeros(1)
        buffer = self._buffer
        posa, incl = buffer.host('posa'), buffer.host('incl')
        if 'incl0' in buffer:
            buffer.host('incl0')[:] = incl
        rings = self._turn.rings(posa, incl)
        posa[:], incl[:] = rings.posa, rings.incl
        buffer.host('theta0')[:] = rings.theta0
        return np.deg2rad(rings.theta0)

    def _evaluate_traits(
            self,
            function: Callable[..., None],
            params: ParamValues,
            kind: str,
            points: dict[str, np.ndarray],
            **options: Any
    ) -> np.ndarray:
        """
        Evaluate the traits of one kind with a native function of traits
        at points (see _nodal.evaluate_native_traits), of the values of
        the parameters of the disk.
        """
        # The values that the galaxy gives, if not in params: no
        # profile of the traits depends on them,
        # see NodalDisk.trait_inputs
        self._write_params(self._disk.trait_inputs(None) | dict(params))
        return evaluate_native_traits(
            self._driver, self._dtype, function, self._native_disk,
            self._disk.nodal_traits(), kind, points, **options)

    @abc.abstractmethod
    def _impl_evaluate(
            self,
            params: ParamValues,
            grid: Any,
            outputs: Any
    ) -> None:
        """
        Evaluate the disk on the native grid, into the native outputs
        (see _evaluate_native). params has the values of the node-wise
        parameters at the subnodes.
        """


def _height_slope_bound(
        radii: np.ndarray,
        posa: np.ndarray,
        incl: np.ndarray,
        theta0: np.ndarray,
        xpos: np.ndarray,
        ypos: np.ndarray,
        displacements: Sequence[tuple[int, Mapping[str, np.ndarray]]],
        zeta_max: float
) -> float:
    """
    Return a bound of the change of the height of a point of a disk
    above the midplane of its ring per unit of depth along the line of
    sight: of |area / volume| of the native gmodel_disk_jacobian, by
    which the evaluation skips the pieces of the lines of sight far from
    the light of a thick disk (see SmdiskVoxel::piece). The disk has its
    subnodes at radii, its position angle, its inclination, the azimuth
    of its line of nodes (theta0, see Turn.rings; all in radians) and
    its centre at each (or one of each, if it is not tilted or loose),
    and its vertical distortions: of each, its order m and the values of
    its parameters at the subnodes, a and p (degrees, of an order above
    0), of a displacement a(r) cos(m (theta - p(r))) (see
    traits.ZPTrait), and of all, zeta_max, the largest displacement. In
    the interval of two subnodes, of the terms of gmodel_disk_jacobian
    bounded by their largest absolute values there (r at most the outer
    subnode),

        |area / volume|
        <= 1 + (|(d/dr)_z| + |(d/dr)_x| |dzeta_theta| / r) / volume

    and beyond the last subnode, where the disk keeps its geometry and
    its displacement keeps a and p, 1 + |dzeta_theta| / r. Infinite if
    the volume can vanish, or a displacement of an order above 0 is not
    0 at the centre (where |dzeta_theta| / r is not bounded).
    """
    dr = np.diff(radii)
    outer = radii[1:]

    def slope(values: np.ndarray) -> np.ndarray:
        # The absolute slope of node-wise values in each interval (0 for
        # one value: a geometry that does not change)
        return np.abs(np.diff(np.broadcast_to(values, radii.shape))) / dr

    dposa, dincl = slope(posa), slope(incl)
    dcentre = np.hypot(slope(xpos), slope(ypos))
    # The slopes of the displacements: |dzeta_r| and |dzeta_theta| / r
    dzeta_r = np.zeros_like(dr)
    dzeta_theta = np.zeros_like(dr)
    tail = 1.0
    for order, values in displacements:
        dzeta_r += slope(values['a'])
        a = np.abs(values['a'])
        if order:
            dzeta_r += order * np.maximum(a[:-1], a[1:]) * (
                slope(np.deg2rad(values['p'])) + slope(theta0))
            # (|a| / r is largest at an end of an interval, a linear)
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(
                    radii > 0, a / radii, np.where(a > 0, np.inf, 0))
            dzeta_theta += order * np.maximum(ratio[:-1], ratio[1:])
            tail += order * ratio[-1]
    volume = 1 - dcentre - zeta_max * (dposa + dincl)
    drz = dcentre + outer * (dincl + dposa) + dzeta_r
    drx = 1 + dcentre + dposa * (zeta_max + outer)
    with np.errstate(divide='ignore', invalid='ignore'):
        bound = np.where(
            volume > 0, 1 + (drz + drx * dzeta_theta) / volume, np.inf)
    return float(max(np.max(bound, initial=1.0), tail))
