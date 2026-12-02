"""
The part of a disk in the stage of its galaxy (DiskStage): the face-on
light of its image traits, its density for the mass that follows it, and
what its galaxy gives it (DiskState): the dispersion of its vertical
equilibrium, its rotation in the gravity of the mass (with its pressure
support), the factors of that rotation at heights, and the tables of its
density waves.
"""

import dataclasses
from collections.abc import Callable, Sequence

import astropy.units as u
import numpy as np
import scipy.integrate
from astropy.table import Table

from gbkfit.constants import G
from gbkfit.driver import Driver
from gbkfit.params import ModelEvaluationError, ParamValues
from ...extras import Extras
from ...mass import MassContext, MassModel
from ...mass.sky import RingGeometry
from .._images import ImageMaps
from .._units import mass_per_unit
from ..base import (
    ComponentLinks, ComponentStage, ComponentState, Frame, GalaxyMass,
    SkyPlacements)
from ..roles import Light
from ._nodal import NodalDisk, DiskPlan
from ._profiles import (
    NodalDiskDensity, density_waves, dispersion, jeans_dispersions,
    pressure_support, rms_heights, rotation, surface_density)


__all__ = [
    'DiskStage',
    'DiskState',
    'plan_disk_stage'
]


# The descriptions of the extra outputs (see DiskStage.state)
_ROTATION_DESCRIPTION = (
    "The rotation that the gravity of the galaxy gives a parameter of the "
    "component, at its radii in the plane of the disk (radius, arcsec; "
    "radius_kpc): the Newtonian circular velocity of each component of the "
    "mass (vcirc_<name>, km/s; negative where it pulls outwards) and of "
    "all (vnewton), the circular velocity in the gravity of the galaxy "
    "(vcirc), with pressure support its term (pressure, (km/s)^2), and the "
    "rotation given (vrot, km/s).")
_EQUILIBRIUM_DESCRIPTION = (
    "The vertical equilibrium of the disk of the component at its "
    "subnodes (radius, arcsec): its rms height (height, arcsec), what the "
    "equilibrium takes there (the circular velocity, vcirc, km/s, or the "
    "surface density, surface_density, Msun/kpc^2), and the velocity "
    "dispersion that holds it up (sigma, km/s).")
_GALAXY_HEIGHT_DESCRIPTION = (
    "The vertical equilibrium of the thickness of the disk of the "
    "component in the force of the mass of the galaxy, at its subnodes "
    "(radius, arcsec): the rms height of its profile (height, arcsec), the "
    "share of its column within a height step of its zmax (edge: what "
    "zmax cuts, if not small), and the vertical dispersion that holds it "
    "up (sigma, km/s).")
_PRESSURE_DESCRIPTION = (
    "The pressure support of the disk of the component, which corrects "
    "the rotation of its tangential velocity traits, at its subnodes "
    "(radius, arcsec): the rotation of the traits (vcirc, km/s), the "
    "pressure ((R / rho) d(rho sigma^2)/dR, pressure, (km/s)^2) and the "
    "rotation corrected for it, sign(vcirc) sqrt(max(0, vcirc^2 + "
    "pressure)) (vrot, km/s).")
_HEIGHT_DESCRIPTION = (
    "The vertical equilibrium of the thickness of the disk of the "
    "component at its subnodes (radius, arcsec): the scale height of its "
    "profile (height, arcsec), what the equilibrium takes there (the "
    "rotation, vcirc, km/s, or the surface density of its fluid, "
    "surface_density, Msun/kpc^2), and the vertical dispersion that holds "
    "it up (sigma, km/s).")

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


class _DiskRings:
    """
    Where the rings of a disk are on the sky (see mass.RingPlacement),
    at the values of all its parameters (by its own names), in a galaxy
    of the given length of an arcsec (kpc), with a plan of it, which
    evaluates its vertical distortions (if any; None without them).
    """

    def __init__(
            self,
            disk: NodalDisk,
            plan: DiskPlan | None,
            values: ParamValues,
            kpc_per_arcsec: float
    ):
        self._disk = disk
        self._plan = plan
        self._values = values
        self._kpc_per_arcsec = kpc_per_arcsec

    def rings(self, radii: np.ndarray) -> RingGeometry:
        """
        Return the geometry of the rings of the disk at the radii (kpc,
        in their planes; see mass.RingPlacement): its centre and
        orientation as it draws them (see NodalDisk.geometry_at), and
        the lift and the tilt of its vertical distortions of orders 0
        and 1, of their displacements at the azimuths 0, 90, 180 and 270
        degrees (z = lift + tilt_x x + tilt_y y in the plane of the
        ring: lift = (z0 + z180) / 2, tilt_x = (z0 - z180) / 2R, tilt_y
        = (z90 - z270) / 2R; no tilt at R = 0). Those of higher orders
        are left out: the rings that they distort are not ellipses on
        the sky (see Disk.rings_gap; the plane of the innermost ring,
        which the mass can lie in, does not take them).
        """
        disk, values = self._disk, self._values
        kpc = self._kpc_per_arcsec
        radii = np.asarray(radii, dtype=float)
        r = radii / kpc
        frame = disk.frame_params()
        x, y, posa, incl = (
            disk.geometry_at(values, r, name)
            for name in (frame.x, frame.y, frame.posa, frame.incl))
        lift = np.zeros_like(r)
        tilt_x = np.zeros_like(r)
        tilt_y = np.zeros_like(r)
        rows = [k for k, trait in enumerate(disk.traits('zpt'))
                if trait.order() <= 1]
        if rows:
            z = self._plan.evaluate_polar_traits(
                values, 'zpt', r[:, None], np.array([0.0, 90.0, 180.0, 270.0])
            )[rows].sum(axis=0) * kpc
            lift = (z[:, 0] + z[:, 2]) / 2
            twice = 2 * radii
            nonzero = twice > 0
            tilt_x = np.divide(
                z[:, 0] - z[:, 2], twice, out=tilt_x, where=nonzero)
            tilt_y = np.divide(
                z[:, 1] - z[:, 3], twice, out=tilt_y, where=nonzero)
        return RingGeometry(
            x * kpc, y * kpc, posa, incl, lift, tilt_x, tilt_y)


def plan_disk_stage(
        disk: NodalDisk,
        light: Light | None,
        driver: Driver,
        sky_origin: tuple[float, float] | None,
        links: ComponentLinks,
        label: str
) -> DiskStage | None:
    """
    Plan the part of a disk of the given light in the stage of its
    galaxy (see Component.plan_stage), of its links to the mass, if it
    takes anything from the galaxy (the circular velocity of the mass,
    an equilibrium, the pressure support of its tangential traits,
    density waves, the light of image traits) or the mass follows it;
    None otherwise.
    """
    takes = disk.circular_velocity_params() \
        or disk.balance_gravity() is not None \
        or disk.pressure_corrects_traits() or disk.wave_params() \
        or disk.image_params()
    if not (takes or links.followed):
        return None
    return DiskStage(
        disk, label, driver, sky_origin, links,
        mass_per_unit(light) if links.followed else None)


class DiskStage(ComponentStage):
    """
    The part of a disk in the stage of its galaxy (see GalaxyStage):
    where its rings are (see Placed), the face-on light of its image
    traits (see ImageMaps), its density, which the mass of the galaxy
    can follow (see NodalDiskDensity), and what the galaxy gives it
    (see state): the circular velocity of the mass at the radii of the
    parameters of its velocity trait 'mass'
    (see NodalDisk.circular_velocity_params), with its pressure support,
    if it has one (see NodalDisk.pressure_supported_params), and at each
    height, where its traits ask for it (the velocity height trait
    'mass', see NodalDisk.rotation_factor_params); the dispersion of its
    vertical equilibrium at its subnodes, if it has one
    (see traits.DispersionEquilibrium): in the rotation of its traits
    ('rotation'), in the vertical force of the mass ('galaxy'), or in
    the surface density of its fluid ('sheet'); its pressure support at
    its subnodes, without the velocity trait 'mass'
    (see NodalDisk.pressure_corrects_traits); and the tables of its
    density waves (the traits 'spiral', see NodalDisk.wave_params), in
    its rotation, at its subnodes: its state (see DiskState).

    Its profiles are sampled on the given driver and in float64,
    whatever the drivers and dtypes of the observations (pressure
    support and density waves differentiate them, which float32 makes
    noisy), when the mass follows it, it has pressure support, density
    waves or an equilibrium; the rest is on the host.

    Parameters
    ----------
    disk : NodalDisk
        The disk.
    label : str
        The name of its component, or its position (e.g. 'component0'),
        for the messages.
    driver : Driver
        The driver where it samples its profiles.
    sky_origin : tuple of float, optional
        The RA and Dec (degrees) of the origin of the frame of the
        parameters of the galaxy, which its image traits need
        (see ImageMaps).
    links : ComponentLinks
        Its links to the mass of its galaxy: the mass components that
        follow its density, which give its fluid
        (see NodalDisk.galaxy_fluid).
    mass_per_unit : float, optional
        The mass of a unit of its density (see mass_per_unit), if it has
        a unit.

    Raises
    ------
    ValueError
        If it has an image trait, but there is no sky origin.
    """

    def __init__(
            self,
            disk: NodalDisk,
            label: str,
            driver: Driver,
            sky_origin: tuple[float, float] | None,
            links: ComponentLinks,
            mass_per_unit: float | None
    ):
        self._disk = disk
        self._label = label
        self._followed = followed = links.followed
        height = disk.height_equilibrium()
        self._balanced = links.layer and height is not None \
            and height.gravity() == 'galaxy'
        self._fluid = disk.galaxy_fluid(links.followers)
        self._mass_per_unit = mass_per_unit
        self._images = None if not disk.image_params() \
            else ImageMaps(disk, label, sky_origin)
        sampled = followed or disk.balance_gravity() is not None \
            or disk.wave_params() or disk.pressure_support() is not None
        self._plan = disk.plan(driver, 0, np.float64) if sampled else None
        # The plan that evaluates its vertical distortions where its
        # rings place the mass on the sky (see place): its plan, or one
        # made at the first placement, for that alone
        self._driver = driver
        self._rings_plan = self._plan

    def thickness(
            self, values: ParamValues, mass: GalaxyMass
    ) -> ParamValues:
        """
        Return the scale heights of the vertical equilibrium 'sheet' of
        the thickness of its disk at its subnodes, if it draws one
        (see _height_scales; by the names of their parameters,
        see NodalDisk.height_params), in the mass of its galaxy as it is
        built (see Thickened): of the surface density of its fluid,
        which does not take them ('rotation' is of a galaxy without
        mass, and the layer of 'galaxy' that the mass follows is solved
        with the field, see Balanced).
        """
        height = self._disk.height_equilibrium()
        if not self._disk.height_params() or height.gravity() != 'sheet':
            return {}
        return self._heights(values, mass, None)

    def balanced(self) -> bool:
        """
        Check whether the thickness of its disk is the vertical
        equilibrium 'galaxy', and a mass disk follows its layer
        (see Balanced).
        """
        return self._balanced

    def layer(
            self, values: ParamValues, kpc_per_arcsec: float
    ) -> _GalaxyLayer:
        """
        Return the vertical equilibrium 'galaxy' of the thickness of its
        disk (see _GalaxyLayer), at the values of its parameters, in a
        galaxy of the given length of an arcsec (kpc).
        """
        disk = self._disk
        radii = np.asarray(disk.subrnodes())
        return _GalaxyLayer(
            disk.height_equilibrium().heights(), disk.height_params(),
            radii, dispersion(
                disk, self._plan, values, radii, direction='ver'),
            self._lit(values, radii), kpc_per_arcsec)

    def light_params(self) -> tuple[str, ...]:
        """
        Return the names of all the parameters of its disk: its plan,
        which samples its density and its other profiles, writes them
        all (its state then reads none besides those of its light).
        """
        return tuple(self._disk.pdescs())

    def values(self, own: ParamValues) -> ParamValues:
        """
        Return the values of the parameters of its disk (by its own
        names), with the face-on light of its image traits, if any.
        """
        if self._images is None:
            return own
        return own | self._images.values(own)

    def density(
            self, values: ParamValues, kpc_per_arcsec: float
    ) -> NodalDiskDensity:
        return NodalDiskDensity(
            self._disk, self._plan, values, kpc_per_arcsec,
            self._mass_per_unit)

    def state(
            self,
            values: ParamValues,
            groundwork: object,
            mass: GalaxyMass | None,
            out_extra: Extras | None
    ) -> DiskState:
        """
        Return what its galaxy gives it (see the class and DiskState):
        the circular velocity at the radii of its parameters (km/s), 0
        where its square is negative and NaN where it is infinite
        (see _rotation); the factors of its rotation at the heights of
        its velocity height trait 'mass', at its subnodes
        (see _rotation_factors); the dispersion of its equilibrium at
        its subnodes (km/s); the pressure support that corrects its
        tangential velocity traits at its subnodes ((km/s)^2; 0 where it
        is not finite and the disk has no light); the tables of its
        density waves; and the face-on light of its image traits. With
        extra outputs: for each parameter of its circular velocity,
        '{parameter}_rotation', a table of its radii, in the plane of
        the disk at its midplane ('radius', arcsec; 'radius_kpc'), the
        Newtonian circular velocity of each component of the mass
        ('vcirc_{name}', km/s; signed: negative where the component
        pulls outwards) and of all ('vnewton'), the circular velocity of
        the mass in the gravity of the galaxy ('vcirc'; that of all with
        Newtonian gravity, see Gravity), and with pressure support, its
        term ('pressure', (km/s)^2), and the values given ('vrot',
        km/s); with an equilibrium, 'equilibrium', a table of its
        subnodes ('radius', arcsec), its rms height there ('height',
        arcsec), what its equilibrium takes there: the circular velocity
        ('vcirc', km/s; 'rotation') or the surface density
        ('surface_density', Msun/kpc^2; 'sheet'; none for 'galaxy'), and
        the dispersion of its equilibrium ('sigma', km/s); with the
        pressure support of its tangential traits, 'pressure', a table
        of its subnodes ('radius', arcsec), the rotation of the traits
        ('vcirc', km/s), the pressure ('pressure', (km/s)^2) and the
        rotation corrected for it ('vrot', km/s); and a warning if it
        has image traits and is near edge-on
        (see ImageMaps.warn_inclination).
        """
        disk = self._disk
        if out_extra is not None and self._images is not None:
            self._images.warn_inclination(values)
        # (the thickness before the rotation, whose pressure takes it:
        # drawn at the subnodes, or of a thin disk, at the radii of the
        # pressure)
        heights = {}
        if disk.height_params():
            heights = self._heights(values, mass, out_extra)
            values = values | heights
        elif disk.height_equilibrium() is not None and out_extra is not None:
            self._height_scales(values, mass, out_extra)
        equilibrium = None
        if disk.equilibrium() is not None:
            equilibrium = self._equilibrium(values, mass, out_extra)
        pressure = None
        if disk.pressure_corrects_traits():
            pressure = self._traits_pressure(
                values, mass, equilibrium, out_extra)
        rotation, factors = {}, {}
        if mass is not None and disk.circular_velocity_params():
            rotation = {
                name: self._mass_rotation(
                    name, radii, values, mass, equilibrium, out_extra)
                for name, radii in disk.circular_velocity_params().items()}
            if at := disk.rotation_factor_params():
                factors = self._rotation_factors(
                    at, values, mass, equilibrium)
        state = DiskState(
            rotation=rotation, rotation_factors=factors, heights=heights,
            image_light={name: values[name] for name in disk.image_params()},
            equilibrium=equilibrium, pressure=pressure)
        if disk.wave_params():
            state = dataclasses.replace(
                state, waves=density_waves(disk, self._plan, values, state))
        return state

    def placement_params(self) -> tuple[str, ...]:
        """
        Return the names of the parameters of its disk that place its
        rings (see Placed): its centre and orientation, and those of its
        vertical distortions, if any.
        """
        disk = self._disk
        frame = disk.frame_params()
        return (frame.x, frame.y, frame.posa, frame.incl,
                *disk.trait_params('zpt').pdescs)

    def frames(self, values: ParamValues) -> list[Frame]:
        """
        Return where each ring of its disk is (see Frame): its centre
        and orientation at the radius of each of its nodes.
        """
        disk = self._disk
        radii = np.asarray(disk.rnodes())
        frame = disk.frame_params()
        geometry = np.broadcast_arrays(radii, *(
            np.asarray(values[name], dtype=float)
            for name in (frame.x, frame.y, frame.posa, frame.incl)))
        return [Frame(*map(float, ring)) for ring in zip(*geometry)]

    def place(
            self,
            label: str,
            values: ParamValues,
            kpc_per_arcsec: float,
            placement: SkyPlacements
    ) -> None:
        """
        Add the rings of its disk to the placement of the mass of its
        galaxy (see Placed.place): where they are, at the values of all
        the parameters of its disk (see _DiskRings).
        """
        disk = self._disk
        if disk.traits('zpt') and self._rings_plan is None:
            self._rings_plan = disk.plan(self._driver, 0, np.float64)
        placement.add_rings(label, _DiskRings(
            disk, self._rings_plan, values, kpc_per_arcsec))

    def _mass_rotation(
            self,
            name: str,
            radii: tuple[float, ...],
            values: ParamValues,
            mass: GalaxyMass,
            equilibrium: np.ndarray | None,
            out_extra: Extras | None
    ) -> np.ndarray:
        """
        Return the rotation (km/s) that the gravity gives its parameter
        of the given name, at its radii (arcsec): of the circular
        velocity of the mass, and its pressure support, if any (with the
        dispersion of its equilibrium, if any, and of a thin disk, the
        density at its midplane per unit surface density of its undrawn
        equilibrium at the radii, if any). With extra outputs, its table
        (see state).
        """
        disk = self._disk
        kpc_per_arcsec = mass.context.kpc_per_arcsec
        R = np.asarray(radii, dtype=float) * kpc_per_arcsec
        vcirc2 = mass.field.vcirc2(R)
        v2 = vcirc2
        pressure = None
        if disk.pressure_supported_params().get(name):
            pressure = self._pressure(
                values, mass, equilibrium, np.asarray(radii, dtype=float))
            v2 = v2 + pressure
        result = _rotation(
            v2, radii, self._lit(values, radii), f"the rotation of '{name}'")
        if out_extra is not None:
            parts = mass.model.vcirc2_components(R, mass.params, mass.context)
            out_extra.add(
                f'{name}_rotation', _rotation_table(
                    np.asarray(radii, dtype=float), kpc_per_arcsec, parts,
                    vcirc2, pressure, result),
                f"Rotation curve ({name})", _ROTATION_DESCRIPTION)
        return result

    def _traits_pressure(
            self,
            values: ParamValues,
            mass: GalaxyMass | None,
            equilibrium: np.ndarray | None,
            out_extra: Extras | None
    ) -> np.ndarray:
        """
        Return the pressure support ((km/s)^2) of its disk at its
        subnodes, which corrects the rotation of its tangential velocity
        traits (see NodalDisk.pressure_corrects_traits): 0 where it is
        not finite and the disk has no light (see _rotation). With extra
        outputs, its table (see state).

        Raises
        ------
        ModelEvaluationError
            If it is not finite at a subnode with light.
        """
        disk = self._disk
        radii = np.asarray(disk.subrnodes(), dtype=float)
        pressure = self._pressure(values, mass, equilibrium, radii)
        finite = np.isfinite(pressure)
        _check_solved(
            finite, self._lit(values, radii), radii,
            "the pressure support of the tangential traits",
            "it is not finite (e.g. at a jump of the surface density of a "
            "thin disk)")
        pressure = np.where(finite, pressure, 0)
        if out_extra is not None:
            vcirc = rotation(disk, self._plan, values, radii)
            v2 = vcirc ** 2 + pressure
            kms = u.km / u.s
            table = Table()
            table['radius'] = radii * u.arcsec
            table['vcirc'] = vcirc * kms
            table['pressure'] = pressure * kms ** 2
            table['vrot'] = np.sign(vcirc) * np.sqrt(np.maximum(v2, 0)) * kms
            out_extra.add(
                'pressure', table, "Pressure support",
                _PRESSURE_DESCRIPTION)
        return pressure

    def _pressure(
            self,
            values: ParamValues,
            mass: GalaxyMass | None,
            equilibrium: np.ndarray | None,
            radii: np.ndarray
    ) -> np.ndarray:
        """
        Return the pressure support ((km/s)^2) of its disk at the radii
        (arcsec; see pressure_support), with the density of its fluid,
        if it has one (of the mass), the dispersion of its equilibrium,
        if any, and of a thin disk, the density at its midplane per unit
        surface density of its undrawn equilibrium, if any.
        """
        disk = self._disk
        density = None
        if disk.fluid():
            density = _pressure_density(
                mass.model, disk.fluid(),
                radii * mass.context.kpc_per_arcsec, mass.params,
                mass.context, surface=not disk.traits('rht'))
        midplane = None
        if (height := disk.height_equilibrium()) is not None \
                and not disk.height_params():
            midplane = height.midplane_density(
                self._height_scales(values, mass, None, radii))
        return pressure_support(
            disk, self._plan, values, radii, density, equilibrium,
            midplane=midplane)

    def _rotation_factors(
            self,
            heights: dict[str, float],
            values: ParamValues,
            mass: GalaxyMass,
            equilibrium: np.ndarray | None
    ) -> ParamValues:
        """
        Return the factors of its rotation at the heights of its
        velocity height trait 'mass' (heights, arcsec, by the names of
        their parameters), at its subnodes: v(R, z) / v(R, 0), v(R, z)^2
        = -R F_R(R, z) in the gravity of the mass, plus its pressure
        support at z, if any (see traits.VHTraitMass), with the
        dispersion of its vertical equilibrium (if any), v as _rotation
        takes it; 1 where v(R, 0) is 0.
        """
        disk = self._disk
        kpc_per_arcsec = mass.context.kpc_per_arcsec
        r = np.asarray(disk.subrnodes(), dtype=float)
        z = np.array(list(heights.values()))
        R = r * kpc_per_arcsec
        force_R, _ = mass.field.forces(R[:, None], z * kpc_per_arcsec)
        v2 = -R[:, None] * force_R
        support = next(iter(disk.pressure_supported_params().values()), None)
        if support is not None:
            density = None if not disk.fluid() else _pressure_density(
                mass.model, disk.fluid(), R, mass.params, mass.context,
                z * kpc_per_arcsec)
            v2 = v2 + pressure_support(
                disk, self._plan, values, r, density, equilibrium, z)
        v = _rotation(
            v2, r, self._lit(values, r),
            "the rotation at the heights of 'mass'")
        factors = np.divide(
            v, v[:, :1], out=np.ones_like(v), where=v[:, :1] != 0)
        return dict(zip(heights, factors.T))

    def _lit(
            self, values: ParamValues, radii: Sequence[float] | np.ndarray
    ) -> Callable[[], np.ndarray]:
        """
        Return a function that returns where its disk has light at the
        radii (arcsec), from the values of its parameters
        (see _check_solved): everywhere if it has no plan (one that
        samples its profiles, made for what takes them).
        """
        def lit() -> np.ndarray:
            if self._plan is None:
                return np.ones(len(radii), dtype=bool)
            return surface_density(self._disk, self._plan, values, radii) > 0
        return lit

    def _equilibrium(
            self,
            values: ParamValues,
            mass: GalaxyMass | None,
            out_extra: Extras | None
    ) -> np.ndarray:
        """
        Return the dispersion of the vertical equilibrium (km/s) of its
        disk at its subnodes (see traits.DispersionEquilibrium), from
        the values of its parameters and the mass of the galaxy (None
        without mass), by its gravity: 'rotation', the squared rotation
        of its tangential traits at the subnodes; 'galaxy', the vertical
        force of the mass; 'sheet', the surface density of its fluid
        (see NodalDisk.galaxy_fluid). With extra outputs, its table
        (see state).
        """
        disk = self._disk
        gravity = disk.equilibrium().gravity()
        plan = self._plan
        radii = np.asarray(disk.subrnodes())
        heights = rms_heights(disk, plan, values, radii)
        lit = self._lit(values, radii)
        if gravity == 'rotation':
            vcirc2 = rotation(disk, plan, values, radii) ** 2
            sigma = _rotation_dispersion(radii, lit, heights, vcirc2)
            taken = dict(vcirc=_signed_sqrt(vcirc2) * u.km / u.s)
        elif gravity == 'galaxy':
            sigma = _galaxy_dispersion(disk, plan, values, radii, mass)
            taken = {}
        else:
            surface = _fluid_surface_density(
                mass, self._fluid, radii)
            sigma = _sheet_dispersion(
                radii, lit, heights * mass.context.kpc_per_arcsec, surface)
            taken = dict(surface_density=surface * u.solMass / u.kpc ** 2)
        if out_extra is not None:
            out_extra.add(
                'equilibrium', _equilibrium_table(
                    radii, heights, taken, sigma),
                "Vertical equilibrium", _EQUILIBRIUM_DESCRIPTION)
        return sigma

    def _heights(
            self,
            values: ParamValues,
            mass: GalaxyMass | None,
            out_extra: Extras | None
    ) -> ParamValues:
        """
        Return the values of the parameters of the vertical equilibrium
        of the thickness of its disk at its subnodes (by their names,
        see NodalDisk.height_params), from the values of its parameters
        and the mass of the galaxy (None without mass): its table of
        'galaxy' (see _height_tables), or its scales of 'sheet' and
        'rotation' (see _height_scales). With extra outputs, its table
        (see state).
        """
        disk = self._disk
        if disk.height_equilibrium().gravity() != 'galaxy':
            return dict.fromkeys(
                disk.height_params(),
                self._height_scales(values, mass, out_extra))
        tables = self._height_tables(values, mass)
        if out_extra is not None:
            out_extra.add(
                'equilibrium', self._height_table(values, tables),
                "Vertical equilibrium", _GALAXY_HEIGHT_DESCRIPTION)
        return tables

    def _height_tables(
            self, values: ParamValues, mass: GalaxyMass
    ) -> ParamValues:
        """
        Return the table of the vertical equilibrium 'galaxy' of the
        thickness of its disk at its subnodes (see _GalaxyLayer), by the
        names of its parameters, from the values of its parameters and
        the mass of the galaxy: of the height potential of its field, or
        if the mass follows it, the table that the mass takes, which its
        galaxy solves with the field (see Balanced).

        Raises
        ------
        ModelEvaluationError
            If the dispersion is not positive, or the force gives no
            table, at a radius where the disk has light.
        """
        if self._balanced:
            return mass.layers[self._label]
        layer = self.layer(values, mass.context.kpc_per_arcsec)
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            potential = mass.field.height_potential(*layer.grid())
        return layer.values(layer.unknown(potential))

    def _height_table(
            self, values: ParamValues, tables: ParamValues
    ) -> Table:
        """
        Return the table of the vertical equilibrium 'galaxy' of its
        disk at its subnodes (see state): their radii, the rms height of
        the profile, the share of its column within a height step of its
        zmax (an estimate of what zmax cuts), and its vertical
        dispersion.
        """
        disk = self._disk
        trait = disk.height_equilibrium()
        radii = np.asarray(disk.subrnodes())
        z = trait.heights()
        n = len(z)
        pdf = np.stack([tables[name] for name in disk.height_params()[:n]], 1)
        table = Table()
        table['radius'] = radii * u.arcsec
        table['height'] = np.sqrt(2 * scipy.integrate.trapezoid(
            z ** 2 * pdf, z, axis=1)) * u.arcsec
        table['edge'] = pdf[:, -1] * (z[1] - z[0]) * 2
        table['sigma'] = dispersion(
            disk, self._plan, values, radii, direction='ver') * u.km / u.s
        return table

    def _height_scales(
            self,
            values: ParamValues,
            mass: GalaxyMass | None,
            out_extra: Extras | None,
            radii: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Return the scale heights (arcsec) of the vertical equilibrium of
        the thickness of its disk (see traits.RHTraitEquilibrium) at the
        radii (arcsec; its subnodes by default), from the values of its
        parameters and the mass of the galaxy (None without mass): of
        its vertical dispersion at its midplane, and by its gravity, of
        the surface density of its fluid ('sheet') or of the rotation of
        its tangential traits ('rotation'). With extra outputs, its
        table (see state).
        """
        disk = self._disk
        gravity = disk.height_equilibrium().gravity()
        if radii is None:
            radii = np.asarray(disk.subrnodes())
        lit = self._lit(values, radii)
        sigma = dispersion(disk, self._plan, values, radii, direction='ver')
        if gravity == 'sheet':
            surface = _fluid_surface_density(
                mass, self._fluid, radii)
            # (z0 = sigma^2 / (pi G Sigma), kpc)
            scale = np.divide(
                sigma ** 2, np.pi * G * surface,
                out=np.full_like(sigma, np.inf), where=surface > 0) \
                / mass.context.kpc_per_arcsec
            taken = dict(surface_density=surface * u.solMass / u.kpc ** 2)
            why = "the surface density of its fluid is not positive"
        else:
            v = rotation(disk, self._plan, values, radii)
            omega = np.divide(
                v, radii, out=np.zeros_like(v), where=radii > 0)
            if radii[0] == 0:
                omega[0] = omega[1]
            scale = np.divide(
                sigma, omega, out=np.full_like(sigma, np.inf),
                where=omega > 0)
            taken = dict(vcirc=v * u.km / u.s)
            why = "its rotation is not positive"
        solved = np.isfinite(scale) & (scale > 0)
        _check_solved(
            solved, lit, radii, "the vertical equilibrium of the thickness",
            f"{why}, or its vertical dispersion is 0")
        # (no light there: any scale, of a profile that the kernels can
        # draw)
        scale = np.where(solved, scale, np.max(scale[solved], initial=1.0))
        if out_extra is not None:
            out_extra.add(
                'equilibrium', _equilibrium_table(
                    radii, scale, taken, sigma),
                "Vertical equilibrium", _HEIGHT_DESCRIPTION)
        return scale


def _fluid_surface_density(
        mass: GalaxyMass, fluid: tuple[str, ...], radii: np.ndarray
) -> np.ndarray:
    """
    Return the surface density (Msun/kpc^2) at the radii (arcsec) of the
    fluid of a disk, the mass disks of the given names (see MassLinks),
    their sum.
    """
    R = radii * mass.context.kpc_per_arcsec
    return sum(
        mass.model.component(name).surface_density(
            R, mass.model.component_params(name, mass.params),
            mass.context)
        for name in fluid)


def _pressure_density(
        mass_model: MassModel,
        fluid: tuple[str, ...],
        R: np.ndarray,
        params: ParamValues,
        context: MassContext,
        z: np.ndarray | None = None,
        surface: bool = False
) -> np.ndarray:
    """
    Return the density of the fluid of a pressure support (the mass
    disks of the given names; see traits.PressureSupport), their sum, at
    the radii R (kpc): at their midplane, or at the heights z (kpc; an
    array of shape (len(R), len(z))); or their surface density, if
    surface (for a thin disk, whose pressure takes the density at its
    midplane of its vertical equilibrium, or of a constant thickness).
    """
    def density(name: str) -> np.ndarray:
        component = mass_model.component(name)
        own = mass_model.component_params(name, params)
        if surface:
            return component.surface_density(R, own, context)
        if z is None:
            return component.density(R, np.zeros_like(R), own, context)
        return component.density(R[:, None], z, own, context)
    return sum(density(name) for name in fluid)


def _rotation_dispersion(
        radii: np.ndarray,
        lit: Callable[[], np.ndarray],
        heights: np.ndarray,
        vcirc2: np.ndarray
) -> np.ndarray:
    """
    Return the dispersion (km/s) of the equilibrium 'rotation'
    (see traits.DispersionEquilibrium) at the radii (arcsec), where the
    disk has light or not (see _check_solved), of the given rms heights
    (arcsec) and squared circular velocities ((km/s)^2): h Omega,
    Omega^2 = vcirc2 / R^2; at the centre, where it is 0 / 0, Omega at
    the next radius; 0 where it has no solution and no light.

    Raises
    ------
    ModelEvaluationError
        If vcirc2 is negative or not finite at a radius with light.
    """
    omega2 = np.divide(
        vcirc2, radii ** 2, out=np.zeros_like(vcirc2), where=radii > 0)
    if radii[0] == 0:
        omega2[0] = omega2[1]
    solved = np.isfinite(omega2) & (omega2 >= 0)
    _check_solved(
        solved, lit, radii, "the equilibrium 'rotation'",
        "the squared rotation is negative or not finite")
    return heights * np.sqrt(np.where(solved, omega2, 0))


def _galaxy_dispersion(
        disk: NodalDisk,
        plan: DiskPlan,
        params: ParamValues,
        radii: np.ndarray,
        mass: GalaxyMass
) -> np.ndarray:
    """
    Return the dispersion (km/s) of the equilibrium 'galaxy'
    (see traits.DispersionEquilibrium) of a disk at its subnodes (radii,
    arcsec), in the vertical force of the mass of its galaxy
    (see jeans_dispersions); at the centre, the value at the next
    subnode.
    """
    kpc = mass.context.kpc_per_arcsec

    def vertical_force(R: np.ndarray, z: np.ndarray) -> np.ndarray:
        R, z = np.broadcast_arrays(R, z)
        return mass.field.vertical_force(R * kpc, z * kpc) * kpc
    off = radii > 0
    sigma = np.empty_like(radii)
    sigma[off] = jeans_dispersions(
        disk, plan, params, radii[off], vertical_force)
    sigma[~off] = sigma[off][0]
    return sigma


def _sheet_dispersion(
        radii: np.ndarray,
        lit: Callable[[], np.ndarray],
        heights: np.ndarray,
        surface: np.ndarray
) -> np.ndarray:
    """
    Return the dispersion (km/s) of the equilibrium 'sheet'
    (see traits.DispersionEquilibrium) at the radii (arcsec), where the
    disk has light or not (see _check_solved), of the given rms heights
    (kpc) and surface densities (Msun/kpc^2): sqrt(2 sqrt(3) G Sigma h);
    0 where it has no solution and no light.

    Raises
    ------
    ModelEvaluationError
        If Sigma is negative at a radius with light.
    """
    sigma2 = 2 * np.sqrt(3) * G * surface * heights
    solved = sigma2 >= 0
    _check_solved(
        solved, lit, radii, "the equilibrium 'sheet'",
        "the surface density of the mass is negative")
    return np.sqrt(np.where(solved, sigma2, 0))


def _rotation(
        v2: np.ndarray,
        radii: Sequence[float] | np.ndarray,
        lit: Callable[[], np.ndarray],
        what: str
) -> np.ndarray:
    """
    Return the rotation (km/s) of the given squared rotation ((km/s)^2)
    at the radii (arcsec, along its first axis), where the disk has
    light or not (see _check_solved), what (for the error): 0 where it
    is negative (the mass pulls outwards, or the pressure exceeds the
    gravity: no rotation, as DysmalPy takes it), and where it is not
    finite and the disk has no light (e.g. beyond the end of its
    density, by which the pressure support divides).

    Raises
    ------
    ModelEvaluationError
        If it is not finite at a radius with light (there is no circular
        orbit, e.g. at a jump of the surface density of a thin disk).
    """
    finite = np.isfinite(v2)
    _check_solved(
        finite, lit, radii, what,
        "it is not finite (no circular orbit, e.g. at a jump of the "
        "surface density of a thin disk)")
    return np.sqrt(np.where(finite, np.maximum(v2, 0), 0))


class _GalaxyLayer:
    """
    The vertical equilibrium 'galaxy' of the thickness of a disk at its
    subnodes in one evaluation (see traits.RHTraitEquilibrium and
    BalancedLayer): of its vertical dispersion at its midplane sigma_z
    and the height potential of the mass Phi(R, z) - Phi(R, 0) at its
    subnodes and the heights of its table, its unknown u = (Phi(R, z) -
    Phi(R, 0)) / sigma_z^2, and the table exp(-u), normalised over
    [-zmax, zmax] as the kernels take it (linear between its heights).
    At the centre, where a point mass makes the force infinite, that of
    the next subnode; where the disk has no light and the potential no
    table, uniform (u = 0).

    Parameters
    ----------
    heights : np.ndarray
        The heights of its table (arcsec).
    names : tuple of str
        The names of the parameters of its table: its pdf and its
        cumulative half at each height (see NodalDisk.height_params).
    radii : np.ndarray
        The subnodes of the disk (arcsec).
    sigma : np.ndarray
        Its vertical dispersion at the subnodes (km/s).
    lit : callable
        The mask of the subnodes where the disk has light (asked only
        where the potential gives no table).
    kpc_per_arcsec : float
        The length of an arcsec in its galaxy.
    """

    def __init__(
            self,
            heights: np.ndarray,
            names: tuple[str, ...],
            radii: np.ndarray,
            sigma: np.ndarray,
            lit: Callable[[], np.ndarray],
            kpc_per_arcsec: float
    ):
        self._heights = heights
        self._names = names
        self._radii = radii
        self._sigma = sigma
        self._lit = lit
        self._kpc_per_arcsec = kpc_per_arcsec

    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Return its subnodes and the heights of its table (kpc)."""
        return (self._radii * self._kpc_per_arcsec,
                self._heights * self._kpc_per_arcsec)

    def unknown(self, potential: np.ndarray) -> np.ndarray:
        """
        Return its unknown u of the height potential ((km/s)^2) at its
        grid (see the class).

        Raises
        ------
        ModelEvaluationError
            If the dispersion is not positive, or the potential gives no
            table, at a radius where the disk has light.
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            unknown = potential / self._sigma[:, None] ** 2
        if self._radii[0] == 0:
            unknown[0] = unknown[1]
        solved = np.isfinite(unknown).all(axis=1) & (self._sigma > 0)
        _check_solved(
            solved, self._lit, self._radii,
            "the vertical equilibrium 'galaxy' of the thickness",
            "its vertical dispersion is not positive, or the force of the "
            "mass gives no profile")
        # (no light there: any table the kernels can draw, a uniform
        # one)
        unknown[~solved] = 0.0
        return unknown

    def change(
            self, unknown: np.ndarray, new: np.ndarray
    ) -> tuple[float, float]:
        """
        Return the largest change of its table from an unknown to a new
        one at a subnode, relative to its peak there, and that subnode
        (arcsec).
        """
        old, pdf = self._pdfs(unknown), self._pdfs(new)
        changes = np.max(np.abs(pdf - old), axis=1) / np.max(pdf, axis=1)
        worst = np.argmax(changes)
        return float(changes[worst]), float(self._radii[worst])

    def values(self, unknown: np.ndarray) -> ParamValues:
        """
        Return its table of an unknown: its pdf and its cumulative half
        at its heights, by the names of their parameters.
        """
        pdf = self._pdfs(unknown)
        half = scipy.integrate.cumulative_trapezoid(
            pdf, self._heights, initial=0, axis=1)
        return dict(zip(self._names, [*pdf.T, *half.T]))

    def _pdfs(self, unknown: np.ndarray) -> np.ndarray:
        """Return the pdf of its table at its heights, of an unknown."""
        pdf = np.exp(-unknown)
        return pdf / (2 * scipy.integrate.trapezoid(
            pdf, self._heights, axis=1))[:, None]


def _check_solved(
        solved: np.ndarray,
        lit: Callable[[], np.ndarray],
        radii: Sequence[float] | np.ndarray,
        what: str,
        why: str
) -> None:
    """
    Check that what (e.g. "the central equilibrium") has a solution at
    each of the radii (arcsec, along the first axis of solved) where the
    disk has light (the mask that lit returns, one value per radius,
    asked only if it has none somewhere): elsewhere, no model sees it.

    Raises
    ------
    ModelEvaluationError
        If it has none at a radius with light, with the first and why.
    """
    # (an error, not NaN tables: a comparison would score a model of NaN
    # as one without values there, a flat chi-square that can beat a
    # real fit; a fitter takes the error as a point it cannot evaluate:
    # audit 2026-10-31 #8)
    unsolved = ~solved.reshape(len(solved), -1).all(axis=1)
    if unsolved.any():
        unsolved &= lit()
    if unsolved.any():
        radius = float(np.asarray(radii)[unsolved][0])
        raise ModelEvaluationError(
            f"{what} has no solution at R = {radius:g} arcsec: {why}")


def _signed_sqrt(v2: np.ndarray) -> np.ndarray:
    """
    Return the signed square root of squared velocities: negative where
    they are.
    """
    return np.sign(v2) * np.sqrt(np.abs(v2))


def _equilibrium_table(
        radii: np.ndarray,
        heights: np.ndarray,
        taken: dict[str, u.Quantity],
        sigma: np.ndarray
) -> Table:
    """
    Return the table of the vertical equilibrium of a disk at its
    subnodes (radii, arcsec): its rms heights (arcsec), the columns of
    what it takes, by name, and its dispersion (km/s;
    see DiskStage.state).
    """
    table = Table()
    table['radius'] = radii * u.arcsec
    table['height'] = heights * u.arcsec
    for name, column in taken.items():
        table[name] = column
    table['sigma'] = sigma * u.km / u.s
    return table


def _rotation_table(
        radii: np.ndarray,
        kpc_per_arcsec: float,
        parts: dict[str, np.ndarray],
        vcirc2: np.ndarray,
        pressure: np.ndarray | None,
        rotation: np.ndarray
) -> Table:
    """
    Return the table of the rotation of a disk at the given radii
    (arcsec): the Newtonian square of the circular velocity of each
    component of the mass (parts, by name) and that of all, the square
    of the circular velocity of the mass in the gravity of the galaxy
    (vcirc2), its pressure support (if any) and its rotation
    (see DiskStage.state).
    """
    kms = u.km / u.s
    table = Table()
    table['radius'] = radii * u.arcsec
    table['radius_kpc'] = radii * kpc_per_arcsec * u.kpc
    for name, part in parts.items():
        table[f'vcirc_{name}'] = _signed_sqrt(part) * kms
    table['vnewton'] = _signed_sqrt(sum(parts.values())) * kms
    table['vcirc'] = _signed_sqrt(vcirc2) * kms
    if pressure is not None:
        table['pressure'] = pressure * kms ** 2
    table['vrot'] = rotation * kms
    return table
