"""The routes of what the library and the machine offer."""

from typing import Any

from fastapi import APIRouter

from gbkfit.grid import Medium
from gbkfit_server.api.dependencies import ServerDep
from gbkfit_server.describe import catalogue
from gbkfit_server.describe.catalogue import (
    CatalogueLine,
    ComponentType,
    PieceFolder,
)
from gbkfit_server.describe.devices import DeviceInfo
from gbkfit_server.describe.devices import devices as list_devices
from gbkfit_server.describe.fitters import FitterKindInfo


__all__ = [
    'router'
]


router = APIRouter()


@router.get('/fitters')
def fitter_kinds(server: ServerDep) -> list[FitterKindInfo]:
    """
    Return the kinds of fitters of the library, as each declares itself
    (see the library's FitterInfo): what it is and gives, what it needs,
    whether it evaluates points in batches, and what the free elements
    of its fits take.
    """
    return [
        FitterKindInfo.model_validate(kind, from_attributes=True)
        for kind in server.fitters.kinds()]


@router.get('/devices')
def devices() -> list[DeviceInfo]:
    """
    Return the devices of the machine that evaluate models: its
    processor, then its graphics cards that can be used, with their free
    memory now.
    """
    return [
        DeviceInfo.model_validate(device, from_attributes=True)
        for device in list_devices()]


@router.get('/schema')
def config_schema() -> dict[str, Any]:
    """
    Return the JSON Schema of the configurations of GBKFIT, from the
    options of the library (see gbkfit.schema): the forms of the pieces
    are made of it.
    """
    return catalogue.config_schema()


@router.get('/piece-folders')
def piece_folders() -> list[PieceFolder]:
    """
    Return the folders of the pieces and setups of projects, each with
    the family of its pieces in the schema, if any (see the route
    /schema).
    """
    return catalogue.piece_folders()


@router.get('/lines')
def catalogue_lines(
        unit: str | None = None, medium: Medium | None = None,
        near: str | None = None
) -> list[CatalogueLine]:
    """
    Return the emission lines of the catalogue of GBKFIT, which
    emissions name and a spectral axis of wavelengths or frequencies
    takes the rest of; if given, with their rests in the unit of such an
    axis and the medium of its wavelengths (vacuum by default), and
    their velocities from a rest of it (near, e.g. '6562.8 Angstrom',
    in that medium; see CatalogueLine).

    Raises
    ------
    Invalid
        If the unit is not one of wavelengths or frequencies, or near is
        not a rest of them (see gbkfit's make_rest).
    """
    return catalogue.emission_lines(unit, medium, near)


@router.get('/components')
def component_types() -> dict[str, ComponentType]:
    """
    Return each type of component, by its type, in the order of the
    library (see ComponentType): its parts, and the traits it takes
    (see Component.trait_table). The schema has the options of each
    type, with their titles; and every type of each kind of trait, as
    the library reads them, of which a component takes some.
    """
    return catalogue.component_types()
